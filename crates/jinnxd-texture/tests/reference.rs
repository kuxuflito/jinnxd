use std::path::PathBuf;

use jinnxd_texture::{
    LayoutError, MemoryLayout, SurfaceLayout, TextureDescriptor, TextureLayout, mip_gob_blocks,
};
use serde_json::Value;

fn n(value: &Value, key: &str) -> usize {
    value[key].as_u64().unwrap() as usize
}
fn u(value: &Value, key: &str) -> u32 {
    value[key].as_u64().unwrap().try_into().unwrap()
}
fn i(value: &Value) -> i64 {
    value.as_i64().unwrap()
}
fn list(value: &Value) -> Vec<i64> {
    value.as_array().unwrap().iter().map(i).collect()
}
fn pattern(i: usize, seed: usize) -> u8 {
    ((i * 73 + (i >> 3) * 29 + (i >> 9) * 47 + seed) & 255) as u8
}

fn descriptor(c: &Value) -> TextureDescriptor {
    let pitch = u(c, "pitch");
    TextureDescriptor {
        width: u(c, "width"),
        height: u(c, "height"),
        depth: u(c, "depth"),
        levels: u(c, "levels"),
        layers: u(c, "layers"),
        block_width: u(c, "block_width"),
        block_height: u(c, "block_height"),
        bytes_per_block: u(c, "bpp"),
        memory_layout: if pitch > 0 {
            MemoryLayout::Pitch { stride: pitch }
        } else {
            MemoryLayout::BlockLinear {
                gob_blocks_y: u(c, "gy"),
                gob_blocks_z: u(c, "gz"),
                gob_blocks_x: u(c, "gx"),
                layer_stride: u(c, "layer_stride").into(),
                gob: jinnxd_texture::GobArrangement::Tegra,
            }
        },
    }
}

/// Geometry and decoded directional transfers.
fn check_transfer(r: &Value) {
    let c = &r["input"];
    let id = c["id"].as_str().unwrap();
    let layout = TextureLayout::new(descriptor(c)).unwrap_or_else(|e| panic!("{id}: {e:?}"));
    assert_eq!(layout.guest_size(), n(r, "guest_size"), "{id}: guest size");
    assert_eq!(layout.host_size(), n(r, "host_size"), "{id}: host size");
    assert_eq!(
        layout.layer_stride(),
        n(r, "layer_stride"),
        "{id}: layer stride"
    );
    for (m, expected) in layout.mips().iter().zip(r["mips"].as_array().unwrap()) {
        assert_eq!(
            [
                m.width_blocks as usize,
                m.height_blocks as usize,
                m.depth as usize,
                m.guest_offset,
                m.guest_size,
                m.slice_size,
                m.host_row_stride,
                m.host_slice_stride,
                m.gob_blocks_y as usize,
                m.gob_blocks_z as usize
            ],
            [
                "width",
                "height",
                "depth",
                "guest_offset",
                "guest_size",
                "slice_size",
                "host_row_stride",
                "host_slice_stride",
                "gy",
                "gz"
            ]
            .map(|key| n(expected, key)),
            "{id}: mip metadata"
        );
    }
    // The recording holds the guest addresses whose bytes the converters
    // move, one run per sixteen host bytes of each row.
    let guest: Vec<_> = (0..layout.guest_size()).map(|i| pattern(i, 19)).collect();
    let mut host = vec![165; layout.host_size()];
    layout.linearize(&guest, &mut host).unwrap();
    let host_input: Vec<_> = (0..layout.host_size()).map(|i| pattern(i, 73)).collect();
    let mut written = vec![165; layout.guest_size()];
    let swizzled = layout.swizzle(&host_input, &mut written);
    let download = !r["download_error"].as_bool().unwrap();
    if download {
        swizzled.unwrap();
    } else {
        // The recording rejects this readback; the destination stays untouched.
        assert_eq!(swizzled, Err(LayoutError::UnsupportedGeometry), "{id}");
        assert!(written.iter().all(|&b| b == 165), "{id}: unsupported write");
        assert_eq!(
            layout.swizzle_slice(0, 0, 0, 0, &host_input, &mut written),
            Err(LayoutError::UnsupportedGeometry),
            "{id}"
        );
    }
    let mut segments = list(&r["segments"]).into_iter().map(|v| v as usize);
    let bpp = layout.descriptor().bytes_per_block as usize;
    for (level, m) in layout.mips().iter().enumerate() {
        let row_bytes = m.width_blocks as usize * bpp;
        let level_bytes =
            m.host_slice_stride * m.depth as usize * layout.descriptor().layers as usize;
        let mut level_host = vec![165; level_bytes];
        layout
            .linearize_level(level as u32, &guest, &mut level_host)
            .unwrap();
        assert_eq!(
            level_host,
            host[m.host_offset..m.host_offset + level_bytes],
            "{id}: level {level}"
        );
        for layer in 0..layout.descriptor().layers {
            for z in 0..m.depth {
                let mut slice = vec![165; m.host_slice_stride];
                layout
                    .linearize_slice(level as u32, layer, z, 0, &guest, &mut slice)
                    .unwrap();
                let base = n(&r["mips"][level], "host_offset")
                    + (layer as usize * m.depth as usize + z as usize) * m.host_slice_stride;
                for y in 0..m.height_blocks as usize {
                    let row = base + y * m.host_row_stride;
                    let slice_row = y * m.host_row_stride;
                    assert_eq!(
                        &slice[slice_row..slice_row + row_bytes],
                        &host[row..row + row_bytes],
                        "{id}: selected slice"
                    );
                    for x in (0..row_bytes).step_by(16) {
                        let address = segments.next().expect("missing segment");
                        let length = (row_bytes - x).min(16);
                        assert_eq!(
                            &host[row + x..row + x + length],
                            &guest[address..address + length],
                            "{id}: upload at level {level} layer {layer} z {z} row {y} byte {x}"
                        );
                        if download {
                            assert_eq!(
                                &written[address..address + length],
                                &host_input[row + x..row + x + length],
                                "{id}: download at level {level} layer {layer} z {z} row {y} byte {x}"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(segments.next().is_none(), "{id}: extra segments");
}

/// Size, subresource, view and alignment queries.
fn check_size(r: &Value) {
    let c = &r["input"];
    let id = c["id"].as_str().unwrap();
    let desc = descriptor(c);
    check_alignment_queries(r, &desc);
    let bounded = desc.levels == 1
        && desc.layers == 1
        && desc.depth == 1
        && [desc.block_width, desc.block_height] == [1, 1]
        && [u(c, "gy"), u(c, "gz"), u(c, "gx")] == [1, 1, 1];
    if u(c, "pitch") == 0 && desc.bytes_per_block == 12 && !bounded {
        // Broader twelve-byte block-linear geometry has no validated layout.
        assert_eq!(
            TextureLayout::new(desc).unwrap_err(),
            LayoutError::UnsupportedGeometry,
            "{id}"
        );
        return;
    }
    let layout = TextureLayout::new(desc).unwrap_or_else(|e| panic!("{id}: {e:?}"));
    assert_eq!(layout.guest_size(), n(r, "guest_size"), "{id}: guest size");
    assert_eq!(
        layout.layer_stride(),
        n(r, "layer_stride"),
        "{id}: layer stride"
    );
    assert_eq!(layout.is_3d(), r["is_3d"].as_bool().unwrap(), "{id}: 3D");
    let mips = layout.mips();
    let actual: Vec<_> = mips.iter().map(|m| m.guest_offset as i64).collect();
    assert_eq!(actual, list(&r["mip_offsets"]), "{id}: mip offsets");
    let actual: Vec<_> = mips.iter().map(|m| m.guest_size as i64).collect();
    assert_eq!(actual, list(&r["level_sizes"]), "{id}: level sizes");
    let actual: Vec<_> = mips.iter().map(|m| m.slice_size as i64).collect();
    assert_eq!(actual, list(&r["slice_sizes"]), "{id}: slice sizes");
    let actual: Vec<_> = (0..layout.subresource_count())
        .map(|index| layout.subresource_offset(index).unwrap() as i64)
        .collect();
    assert_eq!(
        actual,
        list(&r["subresource_offsets"]),
        "{id}: subresources"
    );
    assert_eq!(layout.subresource_offset(actual.len()), None, "{id}");
    let actual: Vec<_> = layout
        .regions()
        .map(|range| vec![range.start as i64, range.len() as i64])
        .collect();
    let expected: Vec<_> = r["regions"].as_array().unwrap().iter().map(list).collect();
    assert_eq!(actual, expected, "{id}: regions");
    for find in r["finds"].as_array().unwrap() {
        let find = list(find);
        let Ok(offset) = usize::try_from(find[0]) else {
            continue;
        };
        let expected = (find.len() == 3).then(|| (find[1] as u32, find[2] as u32));
        assert_eq!(
            layout.find_subresource(offset),
            expected,
            "{id}: find {offset}"
        );
    }
}

/// Aligned view sizes and mip GOB block counts; independent of layout support.
fn check_alignment_queries(r: &Value, desc: &TextureDescriptor) {
    let c = &r["input"];
    let id = c["id"].as_str().unwrap();
    for (level, expected) in r["aligned"].as_array().unwrap().iter().enumerate() {
        let actual = desc.aligned_size(level as u32).map(i64::from);
        assert_eq!(
            actual.to_vec(),
            list(expected),
            "{id}: aligned size {level}"
        );
    }
    for gobs in r["gobs"].as_array().unwrap() {
        let g: Vec<_> = list(gobs).into_iter().map(|v| v as u32).collect();
        let (gy, gz) = mip_gob_blocks(g[0], g[1], desc.block_height, u(c, "gy"), u(c, "gz"), g[2]);
        assert_eq!([gy, gz], [g[3], g[4]], "{id}: mip GOB blocks {g:?}");
    }
}

/// `[width, height, stride, linear, gy, gz, bpp]`.
fn surface(spec: &Value) -> SurfaceLayout {
    let s = list(spec);
    let [width, height, gy, gz, bpp] = [s[0], s[1], s[4], s[5], s[6]].map(|v| v as u32);
    if s[3] != 0 {
        SurfaceLayout::pitch(width, height, s[2] as i32, bpp).unwrap()
    } else {
        SurfaceLayout::block_linear(
            width,
            height,
            gy,
            gz,
            bpp,
            jinnxd_texture::GobArrangement::Tegra,
        )
        .unwrap()
    }
}

/// Copy-engine surface addressing against the recorded byte-addressing model.
/// Returns how many results deviate from the recorded pixel-shift addressing,
/// which must happen only for block-linear pixels whose size is not a power of
/// two.
fn check_surface(r: &Value) -> usize {
    let id = r["id"].as_str().unwrap();
    let layout = surface(&r["surface"]);
    let linear = |spec: &Value| spec[3].as_i64().unwrap() != 0;
    let exact = r["pow2"].as_bool().unwrap() || linear(&r["surface"]);
    let mut deviations = 0;
    for point in r["offsets"].as_array().unwrap() {
        let p = list(point);
        let actual = layout.offset(p[0] as u32, p[1] as u32).unwrap();
        assert_eq!(actual, p[3], "{id}: offset {p:?}");
        deviations += usize::from(actual != p[2]);
    }
    for range in r["ranges"].as_array().unwrap() {
        let q = list(range);
        let [x, y, w, h] = [q[0], q[1], q[2], q[3]].map(|v| v as u32);
        let (offset, size) = layout.rectangle_range(x, y, w, h).unwrap();
        assert_eq!([offset, size as i64], [q[6], q[7]], "{id}: rectangle {q:?}");
        deviations += usize::from([offset, size as i64] != [q[4], q[5]]);
    }
    for (other, result) in r["others"]
        .as_array()
        .unwrap()
        .iter()
        .zip(r["matches"].as_array().unwrap())
    {
        let [recorded, model] = [0, 1].map(|k| result[k].as_bool().unwrap());
        let actual = layout == surface(other);
        assert_eq!(actual, model, "{id}: layout match with {other}");
        deviations += usize::from(actual != recorded && !linear(other));
    }
    assert!(!exact || deviations == 0, "{id}: deviates");
    deviations
}

fn check_records(transfers: &str, queries: &str) -> (usize, usize) {
    assert!(
        !transfers.trim().is_empty(),
        "missing transfer observations"
    );
    assert!(!queries.trim().is_empty(), "missing query observations");
    let mut count = 0;
    for line in transfers.lines() {
        check_transfer(&serde_json::from_str(line).unwrap());
        count += 1;
    }
    let mut deviations = 0;
    for line in queries.lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        match record["kind"].as_str().unwrap() {
            "size" => check_size(&record),
            "surface" => deviations += check_surface(&record),
            kind => panic!("unknown record kind {kind}"),
        }
        count += 1;
    }
    (count, deviations)
}

#[test]
fn layouts_queries_and_transfers_match_the_recording() {
    let (_, deviations) = check_records(
        include_str!("../../../tests/fixtures/texture-layout.jsonl"),
        include_str!("../../../tests/fixtures/texture-queries.jsonl"),
    );
    // Block-linear byte addressing departs from the recorded pixel shift for
    // three-, six- and twelve-byte pixels; the corpus must exercise that.
    assert!(deviations > 0);
}

/// The full corpus, recorded from a reference implementation into
/// `target/texture-reference/full` or the `JINNXD_TEXTURE_REFERENCE` directory.
#[test]
#[ignore = "needs a full recording from a reference implementation"]
fn full_recording_matches() {
    let directory = std::env::var_os("JINNXD_TEXTURE_REFERENCE").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/texture-reference/full"),
        PathBuf::from,
    );
    let read = |name: &str| std::fs::read_to_string(directory.join(name)).unwrap();
    let (count, _) = check_records(
        &read("texture-layout.jsonl"),
        &read("texture-queries.jsonl"),
    );
    println!("{count} recorded layout and query cases match");
}
