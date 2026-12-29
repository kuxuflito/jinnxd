mod common;
use jinnxd_texture::{AstcFormat, LayoutError, TextureExtent};
use serde_json::Value;

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn extent(record: &Value) -> TextureExtent {
    let n = |key: &str| record[key].as_u64().unwrap() as u32;
    TextureExtent {
        width: n("width"),
        height: n("height"),
        depth: n("depth"),
        levels: n("levels"),
        layers: n("layers"),
    }
}

/// Decodes every record and compares every byte and the rejected-block result
/// with the recording, which has every output byte written.
fn compare(records: &str) -> (usize, usize) {
    let (mut cases, mut blocks) = (0, 0);
    for line in records.lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let id = record["id"].as_str().unwrap();
        let n = |key: &str| record[key].as_u64().unwrap() as u32;
        let format = AstcFormat::new(n("blockWidth"), n("blockHeight")).unwrap();
        let extent = extent(&record);
        let input = hex(record["input"].as_str().unwrap());
        let expected = hex(record["output"].as_str().unwrap());
        assert_eq!(record["undefined"].as_array().unwrap().len(), 0, "{id}");
        let (actual, rejected) = format.decode(extent, &input).unwrap();
        assert_eq!(actual.len(), expected.len(), "{id}: size");
        if let Some(i) = (0..actual.len()).find(|&i| actual[i] != expected[i]) {
            panic!(
                "{id}: texel {} differs: {:02x?} expected {:02x?}",
                i / 4,
                &actual[i / 4 * 4..i / 4 * 4 + 4],
                &expected[i / 4 * 4..i / 4 * 4 + 4]
            );
        }
        assert_eq!(rejected == 0, record["valid"].as_bool().unwrap(), "{id}");
        cases += 1;
        blocks += input.len() / 16;
    }
    (cases, blocks)
}

#[test]
fn committed_samples_match_the_recording() {
    let records = include_str!("../../../tests/fixtures/texture-astc.jsonl");
    assert!(compare(records).0 > 0);
}

/// The full corpus, recorded from a reference implementation into
/// `target/astc-reference/recording.jsonl` or the `JINNXD_ASTC_RECORDING` path.
#[test]
#[ignore = "needs a full recording from a reference implementation"]
fn full_recording_matches() {
    let path = std::env::var("JINNXD_ASTC_RECORDING").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/astc-reference/recording.jsonl"
        )
        .into()
    });
    let records = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (cases, blocks) = compare(&records);
    println!("{cases} recorded cases with {blocks} blocks match");
}

const EXTENT: TextureExtent = TextureExtent {
    width: 13,
    height: 11,
    depth: 1,
    levels: 2,
    layers: 2,
};

/// A void-extent block of one RGBA16 colour; decoding keeps each channel's
/// high byte.
fn void_extent(rgba16: [u16; 4]) -> [u8; 16] {
    let mut block = [0xff; 16];
    block[..2].copy_from_slice(&0xdfcu16.to_le_bytes());
    for (i, channel) in rgba16.iter().enumerate() {
        block[8 + 2 * i..10 + 2 * i].copy_from_slice(&channel.to_le_bytes());
    }
    block
}

#[test]
fn accepts_only_supported_footprints() {
    for (w, h) in [(4, 4), (5, 4), (6, 5), (8, 8), (10, 10), (12, 10), (12, 12)] {
        let format = AstcFormat::new(w, h).unwrap();
        assert_eq!((format.block_width(), format.block_height()), (w, h));
    }
    for (w, h) in [(0, 0), (4, 5), (3, 3), (6, 4), (12, 8), (12, 11), (16, 16)] {
        assert_eq!(AstcFormat::new(w, h), None, "{w}x{h}");
    }
}

#[test]
fn rejects_empty_extents_and_short_buffers_before_writing() {
    let format = AstcFormat::new(4, 4).unwrap();
    for zero in 0..5 {
        let mut fields = [1u32; 5];
        fields[zero] = 0;
        let [width, height, depth, levels, layers] = fields;
        let extent = TextureExtent {
            width,
            height,
            depth,
            levels,
            layers,
        };
        assert_eq!(
            format.decode(extent, &[0; 16]),
            Err(LayoutError::InvalidGeometry)
        );
    }
    let input =
        vec![0x55; common::linear_bytes(EXTENT, [format.block_width(), format.block_height()], 16)];
    let size = format.decode(EXTENT, &input).unwrap().0.len();
    assert_eq!(
        format.decode(EXTENT, &input[1..]),
        Err(LayoutError::BufferTooSmall {
            required: input.len(),
            actual: input.len() - 1
        })
    );
    let mut output = vec![0xa5; size - 1];
    assert_eq!(
        format.decode_into(EXTENT, &input, &mut output),
        Err(LayoutError::BufferTooSmall {
            required: size,
            actual: size - 1
        })
    );
    assert!(output.iter().all(|&b| b == 0xa5));
}

#[test]
fn void_extent_fills_texels_and_rejected_blocks_are_transparent() {
    let format = AstcFormat::new(5, 4).unwrap();
    let blocks =
        common::linear_bytes(EXTENT, [format.block_width(), format.block_height()], 16) / 16;
    let colour = void_extent([0x12ff, 0x3400, 0xab80, 0xffff]);
    let input: Vec<u8> = colour.iter().copied().cycle().take(blocks * 16).collect();
    let size = format.decode(EXTENT, &input).unwrap().0.len();
    let mut output = vec![0xa5; size + 3];
    assert_eq!(format.decode_into(EXTENT, &input, &mut output), Ok(0));
    assert!(
        output[..size]
            .chunks(4)
            .all(|t| t == [0x12, 0x34, 0xab, 0xff])
    );
    assert_eq!(output[size..], [0xa5; 3]);

    // Clearing the low four mode bits makes every block a reserved mode.
    let rejected: Vec<u8> = input
        .chunks(16)
        .flat_map(|block| {
            let mut block = <[u8; 16]>::try_from(block).unwrap();
            block[0] &= 0xf0;
            block
        })
        .collect();
    let (decoded, count) = format.decode(EXTENT, &rejected).unwrap();
    assert_eq!(count, blocks);
    assert!(decoded.iter().all(|&b| b == 0));
}

#[test]
fn weight_list_overrun_case_stays_within_the_output_buffer() {
    // These dual-plane weights overrun the reference decoder's weight list, so
    // there is no recorded result; this checks that decoding stays in bounds.
    let extent = TextureExtent {
        width: 12,
        height: 12,
        depth: 1,
        levels: 1,
        layers: 1,
    };
    let format = AstcFormat::new(12, 12).unwrap();
    let mut output = [0xa5; 12 * 12 * 4 + 3];
    assert!(
        format
            .decode_into(extent, &0x0464u128.to_le_bytes(), &mut output)
            .is_ok()
    );
    assert_eq!(output[12 * 12 * 4..], [0xa5; 3]);
}
