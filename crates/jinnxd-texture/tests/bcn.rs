mod common;
use jinnxd_texture::{BcFormat, LayoutError, TextureExtent};
use serde_json::Value;

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn format(record: &Value) -> BcFormat {
    let signed = record["signed"].as_bool().unwrap();
    match record["format"].as_str().unwrap() {
        "bc1" => BcFormat::Bc1,
        "bc2" => BcFormat::Bc2,
        "bc3" => BcFormat::Bc3,
        "bc4" => BcFormat::Bc4 { signed },
        "bc5" => BcFormat::Bc5 { signed },
        "bc6h" => BcFormat::Bc6h { signed },
        "bc7" => BcFormat::Bc7,
        other => panic!("unknown format {other}"),
    }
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

/// Row padding bytes of BC4/BC5 output, which the recording leaves unwritten.
fn padding(format: BcFormat, extent: TextureExtent) -> Vec<bool> {
    let mut padding = Vec::new();
    for level in 0..extent.levels {
        let [w, h, d] = [extent.width, extent.height, extent.depth].map(|n| (n >> level).max(1));
        let (texel, row) = match format {
            BcFormat::Bc4 { .. } => (1, w.next_multiple_of(4)),
            BcFormat::Bc5 { .. } => (2, w.next_multiple_of(2)),
            _ => (format.texel_bytes() as u32, w),
        };
        for _ in 0..h * d * extent.layers {
            padding.extend((0..row * texel).map(|byte| byte >= w * texel));
        }
    }
    padding
}

/// Decodes every record and compares it with the recorded output. Bytes the
/// recording leaves unwritten must be exactly the BC4/BC5 row padding, which
/// decodes to zero.
fn compare(records: &str) -> usize {
    let mut count = 0;
    for line in records.lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let id = record["id"].as_str().unwrap();
        let (format, extent) = (format(&record), extent(&record));
        let input = hex(record["input"].as_str().unwrap());
        let expected = hex(record["output"].as_str().unwrap());
        let actual = format.decode(extent, &input).unwrap();
        assert_eq!(actual.len(), expected.len(), "{id}: size");

        let padding = padding(format, extent);
        let mut undefined = vec![false; expected.len()];
        for range in record["undefined"].as_array().unwrap() {
            let start = range[0].as_u64().unwrap() as usize;
            let length = range[1].as_u64().unwrap() as usize;
            undefined[start..start + length].fill(true);
        }
        assert_eq!(undefined, padding, "{id}: unwritten bytes");
        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            let e = if padding[i] { 0 } else { e };
            assert_eq!(a, e, "{id}: byte {i}");
        }
        count += 1;
    }
    count
}

#[test]
fn committed_samples_match_the_recording() {
    let records = include_str!("../../../tests/fixtures/texture-bcn.jsonl");
    assert!(compare(records) > 0);
}

/// The full corpus, recorded from a reference implementation into
/// `target/bcn-reference/recording.jsonl` or the `JINNXD_BCN_RECORDING` path.
#[test]
#[ignore = "needs a full recording from a reference implementation"]
fn full_recording_matches() {
    let path = std::env::var("JINNXD_BCN_RECORDING").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/bcn-reference/recording.jsonl"
        )
        .into()
    });
    let records = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let count = compare(&records);
    println!("{count} recorded cases match");
}

const EXTENT: TextureExtent = TextureExtent {
    width: 6,
    height: 5,
    depth: 1,
    levels: 2,
    layers: 2,
};

#[test]
fn rejects_empty_extents_and_short_buffers_before_writing() {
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
            BcFormat::Bc1.decode(extent, &[0; 8]),
            Err(LayoutError::InvalidGeometry)
        );
    }
    let format = BcFormat::Bc4 { signed: true };
    let input = vec![0x55; common::linear_bytes(EXTENT, [4, 4], format.block_bytes() as u32)];
    let size = format.decode(EXTENT, &input).unwrap().len();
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
fn decode_into_leaves_row_padding_and_excess_unchanged() {
    let format = BcFormat::Bc4 { signed: false };
    // Endpoints 0x10 and 0x20 with every index 0 decode to 0x10.
    let block = [0x10, 0x20, 0, 0, 0, 0, 0, 0];
    let input: Vec<u8> = block
        .iter()
        .copied()
        .cycle()
        .take(common::linear_bytes(
            EXTENT,
            [4, 4],
            format.block_bytes() as u32,
        ))
        .collect();
    let size = format.decode(EXTENT, &input).unwrap().len();
    let mut output = vec![0xa5; size + 3];
    format.decode_into(EXTENT, &input, &mut output).unwrap();
    let padding = padding(format, EXTENT);
    for (i, &byte) in output[..size].iter().enumerate() {
        assert_eq!(byte, if padding[i] { 0xa5 } else { 0x10 }, "byte {i}");
    }
    assert_eq!(output[size..], [0xa5; 3]);
}
