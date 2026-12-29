mod common;
use jinnxd_texture::{
    BcFormat, Etc2Format, LayoutError, PackedConversion, TextureExtent, encode_bc7,
};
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

fn packed(name: &str) -> PackedConversion {
    match name {
        "r4g4" => PackedConversion::R4G4ToR4G4B4A4,
        "r4g4b4a4" => PackedConversion::R4G4B4A4ToRgba8,
        "r5g6b5" => PackedConversion::R5G6B5ToRgba8,
        "r5g5b5" => PackedConversion::R5G5B5ToRgba8 { force_alpha: false },
        "r5g5b5x1" => PackedConversion::R5G5B5ToRgba8 { force_alpha: true },
        "a1b5g5r5" => PackedConversion::A1B5G5R5ToRgba8,
        other => panic!("unknown packed conversion {other}"),
    }
}

fn squared_error(input: &[u8], decoded: &[u8]) -> u64 {
    assert_eq!(input.len(), decoded.len());
    input
        .iter()
        .zip(decoded)
        .map(|(&a, &b)| {
            let delta = i64::from(a) - i64::from(b);
            (delta * delta) as u64
        })
        .sum()
}

fn compare(records: &str) -> usize {
    let (mut count, mut reference_error, mut encoded_error) = (0, 0, 0);
    for line in records.lines() {
        let r: Value = serde_json::from_str(line).unwrap();
        let id = r["id"].as_str().unwrap();
        let e = extent(&r);
        let input = hex(r["input"].as_str().unwrap());
        if r["error"].is_string() {
            let result = match r["kind"].as_str().unwrap() {
                "etc2" => if r["format"] == "rgb" {
                    Etc2Format::Rgb
                } else {
                    Etc2Format::Rgba
                }
                .decode(e, &input),
                "bc7" => encode_bc7(e, &input),
                "packed" => packed(r["format"].as_str().unwrap()).convert(&input, e.width),
                other => panic!("unknown conversion {other}"),
            };
            assert!(
                matches!(
                    result,
                    Err(LayoutError::BufferTooSmall { .. } | LayoutError::InvalidGeometry)
                ),
                "{id}: the recording rejected the input, decoding returned {result:?}"
            );
            count += 1;
            continue;
        }
        let expected = hex(r["output"].as_str().unwrap());
        let mut undefined = vec![false; expected.len()];
        for range in r["undefined"].as_array().unwrap() {
            let start = range[0].as_u64().unwrap() as usize;
            let length = range[1].as_u64().unwrap() as usize;
            undefined[start..start + length].fill(true);
        }
        let actual = match r["kind"].as_str().unwrap() {
            "etc2" => {
                let format = match r["format"].as_str().unwrap() {
                    "rgb" => Etc2Format::Rgb,
                    "rgba" => Etc2Format::Rgba,
                    "pta" => Etc2Format::PunchThrough,
                    other => panic!("unknown ETC2 format {other}"),
                };
                assert!(undefined.iter().all(|&u| !u), "{id}: undefined pixels");
                let mut output = vec![0xa5; expected.len() + 7];
                format.decode_into(e, &input, &mut output).unwrap();
                assert_eq!(output[expected.len()..], [0xa5; 7], "{id}: tail");
                let allocated = format.decode(e, &input).unwrap();
                assert_eq!(allocated, output[..expected.len()], "{id}: borrowed output");
                allocated
            }
            "packed" => {
                let format = r["format"].as_str().unwrap();
                if format == "r4g4-chain" {
                    let first = PackedConversion::R4G4ToR4G4B4A4
                        .convert(&input, e.width)
                        .unwrap();
                    PackedConversion::R4G4B4A4ToRgba8
                        .convert(&first, e.width)
                        .unwrap()
                } else {
                    let conversion = packed(format);
                    let mut output = vec![0xa5; expected.len() + 7];
                    conversion
                        .convert_into(&input, e.width, &mut output)
                        .unwrap();
                    assert_eq!(output[expected.len()..], [0xa5; 7], "{id}: tail");
                    for (i, &u) in undefined.iter().enumerate() {
                        assert_eq!(
                            output[i],
                            if u { 0xa5 } else { expected[i] },
                            "{id}: borrowed byte {i}"
                        );
                    }
                    conversion.convert(&input, e.width).unwrap()
                }
            }
            "bc7" => {
                let encoded = encode_bc7(e, &input).unwrap();
                assert_eq!(encoded.len(), expected.len(), "{id}: block extent");
                let decoded = BcFormat::Bc7.decode(e, &encoded).unwrap();
                let reference = hex(r["decoded"].as_str().unwrap());
                let reference_case_error = squared_error(&input, &reference);
                let encoded_case_error = squared_error(&input, &decoded);
                assert!(
                    encoded_case_error <= reference_case_error,
                    "{id}: BC7 reconstruction error {encoded_case_error} exceeds the recording's {reference_case_error}"
                );
                reference_error += reference_case_error;
                encoded_error += encoded_case_error;
                count += 1;
                continue;
            }
            other => panic!("unknown conversion {other}"),
        };
        assert_eq!(actual.len(), expected.len(), "{id}: size");
        for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            if !undefined[i] {
                assert_eq!(a, b, "{id}: byte {i}");
            }
        }
        count += 1;
    }
    // Optional host recompression is lossy. Compare decoded reconstruction
    // error over the corpus instead of freezing one encoder's block choices.
    assert!(
        encoded_error <= reference_error,
        "BC7 error {encoded_error} exceeds the recording's {reference_error}"
    );
    println!(
        "{count} conversions: BC7 recorded error {reference_error}, encoded error {encoded_error}"
    );
    count
}

#[test]
fn committed_conversion_samples_match_the_recording() {
    assert!(
        compare(include_str!(
            "../../../tests/fixtures/texture-host-conversion.jsonl"
        )) > 0
    );
}

/// The full corpus, recorded from a reference implementation into
/// `target/host-conversion-reference/recording.jsonl` or the
/// `JINNXD_HOST_CONVERSION_RECORDING` path.
#[test]
#[ignore = "needs a full recording from a reference implementation"]
fn full_conversion_recording_matches() {
    let path = std::env::var("JINNXD_HOST_CONVERSION_RECORDING").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/host-conversion-reference/recording.jsonl"
        )
        .into()
    });
    let records = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert!(compare(&records) > 0);
}

const EXTENT: TextureExtent = TextureExtent {
    width: 6,
    height: 5,
    depth: 5,
    levels: 3,
    layers: 2,
};

#[test]
fn rejects_invalid_extents_and_short_buffers_without_writing() {
    for zero in 0..5 {
        let mut fields = [1; 5];
        fields[zero] = 0;
        let [width, height, depth, levels, layers] = fields;
        let e = TextureExtent {
            width,
            height,
            depth,
            levels,
            layers,
        };
        assert_eq!(
            Etc2Format::Rgb.decode(e, &[0; 8]),
            Err(LayoutError::InvalidGeometry)
        );
        assert_eq!(encode_bc7(e, &[0; 64]), Err(LayoutError::InvalidGeometry));
    }
    let format = Etc2Format::Rgba;
    let input = vec![0; common::linear_bytes(EXTENT, [4, 4], format.block_bytes() as u32)];
    let size = format.decode(EXTENT, &input).unwrap().len();
    let mut output = vec![0xa5; size];
    assert_eq!(
        format.decode_into(EXTENT, &input[1..], &mut output),
        Err(LayoutError::BufferTooSmall {
            required: input.len(),
            actual: input.len() - 1
        })
    );
    assert!(output.iter().all(|&b| b == 0xa5));
    assert_eq!(
        format.decode_into(EXTENT, &input, &mut output[1..]),
        Err(LayoutError::BufferTooSmall {
            required: size,
            actual: size - 1
        })
    );
    assert!(output.iter().all(|&b| b == 0xa5));
    let input = vec![0; common::linear_bytes(EXTENT, [1, 1], 4)];
    assert!(matches!(
        encode_bc7(EXTENT, &input[1..]),
        Err(LayoutError::BufferTooSmall { .. })
    ));
    let overflow = TextureExtent {
        width: u32::MAX,
        height: u32::MAX,
        ..EXTENT
    };
    assert_eq!(encode_bc7(overflow, &[]), Err(LayoutError::SizeOverflow));
}

#[test]
fn packed_conversions_keep_complete_rows_and_channel_shifts() {
    let mut output = [0xa5; 17];
    PackedConversion::R4G4ToR4G4B4A4
        .convert_into(&[1, 2, 3, 0xff, 4, 5, 6, 0xff], 3, &mut output)
        .unwrap();
    assert_eq!(
        output,
        [
            1, 0, 2, 0, 3, 0, 0xa5, 0xa5, 4, 0, 5, 0, 6, 0, 0xa5, 0xa5, 0xa5
        ]
    );
    let mut output = [0xa5; 10];
    PackedConversion::R4G4ToR4G4B4A4
        .convert_into(&[1, 2, 3, 4, 5], 4, &mut output)
        .unwrap();
    assert_eq!(output, [1, 0, 2, 0, 3, 0, 4, 0, 5, 0]);
    assert_eq!(
        PackedConversion::A1B5G5R5ToRgba8
            .convert(&[0, 252, 0, 0], 1)
            .unwrap(),
        [255, 132, 0, 255, 0, 0, 0, 0]
    );
    let mut output = [0xa5; 6];
    assert_eq!(
        PackedConversion::R5G6B5ToRgba8.convert_into(&[0; 4], 1, &mut output),
        Err(LayoutError::BufferTooSmall {
            required: 8,
            actual: 6
        })
    );
    assert_eq!(
        PackedConversion::R5G6B5ToRgba8.convert_into(&[0; 4], 0, &mut output),
        Err(LayoutError::InvalidGeometry)
    );
    assert_eq!(output, [0xa5; 6]);
}

#[test]
fn bc7_workers_preserve_slice_order_and_cropped_pixels() {
    let mut input = Vec::new();
    for level in 0..EXTENT.levels {
        let [w, h, d] = [EXTENT.width, EXTENT.height, EXTENT.depth].map(|n| (n >> level).max(1));
        for layer in 0..EXTENT.layers {
            for z in 0..d {
                let color = [
                    (z * 47) as u8,
                    (layer * 151) as u8,
                    (level * 83) as u8,
                    if z % 2 == 0 { 0 } else { 255 },
                ];
                input.extend(color.repeat((w * h) as usize));
            }
        }
    }
    let encode = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| encode_bc7(EXTENT, &input).unwrap())
    };
    let encoded = encode(1);
    assert_eq!(encoded, encode(4));
    let decoded = BcFormat::Bc7.decode(EXTENT, &encoded).unwrap();
    for (&a, &b) in input.iter().zip(&decoded) {
        assert!(a.abs_diff(b) <= 1, "{a} vs {b}");
    }
    let edge = TextureExtent {
        width: 5,
        height: 7,
        depth: 1,
        levels: 1,
        layers: 1,
    };
    let mut pixels = Vec::new();
    for y in 0..edge.height {
        for x in 0..edge.width {
            let alpha = if (x < 3) == (y < 4) { 0 } else { 255 };
            pixels.extend([0, 0, 0, alpha]);
        }
    }
    let blocks = encode_bc7(edge, &pixels).unwrap();
    let decoded = BcFormat::Bc7.decode(edge, &blocks).unwrap();
    // Both the full block and cropped edges retain the two alpha channel
    // regions.
    for (&actual, &expected) in decoded.iter().zip(&pixels) {
        assert!(actual.abs_diff(expected) <= 1);
    }
    let e = TextureExtent {
        width: 1,
        height: 1,
        depth: 1,
        levels: 1,
        layers: 1,
    };
    let one = encode_bc7(e, &[0, 0, 0, 255]).unwrap();
    for (actual, expected) in BcFormat::Bc7
        .decode(e, &one)
        .unwrap()
        .into_iter()
        .zip([0, 0, 0, 255])
    {
        assert!(actual.abs_diff(expected) <= 1);
    }
}
