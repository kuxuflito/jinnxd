use jinnxd_texture::{MemoryLayout, TextureDescriptor, TextureLayout};
use serde_json::Value;

fn n(record: &Value, field: &str) -> u32 {
    record[field].as_u64().unwrap().try_into().unwrap()
}

#[test]
fn decoded_console_integer_samples_match_layout_transfers() {
    let records = include_str!("../../../tests/fixtures/texture-console.jsonl");
    let mut seen = [false; 40];
    for line in records.lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let case = n(&record, "case") as usize;
        assert!(!seen[case], "duplicate console case {case}");
        seen[case] = true;
        let bpp = n(&record, "bpp");
        let pitch = n(&record, "pitch");
        let layout = TextureLayout::new(TextureDescriptor {
            width: n(&record, "width"),
            height: n(&record, "height"),
            depth: 1,
            levels: 1,
            layers: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_block: bpp,
            memory_layout: if pitch != 0 {
                MemoryLayout::Pitch { stride: pitch }
            } else {
                MemoryLayout::BlockLinear {
                    gob_blocks_y: 1,
                    gob_blocks_z: 1,
                    gob_blocks_x: 1,
                    layer_stride: 0,
                    gob: jinnxd_texture::GobArrangement::Tegra,
                }
            },
        })
        .unwrap_or_else(|error| panic!("console case {case}: {error:?}"));
        let guest: Vec<_> = (0..n(&record, "initialized_size") as usize)
            .map(|i| ((i * 73 + (i >> 3) * 29 + (i >> 9) * 47 + 19) & 255) as u8)
            .collect();
        let mut host = vec![165; layout.host_size()];
        layout.linearize(&guest, &mut host).unwrap();
        let mut slice = vec![165; layout.host_size()];
        layout
            .linearize_slice(0, 0, 0, 0, &guest, &mut slice)
            .unwrap();
        assert_eq!(slice, host, "console case {case}: slice transfer");
        let expected = record["texels"].as_array().unwrap();
        let channels = (bpp / 4) as usize;
        assert_eq!(
            expected.len(),
            layout.descriptor().width as usize * layout.descriptor().height as usize * 4
        );
        for (pixel, words) in expected.chunks_exact(4).enumerate() {
            for (channel, expected) in words.iter().take(channels).enumerate() {
                let start = (pixel * channels + channel) * 4;
                let actual = u32::from_le_bytes(host[start..start + 4].try_into().unwrap());
                assert_eq!(
                    actual,
                    expected.as_u64().unwrap() as u32,
                    "console case {case}, pixel {pixel}, channel {channel}"
                );
            }
            if channels == 3 {
                assert_eq!(
                    words[3].as_u64(),
                    Some(1),
                    "console case {case}: default alpha channel"
                );
            }
        }
    }
    assert!(seen.into_iter().all(|present| present));
}
