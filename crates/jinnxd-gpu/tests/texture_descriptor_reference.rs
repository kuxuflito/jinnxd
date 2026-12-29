use jinnxd_gpu::{GpuArchitecture, TextureDescriptor, lookup_texture_format};

#[test]
fn descriptor_info_and_formats_match_decoded_recordings() {
    for line in include_str!("../../../tests/fixtures/texture-descriptors.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        match fields[0] {
            "F" => {
                let encoded = u32::from_str_radix(fields[1], 16).unwrap();
                let format = lookup_texture_format(encoded, fields[2] == "1");
                if fields[3] == "0" {
                    assert!(format.is_none(), "format {encoded:x}, sRGB {}", fields[2]);
                } else {
                    let info = format.unwrap();
                    let actual = [
                        format!("{:?}", info.format),
                        info.block_width.to_string(),
                        info.block_height.to_string(),
                        info.bytes_per_block.to_string(),
                        info.components.to_string(),
                    ];
                    assert_eq!(
                        actual.as_slice(),
                        &fields[4..],
                        "format {encoded:x}, sRGB {}",
                        fields[2]
                    );
                }
            }
            "D" => {
                let words: Vec<_> = fields[2]
                    .split(':')
                    .map(|word| u32::from_str_radix(word, 16).unwrap())
                    .collect();
                let descriptor = TextureDescriptor::from_words(words.try_into().unwrap());
                let info = descriptor
                    .info(GpuArchitecture::Maxwell)
                    .unwrap_or_else(|error| panic!("{}: {error}", fields[1]));
                let actual = vec![
                    format!("{:x}", info.gpu_address),
                    info.width.to_string(),
                    info.height.to_string(),
                    info.depth_or_layers.to_string(),
                    info.levels.to_string(),
                    info.samples_in_x.to_string(),
                    info.samples_in_y.to_string(),
                    info.stride.to_string(),
                    u8::from(info.is_linear).to_string(),
                    info.gob_blocks_y.to_string(),
                    info.gob_blocks_z.to_string(),
                    info.gob_blocks_tile_x.to_string(),
                    format!("{:?}", info.target),
                    format!("{:?}", info.format.format),
                    info.format.block_width.to_string(),
                    info.format.block_height.to_string(),
                    info.format.bytes_per_block.to_string(),
                    info.format.components.to_string(),
                    format!("{:?}", info.depth_stencil_mode),
                    format!("{:?}", info.swizzle[0]),
                    format!("{:?}", info.swizzle[1]),
                    format!("{:?}", info.swizzle[2]),
                    format!("{:?}", info.swizzle[3]),
                    info.layer_stride.to_string(),
                    u8::from(descriptor.coordinates_normalized()).to_string(),
                    u8::from(info.invalid_format.is_some()).to_string(),
                    info.depth().to_string(),
                    info.layers().to_string(),
                    info.slices().to_string(),
                ];
                assert_eq!(actual.as_slice(), &fields[3..], "{}", fields[1]);
            }
            kind => panic!("unknown decoded record {kind}"),
        }
    }
}
