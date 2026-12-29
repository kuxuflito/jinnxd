use jinnxd_gpu::{
    DepthStencilMode, GpuArchitecture, SwizzleComponent, TextureDescriptor, TextureDescriptorError,
    TextureTarget, lookup_texture_format,
};
use jinnxd_vulkan::Format;

fn descriptor(format: u32, target: u32) -> [u32; 8] {
    [
        format | (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28),
        0x1234_5678,
        0xabcd | (3 << 21),
        (4 << 28) | (3 << 3) | (1 << 6) | (1 << 10),
        32 | (target << 23),
        18 | (2 << 16) | (1 << 31),
        0,
        4 << 4,
    ]
}

#[test]
fn descriptor_geometry_retains_storage_and_sampling_metadata() {
    let words = descriptor(0x24908, 1);
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let descriptor = TextureDescriptor::from_bytes(&bytes).unwrap();
    assert!(descriptor.coordinates_normalized());
    let info = descriptor.info(GpuArchitecture::Maxwell).unwrap();
    assert_eq!(info.gpu_address, 0xabcd_1234_5678);
    assert_eq!((info.width, info.height, info.depth_or_layers), (33, 19, 3));
    assert_eq!(
        (info.levels, info.samples_in_x, info.samples_in_y),
        (5, 1, 1)
    );
    assert_eq!(info.target, TextureTarget::Texture2D);
    assert_eq!(
        (info.gob_blocks_y, info.gob_blocks_z, info.gob_blocks_tile_x),
        (8, 2, 2)
    );
    assert!(!info.is_linear);
    assert_eq!(info.layer_stride, 0);
    assert_eq!(info.format.format, Format::R8G8B8A8Unorm);
    assert_eq!(
        info.swizzle,
        [
            SwizzleComponent::Red,
            SwizzleComponent::Green,
            SwizzleComponent::Blue,
            SwizzleComponent::Alpha
        ]
    );
    assert_eq!(info.invalid_format, None);
}

#[test]
fn format_lookup_handles_srgb_aliases_and_depth() {
    let rgba = lookup_texture_format(0x24908, true).unwrap();
    assert_eq!(rgba.format, Format::R8G8B8A8Srgb);
    let packed = lookup_texture_format(0x80024908, true).unwrap();
    assert_eq!(
        (packed.format, packed.bytes_per_block, packed.components),
        (Format::R32Uint, 4, 1)
    );
    let bc1 = lookup_texture_format(0x24924, false).unwrap();
    assert_eq!(
        (bc1.block_width, bc1.block_height, bc1.bytes_per_block),
        (4, 4, 8)
    );
    let packed_bc1 = lookup_texture_format(0x80024924, false).unwrap();
    assert_eq!(
        (
            packed_bc1.format,
            packed_bc1.block_width,
            packed_bc1.components
        ),
        (Format::R32G32Uint, 1, 2)
    );
    let depth = lookup_texture_format(0x80024a29, false).unwrap();
    assert_eq!(depth.format, Format::D24UnormS8Uint);
    assert!(lookup_texture_format(0x2491d, true).is_none());
    assert!(lookup_texture_format(0, false).is_none());
    let packed_rgb32 = lookup_texture_format(0x8007ff82, false).unwrap();
    assert_eq!(
        (
            packed_rgb32.format,
            packed_rgb32.bytes_per_block,
            packed_rgb32.components
        ),
        (Format::R32G32B32Float, 12, 3)
    );
}

#[test]
fn packed_descriptor_format_flag_survives_swizzle_decoding() {
    let words = descriptor(0x80024908, 1);
    let descriptor = TextureDescriptor::from_words(words);
    assert_eq!(descriptor.format_encoding(), 0x80024908);
    let info = descriptor.info(GpuArchitecture::Maxwell).unwrap();
    assert_eq!(info.format.format, Format::R32Uint);
    assert_eq!(info.format.components, 1);
    assert_eq!(
        info.swizzle,
        [
            SwizzleComponent::Red,
            SwizzleComponent::Green,
            SwizzleComponent::Blue,
            SwizzleComponent::Alpha
        ]
    );
}

#[test]
fn unknown_formats_report_errors_and_fall_back_to_rgba() {
    let mut words = descriptor(0x12345, 1);
    let info = TextureDescriptor::from_words(words)
        .info(GpuArchitecture::Maxwell)
        .unwrap();
    assert_eq!(info.format.format, Format::R8G8B8A8Unorm);
    assert_eq!(info.invalid_format, Some((0x12345, false)));
    words[1] = 0;
    words[2] &= !0xffff;
    assert_eq!(
        TextureDescriptor::from_words(words)
            .info(GpuArchitecture::Maxwell)
            .unwrap()
            .invalid_format,
        None
    );
    words[0] &= !0x8007ffff;
    words[1] = 1;
    assert_eq!(
        TextureDescriptor::from_words(words)
            .info(GpuArchitecture::Maxwell)
            .unwrap()
            .invalid_format,
        None
    );
}

#[test]
fn target_defaults_and_multisample_grid_follow_pool_geometry() {
    let mut words = descriptor(0x24908, 1);
    words[7] |= 2 << 8;
    let info = TextureDescriptor::from_words(words)
        .info(GpuArchitecture::Maxwell)
        .unwrap();
    assert_eq!(
        (
            info.width,
            info.height,
            info.samples_in_x,
            info.samples_in_y
        ),
        (66, 38, 2, 2)
    );
    assert_eq!(info.target, TextureTarget::Texture2DMultisample);
    words[4] = (words[4] & !(15 << 23)) | (2 << 23);
    let info = TextureDescriptor::from_words(words)
        .info(GpuArchitecture::Maxwell)
        .unwrap();
    assert_eq!(info.target, TextureTarget::Texture2D);
    assert_eq!((info.width, info.height), (33, 1));
    words[7] = (words[7] & !(15 << 8)) | (15 << 8);
    let info = TextureDescriptor::from_words(words)
        .info(GpuArchitecture::Maxwell)
        .unwrap();
    assert_eq!(info.target, TextureTarget::Texture3D);
    assert_eq!((info.samples_in_x, info.samples_in_y), (1, 1));
}

#[test]
fn array_and_cube_targets_decode_layer_counts() {
    for (target, expected_target, height, layers) in [
        (0, TextureTarget::Texture2D, 1, 1),
        (4, TextureTarget::Texture2DArray, 1, 3),
        (5, TextureTarget::Texture2DArray, 19, 3),
        (3, TextureTarget::Cubemap, 19, 6),
        (8, TextureTarget::CubemapArray, 19, 18),
        (9, TextureTarget::Texture2D, 1, 1),
    ] {
        let info = TextureDescriptor::from_words(descriptor(0x24908, target))
            .info(GpuArchitecture::Maxwell)
            .unwrap();
        assert_eq!(
            (info.target, info.height, info.layers()),
            (expected_target, height, layers)
        );
    }
}

#[test]
fn linear_and_buffer_metadata_skip_base_level_relocation() {
    let mut words = descriptor(0x24908, 1);
    words[2] = (words[2] & !(7 << 21)) | (2 << 21);
    words[3] = (10 << 28) | 66;
    words[7] = (1 << 4) | 3;
    let info = TextureDescriptor::from_words(words)
        .info(GpuArchitecture::Maxwell)
        .unwrap();
    assert!(info.is_linear);
    assert_eq!(info.stride, 2112);
    assert_eq!(
        (
            info.gpu_address,
            info.width,
            info.height,
            info.levels,
            info.layer_stride
        ),
        (0xabcd_1234_5678, 33, 19, 6, 0)
    );
    words[4] = (6 << 23) | 0xffff;
    words[3] = 0xffff;
    let info = TextureDescriptor::from_words(words)
        .info(GpuArchitecture::Maxwell)
        .unwrap();
    assert_eq!(info.target, TextureTarget::TextureBuffer);
    assert_eq!(info.width, 0);
    words[3] = 0x8000;
    assert_eq!(
        TextureDescriptor::from_words(words)
            .info(GpuArchitecture::Maxwell)
            .unwrap()
            .width,
        i32::MIN + 65536
    );
}

#[test]
fn depth_swizzle_selects_aspect_before_component_rewrite() {
    for (format, selected, mode, alpha) in [
        (0x24a29, 2, DepthStencilMode::Stencil, SwizzleComponent::Red),
        (0x24a29, 3, DepthStencilMode::Depth, SwizzleComponent::One),
        (0x7ffaf, 2, DepthStencilMode::Depth, SwizzleComponent::One),
        (0x7ffaf, 3, DepthStencilMode::Stencil, SwizzleComponent::Red),
    ] {
        let mut words = descriptor(format, 1);
        words[0] = format | (4 << 19) | (selected << 22) | (7 << 25) | (6 << 28);
        let info = TextureDescriptor::from_words(words)
            .info(GpuArchitecture::Maxwell)
            .unwrap();
        assert_eq!(info.depth_stencil_mode, mode);
        assert_eq!(
            info.swizzle,
            [
                SwizzleComponent::Red,
                SwizzleComponent::Red,
                SwizzleComponent::Red,
                alpha
            ]
        );
    }
}

#[test]
fn descriptor_byte_length_errors_are_explicit() {
    for length in [0, 1, 31, 33] {
        assert_eq!(
            TextureDescriptor::from_bytes(&vec![0; length]),
            Err(TextureDescriptorError::DescriptorSize { actual: length })
        );
    }
}

#[test]
fn restricted_mips_report_storage_admission_errors() {
    let mut words = descriptor(0x24908, 1);
    words[3] = (4 << 28) | (7 << 3);
    // Raw GOB metadata is available without constructing a storage layout.
    assert_eq!(
        TextureDescriptor::from_words(words)
            .info(GpuArchitecture::Maxwell)
            .unwrap()
            .gob_blocks_y,
        128
    );
    words[7] = 1 | (4 << 4);
    assert!(matches!(
        TextureDescriptor::from_words(words).info(GpuArchitecture::Maxwell),
        Err(TextureDescriptorError::Layout(
            jinnxd_texture::LayoutError::InvalidGeometry
        ))
    ));
    words = descriptor(0x7ff82, 1);
    words[7] = 1 | (4 << 4);
    assert!(matches!(
        TextureDescriptor::from_words(words).info(GpuArchitecture::Maxwell),
        Err(TextureDescriptorError::Layout(
            jinnxd_texture::LayoutError::UnsupportedGeometry
        ))
    ));
}

#[test]
fn selected_mip_uses_original_storage_offsets_and_layer_stride() {
    let mut words = descriptor(0x24908, 5);
    words[4] = 63 | (5 << 23);
    words[5] = 31 | (1 << 16);
    words[3] = (3 << 28) | (2 << 3);
    words[7] = 2 | (3 << 4);
    let info = TextureDescriptor::from_words(words)
        .info(GpuArchitecture::Maxwell)
        .unwrap();
    assert_eq!(
        (info.width, info.height, info.depth_or_layers, info.levels),
        (16, 8, 2, 2)
    );
    assert_eq!(info.layer_stride, 12288);
    assert_eq!(info.gpu_address, 0xabcd_1234_5678 + 10240);
    assert_eq!((info.gob_blocks_y, info.gob_blocks_z), (1, 1));
}

#[test]
fn mip_metadata_keeps_full_depth_and_rejects_reversed_spans() {
    let mut words = descriptor(0x24908, 2);
    words[4] = 63 | (2 << 23);
    words[5] = 31 | (15 << 16);
    words[3] = (4 << 28) | (2 << 3) | (3 << 6);
    words[7] = 4 | (4 << 4);
    let info = TextureDescriptor::from_words(words)
        .info(GpuArchitecture::Maxwell)
        .unwrap();
    assert_eq!((info.width, info.height, info.depth_or_layers), (4, 2, 1));
    // GOB dimensions use the full texture depth of 16, before mip reduction.
    assert_eq!(info.gob_blocks_z, 8);
    words[7] = 3 | (1 << 4);
    let info = TextureDescriptor::from_words(words)
        .info(GpuArchitecture::Maxwell)
        .unwrap();
    assert_eq!(info.levels, -1);
    assert!(matches!(
        info.layout_descriptor(),
        Err(TextureDescriptorError::Layout(_))
    ));
}

/// An Ampere block-linear header with every extended field set: address bit
/// 48, width bit 16, height bit 16 and depth bit 14 (`clc797tex.h`), and the
/// low address word's reserved bits below the 512-byte alignment.
fn ampere_block_linear() -> [u32; 8] {
    [
        0x24908 | (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28),
        0x1234_5600 | 0x1f,
        0x1_abcd | (3 << 21),
        (3 << 3) | (1 << 6),
        0x1_0001 | (1 << 17) | (1 << 18) | (2 << 23),
        2 | (3 << 16),
        0,
        0,
    ]
}

#[test]
fn ampere_headers_decode_their_extended_fields() {
    let ampere = GpuArchitecture::Ampere;
    let descriptor = TextureDescriptor::from_words(ampere_block_linear());
    assert_eq!(descriptor.gpu_address(ampere), 0x1_abcd_1234_5600);
    let info = descriptor.info(ampere).unwrap();
    assert_eq!(info.gpu_address, 0x1_abcd_1234_5600);
    assert_eq!(info.target, TextureTarget::Texture3D);
    assert_eq!(
        (info.width, info.height, info.depth_or_layers),
        (0x1_0002, 0x1_0003, 0x4004)
    );
    assert!(!info.is_linear);
    // A Maxwell header reads the same words with 16-bit fields.
    let maxwell = descriptor.info(GpuArchitecture::Maxwell).unwrap();
    assert_eq!(
        (maxwell.gpu_address, maxwell.width, maxwell.height),
        (0xabcd_1234_561f, 2, 3)
    );

    let mut pitch = ampere_block_linear();
    pitch[2] = (pitch[2] & !(7 << 21)) | (2 << 21);
    pitch[3] = 0x10;
    pitch[4] = 0xff | (1 << 17) | (1 << 23);
    let info = TextureDescriptor::from_words(pitch).info(ampere).unwrap();
    assert!(info.is_linear);
    assert_eq!(info.stride, (1 << 21) | (0x10 << 5));
    assert_eq!(info.gpu_address, 0x1_abcd_1234_5600);

    let mut buffer = ampere_block_linear();
    buffer[2] &= !(7 << 21);
    buffer[3] = 0x1;
    buffer[4] = 0xffff | (6 << 23);
    let info = TextureDescriptor::from_words(buffer).info(ampere).unwrap();
    assert_eq!(info.target, TextureTarget::TextureBuffer);
    assert_eq!(info.width, 0x2_0000);
    assert_eq!(info.gpu_address, 0x1_abcd_1234_561f);
}
