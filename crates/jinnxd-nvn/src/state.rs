//! State objects: plain values in the game's storage, packed as the driver packs them, which the
//! command buffer copies when they are bound and the executor decodes with the same fields. The
//! packing, enum values and defaults here are API facts of 53.311 and 53.312 (`release::family`).
use super::{
    entries::{Driver, Entry},
    fields::{Bits, u32_at, u64_at},
    guest::{self, Result},
};
use jinnxd_cpu::guest::HostCall;

/// `NVNcolorState`: one word.
pub(crate) mod color {
    use super::Bits;
    /// Bit `8 + index` enables blending for color target `index`.
    pub(crate) const BLEND_ENABLE_SHIFT: u32 = 8;
    pub(crate) const LOGIC_OP: Bits = Bits::new(0, 16, 8);
    pub(crate) const ALPHA_TEST: Bits = Bits::new(0, 24, 4);
    /// A logic op of copy and an alpha test that always passes.
    pub(crate) const DEFAULT: u64 = 0x0803_0000;
    pub(crate) const SIZE: usize = 4;
}
/// `NVNblendState`: two words.
pub(crate) mod blend {
    use super::Bits;
    pub(crate) const TARGET: Bits = Bits::new(0, 0, 3);
    pub(crate) const ADVANCED_MODE: Bits = Bits::new(0, 8, 6);
    pub(crate) const ADVANCED_OVERLAP: Bits = Bits::new(0, 16, 2);
    pub(crate) const ADVANCED_PREMULTIPLIED_SOURCE: Bits = Bits::new(0, 18, 1);
    pub(crate) const ADVANCED_NORMALIZED_DESTINATION: Bits = Bits::new(0, 19, 1);
    pub(crate) const COLOR_EQUATION: Bits = Bits::new(0, 24, 3);
    pub(crate) const ALPHA_EQUATION: Bits = Bits::new(0, 28, 3);
    pub(crate) const SOURCE_COLOR: Bits = Bits::new(4, 0, 7);
    pub(crate) const DESTINATION_COLOR: Bits = Bits::new(4, 8, 7);
    pub(crate) const SOURCE_ALPHA: Bits = Bits::new(4, 16, 7);
    pub(crate) const DESTINATION_ALPHA: Bits = Bits::new(4, 24, 7);
    /// Additive equations, `ONE` and `ZERO` factors, uncorrelated advanced overlap with a
    /// premultiplied source and a normalized destination.
    pub(crate) const DEFAULT: u64 = 0x0102_0102_110c_0000;
    pub(crate) const SIZE: usize = 8;
}
/// `NVNchannelMaskState`: four bits per color target, one per component from red to the
/// alpha component.
pub(crate) mod channel_mask {
    pub(crate) const BITS_PER_TARGET: u32 = 4;
    pub(crate) const DEFAULT: u64 = 0xffff_ffff;
    pub(crate) const SIZE: usize = 4;
}
/// `NVNdepthStencilState`: two words.
pub(crate) mod depth_stencil {
    use super::Bits;
    pub(crate) const DEPTH_TEST: Bits = Bits::new(0, 0, 1);
    pub(crate) const DEPTH_WRITE: Bits = Bits::new(0, 1, 1);
    pub(crate) const STENCIL_TEST: Bits = Bits::new(0, 2, 1);
    pub(crate) const DEPTH_FUNCTION: Bits = Bits::new(0, 4, 4);
    /// The stencil function and operations of a face, the back face's 16 bits higher.
    pub(crate) const FUNCTION_SHIFT: u32 = 0;
    pub(crate) const FAIL_SHIFT: u32 = 4;
    pub(crate) const DEPTH_PASS_SHIFT: u32 = 8;
    pub(crate) const DEPTH_FAIL_SHIFT: u32 = 12;
    pub(crate) const BACK_SHIFT: u32 = 16;
    pub(crate) const STENCIL_WORD: u32 = 4;
    /// Depth writes and `LESS`; stencil `ALWAYS` with `KEEP` operations on both faces.
    pub(crate) const DEFAULT: u64 = 0x1118_1118_0000_0022;
    pub(crate) const SIZE: usize = 8;
}
/// `NVNmultisampleState`: a word of flags and counts, then the sample locations.
pub(crate) mod multisample {
    use super::Bits;
    pub(crate) const ENABLE: Bits = Bits::new(0, 0, 1);
    pub(crate) const ALPHA_TO_COVERAGE: Bits = Bits::new(0, 1, 1);
    pub(crate) const ALPHA_TO_COVERAGE_DITHER: Bits = Bits::new(0, 2, 1);
    pub(crate) const SAMPLE_LOCATIONS: Bits = Bits::new(0, 3, 1);
    pub(crate) const SAMPLE_LOCATIONS_GRID: Bits = Bits::new(0, 4, 1);
    pub(crate) const SAMPLES: Bits = Bits::new(0, 8, 5);
    pub(crate) const COVERAGE_MODULATION: Bits = Bits::new(0, 13, 2);
    pub(crate) const RASTER_SAMPLES: Bits = Bits::new(0, 15, 5);
    pub(crate) const COVERAGE_TO_COLOR: Bits = Bits::new(0, 20, 1);
    pub(crate) const COVERAGE_TO_COLOR_OUTPUT: Bits = Bits::new(0, 21, 3);
    /// Multisampling and dithered alpha to coverage, every sample at its pixel's center.
    pub(crate) const DEFAULT_FLAGS: u64 = 5;
    pub(crate) const CENTERED_LOCATIONS: u64 = 0x8888_8888_8888_8888;
    pub(crate) const SIZE: usize = 0x18;
}
/// `NVNpolygonState`: one word.
pub(crate) mod polygon {
    use super::Bits;
    pub(crate) const CULL_FACE: Bits = Bits::new(0, 0, 2);
    pub(crate) const FRONT_FACE: Bits = Bits::new(0, 2, 1);
    pub(crate) const POLYGON_MODE: Bits = Bits::new(0, 3, 2);
    pub(crate) const OFFSET_ENABLES: Bits = Bits::new(0, 15, 4);
    /// Counter-clockwise front faces, filled.
    pub(crate) const DEFAULT: u64 = 0x14;
    pub(crate) const SIZE: usize = 4;
}
/// `NVNvertexAttribState`: one word.
pub(crate) mod vertex_attribute {
    use super::Bits;
    pub(crate) const STREAM: Bits = Bits::new(0, 0, 5);
    /// Set once a format is set: an attribute without one is disabled.
    pub(crate) const ENABLED: Bits = Bits::new(0, 6, 1);
    pub(crate) const OFFSET: Bits = Bits::new(0, 7, 14);
    pub(crate) const FORMAT: Bits = Bits::new(0, 21, 10);
    pub(crate) const SIZE: usize = 4;
}
/// `NVNvertexStreamState`: the stride, then the divisor.
pub(crate) mod vertex_stream {
    pub(crate) const STRIDE: u32 = 0;
    pub(crate) const DIVISOR: u32 = 4;
    pub(crate) const SIZE: usize = 8;
}

/// `NVN_FACE_FRONT` and `NVN_FACE_BACK`, the bits of an `NVNface`.
const FACE_FRONT: u64 = 1;
const FACE_BACK: u64 = 2;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnColorStateSetDefaults",
        Entry::defaults(0..4, &[(u32_at(0), color::DEFAULT)]),
    ),
    (
        "nvnColorStateSetBlendEnable",
        Entry::Call(color_set_blend_enable),
    ),
    (
        "nvnColorStateGetBlendEnable",
        Entry::Call(color_blend_enable),
    ),
    (
        "nvnColorStateSetLogicOp",
        Entry::set_bits(&[color::LOGIC_OP]),
    ),
    ("nvnColorStateGetLogicOp", Entry::get_bits(color::LOGIC_OP)),
    (
        "nvnColorStateSetAlphaTest",
        Entry::set_bits(&[color::ALPHA_TEST]),
    ),
    (
        "nvnColorStateGetAlphaTest",
        Entry::get_bits(color::ALPHA_TEST),
    ),
    (
        "nvnBlendStateSetDefaults",
        Entry::defaults(0..8, &[(u64_at(0), blend::DEFAULT)]),
    ),
    (
        "nvnBlendStateSetBlendTarget",
        Entry::set_bits(&[blend::TARGET]),
    ),
    (
        "nvnBlendStateGetBlendTarget",
        Entry::get_bits(blend::TARGET),
    ),
    (
        "nvnBlendStateSetBlendFunc",
        Entry::set_bits(&[
            blend::SOURCE_COLOR,
            blend::DESTINATION_COLOR,
            blend::SOURCE_ALPHA,
            blend::DESTINATION_ALPHA,
        ]),
    ),
    (
        "nvnBlendStateGetBlendFunc",
        Entry::get_bits_through(&[
            blend::SOURCE_COLOR,
            blend::DESTINATION_COLOR,
            blend::SOURCE_ALPHA,
            blend::DESTINATION_ALPHA,
        ]),
    ),
    (
        "nvnBlendStateSetBlendEquation",
        Entry::set_bits(&[blend::COLOR_EQUATION, blend::ALPHA_EQUATION]),
    ),
    (
        "nvnBlendStateGetBlendEquation",
        Entry::get_bits_through(&[blend::COLOR_EQUATION, blend::ALPHA_EQUATION]),
    ),
    (
        "nvnBlendStateSetAdvancedMode",
        Entry::set_bits(&[blend::ADVANCED_MODE]),
    ),
    (
        "nvnBlendStateGetAdvancedMode",
        Entry::get_bits(blend::ADVANCED_MODE),
    ),
    (
        "nvnBlendStateSetAdvancedOverlap",
        Entry::set_bits(&[blend::ADVANCED_OVERLAP]),
    ),
    (
        "nvnBlendStateGetAdvancedOverlap",
        Entry::get_bits(blend::ADVANCED_OVERLAP),
    ),
    (
        "nvnBlendStateSetAdvancedPremultipliedSrc",
        Entry::set_bits(&[blend::ADVANCED_PREMULTIPLIED_SOURCE]),
    ),
    (
        "nvnBlendStateGetAdvancedPremultipliedSrc",
        Entry::get_bits(blend::ADVANCED_PREMULTIPLIED_SOURCE),
    ),
    (
        "nvnBlendStateSetAdvancedNormalizedDst",
        Entry::set_bits(&[blend::ADVANCED_NORMALIZED_DESTINATION]),
    ),
    (
        "nvnBlendStateGetAdvancedNormalizedDst",
        Entry::get_bits(blend::ADVANCED_NORMALIZED_DESTINATION),
    ),
    (
        "nvnChannelMaskStateSetDefaults",
        Entry::defaults(0..4, &[(u32_at(0), channel_mask::DEFAULT)]),
    ),
    (
        "nvnChannelMaskStateSetChannelMask",
        Entry::Call(channel_mask_set),
    ),
    (
        "nvnChannelMaskStateGetChannelMask",
        Entry::Call(channel_mask),
    ),
    (
        "nvnDepthStencilStateSetDefaults",
        Entry::defaults(0..8, &[(u64_at(0), depth_stencil::DEFAULT)]),
    ),
    (
        "nvnDepthStencilStateSetDepthTestEnable",
        Entry::set_bits(&[depth_stencil::DEPTH_TEST]),
    ),
    (
        "nvnDepthStencilStateGetDepthTestEnable",
        Entry::get_bits(depth_stencil::DEPTH_TEST),
    ),
    (
        "nvnDepthStencilStateSetDepthWriteEnable",
        Entry::set_bits(&[depth_stencil::DEPTH_WRITE]),
    ),
    (
        "nvnDepthStencilStateGetDepthWriteEnable",
        Entry::get_bits(depth_stencil::DEPTH_WRITE),
    ),
    (
        "nvnDepthStencilStateSetStencilTestEnable",
        Entry::set_bits(&[depth_stencil::STENCIL_TEST]),
    ),
    (
        "nvnDepthStencilStateGetStencilTestEnable",
        Entry::get_bits(depth_stencil::STENCIL_TEST),
    ),
    (
        "nvnDepthStencilStateSetDepthFunc",
        Entry::set_bits(&[depth_stencil::DEPTH_FUNCTION]),
    ),
    (
        "nvnDepthStencilStateGetDepthFunc",
        Entry::get_bits(depth_stencil::DEPTH_FUNCTION),
    ),
    (
        "nvnDepthStencilStateSetStencilFunc",
        Entry::Call(stencil_set_function),
    ),
    (
        "nvnDepthStencilStateGetStencilFunc",
        Entry::Call(stencil_function),
    ),
    (
        "nvnDepthStencilStateSetStencilOp",
        Entry::Call(stencil_set_operations),
    ),
    (
        "nvnDepthStencilStateGetStencilOp",
        Entry::Call(stencil_operations),
    ),
    (
        "nvnMultisampleStateSetDefaults",
        Entry::Call(multisample_defaults),
    ),
    (
        "nvnMultisampleStateSetMultisampleEnable",
        Entry::set_bits(&[multisample::ENABLE]),
    ),
    (
        "nvnMultisampleStateGetMultisampleEnable",
        Entry::get_bits(multisample::ENABLE),
    ),
    (
        "nvnMultisampleStateSetAlphaToCoverageEnable",
        Entry::set_bits(&[multisample::ALPHA_TO_COVERAGE]),
    ),
    (
        "nvnMultisampleStateGetAlphaToCoverageEnable",
        Entry::get_bits(multisample::ALPHA_TO_COVERAGE),
    ),
    (
        "nvnMultisampleStateSetAlphaToCoverageDither",
        Entry::set_bits(&[multisample::ALPHA_TO_COVERAGE_DITHER]),
    ),
    (
        "nvnMultisampleStateGetAlphaToCoverageDither",
        Entry::get_bits(multisample::ALPHA_TO_COVERAGE_DITHER),
    ),
    (
        "nvnMultisampleStateSetSamples",
        Entry::set_bits(&[multisample::SAMPLES]),
    ),
    (
        "nvnMultisampleStateGetSamples",
        Entry::get_bits(multisample::SAMPLES),
    ),
    (
        "nvnMultisampleStateSetRasterSamples",
        Entry::set_bits(&[multisample::RASTER_SAMPLES]),
    ),
    (
        "nvnMultisampleStateGetRasterSamples",
        Entry::get_bits(multisample::RASTER_SAMPLES),
    ),
    (
        "nvnMultisampleStateSetCoverageModulationMode",
        Entry::set_bits(&[multisample::COVERAGE_MODULATION]),
    ),
    (
        "nvnMultisampleStateGetCoverageModulationMode",
        Entry::get_bits(multisample::COVERAGE_MODULATION),
    ),
    (
        "nvnMultisampleStateSetCoverageToColorEnable",
        Entry::set_bits(&[multisample::COVERAGE_TO_COLOR]),
    ),
    (
        "nvnMultisampleStateGetCoverageToColorEnable",
        Entry::get_bits(multisample::COVERAGE_TO_COLOR),
    ),
    (
        "nvnMultisampleStateSetCoverageToColorOutput",
        Entry::set_bits(&[multisample::COVERAGE_TO_COLOR_OUTPUT]),
    ),
    (
        "nvnMultisampleStateGetCoverageToColorOutput",
        Entry::get_bits(multisample::COVERAGE_TO_COLOR_OUTPUT),
    ),
    (
        "nvnMultisampleStateSetSampleLocationsEnable",
        Entry::set_bits(&[multisample::SAMPLE_LOCATIONS]),
    ),
    (
        "nvnMultisampleStateGetSampleLocationsEnable",
        Entry::get_bits(multisample::SAMPLE_LOCATIONS),
    ),
    (
        "nvnMultisampleStateSetSampleLocationsGridEnable",
        Entry::set_bits(&[multisample::SAMPLE_LOCATIONS_GRID]),
    ),
    (
        "nvnMultisampleStateGetSampleLocationsGridEnable",
        Entry::get_bits(multisample::SAMPLE_LOCATIONS_GRID),
    ),
    (
        "nvnPolygonStateSetDefaults",
        Entry::defaults(0..4, &[(u32_at(0), polygon::DEFAULT)]),
    ),
    (
        "nvnPolygonStateSetCullFace",
        Entry::set_bits(&[polygon::CULL_FACE]),
    ),
    (
        "nvnPolygonStateGetCullFace",
        Entry::get_bits(polygon::CULL_FACE),
    ),
    (
        "nvnPolygonStateSetFrontFace",
        Entry::set_bits(&[polygon::FRONT_FACE]),
    ),
    (
        "nvnPolygonStateGetFrontFace",
        Entry::get_bits(polygon::FRONT_FACE),
    ),
    (
        "nvnPolygonStateSetPolygonMode",
        Entry::set_bits(&[polygon::POLYGON_MODE]),
    ),
    (
        "nvnPolygonStateGetPolygonMode",
        Entry::get_bits(polygon::POLYGON_MODE),
    ),
    (
        "nvnPolygonStateSetPolygonOffsetEnables",
        Entry::set_bits(&[polygon::OFFSET_ENABLES]),
    ),
    (
        "nvnPolygonStateGetPolygonOffsetEnables",
        Entry::get_bits(polygon::OFFSET_ENABLES),
    ),
    (
        "nvnVertexAttribStateSetDefaults",
        Entry::defaults(0..4, &[]),
    ),
    (
        "nvnVertexAttribStateSetFormat",
        Entry::Call(attribute_set_format),
    ),
    (
        "nvnVertexAttribStateGetFormat",
        Entry::Call(attribute_format),
    ),
    (
        "nvnVertexAttribStateSetStreamIndex",
        Entry::set_bits(&[vertex_attribute::STREAM]),
    ),
    (
        "nvnVertexAttribStateGetStreamIndex",
        Entry::get_bits(vertex_attribute::STREAM),
    ),
    (
        "nvnVertexStreamStateSetDefaults",
        Entry::defaults(0..8, &[]),
    ),
    (
        "nvnVertexStreamStateSetStride",
        Entry::set(&[u32_at(vertex_stream::STRIDE)]),
    ),
    (
        "nvnVertexStreamStateGetStride",
        Entry::get(u32_at(vertex_stream::STRIDE)),
    ),
    (
        "nvnVertexStreamStateSetDivisor",
        Entry::set(&[u32_at(vertex_stream::DIVISOR)]),
    ),
    (
        "nvnVertexStreamStateGetDivisor",
        Entry::get(u32_at(vertex_stream::DIVISOR)),
    ),
];

/// Changes the word at `offset` of the state object in `x0`.
fn update_word(call: &mut HostCall<'_>, offset: u32, change: impl FnOnce(u32) -> u32) -> Result {
    Driver::enter(call);
    let address = guest::argument(call, 0) + u64::from(offset);
    let word = guest::read_u32(call, address)?;
    guest::write_u32(call, address, change(word))
}
fn read_word(call: &mut HostCall<'_>, offset: u32) -> Result<u32> {
    Driver::enter(call);
    let address = guest::argument(call, 0) + u64::from(offset);
    guest::read_u32(call, address)
}

/// `nvnColorStateSetBlendEnable(state, index, enable)`.
fn color_set_blend_enable(call: &mut HostCall<'_>) -> Result {
    let [_, index, enable] = guest::arguments(call);
    let bit = Bits::new(0, color::BLEND_ENABLE_SHIFT + (index as u32 & 7), 1);
    update_word(call, 0, |word| bit.with(word, enable))
}
fn color_blend_enable(call: &mut HostCall<'_>) -> Result {
    let index = guest::argument(call, 1) as u32 & 7;
    let word = read_word(call, 0)?;
    let bit = Bits::new(0, color::BLEND_ENABLE_SHIFT + index, 1);
    guest::set_result(call, bit.of(word).into());
    Ok(())
}

/// The four bits of color target `index`'s channel mask.
fn channel_bits(index: u64, channel: u32) -> Bits {
    Bits::new(
        0,
        (index as u32 & 7) * channel_mask::BITS_PER_TARGET + channel,
        1,
    )
}
/// `nvnChannelMaskStateSetChannelMask(state, index, r, g, b, a)`.
fn channel_mask_set(call: &mut HostCall<'_>) -> Result {
    let [_, index, red, green, blue, alpha] = guest::arguments(call);
    update_word(call, 0, |word| {
        [red, green, blue, alpha]
            .into_iter()
            .zip(0..)
            .fold(word, |word, (value, channel)| {
                channel_bits(index, channel).with(word, value)
            })
    })
}
fn channel_mask(call: &mut HostCall<'_>) -> Result {
    let [_, index, red, green, blue, alpha] = guest::arguments(call);
    let word = read_word(call, 0)?;
    for (target, channel) in [red, green, blue, alpha].into_iter().zip(0..) {
        let value = channel_bits(index, channel).of(word) as u8;
        guest::write(call, target, &[value])?;
    }
    Ok(())
}

/// A stencil field of the back face when `back`, of the front face otherwise.
fn stencil_bits(shift: u32, back: bool) -> Bits {
    let face = if back { depth_stencil::BACK_SHIFT } else { 0 };
    Bits::new(depth_stencil::STENCIL_WORD, shift + face, 4)
}
/// Sets the fields `shifts` of each face in `face` to `values`.
fn stencil_set(call: &mut HostCall<'_>, shifts: &[u32], values: &[u64]) -> Result {
    let face = guest::argument(call, 1);
    update_word(call, depth_stencil::STENCIL_WORD, |mut word| {
        for (back, selected) in [(false, FACE_FRONT), (true, FACE_BACK)] {
            if face & selected == 0 {
                continue;
            }
            for (&shift, &value) in shifts.iter().zip(values) {
                word = stencil_bits(shift, back).with(word, value);
            }
        }
        word
    })
}
/// `nvnDepthStencilStateSetStencilFunc(state, face, func)`.
fn stencil_set_function(call: &mut HostCall<'_>) -> Result {
    let function = guest::argument(call, 2);
    stencil_set(call, &[depth_stencil::FUNCTION_SHIFT], &[function])
}
/// `nvnDepthStencilStateSetStencilOp(state, face, fail, depthFail, depthPass)`.
fn stencil_set_operations(call: &mut HostCall<'_>) -> Result {
    let [_, _, fail, depth_fail, depth_pass] = guest::arguments(call);
    stencil_set(
        call,
        &[
            depth_stencil::FAIL_SHIFT,
            depth_stencil::DEPTH_FAIL_SHIFT,
            depth_stencil::DEPTH_PASS_SHIFT,
        ],
        &[fail, depth_fail, depth_pass],
    )
}
/// The getters read the back face for `NVN_FACE_BACK` and the front face otherwise.
fn stencil_function(call: &mut HostCall<'_>) -> Result {
    let back = guest::argument(call, 1) == FACE_BACK;
    let word = read_word(call, depth_stencil::STENCIL_WORD)?;
    let value = stencil_bits(depth_stencil::FUNCTION_SHIFT, back).of(word);
    guest::set_result(call, value.into());
    Ok(())
}
fn stencil_operations(call: &mut HostCall<'_>) -> Result {
    let [_, face, fail, depth_fail, depth_pass] = guest::arguments(call);
    let back = face == FACE_BACK;
    let word = read_word(call, depth_stencil::STENCIL_WORD)?;
    for (target, shift) in [
        (fail, depth_stencil::FAIL_SHIFT),
        (depth_fail, depth_stencil::DEPTH_FAIL_SHIFT),
        (depth_pass, depth_stencil::DEPTH_PASS_SHIFT),
    ] {
        guest::write_u32(call, target, stencil_bits(shift, back).of(word))?;
    }
    Ok(())
}

fn multisample_defaults(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let state = guest::argument(call, 0);
    let mut bytes = [0u8; multisample::SIZE];
    bytes[..4].copy_from_slice(&(multisample::DEFAULT_FLAGS as u32).to_le_bytes());
    bytes[4..12].copy_from_slice(&multisample::CENTERED_LOCATIONS.to_le_bytes());
    bytes[12..20].copy_from_slice(&multisample::CENTERED_LOCATIONS.to_le_bytes());
    guest::write(call, state, &bytes)
}

/// `nvnVertexAttribStateSetFormat(state, format, relativeOffset)`, which enables the attribute.
fn attribute_set_format(call: &mut HostCall<'_>) -> Result {
    let [_, format, offset] = guest::arguments(call);
    update_word(call, 0, |word| {
        let word = vertex_attribute::FORMAT.with(word, format);
        let word = vertex_attribute::OFFSET.with(word, offset);
        vertex_attribute::ENABLED.with(word, 1)
    })
}
/// `nvnVertexAttribStateGetFormat(state, format, relativeOffset)`; the offset is a `ptrdiff_t`.
fn attribute_format(call: &mut HostCall<'_>) -> Result {
    let [_, format, offset] = guest::arguments(call);
    let word = read_word(call, 0)?;
    guest::write_u32(call, format, vertex_attribute::FORMAT.of(word))?;
    guest::write_u64(call, offset, vertex_attribute::OFFSET.of(word).into())
}
