//! The 3D registers a macro can observe that the 3D engine sets itself,
//! besides storing method writes. The engine and the GPU front's register
//! mirror both apply them, so a macro that runs ahead of the engine reads
//! the values the engine will hold. It also names the 3D registers that
//! macro operations write.
use crate::threed_callbacks::{WriteCallback, register_callback};
use crate::{RegisterError, RegisterState, ThreedError};

/// Draw parameter registers a macro draw sets for its draw: the vertex
/// offset of indexed draws and the first instance.
pub(crate) const VERTEX_OFFSET: u32 = 0x1434;
pub(crate) const FIRST_INSTANCE: u32 = 0x1438;
/// `SET_VERTEX_ID_BASE`, which the indexed instanced draw macros set to the
/// vertex offset for their draws and reset with it. jinnxd does not read it.
pub(crate) const VERTEX_ID_BASE: u32 = 0x1118;
/// The first index and the index count of an indexed draw.
pub(crate) const FIRST_INDEX: u32 = 0x17dc;
pub(crate) const INDEX_COUNT: u32 = 0x17e0;
/// The selected uniform buffer's size and its address's high and low words.
pub(crate) const UNIFORM_BUFFER_SIZE: u32 = 0x2380;
pub(crate) const UNIFORM_BUFFER_ADDRESS_HIGH: u32 = 0x2384;
pub(crate) const UNIFORM_BUFFER_ADDRESS_LOW: u32 = 0x2388;
/// The uniform buffer write offset, which each uniform word advances.
pub(crate) const UNIFORM_BUFFER_OFFSET: u32 = 0x238c;
/// The first uniform word method; each one writes at the write offset.
pub(crate) const UNIFORM_BUFFER_DATA: u32 = 0x2390;
/// The first stage's `BIND_GROUP_CONSTANT_BUFFER`; stages are
/// [`BIND_CONSTANT_BUFFER_STRIDE`] apart.
pub(crate) const BIND_CONSTANT_BUFFER: u32 = 0x2410;
pub(crate) const BIND_CONSTANT_BUFFER_STRIDE: u32 = 0x20;
/// The register the falcon method sets.
const FALCON: u32 = 0x3400;
/// The render condition register, which macros read as zero.
pub(crate) const RENDER_CONDITION: u32 = 0x1558;
/// `SET_RENDER_ENABLE_OVERRIDE`, whose values are
/// [`render_enable_override`] modes.
pub(crate) const RENDER_ENABLE_OVERRIDE: u32 = 0x1944;
/// The render conditions that always and never render.
const CONDITION_TRUE: u32 = 1;
const CONDITION_FALSE: u32 = 0;

/// The modes of `SET_RENDER_ENABLE_OVERRIDE`, a method of the 3D, compute,
/// inline-to-memory and 2D classes alike.
pub(crate) mod render_enable_override {
    /// Use the render condition.
    pub(crate) const USE_RENDER_CONDITION: u32 = 0;
    pub(crate) const ALWAYS_RENDER: u32 = 1;
    pub(crate) const NEVER_RENDER: u32 = 2;

    /// Whether `mode` renders for a class that admits only the render
    /// condition that always renders: it uses that condition or always
    /// renders.
    pub(crate) fn renders_unconditioned(mode: u32) -> bool {
        matches!(mode, USE_RENDER_CONDITION | ALWAYS_RENDER)
    }
}

/// A 3D channel's registers before its first method.
pub(crate) fn reset() -> RegisterState {
    let mut registers = RegisterState::new(crate::threed_dirty::REGISTER_BYTES, 0x124);
    registers.set_internal(RENDER_CONDITION, 1).unwrap();
    for offset in [0xfbc, 0xfc0, 0xfc4, 0xfc8] {
        registers.set_internal(offset, 0xffff).unwrap();
    }
    registers
}

/// A 3D channel's registers with the values its driver initializes.
pub(crate) fn initialized() -> RegisterState {
    let mut registers = reset();
    crate::threed_defaults::initialize(&mut registers);
    registers
}

/// The value a macro reads at `offset`.
pub(crate) fn read(registers: &RegisterState, offset: u32) -> Result<u32, RegisterError> {
    if offset == RENDER_CONDITION {
        return Ok(0);
    }
    registers.read(offset)
}

/// The render condition draws and clears evaluate: the override's when it
/// overrides `SET_RENDER_ENABLE_C`, otherwise the render condition.
pub(crate) fn effective_render_condition(registers: &RegisterState) -> Result<u32, RegisterError> {
    Ok(match registers.read(RENDER_ENABLE_OVERRIDE)? {
        render_enable_override::ALWAYS_RENDER => CONDITION_TRUE,
        render_enable_override::NEVER_RENDER => CONDITION_FALSE,
        _ => registers.read(RENDER_CONDITION)?,
    })
}

/// Whether a draw under render condition `condition` is enabled, when the
/// condition does not depend on guest memory.
pub(crate) fn constant_render_condition(condition: u32) -> Option<bool> {
    match condition {
        0 => Some(false),
        1 | 5.. => Some(true),
        _ => None,
    }
}

/// Advances the uniform buffer write offset past `bytes` of uniform data.
pub(crate) fn advance_uniform_offset(
    registers: &mut RegisterState,
    bytes: u32,
) -> Result<(), RegisterError> {
    let offset = registers.read(UNIFORM_BUFFER_OFFSET)?;
    registers.set_internal(UNIFORM_BUFFER_OFFSET, offset.wrapping_add(bytes))
}

/// The register that the falcon method (0x2310) sets.
pub(crate) fn set_falcon(registers: &mut RegisterState) -> Result<(), RegisterError> {
    registers.set_internal(FALCON, 1)
}

/// The registers whose write callbacks change register `offset`: the uniform
/// data registers advance the uniform buffer offset, and the falcon method
/// sets its register.
pub(crate) fn changed_by_writes_to(offset: u32) -> impl Iterator<Item = u32> {
    let callback = match offset {
        UNIFORM_BUFFER_OFFSET => Some(WriteCallback::UniformBufferUpdate),
        FALCON => Some(WriteCallback::SetFalcon04),
        _ => None,
    };
    callback.into_iter().flat_map(|callback| {
        (0..crate::threed_dirty::REGISTER_BYTES as u32)
            .step_by(4)
            .filter(move |&register| register_callback(register) == Some(callback))
    })
}

/// The register write that selects the shader offset of `stage`.
pub(crate) fn shader_offset_write(stage: u32, offset: u32) -> Result<(u32, u32), ThreedError> {
    if stage >= 6 {
        return Err(ThreedError::Invalid("invalid guest shader index"));
    }
    Ok((0x2004 + stage * 64, offset))
}

/// The register writes that select the index buffer.
pub(crate) fn index_buffer_writes(address: u64, index_type: u32) -> [(u32, u32); 3] {
    [
        (0x17c8, (address >> 32) as u32),
        (0x17cc, address as u32),
        (0x17d8, index_type),
    ]
}

/// The register writes that select the uniform buffer and, optionally, its
/// write offset.
pub(crate) fn uniform_buffer_writes(
    size: u32,
    address: u64,
    offset: Option<u32>,
) -> impl Iterator<Item = (u32, u32)> {
    [
        (UNIFORM_BUFFER_SIZE, size),
        (UNIFORM_BUFFER_ADDRESS_HIGH, (address >> 32) as u32),
        (UNIFORM_BUFFER_ADDRESS_LOW, address as u32),
    ]
    .into_iter()
    .chain(offset.map(|offset| (UNIFORM_BUFFER_OFFSET, offset)))
}

/// The register writes of eight render targets' blend enables.
pub(crate) fn blend_enable_writes(values: [u32; 8]) -> [(u32, u32); 8] {
    std::array::from_fn(|index| (0x1360 + index as u32 * 4, values[index]))
}

/// The register writes of eight render targets' color masks; none while the
/// shadow RAM replays, since the bulk operation replays the live masks.
pub(crate) fn color_mask_writes(
    registers: &RegisterState,
    values: [u32; 8],
) -> Option<[(u32, u32); 8]> {
    (registers.shadow_control() != 3)
        .then(|| std::array::from_fn(|index| (0x1a00 + index as u32 * 4, values[index])))
}
