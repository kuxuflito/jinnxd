//! Register-to-group lookup: each write marks the affected state groups dirty.

/// The size of the 3D engine's register file.
pub(crate) const REGISTER_BYTES: usize = 0x3800;

/// The render-state groups of `threed_state`, in the low 16 bits.
pub(crate) const RENDER_STATE: u32 = 0xffff;
pub(crate) const SHADER_CODE: u32 = 1 << 16;
/// Specialization state: framebuffer output types, viewport depth and
/// swizzle, transform-feedback declarations and the other graphics state the
/// shader depends on.
pub(crate) const SHADER_GRAPHICS: u32 = 1 << 17;
/// Texture and sampler pools, sampler index and texture buffer slot.
pub(crate) const SHADER_POOL: u32 = 1 << 18;
pub(crate) const VERTEX_ATTRIBUTES: u32 = 1 << 19;
pub(crate) const RENDER_TARGETS: u32 = 1 << 20;
pub(crate) const VERTEX_BUFFERS: u32 = 1 << 21;
pub(crate) const INDEX_BUFFER: u32 = 1 << 22;
pub(crate) const FEEDBACK: u32 = 1 << 23;
pub(crate) const ADVANCED_BLEND: u32 = 1 << 24;
/// Inline draw methods that change the vertex buffer range.
pub(crate) const VERTEX_BUFFER_DRAW: u32 = 1 << 25;
/// Inline indexed draw methods that change the index buffer range.
pub(crate) const INDEX_BUFFER_DRAW: u32 = 1 << 26;
/// The groups a write marks even when it leaves the register value unchanged.
pub(crate) const ANY_WRITE: u32 = VERTEX_BUFFER_DRAW | INDEX_BUFFER_DRAW;

const REGISTER_COUNT: usize = REGISTER_BYTES / 4;

static REGISTER_GROUPS: [u32; REGISTER_COUNT] = {
    let mut table = [0; REGISTER_COUNT];
    let mut index = 0;
    while index < REGISTER_COUNT {
        table[index] = groups(index as u32 * 4);
        index += 1;
    }
    table
};

/// The state groups of the register at `offset`, a validated register
/// offset.
pub(crate) fn register_groups(offset: u32) -> u32 {
    REGISTER_GROUPS[offset as usize / 4]
}

const fn groups(offset: u32) -> u32 {
    let mut groups = crate::threed_state::render_state_groups(offset) as u32;
    if matches!(offset, 0x1608..=0x160c | 0x2000..=0x217c) {
        groups |= SHADER_CODE;
    }
    if matches!(
        offset,
        0x210
            | 0x320
            | 0x744
            | 0x121c
            | 0x12e0
            | 0x12e4
            | 0x12ec
            | 0x1310
            | 0x1314
            | 0x13ac
            | 0x1518
            | 0x153c
            | 0x1910
            | 0x192c
            | 0xd7c
            | 0x700..=0x73c
            | 0x800..=0xcfc
            | 0x1160..=0x11dc
            | 0x1330..=0x137c
            | 0x1e00..=0x1efc
            | 0x2800..=0x29fc
    ) {
        groups |= SHADER_GRAPHICS;
    }
    if matches!(
        offset,
        0x1234 | 0x155c | 0x1560 | 0x1564 | 0x1574 | 0x1578 | 0x157c | 0x2608
    ) {
        groups |= SHADER_POOL;
    }
    if matches!(offset, 0x1160..=0x11dc) {
        groups |= VERTEX_ATTRIBUTES;
    }
    if matches!(
        offset,
        0x800..=0x9fc | 0xfe0..=0xff0 | 0x121c | 0x1228..=0x1230 | 0x1538
    ) {
        groups |= RENDER_TARGETS;
    }
    if matches!(
        offset,
        0x600..=0x67c | 0xd74 | 0xd78 | 0x1880..=0x18bc | 0x1c00..=0x1cfc | 0x1f00..=0x1f7c
    ) {
        groups |= VERTEX_BUFFERS;
    }
    // Ampere sizes vertex streams at 0x600 and the index buffer at 0x238,
    // registers that Maxwell leaves unused; Maxwell limits vertex streams
    // with end addresses at 0x1f00.
    if matches!(offset, 0x238 | 0x23c | 0x17c8..=0x17e0) {
        groups |= INDEX_BUFFER;
    }
    if matches!(offset, 0x380..=0x3fc) {
        groups |= FEEDBACK;
    }
    if matches!(
        offset,
        0xdd0 | 0xdd4 | 0x134c | 0x1350 | 0x1358 | 0x1480..=0x14fc
    ) {
        groups |= ADVANCED_BLEND;
    }
    if matches!(offset, 0x1214 | 0x1218) {
        groups |= VERTEX_BUFFER_DRAW;
    }
    if matches!(offset, 0x17e4..=0x17f8) {
        groups |= INDEX_BUFFER_DRAW;
    }
    groups
}
