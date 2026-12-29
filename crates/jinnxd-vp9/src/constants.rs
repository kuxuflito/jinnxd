//! Decoder constants: block and frame geometry, token and motion vector
//! entropy coding, interpolation filters, segmentation and quantization.

pub(crate) const MAX_MB_PLANE: usize = 3;
/// Extra pixels a subpixel filter reads around a block.
pub(crate) const INTERP_EXTEND: i32 = 4;
/// Segmentation maps of the current and previous frame.
pub(crate) const NUM_PING_PONG_BUFFERS: usize = 2;

// Reference frames, as stored in `ModeInfo::ref_frame`.
pub(crate) const NONE_FRAME: i8 = -1;
pub(crate) const INTRA_FRAME: i8 = 0;
pub(crate) const LAST_FRAME: i8 = 1;
pub(crate) const GOLDEN_FRAME: i8 = 2;
pub(crate) const ALTREF_FRAME: i8 = 3;
pub(crate) const REFS_PER_FRAME: usize = 3;

pub(crate) const MI_SIZE_LOG2: i32 = 3;
pub(crate) const MI_BLOCK_SIZE_LOG2: i32 = 6 - MI_SIZE_LOG2;
/// Pixels per mode-info unit.
pub(crate) const MI_SIZE: i32 = 1 << MI_SIZE_LOG2;
/// Mode-info units per 64x64 superblock.
pub(crate) const MI_BLOCK_SIZE: i32 = 1 << MI_BLOCK_SIZE_LOG2;
pub(crate) const MI_MASK: i32 = MI_BLOCK_SIZE - 1;

pub(crate) const MAX_MV_REF_CANDIDATES: usize = 2;

// Interpolation filters; `SWITCHABLE` selects one per block.
pub(crate) const EIGHT_TAP: u8 = 0;
pub(crate) const EIGHT_TAP_SMOOTH: u8 = 1;
pub(crate) const EIGHT_TAP_SHARP: u8 = 2;
pub(crate) const SWITCHABLE_FILTERS: u8 = 3;
pub(crate) const BILINEAR: u8 = 3;
pub(crate) const SWITCHABLE: u8 = 4;

const MV_IN_USE_BITS: i32 = 14;
pub(crate) const MV_UPP: i32 = (1 << MV_IN_USE_BITS) - 1;
pub(crate) const MV_LOW: i32 = -(1 << MV_IN_USE_BITS);

// Motion vector coding.
pub(crate) const CLASS0_BITS: i32 = 1;
pub(crate) const CLASS0_SIZE: i32 = 1 << CLASS0_BITS;

// Coefficient tokens.
pub(crate) const PIVOT_NODE: usize = 2;

pub(crate) const CAT1_MIN_VAL: i32 = 5;
pub(crate) const CAT2_MIN_VAL: i32 = 7;
pub(crate) const CAT3_MIN_VAL: i32 = 11;
pub(crate) const CAT4_MIN_VAL: i32 = 19;
pub(crate) const CAT5_MIN_VAL: i32 = 35;
pub(crate) const CAT6_MIN_VAL: i32 = 67;

pub(crate) const SEGMENT_ABSDATA: u8 = 1;
pub(crate) const MAX_SEGMENTS: usize = 8;

/// Probability models per block size.
pub(crate) const PARTITION_PLOFFSET: usize = 4;

// Subpixel interpolation.
pub(crate) const FILTER_BITS: i32 = 7;
pub(crate) const SUBPEL_BITS: i32 = 4;
pub(crate) const SUBPEL_MASK: i32 = (1 << SUBPEL_BITS) - 1;
pub(crate) const SUBPEL_SHIFTS: i32 = 1 << SUBPEL_BITS;
pub(crate) const SUBPEL_TAPS: usize = 8;

pub(crate) const MAX_Q: i32 = 255;
