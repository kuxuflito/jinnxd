//! Enumerations and small value types shared by the decoder stages.
//!
//! The enumerations the decoder indexes tables and probability arrays with
//! follow the VP9 specification's order.

use std::fmt;

/// Block size of a partition; `Invalid` marks impossible split/subsampling results.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum BlockSize {
    #[default]
    Block4x4,
    Block4x8,
    Block8x4,
    Block8x8,
    Block8x16,
    Block16x8,
    Block16x16,
    Block16x32,
    Block32x16,
    Block32x32,
    Block32x64,
    Block64x32,
    Block64x64,
    Invalid,
}

/// Intra prediction modes followed by the inter modes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum PredictionMode {
    #[default]
    DcPred,
    VPred,
    HPred,
    D45Pred,
    D135Pred,
    D117Pred,
    D153Pred,
    D207Pred,
    D63Pred,
    TmPred,
    NearestMv,
    NearMv,
    ZeroMv,
    NewMv,
}

impl PredictionMode {
    const ALL: [Self; 14] = [
        Self::DcPred,
        Self::VPred,
        Self::HPred,
        Self::D45Pred,
        Self::D135Pred,
        Self::D117Pred,
        Self::D153Pred,
        Self::D207Pred,
        Self::D63Pred,
        Self::TmPred,
        Self::NearestMv,
        Self::NearMv,
        Self::ZeroMv,
        Self::NewMv,
    ];

    /// The mode with discriminant `value`, as tree decoding produces it.
    pub(crate) fn from_index(value: usize) -> Option<Self> {
        Self::ALL.get(value).copied()
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum PartitionType {
    #[default]
    None,
    Horz,
    Vert,
    Split,
}

impl PartitionType {
    /// The partition with discriminant `value`, as tree decoding produces it.
    pub(crate) fn from_index(value: usize) -> Option<Self> {
        [Self::None, Self::Horz, Self::Vert, Self::Split]
            .get(value)
            .copied()
    }
}

/// Which motion vector components are nonzero.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum MvJointType {
    /// Both components zero.
    #[default]
    Zero,
    /// Horizontal nonzero, vertical zero.
    Hnzvz,
    /// Horizontal zero, vertical nonzero.
    Hzvnz,
    /// Both components nonzero.
    Hnzvnz,
}

impl MvJointType {
    pub(crate) fn is_vertical(self) -> bool {
        matches!(self, Self::Hzvnz | Self::Hnzvnz)
    }

    pub(crate) fn is_horizontal(self) -> bool {
        matches!(self, Self::Hnzvz | Self::Hnzvnz)
    }
}

/// Inter mode context derived from the neighboring reference blocks.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MotionVectorContext {
    BothZero = 0,
    ZeroPlusPredicted = 1,
    BothPredicted = 2,
    NewPlusNonIntra = 3,
    BothNew = 4,
    IntraPlusNonIntra = 5,
    BothIntra = 6,
    InvalidCase = 9,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum FrameType {
    #[default]
    Key,
    Inter,
}

/// Per-segment features.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SegLvlFeature {
    /// Alternate quantizer.
    AltQ,
    /// Alternate loop filter level.
    AltLf,
    /// Fixed reference frame.
    RefFrame,
    /// Skip with a zero motion vector.
    Skip,
}

/// Row/column offset in mode-info units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Position {
    pub row: i32,
    pub col: i32,
}

/// Above and left partition context bits written after a block is decoded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct PartitionContextPair {
    pub(crate) above: i8,
    pub left: i8,
}

/// Codec status codes for bitstream, allocation, callback and parameter
/// failures, named after libvpx's `vpx_codec_err_t`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum CodecErr {
    #[default]
    Ok,
    MemError,
    UnsupBitstream,
    CorruptFrame,
    InvalidParam,
}

/// A codec failure: its status and message, including invalid parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InternalError {
    pub code: CodecErr,
    pub message: &'static str,
}

impl fmt::Display for InternalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}

impl std::error::Error for InternalError {}
