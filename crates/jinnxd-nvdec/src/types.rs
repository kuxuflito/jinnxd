//! The codec selector register.

/// Codec selected by `SetApplicationId`. The device decodes H.264, VP8 and
/// VP9 and logs an error for every other value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplicationId {
    Mpeg,
    Vc1,
    H264,
    Mpeg4,
    Vp8,
    Hevc,
    Vp9,
    HevcParser,
}

impl ApplicationId {
    pub fn from_register(value: u32) -> Option<Self> {
        Some(match value {
            1 => Self::Mpeg,
            2 => Self::Vc1,
            3 => Self::H264,
            4 => Self::Mpeg4,
            5 => Self::Vp8,
            7 => Self::Hevc,
            9 => Self::Vp9,
            12 => Self::HevcParser,
            _ => return None,
        })
    }
}
