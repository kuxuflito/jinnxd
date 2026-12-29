//! Bounds-checked views of content metadata. Unknown tags remain available to callers.
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetadataError {
    Truncated,
    InvalidLayout,
    InvalidCompression,
    ResourceLimit,
}
impl fmt::Display for MetadataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "content metadata: {self:?}")
    }
}
impl std::error::Error for MetadataError {}

pub(crate) fn bytes(data: &[u8], offset: usize, size: usize) -> Result<&[u8], MetadataError> {
    data.get(
        offset
            ..offset
                .checked_add(size)
                .ok_or(MetadataError::InvalidLayout)?,
    )
    .ok_or(MetadataError::Truncated)
}
pub(crate) fn u16_at(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap())
}
pub(crate) fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}
pub(crate) fn u64_at(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}
pub(crate) fn string(data: &[u8]) -> String {
    String::from_utf8_lossy(&data[..data.iter().position(|&b| b == 0).unwrap_or(data.len())])
        .into_owned()
}
