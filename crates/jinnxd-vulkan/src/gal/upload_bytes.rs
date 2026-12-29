//! Host bytes of texture uploads.
use std::{ops::Deref, sync::Arc};

/// Bytes a texture upload reads, shared by reference count between the
/// upload commands and whatever keeps them for later uploads. The bytes are
/// a boxed slice behind the count, so any boxed allocation, including a
/// fallible zeroed one, becomes shared bytes without a copy.
#[derive(Clone)]
pub struct UploadBytes(Arc<Box<[u8]>>);

impl From<Box<[u8]>> for UploadBytes {
    fn from(bytes: Box<[u8]>) -> Self {
        Self(Arc::new(bytes))
    }
}

/// Copies only when `bytes` has spare capacity, which the box gives back.
impl From<Vec<u8>> for UploadBytes {
    fn from(bytes: Vec<u8>) -> Self {
        bytes.into_boxed_slice().into()
    }
}

impl Deref for UploadBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}
