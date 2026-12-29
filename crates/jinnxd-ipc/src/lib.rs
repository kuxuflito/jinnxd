//! Checked IPC framing over borrowed host buffers.
//!
//! Handles, process IDs, object IDs and descriptor addresses are numeric wire
//! fields. Kernel ownership, mapping and service acceptance belong to callers.
#![forbid(unsafe_code)]

mod buffers;
mod cmif;
mod hipc;
mod reply;
pub mod result;
mod result_names;
mod service;
pub mod sm;
pub use buffers::*;
pub use cmif::*;
pub use hipc::*;
pub use reply::*;
pub use service::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    Truncated {
        offset: usize,
        required: usize,
        available: usize,
    },
    InvalidLayout,
    FieldOutOfRange(&'static str),
    OutputTooSmall {
        required: usize,
        available: usize,
    },
}
impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated {
                offset,
                required,
                available,
            } => write!(
                f,
                "truncated field at byte {offset}: requires {required} bytes, {available} available"
            ),
            Self::InvalidLayout => f.write_str("invalid IPC layout"),
            Self::FieldOutOfRange(field) => write!(f, "IPC field out of range: {field}"),
            Self::OutputTooSmall {
                required,
                available,
            } => write!(f, "reply requires {required} bytes, {available} available"),
        }
    }
}
impl std::error::Error for WireError {}
