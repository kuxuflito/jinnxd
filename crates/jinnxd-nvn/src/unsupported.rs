//! What the executor does not do. A command that asks for it stops the GPU work with an error
//! naming its entry, so a missing feature never shows as a quietly wrong picture.
use jinnxd_gpu::{HostDriverError, HostDriverUnsupported};

/// The error for `entry` asking for `what`.
#[cold]
pub(crate) fn unsupported(entry: &'static str, what: impl Into<String>) -> HostDriverError {
    Box::new(HostDriverUnsupported {
        entry: entry.into(),
        what: what.into(),
    })
}
