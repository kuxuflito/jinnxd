//! Guest instruction semantics and bounded native x86-64 execution.
#![deny(unsafe_code)]

pub mod a64;
pub mod guest;

#[cfg(test)]
mod test_support;

#[cfg(test)]
#[path = "../tests/support/fixture.rs"]
mod fixture;

#[cfg(test)]
use fixture::test_fixture;

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[expect(
    unsafe_code,
    reason = "native translation publishes executable storage and calls generated x86-64 code"
)]
pub mod x86_64;

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub mod dispatch;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
use crate as cpu;
#[cfg(all(
    test,
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[path = "../tests/support/persistence.rs"]
mod persistence_test_support;

/// Guest cache-line extent used by zeroing and instruction invalidation.
pub use guest::system::DCZ_SIZE_IN_BYTES;
