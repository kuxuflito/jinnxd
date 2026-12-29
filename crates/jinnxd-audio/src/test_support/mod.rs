//! Test fixtures shared by this crate's tests and the service tests: a
//! scripted output host and decoding of captured renderer records.
pub mod fake_output;
pub mod mix_fixture;

#[cfg(test)]
pub(crate) mod host_math;
