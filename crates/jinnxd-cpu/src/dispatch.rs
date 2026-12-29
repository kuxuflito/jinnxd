//! Translation ownership, native execution and bounded standalone stepping.

pub mod call_flags;
#[expect(
    unsafe_code,
    reason = "a control holds its context's native storage for generated code"
)]
mod control;
pub mod load_state;

#[cfg(test)]
mod tests;

mod host_calls;
mod invalidation;
pub mod lifecycle;
mod lookup;
pub mod persistence_session;
pub mod persistent;
pub mod provider;
mod queue;

pub(crate) mod common;

#[expect(
    unsafe_code,
    reason = "code cells use raw aligned loads and stores while their table retains the backing"
)]
pub(crate) mod function_table;
#[expect(
    unsafe_code,
    reason = "native entry capabilities describe raw generated-code pointers and their calling contract"
)]
pub mod native_entry;
