// Unsafe code is limited to host clock, host timer, timer resolution,
// thread priority, process affinity, allocator, password database, logical
// drive and known folder calls.
#![deny(unsafe_code)]

pub mod allocator;
pub mod blocked_time;
pub mod host_storage;
pub mod host_time;
pub mod input;
pub mod precise_sleep;
pub mod processor_placement;

pub mod statistics;
pub mod thread_priority;
pub mod timer_resolution;
