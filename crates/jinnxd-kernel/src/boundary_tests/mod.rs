mod boot_memory;
mod checked_read_rate;
mod common;
mod device_memory;
mod dram_views;
mod execution;
mod kernel_wakes;
mod loading_phases;
mod memory_blocks;
mod memory_objects;
mod memory_policy;
mod physical_pools;
mod process;
mod scheduler;

#[path = "../../../jinnxd-memory/tests/support/region_queries.rs"]
mod region_queries;
mod test_kernel {
    use crate as jinnxd_kernel;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/kernel.rs"
    ));
}
