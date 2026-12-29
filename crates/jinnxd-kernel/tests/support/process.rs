use jinnxd_kernel::{PreparedProcessMemory, ProcessConfig, ProcessMemoryInput, ProcessRegistry};
use std::sync::Arc;

pub fn create(input: ProcessMemoryInput) -> (ProcessRegistry, Arc<PreparedProcessMemory>) {
    let mut registry = ProcessRegistry::configured(
        Default::default(),
        jinnxd_kernel::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
    )
    .unwrap();
    let id = registry
        .create_application(
            input,
            ProcessConfig {
                process_id: 0,
                main_thread_id: 0,
                memory_limit: 0x1000000,
                thread_limit: 1,
                tls_page_limit: 1,
                check_kernel_version: false,
                allow_code_memory_for_jit: false,
            },
        )
        .unwrap();
    let memory = registry.process(id).unwrap().memory().unwrap();
    (registry, memory)
}
