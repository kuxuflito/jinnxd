//! Fixtures shared by the kernel unit tests.
use std::sync::{Mutex, MutexGuard, PoisonError};

static NATIVE_FAULT_SLOTS: Mutex<()> = Mutex::new(());

/// Bounds live native registrations to one test's fixtures. Declare this guard
/// before creating processes so their reservations drop before the lease.
pub(crate) fn lease_native_fault_slots() -> MutexGuard<'static, ()> {
    NATIVE_FAULT_SLOTS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[expect(
    unsafe_code,
    reason = "the fixture installs a thread-local seccomp filter through the Linux syscall ABI"
)]
#[path = "../../jinnxd-memory/tests/support/reject_syscall.rs"]
pub(crate) mod reject_syscall;

/// Enables the guest debugger on a created process the way a debugging
/// session does: its CPU engine translates in debugging mode first.
pub(crate) fn enable_debugger(process: &crate::Process) {
    process
        .configure_cpu(jinnxd_cpu::dispatch::lifecycle::CpuOptions {
            debugging: true,
            ..Default::default()
        })
        .unwrap();
    process.enable_debugger().unwrap();
}

pub(crate) fn load(
    input: crate::ProcessMemoryInput,
) -> Result<crate::PreparedProcessMemory, crate::PreparationError> {
    let ids = crate::KernelContextIds::new();
    let mut initialization = input
        .create_address_space(None)?
        .initialize_memory_with_context_ids(None, &ids)?;
    initialization.initialize_capabilities(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ))?;
    initialization.load_modules()
}

pub(crate) fn process(
    input: crate::ProcessMemoryInput,
    config: crate::ProcessConfig,
) -> Result<crate::ProcessExecutionOwner, crate::ProcessError> {
    let kernel = {
        let registry = crate::ProcessRegistry::configured(
            crate::KernelMemoryConfiguration::default(),
            crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
        )?;
        registry.kernel.clone()
    };
    let limit = std::sync::Arc::new(crate::ResourceLimit::new(kernel.scheduler.wake()));
    for (resource, amount) in [
        (
            crate::Resource::Memory,
            i64::try_from(config.memory_limit).map_err(|_| crate::ProcessError::InvalidConfig)?,
        ),
        (crate::Resource::Thread, i64::from(config.thread_limit)),
        (crate::Resource::Event, 700),
        (crate::Resource::TransferMemory, 200),
        (crate::Resource::Session, 900),
    ] {
        limit.set_limit(resource, amount)?;
    }
    process_in_kernel(
        input,
        config,
        limit,
        kernel,
        std::sync::Arc::new(std::sync::atomic::AtomicU64::new(config.main_thread_id)),
    )
}

pub(crate) fn process_in_kernel(
    input: crate::ProcessMemoryInput,
    config: crate::ProcessConfig,
    limit: std::sync::Arc<crate::ResourceLimit>,
    kernel: std::sync::Arc<crate::KernelRegistry>,
    next_thread_id: std::sync::Arc<std::sync::atomic::AtomicU64>,
) -> Result<crate::ProcessExecutionOwner, crate::ProcessError> {
    let charge = crate::Process::reserve_image(&input, &limit)?;
    crate::Process::new_from_input(input, config, limit, kernel, next_thread_id, charge)
}

mod registry_fixture {
    use crate as jinnxd_kernel;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../jinnxd-kernel/tests/support/registry.rs"
    ));
}
pub(crate) use registry_fixture::create as registry;
