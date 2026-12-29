use jinnxd_kernel::{ProcessRegistry, SchedulerLock, SchedulerWake};
use std::sync::{Arc, OnceLock};

/// Kernel ownership for host-only fixtures that do not register guest threads.
pub fn scheduler() -> Arc<SchedulerLock> {
    static KERNEL: OnceLock<Arc<SchedulerLock>> = OnceLock::new();
    KERNEL
        .get_or_init(|| {
            ProcessRegistry::configured(
                Default::default(),
                jinnxd_kernel::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
            )
            .unwrap()
            .kernel
            .scheduler
            .clone()
        })
        .clone()
}
pub fn wake() -> SchedulerWake {
    scheduler().wake_handle()
}
