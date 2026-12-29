pub(crate) fn fixture_wake() -> jinnxd_kernel::SchedulerWake {
    static KERNEL: std::sync::OnceLock<std::sync::Arc<jinnxd_kernel::SchedulerLock>> =
        std::sync::OnceLock::new();
    KERNEL
        .get_or_init(|| {
            crate::tests::registry(0x1000000)
                .unwrap()
                .kernel
                .scheduler
                .clone()
        })
        .wake_handle()
}

thread_local! {
    static LOGS: std::cell::RefCell<Option<Vec<(log::Level, String, String)>>> =
        const { std::cell::RefCell::new(None) };
}
struct LogCapture;
impl log::Log for LogCapture {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }
    fn log(&self, record: &log::Record<'_>) {
        LOGS.with_borrow_mut(|logs| {
            if let Some(logs) = logs {
                let message = record.args().to_string();
                logs.push((record.level(), record.target().to_owned(), message));
            }
        });
    }
    fn flush(&self) {}
}
/// Runs `body` and returns the records it logged on this thread as (level,
/// target, message).
pub(crate) fn capture_logs<T>(body: impl FnOnce() -> T) -> (T, Vec<(log::Level, String, String)>) {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        log::set_logger(&LogCapture).unwrap();
        log::set_max_level(log::LevelFilter::Trace);
    });
    LOGS.set(Some(Vec::new()));
    let result = body();
    (result, LOGS.take().unwrap())
}

pub(crate) use crate::registry::create as registry;

/// HID state over fresh shared memory.
pub(crate) fn hid_state() -> std::sync::Arc<crate::hid::HidState> {
    let shared = |size| {
        std::sync::Arc::new(jinnxd_kernel::SharedMemory::new(
            jinnxd_kernel::MemoryPages::new(size).unwrap(),
            0,
            jinnxd_kernel::Permission::None,
            jinnxd_kernel::Permission::Read,
        ))
    };
    crate::hid::HidState::new(
        &crate::tests::fixture_wake(),
        shared(0x40000),
        shared(0x8000),
    )
    .unwrap()
}
