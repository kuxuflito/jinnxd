//! Test helpers: log capture and small fixtures.

use std::cell::RefCell;
use std::path::Path;
use std::sync::Once;

thread_local! {
    static RECORDS: RefCell<Option<Vec<(String, String)>>> = const { RefCell::new(None) };
}

struct Capture;

impl log::Log for Capture {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        let level = match record.level() {
            log::Level::Error => "Error",
            log::Level::Warn => "Warning",
            log::Level::Info => "Info",
            log::Level::Debug => "Debug",
            log::Level::Trace => "Trace",
        };
        let message = if record.target() == crate::LOG_TARGET {
            record.args().to_string()
        } else {
            format!("[{}] {}", record.target(), record.args())
        };
        RECORDS.with_borrow_mut(|records| {
            if let Some(records) = records {
                records.push((level.to_owned(), message));
            }
        });
    }

    fn flush(&self) {}
}

/// Runs `body` and returns its result with the records it logged on this
/// thread as (level name, message); other targets are prefixed.
pub(crate) fn capture_logs<T>(body: impl FnOnce() -> T) -> (T, Vec<(String, String)>) {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        log::set_logger(&Capture).unwrap();
        log::set_max_level(log::LevelFilter::Trace);
    });
    RECORDS.set(Some(Vec::new()));
    let result = body();
    (result, RECORDS.take().unwrap())
}

pub(crate) fn write(path: &Path, data: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, data).unwrap();
}

mod registry_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../jinnxd-kernel/tests/support/registry.rs"
    ));
}
pub(crate) use registry_fixture::create as registry;
