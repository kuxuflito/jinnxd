//! Records compiler failures logged under the Gpu target. The logger is global
//! to a test binary; tests that read it run on one thread.
use std::sync::Mutex;

static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
const PREFIX: &str = "Shader compilation failed: ";
struct Record;
impl log::Log for Record {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.target() == "Gpu"
    }
    fn log(&self, record: &log::Record<'_>) {
        let message = record.args().to_string();
        if record.target() != "Gpu" || record.level() != log::Level::Error {
            return;
        }
        if let Some(error) = message.strip_prefix(PREFIX) {
            EVENTS.lock().unwrap().push(error.to_owned());
        }
    }
    fn flush(&self) {}
}
static RECORD: Record = Record;

fn install() {
    if log::set_logger(&RECORD).is_ok() {
        log::set_max_level(log::LevelFilter::Error);
    }
}

/// Failure events so far, oldest first.
pub fn events() -> Vec<String> {
    install();
    EVENTS.lock().unwrap().clone()
}

/// Events logged after `before`, an earlier `events()` result.
pub fn since(before: &[String]) -> Vec<String> {
    events()[before.len()..].to_vec()
}
