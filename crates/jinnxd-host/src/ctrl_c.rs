//! The process's one Ctrl-C handler. The first press stops the attached
//! recipient, or the next one to attach when none is attached; a second press
//! ends the process at once.
use crate::exit::exit_at_once;
use jinnxd_vulkan::{Error, Result};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// The exit status after a second press: killed by SIGINT.
const ESCALATED_EXIT: i32 = 130;

type Stop = Arc<dyn Fn() + Send + Sync>;
struct Presses {
    count: u32,
    recipient: Option<Stop>,
}
static PRESSES: Mutex<Presses> = Mutex::new(Presses {
    count: 0,
    recipient: None,
});
static INSTALLED: OnceLock<std::result::Result<(), String>> = OnceLock::new();

/// Holds the stop that the first Ctrl-C runs; dropping it detaches the stop.
#[must_use = "dropping it detaches the stop at once"]
pub struct CtrlC(());
impl CtrlC {
    /// Attaches `stop`. A press that came while nothing was attached runs it
    /// at once.
    ///
    /// `stop` runs on the handler's thread, and may run once more just after
    /// its `CtrlC` is dropped. It must only set a flag or post an event: a
    /// stop that waits would hold back the second press.
    ///
    /// # Errors
    /// The handler could not be installed, or another stop is attached.
    pub fn attach(stop: impl Fn() + Send + Sync + 'static) -> Result<Self> {
        let installed = INSTALLED
            .get_or_init(|| ctrlc::set_handler(pressed).map_err(|error| error.to_string()));
        if let Err(error) = installed {
            return Err(Error::Message(format!("Ctrl-C handler: {error}")));
        }
        let stop: Stop = Arc::new(stop);
        let pressed_before = {
            let mut presses = PRESSES.lock().unwrap_or_else(PoisonError::into_inner);
            if presses.recipient.is_some() {
                return Err(Error::Message("a Ctrl-C stop is already attached".into()));
            }
            presses.recipient = Some(stop.clone());
            presses.count > 0
        };
        if pressed_before {
            stop();
        }
        Ok(Self(()))
    }
}
impl Drop for CtrlC {
    fn drop(&mut self) {
        PRESSES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .recipient = None;
    }
}

/// Whether Ctrl-C was pressed since the handler was installed.
pub fn ctrl_c_pressed() -> bool {
    PRESSES.lock().unwrap_or_else(PoisonError::into_inner).count > 0
}

/// Counts the press; the stop runs after the lock is released, so neither it
/// nor anything waiting for the lock holds back the next press.
fn pressed() {
    let first = {
        let mut presses = PRESSES.lock().unwrap_or_else(PoisonError::into_inner);
        presses.count += 1;
        (presses.count == 1).then(|| presses.recipient.clone())
    };
    if let Some(recipient) = first {
        log::info!(target: "Application", "Ctrl-C: stopping");
        if let Some(stop) = recipient {
            stop();
        }
        return;
    }
    // The teardown's stage lines before this one show where it stood.
    log::error!(target: "Application", "Ctrl-C pressed again: exiting without finishing the teardown");
    exit_at_once(ESCALATED_EXIT);
}
