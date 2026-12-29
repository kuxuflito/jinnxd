//! Startup sweep and CBF2 reuse.
use super::{Configuration, Proof, Violation, record};
use jinnxd_memory::GuestMemory;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartupSource {
    Off,
    Sweep,
    Restored,
    Merged,
}
#[derive(Debug)]
pub struct Startup {
    pub source: StartupSource,
    pub violations: Vec<Violation>,
}
impl Proof {
    /// Prepare proof before any persistent native owner can be installed.
    /// A second process merges its sweep and never replaces this session's state
    /// or writes the combined state into a process-specific record.
    ///
    pub fn prepare_startup(
        &self,
        memory: &dyn GuestMemory,
        static_range: (u64, u64),
        path: Option<&Path>,
        version: u32,
    ) -> Startup {
        let configuration = self.configuration();
        if configuration == Configuration::Off || static_range.1 == 0 {
            return Startup {
                source: StartupSource::Off,
                violations: Vec::new(),
            };
        }
        if self.ever_armed() {
            log::info!(target: "Cpu", "Call-boundary flags: second process; merging a sweep without a stored prescan.");
            return Startup {
                source: StartupSource::Merged,
                violations: self.prescan(memory, &[static_range]),
            };
        }
        let ranges: Vec<_> = {
            let text = self.text.lock().unwrap();
            if text.is_empty() {
                vec![static_range]
            } else {
                text.iter()
                    .map(|range| (range.start, range.end - range.start))
                    .collect()
            }
        };
        let hash = if configuration == Configuration::Proven {
            path.and_then(|_| {
                match record::hash_text(memory, &ranges) {
                    Ok(hash) => Some(hash),
                    Err(error) => {
                        log::warn!(target: "Cpu", "Call-boundary flags: text hashing failed ({error}); sweeping without a stored prescan.");
                        None
                    }
                }
            })
        } else {
            None
        };
        if let (Some(path), Some(hash)) = (path, hash) {
            match record::read(path, version, &ranges, hash) {
                Ok((true, snapshot)) => {
                    let assumed = snapshot.assumed_dead.clone();
                    self.restore(snapshot);
                    if self.active() {
                        log::info!(target: "Cpu", "Call-boundary flags: armed from the stored prescan (text hash {hash:032x}).");
                        self.log_assumed(memory, &assumed);
                        return Startup {
                            source: StartupSource::Restored,
                            violations: Vec::new(),
                        };
                    }
                }
                Ok((false, _)) => {
                    log::info!(target: "Cpu", "Call-boundary flags: stored prescan was not armed; sweeping.")
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    log::info!(target: "Cpu", "Call-boundary flags: stored prescan rejected ({error}); sweeping.")
                }
            }
        }
        let violations = self.prescan(memory, &[static_range]);
        if let (Some(path), Some(hash), Some(snapshot)) = (path, hash, self.snapshot()) {
            match record::write(path, version, &ranges, hash, true, &snapshot) {
                Ok(()) => log::info!(target: "Cpu", "Call-boundary flags: prescan stored."),
                Err(error) => {
                    log::warn!(target: "Cpu", "Call-boundary flags: could not store prescan ({error}); the next launch will sweep again.")
                }
            }
        }
        Startup {
            source: StartupSource::Sweep,
            violations,
        }
    }
}
