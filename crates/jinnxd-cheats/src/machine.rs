//! The tamper machine: installed cheats run one at a time, in installation
//! order, on a thread of their own.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::LOG_TARGET;
use crate::compiler::compile;
use crate::process::{ProcessAccess, RegionBases, TamperedProcess};
use crate::program::AtmosphereProgram;

/// Atmosphere waits 83 ms between the last cheat and the next run of the first.
const SLEEP: Duration = Duration::from_millis(1000 / 12);

/// The first user process id; kernel processes below it are never tampered
/// with.
const INITIAL_PROCESS_ID: u64 = 0x51;

/// A controller's player slot, reduced to the slots the tamper machine tells
/// apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayerIndex {
    Player1,
    Handheld,
    Unknown,
}

impl From<u64> for PlayerIndex {
    fn from(raw: u64) -> Self {
        match raw {
            0 => Self::Player1,
            8 => Self::Handheld,
            _ => Self::Unknown,
        }
    }
}

/// Runs installed cheats against their processes; see the crate documentation.
pub struct TamperMachine {
    inner: Arc<Inner>,
}

struct Inner {
    queue: Mutex<VecDeque<Arc<InstalledCheat>>>,
    /// Cheats by `<build id>-<name>`, for enabling; cleared when the queue empties.
    by_name: Mutex<HashMap<String, Arc<InstalledCheat>>>,
    /// Buttons of player 1 or the handheld controller, one bit per button.
    pressed_keys: AtomicI64,
    runner: Mutex<Option<JoinHandle<()>>>,
    stopping: AtomicBool,
}

struct InstalledCheat {
    name: String,
    enabled: AtomicBool,
    tampers_code_memory: AtomicBool,
    process: ProcessAccess,
    program: Mutex<AtmosphereProgram>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Default for TamperMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl TamperMachine {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Inner {
                queue: Mutex::new(VecDeque::new()),
                by_name: Mutex::new(HashMap::new()),
                pressed_keys: AtomicI64::new(0),
                runner: Mutex::new(None),
                stopping: AtomicBool::new(false),
            }),
        }
    }

    /// Compiles a cheat for `process` and queues it, disabled, under
    /// `<build_id>-<name>`; starts the runner thread if it is not running.
    /// A cheat that fails to compile is logged and dropped. A name already
    /// installed keeps its first cheat; the later one still runs but can
    /// never be enabled.
    pub fn install_atmosphere_cheat<S: AsRef<str>>(
        &self,
        name: &str,
        build_id: &str,
        raw_instructions: impl IntoIterator<Item = S>,
        process: Arc<dyn TamperedProcess>,
        bases: RegionBases,
    ) {
        if self
            .inner
            .install(name, build_id, raw_instructions, process, bases)
        {
            self.activate();
        }
    }

    /// Enables exactly the named cheats (`<build id>-<name>`, the lines of
    /// `enabled.txt`) and disables every other installed cheat.
    pub fn enable_cheats<S: AsRef<str>>(&self, enabled: impl IntoIterator<Item = S>) {
        self.set_enabled_cheats(enabled);
    }

    /// Applies a complete selection to installed cheats, rejecting a retiring
    /// machine or a selection whose installed processes have all exited.
    pub fn set_enabled_cheats<S: AsRef<str>>(&self, enabled: impl IntoIterator<Item = S>) -> bool {
        let enabled: BTreeSet<String> = enabled
            .into_iter()
            .map(|name| name.as_ref().to_owned())
            .collect();
        let by_name = lock(&self.inner.by_name);
        if self.inner.stopping.load(Ordering::Acquire)
            || (!by_name.is_empty()
                && !by_name
                    .values()
                    .any(|cheat| cheat.process.process().is_valid()))
        {
            return false;
        }
        for (name, cheat) in by_name.iter() {
            cheat
                .enabled
                .store(enabled.contains(name), Ordering::Relaxed);
        }
        true
    }

    /// Takes the buttons (one bit per button) of the first input from player 1
    /// or the handheld controller; no such input clears them.
    pub fn update_input(&self, inputs: impl IntoIterator<Item = (PlayerIndex, i64)>) {
        let buttons = inputs
            .into_iter()
            .find(|(player, _)| matches!(player, PlayerIndex::Player1 | PlayerIndex::Handheld))
            .map_or(0, |(_, buttons)| buttons);
        self.inner.pressed_keys.store(buttons, Ordering::Relaxed);
    }

    /// Join the runner before process retirement or launch rollback. Installation
    /// admission must be stopped by the caller; the machine can be reused later.
    pub fn shutdown(&self) -> std::thread::Result<()> {
        let mut runner = lock(&self.inner.runner);
        self.inner.stopping.store(true, Ordering::Release);
        let joined = runner.take().map_or(Ok(()), JoinHandle::join);
        lock(&self.inner.queue).clear();
        lock(&self.inner.by_name).clear();
        self.inner.pressed_keys.store(0, Ordering::Relaxed);
        self.inner.stopping.store(false, Ordering::Release);
        joined
    }

    fn activate(&self) {
        let mut runner = lock(&self.inner.runner);
        if runner.as_ref().is_some_and(|handle| !handle.is_finished()) {
            return;
        }
        let inner = Arc::clone(&self.inner);
        match thread::Builder::new()
            .name("HLE.TamperMachine".to_owned())
            .spawn(move || inner.run())
        {
            Ok(handle) => *runner = Some(handle),
            Err(error) => {
                log::error!(target: LOG_TARGET, "Failed to start the TamperMachine thread: {error}")
            }
        }
    }
}
impl Drop for TamperMachine {
    fn drop(&mut self) {
        if self.shutdown().is_err() {
            log::error!(target: LOG_TARGET, "TamperMachine thread panicked");
        }
    }
}

impl Inner {
    /// Compiles and queues a cheat for an eligible process. Returns false only
    /// when the process may not be tampered with; rejected compilation returns
    /// true without queuing a cheat, so the caller may start an empty runner.
    fn install<S: AsRef<str>>(
        &self,
        name: &str,
        build_id: &str,
        raw_instructions: impl IntoIterator<Item = S>,
        process: Arc<dyn TamperedProcess>,
        bases: RegionBases,
    ) -> bool {
        let pid = process.pid();
        if pid < INITIAL_PROCESS_ID {
            log::warn!(target: LOG_TARGET, "CanInstallOnPid: Refusing to tamper kernel process {pid}");
            return false;
        }
        if let Some(program) = compile(name, raw_instructions, bases) {
            let cheat = Arc::new(InstalledCheat {
                name: name.to_owned(),
                enabled: AtomicBool::new(false),
                tampers_code_memory: AtomicBool::new(false),
                process: ProcessAccess::new(process),
                program: Mutex::new(program),
            });
            lock(&self.queue).push_back(Arc::clone(&cheat));
            lock(&self.by_name)
                .entry(format!("{build_id}-{name}"))
                .or_insert(cheat);
        }
        true
    }

    /// Runs until no queued cheat has a valid process; sleeps once per round.
    fn run(&self) {
        log::info!(target: LOG_TARGET, "TamperRunner: TamperMachine thread running");
        let mut sleep_counter = 0;
        loop {
            if sleep_counter == 0 {
                sleep_counter = lock(&self.queue).len();
                thread::sleep(SLEEP);
            } else {
                sleep_counter -= 1;
            }
            if self.stopping.load(Ordering::Acquire) || !self.advance() {
                log::info!(target: LOG_TARGET, "TamperRunner: TamperMachine thread exiting");
                return;
            }
        }
    }

    /// Runs the next queued cheat and requeues it while its process is valid;
    /// false once the queue is empty.
    fn advance(&self) -> bool {
        let Some(cheat) = lock(&self.queue).pop_front() else {
            lock(&self.by_name).clear();
            return false;
        };
        if !cheat.process.process().is_valid() {
            return true;
        }
        lock(&self.queue).push_back(Arc::clone(&cheat));

        log::debug!(target: LOG_TARGET, "AdvanceTamperingsQueue: Running tampering program {}", cheat.name);
        let pressed_keys = self.pressed_keys.load(Ordering::Relaxed);
        cheat.process.set_tampered_code_memory(false);
        let result = if cheat.enabled.load(Ordering::Relaxed) {
            lock(&cheat.program).execute(&cheat.process, pressed_keys)
        } else {
            Ok(())
        };
        match result {
            Ok(()) => {
                if !cheat.tampers_code_memory.load(Ordering::Relaxed)
                    && cheat.process.tampered_code_memory()
                {
                    cheat.tampers_code_memory.store(true, Ordering::Relaxed);
                    log::warn!(
                        target: LOG_TARGET,
                        "AdvanceTamperingsQueue: Tampering program {} modifies code memory so it may not work properly",
                        cheat.name
                    );
                }
            }
            Err(error) => {
                log::debug!(
                    target: LOG_TARGET,
                    "AdvanceTamperingsQueue: The tampering program {} crashed, this can happen while the game is starting",
                    cheat.name
                );
                log::debug!(target: LOG_TARGET, "AdvanceTamperingsQueue: {error}");
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference_tests::FlatProcess;

    #[test]
    fn live_selection_rejects_exited_processes() {
        let machine = TamperMachine::new();
        let process = Arc::new(FlatProcess::new(0x60, 0));
        let bases = RegionBases {
            exe: 0x1000,
            ..Default::default()
        };
        for (name, instruction) in [
            ("A", "04000000 00000000 00000001"),
            ("B", "04000000 00000004 00000002"),
        ] {
            machine.install_without_runner(name, "00", [instruction], process.clone(), bases);
        }
        process.write(0x1000, &[0; 8]).unwrap();
        assert!(machine.set_enabled_cheats(["00-A", "not-installed"]));
        assert!(machine.advance());
        assert!(machine.advance());
        let mut bytes = [0; 8];
        process.read(0x1000, &mut bytes).unwrap();
        assert_eq!(bytes, [1, 0, 0, 0, 0, 0, 0, 0]);
        assert!(machine.set_enabled_cheats(["00-B"]));
        assert!(machine.advance());
        assert!(machine.advance());
        process.read(0x1000, &mut bytes).unwrap();
        assert_eq!(bytes, [1, 0, 0, 0, 2, 0, 0, 0]);
        assert!(machine.set_enabled_cheats::<&str>([]));
        process.set_valid(false);
        assert!(!machine.set_enabled_cheats(["00-A"]));
        process.set_valid(true);
        process.write(0x1000, &[0; 8]).unwrap();
        assert!(machine.advance());
        assert!(machine.advance());
        process.read(0x1000, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 8]);
    }

    /// Tests that step the queue themselves install cheats without starting
    /// the runner thread.
    impl TamperMachine {
        pub(crate) fn install_without_runner<S: AsRef<str>>(
            &self,
            name: &str,
            build_id: &str,
            raw_instructions: impl IntoIterator<Item = S>,
            process: Arc<dyn TamperedProcess>,
            bases: RegionBases,
        ) {
            self.inner
                .install(name, build_id, raw_instructions, process, bases);
        }

        pub(crate) fn advance(&self) -> bool {
            self.inner.advance()
        }
    }

    #[test]
    fn runner_thread_stops_when_no_process_is_valid() {
        let machine = TamperMachine::new();
        let process = Arc::new(FlatProcess::new(0x60, 0));
        process.set_valid(false);
        machine.install_atmosphere_cheat(
            "Exited",
            "00",
            ["04100000 00000000 00000001"],
            process,
            RegionBases::default(),
        );
        let handle = lock(&machine.inner.runner).take();
        handle
            .expect("runner started")
            .join()
            .expect("runner thread ended normally");
        assert!(lock(&machine.inner.queue).is_empty());
    }

    #[test]
    fn shutdown_joins_runner_and_releases_process_before_reuse() {
        let machine = TamperMachine::new();
        let process = Arc::new(FlatProcess::new(0x60, 0));
        let weak = Arc::downgrade(&process);
        machine.install_atmosphere_cheat(
            "Live",
            "00",
            ["04100000 00000000 00000001"],
            process,
            RegionBases::default(),
        );
        assert!(weak.upgrade().is_some());
        machine.shutdown().unwrap();
        assert!(weak.upgrade().is_none());
        assert!(lock(&machine.inner.runner).is_none());
        let next = Arc::new(FlatProcess::new(0x61, 0));
        let weak = Arc::downgrade(&next);
        machine.install_atmosphere_cheat(
            "Next",
            "00",
            ["04100000 00000000 00000001"],
            next,
            RegionBases::default(),
        );
        assert!(lock(&machine.inner.runner).is_some());
        machine.shutdown().unwrap();
        assert!(weak.upgrade().is_none());
    }
}
