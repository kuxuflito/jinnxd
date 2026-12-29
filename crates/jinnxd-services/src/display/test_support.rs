//! Scoped display-thread startup failure for lifecycle tests.
use std::{cell::Cell, marker::PhantomData};

thread_local! {
    static FAIL_PACING_SPAWN: Cell<bool> = const { Cell::new(false) };
}

/// The next pacing spawn on this thread fails; dropping the guard withdraws an unconsumed failure.
pub fn fail_pacing_spawn() -> PacingSpawnFailure {
    let previous = FAIL_PACING_SPAWN.with(|fail| fail.replace(true));
    PacingSpawnFailure {
        previous,
        _thread: PhantomData,
    }
}

#[must_use = "the failure is withdrawn when this guard drops"]
pub struct PacingSpawnFailure {
    previous: bool,
    _thread: PhantomData<*const ()>,
}
impl Drop for PacingSpawnFailure {
    fn drop(&mut self) {
        FAIL_PACING_SPAWN.with(|fail| fail.set(self.previous));
    }
}

pub(super) fn check_pacing_spawn() -> std::io::Result<()> {
    if FAIL_PACING_SPAWN.with(|fail| fail.replace(false)) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::WouldBlock,
            "injected display pacing spawn failure",
        ));
    }
    Ok(())
}
