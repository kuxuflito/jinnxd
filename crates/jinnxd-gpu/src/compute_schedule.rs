//! QMD 3.0 dependence scheduling: which QMDs are ready to run.
use std::collections::HashMap;

/// Most QMDs a process may have waiting or holding early dependence changes.
const MAXIMUM_ENTRIES: usize = 4096;

/// An action on the QMD at a GPU address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QmdAction {
    /// Schedule the QMD, which waits for its dependence counter.
    Schedule,
    /// Change the QMD's remaining dependences by a count.
    DecrementDependence(u32),
    IncrementDependence(u32),
}

/// A process's QMDs that are scheduled and waiting, or that took dependence
/// changes before their schedule.
#[derive(Default)]
pub(crate) struct QmdScheduler {
    entries: HashMap<u64, Entry>,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    /// Dependences left: the counter read at the schedule plus every change.
    remaining: i64,
    scheduled: bool,
}

impl QmdScheduler {
    /// Applies `action` to the QMD at `address`, whose dependence counter
    /// `counter` gives when the action schedules it, or none for an
    /// unwritten slot, which the schedule leaves alone. True when the QMD
    /// is now ready, and then removed from the table.
    pub(crate) fn apply(
        &mut self,
        address: u64,
        action: QmdAction,
        counter: impl FnOnce() -> Result<Option<u32>, crate::ThreedError>,
    ) -> Result<bool, crate::ThreedError> {
        if self.entries.len() >= MAXIMUM_ENTRIES && !self.entries.contains_key(&address) {
            return Err(ScheduleError::TableFull.into());
        }
        let entry = self.entries.entry(address).or_default();
        match action {
            QmdAction::Schedule => {
                if let Some(counter) = counter()? {
                    entry.remaining += i64::from(counter);
                    entry.scheduled = true;
                }
            }
            QmdAction::DecrementDependence(count) => entry.remaining -= i64::from(count),
            QmdAction::IncrementDependence(count) => entry.remaining += i64::from(count),
        }
        let Entry {
            remaining,
            scheduled,
        } = *entry;
        if remaining == 0 && !scheduled {
            self.entries.remove(&address);
        }
        if !scheduled || remaining > 0 {
            return Ok(false);
        }
        self.entries.remove(&address);
        if remaining < 0 {
            return Err(ScheduleError::Underflow(address).into());
        }
        Ok(true)
    }
}

#[derive(Debug)]
pub(crate) enum ScheduleError {
    TableFull,
    /// A scheduled QMD took more decrements than its counter.
    Underflow(u64),
    /// One method made more QMDs ready than a method may run.
    ChainLimit,
}
impl std::fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TableFull => write!(f, "too many waiting QMDs"),
            Self::Underflow(address) => {
                write!(f, "QMD {address:#x} took more decrements than its counter")
            }
            Self::ChainLimit => write!(f, "too many dependent QMDs from one method"),
        }
    }
}
impl std::error::Error for ScheduleError {}
impl From<ScheduleError> for crate::ThreedError {
    fn from(error: ScheduleError) -> Self {
        crate::ThreedError::backend(error)
    }
}
