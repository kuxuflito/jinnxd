use jinnxd_common::host_time::HostInstant;
use std::{
    collections::{BTreeSet, VecDeque},
    fmt,
    sync::atomic::{AtomicBool, Ordering},
    sync::{Arc, Condvar, Mutex, OnceLock},
    time::Duration,
};

pub const MAX_SYNCPOINTS: usize = 192;
/// Whether a syncpoint at `value` has reached `threshold`: host1x compares
/// 32-bit syncpoint values with wrapping, so a threshold up to half the
/// value range behind the value counts as reached.
pub(crate) fn syncpoint_reached(value: u32, threshold: u32) -> bool {
    value.wrapping_sub(threshold) as i32 >= 0
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncpointError {
    InvalidId,
    Exhausted,
}
impl fmt::Display for SyncpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "syncpoint: {self:?}")
    }
}
impl std::error::Error for SyncpointError {}
struct Waiter {
    token: u64,
    threshold: u32,
    callback: Box<dyn FnOnce() + Send>,
}
#[derive(Default)]
struct Point {
    value: u32,
    maximum: u32,
    allocated: bool,
    client_managed: bool,
    waiters: Vec<Waiter>,
}
struct State {
    points: [Point; MAX_SYNCPOINTS],
    next_token: u64,
}
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}
#[derive(Clone)]
pub struct SyncpointManager {
    shared: Arc<Shared>,
}
impl Default for SyncpointManager {
    fn default() -> Self {
        Self::new()
    }
}
impl SyncpointManager {
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    points: std::array::from_fn(|id| Point {
                        allocated: matches!(id, 26 | 27),
                        client_managed: matches!(id, 26 | 27),
                        ..Point::default()
                    }),
                    next_token: 1,
                }),
                changed: Condvar::new(),
            }),
        }
    }
    pub fn allocate(&self, client_managed: bool) -> Result<u32, SyncpointError> {
        let mut state = self.shared.state.lock().unwrap();
        let (id, point) = state
            .points
            .iter_mut()
            .enumerate()
            .skip(1)
            .find(|(id, p)| !p.allocated && !matches!(id, 26 | 27))
            .ok_or(SyncpointError::Exhausted)?;
        point.allocated = true;
        point.client_managed = client_managed;
        // Free IDs can receive reservations; only release resets the maximum.
        Ok(id as u32)
    }
    pub fn release(&self, id: u32) -> Result<(), SyncpointError> {
        let mut state = self.shared.state.lock().unwrap();
        let p = state
            .points
            .get_mut(id as usize)
            .ok_or(SyncpointError::InvalidId)?;
        p.allocated = false;
        p.client_managed = false;
        p.maximum = p.value;
        Ok(())
    }
    pub fn value(&self, id: u32) -> Result<u32, SyncpointError> {
        self.shared
            .state
            .lock()
            .unwrap()
            .points
            .get(id as usize)
            .map(|p| p.value)
            .ok_or(SyncpointError::InvalidId)
    }
    pub fn max_value(&self, id: u32) -> Result<u32, SyncpointError> {
        self.shared
            .state
            .lock()
            .unwrap()
            .points
            .get(id as usize)
            .map(|p| p.maximum)
            .ok_or(SyncpointError::InvalidId)
    }
    pub fn reserve(&self, id: u32, increments: u32) -> Result<u32, SyncpointError> {
        let mut state = self.shared.state.lock().unwrap();
        let p = state
            .points
            .get_mut(id as usize)
            .ok_or(SyncpointError::InvalidId)?;
        p.maximum = p.maximum.wrapping_add(increments);
        Ok(p.maximum)
    }
    pub fn increment(&self, id: u32) -> Result<u32, SyncpointError> {
        let (value, callbacks) = {
            let mut state = self.shared.state.lock().unwrap();
            let p = state
                .points
                .get_mut(id as usize)
                .ok_or(SyncpointError::InvalidId)?;
            p.value = p.value.wrapping_add(1);
            let mut callbacks = Vec::new();
            let mut i = 0;
            while i < p.waiters.len() {
                if syncpoint_reached(p.value, p.waiters[i].threshold) {
                    callbacks.push(p.waiters.remove(i).callback);
                } else {
                    i += 1;
                }
            }
            (p.value, callbacks)
        };
        self.shared.changed.notify_all();
        for callback in callbacks {
            callback();
        }
        Ok(value)
    }
    pub fn is_client_managed(&self, id: u32) -> Result<bool, SyncpointError> {
        self.shared
            .state
            .lock()
            .unwrap()
            .points
            .get(id as usize)
            .map(|p| p.client_managed)
            .ok_or(SyncpointError::InvalidId)
    }
    pub fn increment_cpu(&self, id: u32) -> Result<u32, SyncpointError> {
        if self.is_client_managed(id)? {
            self.reserve(id, 1)?;
        }
        self.increment(id)
    }
    /// Callbacks fire when the value reaches the threshold, compared with
    /// wrapping. NV fence expiry uses a separate min/max comparison.
    pub fn register(
        &self,
        id: u32,
        threshold: u32,
        callback: impl FnOnce() + Send + 'static,
    ) -> Result<Option<SyncpointWaiter>, SyncpointError> {
        let mut state = self.shared.state.lock().unwrap();
        let p = state
            .points
            .get(id as usize)
            .ok_or(SyncpointError::InvalidId)?;
        if syncpoint_reached(p.value, threshold) {
            drop(state);
            callback();
            return Ok(None);
        }
        let token = state.next_token;
        state.next_token = state.next_token.wrapping_add(1);
        state.points[id as usize].waiters.push(Waiter {
            token,
            threshold,
            callback: Box::new(callback),
        });
        Ok(Some(SyncpointWaiter {
            manager: self.clone(),
            id,
            token,
        }))
    }
    /// Returns true when the threshold arrives, false on timeout.
    pub fn wait(&self, id: u32, threshold: u32, timeout: Duration) -> Result<bool, SyncpointError> {
        let state = self.shared.state.lock().unwrap();
        if id as usize >= MAX_SYNCPOINTS {
            return Err(SyncpointError::InvalidId);
        }
        let (state, _) = self
            .shared
            .changed
            .wait_timeout_while(state, timeout, |state| {
                !syncpoint_reached(state.points[id as usize].value, threshold)
            })
            .unwrap();
        Ok(syncpoint_reached(
            state.points[id as usize].value,
            threshold,
        ))
    }
    pub fn wait_forever(&self, id: u32, threshold: u32) -> Result<(), SyncpointError> {
        let state = self.shared.state.lock().unwrap();
        if id as usize >= MAX_SYNCPOINTS {
            return Err(SyncpointError::InvalidId);
        }
        drop(
            self.shared
                .changed
                .wait_while(state, |state| {
                    !syncpoint_reached(state.points[id as usize].value, threshold)
                })
                .unwrap(),
        );
        Ok(())
    }
}
pub struct SyncpointWaiter {
    manager: SyncpointManager,
    id: u32,
    token: u64,
}
impl Drop for SyncpointWaiter {
    fn drop(&mut self) {
        let mut state = self.manager.shared.state.lock().unwrap();
        state.points[self.id as usize]
            .waiters
            .retain(|w| w.token != self.token);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CounterReportId(u64);
struct Held {
    required: u64,
    since: HostInstant,
    signal: Box<dyn FnOnce() + Send>,
}
struct CounterState {
    issued: u64,
    outstanding: BTreeSet<u64>,
    held: VecDeque<Held>,
    timed_out: u64,
    timed_out_since_warning: u64,
    last_warning: Option<HostInstant>,
    closed: bool,
    deadline: Option<HostInstant>,
}
struct CounterShared {
    state: Mutex<CounterState>,
    busy: AtomicBool,
}
impl std::ops::Deref for CounterShared {
    type Target = Mutex<CounterState>;
    fn deref(&self) -> &Self::Target {
        &self.state
    }
}
impl CounterShared {
    fn publish_busy(&self, state: &CounterState) {
        self.busy.store(
            !state.outstanding.is_empty() || !state.held.is_empty(),
            Ordering::Release,
        );
    }
}
impl CounterState {
    fn forced_warning(
        &mut self,
        forced: u64,
        oldest: Duration,
        now: HostInstant,
    ) -> Option<(u64, u128, u64, u64)> {
        if forced == 0 {
            return None;
        }
        self.timed_out_since_warning += forced;
        if self
            .last_warning
            .is_some_and(|last| now.duration_since(last) < Duration::from_secs(1))
        {
            return None;
        }
        let outstanding = self.outstanding.len() as u64;
        let warning = (
            self.timed_out_since_warning,
            oldest.as_millis(),
            outstanding,
            self.timed_out,
        );
        self.timed_out_since_warning = 0;
        self.last_warning = Some(now);
        Some(warning)
    }
}
/// Counter results retire after guest writeback. A timeout releases held signals
/// with a diagnostic; compilation tickets are not counter reports.
#[derive(Clone)]
pub struct CounterOrdering {
    enabled: bool,
    state: Arc<CounterShared>,
    timeout: Duration,
    wake: Arc<Condvar>,
}
pub(crate) struct CounterOrderingOwner {
    counters: CounterOrdering,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl std::ops::Deref for CounterOrderingOwner {
    type Target = CounterOrdering;
    fn deref(&self) -> &CounterOrdering {
        &self.counters
    }
}
impl CounterOrderingOwner {
    pub(crate) fn join(&mut self) {
        self.counters.shutdown();
        if let Some(thread) = self.thread.take() {
            thread.join().expect("counter timer panicked");
        }
    }
}
impl Drop for CounterOrderingOwner {
    fn drop(&mut self) {
        self.join();
    }
}
static COUNTER_ORDERING_ENABLED: OnceLock<bool> = OnceLock::new();

impl Default for CounterOrderingOwner {
    fn default() -> Self {
        Self::new(Duration::from_millis(50))
    }
}
impl CounterOrderingOwner {
    fn new(timeout: Duration) -> Self {
        let enabled = *COUNTER_ORDERING_ENABLED.get_or_init(|| {
            std::env::var_os("JINNXD_COUNTER_ORDERING").as_deref()
                != Some(std::ffi::OsStr::new("0"))
        });
        let state = Arc::new(CounterShared {
            busy: AtomicBool::new(false),
            state: Mutex::new(CounterState {
                issued: 0,
                outstanding: BTreeSet::new(),
                held: VecDeque::new(),
                timed_out: 0,
                timed_out_since_warning: 0,
                last_warning: None,
                closed: false,
                deadline: None,
            }),
        });
        let wake = Arc::new(Condvar::new());
        let timer_state = state.clone();
        let timer_wake = wake.clone();
        let thread = std::thread::Builder::new()
            .name("CPU.CounterOrdering".into())
            .spawn(move || {
                let mut state = timer_state.lock().unwrap();
                loop {
                    if state.closed {
                        return;
                    }
                    if let Some(deadline) = state.deadline {
                        let delay = deadline.duration_since(HostInstant::now());
                        if delay.is_zero() {
                            state.deadline = None;
                            drop(state);
                            release_state(&timer_state, timeout, HostInstant::now);
                            state = timer_state.lock().unwrap();
                        } else {
                            state = timer_wake.wait_timeout(state, delay).unwrap().0;
                        }
                    } else {
                        state = timer_wake.wait(state).unwrap();
                    }
                }
            })
            .expect("counter timer thread");
        Self {
            counters: CounterOrdering {
                enabled,
                state,
                timeout,
                wake,
            },
            thread: Some(thread),
        }
    }
}
impl CounterOrdering {
    pub fn report(&self) -> CounterReportId {
        if !self.enabled {
            return CounterReportId(0);
        }
        let mut state = self.state.lock().unwrap();
        state.issued += 1;
        let id = state.issued;
        state.outstanding.insert(id);
        self.state.publish_busy(&state);
        CounterReportId(id)
    }
    pub fn complete(&self, id: CounterReportId) {
        if id.0 == 0 {
            return;
        }
        {
            let mut state = self.state.lock().unwrap();
            if state.outstanding.remove(&id.0) {
                self.state.publish_busy(&state);
            }
        }
        self.release();
    }
    pub(crate) fn must_order(&self) -> bool {
        self.enabled && self.state.busy.load(Ordering::Acquire)
    }
    /// GPU syncpoint and ordinary-memory actions do not reenter this ordering
    /// state: an immediately executed signal holds its mutex.
    pub(crate) fn signal(&self, signal: impl FnOnce() + Send + 'static) -> bool {
        let mut state = self.state.lock().unwrap();
        if state.outstanding.is_empty() && state.held.is_empty() {
            signal();
            return false;
        }
        let required = state.issued;
        let now = HostInstant::now();
        state.held.push_back(Held {
            required,
            since: now,
            signal: Box::new(signal),
        });
        self.state.publish_busy(&state);
        state.deadline = now.checked_add(self.timeout);
        drop(state);
        self.wake.notify_one();
        true
    }
    pub(crate) fn shutdown(&self) {
        self.cancel_signals();
        self.state.lock().unwrap().closed = true;
        self.wake.notify_one();
    }
    pub(crate) fn cancel_signals(&self) {
        let mut state = self.state.lock().unwrap();
        state.held.clear();
        state.outstanding.clear();
        state.deadline = None;
        self.state.publish_busy(&state);
        self.wake.notify_one();
    }
    fn release(&self) {
        self.release_with_clock(HostInstant::now);
    }
    #[cfg(test)]
    fn release_at(&self, now: HostInstant) {
        self.release_with_clock(|| now);
    }
    fn release_with_clock(&self, clock: impl Fn() -> HostInstant) {
        if release_state(&self.state, self.timeout, clock) {
            self.wake.notify_one();
        }
    }
}

fn release_state(
    shared: &CounterShared,
    timeout: Duration,
    clock: impl Fn() -> HostInstant,
) -> bool {
    let mut state = shared.lock().unwrap();
    let now = clock();
    let mut forced = 0;
    let mut oldest = Duration::ZERO;
    let landed = state.outstanding.first().copied();
    while let Some(held) = state.held.front() {
        let waiting = landed.is_some_and(|id| id <= held.required);
        if waiting {
            let age = now.duration_since(held.since);
            if age < timeout {
                break;
            }
            forced += 1;
            oldest = oldest.max(age);
            state.timed_out += 1;
        }
        let signal = state.held.pop_front().unwrap().signal;
        shared.publish_busy(&state);
        signal();
    }
    let rearmed = !state.held.is_empty();
    state.deadline = if rearmed {
        now.checked_add(timeout)
    } else {
        None
    };
    let warning = state.forced_warning(forced, oldest, now);
    drop(state);
    if let Some((count, oldest_ms, outstanding, total)) = warning {
        log::warn!(target: "Gpu", "Counter ordering: released {count} held signal(s) after {oldest_ms} ms without the values of {outstanding} pending counter report(s) (expected: every report gets a value within a few ms; {total} forced in total).");
    }
    rearmed
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    pub(crate) fn ordering(timeout: Duration) -> CounterOrderingOwner {
        CounterOrderingOwner::new(timeout)
    }
    #[test]
    fn held_signals_extend_timeout_and_results_release_promptly() {
        let ordering = CounterOrderingOwner::default();
        // Drive deadlines explicitly instead of depending on test scheduling.
        let report = ordering.report();
        let values = Arc::new(Mutex::new(Vec::new()));
        let first = values.clone();
        ordering.signal(move || first.lock().unwrap().push(1));
        let previous_deadline = ordering.state.lock().unwrap().deadline.unwrap();
        let second = values.clone();
        ordering.signal(move || second.lock().unwrap().push(2));
        assert!(ordering.state.lock().unwrap().deadline.unwrap() >= previous_deadline);
        assert!(values.lock().unwrap().is_empty());
        ordering.complete(report);
        assert_eq!(*values.lock().unwrap(), [1, 2]);
        assert_eq!(ordering.state.lock().unwrap().timed_out, 0);
    }
    struct WarningLogger;
    static LOGGER: WarningLogger = WarningLogger;
    thread_local! {
        static WARNINGS: std::cell::RefCell<Vec<(log::Level, String, String)>> = const {
            std::cell::RefCell::new(Vec::new())
        };
    }
    impl log::Log for WarningLogger {
        fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
            metadata.target() == "Gpu" && metadata.level() == log::Level::Warn
        }
        fn log(&self, record: &log::Record<'_>) {
            if self.enabled(record.metadata()) {
                WARNINGS.with_borrow_mut(|warnings| {
                    warnings.push((
                        record.level(),
                        record.target().to_owned(),
                        record.args().to_string(),
                    ))
                });
            }
        }
        fn flush(&self) {}
    }
    #[test]
    fn forced_release_warnings_count_reports_and_limit_rate() {
        log::set_logger(&LOGGER).unwrap();
        log::set_max_level(log::LevelFilter::Warn);
        WARNINGS.with_borrow_mut(Vec::clear);
        let ordering = CounterOrderingOwner::default();
        let supported = ordering.report();
        for _ in 0..4096 {
            ordering.report();
        }
        let delivered = Arc::new(Mutex::new(Vec::new()));
        let origin = HostInstant::now();
        let force = |at: Duration, signals: &[(u32, u64)]| {
            for (value, _) in signals {
                let delivered = delivered.clone();
                let value = *value;
                assert!(ordering.signal(move || delivered.lock().unwrap().push(value)));
            }
            {
                let mut state = ordering.state.lock().unwrap();
                for (held, (_, age)) in state.held.iter_mut().zip(signals) {
                    held.since = origin + (at - Duration::from_millis(*age));
                }
            }
            ordering.release_at(origin + at);
        };
        let expected_warning = |count, age, outstanding, total| {
            (
                log::Level::Warn,
                "Gpu".to_owned(),
                format!(
                    "Counter ordering: released {count} held signal(s) after {age} ms without the values of {outstanding} pending counter report(s) (expected: every report gets a value within a few ms; {total} forced in total)."
                ),
            )
        };
        let now = Duration::from_secs(1);
        force(now, &[(1, 150), (2, 80)]);
        assert_eq!(WARNINGS.take(), vec![expected_warning(2, 150, 4097, 2)]);
        ordering.complete(supported);
        assert!(
            WARNINGS.take().is_empty(),
            "report completion is not a forced release"
        );
        force(now + Duration::from_millis(999), &[(3, 70)]);
        assert!(
            WARNINGS.take().is_empty(),
            "warnings are limited to one per second"
        );
        ordering.release_at(origin + now + Duration::from_secs(1));
        assert!(
            WARNINGS.take().is_empty(),
            "quiet release must not emit suppressed counts"
        );
        force(now + Duration::from_secs(1), &[(4, 90), (5, 60)]);
        assert_eq!(WARNINGS.take(), vec![expected_warning(3, 90, 4096, 5)]);
        assert_eq!(*delivered.lock().unwrap(), [1, 2, 3, 4, 5]);
        assert_eq!(ordering.state.lock().unwrap().timed_out, 5);
        ordering.cancel_signals();
        let report = ordering.report();
        force(now + Duration::from_secs(2), &[(6, 100), (7, 10)]);
        assert_eq!(WARNINGS.take(), vec![expected_warning(1, 100, 1, 6)]);
        assert_eq!(*delivered.lock().unwrap(), [1, 2, 3, 4, 5, 6]);
        ordering.complete(report);
        assert_eq!(*delivered.lock().unwrap(), [1, 2, 3, 4, 5, 6, 7]);
        assert!(
            WARNINGS.take().is_empty(),
            "normal completion must not warn"
        );
        ordering.report();
        let cancelled = delivered.clone();
        ordering.signal(move || cancelled.lock().unwrap().push(8));
        ordering.cancel_signals();
        ordering.release_at(origin + now + Duration::from_secs(3));
        assert_eq!(*delivered.lock().unwrap(), [1, 2, 3, 4, 5, 6, 7]);
        assert!(
            WARNINGS.take().is_empty(),
            "cancellation must not force a signal"
        );
    }
}
