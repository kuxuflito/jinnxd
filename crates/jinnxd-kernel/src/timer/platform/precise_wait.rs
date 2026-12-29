use jinnxd_common::host_time::HostInstant;
use std::sync::{
    Arc, Condvar, Mutex, Weak,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};

const NORMALIZED_PAUSE_NS: f64 = 37.0;
const MAX_BATCH_NS: f64 = 272.0;
const REFRESH_MS: u64 = 4_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SpinPolicy {
    factor: u32,
    cap: u32,
}

impl Default for SpinPolicy {
    fn default() -> Self {
        Self { factor: 1, cap: 7 }
    }
}

impl SpinPolicy {
    fn from_pause_ns(ns: f64) -> Self {
        let ns = ns.clamp(0.1, MAX_BATCH_NS / 1.5 + 1.0);
        let factor = (NORMALIZED_PAUSE_NS / ns + 0.5) as u32;
        let factor = factor.max(1);
        let cap = (MAX_BATCH_NS / (f64::from(factor) * ns) + 0.5) as u32;
        Self {
            factor,
            cap: cap.max(1),
        }
    }

    fn raw_count(self, round: u32) -> u32 {
        (1 << round).min(self.cap) * self.factor
    }

    fn packed(self) -> u32 {
        self.factor | (self.cap << 16)
    }
}

pub(super) fn pause(count: u32) {
    for _ in 0..count {
        std::hint::spin_loop();
    }
}

/// The phase worker owns measurements; timer tails read one coherent policy
/// and request calibration only when normalized spinning is actually used.
pub(super) struct SpinCache {
    epoch: HostInstant,
    policy: AtomicU32,
    next_measurement_ms: AtomicU64,
    requested: AtomicBool,
}

impl Default for SpinCache {
    fn default() -> Self {
        Self {
            epoch: HostInstant::now(),
            policy: AtomicU32::new(SpinPolicy::default().packed()),
            next_measurement_ms: AtomicU64::new(0),
            requested: AtomicBool::new(false),
        }
    }
}

impl SpinCache {
    fn elapsed_ms(&self, now: HostInstant) -> u64 {
        now.duration_since(self.epoch)
            .as_millis()
            .min(u128::from(u64::MAX)) as u64
    }

    fn read(&self, now: HostInstant) -> SpinPolicy {
        if self.elapsed_ms(now) >= self.next_measurement_ms.load(Ordering::Acquire)
            && !self.requested.load(Ordering::Relaxed)
        {
            self.requested.store(true, Ordering::Release);
        }
        let packed = self.policy.load(Ordering::Acquire);
        SpinPolicy {
            factor: packed & 0xffff,
            cap: packed >> 16,
        }
    }

    pub(super) fn requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    pub(super) fn take_request(&self, now: HostInstant) -> bool {
        self.requested.swap(false, Ordering::AcqRel)
            && self.elapsed_ms(now) >= self.next_measurement_ms.load(Ordering::Acquire)
    }

    pub(super) fn publish(&self, policy: SpinPolicy, now: HostInstant) {
        self.policy.store(policy.packed(), Ordering::Release);
        self.next_measurement_ms.store(
            self.elapsed_ms(now).saturating_add(REFRESH_MS),
            Ordering::Release,
        );
    }

    pub(super) fn disable_measurement(&self) {
        self.next_measurement_ms.store(u64::MAX, Ordering::Release);
    }
}

pub(super) struct SpinMeasurements {
    samples: [f64; 8],
    next: usize,
    initialized: bool,
    established_ns: f64,
}

impl Default for SpinMeasurements {
    fn default() -> Self {
        Self {
            samples: [0.0; 8],
            next: 0,
            initialized: false,
            established_ns: NORMALIZED_PAUSE_NS,
        }
    }
}

impl SpinMeasurements {
    pub(super) fn update(&mut self, mut sample: impl FnMut(f64) -> f64) -> SpinPolicy {
        if self.initialized {
            self.samples[self.next] = sample(self.established_ns);
            self.next = (self.next + 1) % self.samples.len();
        } else {
            for index in 0..self.samples.len() {
                let ns = sample(self.established_ns);
                self.samples[index] = ns;
                if index == 0 || ns < self.established_ns {
                    self.established_ns = ns;
                }
            }
            self.initialized = true;
        }
        self.established_ns = self.samples.iter().copied().fold(f64::INFINITY, f64::min);
        SpinPolicy::from_pause_ns(self.established_ns)
    }
}

/// One timer's blocking wake target. Tick wakes and deadline changes have
/// separate sequences so a tick does not interrupt the final precision tail.
pub(crate) struct PrecisionEvent {
    sequence: Mutex<u64>,
    changed: Condvar,
    revision: AtomicU64,
    yield_only: bool,
}

impl Default for PrecisionEvent {
    fn default() -> Self {
        Self {
            sequence: Mutex::new(0),
            changed: Condvar::new(),
            revision: AtomicU64::new(0),
            yield_only: std::thread::available_parallelism().map_or(true, |count| count.get() == 1),
        }
    }
}

impl PrecisionEvent {
    pub(crate) fn token(&self) -> u64 {
        *self.sequence.lock().unwrap()
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    pub(crate) fn signal(&self) {
        let mut sequence = self.sequence.lock().unwrap();
        *sequence = sequence.wrapping_add(1);
        drop(sequence);
        self.changed.notify_one();
    }

    pub(crate) fn change(&self) {
        self.revision.fetch_add(1, Ordering::Release);
        self.signal();
    }

    pub(crate) fn wait(&self, token: u64) {
        let mut sequence = self.sequence.lock().unwrap();
        while *sequence == token {
            sequence = self.changed.wait(sequence).unwrap();
        }
    }

    pub(super) fn finish(&self, deadline: HostInstant, revision: u64, policy: &SpinCache) {
        let mut spins = 0;
        while self.revision() == revision {
            let now = HostInstant::now();
            if now >= deadline {
                break;
            }
            // The precision tail spins and yields, never falling back to a
            // millisecond sleep. No timer or listener lock is held here.
            if self.yield_only || spins == 10 {
                std::thread::yield_now();
                spins = 0;
            } else {
                pause(policy.read(now).raw_count(spins));
                spins += 1;
            }
        }
    }
}

struct Listener {
    id: u64,
    point: i64,
    target: Weak<PrecisionEvent>,
}

#[derive(Default)]
pub(super) struct PhaseListeners {
    next_id: u64,
    pending: Vec<Listener>,
}

impl PhaseListeners {
    pub(super) fn register(
        &mut self,
        point: i64,
        next_tick: i64,
        target: &Arc<PrecisionEvent>,
    ) -> Option<u64> {
        if next_tick > point {
            return None;
        }
        let id = self.next_id;
        self.next_id = id
            .checked_add(1)
            .expect("timer listener sequence exhausted");
        self.pending.push(Listener {
            id,
            point,
            target: Arc::downgrade(target),
        });
        Some(id)
    }

    pub(super) fn cancel(&mut self, id: u64) {
        self.pending.retain(|listener| listener.id != id);
    }

    pub(super) fn tick(&mut self, next_tick: i64) {
        self.pending.retain(|listener| {
            let Some(target) = listener.target.upgrade() else {
                return false;
            };
            if next_tick > listener.point {
                target.signal();
                false
            } else {
                true
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn phase_crossing_wakes_due_listener_and_keeps_boundary() {
        let mut listeners = PhaseListeners::default();
        let first = Arc::new(PrecisionEvent::default());
        let second = Arc::new(PrecisionEvent::default());
        let token = first.token();
        let revision = first.revision();
        listeners.register(100, 50, &first).unwrap();
        listeners.register(200, 50, &second).unwrap();
        listeners.tick(100);
        assert_eq!(first.token(), token);
        listeners.tick(101);
        assert_ne!(first.token(), token);
        assert_eq!(first.revision(), revision);
        assert_eq!(second.token(), 0);
        first.wait(token); // Notification before entering the wait is retained.
        assert!(listeners.register(100, 101, &first).is_none());
    }

    #[test]
    fn cancelling_old_identity_keeps_new_wait_on_same_target() {
        let mut listeners = PhaseListeners::default();
        let target = Arc::new(PrecisionEvent::default());
        let old = listeners.register(100, 50, &target).unwrap();
        listeners.cancel(old);
        let new = listeners.register(200, 50, &target).unwrap();
        assert_ne!(old, new);
        listeners.cancel(old);
        listeners.tick(101);
        assert_eq!(target.token(), 0);
        listeners.tick(201);
        assert_eq!(target.token(), 1);
    }

    #[test]
    fn deadline_change_interrupts_precision_tail_and_blocked_timer() {
        let target = Arc::new(PrecisionEvent::default());
        let token = target.token();
        let revision = target.revision();
        target.change();
        target.wait(token);
        // A stale revision must return before this future point. The worker's
        // own deadline also bounds cleanup if interruption regresses.
        let (done, received) = std::sync::mpsc::channel();
        let worker_target = target.clone();
        let worker = std::thread::spawn(move || {
            worker_target.finish(
                HostInstant::now() + Duration::from_secs(10),
                revision,
                &SpinCache::default(),
            );
            done.send(()).unwrap();
        });
        let completed = received.recv_timeout(Duration::from_secs(2));
        target.change();
        worker.join().unwrap();
        assert!(
            completed.is_ok(),
            "deadline change did not interrupt the tail"
        );
        assert_ne!(target.revision(), revision);
    }

    #[test]
    fn listener_does_not_retain_a_retired_wake_target() {
        let mut listeners = PhaseListeners::default();
        let target = Arc::new(PrecisionEvent::default());
        let weak = Arc::downgrade(&target);
        listeners.register(100, 50, &target).unwrap();
        drop(target);
        assert!(weak.upgrade().is_none());
        listeners.tick(101);
        assert!(listeners.pending.is_empty());
    }

    #[test]
    fn normalized_batches_keep_defaults_and_processor_bounds() {
        let default = SpinPolicy::default();
        assert_eq!(default.raw_count(0), 1);
        assert_eq!(default.raw_count(9), 7);
        assert_eq!(SpinPolicy::from_pause_ns(37.0), default);
        let fast = SpinPolicy::from_pause_ns(0.0);
        assert_eq!(fast.factor, 370);
        assert_eq!(fast.raw_count(9), 2_590);
        let slow = SpinPolicy::from_pause_ns(1_000.0);
        assert_eq!(slow.factor, 1);
        assert_eq!(slow.raw_count(9), 1);
        for ns in [0.1, 1.0, 15.0, 24.0, 37.0, 100.0, 1_000.0] {
            let policy = SpinPolicy::from_pause_ns(ns);
            assert!((1..=370).contains(&policy.factor));
            assert!((1..=12).contains(&policy.cap));
            for round in 0..10 {
                assert!(policy.raw_count(round) <= policy.factor * policy.cap);
            }
        }
    }

    #[test]
    fn refresh_replaces_one_sample_and_retires_the_old_minimum() {
        let mut measurements = SpinMeasurements::default();
        let mut initial = [1.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0].into_iter();
        assert_eq!(
            measurements.update(|_| initial.next().unwrap()),
            SpinPolicy::from_pause_ns(1.0)
        );
        assert!(initial.next().is_none());
        let mut calls = 0;
        assert_eq!(
            measurements.update(|previous| {
                assert_eq!(previous, 1.0);
                calls += 1;
                40.0
            }),
            SpinPolicy::from_pause_ns(40.0)
        );
        assert_eq!(calls, 1);
        assert_eq!(measurements.update(|_| 1.0), SpinPolicy::from_pause_ns(1.0));
        for _ in 0..7 {
            assert_eq!(
                measurements.update(|_| 40.0),
                SpinPolicy::from_pause_ns(1.0)
            );
        }
        assert_eq!(
            measurements.update(|_| 40.0),
            SpinPolicy::from_pause_ns(40.0)
        );
    }

    #[test]
    fn calibration_on_use_respects_refresh_and_low_frequency() {
        let cache = SpinCache::default();
        let now = cache.epoch;
        assert!(!cache.requested());
        assert!(!cache.take_request(now));
        assert_eq!(cache.read(now), SpinPolicy::default());
        assert!(cache.take_request(now));
        let measured = SpinPolicy::from_pause_ns(1.0);
        cache.publish(measured, now);
        assert_eq!(cache.read(now + Duration::from_millis(3_999)), measured);
        assert!(!cache.requested());
        assert!(!cache.take_request(now + Duration::from_secs(10)));
        cache.read(now + Duration::from_secs(4));
        assert!(cache.take_request(now + Duration::from_secs(4)));
        cache.disable_measurement();
        cache.read(now + Duration::from_secs(100));
        assert!(!cache.requested());
        assert_eq!(cache.read(now), measured);
        let low_frequency = SpinCache::default();
        low_frequency.disable_measurement();
        assert_eq!(low_frequency.read(now), SpinPolicy::default());
        assert!(!low_frequency.requested());
    }
}
