use super::clock::Counter;
use jinnxd_common::host_time::HostInstant;
use std::io;

#[cfg(any(target_os = "windows", test))]
pub(crate) mod precise_wait;

#[cfg(any(target_os = "windows", test))]
fn deadline_ticks(counter: &Counter, epoch: HostInstant, deadline: HostInstant) -> i64 {
    let relative = deadline.duration_since(epoch);
    // Deadline conversion rounds ticks up to nanoseconds. Rounding back down
    // avoids delaying the blocking wake by another tick; expiry still checks
    // the original deadline before delivery.
    let delta = (relative.as_nanos() * counter.frequency as u128 / 1_000_000_000)
        .min(i64::MAX as u128) as i64;
    counter.epoch.saturating_add(delta)
}

#[cfg(any(target_os = "windows", test))]
fn measurement_duration_us(frequency: i64, read_ticks: i64) -> u32 {
    if read_ticks >= frequency / 4_000_000 {
        4
    } else {
        1
    }
}

/// Asks the host to wake the calling thread from timed waits as close to their
/// deadline as it can.
pub(crate) fn request_minimum_timer_slack() {
    #[cfg(target_os = "linux")]
    {
        // Zero restores the thread's default timer slack.
        const MINIMUM_TIMER_SLACK_NS: libc::c_ulong = 1;
        let unused: libc::c_ulong = 0;
        #[expect(unsafe_code, reason = "Linux exposes thread timer slack through prctl")]
        // SAFETY: All four variadic arguments are unsigned long values.
        // PR_SET_TIMERSLACK takes a nanosecond count and uses no pointers.
        let result = unsafe {
            libc::prctl(
                libc::PR_SET_TIMERSLACK,
                MINIMUM_TIMER_SLACK_NS,
                unused,
                unused,
                unused,
            )
        };
        if result == -1 {
            let error = std::io::Error::last_os_error();
            log::warn!(target: "Kernel", "Failed to reduce timer slack ({error})");
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) struct HostClock(Counter);

#[cfg(target_os = "linux")]
impl HostClock {
    pub(crate) fn new(epoch: HostInstant) -> io::Result<Self> {
        // Host clock ticks on Linux are CLOCK_MONOTONIC nanoseconds, including
        // their absolute epoch.
        Ok(Self(Counter {
            frequency: 1_000_000_000,
            epoch: epoch.as_nanos() as i64,
        }))
    }

    pub(crate) fn deadline(&self, timeout: i64) -> io::Result<u64> {
        let now = HostInstant::now().as_nanos() as i64;
        Ok(self.0.deadline(now, timeout, |point, _| point))
    }
}

#[cfg(target_os = "windows")]
pub(crate) use windows::HostClock;

#[cfg(target_os = "windows")]
#[expect(
    unsafe_code,
    reason = "the Windows clock calls native counter, timer-resolution and delay APIs"
)]
mod windows {
    use super::precise_wait::{PhaseListeners, PrecisionEvent, SpinCache, SpinMeasurements, pause};
    use super::*;
    use crate::timer::clock::{Phase, nanoseconds_to_host_ticks};
    use std::{
        sync::{
            Arc, Condvar, Mutex, OnceLock, Weak,
            atomic::{AtomicBool, AtomicI64, Ordering},
        },
        thread::JoinHandle,
    };
    use windows_sys::{
        Wdk::System::SystemInformation::NtQueryTimerResolution,
        Win32::System::{
            Performance::{QueryPerformanceCounter, QueryPerformanceFrequency},
            Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST},
        },
    };

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtSetTimerResolution(resolution: u32, enabled: u8, current: *mut u32) -> i32;
        fn NtDelayExecution(alertable: u8, interval: *const i64) -> i32;
    }

    fn counter_epoch(now: i64, frequency: i64, epoch: HostInstant) -> Counter {
        let elapsed = epoch.elapsed().as_nanos().min(i64::MAX as u128) as i64;
        Counter {
            frequency,
            epoch: now.wrapping_sub(nanoseconds_to_host_ticks(elapsed, frequency)),
        }
    }

    fn ticks() -> io::Result<i64> {
        let mut value = 0;
        // QPC writes one writable i64 and does not retain its address.
        if unsafe { QueryPerformanceCounter(&mut value) } == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(value)
        }
    }

    fn frequency() -> io::Result<i64> {
        let mut value = 0;
        // QueryPerformanceFrequency writes one writable i64.
        if unsafe { QueryPerformanceFrequency(&mut value) } == 0 {
            return Err(io::Error::last_os_error());
        }
        if value <= 0 {
            return Err(io::Error::other("QPC frequency is not positive"));
        }
        Ok(value)
    }

    fn measure_pause_ns(frequency: i64, duration_us: u32, established_ns: f64) -> f64 {
        let duration_ticks = frequency * i64::from(duration_us) / 1_000_000;
        let mut count = (f64::from(duration_us) * 1_000.0 / established_ns) as u32 + 1;
        let start = ticks().expect("QPC counter became unavailable");
        pause(count);
        let mut elapsed = ticks().expect("QPC counter became unavailable") - start;
        while elapsed < duration_ticks {
            let additional = if elapsed == 0 {
                count / 4
            } else {
                (f64::from(count) * (duration_ticks - elapsed) as f64 / elapsed as f64) as u32 + 1
            }
            .max(4);
            pause(additional);
            elapsed = ticks().expect("QPC counter became unavailable") - start;
            count += additional;
        }
        (elapsed as f64 * 1_000_000_000.0 / (f64::from(count) * frequency as f64))
            .clamp(0.1, 272.0 / 1.5 + 1.0)
    }

    fn resolution(enabled: bool, requested: u32) -> io::Result<()> {
        let mut current = 0;
        // The output points to one writable u32. The phase owner balances its
        // successful resolution request when the last active timer drops.
        let status = unsafe { NtSetTimerResolution(requested, u8::from(enabled), &mut current) };
        if status < 0 {
            Err(io::Error::from_raw_os_error(status))
        } else {
            Ok(())
        }
    }

    struct PhaseState {
        granularity_ns: i64,
        granularity_ticks: i64,
        last_ticks: AtomicI64,
        stopped: AtomicBool,
        listeners: Mutex<PhaseListeners>,
        spins: SpinCache,
    }

    struct PhaseOwner {
        state: Arc<PhaseState>,
        worker: Option<JoinHandle<()>>,
        requested: u32,
    }

    type PhaseRegistry = (Mutex<Option<Weak<PhaseOwner>>>, Condvar);
    static PHASE: OnceLock<PhaseRegistry> = OnceLock::new();

    fn shared_phase(frequency: i64) -> io::Result<Arc<PhaseOwner>> {
        let (slot, changed) = PHASE.get_or_init(|| (Mutex::new(None), Condvar::new()));
        let mut slot = slot.lock().unwrap();
        loop {
            match slot.as_ref() {
                Some(weak) => {
                    if let Some(owner) = weak.upgrade() {
                        return Ok(owner);
                    }
                    // Final Drop must release the prior resolution request
                    // before another owner can acquire one.
                    slot = changed.wait(slot).unwrap();
                }
                None => {
                    let owner = Arc::new(PhaseOwner::new(frequency)?);
                    *slot = Some(Arc::downgrade(&owner));
                    return Ok(owner);
                }
            }
        }
    }

    impl PhaseOwner {
        fn new(frequency: i64) -> io::Result<Self> {
            let (mut maximum, mut minimum, mut current) = (0, 0, 0);
            // Each output points to an independent writable u32; the API
            // only writes those values during this call.
            let status =
                unsafe { NtQueryTimerResolution(&mut maximum, &mut minimum, &mut current) };
            if status < 0 {
                return Err(io::Error::from_raw_os_error(status));
            }
            let requested = if minimum > 0 {
                minimum.max(5_000)
            } else {
                current
            };
            let granularity_ns = i64::from(requested) * 100;
            // Frequency/1000 is truncated before the tick width is calculated.
            let granularity_ticks = granularity_ns * (frequency / 1_000) / 1_000_000;
            if granularity_ns <= 0 || granularity_ticks <= 0 {
                return Err(io::Error::other(
                    "Windows timer granularity is not positive",
                ));
            }
            let state = Arc::new(PhaseState {
                granularity_ns,
                granularity_ticks,
                last_ticks: AtomicI64::new(ticks()?),
                stopped: AtomicBool::new(false),
                listeners: Mutex::new(PhaseListeners::default()),
                spins: SpinCache::default(),
            });
            resolution(true, requested)?;
            let worker_state = state.clone();
            let (ready, initialized) = std::sync::mpsc::sync_channel(1);
            let worker = std::thread::Builder::new()
                .name("kernel-clock-phase".into())
                .spawn(move || {
                    // The pseudo handle belongs to this worker and is not closed.
                    let status =
                        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
                    if status == 0 {
                        let _ = ready.send(Err(io::Error::last_os_error()));
                        return;
                    }
                    let _ = ready.send(Ok(()));
                    let mut measurements = SpinMeasurements::default();
                    while !worker_state.stopped.load(Ordering::Acquire) {
                        let interval = -1i64;
                        let _ = resolution(true, requested);
                        // A negative relative interval requests the next OS tick.
                        // The pointer is valid for the duration of this call.
                        unsafe { NtDelayExecution(0, &interval) };
                        let now = ticks().expect("QPC counter became unavailable");
                        {
                            let mut listeners = worker_state.listeners.lock().unwrap();
                            // Registration and phase publication share this lock:
                            // either registration observes the new phase or this
                            // tick observes its listener before the timer blocks.
                            worker_state.last_ticks.store(now, Ordering::Release);
                            listeners.tick(now.wrapping_add(worker_state.granularity_ticks));
                        }
                        if worker_state.spins.requested()
                            && worker_state.spins.take_request(HostInstant::now())
                        {
                            if frequency < 1_000_000 {
                                worker_state.spins.disable_measurement();
                            } else {
                                // Calibration follows listener delivery and holds
                                // no timer/event/listener lock. Idle ticks do not
                                // request it; actual normalized spinning does.
                                let start = ticks().expect("QPC counter became unavailable");
                                let elapsed =
                                    ticks().expect("QPC counter became unavailable") - start;
                                let duration = measurement_duration_us(frequency, elapsed);
                                let policy = measurements.update(|established| {
                                    measure_pause_ns(frequency, duration, established)
                                });
                                worker_state.spins.publish(policy, HostInstant::now());
                            }
                        }
                    }
                });
            let worker = match worker {
                Ok(worker) => worker,
                Err(error) => {
                    let _ = resolution(false, requested);
                    return Err(error);
                }
            };
            if let Err(error) = initialized.recv().unwrap_or_else(|_| {
                Err(io::Error::other("Windows timer phase failed to initialize"))
            }) {
                let _ = worker.join();
                let _ = resolution(false, requested);
                return Err(error);
            }
            Ok(Self {
                state,
                worker: Some(worker),
                requested,
            })
        }

        fn adjust(&self, point: i64, timeout: i64) -> i64 {
            Phase {
                granularity_ns: self.state.granularity_ns,
                granularity_ticks: self.state.granularity_ticks,
                last_ticks: self.state.last_ticks.load(Ordering::Acquire),
            }
            .adjust(point, timeout)
        }
    }

    impl Drop for PhaseOwner {
        fn drop(&mut self) {
            let (slot, changed) = PHASE.get().expect("phase owner is registered");
            let mut slot = slot.lock().unwrap();
            self.state.stopped.store(true, Ordering::Release);
            // The worker touches only its private state and OS counter, so it
            // can finish while final Drop holds the registry lock.
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            let _ = resolution(false, self.requested);
            *slot = None;
            changed.notify_all();
        }
    }

    pub(crate) struct HostClock {
        counter: Counter,
        phase: Arc<PhaseOwner>,
        epoch: HostInstant,
    }

    impl HostClock {
        pub(crate) fn new(epoch: HostInstant) -> io::Result<Self> {
            let frequency = frequency()?;
            let phase = shared_phase(frequency)?;
            Ok(Self {
                counter: counter_epoch(ticks()?, frequency, epoch),
                phase,
                epoch,
            })
        }

        pub(crate) fn deadline(&self, timeout: i64) -> io::Result<u64> {
            Ok(self.counter.deadline(ticks()?, timeout, |point, timeout| {
                self.phase.adjust(point, timeout)
            }))
        }

        pub(crate) fn wait_until(
            &self,
            deadline: HostInstant,
            event: &Arc<PrecisionEvent>,
            token: u64,
            revision: u64,
        ) {
            // Use the same counter/host-instant epoch as deadline conversion. A
            // fresh QPC read after measuring a relative wait would add the
            // interval between those reads to the listener's wake point.
            let point = deadline_ticks(&self.counter, self.epoch, deadline);
            // The Windows sleep biases only its blocking wake point. Expiry
            // still checks the original deadline, including phase adjustment.
            let bias = 50_000 * (self.counter.frequency / 1_000) / 1_000_000;
            let id = {
                let mut listeners = self.phase.state.listeners.lock().unwrap();
                let next_tick = self
                    .phase
                    .state
                    .last_ticks
                    .load(Ordering::Acquire)
                    .wrapping_add(self.phase.state.granularity_ticks);
                listeners.register(point.saturating_add(bias), next_tick, event)
            };
            if let Some(id) = id {
                event.wait(token);
                // The event mutex was released by wait. Cancellation cannot
                // deadlock a phase notifier holding the listener mutex.
                self.phase.state.listeners.lock().unwrap().cancel(id);
            }
            event.finish(deadline, revision, &self.phase.state.spins);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn expensive_counter_reads_extend_the_short_calibration_window() {
        assert_eq!(measurement_duration_us(24_000_000, 5), 1);
        assert_eq!(measurement_duration_us(24_000_000, 6), 4);
        assert_eq!(measurement_duration_us(1_000_000, 0), 4);
    }

    #[test]
    fn absolute_deadline_round_trip_does_not_delay_the_listener() {
        let epoch = HostInstant::now();
        let counter = Counter {
            frequency: 24_000_000,
            epoch: 12_000,
        };
        let relative = counter.deadline(12_001, 0, |point, _| point);
        assert_eq!(relative, 42);
        assert_eq!(
            deadline_ticks(&counter, epoch, epoch + Duration::from_nanos(relative)),
            12_001
        );
        assert_eq!(deadline_ticks(&counter, epoch, epoch), 12_000);
        assert_eq!(
            deadline_ticks(&counter, epoch, epoch + Duration::from_nanos(41)),
            12_000
        );
    }
}
