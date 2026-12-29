use jinnxd_common::host_time::HostInstant;
use jinnxd_cpu::guest::SystemRegisterSource;
use std::sync::{
    Mutex, MutexGuard,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};

const NANOSECONDS_PER_SECOND: u128 = 1_000_000_000;

#[derive(Clone, Copy)]
struct State {
    last_ns: u128,
    accumulated_ns: u128,
    scalar: u32,
    paused: bool,
}
impl State {
    fn elapsed_ns_at(&self, now: u128) -> u128 {
        if self.paused {
            return self.accumulated_ns;
        }
        let delta = now.saturating_sub(self.last_ns);
        let scalar = u128::from(self.scalar);
        // Divide before multiplying so saturation applies to the scaled result.
        let elapsed = (delta / 100)
            .saturating_mul(scalar)
            .saturating_add((delta % 100) * scalar / 100);
        self.accumulated_ns.saturating_add(elapsed)
    }
    fn sample_at(&mut self, now: u128) {
        self.accumulated_ns = self.elapsed_ns_at(now);
        self.last_ns = now;
    }
    fn counter_at(&self, now: u128, frequency: u64) -> u64 {
        let ns = self.elapsed_ns_at(now);
        // Clamp before multiplying, so the product stays within 128 bits.
        let max_counter_ns =
            (u128::from(u64::MAX) * NANOSECONDS_PER_SECOND).div_ceil(u128::from(frequency));
        if ns >= max_counter_ns {
            u64::MAX
        } else {
            (ns * u128::from(frequency) / NANOSECONDS_PER_SECOND) as u64
        }
    }
}
pub(crate) struct GuestClock {
    epoch: HostInstant,
    /// Counter ticks per second, fixed by the guest target.
    frequency: u64,
    state: Mutex<State>,
    sequence: AtomicU64,
    last_ns: [AtomicU64; 2],
    accumulated_ns: [AtomicU64; 2],
    scalar: AtomicU32,
    paused: AtomicBool,
}
impl GuestClock {
    pub(crate) fn new(frequency: u64) -> Self {
        Self {
            epoch: HostInstant::now(),
            frequency,
            state: Mutex::new(State {
                last_ns: 0,
                accumulated_ns: 0,
                scalar: 100,
                paused: false,
            }),
            sequence: AtomicU64::new(0),
            last_ns: [AtomicU64::new(0), AtomicU64::new(0)],
            accumulated_ns: [AtomicU64::new(0), AtomicU64::new(0)],
            scalar: AtomicU32::new(100),
            paused: AtomicBool::new(false),
        }
    }
    fn host_elapsed_ns(&self) -> u128 {
        u128::from(
            HostInstant::now()
                .as_nanos()
                .saturating_sub(self.epoch.as_nanos()),
        )
    }
    fn begin_transition(&self) -> (MutexGuard<'_, State>, u64) {
        let mut state = self.state.lock().unwrap();
        let odd = self.sequence.load(Ordering::SeqCst).wrapping_add(1);
        // Readers must stop before we sample the transition's time. Otherwise
        // an old running snapshot could advance beyond the new paused anchor.
        self.sequence.store(odd, Ordering::SeqCst);
        state.sample_at(self.host_elapsed_ns());
        (state, odd)
    }
    fn publish(&self, state: &State, odd: u64) {
        self.last_ns[0].store(state.last_ns as u64, Ordering::SeqCst);
        self.last_ns[1].store((state.last_ns >> 64) as u64, Ordering::SeqCst);
        self.accumulated_ns[0].store(state.accumulated_ns as u64, Ordering::SeqCst);
        self.accumulated_ns[1].store((state.accumulated_ns >> 64) as u64, Ordering::SeqCst);
        self.scalar.store(state.scalar, Ordering::SeqCst);
        self.paused.store(state.paused, Ordering::SeqCst);
        self.sequence.store(odd.wrapping_add(1), Ordering::SeqCst);
    }
    fn try_snapshot(&self) -> Option<(State, u128)> {
        let before = self.sequence.load(Ordering::SeqCst);
        if before & 1 != 0 {
            return None;
        }
        let state = State {
            last_ns: u128::from(self.last_ns[0].load(Ordering::SeqCst))
                | (u128::from(self.last_ns[1].load(Ordering::SeqCst)) << 64),
            accumulated_ns: u128::from(self.accumulated_ns[0].load(Ordering::SeqCst))
                | (u128::from(self.accumulated_ns[1].load(Ordering::SeqCst)) << 64),
            scalar: self.scalar.load(Ordering::SeqCst),
            paused: self.paused.load(Ordering::SeqCst),
        };
        // Keep the time sample inside the version bracket as well as the fields.
        let now = if state.paused || state.scalar == 0 {
            state.last_ns
        } else {
            self.host_elapsed_ns()
        };
        // All fields use the same SeqCst order: equal even versions exclude a
        // writer and therefore exclude mixed u128 limbs or configuration fields.
        (self.sequence.load(Ordering::SeqCst) == before).then_some((state, now))
    }
    pub(crate) fn set_paused(&self, paused: bool) {
        let (mut state, odd) = self.begin_transition();
        state.paused = paused;
        self.publish(&state, odd);
    }
    pub(crate) fn set_scalar(&self, scalar: u32) {
        let (mut state, odd) = self.begin_transition();
        state.scalar = scalar;
        self.publish(&state, odd);
    }
    pub(crate) fn scalar(&self) -> u32 {
        self.scalar.load(Ordering::SeqCst)
    }
}
#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "the native system-register source requires an unsafe implementation of its sampling contract"
)]
// SAFETY: Counter sampling uses fixed-size atomics, `HostInstant::now` (no panic or
// floating point, by its contract) and bounded integer arithmetic; frequency is
// constant. Neither path panics or changes FP control.
unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for GuestClock {}
impl SystemRegisterSource for GuestClock {
    #[cfg(target_arch = "x86_64")]
    fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
        Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
    }
    fn counter(&self) -> u64 {
        loop {
            if let Some((state, now)) = self.try_snapshot() {
                return state.counter_at(now, self.frequency);
            }
            std::hint::spin_loop();
        }
    }
    fn frequency(&self) -> u64 {
        self.frequency
    }
}

#[cfg(test)]
mod tests;
