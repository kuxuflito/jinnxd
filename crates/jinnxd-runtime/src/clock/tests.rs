use jinnxd_cpu as cpu;
mod raw_execution {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../jinnxd-cpu/tests/support/raw_execution.rs"
    ));
}
use super::*;
use std::{
    sync::{Arc, Barrier, mpsc},
    thread,
    time::Duration,
};

fn running(scalar: u32) -> State {
    State {
        last_ns: 0,
        accumulated_ns: 0,
        scalar,
        paused: false,
    }
}

#[test]
fn transitions_preserve_old_scalar_and_exclude_paused_time() {
    let mut state = running(100);
    state.sample_at(1_000_000_000);
    state.scalar = 200;
    assert_eq!(state.counter_at(2_000_000_000, 19_200_000), 57_600_000);
    state.sample_at(3_000_000_000);
    state.paused = true;
    assert_eq!(state.counter_at(100_000_000_000, 19_200_000), 96_000_000);
    state.sample_at(100_000_000_000);
    state.scalar = 50;
    state.sample_at(200_000_000_000);
    state.paused = false;
    assert_eq!(state.counter_at(202_000_000_000, 19_200_000), 115_200_000);
}

#[test]
fn fractional_scalar_reads_round_from_the_transition_anchor() {
    let mut state = running(150);
    assert_eq!(state.elapsed_ns_at(1), 1);
    assert_eq!(state.elapsed_ns_at(2), 3);
    assert_eq!((state.last_ns, state.accumulated_ns), (0, 0));
    // Setters still commit each interval, even when the property is unchanged.
    state.sample_at(1);
    state.scalar = 150;
    assert_eq!(state.elapsed_ns_at(2), 2);
    state.sample_at(2);
    assert_eq!(state.accumulated_ns, 2);
}

#[test]
fn zero_and_maximum_scalar_keep_the_full_supported_range() {
    let zero = running(0);
    assert_eq!(zero.elapsed_ns_at(u128::MAX), 0);
    let maximum = running(u32::MAX);
    assert_eq!(maximum.elapsed_ns_at(100), u128::from(u32::MAX));
    assert_eq!(maximum.elapsed_ns_at(u128::MAX), u128::MAX);
    assert_eq!(running(1).elapsed_ns_at(u128::MAX), u128::MAX / 100);
    assert_eq!(running(100).elapsed_ns_at(u128::MAX), u128::MAX);
}

#[test]
fn accumulated_time_saturates_and_earlier_samples_add_no_time() {
    let mut state = State {
        last_ns: 10,
        accumulated_ns: u128::MAX - 1,
        scalar: 100,
        paused: false,
    };
    assert_eq!(state.elapsed_ns_at(9), u128::MAX - 1);
    state.sample_at(12);
    assert_eq!(state.accumulated_ns, u128::MAX);
    state.paused = true;
    state.sample_at(u128::MAX);
    assert_eq!(state.counter_at(u128::MAX, 19_200_000), u64::MAX);
}

#[test]
fn counter_conversion_floors_each_rate_and_saturates() {
    let mut state = running(100);
    for (ns, ticks) in [
        (0, 0),
        (52, 0),
        (53, 1),
        (625, 12),
        (1_000_000_000, 19_200_000),
    ] {
        assert_eq!(state.counter_at(ns, 19_200_000), ticks);
    }
    let cutoff = (u128::from(u64::MAX) * 625).div_ceil(12);
    assert_eq!(state.counter_at(cutoff - 1, 19_200_000), u64::MAX - 1);
    assert_eq!(state.counter_at(cutoff, 19_200_000), u64::MAX);
    assert_eq!(state.counter_at(u128::MAX, 19_200_000), u64::MAX);
    // The Switch 2 rate is one tick per 32 ns.
    for (ns, ticks) in [(31, 0), (32, 1), (1_000_000_000, 31_250_000)] {
        assert_eq!(state.counter_at(ns, 31_250_000), ticks);
    }
    let cutoff = u128::from(u64::MAX) * 32;
    assert_eq!(state.counter_at(cutoff - 1, 31_250_000), u64::MAX - 1);
    assert_eq!(state.counter_at(cutoff, 31_250_000), u64::MAX);
    state.accumulated_ns = u128::MAX;
    state.scalar = 0;
    assert_eq!(state.counter_at(0, 19_200_000), u64::MAX);
}

#[test]
fn snapshot_preserves_both_u128_limbs() {
    let clock = GuestClock::new(19_200_000);
    let expected = State {
        last_ns: (1_u128 << 100) + 17,
        accumulated_ns: (1_u128 << 110) + 31,
        scalar: u32::MAX,
        paused: true,
    };
    let (mut state, odd) = clock.begin_transition();
    *state = expected;
    clock.publish(&state, odd);
    let (snapshot, now) = clock.try_snapshot().unwrap();
    assert_eq!(snapshot.last_ns, expected.last_ns);
    assert_eq!(snapshot.accumulated_ns, expected.accumulated_ns);
    assert_eq!(snapshot.scalar, expected.scalar);
    assert_eq!(snapshot.paused, expected.paused);
    assert_eq!(now, expected.last_ns);
    assert_eq!(clock.counter(), u64::MAX);
}

#[test]
fn readers_reject_partial_and_accept_published_transitions() {
    let clock = GuestClock::new(19_200_000);
    let (mut state, odd) = clock.begin_transition();
    clock.last_ns[0].store(999, Ordering::SeqCst);
    clock.scalar.store(200, Ordering::SeqCst);
    assert!(clock.try_snapshot().is_none());
    *state = State {
        last_ns: 1_000_000_000,
        accumulated_ns: 2_000_000_000,
        scalar: 50,
        paused: true,
    };
    clock.publish(&state, odd);
    assert_eq!(clock.counter(), 38_400_000);
    assert_eq!(clock.scalar(), 50);
}

#[test]
fn counter_and_scalar_read_without_the_setter_mutex() {
    let clock = Arc::new(GuestClock::new(19_200_000));
    clock.set_paused(true);
    let guard = clock.state.lock().unwrap();
    let (sent, received) = mpsc::channel();
    let reader_clock = clock.clone();
    let reader = thread::spawn(move || {
        sent.send((reader_clock.counter(), reader_clock.scalar()))
            .unwrap();
    });
    let result = received.recv_timeout(Duration::from_secs(30));
    drop(guard);
    reader.join().unwrap();
    assert_eq!(result.unwrap(), (clock.counter(), 100));
    assert_eq!(clock.frequency(), 19_200_000);
}

#[test]
fn sequence_wrap_publishes_a_complete_transition() {
    let clock = GuestClock::new(19_200_000);
    clock.sequence.store(u64::MAX - 1, Ordering::SeqCst);
    clock.set_paused(true);
    assert_eq!(clock.sequence.load(Ordering::SeqCst), 0);
    assert!(clock.try_snapshot().unwrap().0.paused);
    let frozen = clock.counter();
    clock.set_scalar(u32::MAX);
    assert_eq!(clock.counter(), frozen);
}

#[test]
fn concurrent_setters_and_readers_keep_each_reader_monotonic() {
    let clock = Arc::new(GuestClock::new(19_200_000));
    let start = Arc::new(Barrier::new(4));
    let (sent, received) = mpsc::channel();
    let mut workers = Vec::new();
    for role in 0..4 {
        let clock = clock.clone();
        let start = start.clone();
        let sent = sent.clone();
        workers.push(thread::spawn(move || {
            start.wait();
            if role == 0 {
                for i in 0..256 {
                    clock.set_scalar([0, 150, 200][i % 3]);
                }
            } else if role == 1 {
                for i in 0..256 {
                    clock.set_paused(i % 2 == 0);
                }
            } else {
                let mut previous = 0;
                for _ in 0..2048 {
                    let current = clock.counter();
                    assert!(
                        current >= previous,
                        "counter decreased from {previous} to {current}"
                    );
                    previous = current;
                }
            }
            sent.send(()).unwrap();
        }));
    }
    drop(sent);
    for _ in 0..4 {
        received.recv_timeout(Duration::from_secs(30)).unwrap();
    }
    for worker in workers {
        worker.join().unwrap();
    }
    clock.set_paused(true);
    let frozen = clock.counter();
    clock.set_scalar(200);
    for _ in 0..32 {
        assert_eq!(clock.counter(), frozen);
    }
    clock.set_paused(false);
    assert!(!clock.try_snapshot().unwrap().0.paused);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn runtime_clock_uses_admitted_native_counter_calls() {
    use jinnxd_cpu::{
        dispatch::lifecycle::{
            CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture,
        },
        guest::{GuestEvent, NativeSystemRegisters},
        x86_64::compiler::OptimizingProvider,
    };
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
    struct NativeOnly<'a>(&'a GuestClock);
    impl SystemRegisterSource for NativeOnly<'_> {
        fn counter(&self) -> u64 {
            panic!("runtime clock took diagnostic counter path")
        }
        fn frequency(&self) -> u64 {
            panic!("runtime clock took diagnostic frequency path")
        }
        fn native_source(&self) -> Option<NativeSystemRegisters<'_>> {
            self.0.native_source()
        }
    }
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    for (index, word) in [0xd53be000u32, 0xd53be021, 0xd4000001].iter().enumerate() {
        memory
            .write(PAGE_SIZE + index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    let memory = Arc::new(memory);
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let clock = GuestClock::new(19_200_000);
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = PAGE_SIZE;
    engine.run_with_system_source(&mut context, 3, &clock);
    context.state.pc = PAGE_SIZE;
    let exit =
        raw_execution::run_native(&engine, &mut context, memory.as_ref(), &NativeOnly(&clock));
    assert!(matches!(
        exit,
        ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
    ));
    assert_eq!(context.state.registers.x[0], 19_200_000);
}
