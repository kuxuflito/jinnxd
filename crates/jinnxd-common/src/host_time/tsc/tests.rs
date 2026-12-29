use super::super::HostInstant;
use super::*;

const TSC_HZ: u64 = 3_000_000_000;

fn at(tsc: u64, nanoseconds: u64) -> Sample {
    Sample { tsc, nanoseconds }
}

/// An OS clock running 100 ppm faster than the 3 GHz TSC suggests.
fn os_clock(tsc: u64) -> u64 {
    (u128::from(tsc) * 1_000_100 / 3_000_000) as u64
}

/// A calibration that misses the OS clock's 100 ppm.
fn calibration() -> Option<(Sample, Sample)> {
    Some((at(0, 0), at(TSC_HZ / 50, 20_000_000)))
}

#[test]
fn source_selection_falls_back_to_the_os_clock() {
    assert!(Timeline::select(false, 1_000, || unreachable!()).is_none());
    assert!(Timeline::select(true, 30, || unreachable!()).is_none());
    // Unsynchronized TSC, then a rate outside the plausible frequencies.
    assert!(Timeline::select(true, 1_000, || None).is_none());
    assert!(Timeline::select(true, 1_000, || Some((at(0, 0), at(1, 20_000_000)))).is_none());
    let timeline = Timeline::select(true, 1_000, calibration).unwrap();
    assert_eq!(timeline.segment.generation, FIRST_GENERATION);
    assert_eq!(timeline.segment.base, 20_000_000);
}

#[test]
fn timeline_tracks_os_clock_across_suspend() {
    let mut timeline = Timeline::select(true, 1_000, calibration).unwrap();
    let step = TSC_HZ / 100;
    let mut tsc = TSC_HZ / 50;
    let mut previous = (timeline.time_at(tsc, || unreachable!()), os_clock(tsc));
    let mut read = |timeline: &mut Timeline, tsc: u64, os_offset: i64| {
        let os = os_clock(tsc).wrapping_add_signed(os_offset);
        let time = timeline.time_at(tsc, || at(tsc, os));
        assert!(time >= previous.0, "time went backwards at {tsc}");
        // Within the slew limit of the OS clock's rate, plus rounding.
        let elapsed = (time - previous.0) as i64;
        let os_elapsed = os.wrapping_sub(previous.1) as i64;
        assert!(elapsed.abs_diff(os_elapsed) <= os_elapsed as u64 / 1_000 + 2);
        previous = (time, os);
        time as i64 - os as i64
    };
    for _ in 0..30 * 100 {
        tsc += step;
        let error = read(&mut timeline, tsc, 0);
        if tsc > 3 * TSC_HZ {
            assert!(error.abs() <= 1_000, "error {error} ns at {tsc}");
        }
    }
    // Suspend with the TSC counting on while the OS clock stood still: the
    // timeline continues from where it was instead of jumping 10 s ahead.
    let reached = previous.0;
    let suspended = os_clock(10 * TSC_HZ) as i64;
    tsc += 10 * TSC_HZ;
    let resumed = timeline.time_at(tsc, || at(tsc, os_clock(tsc) - suspended as u64));
    assert!(resumed >= reached && resumed - reached <= 1_100_000_000);
    // A TSC reset on resume: time still does not go backwards.
    let generation = timeline.segment.generation;
    let restarted = timeline.time_at(TSC_HZ, || at(TSC_HZ, os_clock(tsc) - suspended as u64));
    assert!(restarted >= resumed);
    assert!(timeline.segment.generation > generation);
}

/// Host clock minus the OS clock, from the tightest of a few brackets.
fn offset_from_os_clock() -> i64 {
    (0..8)
        .map(|_| {
            let before = HostInstant::now().as_nanos();
            let os = os::now();
            let after = HostInstant::now().as_nanos();
            (after - before, (before / 2 + after / 2) as i64 - os as i64)
        })
        .min()
        .unwrap()
        .1
}

#[test]
fn selected_tsc_keeps_the_os_clock_rate() {
    HostInstant::now();
    if STATE.load(Ordering::Relaxed) < FIRST_GENERATION {
        return;
    }
    // Past the first segment, whose rate rests on the short calibration.
    std::thread::sleep(Duration::from_millis(2_100));
    let first = offset_from_os_clock();
    std::thread::sleep(Duration::from_secs(3));
    let drift = offset_from_os_clock() - first;
    assert!(
        drift.abs() <= 20_000,
        "drifted {drift} ns from the OS clock in 3 s"
    );
}
