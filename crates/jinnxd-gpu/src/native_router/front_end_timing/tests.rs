use super::*;

/// When `time_methods` refuses, no buffer opens the method timing window.
/// When it allows, a buffer with 2 ms of work opens a 1 s window, a slow DMA
/// launch is named as the slowest method, waits are kept out of the work that
/// makes a buffer slow, a wait-dominated buffer is reported as blocked only
/// while other channels have buffers queued, and a channel reports at most
/// once per second whatever the slowest methods, counting the rest into its
/// next report; a parked buffer's parts add up.
#[test]
fn slow_buffer_names_slowest_method_only_when_gate_allows() {
    let base = HostInstant::now();
    let at = |milliseconds: u64, blocked: u64| Mark {
        at: base + Duration::from_millis(milliseconds),
        blocked: Duration::from_millis(blocked),
    };
    let mut untimed = FrontEndTiming::default();
    let report = untimed.end_buffer(at(0, 0), at(10, 0), || 0, || false);
    assert!(
        matches!(report, Some(Report::Slow(_))),
        "a buffer with 10 ms of work is reported while the gate refuses"
    );
    untimed.begin_buffer(at(11, 0));
    assert!(untimed.method_start().is_none());

    let launch = MethodContext::write(Engine::Dma, 0x300);
    let draw = MethodContext::write(Engine::Threed, 0x1614);
    let mut timing = FrontEndTiming::default();
    let mut run = |start: Mark, methods: &[(Mark, Mark, MethodContext)], end: Mark, queued| {
        timing.begin_buffer(start);
        let timed = timing.method_start().is_some();
        for &(start, end, method) in methods {
            timing.method_end(start, end, method);
        }
        (timed, timing.end_buffer(start, end, || queued, || true))
    };
    let slow = |report: Option<Report>| match report {
        Some(Report::Slow(buffer)) => Some(buffer),
        Some(Report::Blocked(_)) => panic!("a slow buffer is reported as slow"),
        None => None,
    };
    let mut buffer = |start, methods: &[(Mark, Mark, MethodContext)], end| {
        let (timed, report) = run(start, methods, end, 0);
        (timed, slow(report))
    };

    // Methods are not timed before a buffer reaches the trip.
    assert!(matches!(buffer(at(0, 0), &[], at(1, 0)), (false, None)));
    // 3 ms of work opens the method timing window without a report.
    assert!(matches!(buffer(at(2, 0), &[], at(5, 0)), (false, None)));
    // 40 ms, 30 of them blocked: 10 ms of work.
    let (timed, slow) = buffer(
        at(10, 0),
        &[
            (at(11, 0), at(12, 0), draw),
            (at(12, 0), at(42, 20), launch),
        ],
        at(50, 30),
    );
    assert!(timed);
    let slow = slow.expect("a buffer with 10 ms of work is reported");
    assert_eq!(slow.serial, 3);
    assert_eq!(slow.work, Duration::from_millis(10));
    assert_eq!(slow.waited, Duration::from_millis(30));
    let slowest = slow.slowest.expect("methods were timed");
    assert_eq!(slowest.method.engine, Some(Engine::Dma));
    assert_eq!(slowest.method.method, Some(0x300 / 4));
    assert_eq!(slowest.work, Duration::from_millis(10));
    assert_eq!(slow.suppressed, 0);

    // A wait-dominated buffer is not slow, but its 4 ms of work keep the
    // window open. Nothing else was queued, so it is not blocked either.
    assert!(matches!(
        buffer(at(100, 30), &[], at(140, 66)),
        (true, None)
    ));
    // Slow buffers with a different slowest method each are suppressed
    // within the report interval.
    for (index, start) in [200u64, 300, 400, 500, 600].into_iter().enumerate() {
        let method = MethodContext::write(Engine::Threed, 0x1000 + 4 * index as u32);
        let methods = [(at(start + 1, 66), at(start + 21, 66), method)];
        assert!(
            buffer(at(start, 66), &methods, at(start + 30, 66))
                .1
                .is_none()
        );
    }
    let later = [(at(1101, 66), at(1121, 66), launch)];
    let (_, reported) = buffer(at(1100, 66), &later, at(1130, 66));
    let reported = reported.expect("the report interval elapsed");
    assert_eq!(reported.serial, 10);
    assert_eq!(reported.suppressed, 5);
    // A buffer starting after the window has its methods untimed.
    assert!(matches!(
        buffer(at(2200, 66), &[], at(2201, 66)),
        (false, None)
    ));

    // 9 ms of waits and 1 ms of work while other channels have buffers
    // queued: a blocked buffer, with its own report interval.
    let blocked = |report: Option<Report>| match report {
        Some(Report::Blocked(buffer)) => Some(buffer),
        Some(Report::Slow(_)) => panic!("a wait-dominated buffer is not slow"),
        None => None,
    };
    let (_, report) = run(at(3000, 66), &[], at(3010, 75), 2);
    let report = blocked(report).expect("other channels had buffers queued");
    assert_eq!(report.waited, Duration::from_millis(9));
    assert_eq!(report.queued_behind, 2);
    assert!(blocked(run(at(3100, 75), &[], at(3110, 84), 2).1).is_none());
    // Without other buffers queued the waits delayed no other channel.
    assert!(run(at(4200, 84), &[], at(4210, 93), 0).1.is_none());
    let (_, report) = run(at(4300, 93), &[], at(4310, 102), 1);
    assert_eq!(blocked(report).expect("interval elapsed").suppressed, 1);

    // A parked buffer's work is the sum of its parts, however short the
    // last part: 9 ms before the park and 1 ms after it.
    timing.begin_buffer(at(5000, 102));
    timing.park_buffer(at(5000, 102), at(5009, 102));
    timing.begin_buffer(at(6000, 102));
    let Some(Report::Slow(report)) = timing.end_buffer(at(6000, 102), at(6001, 102), || 0, || true)
    else {
        panic!("the parts add up to 10 ms of work");
    };
    assert_eq!(report.work, Duration::from_millis(10));
    assert_eq!(report.waited, Duration::ZERO);
}
