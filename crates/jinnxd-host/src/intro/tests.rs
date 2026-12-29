use super::*;

/// Presents frames `interval` apart until the intro ends. Returns the
/// intro's time at its last frame.
fn play(interval: Duration) -> f64 {
    let start = Instant::now();
    let mut clock = Clock::new(Opening::Smoke);
    let mut elapsed = Duration::ZERO;
    while !clock.finished {
        clock.advance(start + elapsed, Launch::None);
        elapsed += interval;
        assert!(elapsed < Duration::from_secs(600), "the intro never ended");
    }
    clock.time()
}

#[test]
fn the_intro_ends_after_its_exit_at_any_frame_rate() {
    for interval in
        [1.0, 1000.0 / 60.0, 50.0, 250.0].map(|ms: f64| Duration::from_secs_f64(ms / 1000.0))
    {
        // One frame past each bound.
        let slack = interval.as_secs_f64() + 1e-9;
        let ended = play(interval);
        assert!(
            ended > AUTOMATIC_EXIT + EXIT_LENGTH
                && ended <= AUTOMATIC_EXIT + EXIT_LENGTH + 2.0 * slack,
            "{interval:?}: ended at {ended}"
        );
    }
}

#[test]
fn a_slow_frame_leaves_the_picture_on_the_scores_time() {
    // 60 Hz frames, the 120th of them a 2 s stall.
    let stall = 120;
    let start = Instant::now();
    let mut clock = Clock::new(Opening::Smoke);
    let mut elapsed = Duration::ZERO;
    clock.advance(start, Launch::None);
    for frame in 1..360 {
        elapsed += if frame == stall {
            Duration::from_secs(2)
        } else {
            Duration::from_secs_f64(STEP)
        };
        let (shown, _) = clock.advance(start + elapsed, Launch::None);
        // The score plays to the real time since the first frame.
        assert_eq!(shown.time, elapsed.as_secs_f64(), "frame {frame}");
        // The smoke owes at most `MAX_OWED_STEPS` and skips the rest, so it
        // has caught up ten frames after the stall.
        let owed = shown.smoke_time - f64::from(shown.steps) * STEP;
        assert!(owed < f64::from(MAX_OWED_STEPS) * STEP, "frame {frame}");
        if frame >= stall + 10 {
            assert!(owed < STEP, "frame {frame}");
        }
    }
}

/// Presents 60 Hz frames while `launch` starts until the intro's time
/// reaches `time`. Returns the changes they made.
fn present_while(
    clock: &mut Clock,
    start: Instant,
    presented: &mut u32,
    time: f64,
    launch: Launch,
) -> Vec<Change> {
    let mut changes = Vec::new();
    while clock.time() < time {
        *presented += 1;
        let at = start + Duration::from_secs_f64(f64::from(*presented) * STEP);
        let (_, change) = clock.advance(at, launch);
        if change != Change::None {
            changes.push(change);
        }
    }
    changes
}

/// Presents 60 Hz frames with no game starting until the intro's time
/// reaches `time`.
fn present_until(clock: &mut Clock, start: Instant, presented: &mut u32, time: f64) {
    present_while(clock, start, presented, time, Launch::None);
}

fn enter(down: bool) -> Input {
    Input::Key(crate::input::Scancode::RETURN, down)
}

fn click(down: bool) -> Input {
    Input::Button(crate::input::MouseButton::Left, down)
}

/// Routes a batch of every kind of input and checks that only releases,
/// focus, pointer position and resets pass.
fn assert_only_releases_pass(clock: &Clock) {
    use crate::native_input::PadButton::South;
    use NavigationEvent::{PauseChord, Press, Release, Reset};
    assert!(!clock.frame().shows_next_screen());
    let routed = clock.route(
        vec![
            Input::Focus(true),
            enter(true),
            click(true),
            Input::Text("a".into()),
            Input::Composition("a".into()),
            Input::Wheel([0.0, 1.0]),
            Input::Pointer(4.0, 2.0),
            enter(false),
            click(false),
        ],
        vec![Press(South), PauseChord, Release(South), Reset],
    );
    assert_eq!(
        routed,
        (
            vec![
                Input::Focus(true),
                Input::Pointer(4.0, 2.0),
                enter(false),
                click(false)
            ],
            vec![Release(South), Reset]
        ),
        "at {}",
        clock.time()
    );
}

#[test]
fn intro_holds_presses_until_next_screen_and_passes_releases() {
    let (start, mut presented) = (Instant::now(), 0);
    let mut clock = Clock::new(Opening::Smoke);
    clock.advance(start, Launch::None);
    for time in [1.0, 3.2, 5.0, AUTOMATIC_EXIT - STEP] {
        present_until(&mut clock, start, &mut presented, time);
        assert_only_releases_pass(&clock);
        assert_eq!(clock.exit, None, "a press at {time} started the exit");
    }
    // The exit starts by itself on the first frame past its time.
    while clock.exit.is_none() {
        let next = clock.time() + STEP;
        present_until(&mut clock, start, &mut presented, next);
    }
    let exit = clock.exit.unwrap();
    assert!(exit > AUTOMATIC_EXIT && exit <= AUTOMATIC_EXIT + 2.0 * STEP);
    // A double tap, and a press once the next screen has begun to fade in
    // beneath the still opaque intro.
    for after in [0.2, 0.6] {
        present_until(&mut clock, start, &mut presented, exit + after);
        assert_only_releases_pass(&clock);
    }
    // Once the next screen shows through, presses reach it.
    while !clock.frame().shows_next_screen() {
        let next = clock.time() + STEP;
        present_until(&mut clock, start, &mut presented, next);
    }
    assert!(!clock.finished);
    let press = NavigationEvent::Press(crate::native_input::PadButton::South);
    let routed = clock.route(vec![enter(true), click(true)], vec![press]);
    assert_eq!(routed, (vec![enter(true), click(true)], vec![press]));
}

#[test]
fn loading_holds_until_shown_and_passes_input() {
    let loading = Launch::Loading(LoadStage::Starting);
    let (start, mut presented) = (Instant::now(), 0);
    let mut clock = Clock::new(Opening::Smoke);
    clock.advance(start, loading);
    // The main part plays as without a game; the hold begins at its end and
    // lasts as long as the game loads.
    let changes = present_while(&mut clock, start, &mut presented, 30.0, loading);
    assert_eq!(changes, [Change::Held]);
    let held = clock.held.unwrap();
    assert!(held > AUTOMATIC_EXIT && held <= AUTOMATIC_EXIT + 2.0 * STEP);
    assert_eq!((clock.exit, clock.finished), (None, false));
    assert_eq!(clock.frame().caption, 1.0);
    // The hold is a loading screen: presses reach the screen beneath, so the
    // launch can be cancelled.
    assert_eq!(clock.route(vec![enter(true)], Vec::new()).0, [enter(true)]);
    // The first frame releases the hold into the exit, which then plays out.
    let changes = present_while(&mut clock, start, &mut presented, 30.1, Launch::Shown);
    assert_eq!(changes, [Change::Released]);
    present_until(&mut clock, start, &mut presented, 30.0 + EXIT_LENGTH + 0.2);
    assert!(clock.finished);

    // A game that shows before the main part ends leaves the exit as it is.
    let (start, mut presented) = (Instant::now(), 0);
    let mut clock = Clock::new(Opening::Smoke);
    present_while(&mut clock, start, &mut presented, 3.0, loading);
    let changes = present_while(&mut clock, start, &mut presented, 8.0, Launch::Shown);
    assert_eq!(
        (changes.as_slice(), clock.held),
        ([Change::Exited].as_slice(), None)
    );

    // The still wordmark holds from its first steps and exits once the game shows.
    let (start, mut presented) = (Instant::now(), 0);
    let mut clock = Clock::new(Opening::Still);
    // Before its first step, as during its exit, a press reaches the launch.
    assert_eq!(clock.route(vec![enter(true)], Vec::new()).0, [enter(true)]);
    let changes = present_while(
        &mut clock,
        start,
        &mut presented,
        AUTOMATIC_EXIT + 5.0,
        loading,
    );
    assert_eq!(changes, [Change::Held]);
    assert_eq!(
        clock.frame().steps,
        0,
        "the still wordmark simulates no smoke"
    );
    let changes = present_while(
        &mut clock,
        start,
        &mut presented,
        AUTOMATIC_EXIT + 5.1,
        Launch::Shown,
    );
    assert_eq!(changes, [Change::Released]);
}

#[test]
fn a_launch_during_boot_exit_holds_a_new_wordmark() {
    let (start, mut presented) = (Instant::now(), 0);
    let mut clock = Clock::new(Opening::Smoke);
    clock.advance(start, Launch::None);
    assert!(!needs_wordmark(Launch::None, Launch::Opening, Some(&clock)));
    while !clock.frame().shows_next_screen() {
        let next = clock.time() + STEP;
        present_until(&mut clock, start, &mut presented, next);
    }
    assert!(!clock.finished, "the library shows during the boot exit");
    let old_deadline = clock.exit.unwrap() + EXIT_LENGTH;
    let loading = Launch::Loading(LoadStage::Shaders { done: 3, total: 10 });
    assert!(needs_wordmark(Launch::None, loading, Some(&clock)));

    clock = Clock::new(Opening::Still);
    assert!(!needs_wordmark(loading, loading, Some(&clock)));
    let changes = present_while(
        &mut clock,
        start,
        &mut presented,
        old_deadline + 5.0,
        loading,
    );
    assert_eq!(changes, [Change::Held]);
    assert_eq!((clock.exit, clock.finished), (None, false));
    assert_eq!(clock.frame().caption, 1.0);
    assert_eq!(loading.caption().unwrap().progress, Some(0.3));
    let release_at = clock.time();
    let changes = present_while(
        &mut clock,
        start,
        &mut presented,
        release_at + 0.1,
        Launch::Shown,
    );
    assert_eq!(changes, [Change::Released]);
    present_until(
        &mut clock,
        start,
        &mut presented,
        release_at + EXIT_LENGTH + 0.2,
    );
    assert!(clock.finished);
    assert!(needs_wordmark(Launch::Shown, Launch::Opening, Some(&clock)));
    assert!(needs_wordmark(Launch::None, Launch::Opening, None));
}
