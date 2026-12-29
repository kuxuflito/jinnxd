use super::*;
use crate::{
    frontend::services::{Event, ProfileOperation, SendError, ServicePort},
    input::Input,
};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Port {
    commands: Mutex<Vec<Command>>,
}
impl ServicePort for Port {
    fn try_send(&self, command: Command) -> Result<(), SendError> {
        self.commands.lock().unwrap().push(command);
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        None
    }
}
impl Port {
    /// The last request with its sequence.
    fn sent(&self) -> (u64, ControllersOperation) {
        match self.commands.lock().unwrap().last().cloned() {
            Some(Command::Controllers { request, operation }) => (request, operation),
            command => panic!("not a controllers request: {command:?}"),
        }
    }
}

fn row(identity: &str, player: u32) -> ControllerRow {
    ControllerRow {
        identity: identity.into(),
        driver_id: Some(format!("0-{identity}")),
        player,
        held: false,
        sitting_out: false,
        keyboard: false,
        model: false,
        name: identity.into(),
        device_name: identity.into(),
        style: ControllerStyle::Pro,
    }
}
fn keyboard() -> ControllerRow {
    ControllerRow {
        keyboard: true,
        ..row("keyboard", 0)
    }
}
fn list(rows: Vec<ControllerRow>, damaged: bool) -> ControllerList {
    ControllerList { rows, damaged }
}
fn screen() -> (ControllersScreen, Arc<Port>) {
    let port = Arc::new(Port::default());
    (
        ControllersScreen::open(port.clone(), WriteProblem::None),
        port,
    )
}
fn press(screen: &mut ControllersScreen, list: &ControllerList, action: Action, times: usize) {
    for _ in 0..times {
        assert_eq!(screen.act(action, Some(list), &[]), None);
    }
}

#[test]
fn controller_list_uses_player_order_and_keeps_row_sequence() {
    let (screen, _) = screen();
    let shown = list(vec![row("a", 1), keyboard(), row("b", 2)], false);
    assert_eq!(
        screen.entries(Some(&shown)),
        [
            Entry::Reorder,
            Entry::Controller(0),
            Entry::Controller(2),
            Entry::Keyboard(1),
            Entry::Shortcuts,
        ]
    );
    // Reset is offered only while the settings are damaged.
    let damaged = list(vec![row("a", 1)], true);
    assert_eq!(screen.entries(Some(&damaged)).last(), Some(&Entry::Reset));
}

#[test]
fn controller_rows_open_reorder_shortcuts_and_setup() {
    let (mut screen, port) = screen();
    let shown = list(vec![row("a", 1), keyboard()], false);
    assert_eq!(
        screen.act(Action::Accept, Some(&shown), &[]),
        Some(Outcome::Reorder)
    );
    press(&mut screen, &shown, Action::Up, 1);
    // Keyboard shortcuts open the mapping sheet, which reads the shortcuts.
    press(&mut screen, &shown, Action::Accept, 1);
    assert!(screen.mapping_shown());
    let (request, operation) = port.sent();
    assert_eq!(
        operation,
        ControllersOperation::Read(MappingTarget::Shortcuts)
    );
    screen.read(request, Ok(serde_json::json!({})), Some(&shown));
    // Back closes the sheet onto its row.
    press(&mut screen, &shown, Action::Back, 1);
    assert!(!screen.mapping_shown());
    assert_eq!(screen.entries(Some(&shown))[screen.focus], Entry::Shortcuts);
    // The keyboard's page has no Name: Mappings is its second row and
    // Sticks & vibration its third.
    press(&mut screen, &shown, Action::Up, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    assert_eq!(
        port.sent().1,
        ControllersOperation::Read(MappingTarget::Setup("keyboard".into()))
    );
    let (request, _) = port.sent();
    screen.read(request, Ok(serde_json::json!({})), Some(&shown));
    press(&mut screen, &shown, Action::Back, 1);
    assert_eq!(
        screen.setup_rows(Some(&shown))[screen.focus],
        SetupRow::Mappings
    );
    // Sticks & vibration reads the setup too, and closes onto its row.
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    let (request, operation) = port.sent();
    assert_eq!(
        operation,
        ControllersOperation::Read(MappingTarget::Setup("keyboard".into()))
    );
    screen.read(
        request,
        Ok(serde_json::json!({"backend": "WindowKeyboard"})),
        Some(&shown),
    );
    press(&mut screen, &shown, Action::Back, 1);
    assert_eq!(
        screen.setup_rows(Some(&shown))[screen.focus],
        SetupRow::Tuning
    );
    // Back returns to the list on the keyboard's row; a second Back closes.
    press(&mut screen, &shown, Action::Back, 1);
    assert_eq!(
        screen.entries(Some(&shown))[screen.focus],
        Entry::Keyboard(1)
    );
    assert_eq!(
        screen.act(Action::Back, Some(&shown), &[]),
        Some(Outcome::Close)
    );
}

#[test]
fn chosen_type_is_sent_and_focus_returns_to_type_row() {
    let (mut screen, port) = screen();
    let mut joycons = row("a", 1);
    joycons.style = ControllerStyle::JoyLeft;
    let shown = list(vec![joycons], false);
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    // The list opens on the current type.
    assert_eq!(TYPES[screen.focus], ControllerStyle::JoyLeft);
    press(&mut screen, &shown, Action::Up, 2);
    press(&mut screen, &shown, Action::Accept, 1);
    let (request, operation) = port.sent();
    assert_eq!(
        operation,
        ControllersOperation::SetType {
            identity: "a".into(),
            style: ControllerStyle::JoyPair,
        }
    );
    // Nothing moves while the request is outstanding.
    press(&mut screen, &shown, Action::Down, 1);
    screen.done(request + 1, Ok(()), Some(&shown), &[]);
    assert_eq!(screen.pending, Some(request));
    screen.done(request, Ok(()), Some(&shown), &[]);
    assert_eq!(screen.view, View::Setup);
    assert_eq!(
        screen.setup_rows(Some(&shown))[screen.focus],
        SetupRow::Type
    );
}

#[test]
fn name_keyboard_sends_trimmed_name_and_cancel_sends_nothing() {
    let (mut screen, port) = screen();
    let shown = list(vec![row("a", 1)], false);
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Accept, 2);
    assert!(screen.keyboard().is_some());
    press(&mut screen, &shown, Action::Back, 1);
    assert!(screen.keyboard().is_none());
    assert!(port.commands.lock().unwrap().is_empty());
    press(&mut screen, &shown, Action::Accept, 1);
    let keyboard = screen.keyboard_mut().unwrap();
    keyboard.act(Action::SelectAll);
    keyboard.input(&Input::Text("  Couch  ".into()));
    press(&mut screen, &shown, Action::Submit, 1);
    assert_eq!(
        port.sent().1,
        ControllersOperation::SetName {
            identity: "a".into(),
            name: "Couch".into(),
        }
    );
}

#[test]
fn a_name_longer_than_the_keyboard_takes_starts_cut_to_fit() {
    let long = "x".repeat(NAME_LENGTH + 5);
    let mut keyboard = name_keyboard(&long);
    assert_eq!(
        keyboard.act(Action::Submit),
        Some(Typed::Submit("x".repeat(NAME_LENGTH)))
    );
}

#[test]
fn the_focus_stays_on_its_controller_when_the_list_changes() {
    let (mut screen, _) = screen();
    let old = list(vec![row("a", 1), row("b", 2)], false);
    press(&mut screen, &old, Action::Down, 2);
    let new = list(vec![row("c", 1), row("a", 2), row("b", 3)], false);
    screen.list_changed(Some(&old), &new);
    assert_eq!(
        screen.entries(Some(&new))[screen.focus],
        Entry::Controller(2)
    );
    // When its row goes, the focus stays in place, within the list.
    let gone = list(vec![], false);
    screen.list_changed(Some(&new), &gone);
    assert_eq!(screen.focus, 1);
    assert_eq!(screen.entries(Some(&gone))[screen.focus], Entry::Shortcuts);
}

#[test]
fn same_model_controllers_without_serials_open_separate_rows() {
    let mut first = row("model:057e:2009", 1);
    first.driver_id = Some("0-first".into());
    let mut second = first.clone();
    second.driver_id = Some("0-second".into());
    second.player = 2;
    let rows = [first, second];
    assert_ne!(row_key(&rows, 0), row_key(&rows, 1));
}

#[test]
fn reset_opens_on_cancel_and_reset_sends_the_request() {
    let (mut screen, port) = screen();
    let shown = list(vec![row("a", 1)], true);
    press(&mut screen, &shown, Action::Up, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    assert_eq!((screen.view, screen.focus), (View::Reset, RESET_CANCEL));
    assert_eq!(screen.prompts().back, Some("Cancel"));
    // Cancel returns to the Reset row.
    press(&mut screen, &shown, Action::Accept, 1);
    assert_eq!(screen.entries(Some(&shown))[screen.focus], Entry::Reset);
    press(&mut screen, &shown, Action::Accept, 1);
    press(&mut screen, &shown, Action::Up, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    let (request, operation) = port.sent();
    assert_eq!(operation, ControllersOperation::Reset);
    let healthy = list(vec![row("a", 1)], false);
    screen.done(request, Ok(()), Some(&healthy), &[]);
    assert_eq!((screen.view, screen.focus), (View::Players, 0));
}

#[test]
fn a_failed_request_keeps_the_page_and_its_focus() {
    let (mut screen, port) = screen();
    let shown = list(vec![row("a", 1)], false);
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Accept, 2);
    let (request, _) = port.sent();
    screen.done(request, Err("failed".into()), Some(&shown), &[]);
    assert_eq!(screen.view, View::Types);
    assert!(screen.error.is_some());
    assert_eq!(TYPES[screen.focus], ControllerStyle::Pro);
}

#[test]
fn read_only_settings_hide_reset_and_take_the_reset_page_away() {
    let (mut screen, _) = screen();
    let damaged = list(vec![row("a", 1)], true);
    press(&mut screen, &damaged, Action::Up, 1);
    press(&mut screen, &damaged, Action::Accept, 1);
    assert_eq!(screen.view, View::Reset);
    // The settings turn out read-only: a reset could not be saved.
    screen.problem_changed(WriteProblem::ReadOnly, Some(&damaged));
    assert_eq!(screen.view, View::Players);
    assert!(!screen.entries(Some(&damaged)).contains(&Entry::Reset));
    assert!(screen.focus < screen.entries(Some(&damaged)).len());
    // A failed write of writable settings keeps Reset.
    screen.problem_changed(WriteProblem::CannotWrite, Some(&damaged));
    assert_eq!(screen.entries(Some(&damaged)).last(), Some(&Entry::Reset));
}

/// Opens the setup page row `setup_row` of the only controller and answers
/// its setup read with `body`.
fn open_page(
    screen: &mut ControllersScreen,
    port: &Port,
    shown: &ControllerList,
    setup_row: SetupRow,
    body: serde_json::Value,
) {
    press(screen, shown, Action::Down, 1);
    press(screen, shown, Action::Accept, 1);
    let at = screen
        .setup_rows(Some(shown))
        .iter()
        .position(|&r| r == setup_row)
        .unwrap();
    press(screen, shown, Action::Down, at);
    press(screen, shown, Action::Accept, 1);
    let (request, operation) = port.sent();
    assert!(matches!(
        operation,
        ControllersOperation::Read(MappingTarget::Setup(_))
    ));
    screen.read(request, Ok(body), Some(shown));
}
/// The setup body a write sends, answered with `result`.
fn answer_write(
    screen: &mut ControllersScreen,
    port: &Port,
    shown: &ControllerList,
    result: Result<(), String>,
) -> serde_json::Value {
    let (request, operation) = port.sent();
    let ControllersOperation::Write { value, .. } = operation else {
        panic!("not a write: {operation:?}");
    };
    screen.done(request, result, Some(shown), &[]);
    value
}
fn pad_body() -> serde_json::Value {
    serde_json::json!({"backend": "GamepadSDL3", "deadzone_left": 0.1, "range_left": 1.95, "motion": null,
        "rumble": {"enable_rumble": true, "strong_rumble": 1.0}, "led": null, "left_joycon_stick": {"invert_stick_x": false}})
}
fn sent_count(port: &Port) -> usize {
    port.commands.lock().unwrap().len()
}

#[test]
fn a_tuning_value_steps_within_its_range_and_is_written_at_once() {
    let (mut screen, port) = screen();
    let shown = list(vec![row("a", 1)], false);
    open_page(&mut screen, &port, &shown, SetupRow::Tuning, pad_body());
    // Left stick, then its Deadzone.
    press(&mut screen, &shown, Action::Accept, 1);
    press(&mut screen, &shown, Action::Right, 1);
    assert_eq!(
        answer_write(&mut screen, &port, &shown, Ok(()))["deadzone_left"],
        0.11
    );
    // The range stops at its maximum: a step past it writes nothing.
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Right, 1);
    assert_eq!(
        answer_write(&mut screen, &port, &shown, Ok(()))["range_left"],
        2.0
    );
    let sent = sent_count(&port);
    press(&mut screen, &shown, Action::Right, 1);
    assert_eq!(sent_count(&port), sent);
    // Vibration's strong motor.
    press(&mut screen, &shown, Action::Back, 1);
    press(&mut screen, &shown, Action::Down, 3);
    press(&mut screen, &shown, Action::Accept, 1);
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Left, 1);
    let written = answer_write(&mut screen, &port, &shown, Ok(()));
    assert_eq!(written["rumble"]["strong_rumble"], 0.9);
}

#[test]
fn profile_delete_confirms_and_returns_to_refreshed_list() {
    let (mut screen, port) = screen();
    let shown = list(vec![row("a", 1)], false);
    open_page(&mut screen, &port, &shown, SetupRow::Profiles, pad_body());
    let (request, operation) = port.sent();
    let list_profiles = ControllersOperation::Profiles {
        keyboard: false,
        operation: ProfileOperation::List,
    };
    assert_eq!(operation, list_profiles);
    screen.profiles_listed(request, Ok(vec!["Couch".into()]));
    // The profile's page: Load, Overwrite with current, Rename, Delete, Back.
    press(&mut screen, &shown, Action::Down, 3);
    press(&mut screen, &shown, Action::Accept, 1);
    press(&mut screen, &shown, Action::Up, 2);
    // Delete opens on Cancel; Cancel returns to Delete.
    press(&mut screen, &shown, Action::Accept, 2);
    let sent = sent_count(&port);
    press(&mut screen, &shown, Action::Accept, 1);
    assert_eq!(sent_count(&port), sent);
    press(&mut screen, &shown, Action::Up, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    let (request, operation) = port.sent();
    assert_eq!(
        operation,
        ControllersOperation::Profiles {
            keyboard: false,
            operation: ProfileOperation::Delete("Couch".into()),
        }
    );
    screen.done(request, Ok(()), Some(&shown), &[]);
    assert_eq!(port.sent().1, list_profiles);
    // Back from the list closes the page onto its row.
    screen.profiles_listed(port.sent().0, Ok(Vec::new()));
    press(&mut screen, &shown, Action::Back, 1);
    assert_eq!(
        screen.setup_rows(Some(&shown))[screen.focus],
        SetupRow::Profiles
    );
}

#[test]
fn loaded_profile_keeps_controller_name_type_and_calibration() {
    let (mut screen, port) = screen();
    let shown = list(vec![row("a", 1)], false);
    let mut body = pad_body();
    body["name"] = "Mine".into();
    body["motion"] = serde_json::json!({"enable_motion": true, "calibration_device_id": "serial:x", "gyro_bias_x": 0.5, "invert_gyro_roll": true});
    open_page(&mut screen, &port, &shown, SetupRow::Profiles, body);
    screen.profiles_listed(port.sent().0, Ok(vec!["Couch".into()]));
    press(&mut screen, &shown, Action::Down, 3);
    press(&mut screen, &shown, Action::Accept, 2);
    let (request, operation) = port.sent();
    assert!(
        matches!(operation, ControllersOperation::Profiles { operation: ProfileOperation::Load(ref name), .. } if name == "Couch")
    );
    let profile = serde_json::json!({"backend": "GamepadSDL3", "name": "Theirs", "deadzone_left": 0.3,
        "motion": {"enable_motion": false, "calibration_device_id": "serial:y", "gyro_bias_x": 2.0, "invert_gyro_roll": false}});
    screen.read(request, Ok(profile), Some(&shown));
    let written = answer_write(&mut screen, &port, &shown, Ok(()));
    assert_eq!(written["name"], "Mine");
    assert_eq!(written["deadzone_left"], 0.3);
    assert_eq!(written["motion"]["enable_motion"], false);
    assert_eq!(written["motion"]["calibration_device_id"], "serial:x");
    assert_eq!(written["motion"]["gyro_bias_x"], 0.5);
    assert_eq!(written["motion"]["invert_gyro_roll"], true);
    // A profile with a value out of range is refused.
    press(&mut screen, &shown, Action::Accept, 1);
    let (request, _) = port.sent();
    let sent = sent_count(&port);
    screen.read(
        request,
        Ok(serde_json::json!({"backend": "GamepadSDL3", "deadzone_left": 3.0})),
        Some(&shown),
    );
    assert_eq!(sent_count(&port), sent);
}

/// A still controller's reading: gravity on Y and a small gyroscope offset.
/// The input owner stamps every poll, so identical values carry new stamps.
fn still(stamp: u64) -> MotionReading {
    MotionReading {
        status: crate::native_input::MotionStatus::Ready,
        left: crate::native_input::SensorReading {
            acceleration: [0., 1., 0.],
            gyroscope: [0.5, -0.25, 0.],
            stamp,
        },
        right: Default::default(),
        paired: false,
        identity: "serial:057e:2009:P".into(),
    }
}

#[test]
fn calibration_needs_three_still_seconds_and_restarts_on_move() {
    let start = Instant::now();
    let at = |ms: u64| start + std::time::Duration::from_millis(ms);
    let mut calibration = calibration::Calibration::new(start);
    // Readings during the first half second settle the controller.
    assert_eq!(calibration.update(&still(1), at(100)), None);
    let mut stamp = 1;
    let mut ms = 500;
    while ms <= 2000 {
        stamp += 1;
        assert_eq!(calibration.update(&still(stamp), at(ms)), None);
        ms += 40;
    }
    assert!(calibration.progress() > 0.4);
    // A turn starts over.
    let mut moved = still(stamp + 1);
    moved.left.gyroscope = [20., 0., 0.];
    stamp += 1;
    assert_eq!(calibration.update(&moved, at(ms)), None);
    assert_eq!(calibration.progress(), 0.);
    let mut outcome = None;
    while outcome.is_none() {
        ms += 40;
        stamp += 1;
        assert!(ms < 6000, "calibration did not finish");
        outcome = calibration.update(&still(stamp), at(ms));
    }
    assert!(ms >= 2000 + 3000);
    assert_eq!(
        outcome,
        Some(calibration::Outcome::Bias([0.5, -0.25, 0., 0., 0., 0.]))
    );
}

#[test]
fn calibration_without_readings_fails_at_twenty_seconds() {
    let start = Instant::now();
    let mut calibration = calibration::Calibration::new(start);
    let waiting = MotionReading {
        status: crate::native_input::MotionStatus::Waiting,
        ..still(0)
    };
    let mut ms = 0;
    let outcome = loop {
        ms += 40;
        if let Some(outcome) =
            calibration.update(&waiting, start + std::time::Duration::from_millis(ms))
        {
            break outcome;
        }
        assert!(ms <= 20_000, "calibration ran past its time");
    };
    assert!(ms > 20_000);
    assert!(matches!(outcome, calibration::Outcome::Failed(_)));
}

#[test]
fn calibration_on_a_controller_without_usable_sensors_fails() {
    use crate::native_input::MotionStatus;
    for status in [MotionStatus::Unsupported, MotionStatus::Disconnected] {
        let (mut screen, port) = screen();
        let shown = list(vec![row("a", 1)], false);
        let mut body = pad_body();
        body["motion"] =
            serde_json::json!({"enable_motion": true, "motion_backend": "GamepadDriver"});
        open_page(&mut screen, &port, &shown, SetupRow::Motion, body);
        let sequence = screen
            .motion_request()
            .expect("readings requested")
            .sequence;
        let reading = MotionReading { status, ..still(0) };
        let now = Instant::now();
        screen.motion_reading(sequence, reading.clone(), now, Some(&shown));
        press(&mut screen, &shown, Action::Down, 2);
        press(&mut screen, &shown, Action::Accept, 1);
        // The next reading ends it: Back then leaves the page from its rows.
        assert!(screen.motion_reading(sequence, reading, now, Some(&shown)));
        press(&mut screen, &shown, Action::Back, 1);
        assert!(screen.motion_request().is_none(), "{status:?}");
    }
}

#[test]
fn a_reading_that_shows_nothing_new_asks_for_no_frame() {
    let (mut screen, port) = screen();
    let shown = list(vec![row("a", 1)], false);
    open_page(&mut screen, &port, &shown, SetupRow::Motion, pad_body());
    let sequence = screen
        .motion_request()
        .expect("readings requested")
        .sequence;
    let now = Instant::now();
    assert!(screen.motion_reading(sequence, still(1), now, Some(&shown)));
    assert!(!screen.motion_reading(sequence, still(2), now, Some(&shown)));
    // Test motion shows the values.
    press(&mut screen, &shown, Action::Down, 1);
    press(&mut screen, &shown, Action::Accept, 1);
    let mut turned = still(3);
    turned.left.gyroscope = [10., 0., 0.];
    assert!(screen.motion_reading(sequence, turned, now, Some(&shown)));
}

#[test]
fn motion_mode_and_calibrated_bias_save_for_this_controller() {
    let (mut screen, port) = screen();
    let shown = list(vec![row("a", 1)], false);
    let mut body = pad_body();
    body["motion"] = serde_json::json!({"enable_motion": false, "motion_backend": "GamepadDriver"});
    open_page(&mut screen, &port, &shown, SetupRow::Motion, body);
    let sequence = screen
        .motion_request()
        .expect("readings requested")
        .sequence;
    // Calibrate needs Automatic.
    press(&mut screen, &shown, Action::Down, 2);
    let sent = sent_count(&port);
    press(&mut screen, &shown, Action::Accept, 1);
    assert_eq!(sent_count(&port), sent);
    press(&mut screen, &shown, Action::Up, 2);
    press(&mut screen, &shown, Action::Accept, 1);
    assert_eq!(
        answer_write(&mut screen, &port, &shown, Ok(()))["motion"]["enable_motion"],
        true
    );
    press(&mut screen, &shown, Action::Down, 2);
    press(&mut screen, &shown, Action::Accept, 1);
    // Still readings until it finishes; the start is the moment Calibrate was
    // chosen, so feed four seconds of readings stamped from now.
    let start = Instant::now();
    for index in 1..=120u64 {
        let now = start + std::time::Duration::from_millis(500 + index * 40);
        if let Some(Page::Motion(page)) = &mut screen.page {
            let (step, _) = page.reading(sequence, still(index), now);
            if step != Step::Stay {
                screen.page_step(step, Some(&shown));
                break;
            }
        }
    }
    let written = answer_write(&mut screen, &port, &shown, Ok(()));
    assert_eq!(
        written["motion"]["calibration_device_id"],
        "serial:057e:2009:P"
    );
    assert_eq!(written["motion"]["gyro_bias_x"], 0.5);
    assert_eq!(written["motion"]["gyro_bias_y"], -0.25);
    // Back stops the readings.
    press(&mut screen, &shown, Action::Back, 1);
    assert!(screen.motion_request().is_none());
}
