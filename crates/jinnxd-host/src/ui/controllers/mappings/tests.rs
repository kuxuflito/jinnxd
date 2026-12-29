use super::*;
use serde_json::json;

const KEYBOARD: Device<'static> = Device {
    keyboard: true,
    connected: None,
};
const GONE_PAD: Device<'static> = Device {
    keyboard: false,
    connected: None,
};

/// The keyboard's sheet, read with A on Z and B on X.
fn keyboard_sheet() -> MappingSheet {
    let (mut sheet, read) = MappingSheet::open(MappingTarget::Setup("keyboard".into()), true);
    assert_eq!(
        read,
        ControllersOperation::Read(MappingTarget::Setup("keyboard".into()))
    );
    sheet.read(Ok(
        json!({"right_joycon": {"button_a": "Z", "button_b": "X"}}),
    ));
    sheet
}
fn shortcuts_sheet() -> MappingSheet {
    let (mut sheet, _) = MappingSheet::open(MappingTarget::Shortcuts, true);
    sheet.read(Ok(
        json!({"show_ui": "F4", "pause": "F5", "turbo_mode_while_held": false}),
    ));
    sheet
}
/// The capture the sheet asked for ends with `result`.
fn capture(sheet: &mut MappingSheet, result: Result<&'static str, CaptureError>) -> Step {
    let sequence = sheet.capture_request().expect("a capture").sequence;
    sheet.capture_update(sequence, CaptureState::Ended(result))
}
fn written(step: Step) -> Value {
    match step {
        Step::Send(ControllersOperation::Write { value, .. }) => value,
        step => panic!("not a write: {step:?}"),
    }
}

#[test]
fn group_switches_wrap_and_the_shortcuts_are_one_group() {
    let mut sheet = keyboard_sheet();
    let groups = sheet.groups();
    assert_eq!(sheet.group, groups[0]);
    assert_eq!(sheet.act(Action::PreviousGroup, &KEYBOARD), Step::Stay);
    assert_eq!(sheet.group, *groups.last().unwrap());
    sheet.act(Action::Right, &KEYBOARD);
    assert_eq!((sheet.group, sheet.focus), (groups[0], 0));
    // The focus follows the rows and the key with it.
    sheet.act(Action::Down, &KEYBOARD);
    assert_eq!(sheet.key, "right_joycon.button_b");
    let mut shortcuts = shortcuts_sheet();
    shortcuts.act(Action::NextGroup, &KEYBOARD);
    assert_eq!(shortcuts.groups().len(), 1);
    assert_eq!(shortcuts.group_bindings().len(), shortcuts.bindings.len());
    assert!(
        shortcuts
            .bindings
            .iter()
            .any(|binding| binding.entry.key == "turbo_mode_while_held")
    );
}

#[test]
fn the_grid_footer_has_three_tools_with_back_under_them() {
    let mut sheet = keyboard_sheet();
    let rows = sheet.group_bindings().len();
    sheet.focus = rows - 1;
    sheet.act(Action::Down, &KEYBOARD);
    assert_eq!(sheet.focus, rows);
    sheet.act(Action::Right, &KEYBOARD);
    sheet.act(Action::Down, &KEYBOARD);
    assert_eq!(sheet.focus, rows + BACK);
    // Up from Back returns to the tool it came from.
    sheet.act(Action::Up, &KEYBOARD);
    assert_eq!(sheet.focus, rows + 1);
    sheet.act(Action::Down, &KEYBOARD);
    assert_eq!(sheet.act(Action::Accept, &KEYBOARD), Step::Close);
}

#[test]
fn a_capture_in_use_asks_and_move_unbinds_the_other_binding() {
    let mut sheet = keyboard_sheet();
    assert_eq!(sheet.act(Action::Accept, &KEYBOARD), Step::Stay);
    let request = sheet.capture_request().unwrap();
    assert_eq!(
        (&request.device, request.kind),
        (&CaptureDevice::Keyboard, CaptureKind::Key)
    );
    // Actions wait while the input owner listens.
    assert_eq!(sheet.act(Action::Back, &KEYBOARD), Step::Stay);
    assert_eq!(capture(&mut sheet, Ok("X")), Step::Stay);
    assert_eq!((sheet.view, sheet.focus), (View::Conflict, 0));
    assert!(sheet.capture_request().is_none());
    let document = written(sheet.act(Action::Accept, &KEYBOARD));
    assert_eq!(document["right_joycon"]["button_a"], "X");
    assert_eq!(document["right_joycon"]["button_b"], "Unbound");
    assert_eq!(sheet.written(Ok(()), &KEYBOARD), Step::Stay);
    assert_eq!(sheet.view, View::Bindings);
    assert_eq!(sheet.current().unwrap().value, "X");
}

#[test]
fn keep_both_writes_focused_binding_and_cancel_writes_nothing() {
    let mut sheet = keyboard_sheet();
    sheet.act(Action::Accept, &KEYBOARD);
    capture(&mut sheet, Ok("X"));
    sheet.act(Action::Down, &KEYBOARD);
    let document = written(sheet.act(Action::Accept, &KEYBOARD));
    assert_eq!(document["right_joycon"]["button_a"], "X");
    assert_eq!(document["right_joycon"]["button_b"], "X");
    sheet.written(Err("failed".into()), &KEYBOARD);
    assert_eq!(sheet.current().unwrap().value, "Z");
    assert!(sheet.error.is_some());
    // The shortcuts never keep both: Cancel is the second choice.
    let mut shortcuts = shortcuts_sheet();
    shortcuts.act(Action::Accept, &KEYBOARD);
    capture(&mut shortcuts, Ok("F5"));
    assert_eq!(shortcuts.view, View::Conflict);
    shortcuts.act(Action::Down, &KEYBOARD);
    assert_eq!(shortcuts.act(Action::Accept, &KEYBOARD), Step::Stay);
    assert_eq!(shortcuts.view, View::Bindings);
}

#[test]
fn empty_or_stale_binding_capture_changes_nothing() {
    let mut sheet = keyboard_sheet();
    sheet.act(Action::Accept, &KEYBOARD);
    let sequence = sheet.capture_request().unwrap().sequence;
    let listening = CaptureState::Listening {
        ready: true,
        inputs: Vec::new(),
    };
    sheet.capture_update(sequence + 1, CaptureState::Ended(Ok("Q")));
    assert_eq!(sheet.view, View::Capture);
    sheet.capture_update(sequence, listening);
    assert!(sheet.ready);
    assert_eq!(
        capture(&mut sheet, Err(CaptureError::Cancelled)),
        Step::Stay
    );
    assert_eq!(sheet.view, View::Bindings);
    assert!(sheet.error.is_some());
    assert_eq!(sheet.current().unwrap().value, "Z");
}

#[test]
fn a_disconnected_pad_neither_captures_nor_resets() {
    let (mut sheet, _) = MappingSheet::open(MappingTarget::Setup("pad".into()), false);
    sheet.read(Ok(json!({"right_joycon": {"button_a": "A"}})));
    assert_eq!(sheet.act(Action::Accept, &GONE_PAD), Step::Stay);
    assert!(sheet.capture_request().is_none());
    assert!(sheet.error.is_some());
    // Options, then Reset.
    sheet.act(Action::Y, &GONE_PAD);
    assert_eq!(sheet.view, View::Options);
    for _ in 0..3 {
        sheet.act(Action::Down, &GONE_PAD);
    }
    assert_eq!(sheet.act(Action::Accept, &GONE_PAD), Step::Stay);
    assert!(sheet.error.is_some());
    // Clear still writes.
    sheet.act(Action::Up, &GONE_PAD);
    let document = written(sheet.act(Action::Accept, &GONE_PAD));
    assert_eq!(document["right_joycon"]["button_a"], "Unbound");
}

#[test]
fn guided_setup_captures_each_face_button_in_turn() {
    let mut sheet = keyboard_sheet();
    let rows = sheet.group_bindings().len();
    sheet.focus = rows;
    sheet.act(Action::Accept, &KEYBOARD);
    for (step, (key, value)) in FACE_KEYS.iter().zip(["J", "K", "U", "I"]).enumerate() {
        assert_eq!(sheet.key, *key);
        assert_eq!(sheet.guide.as_ref().unwrap().step, step);
        let document = written(capture(&mut sheet, Ok(value)));
        assert_eq!(
            bindings::Table::Player { keyboard: true }.read(&document)[step].value,
            value
        );
        sheet.written(Ok(()), &KEYBOARD);
    }
    assert!(sheet.guide.is_none());
    assert!(sheet.capture_request().is_none());
    assert_eq!(sheet.view, View::Bindings);
}
const FACE_KEYS: [&str; 4] = bindings::FACE_BUTTONS;

#[test]
fn toggles_use_offered_values_and_saved_shortcuts_are_forwarded() {
    let mut sheet = shortcuts_sheet();
    let turbo = sheet
        .group_bindings()
        .iter()
        .position(|b| b.entry.kind == bindings::Kind::Toggle)
        .unwrap();
    sheet.focus = turbo;
    sheet.act(Action::Up, &KEYBOARD);
    sheet.act(Action::Down, &KEYBOARD);
    // A toggle opens its values instead of a capture.
    assert_eq!(sheet.act(Action::Accept, &KEYBOARD), Step::Stay);
    assert_eq!((sheet.view, sheet.focus), (View::Values, 0));
    assert!(sheet.capture_request().is_none());
    sheet.act(Action::Down, &KEYBOARD);
    let document = written(sheet.act(Action::Accept, &KEYBOARD));
    assert_eq!(document["turbo_mode_while_held"], true);
    assert!(sheet.take_saved_shortcuts().is_none());
    sheet.written(Ok(()), &KEYBOARD);
    assert_eq!(sheet.take_saved_shortcuts(), Some(document));
    assert!(sheet.take_saved_shortcuts().is_none());
}

#[test]
fn the_shortcut_values_leave_out_escape() {
    let shortcuts = shortcuts_sheet();
    let player = keyboard_sheet();
    let options = |sheet: &MappingSheet| sheet.table.options(&sheet.current().unwrap().entry);
    assert!(!options(&shortcuts).contains(&"Escape"));
    assert!(options(&player).contains(&"Escape"));
    assert_eq!(options(&shortcuts)[0], bindings::UNBOUND);
}

#[test]
fn diagram_lights_focused_binding_and_no_shortcut() {
    let lit = |sheet: &MappingSheet| {
        let shown = Shown {
            sheet,
            device: KEYBOARD,
            scope: None,
            pending: false,
        };
        let mut out = String::new();
        shown.write_diagram(&mut out);
        out.matches("controller-highlight").count()
    };
    let mut sheet = keyboard_sheet();
    assert_eq!(lit(&sheet), 1);
    sheet.act(Action::NextGroup, &KEYBOARD);
    sheet.act(Action::Down, &KEYBOARD);
    assert_eq!(bindings::diagram_part(sheet.key), Some("Dpad"));
    assert_eq!(lit(&sheet), 1);
    assert_eq!(lit(&shortcuts_sheet()), 0);
    // The input test lights each pressed part once.
    sheet.act(Action::X, &KEYBOARD);
    let sequence = sheet.capture_request().unwrap().sequence;
    sheet.capture_update(
        sequence,
        CaptureState::Listening {
            ready: true,
            inputs: vec!["Z", "X"],
        },
    );
    assert_eq!(lit(&sheet), 2);
}
