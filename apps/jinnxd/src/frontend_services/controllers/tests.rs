use super::*;
use crate::frontend_services::store::{ReadOnly, Recovered};
use serde_json::json;

fn setup() -> (Editor, Arc<Port>, std::path::PathBuf) {
    static ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "controllers-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&root).unwrap();
    let store = ConfigStore::new(
        root.join("config.json"),
        root.clone(),
        vec![("paths.data_directory".into(), json!(root))],
    );
    let (send, _receive) = mpsc::sync_channel(32);
    let port = Arc::new(Port {
        send,
        events: Mutex::new(VecDeque::new()),
        waker: Mutex::new(None),
        closed: AtomicBool::new(false),
    });
    (Editor::new(store), port, root)
}
fn saved(editor: &Editor) -> serde_json::Value {
    editor.store.begin().unwrap().values["input"].clone()
}
/// Answers the outstanding input owner request with `result`.
fn answer(editor: &mut Editor, port: &Port, result: InputOperationResult) {
    let request = editor.pending.as_ref().expect("a request").0;
    editor.command(
        Command::InputCompleted {
            request,
            result: Ok(result),
        },
        port,
    );
}
fn events(port: &Port) -> Vec<Event> {
    port.events.lock().unwrap().drain(..).collect()
}
const PAD: &str = "model:057e:2009";
fn body(deadzone: f64) -> serde_json::Value {
    json!({"backend":"GamepadSDL3","name":"Pad","controller_type":1,"range_left":1.0,"range_right":1.0,
        "deadzone_left":deadzone,"deadzone_right":0.1,"trigger_threshold":0.5})
}
#[test]
fn setup_applies_before_replacing_only_its_identity_entry() {
    let (mut editor, port, root) = setup();
    // An entry this build can't read stays as it is.
    let mut draft = editor.store.begin().unwrap();
    let unreadable = json!({"identity": "model:045e:02ea", "config": {"backend": "Future"}});
    let old = json!({"identity": PAD, "config": body(0.1)});
    editor
        .store
        .edit(
            &mut draft,
            "input.controller_setups",
            json!([unreadable, old]),
        )
        .unwrap();
    editor.store.commit(&draft).unwrap();
    let write = ControllersOperation::Write {
        target: MappingTarget::Setup(PAD.into()),
        value: body(0.25),
    };
    editor.screen_operation(3, write, &port);
    // Nothing is written before the input owner plays it.
    assert_eq!(
        saved(&editor)["controller_setups"][1]["config"]["deadzone_left"],
        0.1
    );
    assert!(events(&port).iter().any(|event| matches!(
        event,
        Event::InputOperation {
            operation: InputOperation::EditSetup { identity, edit: SetupEdit::Body(body) },
            ..
        } if identity == PAD && body["deadzone_left"] == 0.25
    )));
    answer(
        &mut editor,
        &port,
        InputOperationResult::SetupSaved(Some(SetupChange::Saved(body(0.25)))),
    );
    let setups = saved(&editor)["controller_setups"].clone();
    assert_eq!(setups[0], unreadable);
    assert_eq!(setups[1]["config"]["deadzone_left"], 0.25);
    // Reset to defaults removes the controller's entry once it plays.
    editor.screen_operation(4, ControllersOperation::RestoreDefaults(PAD.into()), &port);
    assert!(events(&port).iter().any(|event| matches!(
        event,
        Event::InputOperation {
            operation: InputOperation::EditSetup {
                edit: SetupEdit::Remove,
                ..
            },
            ..
        }
    )));
    answer(
        &mut editor,
        &port,
        InputOperationResult::SetupSaved(Some(SetupChange::Removed)),
    );
    assert_eq!(saved(&editor)["controller_setups"], json!([unreadable]));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn damaged_settings_play_an_edit_without_writing_it() {
    let (mut editor, port, root) = setup();
    editor.screen_operation(
        4,
        ControllersOperation::SetName {
            identity: PAD.into(),
            name: "Couch".into(),
        },
        &port,
    );
    answer(&mut editor, &port, InputOperationResult::SetupSaved(None));
    assert!(saved(&editor)["controller_setups"].is_null());
    assert!(events(&port).iter().any(|event| matches!(
        event,
        Event::Controllers(ControllersEvent::Done {
            request: 4,
            result: Ok(())
        })
    )));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_failed_write_keeps_the_setup_and_writes_it_with_the_next() {
    let (mut editor, port, root) = setup();
    let set_type = |editor: &mut Editor, request, identity: &str| {
        editor.screen_operation(
            request,
            ControllersOperation::SetType {
                identity: identity.into(),
                style: jinnxd_common::input::ControllerStyle::Pro,
            },
            &port,
        );
    };
    // A folder where the settings file belongs makes every write fail.
    std::fs::create_dir(&editor.store.global).unwrap();
    set_type(&mut editor, 1, PAD);
    answer(
        &mut editor,
        &port,
        InputOperationResult::SetupSaved(Some(SetupChange::Saved(body(0.3)))),
    );
    let sent = events(&port);
    assert!(sent.iter().any(|e| matches!(
        e,
        Event::Controllers(ControllersEvent::Problem(WriteProblem::CannotWrite))
    )));
    // The change played: the screen's request succeeded.
    assert!(sent.iter().any(|e| matches!(
        e,
        Event::Controllers(ControllersEvent::Done {
            request: 1,
            result: Ok(())
        })
    )));
    std::fs::remove_dir(&editor.store.global).unwrap();
    set_type(&mut editor, 2, "model:045e:02ea");
    answer(
        &mut editor,
        &port,
        InputOperationResult::SetupSaved(Some(SetupChange::Saved(body(0.4)))),
    );
    let setups = saved(&editor)["controller_setups"].clone();
    assert_eq!(setups[0]["config"]["deadzone_left"], 0.3);
    assert_eq!(setups[1]["config"]["deadzone_left"], 0.4);
    assert!(events(&port).iter().any(|e| matches!(
        e,
        Event::Controllers(ControllersEvent::Problem(WriteProblem::None))
    )));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn reset_clears_settings_before_input_owner_forgets_them() {
    let (mut editor, port, root) = setup();
    let mut draft = editor.store.begin().unwrap();
    editor
        .store
        .edit(
            &mut draft,
            "input.controller_setups",
            json!([{"identity": PAD, "config": {}}]),
        )
        .unwrap();
    editor
        .store
        .edit(&mut draft, "input.controller_order", json!([PAD]))
        .unwrap();
    editor.store.commit(&draft).unwrap();
    editor.screen_operation(2, ControllersOperation::Reset, &port);
    assert_eq!(saved(&editor)["controller_setups"], json!([]));
    assert_eq!(saved(&editor)["controller_order"], json!([]));
    assert!(matches!(editor.pending, Some((_, Pending::Reset(2)))));
    answer(&mut editor, &port, InputOperationResult::ControllersReset);
    assert!(events(&port).iter().any(|e| matches!(
        e,
        Event::Controllers(ControllersEvent::Done {
            request: 2,
            result: Ok(())
        })
    )));
    // A reset whose write fails changes nothing and asks the owner nothing.
    std::fs::remove_file(&editor.store.global).unwrap();
    std::fs::create_dir(&editor.store.global).unwrap();
    editor.screen_operation(3, ControllersOperation::Reset, &port);
    assert!(editor.pending.is_none());
    assert!(events(&port).iter().any(|e| matches!(
        e,
        Event::Controllers(ControllersEvent::Done {
            request: 3,
            result: Err(_)
        })
    )));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn order_and_conversion_save_without_replacing_setups() {
    let (mut editor, port, root) = setup();
    let converted = |order: &str| ControllerSave {
        setups: Some(vec![json!({"identity": "keyboard", "config": {}})]),
        order: vec![order.into()],
    };
    editor.command(Command::SaveControllers(converted(PAD)), &port);
    assert_eq!(saved(&editor)["controller_order"], json!([PAD]));
    // A second conversion (another start before the first was read) keeps
    // what is saved.
    editor.command(
        Command::SaveControllers(converted("model:045e:02ea")),
        &port,
    );
    assert_eq!(saved(&editor)["controller_order"], json!([PAD]));
    editor.command(
        Command::ControllerOrder {
            request: 7,
            scope: OrderScope::Game,
            players: Vec::new(),
        },
        &port,
    );
    let order = vec!["model:045e:02ea".to_owned(), PAD.to_owned()];
    answer(
        &mut editor,
        &port,
        InputOperationResult::Reordered(Some(order.clone())),
    );
    let input = saved(&editor);
    assert_eq!(input["controller_order"], json!(order));
    assert_eq!(input["controller_setups"][0]["identity"], "keyboard");
    assert!(events(&port).iter().any(|event| matches!(
        event,
        Event::ControllerOrderApplied {
            request: 7,
            result: Ok(())
        }
    )));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_shortcuts_are_read_and_a_checked_write_is_saved() {
    let (mut editor, port, root) = setup();
    let read = |editor: &mut Editor, request| {
        editor.screen_operation(
            request,
            ControllersOperation::Read(MappingTarget::Shortcuts),
            &port,
        );
        events(&port)
            .into_iter()
            .find_map(|e| match e {
                Event::Controllers(ControllersEvent::Read {
                    request: answered,
                    result,
                }) if answered == request => Some(result.unwrap()),
                _ => None,
            })
            .expect("the shortcuts")
    };
    let mut shortcuts = read(&mut editor, 1);
    assert_eq!(shortcuts["show_ui"], "F4");
    shortcuts["pause"] = json!("F9");
    shortcuts["screenshot"] = json!("Unbound");
    let write = |editor: &mut Editor, request, value| {
        editor.screen_operation(
            request,
            ControllersOperation::Write {
                target: MappingTarget::Shortcuts,
                value,
            },
            &port,
        );
        events(&port)
            .into_iter()
            .find_map(|e| match e {
                Event::Controllers(ControllersEvent::Done {
                    request: answered,
                    result,
                }) if answered == request => Some(result),
                _ => None,
            })
            .expect("an answer")
    };
    assert_eq!(write(&mut editor, 2, shortcuts.clone()), Ok(()));
    let saved = editor.store.begin().unwrap().values["window"]["hotkeys"].clone();
    assert_eq!(
        (saved["pause"].clone(), saved["screenshot"].clone()),
        (json!("F9"), json!("Unbound"))
    );
    assert_eq!(read(&mut editor, 3), shortcuts);
    // A key this build doesn't know is refused and nothing changes.
    let mut unknown = shortcuts.clone();
    unknown["pause"] = json!("NoSuchKey");
    assert!(write(&mut editor, 4, unknown).is_err());
    assert_eq!(read(&mut editor, 5), shortcuts);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn bounded_event_queue_preserves_owner_requests_and_answers() {
    let (_editor, port, root) = setup();
    port.emit(Event::InputOperation {
        request: 1,
        operation: InputOperation::Setup(PAD.into()),
    });
    port.emit(Event::Controllers(ControllersEvent::Done {
        request: 2,
        result: Ok(()),
    }));
    for n in 0..200 {
        port.emit(Event::Error {
            message: n.to_string(),
        });
    }
    let events = events(&port);
    assert!(events.len() <= 64);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::InputOperation { request: 1, .. }))
    );
    assert!(events.iter().any(|e| matches!(
        e,
        Event::Controllers(ControllersEvent::Done { request: 2, .. })
    )));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn read_only_settings_are_reported_at_once_and_never_tried() {
    let (mut editor, port, root) = setup();
    editor.store.recover(Some(Recovered {
        document: json!({}),
        read_only: Some(ReadOnly::Newer),
    }));
    editor.writes.check(&editor.store, &port);
    assert!(events(&port).iter().any(|e| matches!(
        e,
        Event::Controllers(ControllersEvent::Problem(WriteProblem::ReadOnly))
    )));
    editor.screen_operation(
        1,
        ControllersOperation::SetName {
            identity: PAD.into(),
            name: "Couch".into(),
        },
        &port,
    );
    answer(
        &mut editor,
        &port,
        InputOperationResult::SetupSaved(Some(SetupChange::Saved(body(0.3)))),
    );
    // The change played and nothing was written.
    assert!(events(&port).iter().any(|e| matches!(
        e,
        Event::Controllers(ControllersEvent::Done {
            request: 1,
            result: Ok(())
        })
    )));
    assert!(!editor.store.global.exists());
    // Once the settings can be written again, the kept setup is written.
    editor.store.recover(None);
    editor.tick(&port);
    assert_eq!(saved(&editor)["controller_setups"][0]["identity"], PAD);
    assert!(events(&port).iter().any(|e| matches!(
        e,
        Event::Controllers(ControllersEvent::Problem(WriteProblem::None))
    )));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn profiles_save_rename_load_without_calibration_and_delete() {
    let (editor, _port, root) = setup();
    let run = |operation| profiles::run(&editor.store, 1, true, operation);
    let done = |event| match event {
        ControllersEvent::Done { result, .. } => result,
        event => panic!("not done: {event:?}"),
    };
    let listed = |event| match event {
        ControllersEvent::Profiles { result, .. } => result.unwrap(),
        event => panic!("not a list: {event:?}"),
    };
    let mut body =
        InputProfile::default_keyboard(0, jinnxd_common::input::ControllerStyle::JoyPair)
            .to_value();
    body["motion"] = json!({"motion_backend": "GamepadDriver", "calibration_device_id": "serial:x", "gyro_bias_x": 1.5});
    let save = |name: &str, replace| ProfileOperation::Save {
        name: name.into(),
        body: body.clone(),
        replace,
    };
    assert_eq!(done(run(save("Couch", false))), Ok(()));
    assert!(
        done(run(save("couch", false))).is_err(),
        "names differ by case only"
    );
    assert!(
        done(run(save("Desk", true))).is_err(),
        "nothing to overwrite"
    );
    assert!(done(run(save("a/b", false))).is_err());
    assert!(done(run(save(&"x".repeat(65), false))).is_err());
    let rename = ProfileOperation::Rename {
        from: "Couch".into(),
        to: "Desk".into(),
    };
    assert_eq!(done(run(rename)), Ok(()));
    assert_eq!(listed(run(ProfileOperation::List)), ["Desk"]);
    let ControllersEvent::Read {
        result: Ok(loaded), ..
    } = run(ProfileOperation::Load("Desk".into()))
    else {
        panic!("not loaded");
    };
    assert_eq!(loaded["right_joycon"], body["right_joycon"]);
    assert!(loaded["motion"].get("calibration_device_id").is_none());
    assert!(loaded["motion"].get("gyro_bias_x").is_none());
    // A keyboard profile is not a controller's.
    let ControllersEvent::Read { result, .. } = profiles::run(
        &editor.store,
        1,
        false,
        ProfileOperation::Load("Desk".into()),
    ) else {
        panic!("not a read");
    };
    assert!(result.is_err());
    assert_eq!(done(run(ProfileOperation::Delete("Desk".into()))), Ok(()));
    assert!(done(run(ProfileOperation::Delete("Desk".into()))).is_err());
    assert!(listed(run(ProfileOperation::List)).is_empty());
    std::fs::remove_dir_all(root).unwrap();
}
