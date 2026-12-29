use super::*;
use crate::frontend::services::{Event, SendError, ServicePort};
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
    /// The last request and what it asked.
    fn last(&self) -> (u64, SettingsOperation) {
        match self.commands.lock().unwrap().last().cloned() {
            Some(Command::Settings { request, operation }) => (request, operation),
            command => panic!("not a settings request: {command:?}"),
        }
    }
}

fn choice(value: &str) -> Choice {
    Choice {
        value: value.into(),
        label: value.into(),
    }
}
fn field(
    key: &'static str,
    category: &'static str,
    value: &str,
    editor: SettingEditor,
) -> SettingField {
    SettingField {
        key,
        category,
        label: key,
        value: value.into(),
        display: value.into(),
        help: String::new(),
        editor,
        applies: None,
    }
}
fn document(changes: usize, classes: &[&str]) -> SettingsDocument {
    let selected = classes.iter().map(|class| (*class).into()).collect();
    SettingsDocument {
        has_override: false,
        custom_consoles: Vec::new(),
        changes,
        game_running: false,
        restart_game: false,
        fields: vec![
            field("Volume", "Audio", "100", SettingEditor::Fixed),
            field(
                "Output",
                "Audio",
                "native",
                SettingEditor::Choices {
                    options: vec![choice("native"), choice("dummy")],
                    searchable: false,
                },
            ),
            field(
                "Classes",
                "Diagnostics",
                "",
                SettingEditor::Multiple {
                    options: vec![choice("Cpu"), choice("Gpu"), choice("Audio")],
                    selected,
                },
            ),
        ],
        notice: String::new(),
    }
}
/// Settings of all games, answered with `document`.
fn opened(document: SettingsDocument) -> (Settings, Arc<Port>) {
    let port = Arc::new(Port::default());
    let mut settings = Settings::open(port.clone(), None);
    let (request, _) = port.last();
    assert!(!settings.done(request, Ok(document)));
    (settings, port)
}
fn press(settings: &mut Settings, actions: &[Action]) -> Option<Outcome> {
    let mut outcome = None;
    for action in actions {
        outcome = settings.act(*action);
    }
    outcome
}
fn answer(settings: &mut Settings, port: &Port, document: SettingsDocument) -> bool {
    let (request, _) = port.last();
    settings.done(request, Ok(document))
}

#[test]
fn dirty_exit_focuses_cancel_and_closes_after_save() {
    let (mut settings, port) = opened(document(1, &[]));
    assert!(press(&mut settings, &[Action::Back]).is_none());
    assert_eq!((settings.view, settings.focus), (View::Exit, EXIT_CANCEL));
    press(&mut settings, &[Action::Up, Action::Up, Action::Accept]);
    assert!(matches!(port.last().1, SettingsOperation::Save));
    assert!(answer(&mut settings, &port, document(0, &[])));
}

#[test]
fn a_choice_is_sent_and_its_answer_returns_to_the_field() {
    let (mut settings, port) = opened(document(0, &[]));
    press(
        &mut settings,
        &[Action::Accept, Action::Down, Action::Accept],
    );
    assert_eq!(
        (settings.view, settings.focus),
        (View::Choices, 0),
        "on the current option"
    );
    press(&mut settings, &[Action::Down, Action::Accept]);
    let SettingsOperation::Set { key, value } = port.last().1 else {
        panic!("not a set");
    };
    assert_eq!((key, value), ("Output", SettingValue::Text("dummy".into())));
    answer(&mut settings, &port, document(1, &[]));
    assert_eq!((settings.view, settings.focus), (View::Fields, 1));
}

#[test]
fn class_toggle_keeps_option_order_and_drops_unknown_entries() {
    let (mut settings, port) = opened(document(0, &["Gpu", "Bogus"]));
    // Diagnostics, Classes, then past Search, All classes, Cpu and Gpu to Audio.
    press(
        &mut settings,
        &[Action::Down, Action::Accept, Action::Accept],
    );
    press(
        &mut settings,
        &[
            Action::Down,
            Action::Down,
            Action::Down,
            Action::Down,
            Action::Accept,
        ],
    );
    let SettingsOperation::Set { value, .. } = port.last().1 else {
        panic!("not a set");
    };
    let expected = vec!["Gpu".to_owned(), "Audio".to_owned()];
    assert_eq!(value, SettingValue::Selection(expected));
    answer(&mut settings, &port, document(1, &["Gpu", "Audio"]));
    assert_eq!(
        (settings.view, settings.focus),
        (View::Choices, 4),
        "the multiple choice stays open"
    );
}

#[test]
fn only_the_outstanding_request_is_answered() {
    let (mut settings, port) = opened(document(1, &[]));
    let save = settings.save_row();
    settings.focus = save;
    press(&mut settings, &[Action::Accept]);
    let (request, _) = port.last();
    assert!(!settings.done(request - 1, Err("stale".into())));
    assert!(settings.pending.is_some() && settings.error.is_none());
    press(&mut settings, &[Action::Up]);
    assert_eq!(settings.focus, 0, "input waits for the answer");
    assert!(!settings.done(request, Ok(document(0, &[]))));
    assert_eq!((settings.pending, settings.focus), (None, save));
}

#[test]
fn system_files_wait_for_answers_and_restore_row_focus() {
    use crate::frontend::services::{
        SetupDialog, SystemFilesCommand as Sent, SystemFilesStatus, SystemFilesView,
    };
    let mut fields = document(0, &[]);
    fields
        .fields
        .push(field("Region", "System", "", SettingEditor::Fixed));
    fields.fields.push(field(
        "KeysAndFirmware",
        "System",
        "",
        SettingEditor::SystemFiles,
    ));
    let (mut settings, port) = opened(fields);
    let sent = || -> Vec<Sent> {
        port.commands
            .lock()
            .unwrap()
            .iter()
            .filter_map(|command| match command {
                Command::SystemFiles(command) => Some(*command),
                _ => None,
            })
            .collect()
    };
    let page = |dialog| SystemFilesView {
        status: SystemFilesStatus {
            keys: true,
            firmware: Some("20.1.1".into()),
        },
        dialog,
        result: None,
    };
    let confirm = || {
        Some(SetupDialog::Confirm {
            version: "21.0.0".into(),
            replaces: Some("20.1.1".into()),
            file: String::new(),
        })
    };
    // Audio, Diagnostics, then System's second field.
    press(
        &mut settings,
        &[
            Action::Down,
            Action::Down,
            Action::Accept,
            Action::Down,
            Action::Accept,
        ],
    );
    assert_eq!(sent(), [Sent::Open]);
    assert_eq!(settings.layers().modal, Some(Doc::Setup));
    press(&mut settings, &[Action::Accept, Action::Back]);
    assert_eq!(sent(), [Sent::Open], "A and B wait for the answer");
    settings.show_system_files(page(None));
    // The rows wrap; Right is A.
    press(&mut settings, &[Action::Down, Action::Down, Action::Right]);
    press(&mut settings, &[Action::Accept]);
    assert_eq!(sent(), [Sent::Open, Sent::InstallKeys]);
    settings.show_system_files(page(None));
    press(&mut settings, &[Action::Up, Action::Accept]);
    settings.show_system_files(page(confirm()));
    press(&mut settings, &[Action::Accept]);
    settings.show_system_files(page(confirm()));
    press(&mut settings, &[Action::Up, Action::Accept]);
    assert_eq!(
        sent()[2..],
        [Sent::InstallFirmware, Sent::Cancel, Sent::Install],
        "the confirmation starts on Cancel"
    );
    settings.show_system_files(page(Some(SetupDialog::InstallingFirmware {
        version: "21.0.0".into(),
        percent: 40,
    })));
    press(
        &mut settings,
        &[Action::Back, Action::Accept, Action::Up, Action::Left],
    );
    assert_eq!(sent().len(), 5, "progress takes no input");
    assert!(settings.system_files.is_some());
    settings.show_system_files(page(None));
    press(&mut settings, &[Action::Accept]);
    assert_eq!(
        sent().last(),
        Some(&Sent::InstallFirmware),
        "focus returns to the row that installed"
    );
    settings.show_system_files(page(None));
    press(&mut settings, &[Action::Left]);
    assert!(settings.system_files.is_none());
    assert_eq!((settings.view, settings.focus), (View::Fields, 1));
    assert_eq!(settings.layers().modal, Some(Doc::Storage));
}
