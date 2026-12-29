use super::*;
use crate::frontend::services::{Progress, SaveRow, SavesUser, SendError, ServicePort};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

const GAME: u64 = 0x0100_0000_0000_1000;
const PLAYER: UserId = UserId([2, 0]);
const GUEST: UserId = UserId([3, 0]);

#[derive(Default)]
struct Port(Mutex<Vec<Command>>);
impl ServicePort for Port {
    fn try_send(&self, command: Command) -> Result<(), SendError> {
        self.0.lock().unwrap().push(command);
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        None
    }
}
impl Port {
    fn last(&self) -> Option<Command> {
        self.0.lock().unwrap().last().cloned()
    }
    fn count(&self) -> usize {
        self.0.lock().unwrap().len()
    }
}

fn save(user: Option<UserId>, backups: usize) -> SaveRow {
    SaveRow {
        record: SaveRecord {
            key: SaveKey { title: GAME, user },
            size: 4096,
            changed: Some(SystemTime::UNIX_EPOCH),
            backups,
            last_backup: None,
            has_save: true,
        },
        game: "Game".into(),
        owner: user.map(|user| user.to_string()),
        picture: None,
    }
}
fn listing(rows: Vec<SaveRow>, imports_device: bool) -> Event {
    let users = [PLAYER, GUEST]
        .map(|id| SavesUser {
            id,
            name: id.to_string(),
            picture: None,
        })
        .into();
    Event::Saves(SavesEvent::Listing(SavesListing {
        page: SavesPage::Game(GAME),
        title: "Game".into(),
        rows,
        users,
        imports_device,
    }))
}
fn backup(name: &str, age: u64) -> BackupRecord {
    BackupRecord {
        name: name.into(),
        created: SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000 - age),
        size: 1,
        automatic: false,
    }
}
/// The frontend's routing: only events the screen claims reach it.
fn deliver(model: &mut SavesModel, event: Event) {
    assert!(model.claims(&event), "unclaimed {event:?}");
    model.event(event);
}
fn opened(rows: Vec<SaveRow>, imports_device: bool) -> (Arc<Port>, SavesModel) {
    let port = Arc::new(Port::default());
    let mut model = SavesModel::open(port.clone(), SavesPage::Game(GAME), None);
    assert!(matches!(
        port.last(),
        Some(Command::Saves(SavesCommand::ListGame(GAME)))
    ));
    assert!(!model.shown(), "the page shows once it is listed");
    deliver(&mut model, listing(rows, imports_device));
    assert!(model.shown());
    (port, model)
}

#[test]
fn restore_asks_with_focus_on_cancel_and_waits_for_its_job() {
    let player = SaveKey {
        title: GAME,
        user: Some(PLAYER),
    };
    let (port, mut model) = opened(vec![save(Some(PLAYER), 2), save(None, 0)], false);
    let playing = Playing::default();
    model.act(Action::Accept, playing);
    model.act(Action::Down, playing);
    model.act(Action::Accept, playing);
    assert!(matches!(
        port.last(),
        Some(Command::Saves(SavesCommand::ListBackups(key))) if key == player
    ));
    deliver(
        &mut model,
        Event::Saves(SavesEvent::Backups {
            save: player,
            backups: vec![backup("newer", 1), backup("older", 2)],
        }),
    );
    assert!(model.restore.is_some());

    let sent = port.count();
    model.act(Action::Accept, playing);
    model.act(Action::Accept, playing);
    assert_eq!(port.count(), sent, "the confirmation starts on Cancel");
    assert!(model.question.is_none() && model.restore.is_some());

    model.act(Action::Accept, playing);
    model.act(Action::Left, playing);
    model.act(Action::Accept, playing);
    assert!(matches!(
        port.last(),
        Some(Command::Saves(SavesCommand::Restore { save, backup }))
            if save == player && backup == "newer"
    ));
    deliver(
        &mut model,
        Event::Progress(Progress {
            job: 7,
            label: "Restoring…".into(),
            current: 40,
            total: Some(100),
            cancellable: false,
        }),
    );
    assert!(model.dialog_shown());
    assert!(
        !model.act(Action::Back, playing),
        "no input while a job runs"
    );
    assert!(model.restore.is_some());
    deliver(
        &mut model,
        Event::JobFinished {
            job: 7,
            result: Ok(String::new()),
        },
    );
    assert!(model.restore.is_none() && model.actions.is_some());
    assert!(matches!(
        port.last(),
        Some(Command::Saves(SavesCommand::ListGame(GAME)))
    ));
}

#[test]
fn import_asks_for_a_user_or_names_the_device_save() {
    let source = PathBuf::from("/saves/export.zip");
    let (port, mut model) = opened(vec![], false);
    let playing = Playing::default();
    let choose = |model: &mut SavesModel| {
        model.act(Action::Accept, playing);
        assert!(matches!(
            port.last(),
            Some(Command::ChooseFile(FileChoice::SaveImport))
        ));
        let sent = port.count();
        model.act(Action::Accept, playing);
        assert_eq!(
            port.count(),
            sent,
            "the page waits under the storage browser"
        );
        deliver(model, Event::FileChosen(Some(source.clone())));
        assert!(model.shown() && model.import.is_some());
    };
    choose(&mut model);
    let sent = port.count();
    model.act(Action::Accept, playing);
    assert_eq!(port.count(), sent, "focus starts on Cancel");
    assert!(model.import.is_none());
    choose(&mut model);
    model.act(Action::Up, playing);
    model.act(Action::Accept, playing);
    assert!(matches!(
        port.last(),
        Some(Command::Saves(SavesCommand::Import { save, source: path }))
            if save.user == Some(GUEST) && path == source
    ));

    let (port, mut model) = opened(vec![], true);
    model.act(Action::Accept, playing);
    deliver(&mut model, Event::FileChosen(Some(source.clone())));
    model.act(Action::Left, playing);
    model.act(Action::Accept, playing);
    assert!(matches!(
        port.last(),
        Some(Command::Saves(SavesCommand::Import { save, .. }))
            if save == SaveKey { title: GAME, user: None }
    ));
}

#[test]
fn a_running_game_dims_its_writes_but_not_export() {
    let (port, mut model) = opened(vec![save(Some(PLAYER), 1)], false);
    let playing = Playing {
        running: Some(GAME),
        starting: None,
    };
    model.act(Action::Accept, playing);
    let sent = port.count();
    model.act(Action::Accept, playing);
    assert_eq!(port.count(), sent, "Back up waits for the game to stop");
    model.act(Action::Down, playing);
    model.act(Action::Down, playing);
    model.act(Action::Accept, playing);
    assert!(matches!(
        port.last(),
        Some(Command::ChooseFile(FileChoice::SaveExport))
    ));
    deliver(&mut model, Event::FileChosen(Some("/exports".into())));
    assert!(matches!(
        port.last(),
        Some(Command::Saves(SavesCommand::Export { folder, .. })) if folder == Path::new("/exports")
    ));
}

#[test]
fn failures_answer_oldest_request_and_leave_unrelated_errors() {
    let elsewhere = Event::Error {
        message: "Elsewhere".into(),
    };
    let port = Arc::new(Port::default());
    let mut model = SavesModel::open(port, SavesPage::Game(GAME), Some("Game".into()));
    assert!(
        !model.claims(&elsewhere),
        "the listing fails only by its answer"
    );
    deliver(
        &mut model,
        Event::Saves(SavesEvent::Failed("Unreadable".into())),
    );
    assert!(model.shown() && model.unreadable);
    assert_eq!(
        model.listing.as_ref().unwrap().title,
        "Game",
        "the library's name"
    );

    // A failed restore lists the page and, with Restore open, the backups.
    let (port, mut model) = opened(vec![save(Some(PLAYER), 1)], false);
    let playing = Playing::default();
    model.act(Action::Accept, playing);
    model.act(Action::Down, playing);
    model.act(Action::Accept, playing);
    let player = SaveKey {
        title: GAME,
        user: Some(PLAYER),
    };
    deliver(
        &mut model,
        Event::Saves(SavesEvent::Backups {
            save: player,
            backups: vec![backup("only", 1)],
        }),
    );
    model.act(Action::Accept, playing);
    model.act(Action::Left, playing);
    model.act(Action::Accept, playing);
    let sent = port.count();
    deliver(
        &mut model,
        Event::JobFinished {
            job: 7,
            result: Err("Restore failed".into()),
        },
    );
    assert_eq!(port.count(), sent + 2);
    deliver(
        &mut model,
        Event::Saves(SavesEvent::Failed("No page".into())),
    );
    deliver(
        &mut model,
        Event::Saves(SavesEvent::Failed("No backups".into())),
    );
    assert!(!model.claims(&elsewhere));
    // Nothing is outstanding, so A asks again.
    model.act(Action::Accept, playing);
    assert!(model.question.is_some());
}

#[test]
fn back_leaves_while_an_answer_is_outstanding() {
    let (port, mut model) = opened(vec![save(Some(PLAYER), 1)], false);
    let playing = Playing::default();
    model.act(Action::Accept, playing);
    model.act(Action::Down, playing);
    model.act(Action::Accept, playing);
    assert!(matches!(
        port.last(),
        Some(Command::Saves(SavesCommand::ListBackups(_)))
    ));
    let sent = port.count();
    model.act(Action::Accept, playing);
    assert_eq!(port.count(), sent, "A waits for the backups");
    assert!(!model.act(Action::Back, playing));
    assert!(model.actions.is_none());
    assert!(model.act(Action::Back, playing), "Back closes the page");
}
