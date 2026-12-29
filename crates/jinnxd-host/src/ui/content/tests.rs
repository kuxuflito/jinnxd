use super::*;
use crate::frontend::services::{
    CheatFile, CheatFileState, CheatGroup, ContentDlc, ContentDocument, ContentUpdate, Event,
    GameCheat, GameMod, ModsDocument, SendError, ServicePort,
};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Port(Mutex<Vec<Command>>);
impl ServicePort for Port {
    fn try_send(&self, command: Command) -> std::result::Result<(), SendError> {
        self.0.lock().unwrap().push(command);
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        None
    }
}
impl Port {
    fn last(&self) -> (u64, GameContentOperation) {
        match self.0.lock().unwrap().last().cloned().unwrap() {
            Command::GameContent { request, operation } => (request, operation),
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
fn entry() -> Entry {
    Entry {
        path: "game.nsp".into(),
        application_id: 0x0100000000010000,
        name: "Game".into(),
        publisher: String::new(),
        display_version: String::new(),
        file_size: 0,
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    }
}
fn deliver(content: &mut Content, request: u64, document: GameContentDocument) {
    content.done(GameContentEvent {
        request,
        result: Ok(document),
        error: None,
    });
}

#[test]
fn unreadable_rows_keep_geometry_and_work_finishes_after_back() {
    let port = Arc::new(Port::default());
    let mut requests = 40;
    let mut content = Content::open(
        port.clone(),
        entry(),
        GameContentPage::Updates,
        &mut requests,
    );
    let document = GameContentDocument::Updates(ContentDocument {
        active: Some("active".into()),
        updates: vec![
            ContentUpdate {
                key: "broken".into(),
                version: String::new(),
                unreadable: true,
            },
            ContentUpdate {
                key: "active".into(),
                version: String::new(),
                unreadable: false,
            },
        ],
        dlc: vec![ContentDlc {
            key: "dlc".into(),
            name: String::new(),
            enabled: true,
            unreadable: false,
        }],
    });
    deliver(&mut content, requests, document);
    assert!(content.cells[content.selected].kind == Kind::Update);
    content.act(Action::Up, &mut requests);
    assert!(content.cells[content.selected].kind == Kind::NoUpdate);
    content.act(Action::Down, &mut requests);
    content.act(Action::Right, &mut requests);
    assert!(content.cells[content.selected].kind == Kind::DlcAdd);
    content.act(Action::Up, &mut requests);
    content.act(Action::Right, &mut requests);
    assert!(content.cells[content.selected].kind == Kind::DlcOff);
    content.act(Action::Accept, &mut requests);
    let (write, operation) = port.last();
    assert!(matches!(operation, GameContentOperation::AllDlc(false)));
    assert!(
        matches!(&content.document, Some(GameContentDocument::Updates(state)) if state.dlc[0].enabled)
    );
    content.act(Action::Accept, &mut requests);
    assert_eq!(port.last().0, write);
    assert!(content.act(Action::Back, &mut requests));
    assert!(matches!(port.last(), (id, GameContentOperation::Close) if id > write));
    let commands = port.0.lock().unwrap();
    assert!(
        matches!(&commands[commands.len() - 2], Command::GameContent { request, operation: GameContentOperation::AllDlc(false) } if *request == write)
    );
}

#[test]
fn mods_skip_inert_cheats_and_delete_requires_leaving_cancel() {
    let port = Arc::new(Port::default());
    let mut requests = 100;
    let mut content = Content::open(port.clone(), entry(), GameContentPage::Mods, &mut requests);
    let document = GameContentDocument::Mods(ModsDocument {
        mods: vec![GameMod {
            key: "mod".into(),
            name: String::new(),
            enabled: true,
            deletable: true,
        }],
        cheats: vec![
            CheatGroup {
                name: "Off".into(),
                mod_enabled: false,
                files: vec![CheatFile {
                    name: String::new(),
                    state: CheatFileState::Current,
                    cheats: vec![GameCheat {
                        key: "off".into(),
                        name: String::new(),
                        enabled: true,
                    }],
                }],
            },
            CheatGroup {
                name: "On".into(),
                mod_enabled: true,
                files: vec![
                    CheatFile {
                        name: String::new(),
                        state: CheatFileState::OtherVersion,
                        cheats: vec![],
                    },
                    CheatFile {
                        name: String::new(),
                        state: CheatFileState::Current,
                        cheats: vec![GameCheat {
                            key: "on".into(),
                            name: String::new(),
                            enabled: false,
                        }],
                    },
                ],
            },
        ],
        live: false,
        repository: Default::default(),
    });
    deliver(&mut content, requests, document.clone());
    content.act(Action::X, &mut requests);
    assert_eq!(content.confirmation.as_ref().unwrap().selected, 1);
    content.act(Action::Accept, &mut requests);
    assert!(matches!(port.last().1, GameContentOperation::Open { .. }));
    content.act(Action::Right, &mut requests);
    assert!(content.cells[content.selected].kind == Kind::Cheat);
    content.act(Action::Accept, &mut requests);
    assert!(
        matches!(port.last().1, GameContentOperation::SetCheat { key, enabled: true } if key == "on")
    );
    deliver(&mut content, requests, document);
    content.act(Action::Left, &mut requests);
    content.act(Action::Up, &mut requests);
    content.act(Action::Up, &mut requests);
    content.act(Action::X, &mut requests);
    content.act(Action::Left, &mut requests);
    content.act(Action::Accept, &mut requests);
    assert!(matches!(port.last().1, GameContentOperation::DeleteMod(key) if key == "mod"));
    content.done(GameContentEvent {
        request: requests,
        result: Ok(GameContentDocument::Mods(ModsDocument {
            mods: Vec::new(),
            cheats: Vec::new(),
            live: false,
            repository: Default::default(),
        })),
        error: Some("partial cleanup failure".into()),
    });
    assert!(
        matches!(&content.document, Some(GameContentDocument::Mods(state)) if state.mods.is_empty())
    );
    assert!(content.error.is_some());
    assert!(content.confirmation.is_none());
}
