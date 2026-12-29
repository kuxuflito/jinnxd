use super::*;
use std::sync::{Arc, Mutex};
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
    fn take(&self) -> Vec<Command> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
    fn opening(&self) -> (u64, u64) {
        match self.take().pop().unwrap() {
            Command::GameTools { visit, request, .. } => (visit, request),
            _ => unreachable!(),
        }
    }
}
fn game() -> Entry {
    Entry {
        path: "game.xci".into(),
        application_id: 0x2000,
        name: "Game".into(),
        publisher: String::new(),
        display_version: String::new(),
        file_size: 0,
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    }
}
fn view() -> GameToolsDocument {
    let enabled = GameToolsRow {
        enabled: true,
        reason: None,
    };
    GameToolsDocument::Game(GameToolsView {
        game: "Game".into(),
        cpu_bytes: 5,
        shader_bytes: 1,
        decompressed_bytes: 0,
        file: GameFileKind::Cartridge,
        bytes_freed: 7,
        clear_cpu: enabled.clone(),
        clear_shaders: enabled.clone(),
        clear_decompressed: enabled.clone(),
        trim: enabled.clone(),
        untrim: GameToolsRow {
            enabled: false,
            reason: Some(GameToolsReason::NotTrimmed),
        },
        verify: enabled,
        progress: None,
        notice: None,
        error: None,
    })
}
fn batch() -> GameToolsDocument {
    GameToolsDocument::Batch(TrimGamesView {
        games: (0..7)
            .map(|title| TrimGame {
                title,
                name: format!("Game {title}"),
                file_size: 1,
                bytes_freed: 1,
                on: true,
                reason: None,
                error: None,
            })
            .collect(),
        progress: None,
        result: None,
    })
}
fn answer(model: &mut ServiceModel, visit: u64, request: Option<u64>, document: GameToolsDocument) {
    model.event(Event::GameTools(GameToolsEvent {
        visit,
        request,
        result: Ok(document),
    }));
}
#[test]
fn confirmation_and_stale_visits_route_only_intended_actions() {
    let port = Arc::new(Port::default());
    let mut model = ServiceModel::new(port.clone());
    model.open_tools(Some(game()));
    let (visit, request) = port.opening();
    model.act(Action::Back);
    assert!(port.take().is_empty());
    answer(&mut model, visit, Some(request), view());
    model.act(Action::Down);
    model.act(Action::Down);
    model.act(Action::Down);
    model.act(Action::Accept);
    model.act(Action::Accept);
    assert!(port.take().is_empty());
    model.act(Action::Accept);
    model.act(Action::Left);
    model.act(Action::Accept);
    let sent = port.take();
    let request = match sent.as_slice() {
        [
            Command::GameTools {
                visit: own,
                request,
                operation: GameToolsCommand::Run(GameToolsTask::Trim),
            },
        ] if *own == visit => *request,
        _ => panic!("{sent:?}"),
    };
    model.act(Action::Back);
    model.act(Action::Accept);
    assert!(port.take().is_empty());
    let GameToolsDocument::Game(mut working) = view() else {
        unreachable!()
    };
    working.progress = Some(GameToolsProgress {
        task: GameToolsTask::Trim,
        fraction: 0.,
        job: None,
        stopping: false,
    });
    answer(
        &mut model,
        visit,
        Some(request),
        GameToolsDocument::Game(working),
    );
    model.act(Action::Back);
    assert!(port.take().is_empty());
    model.close_tools();
    model.open_tools(None);
    let (next, _) = port.opening();
    assert_ne!(next, visit);
    answer(&mut model, visit, None, view());
    assert!(!model.visible());
}
#[test]
fn batch_columns_retain_the_game_anchor_and_stop_is_sent_once() {
    let port = Arc::new(Port::default());
    let mut model = ServiceModel::new(port.clone());
    model.open_tools(None);
    let (visit, request) = port.opening();
    answer(&mut model, visit, Some(request), batch());
    for _ in 0..6 {
        model.act(Action::Down);
    }
    model.act(Action::Right);
    model.act(Action::Down);
    model.act(Action::Left);
    model.act(Action::Accept);
    let sent = port.take();
    let request = match sent.as_slice() {
        [
            Command::GameTools {
                request,
                operation:
                    GameToolsCommand::Set {
                        title: 6,
                        on: false,
                    },
                ..
            },
        ] => *request,
        _ => panic!("{sent:?}"),
    };
    model.act(Action::Accept);
    model.act(Action::Back);
    assert!(port.take().is_empty());
    answer(&mut model, visit, Some(request), batch());
    let GameToolsDocument::Batch(mut working) = batch() else {
        unreachable!()
    };
    working.progress = Some(TrimGamesProgress {
        job: 77,
        index: 3,
        count: 7,
        game: None,
        fraction: 0.5,
        stopping: false,
    });
    answer(&mut model, visit, None, GameToolsDocument::Batch(working));
    model.act(Action::Back);
    model.act(Action::Accept);
    model.act(Action::Accept);
    assert!(matches!(port.take().as_slice(), [Command::CancelJob(77)]));
}
