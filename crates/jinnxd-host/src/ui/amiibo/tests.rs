use super::*;
use crate::{
    frontend::{applets::InteractiveApplets, services::*},
    input::Input,
    ui::{FrontendModel, FrontendUpdate, Library, frontend::Layer},
};
use jinnxd_services::{
    applet::{provider::Reply, seams::AmiiboTags},
    application::AccountStore,
};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
};

static SERIAL: AtomicU64 = AtomicU64::new(0);
#[derive(Default)]
struct Port {
    commands: Mutex<Vec<Command>>,
    events: Mutex<VecDeque<Event>>,
}
impl ServicePort for Port {
    fn try_send(&self, command: Command) -> Result<(), SendError> {
        self.commands.lock().unwrap().push(command);
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        self.events.lock().unwrap().pop_front()
    }
}
struct Fixture {
    root: PathBuf,
    port: Arc<Port>,
    nfc: Arc<NfcState>,
    model: FrontendModel,
    mailbox: Arc<InteractiveApplets>,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        drop(std::fs::remove_dir_all(&self.root));
    }
}
impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "amiibo-ui-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
        let nfc = Arc::new(NfcState::new(&root, root.join("key_retail.bin"), accounts).unwrap());
        let port = Arc::new(Port::default());
        let mailbox = InteractiveApplets::new();
        let entry = Entry {
            path: "fixture.nro".into(),
            application_id: 0x100,
            name: "Fixture".into(),
            publisher: String::new(),
            display_version: String::new(),
            file_size: 0,
            own_update: false,
            target: jinnxd_content::GuestTarget::Nx1,
            facts: Default::default(),
        };
        let mut model = FrontendModel::new(Library::new(vec![entry.clone()], vec![]));
        model.connect(Some(port.clone()), Some(mailbox.clone()));
        model.connect_amiibo(Some(nfc.clone()));
        model.update(FrontendUpdate::Attached(entry));
        model.update(FrontendUpdate::GuestFrameReady(None));
        Self {
            root,
            port,
            nfc,
            model,
            mailbox,
        }
    }
    fn visit(&self) -> u64 {
        self.port
            .commands
            .lock()
            .unwrap()
            .iter()
            .rev()
            .find_map(|command| match command {
                Command::Amiibo {
                    visit,
                    operation: AmiiboCommand::Open { .. },
                } => Some(*visit),
                _ => None,
            })
            .unwrap()
    }
    fn document(&mut self, document: AmiiboDocument) {
        self.port
            .events
            .lock()
            .unwrap()
            .push_back(Event::Amiibo(AmiiboEvent::View {
                visit: self.visit(),
                document,
            }));
        self.model.poll();
    }
}
fn figures() -> AmiiboDocument {
    AmiiboDocument {
        status: AmiiboStatus::Done,
        online: true,
        series: vec!["First".into(), "Second".into()],
        figures: (0..14)
            .map(|at| AmiiboFigure {
                id: format!("{at:016x}"),
                name: format!("Figure {at}"),
                series: if at == 13 { "Second" } else { "First" }.into(),
                picture: None,
            })
            .collect(),
        ..Default::default()
    }
}

#[test]
fn amiibo_listening_retries_and_grid_moves_scan_target() {
    let mut f = Fixture::new();
    let (send, received) = mpsc::channel();
    f.nfc
        .begin_search(Reply::new(move |scan| {
            send.send(scan).unwrap();
        }))
        .unwrap();
    f.model.update(FrontendUpdate::Menu);
    f.model.poll();
    assert_eq!(f.model.layer(), Layer::Pause);
    assert!(
        !f.port
            .commands
            .lock()
            .unwrap()
            .iter()
            .any(|command| matches!(command, Command::Amiibo { .. }))
    );
    f.model.update(FrontendUpdate::Resumed);
    f.model.poll();
    assert_eq!(f.model.layer(), Layer::Amiibo);
    assert!(f.model.pauses_game());
    f.model.act(Action::Accept);
    assert!(
        !f.port
            .commands
            .lock()
            .unwrap()
            .iter()
            .any(|command| matches!(
                command,
                Command::Amiibo {
                    operation: AmiiboCommand::File,
                    ..
                }
            ))
    );
    f.document(figures());
    for action in [
        Action::Right,
        Action::Right,
        Action::Right,
        Action::Down,
        Action::Down,
        Action::Right,
        Action::Accept,
    ] {
        f.model.act(action);
    }
    assert!(
        f.port
            .commands
            .lock()
            .unwrap()
            .iter()
            .any(|command| matches!(
                command,
                Command::Amiibo {
                    operation: AmiiboCommand::Update,
                    ..
                }
            ))
    );
    for action in [Action::Left, Action::Up, Action::Left, Action::Accept] {
        f.model.act(action);
    }
    assert_eq!(
        received.recv().unwrap(),
        jinnxd_services::applet::seams::AmiiboScan::Found(format!("{:016x}", 6))
    );
    assert_eq!(f.model.layer(), Layer::Gameplay);
    assert!(!f.model.pauses_game());
}

#[test]
fn cancel_disarms_listening_and_stale_results_stay_closed() {
    let mut f = Fixture::new();
    f.nfc.begin_search(Reply::new(|_| {})).unwrap();
    f.model.poll();
    let old = f.visit();
    f.model.act(Action::Back);
    f.model.poll();
    assert_eq!(f.model.layer(), Layer::Gameplay);
    f.nfc.end_search().unwrap();
    f.model.poll();
    f.nfc.begin_search(Reply::new(|_| {})).unwrap();
    f.model.poll();
    assert_ne!(f.visit(), old);
    f.port
        .events
        .lock()
        .unwrap()
        .push_back(Event::Amiibo(AmiiboEvent::View {
            visit: old,
            document: figures(),
        }));
    f.model.poll();
    assert!(f.model.prompts().groups.is_none());
    f.document(figures());
    f.model.act(Action::NextGroup);
    assert!(f.port.commands.lock().unwrap().iter().any(|command| matches!(command, Command::Amiibo { operation: AmiiboCommand::Series(series), .. } if series == "Second")));
}

#[test]
fn cabinet_keeps_target_and_cancel_precedes_other_answers() {
    let mut f = Fixture::new();
    f.nfc.begin_search(Reply::new(|_| {})).unwrap();
    let guest = f.mailbox.guest();
    let answers = Arc::new(Mutex::new(Vec::new()));
    let nfc = f.nfc.clone();
    let ask = |operation| {
        let target = nfc.open_settings().unwrap();
        let output = answers.clone();
        guest.provider().amiibo_settings(
            AmiiboSettingsRequest {
                operation,
                target,
                nickname: String::new(),
                owner: "Owner".into(),
            },
            Reply::new(move |answer| output.lock().unwrap().push(answer)),
        );
        target
    };
    let target = ask(AmiiboOperation::EraseGameData);
    f.model.poll();
    f.document(figures());
    f.model.act(Action::Accept);
    assert!(f.nfc.searching_for_amiibo().is_some());
    assert_eq!(
        f.nfc.settings_figure(target).unwrap().0,
        format!("{:016x}", 0)
    );
    f.model.act(Action::Accept);
    assert_eq!(*answers.lock().unwrap(), [AmiiboSettingsAnswer::Cancelled]);
    ask(AmiiboOperation::NicknameAndOwner);
    f.model.poll();
    f.document(figures());
    f.model.act(Action::Accept);
    f.model.input(&Input::Text("Name🎮".into()));
    f.model.act(Action::Submit);
    assert!(
        matches!(&answers.lock().unwrap()[1], AmiiboSettingsAnswer::Done { nickname: Some(nickname), .. } if nickname == "Name🎮")
    );
    assert!(!f.mailbox.snapshot().captures_input);
}

#[cfg(feature = "test-support")]
#[test]
fn pointer_keeps_figure_viewport_when_side_hints_change() {
    use crate::ui::view::Doc;
    let mut fixture = Fixture::new();
    fixture.nfc.begin_search(Reply::new(|_| {})).unwrap();
    fixture.model.poll();
    fixture.document(figures());
    let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/ui");
    let mut view = View::new(&assets).unwrap();
    fixture.model.render(&mut view).unwrap();
    view.frame([1280, 720]).unwrap();
    let grid = view
        .session()
        .element_box(Doc::Amiibo as usize, "amiibo-grid", false)
        .unwrap()
        .unwrap();
    view.scroll(
        [grid.x + grid.width / 2., grid.y + grid.height / 2.],
        [0., 300.],
    )
    .unwrap();
    view.frame([1280, 720]).unwrap();
    let offset = view
        .session()
        .element_box(Doc::Amiibo as usize, "amiibo-grid", false)
        .unwrap()
        .unwrap()
        .scroll_top;
    assert!(offset > 0.);
    for action in [
        Action::Right,
        Action::Right,
        Action::Right,
        Action::Right,
        Action::Down,
        Action::Down,
    ] {
        fixture.model.pointer_action(action, &mut Vec::new());
        view.preserve_scroll(|view| fixture.model.render(view))
            .unwrap();
        view.frame([1280, 720]).unwrap();
        assert_eq!(
            view.session()
                .element_box(Doc::Amiibo as usize, "amiibo-grid", false)
                .unwrap()
                .unwrap()
                .scroll_top,
            offset
        );
    }
    fixture
        .model
        .pointer_action(Action::NextGroup, &mut Vec::new());
    view.preserve_scroll(|view| fixture.model.render(view))
        .unwrap();
    view.frame([1280, 720]).unwrap();
}
