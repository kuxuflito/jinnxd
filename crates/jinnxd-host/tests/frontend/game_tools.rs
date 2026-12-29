use super::*;
use jinnxd_host::frontend::services::*;
use std::{
    path::PathBuf,
    sync::{atomic::AtomicU64, mpsc::Receiver},
};

const JOB: JobId = 42;

#[derive(Clone, Debug)]
enum Sent {
    Tools(GameToolsCommand),
    Cancel(JobId),
}
struct Pages {
    visit: AtomicU64,
    events: Mutex<VecDeque<Event>>,
    wake: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    commands: Mutex<Vec<Sent>>,
    current: Mutex<GameToolsDocument>,
    starts: Mutex<Vec<Vec<u64>>>,
}
impl Default for Pages {
    fn default() -> Self {
        Self {
            visit: AtomicU64::new(0),
            events: Mutex::new(VecDeque::new()),
            wake: Mutex::new(None),
            commands: Mutex::new(Vec::new()),
            current: Mutex::new(GameToolsDocument::Batch(batch())),
            starts: Mutex::new(Vec::new()),
        }
    }
}
impl Pages {
    fn event(&self, request: Option<u64>, document: GameToolsDocument) {
        self.events
            .lock()
            .unwrap()
            .push_back(Event::GameTools(GameToolsEvent {
                visit: self.visit.load(Ordering::Acquire),
                request,
                result: Ok(document),
            }));
        let wake = self.wake.lock().unwrap().clone();
        if let Some(wake) = wake {
            wake();
        }
    }
    fn publish(&self, document: GameToolsDocument) {
        *self.current.lock().unwrap() = document.clone();
        self.event(None, document);
    }
    fn count(&self) -> usize {
        self.commands.lock().unwrap().len()
    }
    fn last(&self) -> Sent {
        self.commands.lock().unwrap().last().unwrap().clone()
    }
    fn game(&self) -> GameToolsView {
        let GameToolsDocument::Game(view) = &*self.current.lock().unwrap() else {
            panic!("game document")
        };
        view.clone()
    }
    fn batch(&self) -> TrimGamesView {
        let GameToolsDocument::Batch(view) = &*self.current.lock().unwrap() else {
            panic!("batch document")
        };
        view.clone()
    }
}
impl ServicePort for Pages {
    fn try_send(&self, command: Command) -> Result<(), SendError> {
        if let Command::CancelJob(job) = command {
            self.commands.lock().unwrap().push(Sent::Cancel(job));
            let mut view = self.batch();
            assert_eq!(view.progress.as_ref().unwrap().job, job);
            view.progress.as_mut().unwrap().stopping = true;
            self.publish(GameToolsDocument::Batch(view));
            return Ok(());
        }
        let Command::GameTools {
            visit,
            request,
            operation,
        } = command
        else {
            return Ok(());
        };
        self.visit.store(visit, Ordering::Release);
        self.commands
            .lock()
            .unwrap()
            .push(Sent::Tools(operation.clone()));
        if matches!(&operation, GameToolsCommand::Close) {
            return Ok(());
        }
        let mut document = self.current.lock().unwrap();
        match operation {
            GameToolsCommand::Open(entry) => *document = GameToolsDocument::Game(page(&entry)),
            GameToolsCommand::OpenBatch => *document = GameToolsDocument::Batch(batch()),
            GameToolsCommand::Run(task) => {
                let GameToolsDocument::Game(view) = &mut *document else {
                    panic!("game run")
                };
                view.progress = Some(GameToolsProgress {
                    task,
                    fraction: 0.63,
                    job: None,
                    stopping: false,
                });
            }
            GameToolsCommand::All(on) => {
                let GameToolsDocument::Batch(view) = &mut *document else {
                    panic!("batch all")
                };
                for game in &mut view.games {
                    if game.reason.is_none() {
                        game.on = on;
                    }
                }
            }
            GameToolsCommand::Set { title, on } => {
                let GameToolsDocument::Batch(view) = &mut *document else {
                    panic!("batch toggle")
                };
                let game = view
                    .games
                    .iter_mut()
                    .find(|game| game.title == title)
                    .unwrap();
                assert!(game.reason.is_none());
                game.on = on;
            }
            GameToolsCommand::StartBatch => {
                let GameToolsDocument::Batch(view) = &mut *document else {
                    panic!("batch start")
                };
                let selected: Vec<_> = view
                    .games
                    .iter()
                    .filter(|game| game.on && game.reason.is_none())
                    .collect();
                self.starts
                    .lock()
                    .unwrap()
                    .push(selected.iter().map(|game| game.title).collect());
                view.progress = Some(TrimGamesProgress {
                    job: JOB,
                    index: 0,
                    count: selected.len(),
                    game: Some(selected[0].name.clone()),
                    fraction: 0.31,
                    stopping: false,
                });
                view.result = None;
            }
            GameToolsCommand::Close => unreachable!(),
        }
        let snapshot = document.clone();
        drop(document);
        self.event(Some(request), snapshot);
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        self.events.lock().unwrap().pop_front()
    }
    fn set_waker(&self, wake: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.wake.lock().unwrap() = wake;
    }
}

fn enabled() -> GameToolsRow {
    GameToolsRow {
        enabled: true,
        reason: None,
    }
}
fn disabled(reason: GameToolsReason) -> GameToolsRow {
    GameToolsRow {
        enabled: false,
        reason: Some(reason),
    }
}
fn page(entry: &Entry) -> GameToolsView {
    let is_xci = entry
        .path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("xci"));
    GameToolsView {
        game: entry.name.clone(),
        cpu_bytes: 1_267_015_352,
        shader_bytes: if is_xci { 340 << 20 } else { 0 },
        decompressed_bytes: 0,
        file: if is_xci {
            GameFileKind::Cartridge
        } else {
            GameFileKind::Other
        },
        bytes_freed: if is_xci { 1_578_777_682 } else { 0 },
        clear_cpu: enabled(),
        clear_shaders: if is_xci {
            enabled()
        } else {
            disabled(GameToolsReason::NothingToClear)
        },
        clear_decompressed: disabled(GameToolsReason::NothingToClear),
        trim: enabled(),
        untrim: disabled(GameToolsReason::NotTrimmed),
        verify: enabled(),
        progress: None,
        notice: None,
        error: None,
    }
}
fn batch() -> TrimGamesView {
    let names = [
        "The Legend of Zelda: Breath of the Wild",
        "Mario Kart 8 Deluxe",
        "Super Mario Odyssey",
        "Splatoon 3",
        "Metroid Dread",
        "Super Mario Bros. Wonder",
        "Xenoblade Chronicles 3",
    ];
    TrimGamesView {
        games: names
            .into_iter()
            .enumerate()
            .map(|(index, name)| TrimGame {
                title: 0x0100_0000_0100_0000 + index as u64 * 0x2000,
                name: name.into(),
                file_size: if index == 3 {
                    3_822_520_893
                } else {
                    3_992_977_408
                },
                bytes_freed: if index == 3 {
                    0
                } else {
                    (index as u64 + 1) * (256 << 20)
                },
                on: index != 3,
                reason: (index == 3).then_some(GameToolsReason::AlreadyTrimmed),
                error: None,
            })
            .collect(),
        progress: None,
        result: None,
    }
}

struct Driver {
    control: test_support::Control,
    notices: Receiver<Notice>,
    output: PathBuf,
}
impl Driver {
    fn next(&self) -> Notice {
        self.notices
            .recv_timeout(Duration::from_secs(30))
            .expect("game tools frontend watchdog")
    }
    fn key(&self, code: Scancode, named: Keycode, count: usize) {
        for _ in 0..count {
            press(&self.control, code, named);
            self.control.ping();
            while !matches!(self.next(), Notice::Pong) {}
            self.capture("input");
        }
    }
    fn enter(&self) {
        self.key(Scancode::RETURN, Keycode::RETURN, 1);
    }
    fn back(&self) {
        self.key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
    }
    fn down(&self, count: usize) {
        self.key(Scancode::DOWN, Keycode::DOWN, count);
    }
    fn up(&self, count: usize) {
        self.key(Scancode::UP, Keycode::UP, count);
    }
    fn left(&self) {
        self.key(Scancode::LEFT, Keycode::LEFT, 1);
    }
    fn right(&self) {
        self.key(Scancode::RIGHT, Keycode::RIGHT, 1);
    }
    fn capture(&self, name: &str) {
        let path = self.output.join(format!("game-tools-{name}.ppm"));
        self.control.capture_frontend(path.clone());
        while !matches!(self.next(), Notice::FrontendCaptured(actual) if actual == path) {}
    }
    fn snapshot(&self, name: &str) {
        let until = Instant::now() + Duration::from_millis(600);
        loop {
            self.capture("warm");
            if Instant::now() >= until {
                break;
            }
        }
        self.capture(name);
    }
    /// Opens the game's details on Game tools, six rows below Play.
    fn details(&self) {
        self.key(Scancode::SPACE, Keycode::SPACE, 1);
        self.down(6);
    }
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn game_and_batch_tools_render_and_route_real_input() {
    let pages = Arc::new(Pages::default());
    let xci = Entry {
        path: "Breath of the Wild.xci".into(),
        application_id: 0x0100_0000_0100_0000,
        name: "The Legend of Zelda: Breath of the Wild".into(),
        publisher: "Nintendo".into(),
        display_version: "1.6.0".into(),
        file_size: 3_992_977_408,
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    };
    let nsp = Entry {
        path: "Tears of the Kingdom.nsp".into(),
        application_id: 0x0100_0000_0200_0000,
        name: "The Legend of Zelda: Tears of the Kingdom".into(),
        ..xci.clone()
    };
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(pages.clone()),
        applets: None,
        assets: assets(),
        library: Library::new(vec![xci.clone(), nsp], vec![]),
        input: Default::default(),
        launch: Arc::new(|_, _| {
            Box::new(|_| Err("the tools fixture does not launch a guest".into()))
        }),
    };
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let output = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/ui-game-tools")
                });
            std::fs::create_dir_all(&output).unwrap();
            let driver = Driver {
                control,
                notices,
                output,
            };
            while !matches!(
                driver.next(),
                Notice::FrontendPhase {
                    phase: "library",
                    ..
                }
            ) {}
            page_flow(&driver, &pages, &xci);
            batch_flow(&driver, &pages);
            driver.control.stop();
        },
    )
    .unwrap();
}

fn page_flow(driver: &Driver, pages: &Pages, xci: &Entry) {
    driver.details();
    driver.snapshot("01-details");
    driver.enter();
    assert!(
        matches!(pages.last(), Sent::Tools(GameToolsCommand::Open(game)) if game.application_id == xci.application_id)
    );
    driver.snapshot("02-page-xci");
    driver.down(3);
    driver.enter();
    driver.snapshot("05b-trim-confirm");
    let before = pages.count();
    driver.enter();
    assert_eq!(pages.count(), before);
    driver.enter();
    driver.left();
    driver.enter();
    assert!(matches!(
        pages.last(),
        Sent::Tools(GameToolsCommand::Run(GameToolsTask::Trim))
    ));
    driver.snapshot("08-trim-progress");
    let before = pages.count();
    driver.back();
    driver.enter();
    assert_eq!(pages.count(), before);
    let mut view = pages.game();
    view.progress = None;
    view.bytes_freed = 0;
    view.trim = disabled(GameToolsReason::AlreadyTrimmed);
    view.untrim = enabled();
    pages.publish(GameToolsDocument::Game(view));
    driver.up(3);
    driver.enter();
    driver.snapshot("05-clear-confirm");
    let before = pages.count();
    driver.enter();
    assert_eq!(pages.count(), before);
    driver.enter();
    driver.left();
    driver.enter();
    assert!(matches!(
        pages.last(),
        Sent::Tools(GameToolsCommand::Run(GameToolsTask::ClearCpu))
    ));
    let mut view = pages.game();
    view.cpu_bytes = 0;
    view.clear_cpu = disabled(GameToolsReason::NothingToClear);
    view.progress = None;
    pages.publish(GameToolsDocument::Game(view));
    driver.snapshot("11-cpu-cleared");
    driver.back();
    driver.enter();
    assert!(
        matches!(pages.last(), Sent::Tools(GameToolsCommand::Open(game)) if game.application_id == xci.application_id)
    );
    let mut running = pages.game();
    running.clear_cpu = disabled(GameToolsReason::Running);
    running.clear_shaders = disabled(GameToolsReason::Running);
    running.trim = disabled(GameToolsReason::Running);
    running.untrim = disabled(GameToolsReason::Running);
    pages.publish(GameToolsDocument::Game(running));
    driver.snapshot("04-page-running");
    let before = pages.count();
    driver.enter();
    assert_eq!(pages.count(), before);
    driver.back();
    driver.back();
    driver.right();
    driver.details();
    driver.enter();
    assert!(
        matches!(pages.last(), Sent::Tools(GameToolsCommand::Open(game)) if game.path.extension().unwrap() == "nsp")
    );
    driver.snapshot("03-page-nsp");
    driver.down(1);
    let before = pages.count();
    driver.enter();
    assert_eq!(pages.count(), before);
    driver.snapshot("03b-empty-shaders");
    driver.back();
    driver.back();
}

fn batch_flow(driver: &Driver, pages: &Pages) {
    driver.key(Scancode::TAB, Keycode::TAB, 1);
    driver.down(5);
    driver.enter();
    assert!(matches!(
        pages.last(),
        Sent::Tools(GameToolsCommand::OpenBatch)
    ));
    driver.snapshot("09b-trim-games");
    driver.down(3);
    let before = pages.count();
    driver.enter();
    assert_eq!(pages.count(), before);
    driver.down(3);
    driver.right();
    driver.snapshot("09c-scrolled-anchor");
    driver.down(1);
    driver.enter();
    assert!(matches!(
        pages.last(),
        Sent::Tools(GameToolsCommand::All(false))
    ));
    assert!(pages.batch().games.iter().all(|game| !game.on));
    driver.left();
    driver.up(6);
    driver.enter();
    let first = pages.batch().games[0].title;
    assert!(
        matches!(pages.last(), Sent::Tools(GameToolsCommand::Set { title, on: true }) if title == first)
    );
    driver.down(1);
    driver.enter();
    let second = pages.batch().games[1].title;
    assert!(
        matches!(pages.last(), Sent::Tools(GameToolsCommand::Set { title, on: true }) if title == second)
    );
    let view = pages.batch();
    let selected: Vec<_> = view
        .games
        .iter()
        .filter(|game| game.on)
        .map(|game| game.title)
        .collect();
    assert_eq!(
        selected,
        view.games[..2]
            .iter()
            .map(|game| game.title)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        view.games
            .iter()
            .filter(|game| game.on)
            .map(|game| game.bytes_freed)
            .sum::<u64>(),
        768 << 20
    );
    driver.right();
    driver.down(2);
    driver.snapshot("09d-two-selected");
    driver.enter();
    let before = pages.count();
    driver.enter();
    assert_eq!(pages.count(), before);
    driver.enter();
    driver.left();
    driver.enter();
    assert!(matches!(
        pages.last(),
        Sent::Tools(GameToolsCommand::StartBatch)
    ));
    assert_eq!(
        pages.starts.lock().unwrap().as_slice(),
        std::slice::from_ref(&selected)
    );
    driver.snapshot("10-trim-games-progress");
    let before = pages.count();
    driver.back();
    assert_eq!(pages.count(), before);
    driver.enter();
    assert!(matches!(pages.last(), Sent::Cancel(JOB)));
    driver.enter();
    driver.back();
    assert_eq!(pages.count(), before + 1);
    assert!(pages.batch().progress.unwrap().stopping);
    assert!(
        pages.batch().games[..2]
            .iter()
            .all(|game| game.on && game.reason.is_none())
    );
    driver.snapshot("10a-stopping");
    let mut stopped = pages.batch();
    stopped.progress = None;
    stopped.result = Some(TrimGamesResult {
        trimmed: 0,
        failed: 1,
        skipped: 0,
    });
    stopped.games[0].error = Some("Couldn't trim file.".into());
    pages.publish(GameToolsDocument::Batch(stopped));
    driver.snapshot("10c-stopped-result");
    assert!(pages.batch().games[..2].iter().all(|game| game.on));
    driver.enter();
    driver.left();
    driver.enter();
    assert!(matches!(
        pages.last(),
        Sent::Tools(GameToolsCommand::StartBatch)
    ));
    assert_eq!(pages.starts.lock().unwrap().last().unwrap(), &selected);
    let mut result = pages.batch();
    result.progress = None;
    result.result = Some(TrimGamesResult {
        trimmed: 1,
        failed: 1,
        skipped: 0,
    });
    result.games[0].reason = Some(GameToolsReason::AlreadyTrimmed);
    result.games[0].on = false;
    result.games[0].bytes_freed = 0;
    result.games[0].error = None;
    result.games[1].error = Some("Couldn't trim file.".into());
    pages.publish(GameToolsDocument::Batch(result));
    driver.snapshot("10b-trim-games-result");
    assert!(pages.batch().games[1].on);
    driver.back();
    driver.enter();
    assert!(matches!(
        pages.last(),
        Sent::Tools(GameToolsCommand::OpenBatch)
    ));
    driver.back();
}
