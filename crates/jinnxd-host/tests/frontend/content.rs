use super::*;
use services::{
    CheatFile, CheatFileState, CheatGroup, ContentDlc, ContentDocument, ContentUpdate, Event,
    GameCheat, GameContentDocument, GameContentEvent, GameContentOperation, GameContentPage,
    GameMod, ModsDocument,
};
use std::{path::PathBuf, sync::mpsc::Receiver};

struct Pages {
    events: Mutex<VecDeque<Event>>,
    waker: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    commands: Mutex<Vec<GameContentOperation>>,
    current: Mutex<GameContentDocument>,
}
impl Default for Pages {
    fn default() -> Self {
        Self {
            events: Mutex::new(VecDeque::new()),
            waker: Mutex::new(None),
            commands: Mutex::new(Vec::new()),
            current: Mutex::new(GameContentDocument::Closed),
        }
    }
}
impl Pages {
    fn event(&self, event: Event) {
        self.events.lock().unwrap().push_back(event);
        let wake = self.waker.lock().unwrap().clone();
        if let Some(wake) = wake {
            wake();
        }
    }
    fn last(&self) -> GameContentOperation {
        self.commands.lock().unwrap().last().cloned().unwrap()
    }
}
impl services::ServicePort for Pages {
    fn try_send(&self, command: services::Command) -> Result<(), services::SendError> {
        let services::Command::GameContent { request, operation } = command else {
            return Ok(());
        };
        let mut current = self.current.lock().unwrap();
        match &operation {
            GameContentOperation::Open { page, .. } => {
                *current = match page {
                    GameContentPage::Updates => updates(),
                    GameContentPage::Mods => mods(false),
                    GameContentPage::LiveCheats => mods(true),
                }
            }
            GameContentOperation::Close => *current = GameContentDocument::Closed,
            GameContentOperation::SetCheat { key, enabled } => {
                if let GameContentDocument::Mods(mods) = &mut *current {
                    for cheat in mods
                        .cheats
                        .iter_mut()
                        .flat_map(|group| &mut group.files)
                        .flat_map(|file| &mut file.cheats)
                    {
                        if cheat.key == *key {
                            cheat.enabled = *enabled;
                        }
                    }
                }
            }
            _ => {}
        }
        self.commands.lock().unwrap().push(operation);
        let document = current.clone();
        drop(current);
        self.event(Event::GameContent(GameContentEvent {
            request,
            result: Ok(document),
            error: None,
        }));
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        self.events.lock().unwrap().pop_front()
    }
    fn set_waker(&self, waker: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.waker.lock().unwrap() = waker;
    }
}

fn updates() -> GameContentDocument {
    GameContentDocument::Updates(ContentDocument {
        active: Some("u160".into()),
        updates: [
            ("u160", "1.6.0", false),
            ("u150", "1.5.0", false),
            ("u140", "1.4.0", true),
        ]
        .into_iter()
        .map(|(key, version, unreadable)| ContentUpdate {
            key: key.into(),
            version: version.into(),
            unreadable,
        })
        .collect(),
        dlc: [
            ("d1", "Pack 1", true, false),
            ("d2", "Pack 2", false, false),
            ("d3", "Expansion Pass", true, false),
            ("d4", "Pack 3", false, true),
        ]
        .into_iter()
        .map(|(key, name, enabled, unreadable)| ContentDlc {
            key: key.into(),
            name: name.into(),
            enabled,
            unreadable,
        })
        .collect(),
    })
}
fn mods(live: bool) -> GameContentDocument {
    let cheat = |key: &str, name: &str, enabled| GameCheat {
        key: key.into(),
        name: name.into(),
        enabled,
    };
    GameContentDocument::Mods(ModsDocument {
        live,
        repository: Default::default(),
        mods: [
            ("m1", "60 FPS", true, true),
            ("m2", "Better Textures", true, true),
            ("m3", "Japanese Voices", false, false),
            ("m4", "Online cheats", true, true),
        ]
        .into_iter()
        .map(|(key, name, enabled, deletable)| GameMod {
            key: key.into(),
            name: name.into(),
            enabled,
            deletable,
        })
        .collect(),
        cheats: vec![
            CheatGroup {
                name: "Online cheats".into(),
                mod_enabled: true,
                files: vec![
                    CheatFile {
                        name: "AAAA.txt".into(),
                        state: CheatFileState::Current,
                        cheats: vec![
                            cheat("c1", "Infinite Health", true),
                            cheat("c2", "Max Rupees", false),
                        ],
                    },
                    CheatFile {
                        name: "BBBB.txt".into(),
                        state: CheatFileState::OtherVersion,
                        cheats: vec![],
                    },
                ],
            },
            CheatGroup {
                name: "60 FPS".into(),
                mod_enabled: true,
                files: vec![CheatFile {
                    name: "CCCC.txt".into(),
                    state: CheatFileState::Unreadable,
                    cheats: vec![],
                }],
            },
            CheatGroup {
                name: "Japanese Voices".into(),
                mod_enabled: false,
                files: vec![CheatFile {
                    name: "DDDD.txt".into(),
                    state: CheatFileState::Current,
                    cheats: vec![cheat("c3", "Mute", false)],
                }],
            },
        ],
    })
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
            .expect("content frontend watchdog")
    }
    fn phase(&self, wanted: &str) {
        while !matches!(self.next(), Notice::FrontendPhase { phase, .. } if phase == wanted) {}
    }
    fn key(&self, code: Scancode, named: Keycode, count: usize) {
        for _ in 0..count {
            press(&self.control, code, named);
            self.control.ping();
            while !matches!(self.next(), Notice::Pong) {}
            self.capture("content-input.ppm");
        }
    }
    fn capture(&self, name: &str) {
        let path = self.output.join(name);
        self.control.capture_frontend(path.clone());
        while !matches!(self.next(), Notice::FrontendCaptured(actual) if actual == path) {}
    }
    fn snapshot(&self, name: &str) {
        let until = Instant::now() + Duration::from_millis(600);
        loop {
            self.capture("content-warm.ppm");
            if Instant::now() >= until {
                break;
            }
        }
        self.capture(name);
    }
    /// Opens the page that is `row` rows below Play in the details.
    fn open_details(&self, row: usize) {
        self.key(Scancode::SPACE, Keycode::SPACE, 1);
        self.key(Scancode::DOWN, Keycode::DOWN, row);
        self.key(Scancode::RETURN, Keycode::RETURN, 1);
    }
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn installed_content_screens_render_and_route_changes() {
    let port = Arc::new(Pages::default());
    let game = Entry {
        name: "Game".into(),
        application_id: 0x0100000000010000,
        ..entry()
    };
    let state = Arc::new(State::default());
    let launch_state = state.clone();
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: Some(port.clone()),
        applets: None,
        assets: assets(),
        library: Library::new(vec![game], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let state = launch_state.clone();
            Box::new(move |_| {
                Ok(prepared(
                    entry,
                    state,
                    Arc::new(AtomicBool::new(true)),
                    false,
                ))
            })
        }),
    };
    test_support::run_frontend(Options { width: 1280, height: 720, validation: validation(), ..Default::default() }, frontend, move |control, notices| {
        let output = std::env::var_os("JINNXD_UI_TEST_OUTPUT").map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/ui-content"));
        std::fs::create_dir_all(&output).unwrap();
        let driver = Driver { control, notices, output };
        driver.phase("library");
        capture_pages(&driver, &port);
        driver.control.frontend_confirm();
        driver.phase("frame");
        driver.key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
        driver.key(Scancode::UP, Keycode::UP, 3);
        driver.key(Scancode::RETURN, Keycode::RETURN, 1);
        assert!(matches!(port.last(), GameContentOperation::Open { page: GameContentPage::LiveCheats, .. }));
        driver.snapshot("mods-05b-pause-cheats.ppm");
        driver.key(Scancode::RETURN, Keycode::RETURN, 1);
        assert!(matches!(port.last(), GameContentOperation::SetCheat { key, enabled: false } if key == "c1"));
        assert!(state.paused.load(Ordering::Acquire));
        driver.key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
        // From Cheats, over the last row, to Library.
        driver.key(Scancode::DOWN, Keycode::DOWN, 4);
        driver.key(Scancode::RETURN, Keycode::RETURN, 1);
        driver.open_details(UPDATES_AND_DLC);
        driver.snapshot("content-04-running-note.ppm");
        driver.control.stop();
    }).unwrap();
}

/// The rows from Play down to Updates and DLC in a game's details.
const UPDATES_AND_DLC: usize = 3;

fn capture_pages(driver: &Driver, port: &Pages) {
    driver.open_details(UPDATES_AND_DLC);
    assert!(matches!(
        port.last(),
        GameContentOperation::Open {
            page: GameContentPage::Updates,
            ..
        }
    ));
    driver.snapshot("content-02-page.ppm");
    driver.key(Scancode::RIGHT, Keycode::RIGHT, 1);
    driver.key(Scancode::DOWN, Keycode::DOWN, 1);
    driver.snapshot("content-03-dlc-section.ppm");
    driver.key(Scancode::ESCAPE, Keycode::ESCAPE, 1);
    driver.key(Scancode::UP, Keycode::UP, 1);
    driver.key(Scancode::RETURN, Keycode::RETURN, 1);
    assert!(matches!(
        port.last(),
        GameContentOperation::Open {
            page: GameContentPage::Mods,
            ..
        }
    ));
    driver.snapshot("mods-02-page.ppm");
    driver.key(Scancode::RIGHT, Keycode::RIGHT, 1);
    driver.snapshot("mods-02b-cheats.ppm");
    driver.key(Scancode::LEFT, Keycode::LEFT, 1);
    driver.key(Scancode::F5, Keycode::F5, 1);
    driver.snapshot("mods-03-delete-confirm.ppm");
    let count = port.commands.lock().unwrap().len();
    driver.key(Scancode::RETURN, Keycode::RETURN, 1);
    assert_eq!(port.commands.lock().unwrap().len(), count);
    driver.key(Scancode::ESCAPE, Keycode::ESCAPE, 2);
    port.event(Event::ContentFound { updates: 2, dlc: 3 });
    driver.snapshot("content-05-scan-notice.ppm");
}
