use super::*;
use jinnxd_host::frontend::{applets::InteractiveApplets, services::*};
use jinnxd_services::{
    applet::{
        provider::{AmiiboOperation, AmiiboSettingsAnswer, AmiiboSettingsRequest, Reply},
        seams::AmiiboTags,
    },
    application::AccountStore,
    nfc::NfcState,
};
use std::{path::PathBuf, sync::atomic::AtomicU64};

#[derive(Default)]
struct Catalogue {
    visit: AtomicU64,
    events: Mutex<VecDeque<Event>>,
    wake: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    picture: Arc<[u8]>,
}
impl Catalogue {
    fn event(&self, event: Event) {
        self.events.lock().unwrap().push_back(event);
        if let Some(wake) = &*self.wake.lock().unwrap() {
            wake();
        }
    }
    fn show(&self, document: AmiiboDocument) {
        self.event(Event::Amiibo(AmiiboEvent::View {
            visit: self.visit.load(Ordering::Acquire),
            document,
        }));
    }
}
impl ServicePort for Catalogue {
    fn try_send(&self, command: Command) -> std::result::Result<(), SendError> {
        match command {
            Command::Amiibo {
                visit,
                operation: AmiiboCommand::Open { .. },
            } => {
                self.visit.store(visit, Ordering::Release);
                self.show(document());
                self.event(Event::Amiibo(AmiiboEvent::Picture {
                    visit,
                    figure: "0000000000000000".into(),
                    encoded: self.picture.clone(),
                }));
            }
            Command::Settings {
                request,
                operation: SettingsOperation::Open(_),
            } => self.event(Event::Settings(SettingsEvent::Done {
                request,
                result: Ok(network()),
            })),
            _ => {}
        }
        Ok(())
    }
    fn poll(&self) -> Option<Event> {
        self.events.lock().unwrap().pop_front()
    }
    fn set_waker(&self, wake: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.wake.lock().unwrap() = wake;
    }
}
fn document() -> AmiiboDocument {
    let names = [
        "Link - Tears of the Kingdom",
        "Zelda - Tears of the Kingdom",
        "Ganondorf - Tears of the Kingdom",
        "Link - Archer",
        "Link - Rider",
        "Zelda",
        "Guardian",
        "Bokoblin",
        "Daruk",
        "Mipha",
        "Revali",
        "Urbosa",
    ];
    let mut figures: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(at, name)| AmiiboFigure {
            id: format!("{at:016x}"),
            name: (*name).into(),
            series: "Legend Of Zelda".into(),
            picture: None,
        })
        .collect();
    figures.push(AmiiboFigure {
        id: "0000000000000099".into(),
        name: "Link".into(),
        series: "Super Smash Bros.".into(),
        picture: None,
    });
    AmiiboDocument {
        status: AmiiboStatus::Done,
        series: vec!["Legend Of Zelda".into(), "Super Smash Bros.".into()],
        figures,
        last_figure: Some("0000000000000002".into()),
        online: true,
        ..Default::default()
    }
}
fn network() -> SettingsDocument {
    let fields = [
        ("EnableInternetAccess", "Internet access", "Off"),
        ("MultiplayerMode", "Multiplayer", "Off"),
        ("MultiplayerDisableP2p", "Disable peer-to-peer", "Off"),
        ("MultiplayerLanInterfaceId", "LAN interface", "Default"),
        ("MultiplayerLdnPassphrase", "Private network code", "Public"),
        ("LdnServer", "RyuLDN server", "Not configured"),
        ("EnableOnlineAmiibo", "Online Amiibo catalogue", "On"),
    ]
    .into_iter()
    .map(|(key, label, display)| SettingField {
        key,
        category: "Network",
        label,
        value: display.into(),
        display: display.into(),
        help: if key == "EnableOnlineAmiibo" {
            "Downloads the Amiibo catalogue and pictures for Scan Amiibo."
        } else {
            ""
        }
        .into(),
        editor: SettingEditor::Fixed,
        applies: None,
    })
    .collect();
    SettingsDocument {
        has_override: false,
        custom_consoles: Vec::new(),
        changes: 0,
        game_running: false,
        restart_game: false,
        fields,
        notice: String::new(),
    }
}
fn capture(
    control: &test_support::Control,
    notices: &std::sync::mpsc::Receiver<Notice>,
    folder: &std::path::Path,
    name: &str,
) {
    settle(notices);
    let path = folder.join(format!("amiibo-{name}.ppm"));
    control.capture_frontend(path.clone());
    loop {
        if let Notice::FrontendCaptured(actual) =
            notices.recv_timeout(Duration::from_secs(20)).unwrap()
        {
            assert_eq!(actual, path);
            break;
        }
    }
}
#[test]
#[ignore = "requires native WSI and shader objects"]
fn picker_and_cabinet_render_and_route_real_input() {
    let root = std::env::temp_dir().join(format!("amiibo-native-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let keys = root.join("key_retail.bin");
    std::fs::write(&keys, [0; 160]).unwrap();
    let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
    let nfc = Arc::new(NfcState::new(&root, keys.clone(), accounts).unwrap());
    let state = Arc::new(State {
        amiibo: Some(nfc.clone()),
        ..Default::default()
    });
    let launched = state.clone();
    // 2x2 uncompressed 32-bit top-origin TGA for figure preview tests.
    const TEST_TGA: [u8; 34] = [
        0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 32, 0x28, 255, 255, 255, 255, 255, 255,
        255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    ];
    let catalogue = Arc::new(Catalogue {
        picture: Arc::from(TEST_TGA.as_slice()),
        ..Default::default()
    });
    let applets = InteractiveApplets::new();
    let guest = applets.guest();
    let mut game = entry();
    game.name = "The Legend of Zelda: Tears of the Kingdom".into();
    let frontend = Frontend {
        starting: false,
        assets: assets(),
        library: Library::new(vec![game], vec![]),
        input: Default::default(),
        services: Some(catalogue.clone()),
        applets: Some(applets),
        prepare_shaders: None,
        launch: Arc::new(move |entry, _| {
            let state = launched.clone();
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
    test_support::run_frontend(
        Options {
            width: 1280,
            height: 720,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let folder = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
                .map(PathBuf::from)
                .unwrap_or_else(|| root.join("captures"));
            std::fs::create_dir_all(&folder).unwrap();
            let view = |wanted: &str| {
                loop {
                    if let Notice::FrontendView(title) =
                        notices.recv_timeout(Duration::from_secs(30)).unwrap()
                        && title == wanted
                    {
                        break;
                    }
                }
            };
            loop {
                if matches!(
                    notices.recv_timeout(Duration::from_secs(30)).unwrap(),
                    Notice::FrontendPhase {
                        phase: "library",
                        ..
                    }
                ) {
                    break;
                }
            }
            control.frontend_confirm();
            loop {
                if matches!(
                    notices.recv_timeout(Duration::from_secs(30)).unwrap(),
                    Notice::FrontendPhase {
                        phase: "attached",
                        ..
                    }
                ) {
                    break;
                }
            }
            settle(&notices);
            nfc.begin_search(Reply::new(|_| {})).unwrap();
            view("Scan Amiibo");
            capture(&control, &notices, &folder, "01-picker");
            assert!(state.paused.load(Ordering::Acquire));
            control.frontend_right();
            control.frontend_down();
            control.frontend_down();
            capture(&control, &notices, &folder, "grid-scrolled");
            let mut all = document();
            all.show_all = true;
            all.figures.extend(
                [
                    "Callie",
                    "Marie",
                    "Inkling Girl",
                    "Inkling Boy",
                    "Inkling Squid",
                ]
                .into_iter()
                .enumerate()
                .map(|(at, name)| AmiiboFigure {
                    id: format!("{:016x}", at + 0x100),
                    name: name.into(),
                    series: "Splatoon".into(),
                    picture: None,
                }),
            );
            all.figures.extend(
                [
                    ("Animal Crossing", "Isabelle"),
                    ("Super Mario", "Mario"),
                    ("Pokemon", "Pikachu"),
                ]
                .into_iter()
                .enumerate()
                .map(|(at, (series, name))| AmiiboFigure {
                    id: format!("{:016x}", at + 0x200),
                    name: name.into(),
                    series: series.into(),
                    picture: None,
                }),
            );
            all.series = [
                "Animal Crossing",
                "Legend Of Zelda",
                "Pokemon",
                "Splatoon",
                "Super Mario",
                "Super Smash Bros.",
            ]
            .map(str::to_owned)
            .into();
            all.last_figure = Some("0000000000000100".into());
            catalogue.show(all);
            settle(&notices);
            for _ in 0..2 {
                press(&control, Scancode::PAGEDOWN, Keycode::PAGEDOWN);
            }
            capture(&control, &notices, &folder, "02-show-all");
            control.frontend_back();
            settle(&notices);
            nfc.end_search().unwrap();
            settle(&notices);
            std::fs::remove_file(&keys).unwrap();
            nfc.begin_search(Reply::new(|_| {})).unwrap();
            view("Scan Amiibo");
            for _ in 0..2 {
                control.frontend_right();
            }
            control.frontend_down();
            control.frontend_down();
            capture(&control, &notices, &folder, "03-no-key-file");
            control.frontend_confirm();
            assert!(nfc.searching_for_amiibo().is_some());
            control.frontend_back();
            settle(&notices);
            nfc.end_search().unwrap();
            settle(&notices);
            std::fs::write(&keys, [0; 160]).unwrap();
            nfc.begin_search(Reply::new(|_| {})).unwrap();
            view("Scan Amiibo");
            for (name, status, error) in [
                ("04-loading", AmiiboStatus::Loading, None),
                (
                    "05-couldnt-connect",
                    AmiiboStatus::Failed,
                    Some("Couldn't connect."),
                ),
                ("06-no-figures", AmiiboStatus::Done, None),
            ] {
                catalogue.show(AmiiboDocument {
                    status,
                    online: true,
                    catalogue_error: error.map(str::to_owned),
                    ..Default::default()
                });
                if status == AmiiboStatus::Done {
                    control.frontend_up();
                    control.frontend_up();
                }
                capture(&control, &notices, &folder, name);
            }
            let mut bad = document();
            bad.error = Some("Couldn't read file.".into());
            catalogue.show(bad);
            control.frontend_down();
            control.frontend_down();
            capture(&control, &notices, &folder, "07-couldnt-read-file");
            let mut offline = document();
            offline.online = false;
            catalogue.show(offline);
            settle(&notices);
            control.frontend_up();
            control.frontend_up();
            press(&control, Scancode::LEFT, Keycode::LEFT);
            capture(&control, &notices, &folder, "08b-picker-catalogue-off");
            control.frontend_back();
            settle(&notices);
            nfc.end_search().unwrap();
            let answers = Arc::new(Mutex::new(Vec::new()));
            for (operation, name) in [
                (AmiiboOperation::NicknameAndOwner, "05b-settings-nickname"),
                (AmiiboOperation::EraseGameData, "06-settings-erase"),
                (AmiiboOperation::Format, "07-settings-format"),
                (AmiiboOperation::Restore, "restore-failed"),
            ] {
                let target = nfc.open_settings().unwrap();
                let output = answers.clone();
                guest.provider().amiibo_settings(
                    AmiiboSettingsRequest {
                        operation,
                        target,
                        nickname: String::new(),
                        owner: "RyuPlayer".into(),
                    },
                    Reply::new(move |answer| output.lock().unwrap().push(answer)),
                );
                view("Amiibo settings");
                if operation == AmiiboOperation::NicknameAndOwner {
                    capture(&control, &notices, &folder, "05a-settings-picker");
                }
                control.frontend_confirm();
                if operation == AmiiboOperation::NicknameAndOwner {
                    view("Nickname");
                    control.text("Link");
                }
                capture(&control, &notices, &folder, name);
                control.frontend_back();
                settle(&notices);
                nfc.close_settings(target);
            }
            assert_eq!(answers.lock().unwrap().len(), 4);
            assert!(matches!(
                answers.lock().unwrap()[3],
                AmiiboSettingsAnswer::Failed
            ));
            catalogue.event(Event::Settings(SettingsEvent::Open(None)));
            view("All games");
            control.frontend_confirm();
            for _ in 0..6 {
                control.frontend_down();
            }
            capture(&control, &notices, &folder, "08-settings");
            control.stop();
        },
    )
    .unwrap();
}
