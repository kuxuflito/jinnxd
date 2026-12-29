//! Opt-in native integration of real file services and the applet presentation mailbox.
use super::*;
use jinnxd_host::{
    frontend::services::*,
    test_support::{self, Notice},
    ui::Library,
};
use jinnxd_services::applet::provider::*;
use std::{path::PathBuf, time::Duration};

fn notice(notices: &std::sync::mpsc::Receiver<Notice>) -> Notice {
    match notices
        .recv_timeout(Duration::from_secs(30))
        .expect("native frontend service watchdog")
    {
        Notice::FrontendError(error) => panic!("frontend: {error}"),
        notice => {
            match &notice {
                Notice::FrontendPhase { phase, .. } => eprintln!("frontend phase {phase}"),
                Notice::ArtworkLoaded(n) => eprintln!("artwork loaded {n}"),
                Notice::FrontendView(title) => eprintln!("frontend view {title}"),
                _ => {}
            }
            notice
        }
    }
}
fn capture(
    control: &test_support::Control,
    notices: &std::sync::mpsc::Receiver<Notice>,
    output: &std::path::Path,
    name: &str,
) {
    // A completed presentation after the view notification publishes its new geometry.
    loop {
        if matches!(notice(notices), Notice::Presented) {
            break;
        }
    }
    let path = output.join(name);
    control.capture_frontend(path.clone());
    loop {
        if let Notice::FrontendCaptured(actual) = notice(notices) {
            assert_eq!(actual, path);
            break;
        }
    }
}
fn view(notices: &std::sync::mpsc::Receiver<Notice>, title: &str) {
    while !matches!(notice(notices), Notice::FrontendView(shown) if shown == title) {}
}
/// The screen once it has taken a press and stopped moving: captures into
/// `name` until one differs from `before` (when given) and the next matches
/// it. Listings, focus moves and fades all end in such a frame, so no step
/// waits on time.
fn settled(
    control: &test_support::Control,
    notices: &std::sync::mpsc::Receiver<Notice>,
    output: &std::path::Path,
    name: &str,
    before: Option<&[u8]>,
) -> Vec<u8> {
    let path = output.join(name);
    let mut last = None;
    for _ in 0..600 {
        control.capture_frontend(path.clone());
        loop {
            if let Notice::FrontendCaptured(actual) = notice(notices) {
                assert_eq!(actual, path);
                break;
            }
        }
        let frame = std::fs::read(&path).unwrap();
        if before.is_none_or(|before| frame != before) && last.as_ref() == Some(&frame) {
            return frame;
        }
        last = Some(frame);
    }
    panic!("{name}: the screen did not settle");
}
/// Presses, then waits for the screen to show it; `frame` becomes the new one.
fn step(
    control: &test_support::Control,
    notices: &std::sync::mpsc::Receiver<Notice>,
    output: &std::path::Path,
    frame: &mut Vec<u8>,
    press: impl FnOnce(),
) {
    press();
    *frame = settled(control, notices, output, "settling.ppm", Some(frame));
}
fn down(control: &test_support::Control, times: usize) {
    for _ in 0..times {
        control.frontend_down();
    }
}
/// Settings by keys: each editor kind is captured, Volume is typed and saved
/// on the way out, and a game's own settings are saved and reset.
fn settings(
    control: &test_support::Control,
    notices: &std::sync::mpsc::Receiver<Notice>,
    port: &Services,
    output: &std::path::Path,
    game: &jinnxd_host::ui::Entry,
) {
    let shot = |title: &str, name: &str| {
        view(notices, title);
        capture(control, notices, output, name);
    };
    let enter = |title: &str| {
        control.frontend_confirm();
        view(notices, title);
    };
    let back = |title: &str| {
        control.frontend_back();
        view(notices, title);
    };
    port.try_send(Command::Open(Screen::Settings { title: None }))
        .unwrap();
    shot("All games", "settings-categories.ppm");
    control.frontend_confirm();
    shot("Graphics", "settings-fields.ppm");
    control.frontend_confirm();
    shot("Game resolution", "settings-choices.ppm");
    back("Graphics");
    back("All games");
    down(control, 1);
    enter("Audio");
    enter("Volume");
    for _ in "100".chars() {
        control.frontend_backspace();
    }
    control.text("35");
    capture(control, notices, output, "settings-number-keyboard.ppm");
    enter("Audio");
    back("All games");
    down(control, 2);
    enter("System");
    down(control, 8);
    control.frontend_confirm();
    shot("Date and time", "settings-clock.ppm");
    back("System");
    down(control, 1);
    enter("Time zone");
    enter("Search time zone");
    control.text("u");
    control.frontend_confirm();
    shot("Time zone", "settings-search.ppm");
    back("System");
    back("All games");
    down(control, 1);
    enter("Diagnostics");
    down(control, 10);
    control.frontend_confirm();
    shot("Log classes", "settings-multiple.ppm");
    back("Diagnostics");
    back("All games");
    down(control, 1);
    enter("Network");
    down(control, 4);
    control.frontend_confirm();
    shot("Private network code", "settings-text-actions.ppm");
    back("Network");
    back("All games");
    control.frontend_back();
    shot("Save changes?", "settings-exit.ppm");
    // From Cancel up to Save, which closes Settings once saved.
    down(control, 1);
    enter("Library");

    // A game's own resolution, saved on the way out, then reset.
    let name = game.name.as_str();
    let open = || {
        port.try_send(Command::Open(Screen::Settings {
            title: Some(game.clone()),
        }))
        .unwrap();
        view(notices, name);
    };
    open();
    enter("Graphics");
    enter("Game resolution");
    down(control, 1);
    enter("Graphics");
    back(name);
    back("Save changes?");
    down(control, 1);
    enter("Library");
    open();
    // Graphics, Audio, CPU, System, Diagnostics, Network, Save, then Reset.
    down(control, 7);
    control.frontend_confirm();
    shot("Reset to Switch defaults?", "settings-reset.ppm");
    control.frontend_up();
    enter(name);
    back("Library");
}
/// The selected game's Saves page from its Details: Import's browser closes
/// on Back, then picks the save-source folder and imports it into a user's
/// save; Back returns to Details, then to the library.
fn saves(
    control: &test_support::Control,
    notices: &std::sync::mpsc::Receiver<Notice>,
    output: &std::path::Path,
) {
    // Back leaves the open services pages for the library.
    control.frontend_back();
    loop {
        if let Notice::FrontendView(shown) = notice(notices) {
            if shown == "Library" {
                break;
            }
            control.frontend_back();
        }
    }
    control.frontend_details();
    view(notices, "Sheet");
    // Play and Favorite share the first line; Saves is on the fifth.
    down(control, 4);
    control.frontend_confirm();
    view(notices, "Saves");
    let mut frame = settled(control, notices, output, "saves-game-empty.ppm", None);
    // Import is the only row of a game without saves.
    step(control, notices, output, &mut frame, || {
        control.frontend_confirm()
    });
    control.frontend_back();
    view(notices, "Saves");
    frame = settled(control, notices, output, "settling.ppm", Some(&frame));
    // The browser starts in the game folder; Parent folder lists the fixture
    // root, whose folders are data, games and save-source after the six
    // fixed rows. save-source lists no file Import takes, so Select this
    // folder follows the fixed rows there.
    step(control, notices, output, &mut frame, || {
        control.frontend_confirm()
    });
    step(control, notices, output, &mut frame, || {
        control.frontend_confirm()
    });
    step(control, notices, output, &mut frame, || down(control, 8));
    step(control, notices, output, &mut frame, || {
        control.frontend_confirm()
    });
    step(control, notices, output, &mut frame, || down(control, 5));
    control.frontend_confirm();
    view(notices, "Saves");
    frame = settled(
        control,
        notices,
        output,
        "saves-import-user.ppm",
        Some(&frame),
    );
    // Focus starts on Cancel; the user above it imports.
    step(control, notices, output, &mut frame, || {
        control.frontend_up();
        control.frontend_confirm();
    });
    control.frontend_back();
    view(notices, "Sheet");
    control.frontend_back();
}
/// The selected homebrew fixture, a game a save can be created for.
const SAVED: u64 = 0x0100_0000_0001_0000;
/// The homebrew fixture that is precompiled.
const PRECOMPILED: u64 = 0x0100_0000_0000_2000;
/// The fixture's CPU part as precompiled, so its job runs the shader part
/// only.
fn precompiled_cpu(data: &std::path::Path) {
    use jinnxd_runtime::prepared_files;
    let cache = data.join(format!("games/{PRECOMPILED:016x}/cache"));
    std::fs::create_dir_all(cache.join("cpu/0")).unwrap();
    std::fs::write(cache.join("cpu/0/0-default.ptc2"), b"").unwrap();
    let record = serde_json::json!({
        "version": 1,
        "cpu": {
            "result": "complete",
            "formatVersion": prepared_files::CPU_CACHE_FORMAT,
            "cpuFeatures": prepared_files::cpu_features(),
            "platform": prepared_files::cpu_platform(),
            "callFlags": true,
            "gameVersion": "",
            "modsFingerprint": "",
        },
    });
    std::fs::write(
        cache.join("prepared.json"),
        serde_json::to_vec(&record).unwrap(),
    )
    .unwrap();
}
/// A precompile job's shader part runs behind the library, its progress and
/// result reach the services, and its guest hands the renderer back: the
/// selected game starts after it. Starts and ends on the library.
fn shader_part(
    control: &test_support::Control,
    notices: &std::sync::mpsc::Receiver<Notice>,
    port: &Services,
) {
    view(notices, "Library");
    port.try_send(Command::Precompile(PrecompileCommand::Prepare {
        title: PRECOMPILED,
        front: false,
        playing: false,
    }))
    .unwrap();
    let (mut attached, mut progress, mut result) = (false, Vec::new(), None);
    loop {
        match notice(notices) {
            Notice::FrontendPhase {
                phase: "attached", ..
            } => attached = true,
            Notice::PreparationProgress(update) => progress.push(update),
            Notice::PreparationFinished(finished) => result = Some(finished),
            Notice::FrontendView(shown) => panic!("the shader part opened {shown}"),
            Notice::FrontendPhase {
                phase: "retired", ..
            } => break,
            _ => {}
        }
    }
    assert!(attached);
    assert!(!progress.is_empty(), "the pass's progress reaches the UI");
    let result = result.expect("the pass's result");
    assert!(result.is_ok(), "{result:?}");
    // Until the services report the job's end, a launch asks whether to stop
    // it; the prompt closes with that report.
    control.frontend_confirm();
    loop {
        match notice(notices) {
            Notice::FrontendPhase {
                phase: "attached", ..
            } => break,
            Notice::FrontendView(shown) if shown == "Library" => control.frontend_confirm(),
            _ => {}
        }
    }
    loop {
        if let Notice::FrontendPhase {
            phase: "retired", ..
        } = notice(notices)
        {
            break;
        }
    }
}
/// The imported save holds `marker` as a file of its own: the pick was
/// save-source itself, not a folder beside or above it.
fn imported(data: &std::path::Path, marker: &str) -> bool {
    let mut pending = vec![data.to_path_buf()];
    while let Some(folder) = pending.pop() {
        for item in std::fs::read_dir(&folder).unwrap() {
            let path = item.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.file_name().is_some_and(|name| name == marker)
                && folder.file_name().is_some_and(|name| name != "save-source")
            {
                return true;
            }
        }
    }
    false
}
#[test]
#[ignore = "requires native WSI, shader objects, UI assets and optional validation layers"]
fn real_services_and_applet_keyboard_render_and_persist() {
    let root = std::env::temp_dir().join(format!("jinnxd-native-services-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let games = root.join("games");
    std::fs::create_dir_all(&games).unwrap();
    // Real catalog inputs exercise valid JPEG artwork and invalid-art fallback.
    for (name, icon) in [
        (
            "Artwork fixture",
            include_bytes!("../../../../crates/jinnxd-rmlui/tests/fixtures/raster-rgb.jpg")
                .as_slice(),
        ),
        ("Invalid artwork", b"invalid JPEG".as_slice()),
    ] {
        let mut bytes = vec![0; 0x3000 + 0x4038 + icon.len()];
        bytes[0x10..0x14].copy_from_slice(b"NRO0");
        for (offset, value) in [
            (0, 0x14000020u32),
            (0x20, 0),
            (0x24, 0x1000),
            (0x28, 0x1000),
            (0x2c, 0x1000),
            (0x30, 0x2000),
            (0x34, 0x1000),
            (0x80, 0xd40000e1),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }

        bytes[0x18..0x1c].copy_from_slice(&0x3000u32.to_le_bytes());
        bytes[0x3000..0x3004].copy_from_slice(b"ASET");
        bytes[0x3008..0x3010].copy_from_slice(&0x4038u64.to_le_bytes());
        bytes[0x3010..0x3018].copy_from_slice(&(icon.len() as u64).to_le_bytes());
        bytes[0x3018..0x3020].copy_from_slice(&0x38u64.to_le_bytes());
        bytes[0x3020..0x3028].copy_from_slice(&0x4000u64.to_le_bytes());
        bytes[0x3038..0x3038 + name.len()].copy_from_slice(name.as_bytes());
        // The save data owner gives a homebrew a title ID: the selected
        // game's saves are created under it, and the other is precompiled.
        let owner: u64 = match name {
            "Artwork fixture" => SAVED,
            _ => PRECOMPILED,
        };
        bytes[0x3038 + 0x3078..0x3038 + 0x3080].copy_from_slice(&owner.to_le_bytes());
        bytes[0x7038..].copy_from_slice(icon);
        std::fs::write(games.join(format!("{name}.nro")), bytes).unwrap();
    }
    // A homebrew file without an asset section shows its file type's cartridge.
    let mut bare = vec![0; 0x40];
    bare[0x18..0x1c].copy_from_slice(&0x40u32.to_le_bytes());
    std::fs::write(games.join("No artwork.nro"), bare).unwrap();
    precompiled_cpu(&root.join("data"));
    let mut config = crate::config::Config {
        game_dirs: vec![games.clone()],
        ..Default::default()
    };
    // A settings file from an earlier start, with the game folder: the
    // first-run setup stays closed.
    std::fs::create_dir_all(root.join("data")).unwrap();
    std::fs::write(
        root.join("data/settings.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    config.paths.data_directory = Some(root.join("data"));
    let options = || crate::frontend_services::ServiceOptions {
        config: config.clone(),
        config_path: None,
        overrides: vec![(
            "paths.data_directory".into(),
            serde_json::json!(root.join("data")),
        )],
        directories: vec![],
        controllers: None,
        start: None,
    };
    let services = crate::frontend_services::ServiceHost::start(options()).unwrap();
    let controllers =
        crate::frontend_services::ControllerService::new(services.config_store()).unwrap();
    services.install_controllers(controllers.port()).unwrap();
    let effective = services.config_store().effective().unwrap();
    let mut logger = Logger::new(effective.logging.clone()).unwrap();
    let mut screenshots = ScreenshotWriter::new(Arc::new(|_, _| {})).unwrap();
    let applets = jinnxd_host::frontend::applets::InteractiveApplets::new();
    let context = Arc::new(FrontendContext {
        launcher: services.launcher(),
        applets: applets.clone(),
        log: logger.handle(),
        screenshots: screenshots.sink(),
        capture_status: Arc::default(),
        capture_path: None,
    });
    let shader_context = context.clone();
    let port = services.port();
    let guest = applets.guest();
    let assets = std::env::var_os("JINNXD_UI_TEST_ASSETS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/ui"));
    let output = std::env::var_os("JINNXD_UI_TEST_OUTPUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/rmlui-services/screens")
        });
    std::fs::create_dir_all(&output).unwrap();
    let save_source = root.join("save-source");
    std::fs::create_dir_all(&save_source).unwrap();
    // A raw save: its one file is the save's after Import.
    let marker = "imported-save.bin";
    std::fs::write(save_source.join(marker), b"save-source").unwrap();
    // The game whose own settings are saved and reset.
    let settings_game = jinnxd_host::ui::Entry {
        path: games.join("Artwork fixture.nro"),
        application_id: SAVED,
        name: "Artwork fixture".into(),
        publisher: String::new(),
        display_version: String::new(),
        file_size: 0,
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    };
    test_support::run_frontend(
        jinnxd_host::Options {
            width: 1280,
            height: 720,
            validation: std::env::var_os("JINNXD_UI_TEST_VALIDATION").is_none_or(|v| v != "0"),
            // Every step ends in a still frame.
            motion_effects: jinnxd_host::ui::MotionEffects::Reduced,
            ..Default::default()
        },
        jinnxd_host::frontend::Frontend {
            starting: false,
            assets,
            library: Library::new(vec![], vec![]),
            input: Default::default(),
            services: Some(port.clone()),
            applets: Some(applets),
            prepare_shaders: Some(Arc::new(move |part| shader_context.shader_job(part))),
            launch: Arc::new(move |entry, application_id| context.job(entry, None, application_id)),
        },
        move |control, notices| {
            let mut library = false;
            let mut artwork = false;
            while !library || !artwork {
                match notice(&notices) {
                    Notice::FrontendPhase {
                        phase: "library", ..
                    } => library = true,
                    // The fixture's artwork, and the cartridges of the file without any and
                    // of the one whose artwork does not decode.
                    Notice::ArtworkLoaded(3) => artwork = true,
                    _ => {}
                }
            }
            capture(&control, &notices, &output, "service-library-artwork.ppm");
            control.focus(true);
            settings(&control, &notices, &port, &output, &settings_game);
            // Folders is on the menu's fourth line, at the right.
            control.frontend_menu();
            view(&notices, "Sheet");
            down(&control, 3);
            control.frontend_right();
            let mut frame = settled(&control, &notices, &output, "settling.ppm", None);
            control.frontend_confirm();
            frame = settled(
                &control,
                &notices,
                &output,
                "service-game-folders.ppm",
                Some(&frame),
            );
            // Add folder starts in the first game folder.
            control.frontend_confirm();
            frame = settled(
                &control,
                &notices,
                &output,
                "service-storage-browser.ppm",
                Some(&frame),
            );
            // Back closes the browser, Game folders, then the menu.
            for _ in 0..3 {
                step(&control, &notices, &output, &mut frame, || {
                    control.frontend_back()
                });
            }
            // Users is under Settings in the menu; Add user follows the
            // default user.
            control.frontend_menu();
            view(&notices, "Sheet");
            control.frontend_down();
            control.frontend_confirm();
            view(&notices, "Users");
            control.frontend_right();
            control.frontend_confirm();
            view(&notices, "Add user");
            control.text("Player 界");
            capture(&control, &notices, &output, "users-name-keyboard.ppm");
            control.frontend_confirm();
            // Without firmware the picker starts on Generated: Use is right of Shuffle.
            view(&notices, "Avatar");
            capture(&control, &notices, &output, "users-avatar-generated.ppm");
            down(&control, 2);
            control.frontend_right();
            control.frontend_confirm();
            view(&notices, "Users");
            control.frontend_confirm();
            view(&notices, "Player 界");
            down(&control, 3);
            control.frontend_confirm();
            view(&notices, "Delete Player 界 and their save data?");
            capture(&control, &notices, &output, "users-delete-confirmation.ppm");
            // Cancel, then back to the Users page, the menu and the library.
            control.frontend_back();
            view(&notices, "Player 界");
            control.frontend_back();
            view(&notices, "Users");
            control.frontend_back();
            view(&notices, "Sheet");
            control.frontend_back();
            view(&notices, "Library");
            guest.provider().text_input(
                TextInputRequest {
                    keyboard_mode: 0,
                    header: "Guest keyboard".into(),
                    subtitle: "Unicode text input".into(),
                    guide: "Enter a name".into(),
                    submit: "Done".into(),
                    initial_text: "Guest 界".into(),
                    min_length: 0,
                    max_length: 30,
                    invalid_chars: 0,
                    password: false,
                    utf8: true,
                    max_encoded_bytes: 120,
                    start_at_beginning: false,
                    numeric_symbols: String::new(),
                    text_box: false,
                    multiline: false,
                    cancel_disabled: false,
                    validation_attempt: 0,
                },
                Reply::new(|answer| {
                    assert_eq!(answer, TextInputAnswer::Accepted("Guest 界".into()))
                }),
            );
            loop {
                if matches!(notice(&notices),Notice::FrontendView(title) if title=="Guest keyboard")
                {
                    break;
                }
            }
            capture(&control, &notices, &output, "applet-text-keyboard.ppm");
            control.frontend_confirm();
            saves(&control, &notices, &output);
            shader_part(&control, &notices, &port);
            control.stop();
        },
    )
    .unwrap();
    drop(services);
    drop(controllers);
    screenshots.shutdown().unwrap();
    logger.shutdown().unwrap();
    // The worker imported the folder the browser picked.
    assert!(
        imported(&root.join("data"), marker),
        "the import was not save-source"
    );
    let reopened = crate::frontend_services::ServiceHost::start(options()).unwrap();
    assert_eq!(
        reopened.config_store().effective().unwrap().audio.volume,
        0.35
    );
    drop(reopened);
    let record: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join(format!("data/games/{PRECOMPILED:016x}/cache/prepared.json")))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(record["shaders"]["result"], "complete");
    assert_ne!(record["shaders"]["driverKey"], "", "the frontend's GPU");
    assert!(
        jinnxd_services::application::AccountStore::open(&root.join("data/system"), None)
            .unwrap()
            .users()
            .iter()
            .any(|u| u.name.as_deref() == Some("Player 界"))
    );
    std::fs::remove_dir_all(root).unwrap();
}
