#[path = "../../../crates/jinnxd-catalog/tests/support/mod.rs"]
mod catalog;
#[path = "../../../crates/jinnxd-runtime/src/test_fixtures.rs"]
mod runtime_fixture;

use crate::frontend_services::{ServiceHost, ServiceOptions};
use jinnxd_host::frontend::services::{Command, Event};
use jinnxd_runtime::{AudioBackend, RuntimeProviders, Session};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[test]
fn startup_selector_survives_real_exefs_fallback() {
    let root = catalog::Temp::new();
    let (path, keys) = write_hybrid(&root.0);
    let requested = catalog::APP + 0x4000;
    let command = crate::cli::launch(&[
        path.clone().into_os_string(),
        "--data-directory".into(),
        root.0.join("data").into_os_string(),
        "--keys".into(),
        keys.into_os_string(),
        "--set".into(),
        "launch.application_id".into(),
        requested.to_string().into(),
    ])
    .unwrap();
    let host = ServiceHost::start(ServiceOptions {
        config: command.config,
        config_path: command.config_path,
        overrides: command.overrides,
        directories: vec![],
        controllers: None,
        start: Some(path),
    })
    .unwrap();
    let port = host.port();
    let until = Instant::now() + Duration::from_secs(3);
    let (entry, selector) = loop {
        match port.poll() {
            Some(Event::Start {
                entry,
                application_id,
            }) => break (entry, application_id),
            Some(Event::StartFailed(message)) => panic!("startup inspection failed: {message}"),
            _ => {}
        }
        assert!(Instant::now() < until, "startup inspection timed out");
        std::thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(entry.application_id, 0, "root ExeFS identity");
    assert_eq!(
        selector, requested,
        "the request owns the original selector"
    );
    let snapshot = host
        .launcher()
        .prepare_start(entry.clone(), selector)
        .unwrap();
    assert_eq!(
        snapshot
            .config
            .launch_request()
            .unwrap()
            .options
            .application_id,
        requested
    );
    let mut options = snapshot.config.runtime_options().unwrap();
    options.audio.backend = AudioBackend::Dummy;
    let mut session = Session::prepare(
        options,
        snapshot.config.launch_request().unwrap(),
        RuntimeProviders {
            keys: Some(catalog::keys()),
            accounts: Some(snapshot.accounts.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        session.launch_content().application_id,
        0,
        "startup must use root ExeFS, not select the first package application"
    );
    session.shutdown().unwrap();
    drop(session);
    drop(snapshot);

    let snapshot = host.launcher().prepare_launch(entry).unwrap();
    assert_eq!(
        snapshot
            .config
            .launch_request()
            .unwrap()
            .options
            .application_id,
        0,
        "a later menu request owns its selected identity"
    );
    let mut options = snapshot.config.runtime_options().unwrap();
    options.audio.backend = AudioBackend::Dummy;
    let mut session = Session::prepare(
        options,
        snapshot.config.launch_request().unwrap(),
        RuntimeProviders {
            keys: Some(catalog::keys()),
            accounts: Some(snapshot.accounts.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        session.launch_content().application_id,
        catalog::APP,
        "the initial selector cannot affect a later menu launch"
    );
    session.shutdown().unwrap();
    drop(session);
    drop(snapshot);
    let indexed = jinnxd_host::ui::Entry {
        application_id: catalog::APP,
        ..entry_for_path(&root.0.join("hybrid.nsp"))
    };
    let automatic = host.launcher().prepare_start(indexed.clone(), 0).unwrap();
    assert_eq!(
        automatic
            .config
            .launch_request()
            .unwrap()
            .options
            .application_id,
        0,
        "Some(0) retains automatic selection"
    );
    drop(automatic);
    let menu = host.launcher().prepare_launch(indexed).unwrap();
    assert_eq!(
        menu.config.launch_request().unwrap().options.application_id,
        catalog::APP
    );
    drop(menu);
    drop(host);
}

/// A start skips the start-up library scan, which would hold the game for
/// as long as the game folders take to read; the scan runs when the
/// frontend asks for it.
#[test]
fn start_comes_before_library_scan() {
    let root = catalog::Temp::new();
    let (path, keys) = write_hybrid(&root.0);
    let command = crate::cli::launch(&[
        path.clone().into_os_string(),
        "--data-directory".into(),
        root.0.join("data").into_os_string(),
        "--keys".into(),
        keys.into_os_string(),
    ])
    .unwrap();
    let host = ServiceHost::start(ServiceOptions {
        config: command.config,
        config_path: command.config_path,
        overrides: command.overrides,
        directories: vec![],
        controllers: None,
        start: Some(path),
    })
    .unwrap();
    let port = host.port();
    let scanned = |event: &Event| matches!(event, Event::LibraryScan(_) | Event::Catalog { .. });
    let until = Instant::now() + Duration::from_secs(3);
    loop {
        match port.poll() {
            Some(Event::Start { .. }) => break,
            Some(event) => assert!(!scanned(&event), "the library scanned before the start"),
            None => std::thread::sleep(Duration::from_millis(5)),
        }
        assert!(Instant::now() < until, "the start timed out");
    }
    std::thread::sleep(Duration::from_millis(100));
    while let Some(event) = port.poll() {
        assert!(!scanned(&event), "the library scanned unasked");
    }
    port.try_send(Command::RefreshLibrary).unwrap();
    let until = Instant::now() + Duration::from_secs(3);
    while !port
        .poll()
        .is_some_and(|event| matches!(event, Event::Catalog { .. }))
    {
        assert!(Instant::now() < until, "the requested scan timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(host);
}

/// Writes a hybrid package at `root`: an application whose root ExeFS holds
/// a program, with the header key to read it. Returns the package and keys.
fn write_hybrid(root: &Path) -> (PathBuf, PathBuf) {
    let path = root.join("hybrid.nsp");
    let keys = root.join("prod.keys");
    let mut files = catalog::application_files(catalog::APP, 0, 1, None);
    files.extend([
        ("main".into(), catalog::runtime_nso(9)),
        ("main.npdm".into(), runtime_fixture::program_npdm(0)),
    ]);
    fs::write(&path, catalog::pfs(&files)).unwrap();
    fs::write(&keys, format!("header_key = {}\n", "41".repeat(32))).unwrap();
    (path, keys)
}

fn entry_for_path(path: &std::path::Path) -> jinnxd_host::ui::Entry {
    jinnxd_host::ui::Entry {
        path: path.to_owned(),
        application_id: 0,
        name: "Hybrid".into(),
        publisher: String::new(),
        display_version: String::new(),
        file_size: fs::metadata(path).unwrap().len(),
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    }
}
