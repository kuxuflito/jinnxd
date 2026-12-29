use super::event_queue_tests::wait_for_scan;
use super::*;
use jinnxd_diagnostics::logging::{LogOptions, Logger};
use std::fs;

#[test]
fn scan_failures_preserve_targets_without_local_duplicate_logs() {
    let root = std::env::temp_dir().join(format!(
        "scan-failure-context-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is after the epoch")
            .as_nanos()
    ));
    let logs = root.join("logs");
    let mut logger = Logger::new(LogOptions {
        console: false,
        file_directory: Some(logs.clone()),
        redact_home: None,
        ..Default::default()
    })
    .expect("create scan test log");
    let bridge = logger
        .install_host_bridge()
        .expect("install scan log bridge");
    let mut failures = Vec::new();
    for kind in ["metadata", "updates", "DLC"] {
        let data = root.join(kind);
        let folder = data.join("library");
        fs::create_dir_all(&folder).expect("create scan fixtures");
        let title = if kind == "metadata" {
            0
        } else {
            0x0100000012340000
        };
        let blocked = data
            .join("games")
            .join(format!("{title:016x}"))
            .join(match kind {
                "metadata" => "gui/metadata.json",
                "updates" => "updates.json",
                _ => "dlc.json",
            });
        fs::create_dir_all(&blocked).expect("block selection target with a directory");
        let selections = jinnxd_catalog::SelectionStore::new(data.join("games"));
        let reason = if kind == "metadata" {
            fs::write(folder.join("game.nso"), b"catalog metadata fixture").expect("write game");
            fs::read(&blocked)
                .expect_err("metadata target is a directory")
                .to_string()
        } else {
            fs::write(
                folder.join("base.nsp"),
                include_bytes!("../content/fixtures/base.nsp"),
            )
            .expect("write base package");
            fs::write(
                folder.join("bundle.nsp"),
                include_bytes!("../content/fixtures/bundle.nsp"),
            )
            .expect("write update and DLC package");
            match kind {
                "updates" => selections.save_updates(title, &Default::default()),
                _ => selections.save_dlc(title, &[]),
            }
            .expect_err("selection target is a directory")
            .to_string()
        };
        let keys = data.join("prod.keys");
        fs::write(&keys, format!("header_key = {}\n", "41".repeat(32))).expect("write fixture key");
        let mut config = Config::default();
        config.paths.data_directory = Some(data.clone());
        config.paths.keys_file = Some(keys);
        let options = ServiceOptions {
            config,
            config_path: None,
            overrides: vec![],
            directories: vec![folder.clone()],
            controllers: None,
            start: None,
        };
        let store = ConfigStore::new(data.join("settings.json"), data.clone(), vec![]);
        let accounts =
            Arc::new(AccountStore::open(&data.join("system"), None).expect("open accounts"));
        let mut backend = super::super::panels::Backend::new(
            store,
            accounts,
            Arc::new(Resources::default()),
            options,
        )
        .expect("create scan backend");
        let output = Output {
            events: Arc::new(Mutex::new(EventBuffer::default())),
            waker: Arc::new(Mutex::new(None)),
            cancel: Default::default(),
            closed: Default::default(),
        };
        backend
            .initial_refresh(&output)
            .expect("scan reports failure as its terminal event");
        wait_for_scan(&mut backend, &output);
        let events = output.events.lock().expect("scan events");
        let errors = events
            .queued
            .iter()
            .filter_map(|event| match event {
                Event::JobFinished {
                    result: Err(error), ..
                } => Some(error),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(errors.len(), 1, "one UI scan failure for {kind}");
        let error = errors[0];
        assert!(
            error.contains(&reason),
            "source error lost: {kind}: {error}; expected {reason}"
        );
        if kind == "metadata" {
            assert!(
                error.contains(&folder.join("game.nso").display().to_string()),
                "{error}"
            );
        } else {
            assert!(
                error.contains(&blocked.display().to_string()),
                "selection path lost: {error}"
            );
            assert!(
                error.contains(&format!("{title:016x}")) && error.contains(kind),
                "{error}"
            );
        }
        assert!(events.terminal_reservation.is_none());
        assert!(
            !events
                .queued
                .iter()
                .any(|event| matches!(event, Event::Error { .. }))
        );
        failures.push((data, reason));
    }
    logger.flush().expect("flush producer logs");
    drop(bridge);
    logger.shutdown().expect("close producer logs");
    let contents = fs::read_dir(&logs)
        .expect("list producer logs")
        .map(|entry| fs::read_to_string(entry.expect("log entry").path()).expect("read log"))
        .collect::<String>();
    for (path, reason) in failures {
        assert!(
            !contents
                .lines()
                .any(|line| line.contains(&path.display().to_string()) && line.contains(&reason)),
            "scan producer must leave terminal logging to the UI: {contents}"
        );
    }
    fs::remove_dir_all(root).expect("remove scan fixtures");
}
