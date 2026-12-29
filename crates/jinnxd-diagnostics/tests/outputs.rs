#[path = "../../../tests/support/log_file.rs"]
mod log_file;
use log_file::log_path;
mod support;
use jinnxd_diagnostics::logging::{Level, LogOptions, Logger};
use std::fs;
#[test]
fn guest_sink_preserves_filters_when_writing_lm_packets() {
    use jinnxd_services::system::logging::GuestLog;
    let dir = support::Directory::new();
    let mut observed = Vec::new();
    for case in ["default", "guest_disabled", "empty_levels", "class_filter"] {
        let mut options = LogOptions {
            console: false,
            file_directory: Some(dir.0.join(case)),
            redact_home: None,
            ..Default::default()
        };
        match case {
            "guest_disabled" => options.enabled_levels = [Level::Info].into(),
            "empty_levels" => options.enabled_levels.clear(),
            "class_filter" => options.filtered_classes = ["ServiceFs".into()].into(),
            _ => {}
        }
        let mut logger = Logger::new(options).unwrap();
        let path = log_path(&dir.0.join(case));
        let handle = logger.handle();
        handle.guest_sink()(GuestLog {
            message: "sa61 completed LM packet".into(),
            severity: 1,
            ..Default::default()
        });
        handle.log(Level::Info, "ServiceLm", "Control", "sa61 LM info control");
        handle.log(Level::Info, "ServiceFs", "Control", "sa61 FS info control");
        logger.flush().unwrap();
        logger.shutdown().unwrap();
        let text = fs::read_to_string(path).unwrap();
        assert!(text.ends_with("---- End of Log ----\n"));
        observed.push((
            case,
            text.contains("sa61 completed LM packet"),
            text.contains("|G|") && text.contains("ServiceLm Log: Guest Log:"),
            text.contains("sa61 LM info control"),
            text.contains("sa61 FS info control"),
        ));
    }
    eprintln!(
        "joined file observations (case, LM packet, Guest/class/caller, LM Info, FS Info): {observed:?}"
    );
    assert_eq!(
        observed,
        [
            ("default", true, true, true, true),
            ("guest_disabled", false, false, true, true),
            ("empty_levels", false, false, false, false),
            ("class_filter", false, false, false, true),
        ]
    );
}
#[test]
fn file_log_filters_redacts_flushes_and_closes_with_footer() {
    let dir = support::Directory::new();
    let options = LogOptions {
        console: false,
        file_directory: Some(dir.0.join("logs")),
        redact_home: Some("/example/home".into()),
        filtered_classes: ["ServiceLm".into()].into(),
        enabled_levels: [Level::Guest].into(),
    };
    let mut logger = Logger::new(options).unwrap();
    let handle = logger.handle();
    handle.log(Level::Info, "ServiceLm", "Log", "filtered level");
    handle.log(Level::Notice, "Application", "Log", "filtered class");
    handle.log(
        Level::Guest,
        "ServiceLm",
        "Log",
        "/example/home/game message",
    );
    logger.flush().unwrap();
    let path = log_path(&dir.0.join("logs"));
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains("/example/[redacted]/game message"));
    assert!(!text.contains("filtered"));
    logger.shutdown().unwrap();
    assert!(
        fs::read_to_string(path)
            .unwrap()
            .ends_with("---- End of Log ----\n")
    );
    assert!(handle.flush().is_err());
}
#[test]
fn host_bridge_preserves_filters_and_releases_targets() {
    let dir = support::Directory::new();
    let options = LogOptions {
        console: false,
        file_directory: Some(dir.0.join("logs")),
        enabled_levels: [Level::Stub].into(),
        ..LogOptions::default()
    };
    let mut logger = Logger::new(options).unwrap();
    let guard = logger.install_host_bridge().unwrap();
    // Disabled levels are skipped by `log` before their arguments are evaluated.
    assert_eq!(log::max_level(), log::LevelFilter::Warn);
    let mut evaluated = false;
    log::info!(target: "ServiceAm", "{}", {
        evaluated = true;
        0
    });
    assert!(!evaluated);
    log::warn!(target: "Stub::ServiceAm", "first stub");
    log::warn!(target: "ServiceAm", "warning filtered");
    logger.flush().unwrap();
    let text = fs::read_to_string(log_path(&dir.0.join("logs"))).unwrap();
    assert!(text.contains("|S|") && text.contains("first stub"));
    assert!(!text.contains("warning filtered"));
    drop(guard);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
    log::warn!(target: "Stub::ServiceAm", "detached stub");
    logger.flush().unwrap();
    assert!(
        !fs::read_to_string(log_path(&dir.0.join("logs")))
            .unwrap()
            .contains("detached stub")
    );
    logger.shutdown().unwrap();
    let mut logger = Logger::new(LogOptions {
        console: false,
        file_directory: Some(dir.0.join("next")),
        ..LogOptions::default()
    })
    .unwrap();
    let guard = logger.install_host_bridge().unwrap();
    assert_eq!(log::max_level(), log::LevelFilter::Info);
    log::info!(target: "Application", "next session");
    logger.flush().unwrap();
    assert!(
        fs::read_to_string(log_path(&dir.0.join("next")))
            .unwrap()
            .contains("next session")
    );
    drop(guard);
    logger.shutdown().unwrap();
}

#[test]
fn startup_summary_reports_host_logger_and_data_directory() {
    use jinnxd_diagnostics::startup::{StartupOptions, log_startup};
    let dir = support::Directory::new();
    let data = dir.0.join("effective-data");
    let mut logger = Logger::new(LogOptions {
        console: false,
        file_directory: Some(dir.0.join("logs")),
        enabled_levels: [Level::Guest].into(),
        redact_home: None,
        ..Default::default()
    })
    .unwrap();
    log_startup(
        &logger.handle(),
        StartupOptions {
            application_name: "jinnxd",
            version: "test",
            data_directory: &data,
            custom_data_directory: true,
        },
    );
    logger.flush().unwrap();
    let text = fs::read_to_string(log_path(&dir.0.join("logs"))).unwrap();
    assert!(text.contains("jinnxd Version: test"));
    assert!(text.contains("Operating System:") && text.contains(std::env::consts::ARCH));
    assert!(text.contains("CPU:") && text.contains(" logical"));
    assert!(text.contains("RAM: Total") && text.contains("; Available"));
    assert!(text.contains("Logs Enabled: Guest"));
    assert!(text.contains(&format!("Launch Mode: Custom Path {}", data.display())));
    assert!(text.contains(&format!("Data Directory: {}", data.display())));
    logger.shutdown().unwrap();
}

/// A game's own logging settings take effect on the running logger: new
/// levels at once, the open file kept for an unchanged folder and closed
/// with its footer for another.
#[test]
fn reconfigure_moves_log_file_only_when_folder_changes() {
    let dir = support::Directory::new();
    let first = dir.0.join("logs");
    let options = LogOptions {
        console: false,
        file_directory: Some(first.clone()),
        enabled_levels: [Level::Info].into(),
        redact_home: None,
        ..LogOptions::default()
    };
    let mut logger = Logger::new(options.clone()).unwrap();
    let handle = logger.handle();
    handle.log(Level::Debug, "Application", "Log", "debug before");
    handle
        .reconfigure(LogOptions {
            enabled_levels: [Level::Debug].into(),
            ..options.clone()
        })
        .unwrap();
    handle.log(Level::Debug, "Application", "Log", "debug after");
    handle.log(Level::Info, "Application", "Log", "info after");
    logger.flush().unwrap();
    let text = fs::read_to_string(log_path(&first)).unwrap();
    assert!(!text.contains("debug before") && text.contains("debug after"));
    assert!(!text.contains("info after"));
    assert!(
        !text.contains("---- End of Log ----"),
        "the file stays open"
    );

    let second = dir.0.join("game");
    handle
        .reconfigure(LogOptions {
            file_directory: Some(second.clone()),
            ..options
        })
        .unwrap();
    handle.log(Level::Info, "Application", "Log", "in the game folder");
    logger.shutdown().unwrap();
    let closed = fs::read_to_string(log_path(&first)).unwrap();
    assert!(closed.ends_with("---- End of Log ----\n") && !closed.contains("in the game folder"));
    let moved = fs::read_to_string(log_path(&second)).unwrap();
    assert!(moved.contains("in the game folder") && moved.ends_with("---- End of Log ----\n"));
}
