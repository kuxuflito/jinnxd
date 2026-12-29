use std::process::Command;

#[test]
fn save_cli_shares_data_directory_with_a_running_title() {
    use jinnxd_filesystem::{EmulatedStorage, ExtraData, SaveAccess, SaveAttribute};

    let data = tempfile::tempdir().unwrap();
    let (_, saves) = jinnxd_services::filesystem::open_save_repository(
        EmulatedStorage::new(data.path()).unwrap(),
    )
    .unwrap();
    let running = 0x0100000000010000;
    let idle = 0x0100000000020000;
    let device = |title| SaveAttribute::new(title, [0; 2], 0, 3, 0, 0);
    let running_id = saves
        .create(1, device(running), ExtraData::default())
        .unwrap();
    let idle_id = saves.create(1, device(idle), ExtraData::default()).unwrap();
    let temporary = saves
        .create(
            3,
            SaveAttribute::new(running, [0; 2], 0, 4, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    let temp_path = saves
        .save_root(3)
        .unwrap()
        .join(format!("{temporary:016x}"));
    let _running = SaveAccess::acquire(data.path(), running).unwrap();
    let save = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_jinnxd"))
            .arg("save")
            .args(args)
            .arg("--data-directory")
            .arg(data.path())
            .output()
            .unwrap()
    };

    let listed = save(&["list", "1"]);
    assert!(listed.status.success());
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&listed.stdout).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(
        !save(&["delete", "1", &format!("{running_id:016x}")])
            .status
            .success()
    );
    assert!(
        save(&["delete", "1", &format!("{idle_id:016x}")])
            .status
            .success()
    );
    let remaining = saves.list(1).unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].1.save_id(), running_id);
    assert!(temp_path.is_dir());
}

#[test]
fn identifies_development_build() {
    let output = Command::new(env!("CARGO_BIN_EXE_jinnxd"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.starts_with("jinnxd "));
    assert!(stdout.contains("development build"));
}

#[test]
fn missing_application_fails_before_native_window_creation() {
    let output = Command::new(env!("CARGO_BIN_EXE_jinnxd"))
        .arg("example.nro")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("application path does not exist")
    );
}

#[test]
fn malformed_application_reaches_content_loader_without_display() {
    let directory = std::env::temp_dir().join(format!("jinnxd-cli-content-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let application = directory.join("invalid.nro");
    std::fs::write(&application, [0u8; 128]).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_jinnxd"))
        .arg("launch")
        .arg(&application)
        .arg("--data-directory")
        .arg(directory.join("data"))
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env("VK_ICD_FILENAMES", "/missing-vulkan-driver.json")
        .output()
        .unwrap();
    std::fs::remove_dir_all(directory).unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("magic"), "{error}");
    assert!(!error.contains("event loop"), "{error}");
}

#[test]
fn help_does_not_require_display_or_vulkan() {
    let output = Command::new(env!("CARGO_BIN_EXE_jinnxd"))
        .arg("--help")
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env("VK_ICD_FILENAMES", "/missing-vulkan-driver.json")
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("presentation-probe")
    );
}

#[test]
fn preview_help_needs_no_display() {
    let output = Command::new(env!("CARGO_BIN_EXE_jinnxd"))
        .args(["ui-preview", "--help"])
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(help.contains("--assets PATH"));
    assert!(help.contains("Arrow keys"));
}

#[test]
fn preview_rejects_invalid_arguments_before_creating_a_window() {
    for arguments in [
        &["--width", "0"][..],
        &["--frames", "-1"],
        &["--assets"],
        &["--unknown"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_jinnxd"))
            .arg("ui-preview")
            .args(arguments)
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .output()
            .unwrap();
        assert!(!output.status.success());
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(error.contains(arguments[0]), "{error}");
        assert!(!error.contains("event loop"), "{error}");
    }
}

#[test]
fn preview_reports_missing_assets_before_creating_a_window() {
    let absent =
        std::env::temp_dir().join(format!("jinnxd-absent-ui-assets-{}", std::process::id()));
    let output = Command::new(env!("CARGO_BIN_EXE_jinnxd"))
        .args(["ui-preview", "--assets"])
        .arg(absent)
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("UI asset missing"), "{error}");
    assert!(error.contains("--assets PATH"), "{error}");
    assert!(!error.contains("event loop"), "{error}");
}

#[test]
fn invalid_configuration_fails_before_window_creation() {
    let path = std::env::temp_dir().join(format!("jinnxd-host-config-{}.json", std::process::id()));
    std::fs::write(&path, r#"{"version":1,"window":{"width":0}}"#).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_jinnxd"))
        .args(["presentation-probe", "--config"])
        .arg(&path)
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("dimensions")
    );
}

#[test]
fn ui_help_needs_no_display() {
    let output = Command::new(env!("CARGO_BIN_EXE_jinnxd"))
        .args(["ui", "--help"])
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(help.contains("--config"));
    assert!(help.contains("Resume / Library / Stop"));
}

#[test]
fn no_arguments_opens_the_frontend_before_window_creation() {
    let directory = std::env::temp_dir().join(format!("jinnxd-default-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let executable = directory.join(if cfg!(windows) {
        "jinnxd.exe"
    } else {
        "jinnxd"
    });
    std::fs::copy(env!("CARGO_BIN_EXE_jinnxd"), &executable).unwrap();
    let output = Command::new(executable)
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8(output.stderr).unwrap();
    std::fs::remove_dir_all(directory).unwrap();
    // Test executables have no installed assets: UI dispatch fails before WSI.
    assert!(error.contains("UI asset missing"), "{error}");
    assert!(!error.contains("event loop"), "{error}");
}
