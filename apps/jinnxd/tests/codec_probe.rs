//! Argument/dispatch checks run without FFmpeg, keys, a display, or Vulkan.
//! Successful picture checks belong to the isolated real package smoke.

use std::process::{Command, Output};

fn probe(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_jinnxd"))
        .args(args)
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env("VK_ICD_FILENAMES", "/missing-vulkan-driver.json")
        .output()
        .unwrap()
}

#[test]
fn codec_probe_is_an_explicit_diagnostic_command() {
    // Dispatch must not reinterpret the diagnostic as a guest application path.
    let output = probe(&["--help"]);
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(help.contains("codec-probe"), "{help}");
}

#[test]
fn codec_probe_rejects_launch_options_before_config_or_window() {
    for extra in ["--config", "--keys", "--frames", "unexpected.nro"] {
        let output = probe(&["codec-probe", extra]);
        assert!(!output.status.success(), "accepted extra argument {extra}");
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(
            error.contains("codec-probe accepts no arguments"),
            "{error}"
        );
    }
}
