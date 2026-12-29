use crate::config::Config;
use std::{ffi::OsString, path::PathBuf};

pub(crate) fn options(args: &[OsString], compute: bool) -> Result<jinnxd_host::Options, String> {
    let mut config_path = None;
    let mut width = None;
    let mut height = None;
    let mut fullscreen = None;
    let mut vsync = None;
    let mut options = jinnxd_host::Options {
        compute_probe: compute,
        ..Default::default()
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let flag = arg.to_str().ok_or("option name is not valid UTF-8")?;
        match flag {
            "--config" => {
                if config_path.is_some() {
                    return Err("--config specified more than once".into());
                }
                config_path = Some(PathBuf::from(
                    args.next().ok_or("--config requires a path")?,
                ));
            }
            "--width" | "--height" | "--frames" => {
                let value = args
                    .next()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| format!("{flag} requires an integer"))?
                    .parse::<u32>()
                    .map_err(|_| format!("invalid integer for {flag}"))?;
                match flag {
                    "--width" => width = Some(value),
                    "--height" => height = Some(value),
                    _ => {
                        if !(1..=1_000_000).contains(&value) {
                            return Err("--frames must be between 1 and 1000000".into());
                        }
                        options.frames = Some(value);
                    }
                }
            }
            "--capture" => {
                options.capture = Some(PathBuf::from(
                    args.next().ok_or("--capture requires a path")?,
                ))
            }
            "--renderdoc" => {
                let title = args
                    .next()
                    .and_then(|s| s.to_str())
                    .ok_or("--renderdoc requires a UTF-8 title")?;
                if title.contains('\0') {
                    return Err("RenderDoc capture title contains a NUL byte".into());
                }
                options.renderdoc = Some(title.to_owned());
            }
            "--fullscreen" => fullscreen = Some(jinnxd_host::StartFullscreen::On),
            "--windowed" => fullscreen = Some(jinnxd_host::StartFullscreen::Off),
            "--no-vsync" => vsync = Some(false),
            "--vsync" => vsync = Some(true),
            "--overlay" => options.overlay = true,
            "--validation" => options.validation = true,
            _ => return Err(format!("unknown presentation option: {flag}")),
        }
    }
    let mut config = if let Some(path) = config_path {
        Config::parse(
            &std::fs::read_to_string(&path)
                .map_err(|e| format!("configuration {}: {e}", path.display()))?,
        )?
    } else {
        Config::default()
    };
    if let Some(w) = width {
        config.window.width = w;
    }
    if let Some(h) = height {
        config.window.height = h;
    }
    if let Some(f) = fullscreen {
        config.window.fullscreen = f;
    }
    if let Some(v) = vsync {
        config.presentation.vsync = v;
    }
    config.validate()?;
    options.width = config.window.width;
    options.height = config.window.height;
    options.fullscreen = config.window.fullscreen;
    options.vsync = config.presentation.vsync;
    options.color_space_passthrough = config.presentation.color_space_passthrough;
    options.presentation = config.presentation.native_settings();
    options.allocation = config.allocation.native_settings();
    options.title_directory = config.title_directory;
    if (options.capture.is_some() || options.renderdoc.is_some()) && options.frames.is_none() {
        options.frames = Some(1);
    }
    Ok(options)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }
    #[test]
    fn compute_uses_presentation_options_and_refuses_user_shaders() {
        let probe = options(&args(&["--width", "320", "--frames", "6"]), true).unwrap();
        assert!(probe.compute_probe);
        assert_eq!((probe.width, probe.frames), (320, Some(6)));
        assert!(!options(&[], false).unwrap().compute_probe);
        assert!(options(&args(&["--shader", "untrusted.spv"]), true).is_err());
    }
    #[test]
    fn renderdoc_is_bounded_and_invalid_titles_fail_before_window() {
        let requested = options(&args(&["--renderdoc", "first frame"]), false).unwrap();
        assert_eq!(requested.renderdoc.as_deref(), Some("first frame"));
        assert_eq!(requested.frames, Some(1));
        assert_eq!(
            options(&args(&["--renderdoc", "capture", "--frames", "8"]), false)
                .unwrap()
                .frames,
            Some(8)
        );
        assert!(options(&args(&["--renderdoc"]), false).is_err());
        assert!(options(&args(&["--renderdoc", "bad\0title"]), false).is_err());
    }
    #[test]
    fn effective_file_values_and_file_errors() {
        let path = std::env::temp_dir().join(format!("jinnxd-config-{}.json", std::process::id()));
        std::fs::write(&path, r#"{"version":1,"window":{"width":0}}"#).unwrap();
        let path_arg = path.as_os_str().to_owned();
        let base = vec![OsString::from("--config"), path_arg];
        assert!(options(&base, false).is_err());
        let mut overridden = base.clone();
        overridden.extend(args(&["--width", "320"]));
        assert_eq!(options(&overridden, false).unwrap().width, 320);
        overridden.extend(args(&["--height", "0"]));
        assert!(options(&overridden, false).is_err());
        std::fs::write(&path, "{broken").unwrap();
        assert!(
            options(&base, false)
                .err()
                .unwrap()
                .contains("invalid configuration")
        );
        std::fs::remove_file(&path).unwrap();
        assert!(
            options(&base, false)
                .err()
                .unwrap()
                .contains("configuration")
        );
    }
    #[test]
    fn allocation_settings_and_title_directory_reach_native_session() {
        let path = std::env::temp_dir().join(format!(
            "jinnxd-allocation-config-{}.json",
            std::process::id()
        ));
        std::fs::write(&path, r#"{"version":1,"title_directory":"title-cache","allocation":{"min_block_bytes":65536,"preallocation":true,"spare_blocks":2,"keep_empty_blocks":1,"preallocation_profile":"learned.txt","uma_vram_cap":"off","uma_cap_max_redirect":4096}}"#).unwrap();
        let options = options(
            &[OsString::from("--config"), path.clone().into_os_string()],
            false,
        );
        std::fs::remove_file(path).unwrap();
        let options = options.unwrap();
        assert_eq!(options.title_directory, Some(PathBuf::from("title-cache")));
        assert_eq!(options.allocation.min_block_bytes, 65536);
        assert_eq!(options.allocation.preallocation, Some(true));
        assert_eq!(options.allocation.spare_blocks, 2);
        assert_eq!(options.allocation.keep_empty_blocks, 1);
        assert_eq!(
            options.allocation.preallocation_profile,
            Some(PathBuf::from("learned.txt"))
        );
        assert_eq!(
            options.allocation.uma_vram_cap,
            jinnxd_host::UmaVramCap::Off
        );
        assert_eq!(options.allocation.uma_cap_max_redirect, Some(4096));
        assert_eq!(
            super::options(&[], false).unwrap().allocation.uma_vram_cap,
            jinnxd_host::UmaVramCap::FromReserved
        );
        let zero = Config::parse(r#"{"version":1,"allocation":{"uma_vram_cap":0}}"#).unwrap();
        assert_eq!(
            zero.allocation.native_settings().uma_vram_cap,
            jinnxd_host::UmaVramCap::Bytes(0)
        );
        assert!(
            Config::parse(r#"{"version":1,"allocation":{"uma_vram_cap":"disabled"}}"#).is_err()
        );
    }
    #[test]
    fn file_effect_settings_reach_the_actual_host_options() {
        let path = std::env::temp_dir().join(format!("jinnxd-effects-{}.json", std::process::id()));
        std::fs::write(&path, r#"{"version":1,"presentation":{"anti_aliasing":"smaa_high","scaling_filter":"fsr","scaling_level":42.0}}"#).unwrap();
        let parsed = options(
            &[OsString::from("--config"), path.clone().into_os_string()],
            false,
        );
        std::fs::remove_file(path).unwrap();
        let settings = parsed.unwrap().presentation;
        assert_eq!(
            settings.anti_aliasing,
            jinnxd_host::AntiAliasing::Smaa(jinnxd_host::SmaaQuality::High)
        );
        assert_eq!(settings.scaling_filter, jinnxd_host::ScalingFilter::Fsr);
        assert_eq!(settings.scaling_level, 42.0);
        assert_eq!(
            options(&[], false).unwrap().presentation,
            jinnxd_host::PresentationSettings::default()
        );
    }
    #[test]
    fn file_color_space_request_reaches_native_host_configuration() {
        let path =
            std::env::temp_dir().join(format!("jinnxd-colorspace-{}.json", std::process::id()));
        let file_args = [OsString::from("--config"), path.clone().into_os_string()];
        std::fs::write(
            &path,
            r#"{"version":1,"presentation":{"color_space_passthrough":true,"vsync":false}}"#,
        )
        .unwrap();
        let requested = options(&file_args, false);
        std::fs::write(
            &path,
            r#"{"version":1,"presentation":{"color_space_passthrough":"unsupported"}}"#,
        )
        .unwrap();
        let invalid = options(&file_args, false);
        std::fs::remove_file(path).unwrap();
        let requested = requested.unwrap();
        assert!(requested.color_space_passthrough);
        assert!(!requested.vsync);
        assert!(!options(&[], false).unwrap().color_space_passthrough);
        assert!(invalid.is_err());
    }
    #[test]
    fn overrides_apply_and_invalid_options_fail_before_startup() {
        let c = options(
            &args(&[
                "--width",
                "320",
                "--height",
                "240",
                "--no-vsync",
                "--capture",
                "frame.ppm",
            ]),
            false,
        )
        .unwrap();
        assert_eq!((c.width, c.height, c.frames), (320, 240, Some(1)));
        assert!(!c.vsync);
        for values in [
            &["--width", "0"][..],
            &["--frames", "0"],
            &["--missing"],
            &["--config"],
            &["--width", "abc"],
        ] {
            assert!(options(&args(values), false).is_err());
        }
    }
}
