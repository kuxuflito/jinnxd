use super::{Entry, Library, Preview};
use crate::input::{Keycode, Scancode};
use crate::{
    Options,
    test_support::{self, Notice},
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

fn preview() -> Preview {
    Preview {
        assets: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/ui"),
        // These entries are explicit test fixtures; production preview entries
        // come only from catalog inspection.
        library: Library::new(
            (0..8)
                .map(|index| Entry {
                    path: format!("fixture-{index}.nro").into(),
                    application_id: index,
                    name: format!("Library fixture {index} 日本語"),
                    publisher: "Test & <metadata>".into(),
                    display_version: "1.0".into(),
                    file_size: 1024,
                    own_update: false,
                    target: jinnxd_content::GuestTarget::Nx1,
                    facts: Default::default(),
                })
                .collect(),
            vec![],
        ),
    }
}

#[test]
#[ignore = "requires native WSI, shader objects and validation layers"]
fn native_preview_routes_input_focus_and_resize() {
    test_support::run(
        Options {
            width: 640,
            height: 360,
            validation: true,
            ui_preview: Some(preview()),
            ..Default::default()
        },
        test_support::Settings::default(),
        |control, notices| {
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(20))
                    .expect("preview watchdog")
            };
            while !matches!(next(), Notice::Presented) {}
            control.focus(true);
            let press = |code, named| {
                control.key_with_layout(code, named, true);
                control.key_with_layout(code, named, false);
            };
            press(Scancode::RIGHT, Keycode::RIGHT);
            while !matches!(next(), Notice::UiSelection(Some(1))) {}
            control.key_with_layout(Scancode::RIGHT, Keycode::RIGHT, true);
            while !matches!(next(), Notice::UiSelection(Some(2))) {}
            control.focus(false);
            control.ping();
            while !matches!(next(), Notice::Pong) {}
            let until = Instant::now() + Duration::from_millis(500);
            while let Some(remaining) = until.checked_duration_since(Instant::now()) {
                match notices.recv_timeout(remaining) {
                    Ok(Notice::UiSelection(selection)) => assert_eq!(selection, Some(2)),
                    Ok(_) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => break,
                    Err(error) => panic!("preview closed after focus loss: {error}"),
                }
            }
            control.focus(true);
            press(Scancode::RIGHT, Keycode::RIGHT);
            while !matches!(next(), Notice::UiSelection(Some(3))) {}
            control.resize([800, 600]);
            while !matches!(next(), Notice::Resized([800, 600])) {}
            while !matches!(next(), Notice::Presented) {}
            press(Scancode::ESCAPE, Keycode::ESCAPE);
            while !matches!(next(), Notice::Teardown) {}
        },
    )
    .unwrap();
}

#[test]
#[ignore = "requires native WSI, shader objects and validation layers"]
fn native_preview_reopens_on_the_retained_window_session() {
    let directory =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/rmlui-integration");
    std::fs::create_dir_all(&directory).unwrap();
    let mut windows = test_support::window_session().unwrap();
    for (index, [width, height]) in [[640, 360], [800, 600]].into_iter().enumerate() {
        let capture = directory.join(format!("reopen-{index}.ppm"));
        windows
            .run(Options {
                width,
                height,
                validation: true,
                renderdoc: Some("Library preview window lifetime regression".into()),
                frames: Some(2),
                capture: Some(capture.clone()),
                ui_preview: Some(preview()),
                ..Default::default()
            })
            .unwrap();
        let bytes = std::fs::read(capture).unwrap();
        let mut lines = bytes.splitn(4, |&byte| byte == b'\n');
        assert_eq!(lines.next(), Some(&b"P6"[..]));
        let dimensions: Vec<u32> = std::str::from_utf8(lines.next().unwrap())
            .unwrap()
            .split_whitespace()
            .map(|value| value.parse().unwrap())
            .collect();
        assert_eq!(dimensions.len(), 2);
        assert!(dimensions.iter().all(|&value| value > 0));
        assert_eq!(lines.next(), Some(&b"255"[..]));
        assert_eq!(
            lines.next().unwrap().len(),
            (dimensions[0] * dimensions[1] * 3) as usize
        );
    }
}
