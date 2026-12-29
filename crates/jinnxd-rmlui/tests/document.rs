#![cfg(feature = "native")]

#[cfg(feature = "inspect")]
use jinnxd_rmlui::FocusScroll;
use jinnxd_rmlui::{Frame, Session};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

static SERIAL: Mutex<()> = Mutex::new(());
/// Each test runs in its own process: files are replaced whole, so a process
/// loading one never reads a partial copy. Two tests with different contents
/// need different names, or one loads the other's file.
fn replace(path: &std::path::Path, contents: &[u8]) {
    let partial = path.with_extension(format!("partial-{}", std::process::id()));
    std::fs::write(&partial, contents).unwrap();
    std::fs::rename(partial, path).unwrap();
}
fn assets() -> &'static PathBuf {
    static ASSETS: OnceLock<PathBuf> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/rmlui-test-assets 測試");
        std::fs::create_dir_all(&root).unwrap();
        let packaged = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/rmlui-packaging/assets");
        for name in ["font.ttf", "font-bold.ttf", "emoji.ttf", "cjk.otf", "probe.svg"] {
            replace(&root.join(name), &std::fs::read(packaged.join(name)).unwrap());
        }
        let shipped = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/ui");
        replace(&root.join("cinzel.ttf"), &std::fs::read(shipped.join("cinzel.ttf")).unwrap());
        replace(&root.join("test.rml"), r##"<rml><head><style>
            body { margin: 0; font-family: Noto Sans; font-size: 24px; color: white; }
            div { display: block; }
            #box { width: 80px; height: 60px; background-color: #ff0000; }
            #box.active { background-color: #00ff00; }
            #clip { position: absolute; left: 120px; top: 10px; width: 40px; height: 30px; overflow: hidden; }
            #oversize { width: 90px; height: 80px; background-color: #0000ff; }
            #move { position: absolute; top: 100px; width: 30px; height: 30px; transform: translate(13px, 7px); background-color: #ffff00; }
            #opacity { position: absolute; left: 240px; top: 100px; width: 20px; height: 20px; background-color: red; opacity: 0.5; }
            #icon { position: absolute; left: 200px; top: 20px; width: 32px; height: 32px; }
        </style></head><body><div id="box"/><div id="text">Unicode 日本語</div>
        <div id="clip"><div id="oversize"/></div><div id="move"/><div id="opacity"/>
        <svg id="icon" src="probe.svg" width="32" height="32"/></body></rml>"##.as_bytes());
        replace(&root.join("effects.rml"), r##"<rml><head><style>
            body { margin:0; } div { display: block; width: 40px; height: 40px; background-color: red; filter: invert(1); }
        </style></head><body><div/></body></rml>"##.as_bytes());
        replace(&root.join("composition.rml"), r##"<rml><head><style>
            body { margin:0; font-family:Noto Sans; }
            #backdrop { position:absolute; width:100%; height:100%; backdrop-filter:blur(4dp); }
            #panel { position:absolute; left:20px; top:20px; width:80px; height:50px; transform:translate(3px,2px); overflow:hidden; border-radius:4px; }
            #large { width:160px; height:120px; background-color:red; }
        </style></head><body><div id="backdrop"/><div id="panel"><div id="large"/></div><div id="art"/></body></rml>"##.as_bytes());
        root
    })
}
fn has_color(frame: &Frame, color: [u8; 4]) -> bool {
    frame
        .draws
        .iter()
        .any(|draw| draw.texture.is_none() && draw.mesh.vertices.iter().any(|v| v.color == color))
}

#[test]
fn owned_snapshots_track_document_changes_and_survive_shutdown() {
    let _lock = SERIAL.lock().unwrap();
    let mut session = Session::new(assets(), &["test.rml"]).unwrap();
    let initial = session.render(320, 240, 1., 0.).unwrap();
    assert!(has_color(&initial, [255, 0, 0, 255]));
    assert!(initial.draws.iter().any(|d| d.texture.is_some()));
    assert!(
        initial
            .draws
            .iter()
            .filter(|d| d.texture.is_none())
            .flat_map(|d| &d.mesh.vertices)
            .any(|v| v.color[0] == v.color[3]
                && (127..=128).contains(&v.color[3])
                && v.color[1] == 0
                && v.color[2] == 0)
    );
    assert!(
        initial
            .draws
            .iter()
            .any(|d| d.scissor.is_some_and(|r| r[2] == 40 && r[3] == 30))
    );
    assert!(
        initial
            .draws
            .iter()
            .any(|d| d.transform[12].abs() > 1. && d.transform[13].abs() > 1.)
    );
    for draw in &initial.draws {
        assert!(draw.mesh.indices.len().is_multiple_of(3));
        assert!(
            draw.mesh
                .indices
                .iter()
                .all(|i| (*i as usize) < draw.mesh.vertices.len())
        );
        if let Some(texture) = &draw.texture {
            assert_eq!(
                texture.rgba.len(),
                texture.width as usize * texture.height as usize * 4
            );
            assert!(
                texture
                    .rgba
                    .chunks_exact(4)
                    .all(|p| p[..3].iter().all(|c| *c <= p[3]))
            );
        }
    }
    session.set_class(0, "box", "active", true).unwrap();
    session
        .set_content(0, "text", "Changed Ελληνικά 日本語 😀")
        .unwrap();
    let changed = session.render(640, 480, 1.5, 0.5).unwrap();
    assert!(has_color(&changed, [0, 255, 0, 255]));
    assert!(has_color(&initial, [255, 0, 0, 255]));
    assert!(!has_color(&initial, [0, 255, 0, 255]));
    let stable = session.render(640, 480, 1.5, 0.6).unwrap();
    assert!(
        stable
            .draws
            .iter()
            .any(|a| changed.draws.iter().any(|b| Arc::ptr_eq(&a.mesh, &b.mesh)))
    );
    assert!(
        stable
            .draws
            .iter()
            .filter_map(|a| a.texture.as_ref())
            .any(|a| changed
                .draws
                .iter()
                .filter_map(|b| b.texture.as_ref())
                .any(|b| Arc::ptr_eq(a, b)))
    );
    session.set_class(0, "box", "active", false).unwrap();
    assert!(has_color(
        &session.render(640, 480, 1.5, 0.7).unwrap(),
        [255, 0, 0, 255]
    ));
    drop(session);
    // Move the snapshot to a different thread after all native resources died.
    std::thread::spawn(move || {
        assert!(has_color(&initial, [255, 0, 0, 255]));
        assert!(
            initial
                .draws
                .iter()
                .filter_map(|d| d.texture.as_ref())
                .any(|t| t.rgba.iter().any(|x| *x != 0))
        );
    })
    .join()
    .unwrap();
    drop(changed);
}

#[test]
fn failed_creation_and_drop_release_the_singleton() {
    let _lock = SERIAL.lock().unwrap();
    assert!(
        Session::new(&assets().join("missing"), &["test.rml"])
            .err()
            .unwrap()
            .to_string()
            .contains("asset directory")
    );
    assert!(Session::new(assets(), &["missing.rml"]).is_err());
    let invalid_fonts = assets().join("invalid-fonts");
    std::fs::create_dir_all(&invalid_fonts).unwrap();
    std::fs::write(invalid_fonts.join("font.ttf"), b"invalid font data").unwrap();
    assert!(
        Session::new(&invalid_fonts, &["test.rml"])
            .err()
            .unwrap()
            .to_string()
            .contains("font.ttf")
    );
    assert!(Session::new(assets(), &["../escape.rml"]).is_err());
    for _ in 0..3 {
        let session = Session::new(assets(), &["test.rml"]).unwrap();
        let root = assets().clone();
        std::thread::spawn(move || {
            assert!(
                Session::new(&root, &["test.rml"])
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("active session")
            )
        })
        .join()
        .unwrap();
        drop(session);
    }
}

#[test]
fn invalid_inputs_are_errors_and_do_not_damage_a_live_document() {
    let _lock = SERIAL.lock().unwrap();
    let mut session = Session::new(assets(), &["test.rml"]).unwrap();
    assert!(session.set_content(0, "missing", "x").is_err());
    assert!(session.set_class(0, "missing", "active", true).is_err());
    assert!(session.set_content(0, "text", "x\0y").is_err());
    assert!(session.render(0, 240, 1., 0.).is_err());
    assert!(session.render(320, 240, f32::NAN, 0.).is_err());
    assert!(session.render(320, 240, 1., f64::INFINITY).is_err());
    assert!(!session.render(320, 240, 1., 0.).unwrap().draws.is_empty());
}

#[test]
fn unsupported_effects_fail_and_shutdown_is_safe() {
    let _lock = SERIAL.lock().unwrap();
    let mut session = Session::new(assets(), &["effects.rml"]).unwrap();
    let error = session.render(320, 240, 1., 0.).unwrap_err().to_string();
    assert!(error.contains("unsupported RmlUi rendering"), "{error}");
    assert!(
        session
            .render(320, 240, 1., 1.)
            .unwrap_err()
            .to_string()
            .contains("unusable")
    );
    drop(session);
    assert!(Session::new(assets(), &["test.rml"]).is_ok());
}

#[test]
fn backdrop_layers_clip_geometry_rasters_and_owned_lifetimes() {
    use jinnxd_rmlui::{Command, Filter, Texture};
    let _lock = SERIAL.lock().unwrap();
    let mut session = Session::new(assets(), &["composition.rml"]).unwrap();
    let texture = Texture {
        width: 1,
        height: 1,
        rgba: vec![128, 0, 0, 128],
    };
    session
        .register_texture("catalog/version-one.png", &texture)
        .unwrap();
    assert!(
        session
            .register_texture(
                "catalog/version-one.png",
                &Texture {
                    width: 1,
                    height: 1,
                    rgba: vec![0, 0, 0, 255]
                }
            )
            .is_err()
    );
    session
        .set_content(
            0,
            "art",
            r#"<img src="catalog/version-one.png"/><img src="missing.png"/>"#,
        )
        .unwrap();
    let frame = session.render(320, 240, 1.5, 0.).unwrap();
    assert!(frame.commands.iter().any(|c| matches!(c,Command::Composite {filters,..} if filters.contains(&Filter::Blur {sigma:6.}))));
    assert!(
        frame
            .commands
            .iter()
            .any(|c| matches!(c, Command::Clip { .. }))
    );
    assert!(
        frame
            .draws
            .iter()
            .filter_map(|d| d.texture.as_ref())
            .any(|t| t.width == 1 && t.rgba == [128, 0, 0, 128])
    );
    assert!(
        frame
            .draws
            .iter()
            .filter_map(|d| d.texture.as_ref())
            .any(|t| t.width == 2 && t.height == 2)
    );
    session.set_content(0, "art", "").unwrap();
    session
        .unregister_texture("catalog/version-one.png")
        .unwrap();
    session.unregister_texture("missing.png").unwrap();
    let _next = session.render(640, 480, 2., 1.).unwrap();
    drop(session);
    std::thread::spawn(move || {
        assert!(
            frame
                .commands
                .iter()
                .any(|c| matches!(c, Command::PushLayer { .. }))
        );
        assert!(
            frame
                .draws
                .iter()
                .filter_map(|d| d.texture.as_ref())
                .any(|t| t.rgba == [128, 0, 0, 128])
        );
    })
    .join()
    .unwrap();
}

#[cfg(feature = "inspect")]
#[test]
fn focus_rejects_a_missing_row_and_hidden_documents_do_not_draw() {
    let _lock = SERIAL.lock().unwrap();
    replace(
        &assets().join("list.rml"),
        r##"<rml><head><style>body { margin: 0; } div { display: block; }</style></head>
        <body><div id="list"></div></body></rml>"##
            .as_bytes(),
    );
    replace(
        &assets().join("hidden-cover.rml"),
        r##"<rml><head><style>body { margin: 0; } div { display: block; }
            #covering { width: 10px; height: 10px; background-color: #00ff00; }</style></head>
        <body><div id="covering"></div></body></rml>"##
            .as_bytes(),
    );
    let mut session = Session::new(assets(), &["list.rml", "hidden-cover.rml"]).unwrap();
    let rows: String = (0..10).map(|_| "<div class=\"row\"></div>").collect();
    session.set_content(0, "list", &rows).unwrap();
    assert!(
        session
            .focus(0, "list", "row", Some(10), FocusScroll::Reveal)
            .is_err()
    );
    session
        .focus(0, "list", "row", None, FocusScroll::Reveal)
        .unwrap();
    assert!(session.element_box(0, "list", true).unwrap().is_none());

    assert!(has_color(
        &session.render(320, 240, 1., 0.).unwrap(),
        [0, 255, 0, 255]
    ));
    session.show(1, false).unwrap();
    assert!(!has_color(
        &session.render(320, 240, 1., 0.).unwrap(),
        [0, 255, 0, 255]
    ));
    assert!(session.show(2, true).is_err());
}

/// The leftward shift of the marquee text in `frame`: its draws carry the
/// element's transform.
#[cfg(feature = "inspect")]
fn marquee_shift(frame: &Frame) -> f32 {
    frame
        .draws
        .iter()
        .map(|draw| -draw.transform[12])
        .fold(0., f32::max)
}

#[cfg(feature = "inspect")]
#[test]
fn marquees_hold_ease_and_hold_on_the_render_clock() {
    let _lock = SERIAL.lock().unwrap();
    replace(
        &assets().join("marquee.rml"),
        r##"<rml><head><style>
            body { margin: 0; font-family: Noto Sans; font-size: 20dp; }
            #line { display: flex; width: 100dp; overflow: hidden; white-space: nowrap; }
            .marquee { display: block; flex: 0 0 auto; white-space: nowrap; }
            #measure { display: inline-block; white-space: nowrap; }
        </style></head><body><div id="line"></div><span id="measure"></span></body></rml>"##
            .as_bytes(),
    );
    let mut session = Session::new(assets(), &["marquee.rml"]).unwrap();
    let title = |text: &str| format!("<span id=\"title\" class=\"marquee\">{text}</span>");
    let text = "A long title that is far wider than its line";
    let long = title(text);
    session.set_content(0, "line", &long).unwrap();
    session.set_content(0, "measure", text).unwrap();
    let dp = 2.0;
    let render = |session: &mut Session, at: f64| session.render(4000, 200, dp, at).unwrap();
    render(&mut session, 0.0);
    assert_eq!(
        session.marquee_motion(),
        Some(0.0),
        "a new title is measured next frame"
    );
    // The cycle starts when the title is first measured.
    let start = 0.25;
    render(&mut session, start);
    let width = session
        .element_box(0, "measure", false)
        .unwrap()
        .unwrap()
        .width;
    let overflow = f64::from(width - 100.0 * dp);
    assert!(overflow > 100.0, "{overflow}");
    let hold = 1.5;
    let travel = overflow / (35.0 * f64::from(dp));
    let close = |actual: f32, expected: f64| (f64::from(actual) - expected).abs() < 0.5;
    assert_eq!(session.marquee_motion(), Some(start + hold));
    assert!(close(
        marquee_shift(&render(&mut session, start + 1.0)),
        0.0
    ));
    // Smoothstep: a quarter of the way in time is 15.625 % of the way, half is half.
    for (part, shifted) in [(0.25, 0.15625), (0.5, 0.5)] {
        let frame = render(&mut session, start + hold + part * travel);
        assert!(close(marquee_shift(&frame), shifted * overflow));
        assert_eq!(session.marquee_motion(), Some(start + hold + part * travel));
    }
    let frame = render(&mut session, start + hold + travel + 0.5);
    assert!(close(marquee_shift(&frame), overflow), "the end holds");
    let next = session.marquee_motion().unwrap();
    assert!(
        (next - (start + 2.0 * hold + travel)).abs() < 1e-6,
        "{next}"
    );
    let period = 2.0 * hold + 2.0 * travel;
    let frame = render(&mut session, start + period + 0.5);
    assert!(close(marquee_shift(&frame), 0.0), "the cycle repeats");

    // Rewriting the same title keeps its place; another title starts over.
    let at = start + period + hold + travel / 2.0;
    render(&mut session, at);
    session.set_content(0, "line", &long).unwrap();
    let frame = render(&mut session, at + 0.01);
    assert!(marquee_shift(&frame) > 0.0);
    session
        .set_content(0, "line", &title("Another title far wider than its line"))
        .unwrap();
    let frame = render(&mut session, at + 0.02);
    assert!(close(marquee_shift(&frame), 0.0));
    assert_eq!(session.marquee_motion(), Some(at + 0.02));
    render(&mut session, at + 0.03);
    assert!(session.marquee_motion().is_some());

    // A measured title whose line is no longer displayed asks for no frames.
    session
        .set_property(0, "line", "display", Some("none"))
        .unwrap();
    render(&mut session, at + 0.04);
    render(&mut session, at + 0.05);
    assert_eq!(session.marquee_motion(), None);
    session.set_property(0, "line", "display", None).unwrap();
    render(&mut session, at + 0.06);
    assert_eq!(
        session.marquee_motion(),
        Some(at + 0.06),
        "displayed again, it asks for the frame that measures it"
    );

    // A title that fits never moves and asks for no frames.
    session.set_content(0, "line", &title("Short")).unwrap();
    render(&mut session, at + 1.0);
    render(&mut session, at + 2.0);
    assert_eq!(session.marquee_motion(), None);
    assert!(close(marquee_shift(&render(&mut session, at + 5.0)), 0.0));
}

#[cfg(feature = "inspect")]
#[test]
fn pointer_scroll_keeps_fractional_motion_above_overlay() {
    let _lock = SERIAL.lock().unwrap();
    replace(
        &assets().join("scroll.rml"),
        br#"<rml><head><style>
        body { margin:0; font-family:Noto Sans; }
        #list { width:200px; height:100px; overflow:auto; }
        .row { display:block; height:80px; }
    </style></head><body><div id="list"><div class="row scroll-row">A</div>
        <div class="row scroll-row">B</div><div class="row scroll-row">C</div></div></body></rml>"#,
    );
    replace(
        &assets().join("cover.rml"),
        br#"<rml><head><style>
        body { margin:0; width:300px; height:300px; background-color:black; }
    </style></head><body/></rml>"#,
    );
    let mut session = Session::new(assets(), &["scroll.rml", "cover.rml"]).unwrap();
    session.show(1, false).unwrap();
    session
        .focus(0, "list", "row", Some(0), FocusScroll::Reveal)
        .unwrap();
    session.render(300, 300, 1., 0.).unwrap();
    for _ in 0..4 {
        assert!(session.scroll(0, [50., 50.], [0., 0.25]).unwrap());
    }
    session.render(300, 300, 1., 0.).unwrap();
    assert_eq!(
        session
            .element_box(0, "list", false)
            .unwrap()
            .unwrap()
            .scroll_top,
        1.
    );
    session.scroll(0, [50., 50.], [0., 90.]).unwrap();
    session.render(300, 300, 1., 0.).unwrap();
    let row = session.element_box(0, "list", true).unwrap().unwrap();
    assert!(row.y < -80.);
    session.show(1, true).unwrap();
    assert!(!session.scroll(0, [50., 50.], [0., 20.]).unwrap());
    assert!(!session.scroll(1, [50., 50.], [0., 20.]).unwrap());
    assert_eq!(
        session
            .element_box(0, "list", false)
            .unwrap()
            .unwrap()
            .scroll_top,
        91.
    );
    session.show(1, false).unwrap();
    session
        .focus(0, "list", "row", Some(0), FocusScroll::Reveal)
        .unwrap();
    session.render(300, 300, 1., 0.).unwrap();
    assert_eq!(
        session
            .element_box(0, "list", false)
            .unwrap()
            .unwrap()
            .scroll_top,
        0.
    );
}
