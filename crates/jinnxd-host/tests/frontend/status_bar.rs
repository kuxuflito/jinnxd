use super::*;

/// A captured PPM's width and its pixels, row by row from the top.
fn pixels(ppm: &[u8]) -> (usize, Vec<[u8; 3]>) {
    let header: Vec<&[u8]> = ppm.splitn(4, |&byte| byte == b'\n').collect();
    let size = std::str::from_utf8(header[1]).unwrap();
    let width = size.split_once(' ').unwrap().0.parse().unwrap();
    let pixels = header[3]
        .chunks_exact(3)
        .map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    (width, pixels)
}

#[test]
#[ignore = "requires native WSI and shader objects"]
fn status_bar_sits_under_the_game_image() {
    let state = Arc::new(State::default());
    let frontend = Frontend {
        starting: false,
        prepare_shaders: None,
        services: None,
        applets: None,
        assets: assets(),
        library: Library::new(vec![entry()], vec![]),
        input: Default::default(),
        launch: Arc::new(move |entry, _| {
            let state = state.clone();
            Box::new(move |_| {
                let mut guest = prepared(entry, state, Arc::new(AtomicBool::new(true)), false);
                guest.presentation = Some(GuestPresentation {
                    postprocessing: Default::default(),
                    vsync: true,
                    color_space_passthrough: false,
                    status_bar: jinnxd_host::frontend::StatusBarChoice {
                        window: true,
                        fullscreen: false,
                    },
                });
                Ok(guest)
            })
        }),
    };
    test_support::run_frontend(
        Options {
            // A height whose bar is no whole number of rows, so the bar and
            // the game's rows must round alike.
            width: 1280,
            height: 708,
            validation: validation(),
            ..Default::default()
        },
        frontend,
        move |control, notices| {
            let next = || {
                notices
                    .recv_timeout(Duration::from_secs(30))
                    .expect("frontend watchdog")
            };
            control.frontend_confirm();
            while !matches!(next(), Notice::FrontendPhase { phase, .. } if phase == "frame") {}
            let path =
                std::env::temp_dir().join(format!("jinnxd-status-bar-{}.ppm", std::process::id()));
            let red = |[r, g, b]: [u8; 3]| r > 200 && g < 60 && b < 60;
            // The still wordmark the game starts under fades out over the
            // first frames; the game's red shows at the top once it has.
            let deadline = Instant::now() + Duration::from_secs(20);
            let (width, image) = loop {
                control.capture_frontend(path.clone());
                while !matches!(next(), Notice::FrontendCaptured(actual) if actual == path) {}
                let (width, image) = pixels(&std::fs::read(&path).unwrap());
                if red(image[width / 2]) {
                    break (width, image);
                }
                assert!(Instant::now() < deadline, "the game never shows");
                std::thread::sleep(Duration::from_millis(250));
            };
            std::fs::remove_file(&path).unwrap();
            control.stop();
            // The 16:9 game fits in the rows above the bar, so it is narrower
            // than the window: black at the sides, red down the middle to the
            // bar, and the bar, neither red nor black, below.
            let rows: Vec<[u8; 3]> = image
                .chunks_exact(width)
                .map(|row| row[width / 2])
                .collect();
            assert!(!red(image[100 * width]), "pillarbox left of the game");
            let game = rows.iter().take_while(|&&pixel| red(pixel)).count();
            let expected = jinnxd_vulkan::game_rows(rows.len() as u32, 24. / 720.);
            assert_eq!(game as u32, expected, "the game's rows above the bar");
            assert!(
                rows[game..]
                    .iter()
                    .all(|&pixel| !red(pixel) && pixel != [0, 0, 0]),
                "the bar's rows: {:?}",
                &rows[game..]
            );
        },
    )
    .unwrap();
}
