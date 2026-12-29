#[path = "../../jinnxd-vulkan/tests/common/helper_allocations.rs"]
mod helper_allocations;
#[path = "../../jinnxd-vulkan/tests/common/image_startup.rs"]
mod image_fixture;
#[path = "support/presentation_commands.rs"]
mod presentation_commands;
#[path = "support/window.rs"]
mod window;
use jinnxd_host::WindowSurface;
use jinnxd_vulkan::{
    AntiAliasing, Aspect, Capture, Device, Frame, Overlay, OverlayContext, OverlayResources,
    PresentOutcome, PresentationEffectStatus, PresentationSettings, Presenter, ScalingFilter,
    compute::{CompileLimits, ComputeCompiler},
    fault::{ComputeBuildGate, FaultPoint, SubmissionGate, fail_once},
    graphics::*,
};
use std::{
    sync::{Arc, atomic::AtomicUsize},
    time::{Duration, Instant},
};

fn settings(aa: AntiAliasing, scale: ScalingFilter) -> PresentationSettings {
    PresentationSettings {
        anti_aliasing: aa,
        scaling_filter: scale,
        ..Default::default()
    }
}
fn captured(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    processed: bool,
    mut overlay: Option<&mut dyn Overlay>,
) -> Capture {
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        let outcome = if let Some(ref mut overlay) = overlay {
            p.try_present(queue, Some(&mut **overlay), true)
        } else {
            p.try_present(queue, None, true)
        }
        .unwrap();
        if let PresentOutcome::Presented { capture, .. } = outcome
            && (!processed || matches!(p.postprocessing_status(), PresentationEffectStatus::Ready))
        {
            return capture.unwrap();
        }
        assert!(Instant::now() < end, "presentation effects watchdog");
        std::thread::yield_now();
    }
}
fn pixel(capture: &Capture, x: usize, y: usize) -> [u8; 4] {
    capture.rgba[(y * capture.width as usize + x) * 4..][..4]
        .try_into()
        .unwrap()
}
struct LastOverlay;
impl Overlay for LastOverlay {
    fn record(
        &mut self,
        context: OverlayContext<'_>,
    ) -> jinnxd_vulkan::Result<Option<OverlayResources>> {
        context.solid_rect([2, 2, 4, 4], [1., 0., 0., 1.])?;
        Ok(None)
    }
}
fn check(surface: &WindowSurface, unorm: bool) {
    let (device, mut queue) = Device::for_surface(surface.borrow()).unwrap();
    let bytes: Vec<_> = (0..64)
        .flat_map(|y| {
            (0..64).flat_map(move |x| {
                if x < y * 3 / 4 + 5 {
                    [32, 64, 128, 255]
                } else {
                    [180, 96, 48, 255]
                }
            })
        })
        .collect();
    let source = image_fixture::upload(&mut queue, [64, 64], &bytes).unwrap();
    let source_view = source.full_view().unwrap();
    let frame = Frame::new(source_view.clone(), [8, 6, 40, 24], [true, false])
        .unwrap()
        .with_aspect(Aspect::Ratio {
            width: 4,
            height: 3,
        })
        .unwrap();
    let mut p = Presenter::new(
        queue.device(),
        surface.borrow(),
        frame.clone(),
        helper_allocations::images(device.clone()),
        helper_allocations::staging(device.clone()),
    )
    .unwrap();
    fail_once(if unorm {
        FaultPoint::UnormSurface
    } else {
        FaultPoint::SrgbSurface
    });
    p.resize(&mut queue, [64, 64], true).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());

    let baseline = captured(&mut p, &mut queue, false, Some(&mut LastOverlay));
    let capture_gate = SubmissionGate::new(device.clone(), Arc::new(AtomicUsize::new(0))).unwrap();
    capture_gate.arm();
    let capture_release = Release(capture_gate.clone());
    p.request_game_capture();
    assert!(matches!(
        p.try_present(&mut queue, None, false).unwrap(),
        PresentOutcome::Retry
    ));
    drop(capture_release);
    let mut received = None;
    let mut main_flushes = presentation_commands::Counts::default();
    assert!(matches!(
        p.present_with_main(&mut queue, None, false, &mut main_flushes, |capture| {
            received = Some(capture);
            Ok(())
        })
        .unwrap(),
        PresentOutcome::Presented { .. }
    ));
    let received = received.unwrap();
    assert_eq!((received.width, received.height), (40, 24));
    assert_eq!((received.flip_x, received.flip_y), (true, false));
    assert_eq!(received.format, source_view.format());
    let expected: Vec<_> = (6..30)
        .flat_map(|y| bytes[(y * 64 + 8) * 4..(y * 64 + 48) * 4].iter().copied())
        .collect();
    assert_eq!(received.data(), expected);
    assert!(matches!(
        p.present_with_main(&mut queue, None, false, &mut main_flushes, |_| {
            panic!("capture delivered twice")
        })
        .unwrap(),
        PresentOutcome::Presented { .. }
    ));
    // A withdrawn request captures nothing.
    p.request_game_capture();
    p.cancel_game_capture();
    assert!(matches!(
        p.present_with_main(&mut queue, None, false, &mut main_flushes, |_| {
            panic!("withdrawn capture delivered")
        })
        .unwrap(),
        PresentOutcome::Presented { .. }
    ));
    drop(capture_gate);

    // Pending preparation preserves ordinary composition and visible overlay.
    let gate = ComputeBuildGate::arm();
    p.set_postprocessing(
        compiler.clone(),
        settings(AntiAliasing::Fxaa, ScalingFilter::Area),
    )
    .unwrap();
    let fallback = captured(&mut p, &mut queue, false, Some(&mut LastOverlay));
    gate.wait_entered(2);
    assert!(matches!(
        p.postprocessing_status(),
        PresentationEffectStatus::Preparing
    ));
    assert_eq!(fallback.rgba, baseline.rgba);
    assert_eq!(pixel(&fallback, 3, 3), [255, 0, 0, 255]);
    drop(gate);
    let fxaa = captured(&mut p, &mut queue, true, None);
    p.request_game_capture();
    let mut main_flushes = presentation_commands::Counts::default();
    let mut aa_capture = None;
    assert!(matches!(
        p.present_with_main(&mut queue, None, false, &mut main_flushes, |capture| {
            aa_capture = Some(capture);
            Ok(())
        })
        .unwrap(),
        PresentOutcome::Presented { .. }
    ));
    assert_eq!(
        (
            main_flushes.acquired,
            main_flushes.effect_captures,
            main_flushes.submissions
        ),
        (1, 1, 1)
    );
    let aa_capture = aa_capture.unwrap();
    assert_eq!((aa_capture.width, aa_capture.height), (40, 24));
    assert_eq!((aa_capture.flip_x, aa_capture.flip_y), (true, false));

    let scaler_gate = ComputeBuildGate::arm();
    p.set_postprocessing(
        compiler.clone(),
        settings(AntiAliasing::Fxaa, ScalingFilter::Fsr),
    )
    .unwrap();
    p.request_game_capture();
    let mut main_flushes = presentation_commands::Counts::default();
    let mut before_scaling = None;
    assert!(matches!(
        p.present_with_main(&mut queue, None, false, &mut main_flushes, |capture| {
            before_scaling = Some(capture);
            Ok(())
        })
        .unwrap(),
        PresentOutcome::Presented { .. }
    ));
    scaler_gate.wait_entered(1);
    assert!(matches!(
        p.postprocessing_status(),
        PresentationEffectStatus::Preparing
    ));
    assert_eq!(
        (
            main_flushes.acquired,
            main_flushes.effect_captures,
            main_flushes.submissions
        ),
        (1, 1, 1)
    );
    let before_scaling = before_scaling.unwrap();
    assert_eq!(before_scaling.data(), aa_capture.data());
    assert_eq!((before_scaling.width, before_scaling.height), (40, 24));
    drop(scaler_gate);
    captured(&mut p, &mut queue, true, None);

    p.request_game_capture();
    let mut delivered = None;
    let mut main_flushes = presentation_commands::Counts::default();
    assert!(
        p.present_with_main(&mut queue, None, false, &mut main_flushes, |capture| {
            delivered = Some(capture);
            fail_once(FaultPoint::Submit);
            Ok(())
        })
        .is_err()
    );
    assert_eq!(delivered.unwrap().data(), aa_capture.data());
    let mut repeated = false;
    assert!(matches!(
        p.present_with_main(&mut queue, None, false, &mut main_flushes, |_| {
            repeated = true;
            Ok(())
        })
        .unwrap(),
        PresentOutcome::Presented { .. }
    ));
    assert!(!repeated);

    p.set_postprocessing(
        compiler.clone(),
        settings(AntiAliasing::None, ScalingFilter::Nearest),
    )
    .unwrap();
    assert_ne!(
        fxaa.rgba,
        captured_baseline_without_overlay(&mut p, &mut queue, frame.clone())
    );

    // The expected area includes integer letterboxing and scaler endpoint orientation.
    p.set_frame(frame.clone()).unwrap();
    p.set_postprocessing(
        compiler.clone(),
        settings(AntiAliasing::None, ScalingFilter::Area),
    )
    .unwrap();
    let area = captured(&mut p, &mut queue, true, None);
    assert_eq!(pixel(&area, 32, 1), [0, 0, 0, 255]);

    let midtones: Vec<_> = [128, 128, 128, 255]
        .into_iter()
        .cycle()
        .take(64 * 64 * 4)
        .collect();
    let image = image_fixture::upload(&mut queue, [64, 64], &midtones).unwrap();
    p.set_frame(
        Frame::full(image.full_view().unwrap())
            .unwrap()
            .with_aspect(Aspect::Stretch)
            .unwrap(),
    )
    .unwrap();
    p.set_postprocessing(
        compiler.clone(),
        settings(AntiAliasing::None, ScalingFilter::Area),
    )
    .unwrap();
    assert_eq!(
        pixel(
            &captured(&mut p, &mut queue, true, Some(&mut LastOverlay)),
            32,
            32
        ),
        [128, 128, 128, 255]
    );

    for quality in [
        SmaaQuality::Low,
        SmaaQuality::Medium,
        SmaaQuality::High,
        SmaaQuality::Ultra,
    ] {
        p.set_postprocessing(
            compiler.clone(),
            settings(AntiAliasing::Smaa(quality), ScalingFilter::Fsr),
        )
        .unwrap();
        let output = captured(&mut p, &mut queue, true, Some(&mut LastOverlay));
        assert_eq!(pixel(&output, 32, 32), [128, 128, 128, 255]);
        assert_eq!(pixel(&output, 3, 3), [255, 0, 0, 255]);
    }
    p.set_postprocessing(
        compiler.clone(),
        settings(AntiAliasing::None, ScalingFilter::Area),
    )
    .unwrap();

    // An in-flight native composition retains its source and settings across replacement and resize.
    p.drain(&mut queue).unwrap();
    let retained = image_fixture::upload(&mut queue, [64, 64], &midtones).unwrap();
    let weak = Arc::downgrade(&retained);
    p.set_frame(Frame::full(retained.full_view().unwrap()).unwrap())
        .unwrap();
    let replacement = image_fixture::upload(&mut queue, [1, 1], &[0, 0, 255, 255]).unwrap();
    let gate = SubmissionGate::new(device.clone(), Arc::new(AtomicUsize::new(0))).unwrap();
    gate.arm();
    struct Release(Arc<SubmissionGate>);
    impl Drop for Release {
        fn drop(&mut self) {
            self.0.release();
        }
    }
    let release = Release(gate.clone());
    let outcome = p.try_present(&mut queue, None, true).unwrap();
    assert!(matches!(outcome, PresentOutcome::Retry));
    assert!(p.frame_pending());
    p.set_postprocessing(compiler.clone(), PresentationSettings::default())
        .unwrap();

    p.set_frame(Frame::full(replacement.full_view().unwrap()).unwrap())
        .unwrap();
    drop(retained);
    let source_retained = weak.upgrade().is_some();
    drop(release);
    drop(gate);
    assert!(source_retained);
    assert_eq!(
        pixel(&captured(&mut p, &mut queue, false, None), 32, 32),
        [128, 128, 128, 255]
    );
    assert_eq!(
        pixel(&captured(&mut p, &mut queue, false, None), 32, 32),
        [0, 0, 255, 255]
    );
    p.drain(&mut queue).unwrap();
    assert!(weak.upgrade().is_none());

    // Resize must finish the already submitted capture before replacing WSI.
    let gate = SubmissionGate::new(device.clone(), Arc::new(AtomicUsize::new(0))).unwrap();
    let release = Release(gate.clone());
    gate.arm();
    assert!(matches!(
        p.try_present(&mut queue, None, true).unwrap(),
        PresentOutcome::Retry
    ));
    assert!(!p.try_resize(&mut queue, [0, 0], true).unwrap());
    p.set_frame(frame).unwrap();
    drop(release);
    drop(gate);
    assert_eq!(
        pixel(&captured(&mut p, &mut queue, false, None), 32, 32),
        [0, 0, 255, 255]
    );
    let end = Instant::now() + Duration::from_secs(20);
    while !p.try_resize(&mut queue, [0, 0], true).unwrap() {
        assert!(Instant::now() < end, "minimize watchdog");
        std::thread::yield_now();
    }
    assert!(matches!(
        p.try_present(&mut queue, None, true).unwrap(),
        PresentOutcome::Retry
    ));
    assert!(!p.postprocessing_pending());
    p.resize(&mut queue, [64, 64], true).unwrap();
    let restored = captured(&mut p, &mut queue, false, Some(&mut LastOverlay));
    assert_eq!(pixel(&restored, 3, 3), [255, 0, 0, 255]);
    p.set_frame(Frame::full(replacement.full_view().unwrap()).unwrap())
        .unwrap();
    let gate = SubmissionGate::new(device.clone(), Arc::new(AtomicUsize::new(0))).unwrap();
    let release = Release(gate.clone());
    gate.arm();
    let end = Instant::now() + Duration::from_secs(20);
    while !p.frame_pending() {
        p.try_present(&mut queue, None, true).unwrap();
        assert!(Instant::now() < end, "acquired frame watchdog");
    }
    let resize_blocked = !p.try_resize(&mut queue, [0, 0], true).unwrap();
    p.set_frame(Frame::full(source_view).unwrap()).unwrap();
    drop(release);
    let capture = loop {
        if let Some(PresentOutcome::Presented { capture, .. }) =
            p.try_finish_present(&mut queue, None).unwrap()
        {
            break capture.unwrap();
        }
        assert!(Instant::now() < end, "acquired frame watchdog");
        std::thread::yield_now();
    };
    assert!(resize_blocked);
    assert_eq!(pixel(&capture, 32, 32), [0, 0, 255, 255]);
    assert!(p.try_finish_present(&mut queue, None).unwrap().is_none());
    p.set_postprocessing(
        compiler.clone(),
        settings(AntiAliasing::None, ScalingFilter::Nearest),
    )
    .unwrap();
    compiler.close();
    p.drain(&mut queue).unwrap();
    p.request_game_capture();
    fail_once(FaultPoint::RenderWait);
    let mut main_flushes = presentation_commands::Counts::default();
    for _ in 0..2 {
        let error = match p.present_with_main(&mut queue, None, false, &mut main_flushes, |_| {
            panic!("failed readback delivered pixels")
        }) {
            Err(error) => error,
            Ok(_) => panic!("failed readback completed"),
        };
        let mut cause = &error;
        while let jinnxd_vulkan::Error::Shared(shared) = cause {
            cause = shared;
        }
        assert!(matches!(
            cause,
            jinnxd_vulkan::Error::Vulkan(ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY)
        ));
    }
}
fn captured_baseline_without_overlay(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    frame: Frame,
) -> Vec<u8> {
    p.set_frame(frame).unwrap();
    captured(p, queue, false, None).rgba
}
fn check_tiny_geometry(surface: &WindowSurface, extent: [u32; 2]) {
    let (device, mut queue) = Device::for_surface(surface.borrow()).unwrap();
    let bytes: Vec<_> = [255, 0, 0, 255]
        .into_iter()
        .cycle()
        .take(4 * 3 * 4)
        .collect();
    let image = image_fixture::upload(&mut queue, [4, 3], &bytes).unwrap();
    let frame = Frame::full(image.full_view().unwrap()).unwrap();
    let mut presenter = Presenter::new(
        queue.device(),
        surface.borrow(),
        frame,
        helper_allocations::images(device.clone()),
        helper_allocations::staging(device.clone()),
    )
    .unwrap();
    presenter.resize(&mut queue, extent, true).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    // The nominal height is zero for both extents. The 1x1 endpoints cover
    // one pixel; 1x2 has equal endpoints at y=1 and its viewport uses a
    // one-pixel height fallback.
    for aa in [AntiAliasing::None, AntiAliasing::Fxaa] {
        for scale in [ScalingFilter::Nearest, ScalingFilter::Bilinear] {
            presenter
                .set_postprocessing(compiler.clone(), settings(aa, scale))
                .unwrap();
            let capture = captured(&mut presenter, &mut queue, aa != AntiAliasing::None, None);
            assert_eq!([capture.width, capture.height], extent);
            assert_eq!(pixel(&capture, 0, extent[1] as usize - 1), [255, 0, 0, 255]);
            if extent[1] == 2 {
                assert_eq!(pixel(&capture, 0, 0), [0, 0, 0, 255]);
            }
        }
    }
    // Compute scaling keeps the existing nominal-size rejection rather than
    // treating the ordinary viewport fallback as a valid scaler rectangle.
    for scale in [ScalingFilter::Area, ScalingFilter::Fsr] {
        presenter
            .set_postprocessing(compiler.clone(), settings(AntiAliasing::None, scale))
            .unwrap();
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            match presenter.try_present(&mut queue, None, false) {
                Err(jinnxd_vulkan::Error::Unsupported("presentation scaled aspect extent")) => {
                    break;
                }
                result => {
                    result.unwrap();
                    assert!(
                        Instant::now() < end,
                        "tiny scaler guard watchdog: {scale:?}"
                    );
                    std::thread::yield_now();
                }
            }
        }
    }
    compiler.close();
    presenter.drain(&mut queue).unwrap();
}
fn check_odd_geometry(surface: &WindowSurface) {
    let (device, mut queue) = Device::for_surface(surface.borrow()).unwrap();
    let bytes: Vec<_> = (0..400)
        .flat_map(|y| {
            (0..520).flat_map(move |_| {
                if y == 10 {
                    [0, 0, 255, 255]
                } else {
                    [255, 0, 0, 255]
                }
            })
        })
        .collect();
    let image = image_fixture::upload(&mut queue, [520, 400], &bytes).unwrap();
    let view = image.full_view().unwrap();
    let mut presenter = Presenter::new(
        queue.device(),
        surface.borrow(),
        Frame::full(view.clone()).unwrap(),
        helper_allocations::images(device.clone()),
        helper_allocations::staging(device.clone()),
    )
    .unwrap();
    presenter.resize(&mut queue, [65, 65], true).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    // Letterboxing truncates 48.75 to 48, pads by 8, then uses endpoints 8 and 57.
    // At the first covered pixel center, the crop samples row 11, which is red.
    // Both colors have zero green, so green-luma FXAA preserves them.
    for flip_y in [false, true] {
        for aa in [AntiAliasing::None, AntiAliasing::Fxaa] {
            for scale in [ScalingFilter::Nearest, ScalingFilter::Bilinear] {
                presenter
                    .set_frame(
                        Frame::new(view.clone(), [4, 8, 512, 384], [true, flip_y])
                            .unwrap()
                            .with_aspect(Aspect::Ratio {
                                width: 4,
                                height: 3,
                            })
                            .unwrap(),
                    )
                    .unwrap();
                presenter
                    .set_postprocessing(compiler.clone(), settings(aa, scale))
                    .unwrap();
                let capture = captured(&mut presenter, &mut queue, aa != AntiAliasing::None, None);
                assert_eq!([capture.width, capture.height], [65, 65]);
                assert_eq!(
                    pixel(&capture, 32, if flip_y { 56 } else { 8 }),
                    [255, 0, 0, 255],
                    "{aa:?}/{scale:?}, flip_y={flip_y}"
                );
                assert_eq!(pixel(&capture, 32, 7), [0, 0, 0, 255]);
                assert_eq!(pixel(&capture, 32, 57), [0, 0, 0, 255]);
            }
        }
    }
    compiler.close();
    presenter.drain(&mut queue).unwrap();
}
#[test]
#[ignore = "requires native WSI, shader objects and validation layers"]
fn effects_prepare_async_and_preserve_composition_and_captures() {
    for extent in [[1, 1], [1, 2]] {
        let window = window::open(extent);
        let surface = WindowSurface::new(&window, true).unwrap();
        let log = surface.instance().validation_log();
        check_tiny_geometry(&surface, extent);
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
    let odd_window = window::open([65, 65]);
    let odd_surface = WindowSurface::new(&odd_window, true).unwrap();
    let odd_log = odd_surface.instance().validation_log();
    check_odd_geometry(&odd_surface);
    assert!(odd_log.messages().is_empty(), "{:?}", odd_log.messages());
    drop(odd_surface);
    if std::env::var_os("JINNXD_PRESENTATION_GEOMETRY_ONLY").is_some() {
        return;
    }
    let window = window::open([64, 64]);
    let surface = WindowSurface::new(&window, true).unwrap();
    let log = surface.instance().validation_log();
    check(&surface, false);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
    check(&surface, true);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
