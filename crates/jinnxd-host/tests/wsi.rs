#[path = "support/allocation.rs"]
mod allocation;
#[path = "../../jinnxd-vulkan/tests/common/helper_allocations.rs"]
mod helper_allocations;
#[path = "../../jinnxd-vulkan/tests/common/image_startup.rs"]
mod image_fixture;
#[path = "support/presentation_commands.rs"]
mod presentation_commands;
#[path = "support/window.rs"]
mod window;
#[global_allocator]
static ALLOCATOR: allocation::Allocator = allocation::Allocator;
use jinnxd_host::WindowSurface;
use jinnxd_vulkan::{
    Aspect, Capture, Device, Error, Frame, Overlay, OverlayContext, OverlayResources,
    OverlayRetained, PresentOutcome, Presenter, Result,
    fault::{FaultPoint, SubmissionGate, compositor_shader_creations, fail_once, fail_times},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

struct Lifetime(Arc<AtomicUsize>);
impl OverlayRetained for Lifetime {}
impl Drop for Lifetime {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}
struct TestOverlay {
    resource: Option<OverlayResources>,
    fail: bool,
    calls: usize,
}
impl Overlay for TestOverlay {
    fn record(&mut self, c: OverlayContext<'_>) -> Result<Option<OverlayResources>> {
        self.calls += 1;
        if self.fail {
            return Err(Error::Message("injected overlay recording failure".into()));
        }
        c.solid_rect([16, 16, 32, 32], [0., 1., 0., 0.5])?;
        Ok(self.resource.take())
    }
}
fn capture(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    mut overlay: Option<&mut dyn Overlay>,
) -> Capture {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let result = if let Some(ref mut overlay) = overlay {
            p.present(queue, Some(&mut **overlay), true)
        } else {
            p.present(queue, None, true)
        };
        match result.unwrap() {
            PresentOutcome::Presented { capture, .. } => return capture.unwrap(),
            PresentOutcome::Retry => {
                assert!(Instant::now() < deadline, "acquire/render timeout");
                std::thread::sleep(Duration::from_millis(1));
            }
            PresentOutcome::Recreate => panic!("unexpected out-of-date surface"),
        }
    }
}
fn pixel(c: &Capture, x: usize, y: usize) -> [u8; 4] {
    c.rgba[(y * c.width as usize + x) * 4..(y * c.width as usize + x + 1) * 4]
        .try_into()
        .unwrap()
}

fn present_reaches_wsi_before_render_completion(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    p.drain(queue).unwrap();
    let gate_drops = Arc::new(AtomicUsize::new(0));
    let gate = SubmissionGate::new(device, gate_drops.clone()).unwrap();
    #[derive(Clone)]
    struct Release(Arc<SubmissionGate>, Arc<AtomicBool>);
    impl Drop for Release {
        fn drop(&mut self) {
            if !self.1.swap(true, Ordering::SeqCst) {
                self.0.release();
            }
        }
    }
    let release = Release(gate.clone(), Arc::new(AtomicBool::new(false)));
    let resource_drops = Arc::new(AtomicUsize::new(0));
    let mut overlay = TestOverlay {
        resource: Some(Arc::new(Lifetime(resource_drops.clone()))),
        fail: false,
        calls: 0,
    };
    let observed = Arc::new(AtomicUsize::new(0));
    let checkpoint = observed.clone();
    let held = resource_drops.clone();
    let unblock = release.clone();
    jinnxd_vulkan::fault::before_present_once(move |render_ready| {
        // Release before assertions so even a failing regression can drain.
        drop(unblock);
        assert!(!render_ready, "presentation waited for the render fence");
        assert_eq!(held.load(Ordering::SeqCst), 0);
        checkpoint.fetch_add(1, Ordering::SeqCst);
    });
    gate.arm();
    let deadline = Instant::now() + Duration::from_secs(5);
    let outcome = loop {
        let outcome = p.try_present(queue, Some(&mut overlay), false).unwrap();
        if overlay.calls != 0 {
            break outcome;
        }
        assert!(
            Instant::now() < deadline,
            "presentation acquisition timeout"
        );
        std::thread::yield_now();
    };
    drop(release);
    drop(gate);
    assert!(matches!(
        outcome,
        PresentOutcome::Presented { capture: None, .. }
    ));
    assert_eq!(observed.load(Ordering::SeqCst), 1);
    assert_eq!(overlay.calls, 1);
    assert_eq!(resource_drops.load(Ordering::SeqCst), 0);
    p.drain(queue).unwrap();
    assert_eq!(resource_drops.load(Ordering::SeqCst), 1);
    assert_eq!(gate_drops.load(Ordering::SeqCst), 1);
}

fn window_policy_reconfiguration_preserves_pixels_and_pending_owners(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
    frame: Frame,
) {
    p.set_frame(frame).unwrap();
    let mut overlay = TestOverlay {
        resource: None,
        fail: false,
        calls: 0,
    };
    let expected = capture(p, queue, Some(&mut overlay));
    let generation = p.generation();
    let drops = Arc::new(AtomicUsize::new(0));
    overlay.resource = Some(Arc::new(Lifetime(drops.clone())));
    let gate = SubmissionGate::new(device, Arc::new(AtomicUsize::new(0))).unwrap();
    gate.arm();
    assert!(matches!(
        p.try_present(queue, Some(&mut overlay), true).unwrap(),
        PresentOutcome::Retry
    ));
    p.set_color_space_passthrough(true);
    for _ in 0..8 {
        assert!(matches!(
            p.try_present(queue, None, false).unwrap(),
            PresentOutcome::Retry
        ));
        assert!(!p.try_resize(queue, [64, 64], true).unwrap());
        assert_eq!(p.generation(), generation);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
    }
    gate.release();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match p.try_present(queue, None, false).unwrap() {
            PresentOutcome::Presented { capture, .. } => {
                assert_eq!(capture.unwrap().rgba, expected.rgba);
                break;
            }
            PresentOutcome::Retry => assert!(Instant::now() < deadline),
            PresentOutcome::Recreate => panic!("policy change discarded a retained capture"),
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(matches!(
        p.try_present(queue, None, false).unwrap(),
        PresentOutcome::Recreate
    ));
    while !p.try_resize(queue, [64, 64], true).unwrap() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(p.generation(), generation + 1);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(capture(p, queue, Some(&mut overlay)).rgba, expected.rgba);
    // The source setter marks dirty even when the value is unchanged.
    p.set_color_space_passthrough(true);
    assert!(matches!(
        p.present(queue, None, false).unwrap(),
        PresentOutcome::Recreate
    ));
    p.resize(queue, [64, 64], false).unwrap();
    assert_eq!(capture(p, queue, Some(&mut overlay)).rgba, expected.rgba);
    p.set_color_space_passthrough(false);
    assert!(matches!(
        p.present(queue, None, false).unwrap(),
        PresentOutcome::Recreate
    ));
    p.resize(queue, [64, 64], true).unwrap();
    assert_eq!(capture(p, queue, Some(&mut overlay)).rgba, expected.rgba);
}

#[test]
#[ignore = "requires an X11 display and validation layers"]
fn real_pixels_resource_lifetimes_and_swapchain_failures() {
    let window = window::open([64, 64]);
    let surface = WindowSurface::new(&window, true).unwrap();
    let log = surface.instance().validation_log();
    let (device, mut queue) = Device::for_surface(surface.borrow()).unwrap();
    assert!(image_fixture::upload(&mut queue, [2, 2], &[0; 15]).is_err());
    assert!(image_fixture::upload(&mut queue, [u32::MAX, u32::MAX], &[]).is_err());
    let drops = Arc::new(AtomicUsize::new(0));
    let gate = SubmissionGate::new(device.clone(), drops.clone()).unwrap();
    gate.arm();
    let observed = drops.clone();
    let release = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(observed.load(Ordering::SeqCst), 0);
        gate.release();
    });
    fail_times(FaultPoint::UploadWait, 3);
    let start = Instant::now();
    assert!(image_fixture::upload(&mut queue, [1, 1], &[255; 4]).is_err());
    assert!(start.elapsed() >= Duration::from_millis(80));
    release.join().unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    let image = image_fixture::upload(
        &mut queue,
        [2, 2],
        &[
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ],
    )
    .unwrap();
    assert!(Frame::new(image.full_view().unwrap(), [1, 0, 2, 2], [false, false]).is_err());
    let identity = ash::vk::ComponentMapping::default()
        .r(ash::vk::ComponentSwizzle::R)
        .g(ash::vk::ComponentSwizzle::G)
        .b(ash::vk::ComponentSwizzle::B)
        .a(ash::vk::ComponentSwizzle::A);
    let view_info = jinnxd_vulkan::graphics::ViewInfo {
        kind: ash::vk::ImageViewType::TYPE_2D,
        aspect: ash::vk::ImageAspectFlags::COLOR,
        mips: 0..1,
        layers: 0..1,
        components: identity,
    };
    let mut swizzled_info = view_info.clone();
    swizzled_info.components = identity
        .r(ash::vk::ComponentSwizzle::B)
        .b(ash::vk::ComponentSwizzle::R);
    assert!(Frame::full(image.view(swizzled_info).unwrap()).is_err());
    let weak = Arc::downgrade(&image);
    let creations_before_startup = compositor_shader_creations();
    let mut p = Presenter::new(
        queue.device(),
        surface.borrow(),
        Frame::full(image.view(view_info).unwrap()).unwrap(),
        helper_allocations::images(device.clone()),
        helper_allocations::staging(device.clone()),
    )
    .unwrap();
    let startup_creations = compositor_shader_creations();
    assert!(
        startup_creations > creations_before_startup,
        "startup must prewarm the compositor shader objects"
    );

    p.resize(&mut queue, [64, 64], true).unwrap();
    let mut flushes = presentation_commands::Counts::default();
    fail_once(FaultPoint::AcquireTimeout);
    assert!(matches!(
        p.present_with_main(&mut queue, None, false, &mut flushes, |_| Ok(()))
            .unwrap(),
        PresentOutcome::Retry
    ));
    assert_eq!(
        (
            flushes.acquired,
            flushes.effect_captures,
            flushes.submissions
        ),
        (0, 0, 0)
    );
    fail_once(FaultPoint::AcquireOutOfDate);
    assert!(matches!(
        p.present_with_main(&mut queue, None, false, &mut flushes, |_| Ok(()))
            .unwrap(),
        PresentOutcome::Recreate
    ));
    assert_eq!(
        (
            flushes.acquired,
            flushes.effect_captures,
            flushes.submissions
        ),
        (0, 0, 0)
    );
    p.resize(&mut queue, [64, 64], true).unwrap();
    assert!(matches!(
        p.present_with_main(&mut queue, None, false, &mut flushes, |_| Ok(()))
            .unwrap(),
        PresentOutcome::Presented { .. }
    ));
    assert_eq!(
        (
            flushes.acquired,
            flushes.effect_captures,
            flushes.submissions
        ),
        (1, 0, 1)
    );
    fail_once(FaultPoint::Submit);
    assert!(
        p.present_with_main(&mut queue, None, false, &mut flushes, |_| Ok(()))
            .is_err()
    );
    assert_eq!(
        (
            flushes.acquired,
            flushes.effect_captures,
            flushes.submissions
        ),
        (2, 0, 2)
    );
    let full = capture(&mut p, &mut queue, None);
    assert_eq!(pixel(&full, 8, 8), [255, 0, 0, 255]);
    assert_eq!(pixel(&full, 56, 56), [255, 255, 255, 255]);
    present_reaches_wsi_before_render_completion(&mut p, &mut queue, device.clone());
    window_policy_reconfiguration_preserves_pixels_and_pending_owners(
        &mut p,
        &mut queue,
        device.clone(),
        Frame::full(image.full_view().unwrap()).unwrap(),
    );
    p.set_frame(Frame::full(image.full_view().unwrap()).unwrap())
        .unwrap();
    p.set_frame(Frame::new(image.full_view().unwrap(), [0, 0, 1, 2], [false, true]).unwrap())
        .unwrap();
    let cropped = capture(&mut p, &mut queue, None);
    assert_eq!(pixel(&cropped, 0, 32), [0, 0, 0, 255]);
    assert_eq!(pixel(&cropped, 24, 8), [0, 0, 255, 255]);
    assert_eq!(pixel(&cropped, 24, 56), [255, 0, 0, 255]);
    assert!(
        Frame::full(image.full_view().unwrap())
            .unwrap()
            .with_aspect(Aspect::Ratio {
                width: 0,
                height: 1
            })
            .is_err()
    );
    let cropped_frame =
        Frame::new(image.full_view().unwrap(), [0, 0, 1, 2], [false, false]).unwrap();
    p.set_frame(
        cropped_frame
            .clone()
            .with_aspect(Aspect::Ratio {
                width: 2,
                height: 1,
            })
            .unwrap(),
    )
    .unwrap();
    let wide = capture(&mut p, &mut queue, None);
    assert_eq!(pixel(&wide, 8, 8), [0, 0, 0, 255]);
    assert_eq!(pixel(&wide, 8, 24), [255, 0, 0, 255]);
    assert_eq!(pixel(&wide, 56, 40), [0, 0, 255, 255]);
    p.set_frame(cropped_frame.with_aspect(Aspect::Stretch).unwrap())
        .unwrap();
    let stretched = capture(&mut p, &mut queue, None);
    assert_eq!(pixel(&stretched, 0, 0), [255, 0, 0, 255]);
    assert_eq!(pixel(&stretched, 63, 63), [0, 0, 255, 255]);
    p.set_frame(Frame::new(image.full_view().unwrap(), [0, 0, 2, 2], [true, false]).unwrap())
        .unwrap();
    assert_eq!(
        pixel(&capture(&mut p, &mut queue, None), 8, 8),
        [0, 255, 0, 255]
    );
    p.set_frame(Frame::full(image.full_view().unwrap()).unwrap())
        .unwrap();
    let (other_device, mut other_queue) = Device::for_surface(surface.borrow()).unwrap();
    let other_image = image_fixture::upload(&mut other_queue, [1, 1], &[0, 0, 0, 255]).unwrap();
    assert!(
        p.set_frame(Frame::full(other_image.full_view().unwrap()).unwrap())
            .is_err()
    );
    drop(other_queue);
    drop(other_device);
    drop(image);
    fail_once(FaultPoint::UnormSurface);
    p.resize(&mut queue, [64, 64], true).unwrap();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut overlay = TestOverlay {
        resource: Some(Arc::new(Lifetime(drops.clone()))),
        fail: false,
        calls: 0,
    };
    let gray_range = 127..=129;
    let composed = capture(&mut p, &mut queue, Some(&mut overlay));
    let mixed = pixel(&composed, 24, 24);
    assert!(
        gray_range.contains(&mixed[0]) && gray_range.contains(&mixed[1]) && mixed[2] == 0,
        "{mixed:?}"
    );
    assert_eq!(overlay.calls, 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    p.drain(&mut queue).unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    for _ in 0..8 {
        p.drain(&mut queue).unwrap();
        let (outcome, allocations) = allocation::count(|| p.present(&mut queue, None, false));
        assert!(matches!(outcome.unwrap(), PresentOutcome::Presented { .. }));
        assert_eq!(
            allocations, 0,
            "steady presentation allocated on the recording thread"
        );
    }
    let restored = capture(&mut p, &mut queue, None);
    assert_eq!(pixel(&restored, 24, 24), [255, 0, 0, 255]);
    overlay.fail = true;
    assert!(p.present(&mut queue, Some(&mut overlay), false).is_err());
    assert_eq!(
        pixel(&capture(&mut p, &mut queue, None), 8, 8),
        [255, 0, 0, 255]
    );
    // Cleanup's empty submission has consumed acquire, but its wait can
    // fail too. A retry must not enqueue a second wait on that semaphore.
    fail_times(FaultPoint::RenderWait, 2);
    assert!(p.present(&mut queue, Some(&mut overlay), false).is_err());
    assert!(p.drain(&mut queue).is_err());
    p.drain(&mut queue).unwrap();
    overlay.fail = false;
    // Fail after submission, then again while abandoning it. The second
    // cleanup must wait the same submission, never consume acquire twice.
    fail_once(FaultPoint::Present);
    fail_times(FaultPoint::RenderWait, 2);
    assert!(p.present(&mut queue, None, false).is_err());
    assert!(p.drain(&mut queue).is_err());
    p.drain(&mut queue).unwrap();
    for fault in [FaultPoint::RenderWait, FaultPoint::PresentWait] {
        let drops = Arc::new(AtomicUsize::new(0));
        let gate = SubmissionGate::new(device.clone(), drops.clone()).unwrap();
        if matches!(fault, FaultPoint::RenderWait) {
            gate.arm();
        }
        let resource_drops = Arc::new(AtomicUsize::new(0));
        let mut held = TestOverlay {
            resource: Some(Arc::new(Lifetime(resource_drops.clone()))),
            fail: false,
            calls: 0,
        };
        // queue_present may wait for rendering internally, so release from
        // another thread while asserting the overlay owner remains alive.
        let observed = resource_drops.clone();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            if matches!(fault, FaultPoint::RenderWait) {
                assert_eq!(observed.load(Ordering::SeqCst), 0);
            }
            gate.release();
        });
        if matches!(fault, FaultPoint::RenderWait) {
            fail_once(FaultPoint::Present);
            fail_times(fault, 3);
            assert!(p.present(&mut queue, Some(&mut held), false).is_err());
        } else {
            assert!(matches!(
                p.present(&mut queue, Some(&mut held), false).unwrap(),
                PresentOutcome::Presented { .. }
            ));
            fail_times(fault, 2);
        }
        assert!(p.drain(&mut queue).is_err());
        assert!(p.drain(&mut queue).is_err());
        p.drain(&mut queue).unwrap();
        release.join().unwrap();
        assert_eq!(resource_drops.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
    // Readback waits after a successful enqueue must retain the capture
    // buffer and submitted frame when the wait itself returns an error.
    p.drain(&mut queue).unwrap();
    fail_once(FaultPoint::RenderWait);
    assert!(p.present(&mut queue, None, true).is_err());
    p.drain(&mut queue).unwrap();
    for fault in [FaultPoint::Submit, FaultPoint::Present] {
        p.drain(&mut queue).unwrap();
        fail_once(fault);
        assert!(p.present(&mut queue, None, false).is_err());
        assert_eq!(
            pixel(&capture(&mut p, &mut queue, None), 8, 8),
            [255, 0, 0, 255]
        );
    }
    p.drain(&mut queue).unwrap();
    fail_once(FaultPoint::AcquireTimeout);
    assert!(matches!(
        p.present(&mut queue, None, false).unwrap(),
        PresentOutcome::Retry
    ));
    fail_once(FaultPoint::AcquireOutOfDate);
    assert!(matches!(
        p.present(&mut queue, None, false).unwrap(),
        PresentOutcome::Recreate
    ));
    for fault in [FaultPoint::PresentOutOfDate, FaultPoint::PresentSurfaceLost] {
        p.drain(&mut queue).unwrap();
        fail_once(fault);
        let result = p.present(&mut queue, None, false);
        if matches!(fault, FaultPoint::PresentOutOfDate) {
            assert!(matches!(result.unwrap(), PresentOutcome::Recreate));
        } else {
            assert!(result.is_err());
        }
        fail_once(FaultPoint::PresentWait);
        assert!(p.drain(&mut queue).is_err());
        p.drain(&mut queue).unwrap();
        p.resize(&mut queue, [64, 64], true).unwrap();
    }
    for fault in [FaultPoint::Swapchain, FaultPoint::ImageView] {
        fail_once(fault);
        assert!(p.resize(&mut queue, [64, 64], true).is_err());
        assert!(p.extent().is_none());
        p.resize(&mut queue, [64, 64], true).unwrap();
        let _ = capture(&mut p, &mut queue, None);
    }
    for _ in 0..4 {
        p.resize(&mut queue, [0, 0], true).unwrap();
        assert!(matches!(
            p.present(&mut queue, None, false).unwrap(),
            PresentOutcome::Retry
        ));
        assert!(weak.upgrade().is_some());
        p.resize(&mut queue, [64, 64], true).unwrap();
        let _ = capture(&mut p, &mut queue, None);
    }
    assert_eq!(
        compositor_shader_creations(),
        startup_creations,
        "resize, minimized redraw and failed/out-of-date recreation must reuse startup shaders"
    );
    fail_once(FaultPoint::UnormSurface);
    p.resize(&mut queue, [64, 64], true).unwrap();
    let composed = capture(&mut p, &mut queue, Some(&mut overlay));
    let mixed = pixel(&composed, 24, 24);
    assert!(
        gray_range.contains(&mixed[0]) && gray_range.contains(&mixed[1]) && mixed[2] == 0,
        "{mixed:?}"
    );
    assert_eq!(
        compositor_shader_creations(),
        startup_creations,
        "presenting the retained frame and overlay must not create shaders"
    );
    let gray = image_fixture::upload(&mut queue, [1, 1], &[128, 128, 128, 255]).unwrap();
    p.set_frame(Frame::full(gray.full_view().unwrap()).unwrap())
        .unwrap();
    let gray = capture(&mut p, &mut queue, None);
    let value = pixel(&gray, 32, 32);
    assert!(
        value[..3]
            .iter()
            .all(|channel| gray_range.contains(channel)),
        "{value:?}"
    );
    p.drain(&mut queue).unwrap();
    assert!(weak.upgrade().is_none());
    drop(p);
    for fault in [FaultPoint::RenderWait, FaultPoint::PresentWait] {
        let (d, mut q) = Device::for_surface(surface.borrow()).unwrap();
        let image = image_fixture::upload(&mut q, [1, 1], &[255; 4]).unwrap();
        let weak = Arc::downgrade(&image);
        let mut owner = Presenter::new(
            q.device(),
            surface.borrow(),
            Frame::full(image.full_view().unwrap()).unwrap(),
            helper_allocations::images(d.clone()),
            helper_allocations::staging(d.clone()),
        )
        .unwrap();
        drop(image);
        owner.resize(&mut q, [64, 64], true).unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        let mut overlay = TestOverlay {
            resource: Some(Arc::new(Lifetime(drops.clone()))),
            fail: false,
            calls: 0,
        };
        let gate_drops = Arc::new(AtomicUsize::new(0));
        let release = if matches!(fault, FaultPoint::RenderWait) {
            let gate = SubmissionGate::new(d.clone(), gate_drops.clone()).unwrap();
            gate.arm();
            fail_once(FaultPoint::Present);
            let drops = drops.clone();
            let weak = weak.clone();
            Some(std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(100));
                assert_eq!(drops.load(Ordering::SeqCst), 0);
                assert!(weak.upgrade().is_some());
                gate.release();
            }))
        } else {
            None
        };
        fail_times(fault, 3);
        let result = owner.present(&mut q, Some(&mut overlay), false);
        if matches!(fault, FaultPoint::PresentWait) {
            assert!(result.is_ok());
        } else {
            assert!(result.is_err());
        }
        drop(owner);
        if let Some(release) = release {
            release.join().unwrap();
            assert_eq!(gate_drops.load(Ordering::SeqCst), 1);
        }
        drop(overlay);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(weak.upgrade().is_none());
    }
    drop(device);
    drop(surface);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
