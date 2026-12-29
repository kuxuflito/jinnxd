#[path = "../../jinnxd-vulkan/tests/common/helper_allocations.rs"]
mod helper_allocations;
#[path = "../../jinnxd-vulkan/tests/common/image_startup.rs"]
mod image_fixture;
#[path = "support/window.rs"]
mod window;
use jinnxd_host::WindowSurface;
use jinnxd_vulkan::PresentOutcome;
use jinnxd_vulkan::{
    AntiAliasing, Capture, Device, Frame, PresentationSettings, Presenter, ScalingFilter,
    compute::{CompileLimits, ComputeCompiler},
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
fn settings(anti_aliasing: AntiAliasing, scaling_filter: ScalingFilter) -> PresentationSettings {
    PresentationSettings {
        anti_aliasing,
        scaling_filter,
        ..Default::default()
    }
}
fn captured(p: &mut Presenter<'_>, queue: &mut jinnxd_vulkan::Queue) -> Capture {
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        let outcome = p.try_present(queue, None, true).unwrap();
        if let PresentOutcome::Presented { capture, .. } = outcome {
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
fn check_default_scaling(surface: &WindowSurface) {
    let (device, mut queue) = Device::for_surface(surface.borrow()).unwrap();
    let source = image_fixture::upload(
        &mut queue,
        [2, 2],
        &[
            255, 0, 0, 255, 0, 0, 255, 255, 255, 0, 0, 255, 0, 0, 255, 255,
        ],
    )
    .unwrap();
    let mut presenter = Presenter::new(
        queue.device(),
        surface.borrow(),
        Frame::full(source.full_view().unwrap()).unwrap(),
        helper_allocations::images(device.clone()),
        helper_allocations::staging(device.clone()),
    )
    .unwrap();
    presenter.resize(&mut queue, [8, 8], true).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    for defaults in [
        PresentationSettings::default(),
        PresentationSettings {
            scaling_filter: ScalingFilter::default(),
            ..Default::default()
        },
    ] {
        presenter
            .set_postprocessing(compiler.clone(), defaults)
            .unwrap();
        let capture = captured(&mut presenter, &mut queue);
        let [red, green, blue, alpha] = pixel(&capture, 3, 3);
        assert!(
            red > 0 && red < 255 && blue > 0 && blue < 255,
            "default scaling pixel: {:?}",
            [red, green, blue, alpha]
        );
        assert_eq!([green, alpha], [0, 255]);
    }
    presenter
        .set_postprocessing(
            compiler.clone(),
            settings(AntiAliasing::None, ScalingFilter::Nearest),
        )
        .unwrap();
    let nearest = captured(&mut presenter, &mut queue);
    assert!(matches!(
        pixel(&nearest, 3, 3),
        [255, 0, 0, 255] | [0, 0, 255, 255]
    ));
    compiler.close();
    presenter.drain(&mut queue).unwrap();
}
#[test]
#[ignore = "requires native WSI, shader objects and validation layers"]
fn default_scaling_blends_and_explicit_nearest_keeps_texels() {
    let window = window::open([8, 8]);
    let surface = WindowSurface::new(&window, true).unwrap();
    let log = surface.instance().validation_log();
    check_default_scaling(&surface);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
