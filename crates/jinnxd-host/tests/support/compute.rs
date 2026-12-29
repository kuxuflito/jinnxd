#[path = "../../../jinnxd-vulkan/tests/common/helper_allocations.rs"]
mod helper_allocations;
#[path = "../../../jinnxd-vulkan/tests/common/image_startup.rs"]
mod image_fixture;
#[path = "window.rs"]
mod window;
use jinnxd_host::WindowSurface;
use jinnxd_vulkan::{Device, Frame, Presenter};
use std::sync::Arc;

pub fn with_presenter(check: fn(&mut Presenter<'_>, &mut jinnxd_vulkan::Queue, Arc<Device>)) {
    let window = window::open([800, 600]);
    let surface = WindowSurface::new(&window, true).unwrap();
    let log = surface.instance().validation_log();
    let (device, mut queue) = Device::for_surface(surface.borrow()).unwrap();
    let image = image_fixture::upload(&mut queue, [1, 1], &[0, 0, 0, 255]).unwrap();
    let mut presenter = Presenter::new(
        queue.device(),
        surface.borrow(),
        Frame::full(image.full_view().unwrap()).unwrap(),
        helper_allocations::images(device.clone()),
        helper_allocations::staging(device.clone()),
    )
    .unwrap();
    assert!(Arc::ptr_eq(queue.device(), &device));
    check(&mut presenter, &mut queue, device.clone());
    drop(presenter);
    drop(device);
    drop(surface);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
