//! A native test window. Linux uses X11, the backend the presentation checks
//! run under Xvfb.

/// Opens a shown Vulkan window of `size` pixels on the calling thread.
///
/// The window is borderless: a window manager can raise a decorated window to
/// a minimum size (KWin makes it at least 28 pixels tall), and the checks
/// depend on the swapchain having exactly the requested extent.
pub fn open(size: [u32; 2]) -> sdl3::video::Window {
    #[cfg(target_os = "linux")]
    sdl3::hint::set_with_priority("SDL_VIDEO_DRIVER", "x11", &sdl3::hint::Hint::Override);
    let video = sdl3::init().unwrap().video().unwrap();
    video
        .window("jinnxd presentation test", size[0], size[1])
        .vulkan()
        .borderless()
        .build()
        .unwrap()
}
