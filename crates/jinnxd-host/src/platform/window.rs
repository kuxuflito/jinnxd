//! The session window: creation on a display, cursor and text input.
use sdl3::{
    pixels::PixelFormat,
    surface::Surface,
    video::{Display, Window},
};
use sdl3_sys::mouse::{SDL_HideCursor, SDL_ShowCursor};
#[cfg(feature = "rmlui")]
use sdl3_sys::video::{SDL_GetCurrentDisplayMode, SDL_GetDisplayForWindow};
#[cfg(feature = "rmlui")]
use std::time::Duration;

/// The refresh rate assumed when SDL reports none for the window's display.
#[cfg(feature = "rmlui")]
const FALLBACK_REFRESH_RATE: f32 = 60.;
/// The refresh rates the frontend paces to; SDL's report is clamped to them.
#[cfg(feature = "rmlui")]
const REFRESH_RATES: std::ops::RangeInclusive<f32> = 1.0..=1000.0;

/// Where the window opens.
pub(crate) struct Placement {
    /// The display's index in SDL's display list; the primary display if none.
    pub display: Option<u32>,
    pub fullscreen: Option<Fullscreen>,
}
pub(crate) enum Fullscreen {
    /// A borderless window covering the display.
    Desktop,
    /// The display switches to this pixel resolution at its highest refresh rate.
    Exclusive([u32; 2]),
}

/// Opens a resizable Vulkan window of `size` window coordinates, shown at
/// the display's pixel density.
pub(crate) fn create_window(
    video: &sdl3::VideoSubsystem,
    title: &str,
    size: [u32; 2],
    placement: &Placement,
) -> Result<Window, String> {
    let display = match placement.display {
        Some(index) => video
            .displays()
            .map_err(|error| error.to_string())?
            .get(index as usize)
            .copied()
            .ok_or_else(|| format!("display {index} is not available"))?,
        None => video
            .get_primary_display()
            .map_err(|error| error.to_string())?,
    };
    let centered = sdl3_sys::video::SDL_WINDOWPOS_CENTERED_DISPLAY(display.to_ll()) as i32;
    let mut window = video
        .window(title, size[0], size[1])
        .vulkan()
        .resizable()
        .high_pixel_density()
        .hidden()
        .position(centered, centered)
        .build()
        .map_err(|error| error.to_string())?;
    set_icon(&mut window);
    // Windows and X11 size windows in pixels and report the display's
    // scale separately; Wayland sizes them in scaled units already.
    let scale = display.get_content_scale().unwrap_or(1.);
    let opening = opening_size(size, window.pixel_density(), scale);
    if opening != size {
        window
            .set_size(opening[0], opening[1])
            .map_err(|error| error.to_string())?;
        // A failed move leaves the window where SDL placed it.
        let _centered = window.set_position(
            sdl3::video::WindowPos::Positioned(centered),
            sdl3::video::WindowPos::Positioned(centered),
        );
    }
    if let Some(fullscreen) = &placement.fullscreen {
        enter_fullscreen(&mut window, display, fullscreen)?;
    }
    window.show();
    Ok(window)
}

/// Asks the window to enter `fullscreen` on its display, or to leave full
/// screen with none. The window reports the change with
/// [`super::WindowEvent::Fullscreen`] once the system made it; leaving
/// restores the window's size and place from before. Call it on the event
/// thread.
pub(crate) fn set_fullscreen(
    window: &mut Window,
    fullscreen: Option<&Fullscreen>,
) -> Result<(), String> {
    match fullscreen {
        Some(fullscreen) => {
            let display = window.get_display().map_err(|error| error.to_string())?;
            enter_fullscreen(window, display, fullscreen)
        }
        None => window
            .set_fullscreen(false)
            .map_err(|error| error.to_string()),
    }
}

fn enter_fullscreen(
    window: &mut Window,
    display: Display,
    fullscreen: &Fullscreen,
) -> Result<(), String> {
    let mode = match fullscreen {
        Fullscreen::Desktop => None,
        Fullscreen::Exclusive(resolution) => Some(exclusive_mode(display, *resolution)?),
    };
    window
        .set_display_mode(mode)
        .map_err(|error| error.to_string())?;
    window
        .set_fullscreen(true)
        .map_err(|error| error.to_string())
}

/// The desktop name gamescope gives its clients in `XDG_CURRENT_DESKTOP`.
const GAMESCOPE_DESKTOP: &str = "gamescope";

/// Whether the window shows inside gamescope, nested or as the session's
/// compositor such as Steam's game mode. Gamescope sets this desktop name in
/// its own environment before it starts its clients.
pub(crate) fn inside_gamescope() -> bool {
    std::env::var_os("XDG_CURRENT_DESKTOP").is_some_and(|desktops| {
        desktops
            .to_string_lossy()
            .split(':')
            .any(|desktop| desktop.eq_ignore_ascii_case(GAMESCOPE_DESKTOP))
    })
}

/// Side in pixels of the window icon.
const ICON_SIDE: u32 = 64;
/// The jinnxd icon as straight RGBA8, written by `tools/brand/generate.py`.
const ICON: &[u8; (ICON_SIDE * ICON_SIDE * 4) as usize] =
    include_bytes!("../../../../assets/brand/window-icon-64.rgba");

/// Shows the jinnxd icon in the title bar and the task switcher. SDL copies
/// the pixels. On failure the window keeps the system's default icon.
fn set_icon(window: &mut Window) {
    let mut pixels = ICON.to_vec();
    if let Ok(icon) = Surface::from_data(
        &mut pixels,
        ICON_SIDE,
        ICON_SIDE,
        ICON_SIDE * 4,
        PixelFormat::RGBA32,
    ) {
        let _shown = window.set_icon(icon);
    }
}

/// The window size that shows `size` at the display's scale: where a window
/// coordinate is one pixel (pixel density 1), the size grows by the display's
/// content scale.
fn opening_size(size: [u32; 2], pixel_density: f32, content_scale: f32) -> [u32; 2] {
    if pixel_density != 1. || content_scale <= 0. {
        return size;
    }
    size.map(|extent| (extent as f32 * content_scale).round().max(1.) as u32)
}

fn exclusive_mode(
    display: Display,
    [width, height]: [u32; 2],
) -> Result<sdl3::video::DisplayMode, String> {
    let pixels = |extent: i32, density: f32| (extent as f32 * density).round() as u32;
    display
        .get_fullscreen_modes()
        .map_err(|error| error.to_string())?
        .into_iter()
        .filter(|mode| {
            pixels(mode.w, mode.pixel_density) == width
                && pixels(mode.h, mode.pixel_density) == height
        })
        .max_by(|a, b| a.refresh_rate.total_cmp(&b.refresh_rate))
        .ok_or_else(|| "requested exclusive fullscreen resolution is not available".into())
}

/// What the frontend needs from the display that shows the window.
#[cfg(feature = "rmlui")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WindowDisplay {
    /// One refresh of the display's current mode.
    pub(crate) refresh: Duration,
    /// Pixels per window coordinate: pointer positions arrive in window
    /// coordinates, the frontend lays out in pixels.
    pub(crate) pixel_density: f32,
}
#[cfg(feature = "rmlui")]
impl Default for WindowDisplay {
    fn default() -> Self {
        Self {
            refresh: Duration::from_secs_f32(1. / FALLBACK_REFRESH_RATE),
            pixel_density: 1.,
        }
    }
}
#[cfg(feature = "rmlui")]
impl WindowDisplay {
    /// Reads the current mode of the window's display; call it on the event
    /// thread.
    pub(crate) fn of(window: &Window) -> Self {
        // SAFETY: the window is live, and SDL's video calls run on the event
        // thread. SDL returns display 0 when it cannot tell the window's
        // display, and a null mode for display 0; a mode it returns stays
        // valid until the display's modes change, after this read.
        let rate = unsafe {
            let mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window.raw()));
            mode.as_ref().map_or(0., |mode| mode.refresh_rate)
        };
        let rate = if rate.is_finite() && rate > 0. {
            rate.clamp(*REFRESH_RATES.start(), *REFRESH_RATES.end())
        } else {
            FALLBACK_REFRESH_RATE
        };
        let density = window.pixel_density();
        Self {
            refresh: Duration::from_secs_f32(1. / rate),
            pixel_density: if density.is_finite() && density > 0. {
                density
            } else {
                1.
            },
        }
    }
}

/// Shows or hides the mouse cursor; call it on the event thread.
pub(crate) fn set_cursor_visible(visible: bool) {
    // SAFETY: video is running and this is the event thread, as SDL requires.
    // A failure leaves the cursor as it was.
    let _changed = unsafe {
        if visible {
            SDL_ShowCursor()
        } else {
            SDL_HideCursor()
        }
    };
}

/// Starts or stops text input events, and with them the IME, for `window`.
#[cfg(feature = "rmlui")]
pub(crate) fn set_text_input(window: &Window, enabled: bool) {
    use sdl3_sys::keyboard::{SDL_StartTextInput, SDL_StopTextInput};
    // SAFETY: the window is live and this is the event thread. A failure
    // leaves text input as it was.
    let _changed = unsafe {
        if enabled {
            SDL_StartTextInput(window.raw())
        } else {
            SDL_StopTextInput(window.raw())
        }
    };
}
