//! The status bar with a running game, under it in a window and over its
//! bottom in full screen: the game's frame rate, frame time, 1% low and FIFO
//! time, shaders compiled and waited for, the power the processor and the GPU
//! draw, GPU path, console mode, VSync or Turbo, the game's resolution and the
//! size it is shown at, and firmware. Symbols stand for most labels.
use super::{
    frame::FrameMapper,
    markup::push_escaped,
    view::{Doc, LAYOUT_HEIGHT, dp_ratio, native_error},
};
use crate::{ActiveGpuPath, FramePacing, GameModes, power::PowerDraw};
use jinnxd_common::statistics::Performance;
use jinnxd_rmlui::Session;
use jinnxd_vulkan::{GamePicture, Result, ui::UiFrame};
use std::{
    fmt::{self, Write},
    path::Path,
    time::Duration,
};

/// The bar's height in dp, in a window of the layout's size.
const HEIGHT: f32 = 24.;

/// The share of the window's height the bar takes. Presentation rounds it
/// to whole rows and fits the game image in the rows above, and the bar's
/// height is set to the rows left, so the bar covers none of the game.
pub(crate) const SHARE: f32 = HEIGHT / LAYOUT_HEIGHT;

/// The element in `status-bar.rml` that holds the bar's markup.
const ELEMENT: &str = "status-bar";

/// A 1% low at most the frame rate divided by this shows as hitches: at a
/// steady rate, a frame that took two frames' time is a frame the game
/// missed.
const HITCH_FACTOR: f64 = 2.;

/// The shortest wait for shaders the bar shows, which its text rounds to 1 ms.
const SHOWN_SHADER_WAIT: Duration = Duration::from_micros(500);

/// The figures of one update window.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StatusFigures {
    pub(crate) performance: Performance,
    /// The shader-object groups compiled, most of them ahead of their first
    /// use.
    pub(crate) shaders_compiled: u64,
    /// How long shaders not ready held up the frame's threads
    /// (`jinnxd_vulkan::longest_shader_wait`).
    pub(crate) shader_wait: Duration,
}

/// What the bar shows at one update.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StatusLine<'a> {
    /// The update window's figures, none before the first window ends.
    pub(crate) figures: Option<StatusFigures>,
    /// The runtime's modes, none before it reports them.
    pub(crate) modes: Option<GameModes>,
    /// How presentation draws the game image, none before it can.
    pub(crate) picture: Option<GamePicture>,
    pub(crate) gpu: &'a str,
    pub(crate) power: PowerDraw,
    /// The installed firmware's version, none without installed firmware.
    pub(crate) firmware: Option<&'a str>,
}

/// The bar's document in an RmlUi session: the markup it shows and the
/// height it was fitted to.
pub(super) struct BarDocument {
    /// The document's index in its session.
    index: usize,
    markup: String,
    scratch: String,
    /// The bar's height in pixels, set for the window's height.
    rows: Option<u32>,
}
impl BarDocument {
    pub(super) fn new(index: usize) -> Self {
        Self {
            index,
            markup: String::new(),
            scratch: String::new(),
            rows: None,
        }
    }
    /// Shows the bar with `line`, or hides it, at once. The element changes
    /// only when the markup does.
    pub(super) fn show(
        &mut self,
        session: &mut Session,
        line: Option<&StatusLine<'_>>,
    ) -> Result<()> {
        if let Some(line) = line {
            self.scratch.clear();
            write(&mut self.scratch, line);
            if self.scratch != self.markup {
                session
                    .set_content(self.index, ELEMENT, &self.scratch)
                    .map_err(native_error)?;
                std::mem::swap(&mut self.markup, &mut self.scratch);
            }
        }
        session
            .show(self.index, line.is_some())
            .map_err(native_error)
    }
    /// Sets the bar's height to the rows presentation leaves under the game
    /// image in a window `height` rows tall, in whole pixels, so the bar
    /// meets the image exactly.
    pub(super) fn fit(&mut self, session: &mut Session, height: u32) -> Result<()> {
        let rows = height - jinnxd_vulkan::game_rows(height, SHARE);
        if self.rows != Some(rows) {
            let value = format!("{rows}px");
            session
                .set_property(self.index, ELEMENT, "height", Some(&value))
                .map_err(native_error)?;
            self.rows = Some(rows);
        }
        Ok(())
    }
}

/// The bar alone, for a game window without the frontend: an RmlUi session
/// with the bar's document only.
pub(crate) struct StatusBarView {
    session: Session,
    document: BarDocument,
    frames: FrameMapper,
}
impl StatusBarView {
    /// Loads the bar's document and the fonts from `assets`; the bar is
    /// hidden until it is first shown.
    pub(crate) fn new(assets: &Path) -> Result<Self> {
        let file = format!("{}.rml", Doc::StatusBar.name());
        let mut session = Session::new(assets, &[&file]).map_err(native_error)?;
        let mut document = BarDocument::new(0);
        document.show(&mut session, None)?;
        Ok(Self {
            session,
            document,
            frames: FrameMapper::default(),
        })
    }
    /// Shows the bar with `line`, or hides it.
    pub(crate) fn status_bar(&mut self, line: Option<&StatusLine<'_>>) -> Result<()> {
        self.document.show(&mut self.session, line)
    }
    /// Lays out and draws the bar in a window `size` pixels large.
    pub(crate) fn frame(&mut self, [width, height]: [u32; 2]) -> Result<UiFrame> {
        self.document.fit(&mut self.session, height)?;
        // The bar has no animations, so its clock stays at the start.
        let frame = self
            .session
            .render(width, height, dp_ratio([width, height]), 0.)
            .map_err(native_error)?;
        Ok(self.frames.map(frame))
    }
}

/// Writes the bar's markup: the game's figures on the left, the power drawn
/// and the console's and host's state on the right.
fn write(out: &mut String, line: &StatusLine<'_>) {
    out.push_str("<div class=\"status-group\">");
    if let Some(figures) = line.figures {
        write_figures(out, figures);
    }
    out.push_str("</div><div class=\"status-group status-details\">");
    // The changing figures come first in the group, which ends at the
    // window's edge, so the items after them stay in place.
    if let Some(watts) = line.power.processor {
        write_item(
            out,
            "",
            Some(Icon::Processor),
            format_args!("{}", Watts(watts)),
        );
    }
    write_gpu(out, line.gpu, line.power.gpu);
    if let Some(modes) = line.modes {
        write_modes(out, modes);
    }
    write_resolution(out, line.picture, line.modes);
    if let Some(version) = line.firmware {
        out.push_str("<span class=\"status-item\"><span>FW ");
        push_escaped(out, version);
        out.push_str("</span></span>");
    }
    out.push_str("</div>");
}

/// The bar's symbols, each a file of `icons`.
#[derive(Clone, Copy, Debug)]
enum Icon {
    Processor,
    Gpu,
    HostDriver,
    EmulatedGpu,
    Docked,
    Handheld,
    Vsync,
    Turbo,
    Rendered,
    Screen,
    Shaders,
}
impl Icon {
    fn file(self) -> &'static str {
        match self {
            Self::Processor => "status/processor",
            Self::Gpu => "status/gpu",
            Self::HostDriver => "badges/host-driver",
            Self::EmulatedGpu => "badges/emulated-gpu",
            Self::Docked => "status/docked",
            Self::Handheld => "status/handheld",
            Self::Vsync => "status/vsync",
            Self::Turbo => "status/turbo",
            Self::Rendered => "status/rendered",
            Self::Screen => "status/screen",
            Self::Shaders => "status/shaders",
        }
    }
    /// Writes the symbol, of `class` beside the one every symbol has.
    fn write(self, out: &mut String, class: &str) {
        let file = self.file();
        write!(
            out,
            "<svg class=\"status-icon{class}\" src=\"icons/{file}.svg\" />"
        )
        .expect("String formatting");
    }
}

/// Writes an item that is a symbol alone.
fn write_symbol(out: &mut String, icon: Icon) {
    out.push_str("<span class=\"status-item\">");
    icon.write(out, " alone");
    out.push_str("</span>");
}

/// Writes an item of `class` beside the one every item has: the symbol, if
/// any, then the text. The text has an element of its own because a flex
/// container draws none directly inside it.
fn write_item(out: &mut String, class: &str, icon: Option<Icon>, text: fmt::Arguments<'_>) {
    write!(out, "<span class=\"status-item{class}\">").expect("String formatting");
    if let Some(icon) = icon {
        icon.write(out, "");
    }
    write!(out, "<span>{text}</span></span>").expect("String formatting");
}

fn write_figures(out: &mut String, figures: StatusFigures) {
    let StatusFigures {
        performance:
            Performance {
                game_fps,
                one_percent_low,
                fifo_percent,
            },
        shaders_compiled,
        shader_wait,
    } = figures;
    if game_fps > 0. {
        let average = 1000. / game_fps;
        write_item(out, "", None, format_args!("{game_fps:.1} FPS"));
        write_item(out, "", None, format_args!("{average:.1} ms"));
        // The 1% low shows only beside a frame rate: in a window without
        // frames, as while paused, it would describe the frames before.
        if one_percent_low > 0. {
            let hitch = if one_percent_low * HITCH_FACTOR <= game_fps {
                " hitch"
            } else {
                ""
            };
            write_item(out, hitch, None, format_args!("1% {one_percent_low:.1}"));
        }
    } else {
        write_item(out, "", None, format_args!("0 FPS"));
    }
    write_item(out, "", None, format_args!("FIFO {fifo_percent:.0}%"));
    if shaders_compiled > 0 {
        write_item(
            out,
            "",
            Some(Icon::Shaders),
            format_args!("{shaders_compiled} compiled"),
        );
    }
    if shader_wait >= SHOWN_SHADER_WAIT {
        let milliseconds = shader_wait.as_secs_f64() * 1e3;
        write_item(
            out,
            " hitch",
            Some(Icon::Shaders),
            format_args!("waited {milliseconds:.0} ms"),
        );
    }
}

/// The GPU's power, where it is known, and its name.
fn write_gpu(out: &mut String, name: &str, watts: Option<f32>) {
    out.push_str("<span class=\"status-item status-gpu\">");
    Icon::Gpu.write(out, "");
    if let Some(watts) = watts {
        write!(
            out,
            "<span class=\"status-gpu-power\">{}</span>",
            Watts(watts)
        )
        .expect("String formatting");
    }
    out.push_str("<span class=\"status-gpu-name\">");
    push_escaped(out, name);
    out.push_str("</span></span>");
}

/// A power, with one decimal below 100 W.
struct Watts(f32);
impl fmt::Display for Watts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let decimals = usize::from(self.0 < 99.95);
        write!(f, "{:.decimals$} W", self.0)
    }
}

fn write_modes(out: &mut String, modes: GameModes) {
    write_symbol(
        out,
        match modes.gpu_path {
            ActiveGpuPath::Emulated => Icon::EmulatedGpu,
            ActiveGpuPath::Host => Icon::HostDriver,
        },
    );
    write_symbol(
        out,
        if modes.docked {
            Icon::Docked
        } else {
            Icon::Handheld
        },
    );
    match modes.pacing {
        FramePacing::Switch => write_symbol(out, Icon::Vsync),
        FramePacing::Unbounded => {
            write_item(out, "", Some(Icon::Vsync), format_args!("Unbounded"));
        }
        FramePacing::Custom(rate) => {
            write_item(out, "", Some(Icon::Vsync), format_args!("{rate}"));
        }
        FramePacing::Turbo(percent) => {
            write_item(out, "", Some(Icon::Turbo), format_args!("{percent}%"));
        }
    }
}

/// The game's resolution, with the resolution scale when it is not 1×, and
/// the size it is shown at. Until presentation knows the sizes, only that
/// scale shows.
fn write_resolution(out: &mut String, picture: Option<GamePicture>, modes: Option<GameModes>) {
    let scale = modes
        .map(|modes| modes.resolution_scale)
        .filter(|&scale| scale != 1.);
    let rendered = Some(Icon::Rendered);
    let Some(picture) = picture else {
        if let Some(scale) = scale {
            write_item(out, "", rendered, format_args!("{scale}×"));
        }
        return;
    };
    let [width, height] = picture.source;
    match scale {
        Some(scale) => write_item(
            out,
            "",
            rendered,
            format_args!("{width}×{height} ({scale}×)"),
        ),
        None => write_item(out, "", rendered, format_args!("{width}×{height}")),
    }
    let [width, height] = picture.shown;
    write_item(
        out,
        "",
        Some(Icon::Screen),
        format_args!("{width}×{height}"),
    );
}

/// Writes the size of the game's image, as the game renders it.
pub(super) fn write_game_resolution(out: &mut String, picture: GamePicture) {
    let [width, height] = picture.source;
    write!(out, "Game resolution {width}×{height}").expect("String formatting");
}

/// Writes the size the game's image is shown at, and how presentation
/// scales it to that size.
pub(super) fn write_shown(out: &mut String, picture: GamePicture) {
    let [width, height] = picture.shown;
    let [source_width, source_height] = picture.source;
    let up = width >= source_width && height >= source_height;
    let down = width <= source_width && height <= source_height;
    let scaling = match (up, down) {
        (true, true) => "1:1",
        (true, false) => "scaled up",
        (false, true) => "scaled down",
        (false, false) => "scaled",
    };
    write!(out, "Shown at {width}×{height} ({scaling})").expect("String formatting");
}
