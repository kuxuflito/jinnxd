//! The status bar with a running game: what it shows, sampled a few times a
//! second from the game's statistics, the shader compiler's, the power
//! meter and the modes the runtime reports, and where it sits against the game
//! image. The frontend draws it in its own documents; a game window of its own
//! draws it alone ([`WindowStatusBar`]).
use super::{Mailbox, Options, Presenter, Result};
use crate::{
    GuestControl, GuestRuntime,
    frontend::StatusBarChoice,
    power::{DrawingGpu, PowerDraw, PowerMeter},
    ui::{STATUS_BAR_SHARE, StatusBarView, StatusFigures, StatusLine},
};
use jinnxd_common::statistics::{PerformanceStatistics, PerformanceWindow};
use jinnxd_vulkan::{Device, GamePicture, Overlay, ui::UiRenderer};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// How often the bar shows new figures, each over the time since the last.
/// A longer window evens the frame rate out; a shorter one shows a hitch
/// sooner and keeps it on screen for less time.
const UPDATE: Duration = Duration::from_millis(500);

/// The running game's sources for the bar and, once it shows, the window
/// they are read over.
pub(super) struct StatusSampler {
    statistics: Arc<PerformanceStatistics>,
    control: GuestControl,
    gpu: String,
    drawing_gpu: Option<DrawingGpu>,
    firmware: Option<String>,
    sampling: Option<Sampling>,
    /// Kept while the bar is hidden; none before it first shows, or when its
    /// thread did not start.
    meter: Option<PowerMeter>,
}
/// The current update window since the bar showed.
struct Sampling {
    window: PerformanceWindow,
    /// Shader-object groups compiled before the window started.
    shaders: u64,
    /// When the next update is due.
    next: Instant,
    /// The last window's figures, none until a window has ended.
    last: Option<StatusFigures>,
    power: PowerDraw,
}
impl StatusSampler {
    /// The bar of `runtime`'s game on `device`.
    pub(super) fn for_game(runtime: &GuestRuntime, device: &Device) -> Self {
        Self {
            statistics: runtime.statistics.clone(),
            control: runtime.control.clone(),
            gpu: device.name().to_owned(),
            drawing_gpu: DrawingGpu::of(device),
            firmware: runtime.firmware.clone(),
            sampling: None,
            meter: None,
        }
    }
    /// Starts the first window as the bar shows, so that its figures leave
    /// out the game's loading.
    fn restart(&mut self, now: Instant) {
        // Starts the window of the shader waits too.
        jinnxd_vulkan::longest_shader_wait();
        self.sampling = Some(Sampling {
            window: self.statistics.window(),
            shaders: jinnxd_vulkan::compiled_shader_objects(),
            next: now + UPDATE,
            last: None,
            power: PowerDraw::default(),
        });
        if self.meter.is_none() {
            self.meter = PowerMeter::start(self.drawing_gpu);
        }
        if let Some(meter) = &mut self.meter {
            meter.restart();
        }
    }
    /// Ends the window when an update is due at `now`: `true` when the bar
    /// has new figures to show.
    fn advance(&mut self, now: Instant) -> bool {
        let Some(sampling) = self
            .sampling
            .as_mut()
            .filter(|sampling| now >= sampling.next)
        else {
            return false;
        };
        sampling.next = (sampling.next + UPDATE).max(now);
        let performance = sampling.window.advance(&self.statistics);
        let shaders = jinnxd_vulkan::compiled_shader_objects();
        sampling.last = Some(StatusFigures {
            performance,
            shaders_compiled: shaders.saturating_sub(sampling.shaders),
            shader_wait: jinnxd_vulkan::longest_shader_wait(),
        });
        sampling.shaders = shaders;
        if let Some(meter) = &mut self.meter {
            sampling.power = meter.update();
        }
        true
    }
    /// When the bar's next figures are due, none before it shows.
    fn next_update(&self) -> Option<Instant> {
        self.sampling.as_ref().map(|sampling| sampling.next)
    }
    /// What the bar shows: the last window's figures, the current modes and
    /// how the game image is drawn.
    fn line(&self, picture: Option<GamePicture>) -> StatusLine<'_> {
        StatusLine {
            figures: self.sampling.as_ref().and_then(|sampling| sampling.last),
            modes: self.control.game_modes(),
            picture,
            gpu: &self.gpu,
            power: self
                .sampling
                .as_ref()
                .map(|sampling| sampling.power)
                .unwrap_or_default(),
            firmware: self.firmware.as_deref(),
        }
    }
}

/// Where the bar sits against the game image.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Band {
    /// In a band of its own under the image, which fits above it: a window.
    Under,
    /// Over the image's bottom, which keeps its size: full screen, where the
    /// readout is about the picture the display shows.
    Over,
}
impl Band {
    /// The band in full screen when `fullscreen`, else in a window.
    pub(super) fn for_mode(fullscreen: bool) -> Self {
        if fullscreen { Self::Over } else { Self::Under }
    }
}

/// Whether the bar shows, and the band the game image leaves it.
#[derive(Default)]
pub(super) struct StatusPlacement {
    shown: bool,
    /// The share of the target's height left under the game image.
    reserved: f32,
    /// How the game image was drawn when the bar was last drawn.
    picture: Option<GamePicture>,
}
impl StatusPlacement {
    pub(super) fn shown(&self) -> bool {
        self.shown
    }
    /// Shows the bar with `sampler`'s figures, draws it again when new
    /// figures are due or the game image's size changed, and hides the bar
    /// when there is no sampler. With [`Band::Under`] the game image fits
    /// above the bar while it shows, for presentation and for the touch
    /// screen alike. `draw` gets the bar's new content, or none to hide it;
    /// the result tells whether it ran.
    pub(super) fn follow(
        &mut self,
        sampler: Option<&mut StatusSampler>,
        band: Band,
        presenter: &mut Presenter<'_>,
        mailbox: &Mailbox,
        draw: impl FnOnce(Option<&StatusLine<'_>>) -> Result<()>,
    ) -> Result<bool> {
        let shown = sampler.is_some();
        let changed = shown != self.shown;
        self.shown = shown;
        // The bar's space is set first, so the game image size it shows
        // leaves it out.
        let share = if shown && band == Band::Under {
            STATUS_BAR_SHARE
        } else {
            0.
        };
        if share != self.reserved {
            self.reserved = share;
            presenter.reserve_bottom(share);
            mailbox.update(|state| state.reserved_bottom = share);
        }
        match sampler {
            Some(sampler) => {
                let now = Instant::now();
                if changed {
                    sampler.restart(now);
                }
                let picture = presenter.game_picture();
                let due = sampler.advance(now) || changed || picture != self.picture;
                if due {
                    self.picture = picture;
                    draw(Some(&sampler.line(picture)))?;
                }
                Ok(due)
            }
            None => {
                if changed {
                    draw(None)?;
                }
                Ok(changed)
            }
        }
    }
}

/// The bar of a game window without the frontend: its own document, drawn
/// over the game's frames.
pub(super) struct WindowStatusBar {
    choice: StatusBarChoice,
    sampler: StatusSampler,
    placement: StatusPlacement,
    view: StatusBarView,
    ui: UiRenderer,
    /// The window size the bar's content was last drawn at; none when that
    /// drawing is out of date.
    drawn: Option<[u32; 2]>,
    /// A present has shown the bar as it is: its current drawing, or no bar
    /// while it is hidden.
    presented: bool,
    /// The present [`Self::overlay`] was last given to shows the bar as it
    /// is: the drawing was made for that present's size, or the bar is
    /// hidden and no frame recorded with it is pending. The bar is drawn
    /// again only while no frame is pending, so every frame recorded since
    /// carries that drawing.
    records_current: bool,
}
impl WindowStatusBar {
    /// The bar of `runtime`'s game, when the options give the assets to
    /// draw it with. Assets that do not load leave the window without the
    /// bar.
    pub(super) fn open(
        options: &Options,
        runtime: &GuestRuntime,
        device: &Arc<Device>,
    ) -> Option<Self> {
        let assets = options.status_bar_assets.as_deref()?;
        let sampler = StatusSampler::for_game(runtime, device);
        let drawing = StatusBarView::new(assets)
            .and_then(|view| Ok((view, UiRenderer::new(device.clone())?)));
        match drawing {
            Ok((view, ui)) => Some(Self {
                choice: options.status_bar,
                sampler,
                placement: StatusPlacement::default(),
                view,
                ui,
                drawn: None,
                presented: true,
                records_current: false,
            }),
            Err(error) => {
                log::warn!(target: "Application", "The window shows no status bar: {error}");
                None
            }
        }
    }
    /// Shows the bar once the game has `presented`, while it is chosen for
    /// the window or for full screen, whichever the window is in, and takes
    /// its new figures when they are due. Returns
    /// when the bar next needs a present: when the next figures are due, or
    /// now when a hidden bar is still on screen; none while nothing of the
    /// bar is.
    pub(super) fn follow(
        &mut self,
        presented: bool,
        presenter: &mut Presenter<'_>,
        mailbox: &Mailbox,
    ) -> Result<Option<Instant>> {
        let view = &mut self.view;
        let fullscreen = mailbox.fullscreen();
        let shown = presented && self.choice.shown(fullscreen);
        if self.placement.follow(
            shown.then_some(&mut self.sampler),
            Band::for_mode(fullscreen),
            presenter,
            mailbox,
            |line| view.status_bar(line),
        )? {
            self.drawn = None;
            if !self.placement.shown() {
                self.presented = false;
            }
        }
        Ok(if self.placement.shown() {
            self.sampler.next_update()
        } else {
            (!self.presented).then(Instant::now)
        })
    }
    /// The bar's overlay for a present in a window `size` pixels large,
    /// drawn again when its content or the size changed. While the
    /// presenter finishes a pending frame, the bar keeps the drawing that
    /// frame started with, and [`Self::outdated`] stays true for the
    /// drawing that frame does not show.
    pub(super) fn overlay(
        &mut self,
        size: [u32; 2],
        frame_pending: bool,
    ) -> Result<Option<&mut dyn Overlay>> {
        if !self.placement.shown() {
            self.records_current = !frame_pending;
            return Ok(None);
        }
        if !frame_pending && self.drawn != Some(size) {
            self.ui.set_frame(self.view.frame(size)?)?;
            self.drawn = Some(size);
            self.presented = false;
        }
        self.records_current = self.drawn == Some(size);
        Ok(Some(&mut self.ui))
    }
    /// A present carrying [`Self::overlay`] completed.
    pub(super) fn presented(&mut self) {
        self.presented |= self.records_current;
    }
    /// No present in a window `size` pixels large has shown the bar as it
    /// is yet: its content, its size, or that it is hidden.
    pub(super) fn outdated(&self, size: [u32; 2]) -> bool {
        if self.placement.shown() {
            self.drawn != Some(size) || !self.presented
        } else {
            !self.presented
        }
    }
}
