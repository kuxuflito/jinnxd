//! The boot intro's renderer: a 2D smoke simulation lit from below that
//! reveals the jinnxd wordmark, drawn over the frontend's first screen. The
//! same scene shows the finished wordmark still, without smoke, and a
//! loading caption under the word while a game starts.
//!
//! The simulation runs as compute work recorded into the host's present
//! command buffer, in fixed steps of [`STEP`], and the frame is drawn over
//! whatever overlay lies beneath it. Every native resource belongs to the
//! renderer and the frames that used it, so dropping the renderer frees them
//! once those frames complete.
use crate::{
    Device, Error, Overlay, OverlayContext, OverlayPrepareContext, OverlayResources,
    OverlayRetained, Result,
};
use ash::vk;
use std::sync::Arc;

mod gpu;
mod timeline;
mod wordmark;

pub use timeline::{AUTOMATIC_EXIT, EXIT_LENGTH, STEP};
pub use wordmark::WordmarkFonts;

/// The point of the intro's timeline that one frame shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntroFrame {
    /// Simulation steps completed by this frame. The frame records every step
    /// it adds, so each frame adds only a few.
    pub steps: u32,
    /// Seconds since the intro started, at which the frame is shaded.
    pub time: f64,
    /// Seconds of smoke the frame shows: `time` less the simulation steps
    /// skipped after slow frames.
    pub smoke_time: f64,
    /// When the exit transition started, if it has.
    pub exit: Option<f64>,
    /// Opacity of the loading caption under the word.
    pub caption: f32,
}

/// How the scene opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opening {
    /// Smoke present from the first frame, which the simulation carries.
    Smoke,
    /// No smoke: the frames show the lit word on its own.
    Still,
}

/// The loading caption under the word.
#[derive(Clone, Debug, PartialEq)]
pub struct Caption {
    /// The stage line.
    pub text: String,
    /// How far the bar is filled, from 0 to 1; `None` sweeps it while the
    /// stage has no count.
    pub progress: Option<f32>,
}

impl IntroFrame {
    /// Whether the screen beneath shows through: the intro has begun to fade
    /// out while that screen fades in. Until then the intro covers it
    /// completely.
    pub fn shows_next_screen(&self) -> bool {
        let reveal = timeline::reveal(self.time, self.exit);
        reveal.shown < 1.0 && reveal.revealed > 0.0
    }
}

/// Frames an output size must hold before the scene is rebuilt at it. Until
/// then the frames stretch the current scene over the output, so that a
/// window being dragged to a new size does not resample the smoke every frame.
const RESIZE_SETTLE_FRAMES: u32 = 6;

/// An output size other than the scene's, and the frames it has held.
#[derive(Clone, Copy)]
struct Resize {
    extent: [u32; 2],
    frames: u32,
}

pub struct IntroRenderer {
    programs: Arc<gpu::Programs>,
    wordmark: wordmark::Wordmark,
    opening: Opening,
    scene: Option<gpu::Scene>,
    resize: Option<Resize>,
    caption: Option<Caption>,
    failed: bool,
}

impl IntroRenderer {
    pub fn new(device: Arc<Device>, fonts: WordmarkFonts, opening: Opening) -> Result<Self> {
        Ok(Self {
            wordmark: wordmark::Wordmark::new(fonts)?,
            programs: gpu::Programs::new(device)?,
            opening,
            scene: None,
            resize: None,
            caption: None,
            failed: false,
        })
    }

    /// The caption the next frames show while their `IntroFrame::caption`
    /// is above 0.
    pub fn set_caption(&mut self, caption: Caption) {
        self.caption = Some(caption);
    }

    /// The intro at `frame`, drawn over `under` for one present. `under` is
    /// neither prepared nor recorded while the intro covers it completely.
    pub fn overlay<'a>(
        &'a mut self,
        frame: IntroFrame,
        under: Option<&'a mut dyn Overlay>,
    ) -> IntroOverlay<'a> {
        let covered = !self.failed && !frame.shows_next_screen();
        IntroOverlay {
            renderer: self,
            frame,
            reveal: timeline::reveal(frame.time, frame.exit),
            under: if covered { None } else { under },
            recorded: None,
        }
    }

    /// Whether building the scene failed. The intro draws nothing after that,
    /// and the overlay beneath it presents alone.
    pub fn failed(&self) -> bool {
        self.failed
    }

    /// The scene for an output of `extent`, rebuilt once the output has held
    /// a new size for `RESIZE_SETTLE_FRAMES`. A rebuilt scene resamples the
    /// current smoke and continues from the same step.
    fn scene(&mut self, device: &Device, extent: [u32; 2]) -> Result<&mut gpu::Scene> {
        if !std::ptr::eq(device, self.programs.device()) {
            return Err(Error::Message("intro: foreign device".into()));
        }
        let scene = match self.scene.take() {
            None => gpu::Scene::new(
                &self.programs,
                &self.wordmark.rasterize(extent),
                self.opening,
            )?,
            Some(scene) if scene.extent() == extent => scene,
            Some(scene) => {
                let frames = match self.resize {
                    Some(resize) if resize.extent == extent => resize.frames + 1,
                    _ => 1,
                };
                if frames < RESIZE_SETTLE_FRAMES {
                    self.resize = Some(Resize { extent, frames });
                    scene
                } else {
                    scene.resized(&self.wordmark.rasterize(extent))?
                }
            }
        };
        if scene.extent() == extent {
            self.resize = None;
        }
        Ok(self.scene.insert(scene))
    }
}

/// The intro over the overlay beneath it, for one present.
pub struct IntroOverlay<'a> {
    renderer: &'a mut IntroRenderer,
    frame: IntroFrame,
    reveal: timeline::Reveal,
    under: Option<&'a mut dyn Overlay>,
    /// The command buffer `prepare` recorded into and the state it reaches.
    recorded: Option<(vk::CommandBuffer, gpu::SceneState)>,
}

/// What a frame retains until its fence signals.
struct Retained {
    _scene: Arc<gpu::SceneResources>,
    _consumed: gpu::Consumed,
    under: Option<OverlayResources>,
}
impl OverlayRetained for Retained {
    fn submitted(&self) {
        if let Some(under) = &self.under {
            under.submitted();
        }
    }
}

impl Overlay for IntroOverlay<'_> {
    fn prepare(&mut self, context: OverlayPrepareContext<'_>) -> Result<()> {
        self.recorded = None;
        if !self.renderer.failed {
            let built = self
                .renderer
                .scene(context.device, context.extent)
                .map(drop);
            let recorded = built.and_then(|()| {
                let renderer = &mut *self.renderer;
                let scene = renderer.scene.as_mut().expect("scene built above");
                let caption = renderer.caption.as_ref();
                let line = caption.map_or("", |caption| caption.text.as_str());
                let wordmark = &renderer.wordmark;
                scene.stage_line(line, |width, layout| {
                    wordmark.rasterize_line(line, width, layout)
                })?;
                let progress = caption.and_then(|caption| caption.progress);
                // SAFETY: the host records this command buffer outside
                // rendering and submits it on its one queue, as the
                // preparation context guarantees.
                Ok(unsafe { scene.record(context.command_buffer, &self.frame, progress) })
            });
            match recorded {
                Ok(state) => self.recorded = Some((context.command_buffer, state)),
                Err(error) => {
                    log::error!(target: "Gpu", "Intro stopped: {error}");
                    self.renderer.failed = true;
                    self.renderer.scene = None;
                }
            }
        }
        match &mut self.under {
            Some(under) => under.prepare(context),
            None => Ok(()),
        }
    }

    fn replaces_background(&self) -> bool {
        self.under
            .as_ref()
            .is_some_and(|under| under.replaces_background())
    }

    fn record(&mut self, context: OverlayContext<'_>) -> Result<Option<OverlayResources>> {
        let (command, extent, format) = (context.command_buffer, context.extent, context.format);
        let under = match &mut self.under {
            Some(under) => under.record(context)?,
            None => None,
        };
        let Some((prepared, state)) = self.recorded.take() else {
            return Ok(under);
        };
        if prepared != command {
            return Err(Error::Message(
                "intro: record requires a matching preparation".into(),
            ));
        }
        let scene = self
            .renderer
            .scene
            .as_mut()
            .expect("prepare keeps the scene it recorded");
        // SAFETY: the host calls record inside its rendering scope on the
        // command buffer `prepare` recorded the scene's compute work into.
        unsafe {
            scene.draw(command, extent, format, self.reveal);
        }
        let consumed = scene.commit(state);
        Ok(Some(Arc::new(Retained {
            _scene: scene.resources(),
            _consumed: consumed,
            under,
        })))
    }
}

#[cfg(test)]
mod tests;
