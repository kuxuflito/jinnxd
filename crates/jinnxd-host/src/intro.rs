//! The boot intro: the first thing the frontend shows, before handing over to
//! whatever screen comes next, and the wordmark a starting game loads under.
//!
//! The intro's time is the real time since its first presented frame, the
//! clock its score plays to, so that a slow frame leaves picture and score
//! together. The smoke follows in fixed simulation steps, at most
//! `MAX_STEPS` a frame, and catches up over the next frames after a slow
//! one; it skips the steps it owes beyond `MAX_OWED_STEPS`. Without a loading
//! game, the smoke intro starts its exit at `AUTOMATIC_EXIT` and ends
//! `EXIT_LENGTH` later. No input
//! skips the smoke sequence: the Skip intro setting turns it off before it
//! starts (`Options::intro`). During that sequence, presses reach the screen
//! beneath only once it shows through the fading intro.
//!
//! While a game starts, the intro does not exit at `AUTOMATIC_EXIT`: it holds
//! on the finished wordmark with a loading caption under it, and its score
//! sustains a quiet drone, until the game presents its first frame. Then the
//! exit hands over to the game and the drone fades out. A game that shows
//! before `AUTOMATIC_EXIT` lets the intro reach its exit as it would without
//! a game. The still wordmark (`Opening::Still`) is that hold without the
//! smoke and the score, for a game started with Skip intro on or without a
//! tile to burn (`BurningTile`). Input passes beneath the still wordmark and from the hold on, so the
//! launch can be cancelled.
//!
//! The score's tail plays out after the picture has handed over.
use crate::{LoadStage, input::Input, native_input::NavigationEvent};
use jinnxd_vulkan::{
    Device, Overlay,
    intro::{
        AUTOMATIC_EXIT, Caption, EXIT_LENGTH, IntroFrame, IntroOverlay, IntroRenderer, Opening,
        STEP, WordmarkFonts,
    },
};
use std::{
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

mod reverb;
mod sound;
mod synth;

pub(crate) use sound::Sound;

/// The most simulation steps one frame records.
const MAX_STEPS: u32 = 4;
/// The most simulation steps the smoke catches up on after slow frames, half
/// a second of them. It skips the rest, so that after a long stall it does not
/// run fast for a third of the stall.
const MAX_OWED_STEPS: u32 = 30;
/// How long the loading caption takes to fade in once the hold begins.
const CAPTION_FADE: f64 = 0.5;

/// A starting game, as the frontend sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Launch {
    /// No game is starting.
    None,
    /// The game's content is being opened and its session prepared.
    Opening,
    /// The game's session runs at this stage.
    Loading(LoadStage),
    /// The game presented its first frame, or the frontend shows one of its
    /// screens for it.
    Shown,
}

impl Launch {
    /// Whether the game is still loading.
    pub(crate) fn loading(self) -> bool {
        matches!(self, Launch::Opening | Launch::Loading(_))
    }

    /// The caption for this launch, if it is loading.
    fn caption(self) -> Option<Caption> {
        let name = match self {
            Launch::Opening => "Opening the game",
            Launch::Loading(LoadStage::Decompressing { .. }) => "Decompressing game files",
            Launch::Loading(LoadStage::TranslatedCode { .. }) => "Loading translated code",
            Launch::Loading(LoadStage::Shaders { .. }) => "Loading shaders",
            Launch::Loading(LoadStage::Starting) => "Starting the game",
            Launch::None | Launch::Shown => return None,
        };
        let stage = self.stage();
        Some(Caption {
            text: match stage.and_then(LoadStage::count) {
                Some(count) => format!("{name} {count}"),
                None => name.into(),
            },
            progress: stage.and_then(LoadStage::share),
        })
    }

    /// The stage the game reported.
    pub(crate) fn stage(self) -> Option<LoadStage> {
        match self {
            Launch::Loading(stage) => Some(stage),
            _ => None,
        }
    }
}

/// What one frame changed in the intro's course.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    None,
    /// The hold began: the main part ended while a game loads.
    Held,
    /// The exit began after the main part, with no hold.
    Exited,
    /// The exit began after a hold, as the game showed.
    Released,
}

/// The intro's time, advanced one presented frame at a time.
#[derive(Debug)]
struct Clock {
    opening: Opening,
    /// When the first frame was presented.
    start: Option<Instant>,
    /// Real time from the first frame to the latest one.
    elapsed: Duration,
    steps: u32,
    /// Simulation steps skipped after slow frames, beyond those owed.
    skipped: u32,
    /// When the hold began, if it has.
    held: Option<f64>,
    exit: Option<f64>,
    finished: bool,
}

impl Clock {
    fn new(opening: Opening) -> Self {
        Self {
            opening,
            start: None,
            elapsed: Duration::ZERO,
            steps: 0,
            skipped: 0,
            held: None,
            exit: None,
            finished: false,
        }
    }

    /// Shader animation time in seconds: the opening's start time plus the
    /// real time since the first frame. The still wordmark starts where the
    /// smoke intro's main part ends.
    fn time(&self) -> f64 {
        let origin = match self.opening {
            Opening::Smoke => 0.0,
            Opening::Still => AUTOMATIC_EXIT,
        };
        origin + self.elapsed.as_secs_f64()
    }

    /// The frame the clock has reached.
    fn frame(&self) -> IntroFrame {
        let time = self.time();
        IntroFrame {
            steps: match self.opening {
                Opening::Smoke => self.steps,
                Opening::Still => 0,
            },
            time,
            smoke_time: time - f64::from(self.skipped) * STEP,
            exit: self.exit,
            caption: self.held.map_or(0.0, |held| {
                ((time - held) / CAPTION_FADE).clamp(0.0, 1.0) as f32
            }),
        }
    }

    /// The frame presented at `now`, while `launch` is the starting game.
    fn advance(&mut self, now: Instant, launch: Launch) -> (IntroFrame, Change) {
        let start = *self.start.get_or_insert(now);
        self.elapsed = now.saturating_duration_since(start);
        let due = ((self.elapsed.as_secs_f64() / STEP) as u32).saturating_sub(self.skipped);
        let owed = due.saturating_sub(self.steps);
        let skipped = owed.saturating_sub(MAX_OWED_STEPS);
        self.skipped += skipped;
        self.steps += (owed - skipped).min(MAX_STEPS);
        let frame = self.frame();
        // Start the automatic exit after presenting its threshold frame,
        // unless a game still loads, and finish after the exit animation has
        // played.
        let mut change = Change::None;
        if self.exit.is_none() && frame.time > AUTOMATIC_EXIT {
            if launch.loading() {
                if self.held.is_none() {
                    self.held = Some(frame.time);
                    change = Change::Held;
                }
            } else {
                self.exit = Some(frame.time);
                change = if self.held.is_some() {
                    Change::Released
                } else {
                    Change::Exited
                };
            }
        }
        self.finished = self
            .exit
            .is_some_and(|exit| frame.time - exit > EXIT_LENGTH);
        (frame, change)
    }

    /// Routes one batch of input. All input passes beneath the still
    /// wordmark, and beneath the smoke intro from its hold on. Otherwise,
    /// until the screen beneath shows through the fading intro, no press
    /// reaches it: key, mouse button and controller presses, the pause chord,
    /// typed text, composition and wheel input are dropped. Releases, focus,
    /// capture, pointer position and navigation resets always pass, so
    /// nothing stays held in that screen. Once it shows, all input passes.
    fn route(
        &self,
        raw: Vec<Input>,
        events: Vec<NavigationEvent>,
    ) -> (Vec<Input>, Vec<NavigationEvent>) {
        if self.opening == Opening::Still || self.held.is_some() || self.frame().shows_next_screen()
        {
            return (raw, events);
        }
        let raw = raw
            .into_iter()
            .filter(|input| {
                matches!(
                    input,
                    Input::Focus(_)
                        | Input::Capture(_)
                        | Input::Pointer(..)
                        | Input::Key(_, false)
                        | Input::Button(_, false)
                )
            })
            .collect();
        let events = events
            .into_iter()
            .filter(|event| matches!(event, NavigationEvent::Release(_) | NavigationEvent::Reset))
            .collect();
        (raw, events)
    }
}

/// A launch can reuse an intro until its exit starts. After that it needs a
/// fresh still wordmark, including when it begins during the exit animation.
fn needs_wordmark(previous: Launch, launch: Launch, clock: Option<&Clock>) -> bool {
    launch.loading() && !previous.loading() && clock.is_none_or(|clock| clock.exit.is_some())
}

/// The intro over the frontend's next screen.
pub(crate) struct BootIntro {
    renderer: IntroRenderer,
    clock: Clock,
    sound: Option<sound::Sound>,
    launch: Launch,
}

impl BootIntro {
    pub(crate) fn needed_for(previous: Launch, launch: Launch, intro: Option<&Self>) -> bool {
        needs_wordmark(
            previous,
            launch,
            intro
                .filter(|intro| !intro.renderer.failed())
                .map(|intro| &intro.clock),
        )
    }

    /// Starts the intro on the frontend's device with its typefaces from
    /// `assets`; the smoke intro plays its score. `None` when it cannot
    /// play; the frontend then shows its next screen at once.
    pub(crate) fn start(device: &Arc<Device>, assets: &Path, opening: Opening) -> Option<Self> {
        let fonts = || -> std::io::Result<WordmarkFonts> {
            Ok(WordmarkFonts {
                letters: std::fs::read(assets.join("cinzel.ttf"))?,
                ligature: std::fs::read(assets.join("montserrat.ttf"))?,
            })
        };
        let renderer = match fonts() {
            Ok(fonts) => IntroRenderer::new(device.clone(), fonts, opening),
            Err(error) => Err(jinnxd_vulkan::Error::Message(format!(
                "intro typefaces: {error}"
            ))),
        };
        match renderer {
            Ok(renderer) => Some(Self {
                renderer,
                clock: Clock::new(opening),
                sound: match opening {
                    Opening::Smoke => sound::Sound::start(),
                    Opening::Still => None,
                },
                launch: Launch::None,
            }),
            Err(error) => {
                log::error!(target: "Gpu", "Intro skipped: {error}");
                None
            }
        }
    }

    /// Follows the starting game: the hold waits for it and the caption
    /// shows its stage.
    pub(crate) fn follow(&mut self, launch: Launch) {
        if launch != self.launch {
            self.launch = launch;
            if let Some(caption) = launch.caption() {
                self.renderer.set_caption(caption);
            }
        }
    }

    /// Whether the intro has handed over: its exit has played, or it could
    /// not draw.
    pub(crate) fn ended(&self) -> bool {
        self.clock.finished || self.renderer.failed()
    }

    /// Hands over to the next screen. Returns the sound once the exit has
    /// started, so that a later launch can stop its tail; before the exit (a
    /// failed scene) the score plays out on its own.
    pub(crate) fn hand_over(self) -> Option<Sound> {
        self.clock.exit.and(self.sound)
    }

    /// Ends the score when a new loading wordmark replaces this intro.
    pub(crate) fn stop(self) {
        if let Some(sound) = self.sound {
            sound.stop();
        }
    }

    /// Input while the intro plays, routed by `Clock::route`.
    pub(crate) fn input(
        &self,
        raw: Vec<Input>,
        events: Vec<NavigationEvent>,
    ) -> (Vec<Input>, Vec<NavigationEvent>) {
        self.clock.route(raw, events)
    }

    /// The next frame of the intro, drawn over `next`, for one present.
    pub(crate) fn overlay<'a>(&'a mut self, next: Option<&'a mut dyn Overlay>) -> IntroOverlay<'a> {
        let now = Instant::now();
        if self.clock.start.is_none()
            && let Some(sound) = &self.sound
        {
            sound.begin(now);
        }
        let (frame, change) = self.clock.advance(now, self.launch);
        if let Some(sound) = &self.sound {
            match change {
                Change::None => {}
                // The exit's voices join the sound when the exit has just
                // started.
                Change::Exited => sound.exit(),
                Change::Held => sound.hold(),
                Change::Released => sound.fade(),
            }
        }
        self.renderer.overlay(frame, next)
    }
}

/// The overlay of one frontend present: the intro over the next screen while
/// the intro plays, else the next screen alone.
pub(crate) enum Layers<'a> {
    Intro(IntroOverlay<'a>),
    Next(Option<&'a mut dyn Overlay>),
}

impl<'a> Layers<'a> {
    pub(crate) fn new(intro: Option<&'a mut BootIntro>, next: Option<&'a mut dyn Overlay>) -> Self {
        match intro {
            Some(intro) => Self::Intro(intro.overlay(next)),
            None => Self::Next(next),
        }
    }

    pub(crate) fn overlay(&mut self) -> Option<&mut dyn Overlay> {
        match self {
            Self::Intro(intro) => Some(intro),
            Self::Next(next) => next.as_deref_mut().map(|next| next as &mut dyn Overlay),
        }
    }
}

#[cfg(test)]
mod tests;
