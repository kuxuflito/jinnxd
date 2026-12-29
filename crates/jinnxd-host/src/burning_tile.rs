//! The tile of a starting game, from its place in the library until the game
//! shows. The tile glides to the window's centre, an ember runs round its
//! border as the game loads, and where the ember closes the loop the tile
//! catches fire. The mist behind it clears while it burns.
//!
//! A game that starts shows its first frames under the fire. A game that goes
//! on stays paused until the fire begins, so that nothing happens in it
//! unseen.
use crate::{
    LoadStage,
    ui::{Departure, LaunchTile, MotionEffects, TilePlace},
};
use jinnxd_vulkan::{
    Result,
    ui::{BurnFrame, BurnOverlay, BurnRenderer, BurnTile, UiTexture},
};
use std::{
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// The longest step between two moments, in seconds: after a stall the tile
/// goes on from where it was.
const MAX_STEP: f32 = 0.1;
/// Where the tile waits: its centre from the window's, in dp.
const CENTRE: [f32; 2] = [0., -24.];
/// The border the ember has not reached yet.
const COLD_BORDER: [f32; 3] = [0x4a as f32 / 255., 0x4c as f32 / 255., 0x55 as f32 / 255.];
/// Seconds the tile takes to its place at the centre when its game starts,
/// and when the game goes on or the tile returns.
const GLIDE: f32 = 0.8;
const SHORT_GLIDE: f32 = 0.3;
/// The most seconds the ember takes to close the loop once the game is ready.
const CLOSE: f32 = 0.35;
/// How fast the ember approaches the goal of a stage, per second, and that
/// of a stage whose length nothing tells.
const FUSE_RATE: f32 = 3.;
const UNKNOWN_RATE: f32 = 0.25;
/// Seconds the embers rise after the last of the tile has burnt.
const EMBERS: f32 = 3.4;
/// Seconds the tile takes to fade when a screen or the library's own tile
/// takes its place.
const FADE: f32 = 0.25;
/// The share of a fire after which the mist begins to clear.
const MIST_HOLD: f32 = 0.45;

/// How a tile burns, in seconds.
#[derive(Clone, Copy, Debug)]
struct Fire {
    /// Until nothing is left of it.
    span: f32,
    /// From then until the mist has cleared.
    tail: f32,
}
impl Fire {
    fn new(departure: Departure, motion: MotionEffects) -> Self {
        let (span, tail) = match (motion, departure) {
            (MotionEffects::Reduced, _) => (0.4, 0.2),
            (MotionEffects::Full, Departure::Start) => (2.5, 1.1),
            (MotionEffects::Full, Departure::Resume) => (1.3, 0.3),
        };
        Self { span, tail }
    }
}

/// What the frontend shows the tile over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Scene {
    /// The game loads, at this stage once it reported one.
    Loading(Option<LoadStage>),
    /// The game has a frame to show.
    Ready,
    /// The game.
    Game,
    /// The library, which the tile returns to.
    Library,
    /// A screen without the tile.
    Elsewhere,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// The game loads.
    Fuse,
    /// Seconds since the tile caught fire.
    Burning(f32),
    Returning,
    /// The opacity left, and the seconds the tile had burnt.
    Fading {
        opacity: f32,
        burnt: f32,
    },
}

impl Phase {
    fn fading_from(burnt: f32) -> Self {
        Self::Fading { opacity: 1., burnt }
    }
}

pub(crate) struct BurningTile {
    tile: BurnTile,
    artwork: Arc<jinnxd_rmlui::Texture>,
    departure: Departure,
    motion: MotionEffects,
    /// The colour of the border in the library.
    highlight: [f32; 3],
    seed: f32,
    phase: Phase,
    /// The tile's place in the library.
    home: TilePlace,
    /// How far the tile is from its place in the library, from 0 to 1 at the
    /// centre.
    away: f32,
    /// The ember's place along the border; none before it starts.
    fuse: Option<f32>,
    /// Seconds since the ember started.
    clock: f32,
    advanced: Instant,
}
impl BurningTile {
    pub(crate) fn new(
        renderer: &BurnRenderer,
        tile: &LaunchTile,
        home: TilePlace,
        motion: MotionEffects,
        now: Instant,
    ) -> Result<Self> {
        let artwork = &tile.artwork;
        Ok(Self {
            tile: renderer.tile(Arc::new(UiTexture {
                width: artwork.width,
                height: artwork.height,
                rgba: artwork.rgba.clone(),
            }))?,
            artwork: artwork.clone(),
            departure: tile.departure,
            motion,
            highlight: tile.highlight.map(|channel| f32::from(channel) / 255.),
            seed: seed(),
            phase: Phase::Fuse,
            home,
            away: 0.,
            fuse: None,
            clock: 0.,
            advanced: now,
        })
    }
    /// Takes up `tile`, which left the library again before this one was
    /// back. False for another tile, or once this one burns.
    pub(crate) fn leaves_again(&mut self, tile: &LaunchTile) -> bool {
        if !Arc::ptr_eq(&self.artwork, &tile.artwork) {
            return false;
        }
        match self.phase {
            Phase::Fuse => true,
            Phase::Returning => {
                self.phase = Phase::Fuse;
                self.departure = tile.departure;
                self.fuse = None;
                self.clock = 0.;
                true
            }
            Phase::Burning(_) | Phase::Fading { .. } => false,
        }
    }
    /// Moves the tile to `now`. True when it catches fire.
    /// `home` is its place in the library while the library keeps it.
    pub(crate) fn advance(&mut self, scene: Scene, home: Option<TilePlace>, now: Instant) -> bool {
        let step = now
            .saturating_duration_since(self.advanced)
            .as_secs_f32()
            .min(MAX_STEP);
        self.advanced = now;
        self.home = home.unwrap_or(self.home);
        if self.fuse.is_some() {
            self.clock += step;
        }
        match (&mut self.phase, scene) {
            (Phase::Fuse, Scene::Library) => self.phase = Phase::Returning,
            (Phase::Fuse | Phase::Returning, Scene::Elsewhere) => {
                self.phase = Phase::fading_from(0.)
            }
            (Phase::Burning(burnt), Scene::Library | Scene::Elsewhere) => {
                self.phase = Phase::fading_from(*burnt)
            }
            (Phase::Fuse, _) => return self.burn_fuse(scene, step),
            (Phase::Burning(time), _) => *time += step,
            (Phase::Returning, _) => {
                self.away = self.moved(-step / SHORT_GLIDE);
                if self.away == 0. {
                    self.phase = Phase::fading_from(0.);
                }
            }
            (Phase::Fading { opacity, .. }, _) => *opacity -= step / FADE,
        }
        false
    }
    /// The glide's progress `change` further on.
    fn moved(&self, change: f32) -> f32 {
        match self.motion {
            MotionEffects::Full => (self.away + change).clamp(0., 1.),
            MotionEffects::Reduced => f32::from(change > 0.),
        }
    }
    fn burn_fuse(&mut self, scene: Scene, step: f32) -> bool {
        let glide = match self.departure {
            Departure::Start => GLIDE,
            Departure::Resume => SHORT_GLIDE,
        };
        self.away = self.moved(step / glide);
        let ready = !matches!(scene, Scene::Loading(_));
        // A starting game is not kept waiting for the glide.
        if self.away == 1. || ready && self.departure == Departure::Start {
            let fuse = self.fuse.get_or_insert(0.);
            match scene {
                Scene::Loading(stage) => {
                    let (goal, rate) = fuse_goal(stage);
                    *fuse += (goal - *fuse).max(0.) * (1. - (-step * rate).exp());
                }
                _ => *fuse = (*fuse + step / CLOSE).min(1.),
            }
            if *fuse == 1. {
                self.phase = Phase::Burning(0.);
                return true;
            }
        }
        false
    }

    /// The library shows its own tile again, or needs none.
    pub(crate) fn released(&self) -> bool {
        matches!(self.phase, Phase::Burning(_) | Phase::Fading { .. })
    }
    pub(crate) fn gone(&self) -> bool {
        match self.phase {
            Phase::Fuse | Phase::Returning => false,
            Phase::Burning(time) => {
                let Fire { span, tail } = self.fire();
                let after = match self.motion {
                    MotionEffects::Full => EMBERS,
                    MotionEffects::Reduced => tail,
                };
                time > span + after
            }
            Phase::Fading { opacity, .. } => opacity <= 0.,
        }
    }
    fn fire(&self) -> Fire {
        Fire::new(self.departure, self.motion)
    }
    /// The opacity the fire leaves the mist, once the tile burns.
    pub(crate) fn mist_opacity(&self) -> Option<f32> {
        let Phase::Burning(time) = self.phase else {
            return None;
        };
        let Fire { span, tail } = self.fire();
        let start = match self.motion {
            MotionEffects::Full => span * MIST_HOLD,
            MotionEffects::Reduced => 0.,
        };
        Some(1. - ease(start, span + tail, time))
    }
    /// The mist is dim behind the tile.
    pub(crate) fn dims_mist(&self) -> bool {
        matches!(self.phase, Phase::Fuse | Phase::Burning(_))
    }

    /// The tile for one present, with `dp` pixels per dp.
    pub(crate) fn overlay(&self, dp: f32) -> BurnOverlay<'_> {
        let away = ease(0., 1., self.away);
        let mix = |from: f32, to: f32| from + (to - from) * away;
        let Fire { span, .. } = self.fire();
        let still = self.motion == MotionEffects::Reduced;
        let time = match self.phase {
            Phase::Burning(burnt) | Phase::Fading { burnt, .. } => burnt,
            Phase::Fuse | Phase::Returning => 0.,
        };
        let left = match self.phase {
            Phase::Fading { opacity, .. } => opacity.max(0.),
            _ => 1.,
        };
        let opacity = if still {
            left * (1. - ease(0., span, time))
        } else {
            left
        };
        let burnt = (time / span).min(1.);
        self.tile.overlay(BurnFrame {
            centre: [0, 1].map(|axis| mix(self.home.centre[axis], CENTRE[axis])),
            scale: mix(self.home.scale, 1.),
            border: [0, 1, 2].map(|channel| mix(self.highlight[channel], COLD_BORDER[channel])),
            seed: self.seed,
            fuse: self.fuse,
            time: if still { 0. } else { time },
            span,
            clock: if still { 0. } else { self.clock },
            blaze: if still {
                0.
            } else {
                ease(0., 0.42 * span, time) * (1. - ease(0.62 * span, span + 1.1, time))
            },
            // It flares as it closes the loop and sinks into the fire.
            ember: if still || self.fuse.is_none() {
                0.
            } else {
                ease(0., 0.25, self.clock)
                    * (1. + 0.9 * ease(0., 0.22, time))
                    * (1. - ease(0.2, 0.95, time))
            },
            reach: 1. - 0.95 * ease(0.1, 1., burnt),
            opacity,
            dp,
        })
    }
}

/// Where the ember goes while its game is at `stage`, and how fast. The game's
/// opening and its last stage tell no progress.
fn fuse_goal(stage: Option<LoadStage>) -> (f32, f32) {
    let within = |stage: LoadStage, from: f32, to: f32| {
        (from + (to - from) * stage.share().unwrap_or(0.), FUSE_RATE)
    };
    match stage {
        None => (0.10, UNKNOWN_RATE),
        Some(stage @ LoadStage::Decompressing { .. }) => within(stage, 0.10, 0.30),
        Some(stage @ LoadStage::TranslatedCode { .. }) => within(stage, 0.30, 0.45),
        Some(stage @ LoadStage::Shaders { .. }) => within(stage, 0.45, 0.90),
        Some(LoadStage::Starting) => (0.95, UNKNOWN_RATE),
    }
}

/// A number from 0 to 40 that differs from launch to launch.
fn seed() -> f32 {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    now.subsec_micros() as f32 * 40e-6
}

/// From 0 at `from` to 1 at `to`, slow at both ends.
fn ease(from: f32, to: f32, value: f32) -> f32 {
    let share = ((value - from) / (to - from)).clamp(0., 1.);
    share * share * (3. - 2. * share)
}
