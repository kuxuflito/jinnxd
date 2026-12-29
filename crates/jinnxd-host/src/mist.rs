//! The mist behind the library: when it shows and in which colour.
use crate::{
    burning_tile::BurningTile,
    ui::{FrontendModel, MotionEffects},
};
use jinnxd_vulkan::{
    Device, Result,
    mist::{MistFrame, MistOverlay, MistRenderer},
};
use std::{sync::Arc, time::Instant};

/// The mist's time at the start, when its banks have taken their shape.
const START: f32 = 40.;
/// The longest step between two frames, in seconds. A stall does not make
/// the mist jump.
const MAX_STEP: f32 = 0.1;
/// The colour before a game is selected: the wordmark's ember.
const EMBER: [f32; 3] = [0.72, 0.163, 0.029];
/// The strongest channel of every game's light, so that a dark artwork lights
/// the mist as strongly as a bright one.
const LIGHT: f32 = 0.72;
/// How fast the colour and the brightness approach their goals, per second.
const COLOUR_RATE: f32 = 1.9;
const BRIGHTNESS_RATE: f32 = 1.4;
/// The brightness behind a tile whose game starts.
const DIMMED: f32 = 0.55;
/// Seconds the mist takes to cover a game or to clear from it.
const FADE: f32 = 0.18;

pub(crate) struct Mist {
    renderer: MistRenderer,
    effects: MotionEffects,
    shown: bool,
    /// The opacity a burning tile leaves the mist.
    burnt: Option<f32>,
    /// The brightness the mist approaches.
    brightness: f32,
    /// The light's colour once it has changed to the selected game's.
    goal: [f32; 3],
    frame: MistFrame,
    /// When the last frame was drawn; none while the mist is hidden.
    drawn: Option<Instant>,
}
impl Mist {
    pub(crate) fn new(device: Arc<Device>, effects: MotionEffects) -> Result<Self> {
        Ok(Self {
            renderer: MistRenderer::new(device)?,
            effects,
            shown: false,
            burnt: None,
            brightness: 1.,
            goal: EMBER,
            frame: MistFrame {
                colour: EMBER,
                brightness: 0.,
                opacity: 0.,
                time: START,
            },
            drawn: None,
        })
    }
    /// Takes what the frontend shows now, and the tile over the mist. The
    /// light keeps its colour until the selected game's artwork is there.
    pub(crate) fn follow(&mut self, frontend: &FrontendModel, tile: Option<&BurningTile>) {
        self.shown = frontend.mist_shown();
        self.burnt = tile.and_then(BurningTile::mist_opacity);
        self.brightness = if tile.is_some_and(BurningTile::dims_mist) {
            DIMMED
        } else {
            1.
        };
        if let Some(colour) = frontend.library().selected_colour() {
            self.goal = light(colour);
        }
    }
    /// The mist is clearing from what takes its place.
    pub(crate) fn clears(&self) -> bool {
        !self.shown && self.drawn.is_some()
    }
    /// The mist's next frame, for one present; none while it is hidden.
    pub(crate) fn overlay(&mut self, now: Instant) -> Option<MistOverlay<'_>> {
        let step = self
            .drawn
            .map_or(0., |drawn| (now - drawn).as_secs_f32().min(MAX_STEP));
        let frame = &mut self.frame;
        if self.drawn.is_none() {
            frame.colour = self.goal;
        }
        let approach = |rate: f32| match self.effects {
            MotionEffects::Full => 1. - (-step * rate).exp(),
            MotionEffects::Reduced => 1.,
        };
        if self.effects == MotionEffects::Full {
            frame.time += step;
        }
        let blend = approach(COLOUR_RATE);
        for (channel, goal) in frame.colour.iter_mut().zip(self.goal) {
            *channel += (goal - *channel) * blend;
        }
        frame.brightness += (self.brightness - frame.brightness) * approach(BRIGHTNESS_RATE);
        let fade = step / FADE;
        frame.opacity = match self.burnt {
            Some(opacity) => opacity,
            None if self.shown => (frame.opacity + fade).min(1.),
            None => (frame.opacity - fade).max(0.),
        };
        self.drawn = (self.shown || frame.opacity > 0.).then_some(now);
        self.drawn.map(|_| self.renderer.overlay(self.frame))
    }
}

/// The linear light of an artwork's colour. The cube deepens it: the mist is
/// dark, and a pale light would make it grey.
fn light(colour: [u8; 3]) -> [f32; 3] {
    let deep = colour.map(|channel| (f32::from(channel) / 255.).powi(3));
    let brightest = deep.into_iter().fold(f32::MIN_POSITIVE, f32::max);
    deep.map(|channel| channel * LIGHT / brightest)
}
