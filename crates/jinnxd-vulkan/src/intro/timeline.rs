//! What the intro does at a time, in seconds since it started.

/// One simulation step. The simulation advances in whole steps, so its look
/// does not depend on the frame rate.
pub const STEP: f64 = 1.0 / 60.0;
/// The exit transition starts by itself after this.
pub const AUTOMATIC_EXIT: f64 = 6.6;
/// From the start of the exit transition to the end of the intro.
pub const EXIT_LENGTH: f64 = 2.2;
/// The grey "jinx" glitch over the lit word.
const GLITCH_START: f64 = 5.15;
const GLITCH_END: f64 = 5.35;

/// How long the smoke, ember and word take to fade once the exit starts.
const EXIT_FADE: f64 = 1.4;
/// The next screen fades in from the page colour, then the intro fades out
/// above it, both with the CSS `ease` curve.
const REVEAL_DELAY: f64 = 0.5;
const REVEAL_LENGTH: f64 = 1.2;
const HIDE_DELAY: f64 = 0.7;
const HIDE_LENGTH: f64 = 1.4;

/// Timeline values the simulation and shading read at one time.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Moment {
    pub(super) exit_fade: f32,
    /// The word condensing out of the smoke.
    pub(super) condense: f32,
    /// The patchy front light reaching the letters.
    pub(super) light: f32,
    /// Centre of the gold sweep across the word, in word widths.
    pub(super) sweep: f32,
    pub(super) glitch: f32,
    /// The word's obstacle in the flow.
    pub(super) solid_strength: f32,
    /// The unlit word showing through the smoke.
    pub(super) appear: f32,
    /// The letters pushing smoke outward.
    pub(super) exhale: f32,
    pub(super) gust: f32,
}

/// The mock's easing: a clamped smoothstep over `[0, 1]`.
fn ease(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// CSS `ease`, `cubic-bezier(0.25, 0.1, 0.25, 1)`, at progress `x`.
fn css_ease(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    let bezier = |first: f64, second: f64, s: f64| {
        let inverse = 1.0 - s;
        3.0 * inverse * inverse * s * first + 3.0 * inverse * s * s * second + s * s * s
    };
    // The curve's x is monotonic in its parameter; bisection finds it.
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..40 {
        let middle = 0.5 * (low + high);
        if bezier(0.25, 0.25, middle) < x {
            low = middle;
        } else {
            high = middle;
        }
    }
    bezier(0.1, 1.0, 0.5 * (low + high))
}

pub(super) fn moment(time: f64, exit: Option<f64>) -> Moment {
    let t = time;
    let exhale = 0.8 * ease((t - 2.9) / 0.8) * (1.0 - ease((t - 4.4) / 1.0));
    Moment {
        exit_fade: exit.map_or(0.0, |exit| ease((t - exit) / EXIT_FADE)) as f32,
        condense: ease((t - 2.2) / 1.8) as f32,
        light: ease((t - 3.5) / 1.7) as f32,
        sweep: (-0.3 + 1.6 * ease((t - 4.0) / 1.4)) as f32,
        glitch: if t > GLITCH_START && t < GLITCH_END {
            1.0
        } else {
            0.0
        },
        solid_strength: (0.4 * ease((t - 2.3) / 1.4)) as f32,
        appear: ease((t - 2.0) / 1.8) as f32,
        exhale: exhale as f32,
        gust: (0.25 * (-((t - 3.9) / 0.35).powi(2)).exp()) as f32,
    }
}

/// Opacity of the intro and of the next screen under it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Reveal {
    pub(super) shown: f32,
    pub(super) revealed: f32,
}

pub(super) fn reveal(time: f64, exit: Option<f64>) -> Reveal {
    let Some(exit) = exit else {
        return Reveal {
            shown: 1.0,
            revealed: 0.0,
        };
    };
    let since = time - exit;
    Reveal {
        shown: (1.0 - css_ease((since - HIDE_DELAY) / HIDE_LENGTH)) as f32,
        revealed: css_ease((since - REVEAL_DELAY) / REVEAL_LENGTH) as f32,
    }
}
