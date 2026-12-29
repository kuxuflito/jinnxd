//! The colour the interface takes from a game's artwork.

/// The levels per channel by which pixels count as one colour.
const LEVELS: usize = 4;
/// How much the share of the artwork a colour covers counts.
const SHARE_EXPONENT: f32 = 0.8;
/// How much its strength counts, and what a grey still weighs.
const STRENGTH_EXPONENT: f32 = 1.3;
const GREY_WEIGHT: f32 = 0.03;
/// How much white is mixed into a highlight.
const WHITE: f32 = 0.38;

/// The strongest colour that covers a good share of the RGBA pixels `rgba`, at full brightness.
pub(super) fn strongest_colour(rgba: &[u8]) -> [u8; 3] {
    /// The sums of a colour's channels, and its pixels.
    #[derive(Clone, Copy, Default)]
    struct Colour([u64; 3], u64);
    let mut colours = [Colour::default(); LEVELS * LEVELS * LEVELS];
    for pixel in rgba.chunks_exact(4) {
        let level = |channel: usize| usize::from(pixel[channel]) * LEVELS / 256;
        let colour = &mut colours[(level(0) * LEVELS + level(1)) * LEVELS + level(2)];
        for (sum, &value) in colour.0.iter_mut().zip(pixel) {
            *sum += u64::from(value);
        }
        colour.1 += 1;
    }
    let pixels = (rgba.len() / 4) as f32;
    let (_, strongest) = colours
        .iter()
        .filter(|colour| colour.1 > 0)
        .map(|&Colour(sums, count)| {
            let mean = sums.map(|sum| sum as f32 / count as f32 / 255.);
            let strength = brightest(mean) - mean.into_iter().fold(1., f32::min);
            let weight = (count as f32 / pixels).powf(SHARE_EXPONENT)
                * (GREY_WEIGHT + strength.powf(STRENGTH_EXPONENT));
            (weight, mean)
        })
        .max_by(|(a, _), (b, _)| a.total_cmp(b))
        .unwrap_or((0., [1.; 3]));
    let brightest = brightest(strongest);
    strongest.map(|channel| {
        let full = if brightest > 0. {
            channel / brightest
        } else {
            1.
        };
        (full * 255.).round() as u8
    })
}
/// `colour` lightened, so that text and borders in it stand out on black.
pub(crate) fn highlight(colour: [u8; 3]) -> [u8; 3] {
    colour.map(|channel| (f32::from(channel) * (1. - WHITE) + 255. * WHITE).round() as u8)
}
fn brightest(colour: [f32; 3]) -> f32 {
    colour.into_iter().fold(0., f32::max)
}
