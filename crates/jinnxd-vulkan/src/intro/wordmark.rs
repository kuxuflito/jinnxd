//! The jinnxd wordmark, rasterized into the intro's masks at the output size.
use crate::{Error, Result};
use ab_glyph::{Font, FontVec, Glyph, PxScale, ScaleFont, VariableFont, point};
use std::ops::RangeInclusive;

/// The intro's two typefaces as TrueType or OpenType bytes.
pub struct WordmarkFonts {
    /// The face of the letters (Cinzel).
    pub letters: Vec<u8>,
    /// The variable face of the NX ligature (Montserrat).
    pub ligature: Vec<u8>,
}

const WORD: [char; 6] = ['J', 'I', 'N', 'N', 'X', 'D'];
/// The second N and the X form the ligature.
const LIGATURE: RangeInclusive<usize> = 3..=4;
const LIGATURE_WEIGHT: f32 = 300.0;
/// The glyph whose height sets the cap height both faces are matched to.
const CAP_GLYPH: char = 'H';
/// Letter spacing, and the overlap that joins N and X, in em.
const TRACKING: f32 = 0.30;
const LIGATURE_KERN: f32 = -0.27;
/// Width of the round-joined outline that widens the word into the obstacle.
const OUTLINE: f32 = 0.06;
/// Standard deviation of the blurred obstacle, in em.
const BLUR: f32 = 0.18;
/// The loading caption under the word, in em below the cap line's centre:
/// the bar's middle and the stage line's top, with the line's size and the
/// bar's width and thickness.
const BAR_DROP: f32 = 0.95;
const BAR_WIDTH: f32 = 2.6;
const BAR_THICKNESS: f32 = 0.022;
const LINE_DROP: f32 = 1.2;
const LINE_SIZE: f32 = 0.2;
/// Rows of the stage line's strip, in line sizes: room for descenders.
const LINE_ROWS: f32 = 1.6;

pub(super) struct Wordmark {
    letters: FontVec,
    ligature: FontVec,
}

/// RGBA8 masks at the output size, bottom row first. Red is the drawn word,
/// green the obstacle the smoke flows around, blue the blurred obstacle.
pub(super) struct Masks {
    pub(super) extent: [u32; 2],
    pub(super) pixels: Vec<u8>,
    /// Horizontal extent of the ligature, as a fraction of the width.
    pub(super) nx_span: [f32; 2],
    pub(super) caption: CaptionLayout,
}

/// Where the loading caption goes at one output size, in pixels from the top.
#[derive(Clone, Copy, Debug)]
pub(super) struct CaptionLayout {
    pub(super) bar_row: f32,
    pub(super) bar_width: f32,
    pub(super) bar_thickness: f32,
    /// The stage line's strip: its first row and its height.
    pub(super) line_row: u32,
    pub(super) line_rows: u32,
    line_size: f32,
}

/// A coverage image over the part of the output the word can touch.
struct Region {
    origin: [i64; 2],
    size: [usize; 2],
    values: Vec<f32>,
}

impl Wordmark {
    pub(super) fn new(fonts: WordmarkFonts) -> Result<Self> {
        let font = |bytes: Vec<u8>| {
            FontVec::try_from_vec(bytes)
                .map_err(|error| Error::Message(format!("intro font: {error}")))
        };
        let letters = font(fonts.letters)?;
        let mut ligature = font(fonts.ligature)?;
        if !ligature.set_variation(b"wght", LIGATURE_WEIGHT) {
            return Err(Error::Message(
                "intro ligature font has no weight axis".into(),
            ));
        }
        for (index, character) in WORD.iter().enumerate() {
            let face = if LIGATURE.contains(&index) {
                &ligature
            } else {
                &letters
            };
            for character in [*character, CAP_GLYPH] {
                if face.outline(face.glyph_id(character)).is_none() {
                    return Err(Error::Message(format!(
                        "intro font has no outline for {character}"
                    )));
                }
            }
        }
        Ok(Self { letters, ligature })
    }

    /// The word's em at `extent`.
    fn em(extent: [u32; 2]) -> f32 {
        let [width, height] = extent.map(|v| v as f32);
        (width * 0.085).min(height * 0.16) * 0.95
    }

    pub(super) fn rasterize(&self, extent: [u32; 2]) -> Masks {
        let em = Self::em(extent);
        let (glyphs, nx_span) = self.layout(extent, em);
        let outline = OUTLINE * em / 2.0;
        let sigma = (BLUR * em).round();
        let margin = (outline + 3.0 * sigma).ceil() as i64 + 2;
        let mut sharp = Region::around(&glyphs, extent, margin);
        for (face, glyph) in glyphs {
            sharp.draw(face, glyph);
        }
        let obstacle = sharp.dilated(outline);
        let blurred = obstacle.blurred(sigma);
        let mut pixels = vec![0; extent[0] as usize * extent[1] as usize * 4];
        for (channel, region) in [&sharp, &obstacle, &blurred].into_iter().enumerate() {
            region.write_channel(&mut pixels, extent, channel);
        }
        Masks {
            extent,
            pixels,
            nx_span,
            caption: Self::caption_layout(extent),
        }
    }

    fn caption_layout(extent: [u32; 2]) -> CaptionLayout {
        let em = Self::em(extent);
        let middle = extent[1] as f32 * 0.5;
        let line_size = (LINE_SIZE * em).max(1.0);
        let line_row = (middle + LINE_DROP * em).round();
        CaptionLayout {
            bar_row: middle + BAR_DROP * em,
            bar_width: BAR_WIDTH * em,
            bar_thickness: (BAR_THICKNESS * em).max(1.0),
            line_row: line_row.clamp(0.0, extent[1] as f32) as u32,
            line_rows: ((LINE_ROWS * line_size).ceil() as u32)
                .clamp(1, extent[1].saturating_sub(line_row as u32).max(1)),
            line_size,
        }
    }

    /// The stage line `text`, centred in a strip `layout.line_rows` high and
    /// `width` wide: one coverage byte per pixel, top row first.
    pub(super) fn rasterize_line(&self, text: &str, width: u32, layout: CaptionLayout) -> Vec<u8> {
        let face = &self.ligature;
        let scale = PxScale::from(
            layout.line_size * face.height_unscaled() / face.units_per_em().unwrap_or(1000.0),
        );
        let scaled = face.as_scaled(scale);
        let mut glyphs = Vec::new();
        let mut x = 0.0;
        let mut previous = None;
        for character in text.chars() {
            let id = face.glyph_id(character);
            if let Some(previous) = previous {
                x += scaled.kern(previous, id);
            }
            glyphs.push(id.with_scale_and_position(scale, point(x, scaled.ascent())));
            x += scaled.h_advance(id);
            previous = Some(id);
        }
        let left = (width as f32 - x) / 2.0;
        let rows = layout.line_rows as usize;
        let mut pixels = vec![0u8; width as usize * rows];
        for mut glyph in glyphs {
            glyph.position.x += left;
            let Some(outlined) = face.outline_glyph(glyph) else {
                continue;
            };
            let bounds = outlined.px_bounds();
            outlined.draw(|gx, gy, coverage| {
                let column = bounds.min.x as i64 + i64::from(gx);
                let row = bounds.min.y as i64 + i64::from(gy);
                if (0..i64::from(width)).contains(&column) && (0..rows as i64).contains(&row) {
                    let pixel = &mut pixels[row as usize * width as usize + column as usize];
                    *pixel = (*pixel).max((coverage.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            });
        }
        pixels
    }

    /// Places the glyphs as the mock does: both faces scaled to one cap
    /// height, the word centred with its cap height on the middle line.
    fn layout(&self, extent: [u32; 2], em: f32) -> (Vec<(&FontVec, Glyph)>, [f32; 2]) {
        let [width, height] = extent.map(|v| v as f32);
        let cap = |face: &FontVec| {
            // Outline bounds are y-up in font units; `min.y` is the top.
            let top = face
                .outline(face.glyph_id(CAP_GLYPH))
                .map_or(0.0, |outline| outline.bounds.min.y);
            top / face.units_per_em().unwrap_or(1000.0)
        };
        let cap_height = cap(&self.letters) * em;
        let sized: Vec<(&FontVec, Glyph, f32)> = WORD
            .iter()
            .enumerate()
            .map(|(index, character)| {
                let face = if LIGATURE.contains(&index) {
                    &self.ligature
                } else {
                    &self.letters
                };
                let units = face.units_per_em().unwrap_or(1000.0);
                let size = cap_height / cap(face);
                let id = face.glyph_id(*character);
                let glyph = Glyph {
                    id,
                    // ab_glyph scales the ascent-to-descent height to this.
                    scale: PxScale::from(size * face.height_unscaled() / units),
                    position: point(0.0, 0.0),
                };
                (face, glyph, face.h_advance_unscaled(id) * size / units)
            })
            .collect();
        let gap = |index: usize| TRACKING * em + if index == 3 { LIGATURE_KERN * em } else { 0.0 };
        let total: f32 = sized.iter().map(|(_, _, advance)| advance).sum::<f32>()
            + (0..WORD.len() - 1).map(gap).sum::<f32>();
        let baseline = height * 0.5 + cap_height / 2.0;
        let mut x = width / 2.0 - total / 2.0;
        let mut nx_span = [0.0; 2];
        let mut glyphs = Vec::with_capacity(sized.len());
        for (index, (face, mut glyph, advance)) in sized.into_iter().enumerate() {
            if index == *LIGATURE.start() {
                nx_span[0] = x / width;
            }
            glyph.position = point(x, baseline);
            glyphs.push((face, glyph));
            x += advance;
            if index == *LIGATURE.end() {
                nx_span[1] = x / width;
            }
            if index + 1 < WORD.len() {
                x += gap(index);
            }
        }
        (glyphs, nx_span)
    }
}

impl Region {
    fn around(glyphs: &[(&FontVec, Glyph)], extent: [u32; 2], margin: i64) -> Self {
        let mut bounds = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];
        for (face, glyph) in glyphs {
            if let Some(outlined) = face.outline_glyph(glyph.clone()) {
                let rect = outlined.px_bounds();
                bounds[0] = bounds[0].min(rect.min.x.floor() as i64);
                bounds[1] = bounds[1].min(rect.min.y.floor() as i64);
                bounds[2] = bounds[2].max(rect.max.x.ceil() as i64);
                bounds[3] = bounds[3].max(rect.max.y.ceil() as i64);
            }
        }
        let left = (bounds[0] - margin).clamp(0, i64::from(extent[0]));
        let top = (bounds[1] - margin).clamp(0, i64::from(extent[1]));
        let right = (bounds[2] + margin).clamp(left, i64::from(extent[0]));
        let bottom = (bounds[3] + margin).clamp(top, i64::from(extent[1]));
        let size = [(right - left) as usize, (bottom - top) as usize];
        Self {
            origin: [left, top],
            size,
            values: vec![0.0; size[0] * size[1]],
        }
    }

    fn like(&self) -> Self {
        Self {
            origin: self.origin,
            size: self.size,
            values: vec![0.0; self.values.len()],
        }
    }

    /// Draws one glyph over the region with source-over coverage, as canvas
    /// text does where glyphs overlap.
    fn draw(&mut self, face: &FontVec, glyph: Glyph) {
        let Some(outlined) = face.outline_glyph(glyph) else {
            return;
        };
        let bounds = outlined.px_bounds();
        let [left, top] = [bounds.min.x as i64, bounds.min.y as i64];
        outlined.draw(|x, y, coverage| {
            let column = left + i64::from(x) - self.origin[0];
            let row = top + i64::from(y) - self.origin[1];
            if (0..self.size[0] as i64).contains(&column) && (0..self.size[1] as i64).contains(&row)
            {
                let value = &mut self.values[row as usize * self.size[0] + column as usize];
                *value += coverage.clamp(0.0, 1.0) * (1.0 - *value);
            }
        });
    }

    /// The region widened by `radius` pixels with round corners, as a stroke
    /// of twice that width around the outline adds.
    fn dilated(&self, radius: f32) -> Self {
        let inside: Vec<bool> = self.values.iter().map(|&v| v >= 0.5).collect();
        let distances = distance_squared(&inside, self.size);
        let mut result = self.like();
        for ((value, &coverage), &distance) in
            result.values.iter_mut().zip(&self.values).zip(&distances)
        {
            let edge = (radius + 1.0 - (distance as f32).sqrt()).clamp(0.0, 1.0);
            *value = edge.max(coverage);
        }
        result
    }

    /// A Gaussian blur of standard deviation `sigma` pixels, approximated by
    /// three box blurs per axis as SVG's feGaussianBlur specifies.
    fn blurred(&self, sigma: f32) -> Self {
        let mut result = self.like();
        result.values.clone_from(&self.values);
        let size = (sigma * 3.0 * (2.0 * std::f32::consts::PI).sqrt() / 4.0 + 0.5).floor() as usize;
        if size < 2 {
            return result;
        }
        let half = size / 2;
        // Inclusive (before, after) reach of each box around the output pixel.
        let boxes = if size % 2 == 1 {
            [(half, half); 3]
        } else {
            [(half, half - 1), (half - 1, half), (half, half)]
        };
        let [columns, rows] = self.size;
        let mut line = Vec::new();
        let mut blurred = Vec::new();
        for row in 0..rows {
            line.clear();
            line.extend_from_slice(&result.values[row * columns..(row + 1) * columns]);
            box_blur(&mut line, &mut blurred, &boxes);
            result.values[row * columns..(row + 1) * columns].copy_from_slice(&line);
        }
        for column in 0..columns {
            line.clear();
            line.extend((0..rows).map(|row| result.values[row * columns + column]));
            box_blur(&mut line, &mut blurred, &boxes);
            for (row, value) in line.iter().enumerate() {
                result.values[row * columns + column] = *value;
            }
        }
        result
    }

    /// Writes the region into one RGBA8 channel of the bottom-row-first masks.
    fn write_channel(&self, pixels: &mut [u8], extent: [u32; 2], channel: usize) {
        let [width, height] = extent.map(|v| v as usize);
        for row in 0..self.size[1] {
            let output_row = height - 1 - (self.origin[1] as usize + row);
            for column in 0..self.size[0] {
                let value = self.values[row * self.size[0] + column];
                let index = (output_row * width + self.origin[0] as usize + column) * 4 + channel;
                pixels[index] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
}

/// Runs successive box blurs over one line; values beyond the line are zero.
fn box_blur(line: &mut [f32], scratch: &mut Vec<f32>, boxes: &[(usize, usize); 3]) {
    for &(before, after) in boxes {
        let scale = 1.0 / (before + after + 1) as f32;
        scratch.clear();
        scratch.push(0.0);
        let mut sum = 0.0;
        for value in line.iter() {
            sum += value;
            scratch.push(sum);
        }
        let length = line.len();
        for (index, value) in line.iter_mut().enumerate() {
            let low = index.saturating_sub(before);
            let high = (index + after + 1).min(length);
            *value = (scratch[high] - scratch[low]) * scale;
        }
    }
}

/// Squared Euclidean distance from each pixel to the nearest inside pixel
/// (Felzenszwalb and Huttenlocher's separable transform).
fn distance_squared(inside: &[bool], size: [usize; 2]) -> Vec<f64> {
    const FAR: f64 = 1e20;
    let [columns, rows] = size;
    let mut distances: Vec<f64> = inside.iter().map(|&v| if v { 0.0 } else { FAR }).collect();
    let longest = columns.max(rows);
    let mut line = vec![0.0; longest];
    let mut output = vec![0.0; longest];
    let mut parabolas = vec![0usize; longest];
    let mut boundaries = vec![0.0; longest + 1];
    for column in 0..columns {
        for row in 0..rows {
            line[row] = distances[row * columns + column];
        }
        transform_line(&line[..rows], &mut output, &mut parabolas, &mut boundaries);
        for row in 0..rows {
            distances[row * columns + column] = output[row];
        }
    }
    for row in 0..rows {
        line[..columns].copy_from_slice(&distances[row * columns..(row + 1) * columns]);
        transform_line(
            &line[..columns],
            &mut output,
            &mut parabolas,
            &mut boundaries,
        );
        distances[row * columns..(row + 1) * columns].copy_from_slice(&output[..columns]);
    }
    distances
}

/// The lower envelope of the parabolas `(q - p)² + f(p)`.
fn transform_line(f: &[f64], output: &mut [f64], parabolas: &mut [usize], boundaries: &mut [f64]) {
    let count = f.len();
    if count == 0 {
        return;
    }
    let crossing = |q: usize, p: usize| {
        ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64)
    };
    let mut k = 0;
    parabolas[0] = 0;
    boundaries[0] = f64::NEG_INFINITY;
    boundaries[1] = f64::INFINITY;
    for q in 1..count {
        let mut s = crossing(q, parabolas[k]);
        while s <= boundaries[k] {
            k -= 1;
            s = crossing(q, parabolas[k]);
        }
        k += 1;
        parabolas[k] = q;
        boundaries[k] = s;
        boundaries[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, value) in output[..count].iter_mut().enumerate() {
        while boundaries[k + 1] < q as f64 {
            k += 1;
        }
        let offset = q as f64 - parabolas[k] as f64;
        *value = offset * offset + f[parabolas[k]];
    }
}
