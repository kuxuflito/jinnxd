//! Rectangles that 3D registers describe, as `[x0, y0, x1, y1]` in guest
//! pixels with exclusive ends.

use crate::{RegisterState, ThreedError};

/// `SET_SURFACE_CLIP_HORIZONTAL` and `SET_SURFACE_CLIP_VERTICAL`.
const SURFACE_CLIP_HORIZONTAL: u32 = 0xff4;
const SURFACE_CLIP_VERTICAL: u32 = 0xff8;

/// The surface clip, which bounds every draw and clear.
pub(crate) fn surface_clip(r: &RegisterState) -> Result<[i32; 4], ThreedError> {
    Ok(origin_and_size(
        r.read(SURFACE_CLIP_HORIZONTAL)?,
        r.read(SURFACE_CLIP_VERTICAL)?,
    ))
}
/// A rectangle from horizontal and vertical registers holding the start in
/// bits 0-15 and the end in bits 16-31, as scissors and the clear rectangle
/// do.
pub(crate) fn start_and_end(x: u32, y: u32) -> [i32; 4] {
    [x & 0xffff, y & 0xffff, x >> 16, y >> 16].map(|value| value as i32)
}
/// A rectangle from horizontal and vertical registers holding the start in
/// bits 0-15 and the size in bits 16-31, as the surface clip and viewport
/// clips do.
pub(crate) fn origin_and_size(x: u32, y: u32) -> [i32; 4] {
    let [x0, y0, width, height] = start_and_end(x, y);
    [x0, y0, x0 + width, y0 + height]
}
/// The part of `lhs` inside `rhs`. Rectangles that do not overlap give an
/// empty rectangle, whose end can lie before its start.
pub(crate) fn intersect(lhs: [i32; 4], rhs: [i32; 4]) -> [i32; 4] {
    [
        lhs[0].max(rhs[0]),
        lhs[1].max(rhs[1]),
        lhs[2].min(rhs[2]),
        lhs[3].min(rhs[3]),
    ]
}
/// Whether `rect` covers no pixel.
pub(crate) fn is_empty(rect: [i32; 4]) -> bool {
    rect[0] >= rect[2] || rect[1] >= rect[3]
}
/// `SET_WINDOW_ORIGIN`, `SET_WINDOW_OFFSET_X` and `SET_WINDOW_OFFSET_Y`.
const WINDOW_ORIGIN: u32 = 0x13ac;
const WINDOW_OFFSET_X: u32 = 0xdf8;
const WINDOW_OFFSET_Y: u32 = 0xdfc;
const LOWER_LEFT: u32 = 1;

/// Where window position (0, 0) lies in the target. The scissors, viewport
/// clips, clear rectangle and viewport transform are in window pixels; the
/// surface clip is in target pixels.
#[derive(Clone, Copy)]
pub(crate) struct Window {
    /// Target pixel of window position (0, 0), from the signed 17-bit
    /// `SET_WINDOW_OFFSET_X` and 18-bit `SET_WINDOW_OFFSET_Y`.
    pub(crate) offset: [i32; 2],
    /// Whether window rows count up from the offset instead of down.
    pub(crate) lower_left: bool,
}
impl Window {
    pub(crate) fn read(r: &RegisterState) -> Result<Self, ThreedError> {
        Ok(Self {
            offset: [
                signed(r.read(WINDOW_OFFSET_X)?, 17),
                signed(r.read(WINDOW_OFFSET_Y)?, 18),
            ],
            lower_left: r.read(WINDOW_ORIGIN)? & LOWER_LEFT != 0,
        })
    }
    /// The target position of window position `[x, y]`.
    pub(crate) fn position(self, [x, y]: [f32; 2]) -> [f32; 2] {
        let [offset_x, offset_y] = self.offset.map(|offset| offset as f32);
        if self.lower_left {
            [x + offset_x, offset_y - y]
        } else {
            [x + offset_x, y + offset_y]
        }
    }
    /// The target pixels of window rectangle `window`: offset by the window
    /// offsets, and in a lower-left origin window rows `y0..y1` are target
    /// rows `offset_y - y1..offset_y - y0`, as on the console.
    pub(crate) fn to_target(self, window: [i32; 4]) -> [i32; 4] {
        let [x, y] = self.offset;
        if self.lower_left {
            [window[0] + x, y - window[3], window[2] + x, y - window[1]]
        } else {
            [window[0] + x, window[1] + y, window[2] + x, window[3] + y]
        }
    }
}
/// The low `bits` of `value` as a two's complement number.
fn signed(value: u32, bits: u32) -> i32 {
    ((value << (32 - bits)) as i32) >> (32 - bits)
}
/// The target region that draws through viewport `index` write: viewport
/// clip `index` and, when enabled, scissor `index` bound them in window rows,
/// and the surface clip bounds them in target rows. The console bounds draws
/// by all three.
pub(crate) fn draw_bounds(r: &RegisterState, index: usize) -> Result<[i32; 4], ThreedError> {
    let clip = 0xc00 + index as u32 * 16;
    let mut window = origin_and_size(r.read(clip)?, r.read(clip + 4)?);
    let scissor = 0xe00 + index as u32 * 16;
    if r.read(scissor)? & 1 != 0 {
        window = intersect(
            window,
            start_and_end(r.read(scissor + 4)?, r.read(scissor + 8)?),
        );
    }
    Ok(intersect(
        surface_clip(r)?,
        Window::read(r)?.to_target(window),
    ))
}
