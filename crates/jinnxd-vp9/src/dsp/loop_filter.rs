//! Loop filter edge kernels.
//!
//! x86 hosts use SSE2; other hosts use the scalar kernels.
//!
//! Each kernel filters samples across one edge. `s[origin]` is the first
//! sample after the edge (`q0`) on the first line; `pitch` is the frame row
//! pitch. Horizontal edges are filtered column by column and vertical edges
//! row by row. The 4- and 8-wide kernels read 4 samples on each side of the
//! edge, the 16-wide kernels 8.

use super::pixel::round_power_of_two;

#[cfg(target_arch = "x86_64")]
mod x86;

/// Edge thresholds of one filter level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Thresholds {
    /// Limit on the step across the edge (`mblim`).
    pub(crate) blimit: u8,
    /// Limit on the steps between neighbouring samples (`lim`).
    pub limit: u8,
    /// High edge variance threshold (`hev_thr`).
    pub(crate) thresh: u8,
}

/// Orientation of a filtered edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Direction {
    /// A horizontal edge, filtered column by column.
    Horizontal,
    /// A vertical edge, filtered row by row.
    Vertical,
}

/// Lines filtered with one set of thresholds.
const HALF_LINES: usize = 8;

/// One kernel call: the edge's direction, the filter width and the lines
/// filtered. The 4-wide filter changes up to 2 samples on each side, the
/// 8-wide up to 3 where both sides are flat and the 16-wide up to 7 where 8
/// samples on both sides are flat. A single filter covers 8 lines; a dual
/// filter covers 16, the second 8 with their own thresholds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EdgeFilter {
    direction: Direction,
    /// 4, 8 or 16.
    width: usize,
    lines: usize,
    thresholds: [Thresholds; 2],
}

impl EdgeFilter {
    pub(crate) fn single(direction: Direction, width: usize, t: Thresholds) -> Self {
        Self {
            direction,
            width,
            lines: HALF_LINES,
            thresholds: [t, t],
        }
    }

    pub(crate) fn dual(direction: Direction, width: usize, t0: Thresholds, t1: Thresholds) -> Self {
        Self {
            direction,
            width,
            lines: 2 * HALF_LINES,
            thresholds: [t0, t1],
        }
    }

    pub(crate) fn direction(&self) -> Direction {
        self.direction
    }

    pub(crate) fn lines(&self) -> usize {
        self.lines
    }

    /// Samples read on each side of the edge.
    pub(crate) fn reach(&self) -> usize {
        if self.width == 16 { 8 } else { 4 }
    }

    /// Samples the filter can change on each side of the edge.
    pub(crate) fn changed(&self) -> usize {
        match self.width {
            4 => 2,
            8 => 3,
            _ => 7,
        }
    }

    fn layout(&self, pitch: usize, lines: usize) -> Edge {
        match self.direction {
            Direction::Horizontal => Edge {
                across: pitch,
                along: 1,
                lines,
            },
            Direction::Vertical => Edge {
                across: 1,
                along: pitch,
                lines,
            },
        }
    }

    /// Filters the edge whose first `q0` sample is `s[origin]`, with frame
    /// rows `pitch` apart.
    pub(crate) fn apply(&self, s: &mut [u8], origin: usize, pitch: usize) {
        // SAFETY: `s` is exclusively borrowed for the call.
        if unsafe { self.apply_vector(s.as_mut_ptr(), s.len(), origin, pitch) } {
            return;
        }
        let layout = self.layout(pitch, HALF_LINES);
        let halves = self.lines / HALF_LINES;
        for (half, &t) in self.thresholds[..halves].iter().enumerate() {
            let origin = origin + half * HALF_LINES * layout.along;
            match self.width {
                4 => filter_edge(s, origin, layout, self.reach(), |v| line4(v, t)),
                8 => filter_edge(s, origin, layout, self.reach(), |v| line8(v, t)),
                _ => filter_edge(s, origin, layout, self.reach(), |v| line16(v, t)),
            }
        }
    }

    /// [`EdgeFilter::apply`] with vectors on the `len` bytes at `base`, where
    /// the host and layout allow; returns whether it ran. SIMD lanes must
    /// name distinct sample lines, and all narrow accesses must remain inside
    /// the allocation. Degenerate pitches preserve checked scalar order. The
    /// kernel reads the [`reach`](Self::reach) samples on each side of the
    /// edge on each line, then writes only the [`changed`](Self::changed)
    /// samples.
    ///
    /// # Safety
    ///
    /// The `len` bytes at `base` are valid, and for the call nothing else
    /// accesses the samples the kernel writes or writes the samples it reads.
    pub(crate) unsafe fn apply_vector(
        &self,
        base: *mut u8,
        len: usize,
        origin: usize,
        pitch: usize,
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            let edge = self.layout(pitch, self.lines);
            let reach = self.reach();
            // SSE2 is part of every x86-64 host.
            if (edge.along == 1 && edge.across < edge.lines)
                || (edge.along != 1 && edge.along < 2 * reach)
            {
                return false;
            }
            let valid = (|| {
                origin.checked_sub(reach.checked_mul(edge.across)?)?;
                let last = origin
                    .checked_add((edge.lines - 1).checked_mul(edge.along)?)?
                    .checked_add((reach - 1).checked_mul(edge.across)?)?;
                Some(last < len)
            })()
            .unwrap_or(false);
            if !valid {
                return false;
            }
            // SAFETY: x86-64 hosts have SSE2, and the footprint check covers
            // each exact 8/16-byte load, transpose and store; the caller
            // excludes other access to them.
            unsafe {
                x86::edge(base, origin, &edge, self);
            }
            true
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (base, len, origin, pitch);
            false
        }
    }
}

/// Sample layout of an edge: `across` steps from `p0` to `q0`, `along` from
/// one filtered line to the next.
#[derive(Clone, Copy)]
struct Edge {
    across: usize,
    along: usize,
    lines: usize,
}

/// Samples of one line: `v[0..8]` are p7..p0 and `v[8..16]` are q0..q7.
type Line = [i32; 16];

/// Runs `filter` on each line, reading and writing `reach` samples on each
/// side of the edge (4, or 8 for the 16-wide kernels).
fn filter_edge(s: &mut [u8], origin: usize, edge: Edge, reach: usize, filter: impl Fn(&mut Line)) {
    let mut line: Line = [0; 16];
    for i in 0..edge.lines {
        let q0 = origin + i * edge.along;
        let first = q0 - reach * edge.across;
        for k in 0..2 * reach {
            line[8 - reach + k] = s[first + k * edge.across].into();
        }
        filter(&mut line);
        for k in 0..2 * reach {
            s[first + k * edge.across] = line[8 - reach + k] as u8;
        }
    }
}

const P3: usize = 4;
const P2: usize = 5;
const P1: usize = 6;
const P0: usize = 7;
const Q0: usize = 8;
const Q1: usize = 9;
const Q2: usize = 10;
const Q3: usize = 11;

fn line4(v: &mut Line, t: Thresholds) {
    let mask = filter_mask(t, v);
    filter4(mask, t.thresh, v);
}

fn line8(v: &mut Line, t: Thresholds) {
    let mask = filter_mask(t, v);
    let flat = flat_mask4(1, v);
    filter8(mask, t.thresh, flat, v);
}

fn line16(v: &mut Line, t: Thresholds) {
    let mask = filter_mask(t, v);
    let flat = flat_mask4(1, v);
    let flat2 = outer_flat(1, v);
    if flat && flat2 && mask != 0 {
        filter15(v);
    } else {
        filter8(mask, t.thresh, flat, v);
    }
}

/// All ones (-1) if the edge should be filtered, 0 otherwise.
fn filter_mask(t: Thresholds, v: &Line) -> i32 {
    let limit = i32::from(t.limit);
    let blimit = i32::from(t.blimit);
    let steps = [(P3, P2), (P2, P1), (P1, P0), (Q1, Q0), (Q2, Q1), (Q3, Q2)];
    let rough = steps.iter().any(|&(a, b)| (v[a] - v[b]).abs() > limit);
    let edge = (v[P0] - v[Q0]).abs() * 2 + (v[P1] - v[Q1]).abs() / 2 > blimit;
    if rough || edge { 0 } else { -1 }
}

/// Whether p3..p1 and q1..q3 are within `thresh` of p0 and q0.
fn flat_mask4(thresh: u8, v: &Line) -> bool {
    let thresh = i32::from(thresh);
    [P1, P2, P3].iter().all(|&p| (v[p] - v[P0]).abs() <= thresh)
        && [Q1, Q2, Q3].iter().all(|&q| (v[q] - v[Q0]).abs() <= thresh)
}

/// Whether p7..p4 and q4..q7 are within `thresh` of p0 and q0.
fn outer_flat(thresh: u8, v: &Line) -> bool {
    let thresh = i32::from(thresh);
    (0..4).all(|p| (v[p] - v[P0]).abs() <= thresh)
        && (12..16).all(|q| (v[q] - v[Q0]).abs() <= thresh)
}

/// All ones (-1) at a high edge variance, 0 otherwise.
fn hev_mask(thresh: u8, v: &Line) -> i32 {
    let thresh = i32::from(thresh);
    if (v[P1] - v[P0]).abs() > thresh || (v[Q1] - v[Q0]).abs() > thresh {
        -1
    } else {
        0
    }
}

/// Clamps to the signed sample range, -128..=127.
fn signed_clamp(value: i32) -> i32 {
    value.clamp(i32::from(i8::MIN), i32::from(i8::MAX))
}

fn filter4(mask: i32, thresh: u8, v: &mut Line) {
    // Samples recentred to signed values (`^ 0x80`).
    let offset = 0x80;
    let ps1 = v[P1] - offset;
    let ps0 = v[P0] - offset;
    let qs0 = v[Q0] - offset;
    let qs1 = v[Q1] - offset;
    let hev = hev_mask(thresh, v);

    // Outer taps only at a high edge variance.
    let mut filter = signed_clamp(ps1 - qs1) & hev;
    filter = signed_clamp(filter + 3 * (qs0 - ps0)) & mask;

    // Round one side with +4 and the other with +3 so the two adjustments
    // together never overshoot.
    let filter1 = signed_clamp(filter + 4) >> 3;
    let filter2 = signed_clamp(filter + 3) >> 3;
    v[Q0] = signed_clamp(qs0 - filter1) + offset;
    v[P0] = signed_clamp(ps0 + filter2) + offset;

    // Outer tap adjustments where the variance is low.
    filter = round_power_of_two(filter1, 1) & !hev;
    v[Q1] = signed_clamp(qs1 - filter) + offset;
    v[P1] = signed_clamp(ps1 + filter) + offset;
}

fn filter8(mask: i32, thresh: u8, flat: bool, v: &mut Line) {
    if flat && mask != 0 {
        // 7-tap filter [1, 1, 1, 2, 1, 1, 1].
        let [p3, p2, p1, p0, q0, q1, q2, q3] = std::array::from_fn(|i| v[P3 + i]);
        v[P2] = round_power_of_two(p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0, 3);
        v[P1] = round_power_of_two(p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1, 3);
        v[P0] = round_power_of_two(p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2, 3);
        v[Q0] = round_power_of_two(p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3, 3);
        v[Q1] = round_power_of_two(p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3, 3);
        v[Q2] = round_power_of_two(p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3, 3);
    } else {
        filter4(mask, thresh, v);
    }
}

/// 15-tap filter [1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1] over p6..q6,
/// with p7 and q7 repeated past the ends.
fn filter15(v: &mut Line) {
    let input = *v;
    for (out, sample) in v.iter_mut().enumerate().take(15).skip(1) {
        let sum: i32 = (0..15)
            .map(|k| input[(out + k).saturating_sub(7).min(15)])
            .sum();
        *sample = round_power_of_two(sum + input[out], 4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::reference::{SplitMix, cases, int, samples};

    /// The recording's kernel `name`, such as `vertical_8_dual`. The 16-wide
    /// dual kernels take one set of thresholds.
    fn filter(name: &str, t0: Thresholds, t1: Thresholds) -> EdgeFilter {
        let mut parts = name.split('_');
        let direction = match parts.next() {
            Some("horizontal") => Direction::Horizontal,
            Some("vertical") => Direction::Vertical,
            _ => panic!("unknown loop filter {name}"),
        };
        let width = parts.next().and_then(|w| w.parse().ok()).unwrap();
        match parts.next() {
            None => EdgeFilter::single(direction, width, t0),
            Some("dual") if width == 16 => EdgeFilter::dual(direction, width, t0, t0),
            Some("dual") => EdgeFilter::dual(direction, width, t0, t1),
            Some(_) => panic!("unknown loop filter {name}"),
        }
    }

    fn thresholds(case: &serde_json::Value, key: &str) -> Thresholds {
        let value = |i: usize| case[key][i].as_u64().unwrap() as u8;
        Thresholds {
            blimit: value(0),
            limit: value(1),
            thresh: value(2),
        }
    }

    fn run(name: &str, buffer: &mut [u8], t0: Thresholds, t1: Thresholds) {
        let origin = if name.starts_with("horizontal") {
            8 * 16
        } else {
            8
        };
        filter(name, t0, t1).apply(buffer, origin, 16);
    }

    /// The recording's 16×16 block: a base value per side of the edge plus noise.
    fn input(case: &serde_json::Value) -> Vec<u8> {
        let horizontal = case["fn"].as_str().unwrap().starts_with("horizontal");
        let (bp, bq, amp) = (
            int(case, "bp") as i32,
            int(case, "bq") as i32,
            int(case, "amp") as i32,
        );
        let mut rng = SplitMix::new(case["seed"].as_u64().unwrap());
        (0..256)
            .map(|i| {
                let side = if horizontal { i / 16 } else { i % 16 };
                let base = if side >= 8 { bq } else { bp };
                let value = base + rng.uniform(2 * amp) - amp;
                value.clamp(0, i32::from(u8::MAX)) as u8
            })
            .collect()
    }

    #[test]
    fn overlapping_dual_lines_keep_scalar_read_store_order() {
        let t0 = Thresholds {
            blimit: 40,
            limit: 20,
            thresh: 0,
        };
        let t1 = Thresholds {
            blimit: 80,
            limit: 30,
            thresh: 1,
        };
        for pitch in [8, 15] {
            for width in [4, 8] {
                let origin = 8 * pitch;
                let mut actual: Vec<u8> = (0..16 * pitch + 16)
                    .map(|i| 100 + (i / pitch >= 8) as u8 * 4 + (i % 3) as u8)
                    .collect();
                let mut expected = actual.clone();
                let line = if width == 4 { line4 } else { line8 };
                let edge = Edge {
                    across: pitch,
                    along: 1,
                    lines: 8,
                };
                filter_edge(&mut expected, origin, edge, 4, |v| line(v, t0));
                filter_edge(&mut expected, origin + 8, edge, 4, |v| line(v, t1));
                EdgeFilter::dual(Direction::Horizontal, width, t0, t1).apply(
                    &mut actual,
                    origin,
                    pitch,
                );
                assert_eq!(actual, expected, "pitch={pitch}, width={width}");
            }
        }
    }

    #[test]
    fn matches_the_recording_for_every_kernel() {
        let mut changed = 0;
        for case in cases("lpf") {
            assert!(
                case.get("sse2").is_none(),
                "the recorded SSE2 and scalar results differ: {case}"
            );
            let name = case["fn"].as_str().unwrap();
            let (t0, t1) = (thresholds(&case, "t0"), thresholds(&case, "t1"));
            let mut buffer = input(&case);
            let before = buffer.clone();
            run(name, &mut buffer, t0, t1);
            changed += usize::from(buffer != before);
            assert_eq!(buffer, samples(&case, "out"), "{case}");
        }
        assert!(changed > 0);
    }
}
