//! Intra predictors for square blocks of 4, 8, 16 and 32 samples.

use super::block::BlockMut;
use super::pixel::clip_pixel;

/// Predictor selected by the intra mode and, for DC, by which edges exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntraPredictor {
    /// Mean of the row above and the left column.
    Dc,
    /// Mean of the left column (the row above is unavailable).
    DcLeft,
    /// Mean of the row above (the left column is unavailable).
    DcTop,
    /// Mid-range value (neither edge is available).
    Dc128,
    V,
    H,
    Tm,
    D45,
    D63,
    D117,
    D135,
    D153,
    D207,
}

/// Fills the `size`×`size` block `dst`.
///
/// `above[0]` is the top-left corner sample and `above[1..=2 * size]` the row
/// above, extended to the right; `left[..size]` is the left column. Kernels
/// read only the samples their direction needs. `size` is 4, 8, 16 or 32.
pub(crate) fn predict(
    predictor: IntraPredictor,
    size: usize,
    dst: &mut BlockMut,
    above: &[u8],
    left: &[u8],
) {
    assert!(matches!(size, 4 | 8 | 16 | 32), "intra block size {size}");
    let mut block = Block { dst };
    // The corner is `a(-1)`, as in the reference's `above[-1]`.
    let a = |i: isize| -> i32 { above[(i + 1) as usize].into() };
    let l = |i: usize| -> i32 { left[i].into() };
    use IntraPredictor::*;
    match predictor {
        Dc => {
            let sum: i32 = (0..size).map(|i| a(i as isize) + l(i)).sum();
            let count = 2 * size as i32;
            block.fill((sum + (count >> 1)) / count, size);
        }
        DcLeft => block.fill(dc_one_edge((0..size).map(l), size), size),
        DcTop => block.fill(dc_one_edge((0..size).map(|i| a(i as isize)), size), size),
        Dc128 => block.fill(128, size),
        V => {
            for r in 0..size {
                for c in 0..size {
                    block.set(c, r, a(c as isize));
                }
            }
        }
        H => {
            for r in 0..size {
                for c in 0..size {
                    block.set(c, r, l(r));
                }
            }
        }
        Tm => {
            for r in 0..size {
                for c in 0..size {
                    block.set(c, r, clip_pixel(l(r) + a(c as isize) - a(-1)));
                }
            }
        }
        D45 if size == 4 => d45_4x4(&mut block, &a),
        D45 => d45(&mut block, size, &a),
        D63 if size == 4 => d63_4x4(&mut block, &a),
        D63 => d63(&mut block, size, &a),
        D117 if size == 4 => d117_4x4(&mut block, &a, &l),
        D117 => d117(&mut block, size, &a, &l),
        D135 if size == 4 => d135_4x4(&mut block, &a, &l),
        D135 => d135(&mut block, size, &a, &l),
        D153 if size == 4 => d153_4x4(&mut block, &a, &l),
        D153 => d153(&mut block, size, &a, &l),
        D207 if size == 4 => d207_4x4(&mut block, &l),
        D207 => d207(&mut block, size, &l),
    }
}

struct Block<'a, 'b> {
    dst: &'a mut BlockMut<'b>,
}

impl Block<'_, '_> {
    fn set(&mut self, x: usize, y: usize, value: i32) {
        self.dst.set(x, y, value as u8);
    }

    fn get(&self, x: usize, y: usize) -> i32 {
        self.dst.get(x, y).into()
    }

    /// Writes `value` at each of the given `(x, y)` positions.
    fn set_all(&mut self, positions: &[(usize, usize)], value: i32) {
        for &(x, y) in positions {
            self.set(x, y, value);
        }
    }

    fn fill(&mut self, value: i32, size: usize) {
        for r in 0..size {
            for c in 0..size {
                self.set(c, r, value);
            }
        }
    }
}

fn dc_one_edge(samples: impl Iterator<Item = i32>, size: usize) -> i32 {
    let sum: i32 = samples.sum();
    (sum + (size as i32 >> 1)) / size as i32
}

fn avg2(a: i32, b: i32) -> i32 {
    (a + b + 1) >> 1
}

fn avg3(a: i32, b: i32, c: i32) -> i32 {
    (a + 2 * b + c + 2) >> 2
}

fn d45(block: &mut Block, size: usize, a: &impl Fn(isize) -> i32) {
    let above_right = a(size as isize - 1);
    for x in 0..size - 1 {
        let x = x as isize;
        block.set(x as usize, 0, avg3(a(x), a(x + 1), a(x + 2)));
    }
    block.set(size - 1, 0, above_right);
    // Row r repeats row 0 shifted left by r, padded with the above-right sample.
    for r in 1..size {
        for c in 0..size {
            let value = if c + r < size - 1 {
                block.get(c + r, 0)
            } else {
                above_right
            };
            block.set(c, r, value);
        }
    }
}

fn d63(block: &mut Block, size: usize, a: &impl Fn(isize) -> i32) {
    for c in 0..size {
        let x = c as isize;
        block.set(c, 0, avg2(a(x), a(x + 1)));
        block.set(c, 1, avg3(a(x), a(x + 1), a(x + 2)));
    }
    // Rows 2r and 2r + 1 repeat rows 0 and 1 shifted left by r; the last
    // `r + 1` samples are the final sample of the row above.
    let mut length = size - 2;
    for r in (2..size).step_by(2) {
        for odd in 0..2 {
            for c in 0..size {
                let value = if c < length {
                    block.get(c + (r >> 1), odd)
                } else {
                    a(size as isize - 1)
                };
                block.set(c, r + odd, value);
            }
        }
        length -= 1;
    }
}

fn d117(block: &mut Block, size: usize, a: &impl Fn(isize) -> i32, l: &impl Fn(usize) -> i32) {
    for c in 0..size {
        let x = c as isize;
        block.set(c, 0, avg2(a(x - 1), a(x)));
    }
    block.set(0, 1, avg3(l(0), a(-1), a(0)));
    for c in 1..size {
        let x = c as isize;
        block.set(c, 1, avg3(a(x - 2), a(x - 1), a(x)));
    }
    block.set(0, 2, avg3(a(-1), l(0), l(1)));
    for r in 3..size {
        block.set(0, r, avg3(l(r - 3), l(r - 2), l(r - 1)));
    }
    for r in 2..size {
        for c in 1..size {
            let value = block.get(c - 1, r - 2);
            block.set(c, r, value);
        }
    }
}

fn d135(block: &mut Block, size: usize, a: &impl Fn(isize) -> i32, l: &impl Fn(usize) -> i32) {
    // Outer border from the bottom-left to the top-right.
    let mut border = [0i32; 32 + 32 - 1];
    for (i, value) in border[..size - 2].iter_mut().enumerate() {
        *value = avg3(l(size - 3 - i), l(size - 2 - i), l(size - 1 - i));
    }
    border[size - 2] = avg3(a(-1), l(0), l(1));
    border[size - 1] = avg3(l(0), a(-1), a(0));
    border[size] = avg3(a(-1), a(0), a(1));
    for i in 0..size - 2 {
        let x = i as isize;
        border[size + 1 + i] = avg3(a(x), a(x + 1), a(x + 2));
    }
    for r in 0..size {
        for c in 0..size {
            block.set(c, r, border[size - 1 - r + c]);
        }
    }
}

fn d153(block: &mut Block, size: usize, a: &impl Fn(isize) -> i32, l: &impl Fn(usize) -> i32) {
    block.set(0, 0, avg2(a(-1), l(0)));
    for r in 1..size {
        block.set(0, r, avg2(l(r - 1), l(r)));
    }
    block.set(1, 0, avg3(l(0), a(-1), a(0)));
    block.set(1, 1, avg3(a(-1), l(0), l(1)));
    for r in 2..size {
        block.set(1, r, avg3(l(r - 2), l(r - 1), l(r)));
    }
    for c in 0..size - 2 {
        let x = c as isize;
        block.set(c + 2, 0, avg3(a(x - 1), a(x), a(x + 1)));
    }
    for r in 1..size {
        for c in 0..size - 2 {
            let value = block.get(c, r - 1);
            block.set(c + 2, r, value);
        }
    }
}

fn d207(block: &mut Block, size: usize, l: &impl Fn(usize) -> i32) {
    for r in 0..size - 1 {
        block.set(0, r, avg2(l(r), l(r + 1)));
    }
    block.set(0, size - 1, l(size - 1));
    for r in 0..size - 2 {
        block.set(1, r, avg3(l(r), l(r + 1), l(r + 2)));
    }
    block.set(1, size - 2, avg3(l(size - 2), l(size - 1), l(size - 1)));
    block.set(1, size - 1, l(size - 1));
    for c in 2..size {
        block.set(c, size - 1, l(size - 1));
    }
    for r in (0..size - 1).rev() {
        for c in 2..size {
            let value = block.get(c - 2, r + 1);
            block.set(c, r, value);
        }
    }
}

// The 4x4 kernels use above-right samples at their far corner: D45 ends on
// the eighth above sample and D63 uses the seventh.

fn d45_4x4(block: &mut Block, a: &impl Fn(isize) -> i32) {
    let [a0, b, c, d, e, f, g, h] = std::array::from_fn(|i| a(i as isize));
    block.set(0, 0, avg3(a0, b, c));
    block.set_all(&[(1, 0), (0, 1)], avg3(b, c, d));
    block.set_all(&[(2, 0), (1, 1), (0, 2)], avg3(c, d, e));
    block.set_all(&[(3, 0), (2, 1), (1, 2), (0, 3)], avg3(d, e, f));
    block.set_all(&[(3, 1), (2, 2), (1, 3)], avg3(e, f, g));
    block.set_all(&[(3, 2), (2, 3)], avg3(f, g, h));
    block.set(3, 3, h);
}

fn d63_4x4(block: &mut Block, a: &impl Fn(isize) -> i32) {
    let [a0, b, c, d, e, f, g] = std::array::from_fn(|i| a(i as isize));
    block.set(0, 0, avg2(a0, b));
    block.set_all(&[(1, 0), (0, 2)], avg2(b, c));
    block.set_all(&[(2, 0), (1, 2)], avg2(c, d));
    block.set_all(&[(3, 0), (2, 2)], avg2(d, e));
    block.set(3, 2, avg2(e, f));
    block.set(0, 1, avg3(a0, b, c));
    block.set_all(&[(1, 1), (0, 3)], avg3(b, c, d));
    block.set_all(&[(2, 1), (1, 3)], avg3(c, d, e));
    block.set_all(&[(3, 1), (2, 3)], avg3(d, e, f));
    block.set(3, 3, avg3(e, f, g));
}

fn d117_4x4(block: &mut Block, a: &impl Fn(isize) -> i32, l: &impl Fn(usize) -> i32) {
    let (i, j, k) = (l(0), l(1), l(2));
    let [x, a0, b, c, d] = std::array::from_fn(|n| a(n as isize - 1));
    block.set_all(&[(0, 0), (1, 2)], avg2(x, a0));
    block.set_all(&[(1, 0), (2, 2)], avg2(a0, b));
    block.set_all(&[(2, 0), (3, 2)], avg2(b, c));
    block.set(3, 0, avg2(c, d));
    block.set(0, 3, avg3(k, j, i));
    block.set(0, 2, avg3(j, i, x));
    block.set_all(&[(0, 1), (1, 3)], avg3(i, x, a0));
    block.set_all(&[(1, 1), (2, 3)], avg3(x, a0, b));
    block.set_all(&[(2, 1), (3, 3)], avg3(a0, b, c));
    block.set(3, 1, avg3(b, c, d));
}

fn d135_4x4(block: &mut Block, a: &impl Fn(isize) -> i32, l: &impl Fn(usize) -> i32) {
    let [i, j, k, l3] = std::array::from_fn(l);
    let [x, a0, b, c, d] = std::array::from_fn(|n| a(n as isize - 1));
    block.set(0, 3, avg3(j, k, l3));
    block.set_all(&[(1, 3), (0, 2)], avg3(i, j, k));
    block.set_all(&[(2, 3), (1, 2), (0, 1)], avg3(x, i, j));
    block.set_all(&[(3, 3), (2, 2), (1, 1), (0, 0)], avg3(a0, x, i));
    block.set_all(&[(3, 2), (2, 1), (1, 0)], avg3(b, a0, x));
    block.set_all(&[(3, 1), (2, 0)], avg3(c, b, a0));
    block.set(3, 0, avg3(d, c, b));
}

fn d153_4x4(block: &mut Block, a: &impl Fn(isize) -> i32, l: &impl Fn(usize) -> i32) {
    let [i, j, k, l3] = std::array::from_fn(l);
    let [x, a0, b, c] = std::array::from_fn(|n| a(n as isize - 1));
    block.set_all(&[(0, 0), (2, 1)], avg2(i, x));
    block.set_all(&[(0, 1), (2, 2)], avg2(j, i));
    block.set_all(&[(0, 2), (2, 3)], avg2(k, j));
    block.set(0, 3, avg2(l3, k));
    block.set(3, 0, avg3(a0, b, c));
    block.set(2, 0, avg3(x, a0, b));
    block.set_all(&[(1, 0), (3, 1)], avg3(i, x, a0));
    block.set_all(&[(1, 1), (3, 2)], avg3(j, i, x));
    block.set_all(&[(1, 2), (3, 3)], avg3(k, j, i));
    block.set(1, 3, avg3(l3, k, j));
}

fn d207_4x4(block: &mut Block, l: &impl Fn(usize) -> i32) {
    let [i, j, k, l3] = std::array::from_fn(l);
    block.set(0, 0, avg2(i, j));
    block.set_all(&[(2, 0), (0, 1)], avg2(j, k));
    block.set_all(&[(2, 1), (0, 2)], avg2(k, l3));
    block.set(1, 0, avg3(i, j, k));
    block.set_all(&[(3, 0), (1, 1)], avg3(j, k, l3));
    block.set_all(&[(3, 1), (1, 2)], avg3(k, l3, l3));
    block.set_all(&[(3, 2), (2, 2), (0, 3), (1, 3), (2, 3), (3, 3)], l3);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::reference::{SplitMix, cases, int, samples};

    fn predictor(name: &str) -> IntraPredictor {
        use IntraPredictor::*;
        match name {
            "dc" => Dc,
            "dc_left" => DcLeft,
            "dc_top" => DcTop,
            "dc_128" => Dc128,
            "v" => V,
            "h" => H,
            "tm" => Tm,
            "d45" => D45,
            "d63" => D63,
            "d117" => D117,
            "d135" => D135,
            "d153" => D153,
            "d207" => D207,
            _ => panic!("unknown predictor {name}"),
        }
    }

    fn run(mode: IntraPredictor, size: usize, above: &[u8], left: &[u8]) -> Vec<u8> {
        // A stride wider than the block, as in a frame.
        let stride = size + 3;
        let mut dst = vec![0u8; stride * size];
        predict(
            mode,
            size,
            &mut BlockMut::new(&mut dst, 0, stride, size, size),
            above,
            left,
        );
        (0..size * size)
            .map(|i| dst[i / size * stride + i % size])
            .collect()
    }

    #[test]
    fn matches_the_recording_for_every_predictor_and_size() {
        for case in cases("intra") {
            let size = int(&case, "bs");
            let mut rng = SplitMix::new(case["seed"].as_u64().unwrap());
            let mut above = vec![0u8; 2 * size + 1];
            let mut left = vec![0u8; size];
            rng.fill_uniform(&mut above);
            rng.fill_uniform(&mut left);
            let mode = predictor(case["mode"].as_str().unwrap());
            let actual = run(mode, size, &above, &left);
            assert_eq!(actual, samples(&case, "out"), "{case}");
        }
    }
}
