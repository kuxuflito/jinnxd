//! Slot composition: the color matrix and soft clamp, written over the target
//! rectangle. There is no blending, luma key or fill of the alpha channel;
//! each enabled slot overwrites the rectangle.
//!
//! A rectangle whose clipped horizontal edges are both multiples of 4 takes the
//! aligned path, any other rectangle the general path. The aligned path
//! differs from the general one:
//! - rows are read and written from row 0 instead of the rectangle's top;
//! - the alpha channel goes through the matrix (scaled by `1 << (shift + 8)`,
//!   which can overflow) and the soft clamp;
//! - a soft clamp with low above high yields low instead of failing.
//!
//! Both paths are kept as the recorded executes show them; the row origin of
//! the aligned path is the first candidate for a console comparison.

use crate::VicError;
use crate::surface::{Pixel, Surface};
use crate::types::{MatrixStruct, OutputConfig, SlotStruct};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Rectangle {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) width: i32,
    pub(crate) height: i32,
}

impl Rectangle {
    /// The target rectangle every slot is composed into, on an output
    /// surface of `width` x `height`.
    pub(crate) fn target(config: &OutputConfig, width: usize, height: usize) -> Self {
        let (x1, y1) = (config.target_rect_left(), config.target_rect_top());
        let (x2, y2) = (
            config.target_rect_right() + 1,
            config.target_rect_bottom() + 1,
        );
        let x = x1.min(x2);
        let y = y1.min(y2);
        Self {
            x,
            y,
            width: (width as i32 - x).min((x2 - x1).abs()),
            height: (height as i32 - y).min((y2 - y1).abs()),
        }
    }
}

/// The rectangle's edges clipped to a source of `width` x `height`, as
/// `(x1, x2, y1, y2)`.
pub(crate) fn clip(target: Rectangle, width: usize, height: usize) -> (i32, i32, i32, i32) {
    let x1 = target.x;
    let y1 = target.y;
    let x2 = (width as i32).min(x1.wrapping_add(target.width));
    let y2 = (height as i32).min(y1.wrapping_add(target.height));
    (x1, x2, y1, y2)
}

/// Whether clipped horizontal edges take the aligned path.
pub(crate) fn is_aligned(x1: i32, x2: i32) -> bool {
    (x1 | x2) & 3 == 0
}

pub(crate) fn blend_one(
    dst: &mut Surface,
    src: &Surface,
    slot: &SlotStruct,
    target: Rectangle,
) -> Result<(), VicError> {
    let (x1, x2, y1, y2) = clip(target, src.width, src.height);
    let low = slot.slot_config.soft_clamp_low();
    let high = slot.slot_config.soft_clamp_high();
    let matrix = &slot.color_matrix_struct;

    if is_aligned(x1, x2) {
        blend_aligned(
            slot,
            SurfaceGroups {
                dst,
                src,
                x1,
                x2,
                rows: (y2 - y1).max(0),
            },
        );
        return Ok(());
    }

    if x1 < x2 && y1 < y2 && low > high {
        // The general path fails on an empty clamp range.
        return Err(VicError::SoftClampRange { low, high });
    }
    for y in y1..y2 {
        for x in x1..x2 {
            let input = fetch(src, y, x);
            let (r, g, b) = matrix_multiply(matrix, input);
            store(
                dst,
                y,
                x,
                Pixel {
                    r: r.max(low).min(high) as u16,
                    g: g.max(low).min(high) as u16,
                    b: b.max(low).min(high) as u16,
                    a: input.a,
                },
            );
        }
    }
    Ok(())
}

/// The aligned path over one row of `row.len()` pixels, a multiple of 4,
/// converted in place: the row of a rectangle that starts at column 0.
pub(crate) fn blend_aligned_row(slot: &SlotStruct, row: &mut [Pixel]) {
    blend_aligned(slot, RowGroups(row));
}

/// Runs the widest aligned kernel the host has over `groups`.
fn blend_aligned(slot: &SlotStruct, groups: impl AlignedGroups) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is detected.
        unsafe { blend_aligned_avx2(slot, groups) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("sse4.1") {
        // SAFETY: SSE4.1 is detected.
        unsafe { blend_aligned_sse41(slot, groups) };
        return;
    }
    blend_aligned_scalar(slot, groups);
}

fn fetch(src: &Surface, row: i32, x: i32) -> Pixel {
    index(row, x, src.width)
        .and_then(|i| src.pixels.data.get(i))
        .copied()
        .unwrap_or_default()
}

fn store(dst: &mut Surface, row: i32, x: i32, pixel: Pixel) {
    if let Some(out) = index(row, x, dst.width).and_then(|i| dst.pixels.data.get_mut(i)) {
        *out = pixel;
    }
}

fn blend_aligned_pixel(matrix: &MatrixStruct, input: Pixel, low: i32, high: i32) -> Pixel {
    let clamp = |value: i32| {
        (value.clamp(0, 0xffff) as u16)
            .min(high as u16)
            .max(low as u16)
    };
    let [r, g, b, a] = matrix_multiply_vector(matrix, input);
    Pixel {
        r: clamp(r),
        g: clamp(g),
        b: clamp(b),
        a: clamp(a),
    }
}

fn blend_aligned_scalar(slot: &SlotStruct, groups: impl AlignedGroups) {
    let low = slot.slot_config.soft_clamp_low();
    let high = slot.slot_config.soft_clamp_high();
    let matrix = &slot.color_matrix_struct;
    groups.each(|input| input.map(|pixel| blend_aligned_pixel(matrix, pixel, low, high)));
}

/// The aligned path's pixels in groups of four. `each` calls `group` with
/// each group's input and stores the four pixels it returns; pixels convert
/// independently of their group.
trait AlignedGroups {
    fn each(self, group: impl Fn(&[Pixel; 4]) -> [Pixel; 4]);
}

/// The aligned path's rows of a surface: `rows` rows from row 0 of both
/// surfaces, columns `x1..x2`. A group outside either buffer, or at a
/// negative index, is fetched and stored pixel by pixel with bounds checks.
struct SurfaceGroups<'a> {
    dst: &'a mut Surface,
    src: &'a Surface,
    x1: i32,
    x2: i32,
    rows: i32,
}

impl AlignedGroups for SurfaceGroups<'_> {
    #[inline(always)]
    fn each(self, group: impl Fn(&[Pixel; 4]) -> [Pixel; 4]) {
        let Self {
            dst,
            src,
            x1,
            x2,
            rows,
        } = self;
        for row in 0..rows {
            for x in (x1..x2).step_by(4) {
                let input = index(row, x, src.width)
                    .and_then(|at| src.pixels.data.get(at..)?.first_chunk::<4>());
                let output = index(row, x, dst.width).filter(|&at| {
                    at.checked_add(4)
                        .is_some_and(|end| end <= dst.pixels.data.len())
                });
                if let (Some(input), Some(at)) = (input, output) {
                    dst.pixels.data[at..at + 4].copy_from_slice(&group(input));
                    continue;
                }
                // Negative indices and short backing buffers keep the checked scalar behavior.
                let input = std::array::from_fn(|i| fetch(src, row, x + i as i32));
                for (i, pixel) in group(&input).into_iter().enumerate() {
                    store(dst, row, x + i as i32, pixel);
                }
            }
        }
    }
}

/// One row converted in place.
struct RowGroups<'a>(&'a mut [Pixel]);

impl AlignedGroups for RowGroups<'_> {
    #[inline(always)]
    fn each(self, group: impl Fn(&[Pixel; 4]) -> [Pixel; 4]) {
        let (groups, rest) = self.0.as_chunks_mut::<4>();
        debug_assert!(rest.is_empty(), "aligned rows hold whole groups");
        for pixels in groups {
            *pixels = group(pixels);
        }
    }
}

/// Four pixels per group, with the alpha channel through the matrix and
/// unsigned packing.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
fn blend_aligned_sse41(slot: &SlotStruct, groups: impl AlignedGroups) {
    let low = slot.slot_config.soft_clamp_low();
    let high = slot.slot_config.soft_clamp_high();
    let matrix = slot.color_matrix_struct;
    use std::arch::x86_64::*;
    let shift = _mm_cvtsi32_si128(matrix.matrix_r_shift());
    let c0 = _mm_setr_epi32(
        matrix.matrix_coeff00(),
        matrix.matrix_coeff10(),
        matrix.matrix_coeff20(),
        0,
    );
    let c1 = _mm_setr_epi32(
        matrix.matrix_coeff01(),
        matrix.matrix_coeff11(),
        matrix.matrix_coeff21(),
        0,
    );
    let c2 = _mm_setr_epi32(
        matrix.matrix_coeff02(),
        matrix.matrix_coeff12(),
        matrix.matrix_coeff22(),
        1 << (matrix.matrix_r_shift() + 8),
    );
    let c3 = _mm_setr_epi32(
        matrix.matrix_coeff03(),
        matrix.matrix_coeff13(),
        matrix.matrix_coeff23(),
        0,
    );
    let low_vector = _mm_set1_epi16(low as i16);
    let high_vector = _mm_set1_epi16(high as i16);
    let transform = |p: __m128i| {
        if !matrix.matrix_enable() {
            return p;
        }
        let r = _mm_mullo_epi32(c0, _mm_shuffle_epi32::<0>(p));
        let g = _mm_mullo_epi32(c1, _mm_shuffle_epi32::<0x55>(p));
        // 0xea broadcasts B to RGB lanes and A to the alpha lane.
        let ba = _mm_mullo_epi32(c2, _mm_shuffle_epi32::<0xea>(p));
        _mm_srai_epi32::<8>(_mm_add_epi32(
            _mm_sra_epi32(_mm_add_epi32(ba, _mm_add_epi32(r, g)), shift),
            c3,
        ))
    };
    let pack = |pair: __m128i| {
        let p0 = transform(_mm_cvtepu16_epi32(pair));
        let p1 = transform(_mm_cvtepu16_epi32(_mm_srli_si128::<8>(pair)));
        _mm_max_epu16(
            _mm_min_epu16(_mm_packus_epi32(p0, p1), high_vector),
            low_vector,
        )
    };
    groups.each(|input| {
        let mut output = [Pixel::default(); 4];
        let (load, store) = (
            input.as_ptr().cast::<__m128i>(),
            output.as_mut_ptr().cast::<__m128i>(),
        );
        // SAFETY: four repr(C) Pixels are two vectors of eight u16 channels;
        // the loads and stores are unaligned.
        unsafe {
            _mm_storeu_si128(store, pack(_mm_loadu_si128(load)));
            _mm_storeu_si128(store.add(1), pack(_mm_loadu_si128(load.add(1))));
        }
        output
    });
}

/// The SSE4.1 kernel's lanes for two pixels per 256-bit vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn blend_aligned_avx2(slot: &SlotStruct, groups: impl AlignedGroups) {
    let low = slot.slot_config.soft_clamp_low();
    let high = slot.slot_config.soft_clamp_high();
    let matrix = slot.color_matrix_struct;
    use std::arch::x86_64::*;
    let shift = _mm_cvtsi32_si128(matrix.matrix_r_shift());
    let both = |c: [i32; 4]| _mm256_setr_epi32(c[0], c[1], c[2], c[3], c[0], c[1], c[2], c[3]);
    let c0 = both([
        matrix.matrix_coeff00(),
        matrix.matrix_coeff10(),
        matrix.matrix_coeff20(),
        0,
    ]);
    let c1 = both([
        matrix.matrix_coeff01(),
        matrix.matrix_coeff11(),
        matrix.matrix_coeff21(),
        0,
    ]);
    let c2 = both([
        matrix.matrix_coeff02(),
        matrix.matrix_coeff12(),
        matrix.matrix_coeff22(),
        1 << (matrix.matrix_r_shift() + 8),
    ]);
    let c3 = both([
        matrix.matrix_coeff03(),
        matrix.matrix_coeff13(),
        matrix.matrix_coeff23(),
        0,
    ]);
    let low_vector = _mm256_set1_epi16(low as i16);
    let high_vector = _mm256_set1_epi16(high as i16);
    let transform = |p: __m256i| {
        if !matrix.matrix_enable() {
            return p;
        }
        let r = _mm256_mullo_epi32(c0, _mm256_shuffle_epi32::<0>(p));
        let g = _mm256_mullo_epi32(c1, _mm256_shuffle_epi32::<0x55>(p));
        // 0xea broadcasts B to RGB lanes and A to the alpha lane.
        let ba = _mm256_mullo_epi32(c2, _mm256_shuffle_epi32::<0xea>(p));
        _mm256_srai_epi32::<8>(_mm256_add_epi32(
            _mm256_sra_epi32(_mm256_add_epi32(ba, _mm256_add_epi32(r, g)), shift),
            c3,
        ))
    };
    groups.each(|input| {
        // SAFETY: four repr(C) Pixels are one vector of sixteen u16 channels;
        // the load is unaligned.
        let input = unsafe { _mm256_loadu_si256(input.as_ptr().cast()) };
        // Pixels 0 and 1, then 2 and 3, one per 128-bit lane.
        let p01 = transform(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(input)));
        let p23 = transform(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(input)));
        // Packing interleaves the lanes as pixels 0, 2, 1, 3.
        let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(p01, p23));
        let pixels = _mm256_max_epu16(_mm256_min_epu16(packed, high_vector), low_vector);
        let mut output = [Pixel::default(); 4];
        // SAFETY: as for the load.
        unsafe { _mm256_storeu_si256(output.as_mut_ptr().cast(), pixels) };
        output
    });
}

fn index(row: i32, x: i32, width: usize) -> Option<usize> {
    usize::try_from(row)
        .ok()?
        .checked_mul(width)?
        .checked_add(usize::try_from(x).ok()?)
}

/// `x * c0 + y * c1 + z * c2 >> shift + c3 >> 8`, wrapping in 32 bits.
fn transform(shift: i32, x: i32, y: i32, z: i32, c: [i32; 4]) -> i32 {
    let sum = x
        .wrapping_mul(c[0])
        .wrapping_add(y.wrapping_mul(c[1]))
        .wrapping_add(z.wrapping_mul(c[2]));
    (sum >> shift).wrapping_add(c[3]) >> 8
}

fn matrix_multiply(m: &MatrixStruct, p: Pixel) -> (i32, i32, i32) {
    let (x, y, z) = (i32::from(p.r), i32::from(p.g), i32::from(p.b));
    if !m.matrix_enable() {
        return (x, y, z);
    }
    let shift = m.matrix_r_shift();
    (
        transform(
            shift,
            x,
            y,
            z,
            [
                m.matrix_coeff00(),
                m.matrix_coeff01(),
                m.matrix_coeff02(),
                m.matrix_coeff03(),
            ],
        ),
        transform(
            shift,
            x,
            y,
            z,
            [
                m.matrix_coeff10(),
                m.matrix_coeff11(),
                m.matrix_coeff12(),
                m.matrix_coeff13(),
            ],
        ),
        transform(
            shift,
            x,
            y,
            z,
            [
                m.matrix_coeff20(),
                m.matrix_coeff21(),
                m.matrix_coeff22(),
                m.matrix_coeff23(),
            ],
        ),
    )
}

/// The aligned path's lanes: R, G and B as the general path, the alpha channel
/// multiplied by `1 << (shift + 8)` and shifted back.
fn matrix_multiply_vector(m: &MatrixStruct, p: Pixel) -> [i32; 4] {
    let a = i32::from(p.a);
    if !m.matrix_enable() {
        return [i32::from(p.r), i32::from(p.g), i32::from(p.b), a];
    }
    let (r, g, b) = matrix_multiply(m, p);
    let shift = m.matrix_r_shift();
    [
        r,
        g,
        b,
        transform(shift, 0, 0, a, [0, 0, 1 << (shift + 8), 0]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ConfigStruct;
    use crate::pool::BufferPool;

    /// A slot from bytes drawn from `next`, so matrices, shifts and clamps vary.
    fn slot(next: &mut impl FnMut() -> u64) -> SlotStruct {
        let mut bytes = [0; ConfigStruct::SIZE];
        let first_slot = ConfigStruct::SLOTS..ConfigStruct::SLOTS + SlotStruct::SIZE;
        for byte in &mut bytes[first_slot] {
            *byte = next() as u8;
        }
        ConfigStruct::from_bytes(&bytes).slot_struct[0]
    }

    fn surface(
        pool: &mut BufferPool<Pixel>,
        width: usize,
        height: usize,
        next: &mut impl FnMut() -> u64,
    ) -> Surface {
        let mut surface = Surface::new(pool, width, height).unwrap();
        let mask = if next() & 1 == 0 { 0x3ff } else { 0xffff };
        for pixel in surface.pixels.data.iter_mut() {
            let value = next();
            *pixel = Pixel {
                r: value as u16 & mask,
                g: (value >> 16) as u16 & mask,
                b: (value >> 32) as u16 & mask,
                a: (value >> 48) as u16 & mask,
            };
        }
        surface
    }

    /// The recorded executes reach only the widest kernel the host has; the
    /// other kernels of the aligned path must give the same pixels as the
    /// scalar one, including at negative columns and past the buffers.
    #[test]
    fn aligned_kernels_match_the_scalar_kernel() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 11
        };
        let mut pool = BufferPool::default();
        for _ in 0..400 {
            let slot = slot(&mut next);
            let (width, height) = (4 * (1 + next() as usize % 6), 1 + next() as usize % 5);
            let src = surface(&mut pool, width, height, &mut next);
            let dst_width = 4 * (1 + next() as usize % 6);
            let initial = surface(&mut pool, dst_width, 1 + next() as usize % 5, &mut next);
            let x1 = 4 * (next() as i32 % 4 - 1);
            let x2 = (width as i32).min(x1 + 4 * (next() as i32 % 6));
            let (y1, y2) = (next() as i32 % 3, height as i32);
            let run = |kernel: &dyn Fn(SurfaceGroups)| {
                let mut dst =
                    Surface::new(&mut BufferPool::default(), initial.width, initial.height)
                        .unwrap();
                dst.pixels.data.copy_from_slice(&initial.pixels.data);
                kernel(SurfaceGroups {
                    dst: &mut dst,
                    src: &src,
                    x1,
                    x2,
                    rows: (y2 - y1).max(0),
                });
                dst.pixels.data.to_vec()
            };
            let expected = run(&|groups| blend_aligned_scalar(&slot, groups));
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 is detected.
                assert!(run(&|groups| unsafe { blend_aligned_sse41(&slot, groups) }) == expected);
            }
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is detected.
                assert!(run(&|groups| unsafe { blend_aligned_avx2(&slot, groups) }) == expected);
            }
        }
    }
}
