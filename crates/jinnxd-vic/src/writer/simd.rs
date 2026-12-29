//! Vector output groups. Each function checks that its whole groups fit and
//! returns how many leading pixels it wrote; the caller writes the rest with
//! the same results.

use super::ChannelOrder;
use crate::surface::Pixel;

pub(super) fn rgba(input: &[Pixel], output: &mut [u8], width: usize, order: ChannelOrder) -> usize {
    #[cfg(target_arch = "x86_64")]
    if width != 0
        && width.is_multiple_of(8)
        && input.get(..width).is_some()
        && width
            .checked_mul(4)
            .is_some_and(|len| output.get(..len).is_some())
    {
        let supported = match order {
            ChannelOrder::Rgba => std::is_x86_feature_detected!("sse2"),
            ChannelOrder::Bgra => std::is_x86_feature_detected!("ssse3"),
        };
        if supported {
            // SAFETY: feature detection and both allocation bounds above; Pixel
            // is repr(C), four ordered u16 fields, and loads/stores are unaligned.
            unsafe {
                match order {
                    ChannelOrder::Rgba => x86::rgba(input.as_ptr(), output.as_mut_ptr(), width),
                    ChannelOrder::Bgra => x86::bgra(input.as_ptr(), output.as_mut_ptr(), width),
                }
            }
            return width;
        }
    }
    let _ = (input, output, width, order);
    0
}

pub(super) fn luma(input: &[Pixel], output: &mut [u8], width: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if width != 0
        && width.is_multiple_of(16)
        && input.get(..width).is_some()
        && output.get(..width).is_some()
        && std::is_x86_feature_detected!("sse4.1")
    {
        // SAFETY: SSE4.1 is detected and the complete input/output groups fit.
        unsafe { x86::luma(input.as_ptr(), output.as_mut_ptr(), width) };
        return width;
    }
    let _ = (input, output, width);
    0
}

pub(super) fn chroma(input: &[Pixel], output: &mut [u8], width: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if width != 0
        && width.is_multiple_of(8)
        && width.checked_mul(2).is_some_and(|len| {
            // The final sampled pixel is 2*width-2, so odd luma widths
            // need no backing-tail pixel for a complete chroma group.
            input.get(..len - 1).is_some() && output.get(..len).is_some()
        })
        && std::is_x86_feature_detected!("sse2")
    {
        // SAFETY: SSE2 is detected. Each sampled G/B u32 and the output fit;
        // reading them unaligned does not require a whole extra Pixel.
        unsafe { x86::chroma(input.as_ptr(), output.as_mut_ptr(), width) };
        return width;
    }
    let _ = (input, output, width);
    0
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Pixel;
    use std::arch::x86_64::*;

    const _: () = assert!(std::mem::size_of::<Pixel>() == 8);

    #[target_feature(enable = "sse2")]
    unsafe fn rgba_four(input: *const Pixel) -> __m128i {
        // SAFETY: callers provide four readable Pixels.
        unsafe {
            let a = _mm_loadu_si128(input.cast());
            let b = _mm_loadu_si128(input.add(2).cast());
            _mm_packus_epi16(_mm_srli_epi16::<2>(a), _mm_srli_epi16::<2>(b))
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn rgba(input: *const Pixel, output: *mut u8, width: usize) {
        for x in (0..width).step_by(8) {
            // SAFETY: the checked prefix contains eight Pixels and 32 bytes.
            unsafe {
                _mm_storeu_si128(output.add(x * 4).cast(), rgba_four(input.add(x)));
                _mm_storeu_si128(output.add(x * 4 + 16).cast(), rgba_four(input.add(x + 4)));
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn bgra(input: *const Pixel, output: *mut u8, width: usize) {
        let shuffle = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
        for x in (0..width).step_by(8) {
            // SAFETY: the checked prefix contains eight Pixels and 32 bytes.
            unsafe {
                let a = _mm_shuffle_epi8(rgba_four(input.add(x)), shuffle);
                let b = _mm_shuffle_epi8(rgba_four(input.add(x + 4)), shuffle);
                _mm_storeu_si128(output.add(x * 4).cast(), a);
                _mm_storeu_si128(output.add(x * 4 + 16).cast(), b);
            }
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn luma(input: *const Pixel, output: *mut u8, width: usize) {
        let mask = _mm_set1_epi64x(0xffff);
        for x in (0..width).step_by(16) {
            // SAFETY: all eight loads cover the checked sixteen-Pixel group.
            unsafe {
                let load = |i| _mm_and_si128(_mm_loadu_si128(input.add(x + i).cast()), mask);
                let a = _mm_packus_epi32(load(0), load(2));
                let b = _mm_packus_epi32(load(4), load(6));
                let c = _mm_packus_epi32(load(8), load(10));
                let d = _mm_packus_epi32(load(12), load(14));
                let lo = _mm_srli_epi16::<2>(_mm_packus_epi32(a, b));
                let hi = _mm_srli_epi16::<2>(_mm_packus_epi32(c, d));
                _mm_storeu_si128(output.add(x).cast(), _mm_packus_epi16(lo, hi));
            }
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn chroma(input: *const Pixel, output: *mut u8, width: usize) {
        for x in (0..width).step_by(8) {
            // SAFETY: each G/B load belongs to an available sampled Pixel;
            // the sixteen-byte output group is inside the checked prefix.
            unsafe {
                let load = |i| {
                    let gb = input.add(2 * (x + i)).cast::<u8>().add(2).cast::<i32>();
                    _mm_cvtsi32_si128(gb.read_unaligned())
                };
                let a = _mm_unpacklo_epi32(load(0), load(1));
                let b = _mm_unpacklo_epi32(load(2), load(3));
                let c = _mm_unpacklo_epi32(load(4), load(5));
                let d = _mm_unpacklo_epi32(load(6), load(7));
                // Shifting 64-bit lanes lets the low channel bits enter their
                // predecessor before signed pack saturation.
                let lo = _mm_srli_epi64::<2>(_mm_unpacklo_epi64(a, b));
                let hi = _mm_srli_epi64::<2>(_mm_unpacklo_epi64(c, d));
                _mm_storeu_si128(output.add(2 * x).cast(), _mm_packus_epi16(lo, hi));
            }
        }
    }
}
