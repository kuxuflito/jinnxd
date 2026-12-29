//! Deinterlacing of one plane. `data` holds the plane at full height with
//! lines `field_size` bytes apart; one field was read into every other line.
//! An access outside a requested span fails the execute. Motion adaptive
//! deinterlacing works in 32-byte groups that also read a pooled buffer's
//! bytes past its requested length, with bytes beyond the allocation read as
//! zero; the rest of each line checks the requested spans.

use crate::VicError;
use crate::pool::Rented;

/// `start..start + width`, or an error when it does not fit in `len`.
fn range(start: usize, width: usize, len: usize) -> Result<std::ops::Range<usize>, VicError> {
    if start + width > len {
        return Err(VicError::Deinterlace);
    }
    Ok(start..start + width)
}

/// Fills the other field's lines from the previous frame.
pub(crate) fn weave(
    data: &mut Rented<u8>,
    prev: Option<&Rented<u8>>,
    width: usize,
    field_size: usize,
    is_top_field: bool,
) -> Result<(), VicError> {
    let prev = prev.map_or(&[][..], Rented::span);
    for offset in (0..data.len).step_by(field_size * 2) {
        let src = range(offset >> 1, width, prev.len())?;
        let dst = range(
            offset + if is_top_field { field_size } else { 0 },
            width,
            data.len,
        )?;
        data.data[dst].copy_from_slice(&prev[src]);
    }
    Ok(())
}

/// Repeats each line of the current field into the other field's line.
pub(crate) fn bob(
    data: &mut Rented<u8>,
    width: usize,
    field_size: usize,
    is_top_field: bool,
) -> Result<(), VicError> {
    for offset in (0..data.len).step_by(field_size * 2) {
        let (src, dst) = if is_top_field {
            (offset, offset + field_size)
        } else {
            (offset + field_size, offset)
        };
        let src = range(src, width, data.len)?;
        let dst = range(dst, width, data.len)?;
        data.data.copy_within(src, dst.start);
    }
    Ok(())
}

/// Weave where the previous and next frames agree, bob elsewhere.
pub(crate) fn motion_adaptive(
    data: &mut Rented<u8>,
    prev: Option<&Rented<u8>>,
    next: Option<&Rented<u8>>,
    width: usize,
    field_size: usize,
    is_top_field: bool,
) -> Result<(), VicError> {
    motion_adaptive_with_tier(
        data,
        prev,
        next,
        width,
        field_size,
        is_top_field,
        native_tier(),
    )
}

fn motion_adaptive_with_tier(
    data: &mut Rented<u8>,
    prev: Option<&Rented<u8>>,
    next: Option<&Rented<u8>>,
    width: usize,
    field_size: usize,
    is_top_field: bool,
    tier: NativeTier,
) -> Result<(), VicError> {
    let start = if is_top_field { field_size } else { 0 };
    let vector_end = width & !0x1f;
    let (prev_all, prev) = prev.map_or((&[][..], &[][..]), |b| (&b.data[..], b.span()));
    let (next_all, next) = next.map_or((&[][..], &[][..]), |b| (&b.data[..], b.span()));
    if vector_end > 0 && (prev_all.is_empty() || next_all.is_empty()) {
        // The 32-byte groups need both fields; a missing one fails the execute.
        return Err(VicError::Deinterlace);
    }
    let byte = |buffer: &[u8], index: usize| buffer.get(index).copied().unwrap_or(0);
    for offset in (start..data.len).step_by(field_size * 2) {
        let reference = (offset - start) >> 1;
        let other = if is_top_field {
            offset - field_size
        } else {
            offset + field_size
        };
        for x in (0..vector_end).step_by(32) {
            if native_group_with_tier(
                &mut data.data,
                prev_all,
                next_all,
                offset + x,
                reference + x,
                other + x,
                tier,
            ) {
                continue;
            }
            // A partial allocation or overlapping fields retain byte-by-byte
            // behavior rather than performing an invalid or reordered load.
            for x in x..x + 32 {
                let (p, n) = (byte(prev_all, reference + x), byte(next_all, reference + x));
                let value = if p == n {
                    p
                } else {
                    byte(&data.data, other + x)
                };
                if let Some(out) = data.data.get_mut(offset + x) {
                    *out = value;
                }
            }
        }
        for x in vector_end..width {
            let p = *prev.get(reference + x).ok_or(VicError::Deinterlace)?;
            let n = *next.get(reference + x).ok_or(VicError::Deinterlace)?;
            if offset + x >= data.len {
                return Err(VicError::Deinterlace);
            }
            data.data[offset + x] = if n != p {
                *data.data[..data.len]
                    .get(other + x)
                    .ok_or(VicError::Deinterlace)?
            } else {
                p
            };
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum NativeTier {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Sse41,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

fn native_tier() -> NativeTier {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return NativeTier::Avx2;
        }
        if std::is_x86_feature_detected!("sse4.1") {
            return NativeTier::Sse41;
        }
    }
    NativeTier::Scalar
}

fn native_group_with_tier(
    data: &mut [u8],
    prev: &[u8],
    next: &[u8],
    offset: usize,
    reference: usize,
    other: usize,
    tier: NativeTier,
) -> bool {
    let fits = |at: usize, len: usize| at.checked_add(32).is_some_and(|end| end <= len);
    if !fits(offset, data.len())
        || !fits(other, data.len())
        || !fits(reference, prev.len())
        || !fits(reference, next.len())
        || offset.abs_diff(other) < 32
    {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: all 32-byte allocation ranges are validated above; the
        // current field and output do not overlap. The tier is CPUID checked.
        unsafe {
            let out = data.as_mut_ptr().add(offset);
            let bob = data.as_ptr().add(other);
            let prev = prev.as_ptr().add(reference);
            let next = next.as_ptr().add(reference);
            match tier {
                NativeTier::Avx2 => motion_group_avx2(out, bob, prev, next),
                NativeTier::Sse41 => motion_group_sse41(out, bob, prev, next),
                NativeTier::Scalar => return false,
            }
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn motion_group_avx2(out: *mut u8, bob: *const u8, prev: *const u8, next: *const u8) {
    use std::arch::x86_64::*;
    // SAFETY: caller validates four 32-byte ranges and AVX2 support.
    unsafe {
        let prev = _mm256_loadu_si256(prev.cast());
        let next = _mm256_loadu_si256(next.cast());
        let bob = _mm256_loadu_si256(bob.cast());
        let equal = _mm256_cmpeq_epi8(prev, next);
        _mm256_storeu_si256(out.cast(), _mm256_blendv_epi8(bob, prev, equal));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn motion_group_sse41(out: *mut u8, bob: *const u8, prev: *const u8, next: *const u8) {
    use std::arch::x86_64::*;
    // Two 16-byte groups give the same 32-byte groups as the AVX2 path, so the
    // result does not depend on the host. The remaining bytes use checked
    // spans.
    for x in [0, 16] {
        // SAFETY: caller validates four 32-byte ranges and SSE4.1 support.
        unsafe {
            let prev = _mm_loadu_si128(prev.add(x).cast());
            let next = _mm_loadu_si128(next.add(x).cast());
            let bob = _mm_loadu_si128(bob.add(x).cast());
            let equal = _mm_cmpeq_epi8(prev, next);
            _mm_storeu_si128(out.add(x).cast(), _mm_blendv_epi8(bob, prev, equal));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::BufferPool;

    fn bytes(backing: usize, len: usize, seed: u8) -> Rented<u8> {
        let mut pool = BufferPool::default();
        let mut buffer = pool.rent(backing).unwrap();
        buffer.len = len;
        for (i, b) in buffer.data.iter_mut().enumerate() {
            *b = seed.wrapping_add((i * 17 + i / 13) as u8);
        }
        buffer
    }

    fn tiers() -> Vec<NativeTier> {
        let mut tiers = vec![NativeTier::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("sse4.1") {
                tiers.push(NativeTier::Sse41);
            }
            if std::is_x86_feature_detected!("avx2") {
                tiers.push(NativeTier::Avx2);
            }
        }
        tiers
    }

    #[test]
    fn motion_adaptive_tiers_select_weave_or_bob_and_keep_tail() {
        let prev = bytes(192, 192, 53);
        let mut next = bytes(192, 192, 53);
        for x in (0..192).step_by(3) {
            next.data[x] ^= 0x80;
        }
        for is_top in [false, true] {
            for tier in tiers() {
                let mut data = bytes(384, 384, 173);
                let mut expected = data.data.clone();
                let start = if is_top { 96 } else { 0 };
                for offset in (start..384).step_by(192) {
                    let reference = (offset - start) / 2;
                    let other = if is_top { offset - 96 } else { offset + 96 };
                    for x in 0..71 {
                        expected[offset + x] =
                            if prev.data[reference + x] == next.data[reference + x] {
                                prev.data[reference + x]
                            } else {
                                data.data[other + x]
                            };
                    }
                }
                motion_adaptive_with_tier(
                    &mut data,
                    Some(&prev),
                    Some(&next),
                    71,
                    96,
                    is_top,
                    tier,
                )
                .unwrap();
                assert_eq!(data.data, expected);
            }
        }
    }

    #[test]
    fn motion_adaptive_dispatch_reads_tail_before_checked_error() {
        let prev = bytes(64, 16, 53);
        let mut next = bytes(64, 16, 53);
        next.data[7] ^= 0x80;
        let mut data = bytes(128, 128, 173);
        let before = data.data.clone();
        assert!(matches!(
            motion_adaptive(&mut data, Some(&prev), Some(&next), 47, 64, true),
            Err(VicError::Deinterlace)
        ));
        for (x, &original) in before.iter().enumerate().take(32) {
            assert_eq!(
                data.data[64 + x],
                if x == 7 { original } else { prev.data[x] }
            );
        }
        assert_eq!(&data.data[96..], &before[96..]);
    }

    #[test]
    fn motion_adaptive_partial_allocation_and_overlap_stay_scalar() {
        for tier in tiers() {
            let prev = bytes(9, 9, 53);
            let next = bytes(9, 9, 53);
            let mut data = bytes(33, 32, 173);
            let before = data.data.clone();
            motion_adaptive_with_tier(&mut data, Some(&prev), Some(&next), 32, 32, false, tier)
                .unwrap();
            assert_eq!(&data.data[..9], prev.span());
            assert!(data.data[9..32].iter().all(|&b| b == 0));
            assert_eq!(data.data[32], before[32]);

            let prev = bytes(64, 64, 53);
            let next = bytes(64, 64, 54);
            let mut data = bytes(48, 48, 173);
            let first = data.data[..16].to_vec();
            motion_adaptive_with_tier(&mut data, Some(&prev), Some(&next), 32, 16, true, tier)
                .unwrap();
            assert_eq!(&data.data[16..32], first);
            assert_eq!(&data.data[32..48], first);
        }
    }
}
