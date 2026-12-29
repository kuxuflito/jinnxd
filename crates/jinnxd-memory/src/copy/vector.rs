//! The copy between disjoint ranges: glibc's vector paths (see the parent
//! module), for x86-64.

use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

/// Whether a copy of `len` bytes reaches glibc's `x86_non_temporal_threshold`,
/// from which stores bypass the cache: three quarters of the last-level
/// cache, read once. Only copies of at least glibc's minimum threshold,
/// 0x4040 bytes, ask.
#[inline]
fn streams(len: usize) -> bool {
    /// The threshold; zero until the first ask.
    static THRESHOLD: AtomicUsize = AtomicUsize::new(0);
    #[cold]
    #[inline(never)]
    fn first(len: usize) -> bool {
        let threshold = last_level_cache().map_or(3 << 20, |bytes| bytes / 4 * 3);
        THRESHOLD.store(threshold, Ordering::Relaxed);
        len >= threshold
    }
    match THRESHOLD.load(Ordering::Relaxed) {
        0 => first(len),
        threshold => len >= threshold,
    }
}

/// The size of the largest cache CPUID's deterministic cache parameters
/// report (leaf 4 on Intel, 0x8000_001D on AMD).
fn last_level_cache() -> Option<usize> {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    // SAFETY: CPUID is available on every x86-64 processor.
    let vendor = unsafe { __cpuid(0) };
    let leaf = if vendor.ebx == u32::from_le_bytes(*b"Auth") {
        // SAFETY: as above.
        let extended = unsafe { __cpuid(0x8000_0000) }.eax;
        (extended >= 0x8000_001D).then_some(0x8000_001D)?
    } else {
        (vendor.eax >= 4).then_some(4)?
    };
    (0..16)
        .map_while(|index| {
            // SAFETY: as above; `leaf` is within the reported range.
            let cache = unsafe { __cpuid_count(leaf, index) };
            (cache.eax & 0x1f != 0).then(|| {
                let ways = (cache.ebx >> 22) as usize + 1;
                let partitions = ((cache.ebx >> 12) & 0x3ff) as usize + 1;
                let line = (cache.ebx & 0xfff) as usize + 1;
                ways * partitions * line * (cache.ecx as usize + 1)
            })
        })
        .max()
}

/// Bytes moved per iteration of the loop.
const BLOCK: usize = 128;

/// One assembly block that loads pieces at offsets from the start and from
/// the end of the source into the registers given, then stores them at the
/// same places of the destination, as glibc's first-and-last moves. The
/// pieces may overlap; their union is the whole range.
macro_rules! ends {
    ($source:ident, $destination:ident, $len:ident, $load:literal, $store:literal,
     [$($front:tt @ $from:literal),*], [$($back:tt @ $to:literal),*]) => {
        // SAFETY: the caller's ranges contain every piece.
        unsafe {
            std::arch::asm!(
                $(concat!($load, " ", $front, ", [{s} + ", $from, "]"),)*
                $(concat!($load, " ", $back, ", [{e} - ", $to, "]"),)*
                $(concat!($store, " [{d} + ", $from, "], ", $front),)*
                $(concat!($store, " [{f} - ", $to, "], ", $back),)*
                s = in(reg) $source,
                d = in(reg) $destination,
                e = in(reg) $source.add($len),
                f = in(reg) $destination.add($len),
                $(out($front) _,)*
                $(out($back) _,)*
                options(nostack, preserves_flags),
            )
        }
    };
}

/// Copies `len` bytes. Copies of fewer than 32 bytes are inline; longer
/// ones call the vector copy chosen for the processor on the first call, as
/// glibc's IFUNC resolves `memcpy`.
///
/// # Safety
/// Both ranges are valid for the call and do not overlap.
#[inline]
pub(super) unsafe fn copy(source: *const u8, destination: *mut u8, len: usize) {
    if len < 32 {
        // SAFETY: the caller's contract.
        unsafe { copy_short(source, destination, len) }
    } else {
        // SAFETY: `VECTORS` only ever holds a `VectorCopy`.
        let vectors: VectorCopy = unsafe { std::mem::transmute(VECTORS.load(Ordering::Relaxed)) };
        // SAFETY: the caller's contract, with `len >= 32`.
        unsafe { vectors(source, destination, len) }
    }
}

/// A copy of 32 bytes or more, with [`copy`]'s contract.
type VectorCopy = unsafe fn(*const u8, *mut u8, usize);

/// The vector copy for this processor: [`resolve`] until the first call.
static VECTORS: AtomicPtr<()> = AtomicPtr::new(resolve as VectorCopy as *mut ());

/// Chooses the vector copy, with AVX where the processor has it, and copies.
///
/// # Safety
/// As [`copy`], with `len >= 32`.
unsafe fn resolve(source: *const u8, destination: *mut u8, len: usize) {
    let vectors: VectorCopy = if std::is_x86_feature_detected!("avx") {
        copy_avx
    } else {
        copy_sse2
    };
    VECTORS.store(vectors as *mut (), Ordering::Relaxed);
    // SAFETY: the caller's contract; `copy_avx` only where AVX is available.
    unsafe { vectors(source, destination, len) }
}

/// glibc's copies of 32 bytes or more with 32-byte vectors: a first and a
/// last piece of up to 128 bytes each, or the loop.
///
/// # Safety
/// As [`copy`], with `len >= 32`.
#[target_feature(enable = "avx")]
unsafe fn copy_avx(source: *const u8, destination: *mut u8, len: usize) {
    let (s, d) = (source, destination);
    match len {
        ..=64 => ends!(s, d, len, "vmovdqu", "vmovdqu", ["ymm0" @ 0], ["ymm1" @ 32]),
        65..=128 => ends!(
            s, d, len, "vmovdqu", "vmovdqu",
            ["ymm0" @ 0, "ymm1" @ 32],
            ["ymm2" @ 64, "ymm3" @ 32]
        ),
        129..=256 => ends!(
            s, d, len, "vmovdqu", "vmovdqu",
            ["ymm0" @ 0, "ymm1" @ 32, "ymm2" @ 64, "ymm3" @ 96],
            ["ymm4" @ 128, "ymm5" @ 96, "ymm6" @ 64, "ymm7" @ 32]
        ),
        // The loop clears the upper halves itself, so that this is a tail
        // call.
        // SAFETY: the caller's contract.
        _ => return unsafe { loop_avx(s, d, len, len >= 0x4040 && streams(len)) },
    }
    vzeroupper!();
}

/// As [`copy_avx`], with 16-byte vectors.
///
/// # Safety
/// As [`copy`], with `len >= 32`.
unsafe fn copy_sse2(source: *const u8, destination: *mut u8, len: usize) {
    let (s, d) = (source, destination);
    match len {
        ..=64 => ends!(
            s, d, len, "movdqu", "movdqu",
            ["xmm0" @ 0, "xmm1" @ 16],
            ["xmm2" @ 32, "xmm3" @ 16]
        ),
        65..=128 => ends!(
            s, d, len, "movdqu", "movdqu",
            ["xmm0" @ 0, "xmm1" @ 16, "xmm2" @ 32, "xmm3" @ 48],
            ["xmm4" @ 64, "xmm5" @ 48, "xmm6" @ 32, "xmm7" @ 16]
        ),
        129..=256 => ends!(
            s, d, len, "movdqu", "movdqu",
            ["xmm0" @ 0, "xmm1" @ 16, "xmm2" @ 32, "xmm3" @ 48,
             "xmm4" @ 64, "xmm5" @ 80, "xmm6" @ 96, "xmm7" @ 112],
            ["xmm8" @ 128, "xmm9" @ 112, "xmm10" @ 96, "xmm11" @ 80,
             "xmm12" @ 64, "xmm13" @ 48, "xmm14" @ 32, "xmm15" @ 16]
        ),
        // SAFETY: the caller's contract.
        _ => unsafe { loop_sse2(s, d, len, len >= 0x4040 && streams(len)) },
    }
}

/// glibc's `L(more_8x_vec)`: the first 32 and the last 128 bytes, and the
/// aligned 128-byte blocks from the first 32-byte boundary of the
/// destination; `$ends` moves the pieces, `$body` runs the loop.
macro_rules! copy_loop {
    ($source:ident, $destination:ident, $len:ident, $streaming:ident, $body:ident, $ends:expr) => {{
        let (s, d, len, streaming) = ($source, $destination, $len, $streaming);
        $ends;
        let head = d.addr().wrapping_neg() & 31;
        let blocks = (len - head) / BLOCK;
        // glibc copies backward when the destination is less than 256 bytes
        // past a page multiple from the source: forward, each load would
        // wait on a store to the same page offset.
        let backward = !streaming && d.addr().wrapping_sub(s.addr()) & (4096 - 256) == 0;
        let (first, step) = if backward {
            (head + (blocks - 1) * BLOCK, -(BLOCK as isize))
        } else {
            (head, BLOCK as isize)
        };
        // SAFETY: `blocks` blocks from `head` lie within the ranges, and the
        // destination address `d + head` is 32-byte aligned.
        unsafe { $body(s.add(first), d.add(first), blocks, step, streaming) };
    }};
}

/// The loop of copies of more than 256 bytes, with non-temporal stores when
/// `streaming`. It calls nothing, so it saves no registers.
///
/// # Safety
/// As [`copy`], with `len > 256`.
#[target_feature(enable = "avx")]
#[inline(never)]
unsafe fn loop_avx(source: *const u8, destination: *mut u8, len: usize, streaming: bool) {
    copy_loop!(
        source,
        destination,
        len,
        streaming,
        body_avx,
        ends!(
            source, destination, len, "vmovdqu", "vmovdqu",
            ["ymm0" @ 0],
            ["ymm1" @ 128, "ymm2" @ 96, "ymm3" @ 64, "ymm4" @ 32]
        )
    );
    vzeroupper!();
}

/// As [`loop_avx`], with 16-byte vectors.
///
/// # Safety
/// As [`copy`], with `len > 256`.
#[inline(never)]
unsafe fn loop_sse2(source: *const u8, destination: *mut u8, len: usize, streaming: bool) {
    copy_loop!(
        source,
        destination,
        len,
        streaming,
        body_sse2,
        ends!(
            source, destination, len, "movdqu", "movdqu",
            ["xmm0" @ 0, "xmm1" @ 16],
            ["xmm2" @ 128, "xmm3" @ 112, "xmm4" @ 96, "xmm5" @ 80,
             "xmm6" @ 64, "xmm7" @ 48, "xmm8" @ 32, "xmm9" @ 16]
        )
    );
}

/// Copies of fewer than 32 bytes: a first and a last piece of the largest
/// power of two that fits, as glibc's `L(less_vec)`.
///
/// # Safety
/// As [`copy`], with `len < 32`.
#[inline(always)]
unsafe fn copy_short(s: *const u8, d: *mut u8, len: usize) {
    /// The first and the last `$bytes` bytes through general registers,
    /// `$size` naming the operand size and `$part` the register part.
    macro_rules! scalar {
        ($bytes:literal, $size:literal, $part:literal) => {
            // SAFETY: the caller's ranges contain both pieces.
            unsafe {
                std::arch::asm!(
                    concat!("mov {a", $part, "}, ", $size, " ptr [{s}]"),
                    concat!("mov {b", $part, "}, ", $size, " ptr [{e} - ", $bytes, "]"),
                    concat!("mov ", $size, " ptr [{d}], {a", $part, "}"),
                    concat!("mov ", $size, " ptr [{f} - ", $bytes, "], {b", $part, "}"),
                    s = in(reg) s,
                    d = in(reg) d,
                    e = in(reg) s.add(len),
                    f = in(reg) d.add(len),
                    a = out(reg) _,
                    b = out(reg) _,
                    options(nostack, preserves_flags),
                )
            }
        };
    }
    match len {
        16.. => ends!(s, d, len, "movdqu", "movdqu", ["xmm0" @ 0], ["xmm1" @ 16]),
        8.. => scalar!(8, "qword", ""),
        4.. => scalar!(4, "dword", ":e"),
        2.. => scalar!(2, "word", ":x"),
        // SAFETY: the caller's range contains the byte.
        1 => unsafe {
            std::arch::asm!(
                "mov {v}, byte ptr [{s}]",
                "mov byte ptr [{d}], {v}",
                s = in(reg) s,
                d = in(reg) d,
                v = out(reg_byte) _,
                options(nostack, preserves_flags),
            )
        },
        0 => {}
    }
}

/// The loop over `blocks` 128-byte blocks, `step` bytes apart, with
/// non-temporal stores and a closing fence when `streaming`.
///
/// # Safety
/// `blocks` blocks from both starts, in the direction of `step`, lie within
/// ranges as [`copy`]'s; the destination is 32-byte aligned and `step` a
/// multiple of 32, so the stores are aligned.
#[target_feature(enable = "avx")]
unsafe fn body_avx(
    source: *const u8,
    destination: *mut u8,
    blocks: usize,
    step: isize,
    streaming: bool,
) {
    macro_rules! body {
        ($store:literal, $($fence:literal)?) => {
            // SAFETY: the caller's contract.
            unsafe {
                std::arch::asm!(
                    "2:",
                    "vmovdqu {a}, [{s}]",
                    "vmovdqu {b}, [{s} + 32]",
                    "vmovdqu {c}, [{s} + 64]",
                    "vmovdqu {d}, [{s} + 96]",
                    concat!($store, " [{t}], {a}"),
                    concat!($store, " [{t} + 32], {b}"),
                    concat!($store, " [{t} + 64], {c}"),
                    concat!($store, " [{t} + 96], {d}"),
                    "add {s}, {step}",
                    "add {t}, {step}",
                    "dec {n}",
                    "jnz 2b",
                    $($fence,)?
                    s = inout(reg) source => _,
                    t = inout(reg) destination => _,
                    n = inout(reg) blocks => _,
                    step = in(reg) step,
                    a = out(ymm_reg) _,
                    b = out(ymm_reg) _,
                    c = out(ymm_reg) _,
                    d = out(ymm_reg) _,
                    options(nostack),
                )
            }
        };
    }
    if streaming {
        body!("vmovntdq", "sfence");
    } else {
        body!("vmovdqa",);
    }
}

/// As [`body_avx`], with SSE2.
///
/// # Safety
/// As [`body_avx`].
unsafe fn body_sse2(
    source: *const u8,
    destination: *mut u8,
    blocks: usize,
    step: isize,
    streaming: bool,
) {
    macro_rules! body {
        ($store:literal, $($fence:literal)?) => {
            // SAFETY: the caller's contract.
            unsafe {
                std::arch::asm!(
                    "2:",
                    "movdqu {a}, [{s}]",
                    "movdqu {b}, [{s} + 16]",
                    "movdqu {c}, [{s} + 32]",
                    "movdqu {d}, [{s} + 48]",
                    concat!($store, " [{t}], {a}"),
                    concat!($store, " [{t} + 16], {b}"),
                    concat!($store, " [{t} + 32], {c}"),
                    concat!($store, " [{t} + 48], {d}"),
                    "movdqu {a}, [{s} + 64]",
                    "movdqu {b}, [{s} + 80]",
                    "movdqu {c}, [{s} + 96]",
                    "movdqu {d}, [{s} + 112]",
                    concat!($store, " [{t} + 64], {a}"),
                    concat!($store, " [{t} + 80], {b}"),
                    concat!($store, " [{t} + 96], {c}"),
                    concat!($store, " [{t} + 112], {d}"),
                    "add {s}, {step}",
                    "add {t}, {step}",
                    "dec {n}",
                    "jnz 2b",
                    $($fence,)?
                    s = inout(reg) source => _,
                    t = inout(reg) destination => _,
                    n = inout(reg) blocks => _,
                    step = in(reg) step,
                    a = out(xmm_reg) _,
                    b = out(xmm_reg) _,
                    c = out(xmm_reg) _,
                    d = out(xmm_reg) _,
                    options(nostack),
                )
            }
        };
    }
    if streaming {
        body!("movntdq", "sfence");
    } else {
        body!("movdqa",);
    }
}

#[cfg(test)]
mod tests {
    /// Every length class and alignment copies exactly its bytes, through
    /// the short pieces, the overlapping vector moves and the loop, forward,
    /// backward (source and destination at one page offset) and streaming,
    /// with AVX and with SSE2.
    #[test]
    fn copies_exactly_the_bytes_of_every_length_class() {
        let copies: [unsafe fn(*const u8, *mut u8, usize); 2] = [super::copy, |s, d, len| {
            // SAFETY: the test's ranges, as for `copy`.
            unsafe {
                if len >= 32 {
                    super::copy_sse2(s, d, len)
                } else {
                    super::copy(s, d, len)
                }
            }
        }];
        let lengths: [usize; 23] = [
            0,
            1,
            2,
            3,
            4,
            7,
            8,
            15,
            16,
            31,
            32,
            33,
            64,
            65,
            100,
            128,
            129,
            256,
            257,
            300,
            4096,
            4129,
            24 << 20,
        ];
        for (len, copy) in lengths
            .into_iter()
            .flat_map(|len| copies.map(|copy| (len, copy)))
        {
            for (offset, distance) in [(0, 0), (3, 0), (5, 4096), (1, 4096 + 40)] {
                let gap = len.next_multiple_of(4096) + distance;
                let mut storage = vec![0u8; offset + gap + len + 4096 + 1];
                let base = storage.as_mut_ptr();
                let source: Vec<u8> = (0..len).map(|index| (index % 251) as u8 + 1).collect();
                let mut back = vec![0; len];
                // SAFETY: every range lies within the storage, which only this
                // thread accesses; the two copies' ranges do not overlap.
                unsafe {
                    let first = base.add(offset);
                    let second = first.add(gap);
                    copy(source.as_ptr(), first, len);
                    copy(first, second, len);
                    copy(second, back.as_mut_ptr(), len);
                }
                assert_eq!(back, source, "{len} {offset} {distance}");
                let untouched = [
                    &storage[..offset],
                    &storage[offset + len..offset + gap],
                    &storage[offset + gap + len..],
                ];
                assert!(
                    untouched
                        .iter()
                        .all(|bytes| bytes.iter().all(|byte| *byte == 0)),
                    "{len} {offset} {distance}"
                );
            }
        }
    }
}
