//! The comparison of shared bytes with a host snapshot, in 32-byte vectors
//! where the processor has them, for x86-64.

use std::arch::asm;

/// Whether the `size` bytes at `source` equal those at `expected`. With AVX2,
/// ranges of at least 128 bytes use four-vector blocks whose differences
/// are ORed together and tested once; ranges of 32..128 bytes use one vector.
/// The final block may overlap its predecessor. Other ranges take 16-byte
/// SSE2 vectors and a byte tail.
///
/// # Safety
/// Both ranges stay mapped readable for the call.
#[inline]
pub(super) unsafe fn matches(source: *const u8, expected: *const u8, size: usize) -> bool {
    if size >= 32 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: the caller's ranges; AVX2 is available.
        unsafe { matches_avx2(source, expected, size) }
    } else {
        // SAFETY: the caller's ranges.
        unsafe { matches_sse2(source, expected, size) }
    }
}

/// As [`matches`], with `size >= 32`.
///
/// # Safety
/// As [`matches`]; the processor has AVX2.
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn matches_avx2(source: *const u8, expected: *const u8, size: usize) -> bool {
    let equal: u32;
    // SAFETY: every piece starts at an offset of at most `size - 128` (or
    // `size - 32` for the short loop) and stays inside both ranges. Default
    // memory effects retain the concurrently mutable guest-byte contract of
    // the parent module.
    unsafe {
        asm!(
            "xor {offset:e}, {offset:e}",
            "cmp {size}, 128",
            "jb 4f",
            "lea {last}, [{size} - 128]",
            "2:",
            "vmovdqu ymm0, [{source} + {offset}]",
            "vmovdqu ymm1, [{source} + {offset} + 32]",
            "vmovdqu ymm2, [{source} + {offset} + 64]",
            "vmovdqu ymm3, [{source} + {offset} + 96]",
            "vpxor ymm0, ymm0, [{expected} + {offset}]",
            "vpxor ymm1, ymm1, [{expected} + {offset} + 32]",
            "vpxor ymm2, ymm2, [{expected} + {offset} + 64]",
            "vpxor ymm3, ymm3, [{expected} + {offset} + 96]",
            "vpor ymm0, ymm0, ymm1",
            "vpor ymm2, ymm2, ymm3",
            "vpor ymm0, ymm0, ymm2",
            "vptest ymm0, ymm0",
            "jnz 5f",
            "cmp {offset}, {last}",
            "jae 6f",
            "add {offset}, 128",
            "cmp {offset}, {last}",
            "jbe 2b",
            "mov {offset}, {last}",
            "jmp 2b",
            "4:",
            "lea {last}, [{size} - 32]",
            "3:",
            "vmovdqu ymm0, [{source} + {offset}]",
            "vpxor ymm0, ymm0, [{expected} + {offset}]",
            "vptest ymm0, ymm0",
            "jnz 5f",
            "cmp {offset}, {last}",
            "jae 6f",
            "add {offset}, 32",
            "cmp {offset}, {last}",
            "jbe 3b",
            "mov {offset}, {last}",
            "jmp 3b",
            "5:",
            "xor {equal:e}, {equal:e}",
            "jmp 7f",
            "6:",
            "mov {equal:e}, 1",
            "7:",
            source = in(reg) source,
            expected = in(reg) expected,
            size = in(reg) size,
            offset = out(reg) _,
            last = out(reg) _,
            equal = lateout(reg) equal,
            out("ymm0") _,
            out("ymm1") _,
            out("ymm2") _,
            out("ymm3") _,
            options(nostack),
        );
    }
    vzeroupper!();
    equal != 0
}

/// As [`matches`], with 16-byte vectors for any size.
///
/// # Safety
/// As [`matches`].
unsafe fn matches_sse2(source: *const u8, expected: *const u8, size: usize) -> bool {
    let equal: u8;
    // SAFETY: unaligned SSE2 loads stay inside both ranges. The byte tail
    // never reads beyond either end. Default memory effects retain the
    // concurrently mutable guest-byte contract of the parent module.
    unsafe {
        asm!(
            "cmp {remaining}, 16",
            "jb 3f",
            "2:",
            "movdqu xmm0, [{source}]",
            "movdqu xmm1, [{expected}]",
            "pcmpeqb xmm0, xmm1",
            "pmovmskb eax, xmm0",
            "cmp eax, 65535",
            "jne 5f",
            "add {source}, 16",
            "add {expected}, 16",
            "sub {remaining}, 16",
            "cmp {remaining}, 16",
            "jae 2b",
            "3:",
            "test {remaining}, {remaining}",
            "jz 6f",
            "4:",
            "mov al, byte ptr [{source}]",
            "cmp al, byte ptr [{expected}]",
            "jne 5f",
            "inc {source}",
            "inc {expected}",
            "dec {remaining}",
            "jnz 4b",
            "6:",
            "mov {equal}, 1",
            "jmp 7f",
            "5:",
            "mov {equal}, 0",
            "7:",
            source = inout(reg) source => _,
            expected = inout(reg) expected => _,
            remaining = inout(reg) size => _,
            equal = lateout(reg_byte) equal,
            out("eax") _,
            out("xmm0") _,
            out("xmm1") _,
            options(nostack),
        );
    }
    equal != 0
}

#[cfg(test)]
mod tests {
    #[test]
    fn comparison_stays_inside_guarded_ranges() {
        let page = crate::HostMemoryLayout::query().page_size;
        let mut source = crate::ReservedMemory::new(4 * page).unwrap();
        let mut expected = crate::ReservedMemory::new(4 * page).unwrap();
        source.commit(page, 2 * page).unwrap();
        expected.commit(page, 2 * page).unwrap();
        let kernels: [unsafe fn(*const u8, *const u8, usize) -> bool; 2] =
            [super::matches, super::matches_sse2];
        for size in [
            0,
            1,
            15,
            16,
            17,
            31,
            32,
            33,
            127,
            128,
            129,
            page - 1,
            page,
            page + 1,
        ] {
            for (source_offset, expected_offset) in
                [(page, 3 * page - size), (3 * page - size, page)]
            {
                // SAFETY: both reservations retain two committed pages between
                // inaccessible guards; each extent fits and no access overlaps.
                unsafe {
                    let source = source.as_ptr().add(source_offset);
                    let expected = expected.as_ptr().add(expected_offset);
                    source.write_bytes(0x6d, size);
                    expected.write_bytes(0x6d, size);
                    for compare in kernels {
                        assert!(compare(source, expected, size));
                        if size != 0 {
                            source.add(size - 1).write(0x6c);
                            assert!(!compare(source, expected, size));
                            source.add(size - 1).write(0x6d);
                        }
                    }
                }
            }
        }
    }

    /// Compare equal ranges and mismatches against slice equality across
    /// vector length boundaries and source offsets 0..4. Short ranges check
    /// every mismatch position; larger ranges sample positions 61 bytes apart.
    #[test]
    fn matches_agrees_with_slice_equality() {
        let kernels: [unsafe fn(*const u8, *const u8, usize) -> bool; 2] =
            [super::matches, super::matches_sse2];
        let lengths = (0..=300).chain([511, 512, 513, 4095, 4096, 4097]);
        for (size, matches) in lengths.flat_map(|size| kernels.map(|kernel| (size, kernel))) {
            let expected: Vec<u8> = (0..size).map(|index| (index * 7 % 251) as u8).collect();
            let mut storage = vec![0u8; size + 4];
            for alignment in 0..4 {
                let source = &mut storage[alignment..alignment + size];
                source.copy_from_slice(&expected);
                let differences = (0..size).filter(|index| size < 600 || index % 61 == 0);
                for position in std::iter::once(None).chain(differences.map(Some)) {
                    if let Some(position) = position {
                        source[position] ^= 0x10;
                    }
                    // SAFETY: both ranges are host storage of `size` bytes.
                    let found = unsafe { matches(source.as_ptr(), expected.as_ptr(), size) };
                    assert_eq!(
                        found,
                        *source == expected[..],
                        "{size} {alignment} {position:?}"
                    );
                    if let Some(position) = position {
                        source[position] ^= 0x10;
                    }
                }
            }
        }
    }
}
