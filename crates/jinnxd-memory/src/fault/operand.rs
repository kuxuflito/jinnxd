//! The memory operand of a faulting generated guest access, for a general
//! protection fault, which reports no fault address.
//!
//! Generated guest accesses (`jinnxd-cpu`'s `encoding::guest_access`, locked
//! exclusive and atomic forms) use legacy encodings: prefixes, an optional REX
//! prefix, a one-byte opcode or one in the 0F, 0F38 or 0F3A maps, then ModRM
//! with optional SIB and displacement. Their address is `[base + index *
//! scale + displacement]`, with the GS segment under the Linux System V
//! convention. Any other encoding is not decoded, and its fault keeps the host
//! crash path.

/// General registers in x86 encoding order: RAX, RCX, RDX, RBX, RSP, RBP,
/// RSI, RDI, R8 to R15.
pub(super) type Registers = [u64; 16];

/// The decoded memory operand.
#[derive(Debug, PartialEq)]
pub(super) struct Operand {
    /// The effective address, without the segment base.
    pub(super) address: u64,
    /// Whether the GS segment base is added to it.
    pub(super) guest_segment: bool,
}

const GS: u8 = 0x65;
const ADDRESS_SIZE: u8 = 0x67;
/// Prefixes that do not change the effective address.
const IGNORED: [u8; 8] = [0x66, 0xf0, 0xf2, 0xf3, 0x26, 0x2e, 0x36, 0x3e];
/// The longest x86 instruction.
pub(super) const LONGEST: usize = 15;

/// Decodes the memory operand of the instruction starting `code`, given the
/// registers it ran with. None for an encoding generated guest accesses do
/// not use, a register operand or a RIP-relative address.
pub(super) fn decode(code: &[u8], registers: &Registers) -> Option<Operand> {
    let mut bytes = code.iter().copied().take(LONGEST);
    let mut guest_segment = false;
    let mut address_size_32 = false;
    let mut byte = bytes.next()?;
    loop {
        match byte {
            GS => guest_segment = true,
            ADDRESS_SIZE => address_size_32 = true,
            _ if IGNORED.contains(&byte) => {}
            _ => break,
        }
        byte = bytes.next()?;
    }
    let rex = if byte & 0xf0 == 0x40 {
        let rex = byte;
        byte = bytes.next()?;
        rex
    } else {
        0
    };
    match byte {
        0x0f => {
            byte = bytes.next()?;
            if matches!(byte, 0x38 | 0x3a) {
                bytes.next()?;
            }
        }
        // VEX and EVEX prefixes, FS, and the forms whose memory operand has
        // no ModRM (moffs and string instructions).
        0xc4 | 0xc5 | 0x62 | 0x64 | 0xa0..=0xa7 | 0xaa..=0xaf => return None,
        _ => {}
    }
    let modrm = bytes.next()?;
    let mode = modrm >> 6;
    if mode == 3 {
        return None;
    }
    let register = |number: u8| registers[usize::from(number)];
    let rex_bit = |bit: u8| (rex >> bit) & 1;
    let mut address = 0u64;
    let base_number = if modrm & 7 == 4 {
        let sib = bytes.next()?;
        let index = (sib >> 3) & 7 | rex_bit(1) << 3;
        if index != 4 {
            address = register(index) << (sib >> 6);
        }
        let base = sib & 7;
        // Mode 0 with base 5 has a 32-bit displacement and no base.
        (mode != 0 || base != 5).then_some(base | rex_bit(0) << 3)
    } else if mode == 0 && modrm & 7 == 5 {
        // RIP-relative.
        return None;
    } else {
        Some(modrm & 7 | rex_bit(0) << 3)
    };
    if let Some(base) = base_number {
        address = address.wrapping_add(register(base));
    }
    let displacement = match (mode, base_number) {
        (1, _) => i64::from(bytes.next()? as i8),
        (2, _) | (0, None) => {
            let mut word = [0; 4];
            for byte in &mut word {
                *byte = bytes.next()?;
            }
            i64::from(i32::from_le_bytes(word))
        }
        _ => 0,
    };
    address = address.wrapping_add_signed(displacement);
    if address_size_32 {
        address &= u64::from(u32::MAX);
    }
    Some(Operand {
        address,
        guest_segment,
    })
}

/// Whether every byte of `bytes` at `address` is a canonical address under
/// 4-level paging. A general protection fault of a guest access is taken
/// for a non-canonical address; with 5-level paging an address canonical
/// there but not under 4-level paging takes a page fault instead.
pub(super) fn canonical(address: u64, bytes: u8) -> bool {
    let canonical = |address: u64| ((address as i64) << 16 >> 16) as u64 == address;
    canonical(address) && canonical(address.wrapping_add(u64::from(bytes.max(1)) - 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each decoding rule on hand-encoded instructions, including forms the
    /// encoder does not emit (no base, the address-size override).
    /// `jinnxd-cpu`'s `encoding::guest_access_faults` runs every form the
    /// encoder emits through the fault handler.
    #[test]
    fn generated_access_forms_decode_their_address() {
        let mut registers = [0u64; 16];
        for (number, register) in registers.iter_mut().enumerate() {
            *register = 0x1000_0000 * (number as u64 + 1);
        }
        let value = |number: usize| registers[number];
        let cases: &[(&[u8], u64, bool)] = &[
            // mov eax, gs:[rcx]
            (&[0x65, 0x8b, 0x01], value(1), true),
            // mov rax, gs:[rcx + 0x10]
            (&[0x65, 0x48, 0x8b, 0x41, 0x10], value(1) + 0x10, true),
            // movzx eax, byte gs:[r9 - 8]
            (&[0x65, 0x41, 0x0f, 0xb6, 0x41, 0xf8], value(9) - 8, true),
            // mov word gs:[rsp + 0x1000], ax
            (
                &[0x65, 0x66, 0x89, 0x84, 0x24, 0x00, 0x10, 0x00, 0x00],
                value(4) + 0x1000,
                true,
            ),
            // mov [rbp], eax: mode 1 with a zero displacement
            (&[0x89, 0x45, 0x00], value(5), false),
            // mov rax, [r13]
            (&[0x49, 0x8b, 0x45, 0x00], value(13), false),
            // mov eax, gs:[rdx + r11 * 8 + 4]
            (
                &[0x65, 0x42, 0x8b, 0x44, 0xda, 0x04],
                value(2) + value(11) * 8 + 4,
                true,
            ),
            // mov eax, gs:[r12 + rsi * 2]
            (
                &[0x65, 0x41, 0x8b, 0x04, 0x74],
                value(12) + value(6) * 2,
                true,
            ),
            // mov eax, [rcx * 4 + 0x20]: no base
            (
                &[0x8b, 0x04, 0x8d, 0x20, 0x00, 0x00, 0x00],
                value(1) * 4 + 0x20,
                false,
            ),
            // movd xmm0, gs:[rbx]
            (&[0x65, 0x66, 0x0f, 0x6e, 0x03], value(3), true),
            // movdqu xmm9, gs:[rdi + 0x7f]
            (
                &[0x65, 0xf3, 0x44, 0x0f, 0x6f, 0x4f, 0x7f],
                value(7) + 0x7f,
                true,
            ),
            // lock cmpxchg gs:[r8], rdx
            (&[0x65, 0xf0, 0x49, 0x0f, 0xb1, 0x10], value(8), true),
            // pinsrd xmm1, gs:[rax], 2: a 0F3A opcode with an immediate
            (&[0x65, 0x66, 0x0f, 0x3a, 0x22, 0x08, 0x02], value(0), true),
            // mov gs:[rcx], sil: a REX prefix with no bits
            (&[0x65, 0x40, 0x88, 0x31], value(1), true),
            // mov eax, [r15d]: the address-size override truncates
            (
                &[0x67, 0x41, 0x8b, 0x07],
                value(15) & u64::from(u32::MAX),
                false,
            ),
            // mov eax, [r9 + 0x20]: SIB base 5 in mode 0 has no base, even
            // with REX.B
            (
                &[0x43, 0x8b, 0x04, 0x0d, 0x20, 0x00, 0x00, 0x00],
                value(9) + 0x20,
                false,
            ),
        ];
        for (code, address, guest_segment) in cases {
            assert_eq!(
                decode(code, &registers),
                Some(Operand {
                    address: *address,
                    guest_segment: *guest_segment,
                }),
                "{code:02x?}"
            );
        }
        // A register operand, a RIP-relative address and a VEX encoding.
        for code in [
            &[0x8b, 0xc1][..],
            &[0x8b, 0x05, 0, 0, 0, 0],
            &[0xc5, 0xfa, 0x6f, 0x01],
        ] {
            assert_eq!(decode(code, &registers), None, "{code:02x?}");
        }
    }
}
