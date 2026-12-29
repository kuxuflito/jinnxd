use super::super::{Abi, CompileError, NativeAssembler};
use super::encoding::{RSP, Size};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};

// Resource bound for corrupt artifacts and pathological allocator output. Valid native frames stay
// within this limit.
pub(super) const MAX_FRAME: u32 = 1024 * 1024;

pub(super) fn checked(frame: u32) -> Result<u32, CompileError> {
    if frame > MAX_FRAME {
        return Err(CompileError::Allocation(
            "native frame exceeds 1 MiB bound".into(),
        ));
    }
    Ok(frame)
}

/// Allocate an entry frame after reading each intervening stack page.
/// System V and Windows entries take arguments in RDI/RSI or RCX/RDX. RAX is
/// the unwritten return value; R10/R11 are initialized after this prologue.
/// Guest context homes and lazy flags are materialized by the body, so none
/// are live in these scratch registers. Restore RCX before reading arguments.
/// MOV, LEA and LOOP preserve the incoming flags until the existing SUB.
pub(super) fn allocate(asm: &mut NativeAssembler, frame: u32) -> usize {
    if frame > 4096 {
        let pages = (frame - 1) / 4096;
        let probe = asm.new_dynamic_label();
        dynasm!(asm; .arch x64
            ; mov r11, rcx
            ; mov ecx, DWORD pages as i32
            ; mov r10, rsp
            ; =>probe
            ; lea r10, [r10 - 4096]
            ; mov eax, DWORD [r10]
            ; loop =>probe
            ; mov rcx, r11
        );
    }
    if frame != 0 {
        super::encoding::reserve_stack(asm, frame);
    }
    asm.offset().0
}

/// The width depends only on the SUB immediate (byte or dword) and on whether
/// the probe loop is present, whose count and step are dwords. Derive the
/// three widths once with the body encoder, avoiding assembler allocation for
/// each ordinary unit's metadata and artifact validation.
pub(super) fn allocation_end(frame: u32) -> usize {
    if frame == 0 {
        return 0;
    }
    static WIDTHS: std::sync::OnceLock<[usize; 3]> = std::sync::OnceLock::new();
    let widths = WIDTHS.get_or_init(|| {
        [16, 4096, 8192].map(|frame| allocate(&mut NativeAssembler::new(0), frame))
    });
    widths[if frame > 4096 {
        2
    } else {
        usize::from(i8::try_from(frame).is_err())
    }]
}

/// Native cache import validates the entire executable prologue, including the
/// probe count and branch, before publishing code from an artifact.
pub(super) fn allocation_bytes(frame: u32) -> Result<Vec<u8>, CompileError> {
    let mut asm = NativeAssembler::new(0);
    allocate(&mut asm, frame);
    asm.finalize().map_err(CompileError::Assembly)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Save {
    pub register: u8,
    pub vector: bool,
    pub offset: u32,
    pub end: usize,
}
fn registers(abi: Abi, base: u32, used: u32) -> Vec<Save> {
    let mut saves = Vec::new();
    let mut offset = base;
    for register in [3, 5, 6, 7, 12, 13, 14, 15] {
        if (matches!(abi, Abi::Windows) || !matches!(register, 6 | 7))
            && used & (1 << register) != 0
        {
            saves.push(Save {
                register,
                vector: false,
                offset,
                end: 0,
            });
            offset += 8;
        }
    }
    if matches!(abi, Abi::Windows) {
        for register in 6..16 {
            if used & (1 << (16 + register)) != 0 {
                offset = (offset + 15) & !15;
                saves.push(Save {
                    register,
                    vector: true,
                    offset,
                    end: 0,
                });
                offset += 16;
            }
        }
    }
    saves
}
/// First free byte after the actual ABI-preserved register set.
pub(super) fn end(abi: Abi, base: u32, used: u32) -> u32 {
    registers(abi, base, used)
        .last()
        .map_or(base, |save| save.offset + if save.vector { 16 } else { 8 })
}
/// Spills follow used saves; retain the caller's stack alignment convention.
pub(super) fn spill_base(abi: Abi, call_area: u32, used: u32) -> u32 {
    call_area + ((end(abi, call_area, used) - call_area + 15) & !15)
}
pub(super) fn save(asm: &mut NativeAssembler, abi: Abi, base: u32, used: u32) -> Vec<Save> {
    let mut saves = registers(abi, base, used);
    for save in &mut saves {
        let register = save.register;
        let offset = save.offset as i32;
        if save.vector {
            super::encoding::store_vector(asm, RSP, offset, register);
        } else {
            super::encoding::store(asm, Size::Qword, RSP, offset, register);
        }
        save.end = asm.offset().0;
    }
    saves
}
pub(super) fn restore(asm: &mut NativeAssembler, abi: Abi, base: u32, used: u32) {
    for save in registers(abi, base, used).into_iter().rev() {
        let register = save.register;
        let offset = save.offset as i32;
        if save.vector {
            super::encoding::load_vector(asm, register, RSP, offset);
        } else {
            super::encoding::load(asm, Size::Qword, register, RSP, offset);
        }
    }
}
pub(super) fn description(abi: Abi, base: u32, used: u32, frame: u32) -> Vec<Save> {
    let mut asm = NativeAssembler::new(0);
    allocate(&mut asm, frame);
    save(&mut asm, abi, base, used)
}

pub(super) fn include_place(used: &mut u32, place: super::backend::Place) {
    use super::backend::Place;
    match place {
        Place::Register(r) => *used |= 1 << r,
        Place::VectorRegister(r) => *used |= 1 << (16 + r),
        Place::VectorStack(_) | Place::Stack(_) => {}
    }
}
#[cfg(test)]
mod probe_tests {
    use super::*;

    #[test]
    fn stack_probe_loop_reads_each_page_in_order() {
        for frame in [4112, 8192, 65536, MAX_FRAME - 1, MAX_FRAME] {
            let mut asm = NativeAssembler::new(0);
            let end = allocate(&mut asm, frame);
            let bytes = asm.finalize().unwrap();
            assert_eq!(end, bytes.len());
            assert_eq!(end, allocation_end(frame));
            assert_eq!(&bytes[..3], &[0x49, 0x89, 0xcb]); // MOV R11, RCX.
            assert_eq!(bytes[3], 0xb9); // MOV ECX, count.
            let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            assert!(count > 0);
            assert_eq!(&bytes[8..11], &[0x49, 0x89, 0xe2]); // MOV R10, RSP.
            assert_eq!(&bytes[11..14], &[0x4d, 0x8d, 0x92]); // LEA R10, [R10+disp32].
            let step = i32::from_le_bytes(bytes[14..18].try_into().unwrap());
            assert_eq!(&bytes[18..21], &[0x41, 0x8b, 0x02]); // MOV EAX, [R10].
            assert_eq!(bytes[21], 0xe2); // LOOP rel8.
            assert_eq!(23_i32 + i32::from(bytes[22] as i8), 11);
            assert_eq!(&bytes[23..26], &[0x4c, 0x89, 0xd9]); // MOV RCX, R11.
            assert_eq!(&bytes[26..29], &[0x48, 0x81, 0xec]); // SUB RSP, frame.
            assert_eq!(u32::from_le_bytes(bytes[29..33].try_into().unwrap()), frame);
            let reads: Vec<_> = (1..=count)
                .map(|page| i64::from(page) * i64::from(step))
                .collect();
            let expected: Vec<_> = (1..=((frame - 1) / 4096))
                .map(|page| -i64::from(page * 4096))
                .collect();
            assert_eq!(reads, expected);
            assert!(i64::from(frame) + reads.last().unwrap() <= 4096);
            assert!(end < 256);
        }
    }

    #[test]
    fn stack_frame_cap_rejects_unrepresentable_requests() {
        for frame in [0, 16, 4096, MAX_FRAME] {
            assert_eq!(checked(frame).unwrap(), frame);
        }
        assert!(checked(MAX_FRAME + 1).is_err());
        assert!(checked(u32::MAX).is_err());
        for frame in [0, 8, 127, 128, 4096] {
            let bytes = allocation_bytes(frame).unwrap();
            assert_eq!(allocation_end(frame), bytes.len());
            match frame {
                0 => assert!(bytes.is_empty()),
                1..128 => assert_eq!(bytes, [0x48, 0x83, 0xec, frame as u8]),
                _ => {
                    assert_eq!(bytes.len(), 7);
                    assert_eq!(u32::from_le_bytes(bytes[3..7].try_into().unwrap()), frame);
                }
            }
        }
    }
}
