pub(super) mod cache;
pub(super) mod inputs;
use super::{
    super::{Abi, NativeAssembler, register_offset},
    a32,
};
use crate::x86_64::compiler::encoding::{self, Arithmetic, Condition, R11, RCX, Size};
use crate::{
    a64::{A64State, FPCR_MASK, FPSR_MASK, Nzcv},
    guest::{
        A32Status, ExecutionMode, GuestState,
        a32::system::System,
        system::{PMUSERENR_EL0, SystemInstruction},
    },
};
use dynasmrt::{DynamicLabel, DynasmApi, dynasm, x64::Rq};
use std::mem::offset_of;

pub(super) fn supported(value: SystemInstruction) -> bool {
    match value {
        SystemInstruction::Register {
            id, write: false, ..
        } => matches!(
            id,
            0xd801
                | 0xd807
                | PMUSERENR_EL0
                | 0xda10
                | 0xde82
                | 0xde83
                | 0xde85
                | 0xdf00
                | 0xdf01
                | 0xdf02
        ),
        SystemInstruction::Register {
            id, write: true, ..
        } => matches!(id, 0xda10 | 0xde82 | 0xde85),
        SystemInstruction::Cache { .. } => true,
    }
}
pub(super) fn supported_a32(value: System) -> bool {
    matches!(
        value,
        System::ReadTls { .. }
            | System::WriteTls(_)
            | System::ReadStatus(_)
            | System::WriteStatus(_)
            | System::ReadFpStatus(_)
            | System::WriteFpStatus(_)
            | System::ReadCounter { .. }
    )
}
fn core_flags() -> i32 {
    crate::x86_64::compiler::layout::registers(offset_of!(A64State, nzcv))
}
fn fp_flags() -> i32 {
    a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, fp_nzcv))
}
fn flags_read(asm: &mut NativeAssembler, base: i32) {
    dynasm!(asm; .arch x64; xor eax, eax);
    for (field, bit) in [
        (offset_of!(Nzcv, negative), 31),
        (offset_of!(Nzcv, zero), 30),
        (offset_of!(Nzcv, carry), 29),
        (offset_of!(Nzcv, overflow), 28),
    ] {
        let offset = base + field as i32;
        encoding::load(asm, Size::Byte, RCX, R11, offset);
        dynasm!(asm; .arch x64; shl ecx, bit; or eax, ecx);
    }
}
fn flags_write(asm: &mut NativeAssembler, base: i32) {
    for (field, bit) in [
        (offset_of!(Nzcv, negative), 31),
        (offset_of!(Nzcv, zero), 30),
        (offset_of!(Nzcv, carry), 29),
        (offset_of!(Nzcv, overflow), 28),
    ] {
        let offset = base + field as i32;
        dynasm!(asm; .arch x64; bt eax, bit);
        encoding::set_memory(asm, Condition::Below, encoding::Address::based(R11, offset));
    }
}
pub(super) fn uses_helper(value: SystemInstruction) -> bool {
    matches!(
        value,
        SystemInstruction::Cache {
            id: 0x5ba1 | 0x5ba9,
            ..
        } | SystemInstruction::Register {
            id: 0xdf00..=0xdf02,
            write: false,
            ..
        }
    )
}
pub(super) fn uses_helper_a32(value: System) -> bool {
    matches!(value, System::ReadCounter { .. })
}
pub(super) fn emit(
    asm: &mut NativeAssembler,
    value: SystemInstruction,
    pc: u64,
    abi: Abi,
    failure: DynamicLabel,
    trap: &super::native::TrapMarker,
    commit_next: bool,
) {
    if let SystemInstruction::Cache { id, register } = value {
        cache::emit(asm, id, register, pc, abi, failure, trap);
        return;
    }
    let SystemInstruction::Register {
        id,
        register,
        write,
    } = value
    else {
        unreachable!("non-register system operands remain pending")
    };
    if uses_helper(value) {
        inputs::emit_a64(asm, id == 0xdf00, register, pc, abi, failure, commit_next);
        return;
    }
    let offset = match id {
        0xde82 => a32::relative(offset_of!(GuestState, tpidr_el0)),
        0xde83 => crate::x86_64::compiler::layout::registers(offset_of!(A64State, tpidrro_el0)),
        0xde85 => a32::relative(offset_of!(GuestState, tpidr2_el0)),
        _ => 0,
    };
    if write {
        if register == 31 {
            dynasm!(asm; .arch x64; xor eax, eax);
        } else {
            let source = register_offset(register);
            encoding::load(asm, Size::Qword, encoding::RAX, R11, source);
        }
        match id {
            0xda10 if super::flags::context_enabled() => {
                dynasm!(asm; .arch x64; shr eax, 28);
                super::flags::pack_nibble_eax(asm);
                let offset = super::flags::OFFSET;
                encoding::store(asm, Size::Dword, R11, offset, encoding::RAX);
            }
            0xda10 => flags_write(asm, core_flags()),
            0xde82 | 0xde85 => encoding::store(asm, Size::Qword, R11, offset, encoding::RAX),
            _ => unreachable!("unsupported system write"),
        }
    } else if register != 31 {
        match id {
            0xd801 => dynasm!(asm; .arch x64; mov eax, 0x8444c004_u32 as i32),
            0xd807 => dynasm!(asm; .arch x64; mov eax, 4),
            PMUSERENR_EL0 => dynasm!(asm; .arch x64; xor eax, eax),
            0xda10 if super::flags::context_enabled() => {
                let offset = super::flags::OFFSET;
                encoding::load(asm, Size::Dword, encoding::RAX, R11, offset);
                dynasm!(asm; .arch x64; mov ecx, eax; and eax, 0xc000; shl eax, 16; mov edx, ecx; and edx, 0x100; shl edx, 21; or eax, edx; and ecx, 1; shl ecx, 28; or eax, ecx);
            }
            0xda10 => flags_read(asm, core_flags()),
            0xde82 | 0xde83 | 0xde85 => {
                encoding::load(asm, Size::Qword, encoding::RAX, R11, offset)
            }
            _ => unreachable!("unsupported system read"),
        }
        let destination = register_offset(register);
        encoding::store(asm, Size::Qword, R11, destination, encoding::RAX);
    }
}
pub(super) fn emit_a32(
    asm: &mut NativeAssembler,
    value: System,
    pc: u64,
    mode: ExecutionMode,
    abi: Abi,
    failure: DynamicLabel,
    commit_next: bool,
) {
    let tls = a32::relative(offset_of!(GuestState, tpidr_el0));
    let q = a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, q));
    let fpcr = crate::x86_64::compiler::layout::registers(A64State::FPCR_OFFSET);
    let fpsr = crate::x86_64::compiler::layout::registers(offset_of!(A64State, fpsr));
    match value {
        System::ReadTls { rt, readonly } => {
            let offset = if readonly {
                crate::x86_64::compiler::layout::registers(offset_of!(A64State, tpidrro_el0))
            } else {
                tls
            };
            encoding::load(asm, Size::Dword, encoding::RAX, R11, offset);
            if rt == 15 {
                flags_write(asm, core_flags());
            } else {
                a32::write(asm, rt, Rq::RAX);
            }
        }
        System::WriteTls(rt) => {
            a32::read(asm, rt, Rq::RAX, pc, mode);
            encoding::store(asm, Size::Qword, R11, tls, encoding::RAX);
        }
        System::ReadStatus(rt) => {
            flags_read(asm, core_flags());
            encoding::load(asm, Size::Byte, RCX, R11, q);
            dynasm!(asm; .arch x64; shl ecx, 27; or eax, ecx);
            if rt != 15 {
                let ge = a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, ge));
                encoding::load(asm, Size::Byte, RCX, R11, ge);
                dynasm!(asm; .arch x64; and ecx, 15; shl ecx, 16; or eax, ecx);
            }
            a32::write(asm, rt, Rq::RAX);
        }
        System::WriteStatus(rn) => {
            a32::read(asm, rn, Rq::RAX, pc, mode);
            flags_write(asm, core_flags());
            dynasm!(asm; .arch x64; bt eax, 27);
            encoding::set_memory(asm, Condition::Below, encoding::Address::based(R11, q));
        }
        System::ReadFpStatus(rt) => {
            flags_read(asm, fp_flags());
            if rt == 15 {
                flags_write(asm, core_flags());
            } else {
                encoding::arithmetic_load(
                    asm,
                    Arithmetic::Or,
                    Size::Dword,
                    encoding::RAX,
                    encoding::Address::based(R11, fpcr),
                );
                encoding::arithmetic_load(
                    asm,
                    Arithmetic::Or,
                    Size::Dword,
                    encoding::RAX,
                    encoding::Address::based(R11, fpsr),
                );
                a32::write(asm, rt, Rq::RAX);
            }
        }
        System::WriteFpStatus(rt) => {
            a32::read(asm, rt, Rq::RAX, pc, mode);
            flags_write(asm, fp_flags());
            dynasm!(asm; .arch x64; mov r10d, eax; and r10d, FPCR_MASK as i32; and eax, (FPSR_MASK & 0x0fff_ffff) as i32);
            encoding::store(asm, Size::Dword, R11, fpsr, encoding::RAX);
            super::fp_mode::set_fpcr(asm, 11);
        }
        System::ReadCounter { low, high } => {
            inputs::emit_a32(asm, low, high, pc, abi, failure, commit_next)
        }
    }
}
