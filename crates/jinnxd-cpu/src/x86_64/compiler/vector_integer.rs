use super::super::{NativeAssembler, fp::vector_offset};
use crate::guest::{
    vector_integer::{Binary, Comparison, Logical, Operation, Traversal, Unary, VectorInteger},
    vector_permutation::VectorOperand,
};
use crate::x86_64::compiler::encoding::{self, R11};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
mod high_narrow;
mod narrowing;
mod saturation;
mod shifts;
mod widening;

pub(super) fn supported(value: VectorInteger) -> bool {
    matches!(
        value.operation,
        Operation::Binary(_)
            | Operation::Unary(_)
            | Operation::MultiplyAccumulate { .. }
            | Operation::DotProduct
            | Operation::Half { .. }
            | Operation::AbsoluteDifference { .. }
            | Operation::Compare(_)
            | Operation::MinMax { .. }
            | Operation::Logical(_)
            | Operation::Narrow(_)
            | Operation::Saturating(_)
            | Operation::Widen(_)
            | Operation::HighNarrow { .. }
            | Operation::Shift(_)
    )
}

fn offset(value: VectorOperand) -> i32 {
    vector_offset(value.register) + i32::from(value.offset)
}

fn snapshot(asm: &mut NativeAssembler, value: VectorOperand, register: u8) {
    let address = offset(value);
    if value.bytes <= 8 {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ,
            register,
            encoding::Address::based(R11, address),
        );
    } else {
        encoding::load_vector(asm, register, R11, address);
    }
}

fn lane(asm: &mut NativeAssembler, source: u8, index: u8, bytes: u8, destination: Rq) {
    super::encoding::move_vector(asm, 4, source);
    if index != 0 {
        dynasm!(asm; .arch x64; psrldq xmm4, (index * bytes) as i8);
    }
    dynasm!(asm; .arch x64; movq Rq(destination), xmm4);
    mask(asm, destination, bytes);
}

fn mask(asm: &mut NativeAssembler, register: Rq, bytes: u8) {
    match bytes {
        1 | 2 => dynasm!(asm; .arch x64; and Rq(register), (1i32 << (bytes * 8)) - 1),
        4 => {
            let register = u8::from(register);
            super::encoding::move_register(asm, false, register, register);
        }
        8 => {}
        _ => unreachable!("validated integer lane width"),
    }
}

fn sign_extend(asm: &mut NativeAssembler, register: Rq, bytes: u8) {
    if bytes != 8 {
        let register = u8::from(register);
        let size = super::encoding::Extension::of(bytes * 8);
        super::encoding::sign_extend(asm, size, true, register, register);
    }
}

fn absolute(asm: &mut NativeAssembler) {
    dynasm!(asm; .arch x64; mov rcx, rax; neg rcx; test rax, rax; cmovs rax, rcx);
}

// RAX/R8 contain the two lane inputs; R9 contains the original accumulator.
// SSE snapshots remain live until the whole destination has been constructed.
fn evaluate(asm: &mut NativeAssembler, value: VectorInteger) {
    let bytes = value.element_bytes;
    let numeric = matches!(
        value.operation,
        Operation::Half { .. }
            | Operation::AbsoluteDifference { .. }
            | Operation::Compare(_)
            | Operation::MinMax { .. }
            | Operation::Unary(Unary::Absolute)
    );
    if value.signed && numeric {
        sign_extend(asm, Rq::RAX, bytes);
        sign_extend(asm, Rq::R8, bytes);
    }
    match value.operation {
        Operation::Binary(kind) => match kind {
            Binary::Add => dynasm!(asm; .arch x64; add rax, r8),
            Binary::Subtract => dynasm!(asm; .arch x64; sub rax, r8),
            Binary::Multiply => dynasm!(asm; .arch x64; imul rax, r8),
        },
        Operation::DotProduct => {
            for _ in 0..4 {
                if value.signed {
                    dynasm!(asm; .arch x64; movsx ecx, al; movsx r10d, r8b);
                } else {
                    dynasm!(asm; .arch x64; movzx ecx, al; movzx r10d, r8b);
                }
                dynasm!(asm; .arch x64; imul ecx, r10d; add r9d, ecx; shr rax, 8; shr r8, 8);
            }
            dynasm!(asm; .arch x64; mov eax, r9d);
        }
        Operation::MultiplyAccumulate { subtract } => {
            dynasm!(asm; .arch x64; imul rax, r8);
            if subtract {
                dynasm!(asm; .arch x64; sub r9, rax; mov rax, r9);
            } else {
                dynasm!(asm; .arch x64; add rax, r9);
            }
        }
        Operation::Unary(kind) => match kind {
            Unary::Absolute => absolute(asm),
            Unary::Negate => dynasm!(asm; .arch x64; neg rax),
            Unary::PopulationCount => {
                // Byte SWAR counting avoids requiring host POPCNT.
                dynasm!(asm; .arch x64; mov ecx, eax; shr ecx, 1; and ecx, 0x55; sub eax, ecx
                    ; mov ecx, eax; shr ecx, 2; and eax, 0x33; and ecx, 0x33; add eax, ecx
                    ; mov ecx, eax; shr ecx, 4; add eax, ecx; and eax, 15);
            }
            Unary::LeadingZero | Unary::LeadingSign => {
                if matches!(kind, Unary::LeadingSign) {
                    dynasm!(asm; .arch x64; mov rcx, rax; shr rcx, (bytes * 8 - 1) as i8
                        ; neg rcx; xor rax, rcx);
                    mask(asm, Rq::RAX, bytes);
                }
                // BSR is undefined for zero, whose leading-zero count is the width.
                let zero = asm.new_dynamic_label();
                let done = asm.new_dynamic_label();
                dynasm!(asm; .arch x64; test rax, rax; jz =>zero; bsr rcx, rax
                    ; mov eax, i32::from(bytes * 8 - 1); sub rax, rcx; jmp =>done
                    ; =>zero; mov eax, i32::from(bytes * 8); =>done);
                if matches!(kind, Unary::LeadingSign) {
                    dynasm!(asm; .arch x64; dec eax);
                }
            }
            Unary::ReverseBits => {
                dynasm!(asm; .arch x64; mov ecx, eax; and eax, 0x55; shl eax, 1; shr ecx, 1; and ecx, 0x55; or eax, ecx
                    ; mov ecx, eax; and eax, 0x33; shl eax, 2; shr ecx, 2; and ecx, 0x33; or eax, ecx
                    ; mov ecx, eax; shl eax, 4; shr ecx, 4; or eax, ecx);
            }
        },
        Operation::Half { subtract, round } => {
            if subtract {
                dynasm!(asm; .arch x64; sub rax, r8);
            } else {
                dynasm!(asm; .arch x64; add rax, r8);
            }
            if round {
                dynasm!(asm; .arch x64; inc rax);
            }
            if value.signed {
                dynasm!(asm; .arch x64; sar rax, 1);
            } else {
                dynasm!(asm; .arch x64; shr rax, 1);
            }
        }
        Operation::AbsoluteDifference { accumulate } => {
            dynasm!(asm; .arch x64; sub rax, r8);
            absolute(asm);
            if accumulate {
                dynasm!(asm; .arch x64; add rax, r9);
            }
        }
        Operation::Compare(kind) => {
            if matches!(kind, Comparison::Test) {
                dynasm!(asm; .arch x64; test rax, r8; setne al);
            } else {
                dynasm!(asm; .arch x64; cmp rax, r8);
                match (kind, value.signed) {
                    (Comparison::Equal, _) => dynasm!(asm; .arch x64; sete al),
                    (Comparison::GreaterEqual, true) => dynasm!(asm; .arch x64; setge al),
                    (Comparison::Greater, true) => dynasm!(asm; .arch x64; setg al),
                    (Comparison::LessEqual, true) => dynasm!(asm; .arch x64; setle al),
                    (Comparison::Less, true) => dynasm!(asm; .arch x64; setl al),
                    (Comparison::GreaterEqual, false) => dynasm!(asm; .arch x64; setae al),
                    (Comparison::Greater, false) => dynasm!(asm; .arch x64; seta al),
                    (Comparison::LessEqual, false) => dynasm!(asm; .arch x64; setbe al),
                    (Comparison::Less, false) => dynasm!(asm; .arch x64; setb al),
                    (Comparison::Test, _) => unreachable!(),
                }
            }
            dynasm!(asm; .arch x64; movzx eax, al; neg rax);
        }
        Operation::MinMax { minimum } => {
            dynasm!(asm; .arch x64; cmp rax, r8);
            match (minimum, value.signed) {
                (true, true) => dynasm!(asm; .arch x64; cmovge rax, r8),
                (false, true) => dynasm!(asm; .arch x64; cmovl rax, r8),
                (true, false) => dynasm!(asm; .arch x64; cmovae rax, r8),
                (false, false) => dynasm!(asm; .arch x64; cmovb rax, r8),
            }
        }
        Operation::Saturating(kind) => saturation::evaluate(asm, value, kind),
        Operation::Logical(kind) => match kind {
            Logical::And => dynasm!(asm; .arch x64; and rax, r8),
            Logical::AndNot => dynasm!(asm; .arch x64; not r8; and rax, r8),
            Logical::Or => dynasm!(asm; .arch x64; or rax, r8),
            Logical::OrNot => dynasm!(asm; .arch x64; not r8; or rax, r8),
            Logical::Xor => dynasm!(asm; .arch x64; xor rax, r8),
            Logical::Not => dynasm!(asm; .arch x64; not rax),
            Logical::Select => dynasm!(asm; .arch x64; and rax, r9; not r9; and r8, r9; or rax, r8),
            Logical::Insert => dynasm!(asm; .arch x64; and rax, r8; not r8; and r9, r8; or rax, r9),
            Logical::InsertNot => {
                dynasm!(asm; .arch x64; mov rcx, r8; not rcx; and rax, rcx; and r9, r8; or rax, r9)
            }
        },
        _ => {
            unreachable!("native integer admission excludes pending families")
        }
    }
    mask(asm, Rq::RAX, bytes);
}

pub(super) fn emit(asm: &mut NativeAssembler, value: VectorInteger) {
    if let Operation::Shift(kind) = value.operation {
        shifts::emit(asm, value, kind);
        return;
    }
    if let Operation::HighNarrow { subtract, round } = value.operation {
        high_narrow::emit(asm, value, subtract, round);
        return;
    }
    if let Operation::Widen(kind) = value.operation {
        widening::emit(asm, value, kind);
        return;
    }
    if let Operation::Narrow(kind) = value.operation {
        narrowing::emit(asm, value, kind);
        return;
    }
    // Snapshot every input before aliasing writes, including the original mask
    // or accumulator. A32 D views load only their own half of the Q backing.
    snapshot(asm, value.n, 0);
    snapshot(asm, value.m, 1);
    snapshot(asm, value.destination, 2);
    dynasm!(asm; .arch x64; pxor xmm3, xmm3);
    let bytes = value.element_bytes;
    for index in 0..value.destination.bytes / bytes {
        match value.traversal {
            Traversal::Parallel => {
                lane(asm, 0, index, bytes, Rq::RAX);
                if value.zero {
                    dynasm!(asm; .arch x64; xor r8d, r8d);
                } else {
                    lane(asm, 1, value.m_element.unwrap_or(index), bytes, Rq::R8);
                }
                lane(asm, 2, index, bytes, Rq::R9);
                evaluate(asm, value);
            }
            Traversal::Pair => {
                let pairs = value.n.bytes / bytes / 2;
                let (source, lane_index) = if index < pairs {
                    (0, index * 2)
                } else {
                    (1, (index - pairs) * 2)
                };
                lane(asm, source, lane_index, bytes, Rq::RAX);
                lane(asm, source, lane_index + 1, bytes, Rq::R8);
                evaluate(asm, value);
            }
            Traversal::Across => {
                lane(asm, 0, 0, bytes, Rq::RAX);
                for lane_index in 1..value.n.bytes / bytes {
                    lane(asm, 0, lane_index, bytes, Rq::R8);
                    evaluate(asm, value);
                }
            }
        }
        dynasm!(asm; .arch x64; movq xmm4, rax);
        if index != 0 {
            dynasm!(asm; .arch x64; pslldq xmm4, (index * bytes) as i8);
        }
        dynasm!(asm; .arch x64; por xmm3, xmm4);
    }
    let address = offset(value.destination);
    if !value.a64 && value.destination.bytes == 8 {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            3,
            encoding::Address::based(R11, address),
        );
    } else {
        encoding::store_vector(asm, R11, address, 3);
    }
}
