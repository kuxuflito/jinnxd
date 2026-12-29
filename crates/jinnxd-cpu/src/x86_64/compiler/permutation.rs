use super::super::{NativeAssembler, fp::vector_offset};
use super::encoding::{self, Arithmetic, R8, R11, Size, sse};
use crate::guest::{
    SemanticOptions,
    vector_permutation::{Operation, Shuffle, VectorOperand, VectorPermutation},
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};

fn offset(value: VectorOperand) -> i32 {
    vector_offset(value.register) + i32::from(value.offset)
}

fn load(asm: &mut NativeAssembler, value: VectorOperand, register: u8) {
    let address = offset(value);
    if value.bytes == 8 {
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
fn store(asm: &mut NativeAssembler, value: VectorOperand, register: u8, a32: bool) {
    let address = offset(value);
    if a32 && value.bytes == 8 {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            register,
            encoding::Address::based(R11, address),
        );
    } else {
        encoding::store_vector(asm, R11, address, register);
    }
}

/// Contiguous byte runs use the widest SSE2 chunk that fits.
fn mapped(asm: &mut NativeAssembler, mapping: &[(u8, u8)], result: u8) {
    encoding::sse(asm, sse::PXOR, result, result);
    let mut destination = 0;
    while destination < mapping.len() {
        let (input, source) = mapping[destination];
        let bytes = [16, 8, 4, 2, 1]
            .into_iter()
            .find(|bytes| {
                destination + bytes <= mapping.len()
                    && (0..*bytes).all(|i| mapping[destination + i] == (input, source + i as u8))
            })
            .unwrap();
        encoding::move_vector(asm, 4, input);
        if source != 0 {
            dynasm!(asm; .arch x64; psrldq xmm4, source as i8);
        }
        if bytes == 8 {
            dynasm!(asm; .arch x64; movq rax, xmm4; movq xmm4, rax);
        } else if bytes < 8 {
            dynasm!(asm; .arch x64; movd eax, xmm4);
            if bytes < 4 {
                let mask = (1 << (bytes * 8)) - 1;
                encoding::arithmetic_immediate(asm, Arithmetic::And, false, encoding::RAX, mask);
            }
            dynasm!(asm; .arch x64; movd xmm4, eax);
        }
        if destination != 0 {
            dynasm!(asm; .arch x64; pslldq xmm4, destination as i8);
        }
        encoding::sse(asm, sse::POR, result, 4);
        destination += bytes;
    }
}
fn shuffle_map(bytes: u8, element: u8, kind: Shuffle, part: u8) -> Vec<(u8, u8)> {
    let count = bytes / element;
    (0..bytes)
        .map(|byte| {
            let lane = byte / element;
            let (input, index) = match kind {
                Shuffle::Transpose => (lane & 1, (lane & !1) + part),
                Shuffle::Zip => (lane & 1, lane / 2 + part * (count / 2)),
                Shuffle::Unzip => (u8::from(lane >= count / 2), (lane % (count / 2)) * 2 + part),
            };
            (input, index * element + byte % element)
        })
        .collect()
}
fn store_element(asm: &mut NativeAssembler, address: i32, result: u8, byte: u8, bytes: u8) {
    encoding::move_vector(asm, 4, result);
    if byte != 0 {
        dynasm!(asm; .arch x64; psrldq xmm4, byte as i8);
    }
    dynasm!(asm; .arch x64; movq rax, xmm4);
    match bytes {
        1 => encoding::store(asm, Size::Byte, R11, address, encoding::RAX),
        2 => encoding::store(asm, Size::Word, R11, address, encoding::RAX),
        4 => encoding::store(asm, Size::Dword, R11, address, encoding::RAX),
        8 => encoding::store(asm, Size::Qword, R11, address, encoding::RAX),
        _ => unreachable!("validated permutation element width"),
    }
}

pub(super) fn emit(asm: &mut NativeAssembler, value: VectorPermutation, options: SemanticOptions) {
    if let Operation::Table { length, extension } = value.operation {
        table(asm, value, length, extension);
        return;
    }
    // Both source operands are captured before any aliasing destination store.
    load(asm, value.n, 0);
    load(asm, value.m, 1);
    let bytes = value.destination.bytes;
    let mapping: Vec<(u8, u8)> = match value.operation {
        Operation::Extract { offset } => (0..bytes)
            .map(|i| {
                let source = offset + i;
                if source < bytes {
                    (0, source)
                } else {
                    (1, source - bytes)
                }
            })
            .collect(),
        Operation::Reverse {
            element_bytes,
            container_bytes,
        } => (0..bytes)
            .map(|i| {
                (
                    0,
                    ((i & !(element_bytes - 1)) ^ (container_bytes - element_bytes))
                        | (i & (element_bytes - 1)),
                )
            })
            .collect(),
        Operation::Shuffle {
            kind,
            element_bytes,
            part,
        } => {
            let first = shuffle_map(bytes, element_bytes, kind, part);
            mapped(asm, &first, 2);
            if value.a32 {
                mapped(asm, &shuffle_map(bytes, element_bytes, kind, 1), 3);
                // Same-register shuffles produce architectural UNKNOWN bits; without SSSE3
                // these forms take the scalar results, matching the recorded runs.
                if !options.ssse3
                    && !matches!(kind, Shuffle::Zip)
                    && value.destination.register == value.m.register
                    && value.destination.offset == value.m.offset
                {
                    // Scalar TRN/UZP merges each destination element before
                    // its partner. Partial stores preserve the shared Q backing.
                    for lane in 0..bytes / element_bytes {
                        if matches!(kind, Shuffle::Transpose) && lane & 1 == 0 {
                            continue;
                        }
                        let d = lane * element_bytes;
                        let m = if matches!(kind, Shuffle::Transpose) {
                            d - element_bytes
                        } else {
                            d
                        };
                        store_element(
                            asm,
                            offset(value.destination) + i32::from(d),
                            2,
                            d,
                            element_bytes,
                        );
                        store_element(asm, offset(value.m) + i32::from(m), 3, m, element_bytes);
                    }
                } else {
                    store(asm, value.m, 3, true);
                    store(asm, value.destination, 2, true);
                }
            } else {
                store(asm, value.destination, 2, false);
            }
            return;
        }
        Operation::Swap => {
            store(asm, value.destination, 1, true);
            store(asm, value.m, 0, true);
            return;
        }
        Operation::Table { .. } => unreachable!("table lowered separately"),
    };
    mapped(asm, &mapping, 2);
    store(asm, value.destination, 2, value.a32);
}

fn table_operand(value: VectorPermutation, slot: u8) -> VectorOperand {
    if value.a32 {
        VectorOperand::a32(value.n.register * 2 + value.n.offset / 8 + slot, false)
    } else {
        VectorOperand {
            register: (value.n.register + slot) & 31,
            offset: 0,
            bytes: 16,
        }
    }
}
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn table_word(asm: &mut NativeAssembler, value: VectorPermutation, slot: u8, destination: Rq) {
    dynasm!(asm; .arch x64; movq Rq(destination), Rx(slot));
    if !value.a32 {
        encoding::sse(asm, sse::MOVHLPS, 5, slot);
        dynasm!(asm; .arch x64; movq r10, xmm5; test r8d, 8; cmovne Rq(destination), r10);
    }
}
fn table(asm: &mut NativeAssembler, value: VectorPermutation, length: u8, extension: bool) {
    for slot in 0..length {
        load(asm, table_operand(value, slot), slot);
    }
    load(asm, value.m, 4);
    let table_bytes = if value.a32 { 8 } else { 16 };
    let destination = offset(value.destination);
    for lane in 0..value.destination.bytes {
        let fallback = asm.new_dynamic_label();
        let done = asm.new_dynamic_label();
        dynasm!(asm; .arch x64; movdqa xmm5, xmm4; psrldq xmm5, lane as i8; movd r8d, xmm5; and r8d, 255);
        encoding::arithmetic_immediate(
            asm,
            Arithmetic::Compare,
            false,
            R8,
            i32::from(length * table_bytes),
        );
        dynasm!(asm; .arch x64; jae =>fallback; mov ecx, r8d; and ecx, 7; shl ecx, 3);
        table_word(asm, value, 0, Rq::RAX);
        for slot in 1..length {
            table_word(asm, value, slot, Rq::R9);
            encoding::arithmetic_immediate(
                asm,
                Arithmetic::Compare,
                false,
                R8,
                i32::from(slot * table_bytes),
            );
            dynasm!(asm; .arch x64; cmovae rax, r9);
        }
        let address = destination + i32::from(lane);
        dynasm!(asm; .arch x64; shr rax, cl);
        encoding::store(asm, Size::Byte, R11, address, encoding::RAX);
        dynasm!(asm; .arch x64; jmp =>done; =>fallback);
        if !extension {
            encoding::store_immediate(asm, Size::Byte, R11, address, 0);
        }
        dynasm!(asm; .arch x64; =>done);
    }
    if !value.a32 && value.destination.bytes == 8 {
        encoding::store_immediate(asm, Size::Qword, R11, destination + 8, 0);
    }
}
