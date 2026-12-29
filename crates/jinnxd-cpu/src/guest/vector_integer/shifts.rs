use super::{GuestState, Narrowing, Operation, Traversal, VectorInteger, VectorOperand, read_lane};
use crate::guest::{ExecutionMode, decode::Entry};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Shift {
    Immediate {
        count: i16,
        round: bool,
        accumulate: bool,
        insert: bool,
        saturating: bool,
    },
    Register {
        round: bool,
        saturating: bool,
    },
    Narrow {
        count: u8,
        round: bool,
        mode: Narrowing,
    },
    Widen {
        count: u8,
    },
}

pub(super) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<VectorInteger> {
    let name = entry.emitter;
    let a64 = mode == ExecutionMode::A64;
    let register = matches!(
        name,
        "Sshl_S"
            | "Sshl_V"
            | "Ushl_S"
            | "Ushl_V"
            | "Srshl_V"
            | "Urshl_V"
            | "Sqshl_V"
            | "Uqshl_V"
            | "Sqrshl_V"
            | "Uqrshl_V"
            | "Vshl_I"
    );
    let widen = matches!(name, "Sshll_V" | "Ushll_V" | "Shll_V" | "Vshll" | "Vmovl");
    let narrow = matches!(
        name,
        "Shrn_V"
            | "Rshrn_V"
            | "Sqshrn_S"
            | "Sqshrn_V"
            | "Uqshrn_S"
            | "Uqshrn_V"
            | "Sqshrun_S"
            | "Sqshrun_V"
            | "Sqrshrn_S"
            | "Sqrshrn_V"
            | "Uqrshrn_S"
            | "Uqrshrn_V"
            | "Sqrshrun_S"
            | "Sqrshrun_V"
            | "Vshrn"
            | "Vrshrn"
            | "Vqshrn"
            | "Vqshrun"
            | "Vqrshrn"
            | "Vqrshrun"
    );
    let immediate = matches!(
        name,
        "Shl_S"
            | "Shl_V"
            | "Sli_S"
            | "Sli_V"
            | "Sri_S"
            | "Sri_V"
            | "Sshr_S"
            | "Sshr_V"
            | "Ushr_S"
            | "Ushr_V"
            | "Srshr_S"
            | "Srshr_V"
            | "Urshr_S"
            | "Urshr_V"
            | "Ssra_S"
            | "Ssra_V"
            | "Usra_S"
            | "Usra_V"
            | "Srsra_S"
            | "Srsra_V"
            | "Ursra_S"
            | "Ursra_V"
            | "Sqshl_Si"
            | "Sqshl_Vi"
            | "Vshl"
            | "Vshr"
            | "Vrshr"
            | "Vsra"
            | "Vrsra"
            | "Vsli_I"
    );
    if !(register || widen || narrow || immediate) {
        return None;
    }
    let imm = if a64 {
        (word >> 16) & 127
    } else {
        ((word >> 1) & 64) | ((word >> 16) & 63)
    };
    let size = if register || name == "Shll_V" {
        (word >> if a64 { 22 } else { 20 }) & 3
    } else {
        // The highest immediate bit selects the input width, or the target
        // width for narrowing. Vmovl uses the same selector with zero shift.
        31 - imm.leading_zeros() - 3
    };
    let width = 1u8 << size;
    let bits = i16::from(width) * 8;
    let left = matches!(
        name,
        "Shl_S" | "Shl_V" | "Sli_S" | "Sli_V" | "Sqshl_Si" | "Sqshl_Vi" | "Vshl" | "Vsli_I"
    );
    let round = name.contains("rsh")
        || name.contains("rsra")
        || matches!(
            name,
            "Rshrn_V" | "Vrshr" | "Vrshrn" | "Vrsra" | "Vqrshrn" | "Vqrshrun"
        );
    let unsigned = if a64 {
        name.starts_with('U')
            || matches!(
                name,
                "Shl_S"
                    | "Shl_V"
                    | "Sli_S"
                    | "Sli_V"
                    | "Sri_S"
                    | "Sri_V"
                    | "Shrn_V"
                    | "Rshrn_V"
                    | "Shll_V"
            )
    } else {
        word & (1 << if mode == ExecutionMode::Thumb { 28 } else { 24 }) != 0
    };
    let signed = !unsigned && !matches!(name, "Vshrn" | "Vrshrn" | "Vshl" | "Vsli_I")
        || matches!(name, "Vqshrun" | "Vqrshrun");
    let shift = if name == "Shll_V" {
        bits
    } else if name == "Vmovl" {
        0
    } else {
        imm as i16 - bits
    };
    let kind = if register {
        Shift::Register {
            round,
            saturating: name.contains("qshl") || name.contains("qrshl"),
        }
    } else if widen {
        Shift::Widen { count: shift as u8 }
    } else if narrow {
        let narrowing = if matches!(name, "Shrn_V" | "Rshrn_V" | "Vshrn" | "Vrshrn") {
            Narrowing::Plain
        } else if name.contains("shrun") {
            Narrowing::SignedToUnsigned
        } else if signed {
            Narrowing::Signed
        } else {
            Narrowing::Unsigned
        };
        Shift::Narrow {
            count: (bits - shift) as u8,
            round,
            mode: narrowing,
        }
    } else {
        Shift::Immediate {
            count: if left { shift } else { shift - bits },
            round,
            accumulate: name.contains("sra"),
            insert: matches!(name, "Sli_S" | "Sli_V" | "Sri_S" | "Sri_V" | "Vsli_I"),
            saturating: name.starts_with("Sqshl"),
        }
    };
    let element_bytes = if widen { width * 2 } else { width };
    let scalar = a64 && (name.ends_with("_S") || name.ends_with("_Si"));
    let (destination, n, m) = if a64 {
        let quad = word & (1 << 30) != 0;
        let operand = |register, offset, bytes| VectorOperand {
            register,
            offset,
            bytes,
        };
        let destination = operand(
            (word & 31) as u8,
            if narrow && !scalar && quad { 8 } else { 0 },
            if scalar {
                element_bytes
            } else if widen {
                16
            } else if narrow || !quad {
                8
            } else {
                16
            },
        );
        let n = operand(
            ((word >> 5) & 31) as u8,
            if widen && quad { 8 } else { 0 },
            if scalar {
                if narrow { width * 2 } else { width }
            } else if narrow {
                16
            } else if widen || !quad {
                8
            } else {
                16
            },
        );
        (
            destination,
            n,
            operand(((word >> 16) & 31) as u8, 0, n.bytes),
        )
    } else {
        let d = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
        let n = (((word >> 3) & 16) | ((word >> 16) & 15)) as u8;
        let m = (((word >> 1) & 16) | (word & 15)) as u8;
        let quad = word & 64 != 0;
        // A32 register shifts encode the value in Vm and signed byte counts
        // in Vn; immediate shifts also read Vm. Store semantic input roles.
        (
            VectorOperand::a32(d, widen || !narrow && quad),
            VectorOperand::a32(m, narrow || !widen && quad),
            VectorOperand::a32(n, quad),
        )
    };
    Some(VectorInteger {
        operation: Operation::Shift(kind),
        destination,
        n,
        m,
        element_bytes,
        m_element: None,
        traversal: Traversal::Parallel,
        signed,
        zero: false,
        a64,
    })
}

fn integer(value: u64, bits: u32, signed: bool) -> i128 {
    if signed {
        i128::from(((value << (64 - bits)) as i64) >> (64 - bits))
    } else {
        i128::from(value)
    }
}

fn clamp(value: i128, bits: u32, signed: bool) -> (u64, bool) {
    let (minimum, maximum) = if signed {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        (0, (1i128 << bits) - 1)
    };
    let result = value.clamp(minimum, maximum);
    (result as u64, result != value)
}

fn shift(
    value: u64,
    bits: u32,
    signed: bool,
    count: i16,
    round: bool,
    saturating: bool,
) -> (u64, bool) {
    let input = integer(value, bits, signed);
    if count < 0 {
        let right = u32::from(count.unsigned_abs());
        if round && (signed && right >= bits || !signed && right > 64) {
            return (0, false);
        }
        if !round && right >= bits {
            return (if signed && input < 0 { u64::MAX } else { 0 }, false);
        }
        let result = (input + if round { 1i128 << (right - 1) } else { 0 }) >> right;
        return (result as u64, false);
    }
    let left = count as u32;
    if left >= bits {
        if !saturating || input == 0 {
            return (0, false);
        }
        return clamp(if input < 0 { i128::MIN } else { i128::MAX }, bits, signed);
    }
    let result = input << left;
    if saturating {
        clamp(result, bits, signed)
    } else {
        (result as u64, false)
    }
}

impl VectorInteger {
    pub(super) fn execute_shift(self, state: &mut GuestState, kind: Shift) {
        let source = self.n.read(state);
        let counts = self.m.read(state);
        let old = self.destination.read(state);
        let width = usize::from(self.element_bytes);
        let bits = width as u32 * 8;
        let mask = u64::MAX >> (64 - bits);
        let mut result = [0; 16];
        for index in 0..usize::from(self.destination.bytes) / width {
            let (value, saturated) = match kind {
                Shift::Widen { count } => (
                    (integer(read_lane(source, index, width / 2), bits / 2, self.signed) << count)
                        as u64,
                    false,
                ),
                Shift::Narrow { count, round, mode } => {
                    let input = integer(
                        read_lane(source, index, width * 2),
                        bits * 2,
                        matches!(mode, Narrowing::Signed | Narrowing::SignedToUnsigned),
                    );
                    let rounded = input + if round { 1i128 << (count - 1) } else { 0 };
                    let value = rounded >> count;
                    if matches!(mode, Narrowing::Plain) {
                        (value as u64, false)
                    } else {
                        clamp(value, bits, matches!(mode, Narrowing::Signed))
                    }
                }
                Shift::Register { round, saturating } => shift(
                    read_lane(source, index, width),
                    bits,
                    self.signed,
                    i16::from(counts[index * width] as i8),
                    round,
                    saturating,
                ),
                Shift::Immediate {
                    count,
                    round,
                    accumulate,
                    insert,
                    saturating,
                } => {
                    let (mut value, saturated) = shift(
                        read_lane(source, index, width),
                        bits,
                        self.signed,
                        count,
                        round,
                        saturating,
                    );
                    let previous = read_lane(old, index, width);
                    if accumulate {
                        value = value.wrapping_add(previous);
                    }
                    if insert {
                        let keep = if count >= 0 {
                            if count == 0 { 0 } else { (1u64 << count) - 1 }
                        } else if count.unsigned_abs() as u32 >= bits {
                            mask
                        } else {
                            mask ^ (mask >> count.unsigned_abs())
                        };
                        value |= previous & keep;
                    }
                    (value, saturated)
                }
            };
            if saturated {
                state.registers.fpsr |= 1 << 27;
            }
            result[index * width..(index + 1) * width]
                .copy_from_slice(&value.to_le_bytes()[..width]);
        }
        if self.a64 && self.destination.offset == 0 {
            state.registers.v[usize::from(self.destination.register)] = [0; 2];
        }
        self.destination.write(state, result);
    }
}
