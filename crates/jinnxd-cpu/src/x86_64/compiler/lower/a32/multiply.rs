use super::{Binary, Builder, Operation, Width};
use crate::guest::{
    DecodedInstruction,
    a32::multiply::{Multiply, Operation as M},
};
use regalloc2::VReg;

impl Builder {
    pub(super) fn a32_extend(&mut self, value: VReg, bits: u8, signed: bool, width: Width) -> VReg {
        self.ir.unary(
            Operation::Extend {
                width,
                bits,
                signed,
            },
            Some(value),
        )
    }
    fn a32_half(&mut self, value: VReg, high: bool, width: Width) -> VReg {
        let value = if high {
            self.shift(value, crate::a64::Shift::Right, 16, Width::W32)
        } else {
            value
        };
        self.a32_extend(value, 16, true, width)
    }
    pub(super) fn a32_multiply(
        &mut self,
        value: Multiply,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> bool {
        let long = matches!(
            value.operation,
            M::Smull | M::Umull | M::Umaal | M::Smlal | M::Umlal | M::SmlalHalf
        );
        let predicate = self.predicate(decoded);
        let n = self.read_a32(value.rn, pc, decoded.mode());
        let m = self.read_a32(value.rm, pc, decoded.mode());
        let width = if long
            || matches!(
                value.operation,
                M::Smmla | M::Smmls | M::SmlaHalf | M::Smlaw | M::Smulw
            ) {
            Width::X64
        } else {
            Width::W32
        };
        let n = if matches!(value.operation, M::SmulHalf | M::SmlaHalf | M::SmlalHalf) {
            self.a32_half(n, value.n_high, width)
        } else if matches!(
            value.operation,
            M::Smmla | M::Smmls | M::Smull | M::Smlal | M::Smlaw | M::Smulw
        ) {
            self.a32_extend(n, 32, true, Width::X64)
        } else {
            n
        };
        let m = if matches!(
            value.operation,
            M::SmulHalf | M::SmlaHalf | M::SmlalHalf | M::Smlaw | M::Smulw
        ) {
            self.a32_half(m, value.m_high, width)
        } else if matches!(value.operation, M::Smmla | M::Smmls | M::Smull | M::Smlal) {
            self.a32_extend(m, 32, true, Width::X64)
        } else {
            m
        };
        let mut result = self.ir.scalar_binary(
            if matches!(value.operation, M::Sdiv | M::Udiv) {
                Operation::Divide {
                    width,
                    signed: value.operation == M::Sdiv,
                }
            } else {
                Operation::Multiply(width)
            },
            n,
            m,
        );
        match value.operation {
            M::Mla | M::Mls | M::SmlaHalf | M::Smlaw | M::Smmla | M::Smmls => {
                if value.operation != M::Smmla || value.ra != 15 {
                    let a = self.read_a32(value.ra, pc, decoded.mode());
                    let a = match value.operation {
                        M::SmlaHalf => self.a32_extend(a, 32, true, Width::X64),
                        M::Smlaw => {
                            let a = self.a32_extend(a, 32, true, Width::X64);
                            self.shift(a, crate::a64::Shift::Left, 16, Width::X64)
                        }
                        M::Smmla | M::Smmls => {
                            self.shift(a, crate::a64::Shift::Left, 32, Width::X64)
                        }
                        _ => a,
                    };
                    result = self.ir.binary(
                        if matches!(value.operation, M::Mls | M::Smmls) {
                            Binary::Subtract
                        } else {
                            Binary::Add
                        },
                        width,
                        false,
                        a,
                        result,
                    );
                }
            }
            M::Umaal | M::Smlal | M::Umlal | M::SmlalHalf => {
                // Capture both halves before either aliased destination is written.
                let low = self.read_a32(value.rd, pc, decoded.mode());
                let high = self.read_a32(value.high, pc, decoded.mode());
                let accumulator = if value.operation == M::Umaal {
                    self.ir.binary(Binary::Add, Width::X64, false, low, high)
                } else {
                    let high = self.shift(high, crate::a64::Shift::Left, 32, Width::X64);
                    self.ir.binary(Binary::Or, Width::X64, false, low, high)
                };
                result = self
                    .ir
                    .binary(Binary::Add, Width::X64, false, result, accumulator);
            }
            _ => {}
        }
        if matches!(value.operation, M::Smmla | M::Smmls) {
            if value.round {
                let rounding = self.constant(0x8000_0000);
                result = self
                    .ir
                    .binary(Binary::Add, Width::X64, false, result, rounding);
            }
            result = self.shift(result, crate::a64::Shift::Right, 32, Width::X64);
        } else if matches!(value.operation, M::Smlaw | M::Smulw) {
            result = self.shift(result, crate::a64::Shift::SignedRight, 16, Width::X64);
        }
        if matches!(value.operation, M::SmlaHalf | M::Smlaw) {
            let extended = self.a32_extend(result, 32, true, Width::X64);
            let overflow = self.ir.integer_compare(Width::X64, 1, result, extended);
            self.a32_update_q(overflow, predicate);
        }
        if value.flags
            && matches!(
                value.operation,
                M::Mul | M::Mla | M::Smull | M::Umull | M::Smlal | M::Umlal
            )
        {
            self.a32_nz(
                result,
                if long { Width::X64 } else { Width::W32 },
                predicate,
            );
        }
        if long {
            let high = self.shift(result, crate::a64::Shift::Right, 32, Width::X64);
            self.memory_write_a32(value.high, high, predicate, decoded, pc);
            if value.high == 15 {
                return true;
            }
        }
        self.memory_write_a32(value.rd, result, predicate, decoded, pc);
        true
    }
    fn a32_nz(&mut self, result: VReg, width: Width, predicate: Option<VReg>) {
        let n = self.ir.integer_compare_immediate(width, 11, result, 0);
        let z = self.ir.integer_compare_immediate(width, 0, result, 0);
        let z = self.shift(z, crate::a64::Shift::Left, 8, Width::W32);
        let nz = self.ir.binary(Binary::Or, Width::W32, false, n, z);
        let old = self.flags();
        let mask = self.constant(0x1010000);
        let kept = self.ir.binary(Binary::And, Width::W32, false, old, mask);
        let next = self.ir.binary(Binary::Or, Width::W32, false, nz, kept);
        let next = predicate.map_or(next, |p| self.ir.select(p, next, old));
        self.write_home(Self::flags_offset(), next);
    }
}
