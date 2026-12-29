use super::{Binary, Builder, Shift, Width};
use crate::guest::{
    DecodedInstruction,
    a32::dsp::{Dsp, Operation as D},
};
use regalloc2::VReg;

impl Builder {
    fn a32_mask(&mut self, value: VReg, mask: u32) -> VReg {
        let mask = self.constant(u64::from(mask));
        self.ir.binary(Binary::And, Width::W32, false, value, mask)
    }
    fn a32_bin(&mut self, op: Binary, n: VReg, m: VReg) -> VReg {
        self.ir.binary(op, Width::W32, false, n, m)
    }
    pub(super) fn a32_update_q(&mut self, set: VReg, predicate: Option<VReg>) {
        let offset = super::super::super::a32::q_offset();
        let old = self.snapshots(&[offset])[0];
        let next = self.a32_bin(Binary::Or, old, set);
        let next = predicate.map_or(next, |p| self.ir.select(p, next, old));
        self.write_home(offset, next);
    }
    fn a32_saturate(
        &mut self,
        value: VReg,
        min: i32,
        max: i32,
        q: bool,
        predicate: Option<VReg>,
    ) -> VReg {
        let lo = self.constant(u64::from(min as u32));
        let hi = self.constant(u64::from(max as u32));
        let below = self
            .ir
            .integer_compare_immediate(Width::W32, 11, value, min);
        let above = self
            .ir
            .integer_compare_immediate(Width::W32, 12, value, max);
        if q {
            let saturated = self.a32_bin(Binary::Or, below, above);
            self.a32_update_q(saturated, predicate);
        }
        let value = self.ir.select(below, lo, value);
        self.ir.select(above, hi, value)
    }
    fn a32_lane(&mut self, value: VReg, shift: u8, bits: u8, signed: bool) -> VReg {
        let value = self.shift(value, Shift::Right, shift, Width::W32);
        self.a32_extend(value, bits, signed, Width::W32)
    }
    pub(super) fn a32_dsp(&mut self, value: Dsp, decoded: DecodedInstruction, pc: u64) -> bool {
        let predicate = self.predicate(decoded);
        let result = match value.operation {
            D::Bfc | D::Bfi => self.a32_dsp_insert_bitfield(value, decoded, pc),
            D::Sbfx | D::Ubfx => self.a32_dsp_extract_bitfield(value, decoded, pc),
            D::Sxtb | D::Sxth | D::Uxtb | D::Uxth | D::Sxtb16 | D::Uxtb16 => {
                self.a32_dsp_extend(value, decoded, pc)
            }
            D::Ssat | D::Usat | D::Ssat16 | D::Usat16 => {
                self.a32_dsp_saturate(value, decoded, pc, predicate)
            }
            D::Sel => self.a32_dsp_select_bytes(value, decoded, pc),
            D::Sadd8 | D::Ssub8 | D::Uadd8 | D::Usub8 => {
                self.a32_dsp_parallel_bytes(value, decoded, pc, predicate)
            }
            D::Shadd8 | D::Uhadd8 | D::Shsub8 | D::Uhsub8 => {
                self.a32_dsp_halving_bytes(value, decoded, pc)
            }
            D::Qadd16 | D::Uqadd16 | D::Uqsub16 | D::Uqadd8 | D::Uqsub8 => {
                self.a32_dsp_saturated_lanes(value, decoded, pc)
            }
            D::Pkh => self.a32_dsp_pack_halfwords(value, decoded, pc),
            D::Crc32b | D::Crc32h | D::Crc32w | D::Crc32cb | D::Crc32ch | D::Crc32cw => {
                self.a32_dsp_crc(value, decoded, pc)
            }
        };
        self.memory_write_a32(value.rd, result, predicate, decoded, pc);
        true
    }
    fn a32_dsp_insert_bitfield(
        &mut self,
        value: Dsp,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> VReg {
        let op = value.operation;
        let d = self.read_a32(value.rd, pc, decoded.mode());
        let mask =
            (u32::MAX >> (31 - value.second)) & u32::MAX.wrapping_shl(u32::from(value.first));
        let kept = self.a32_mask(d, !mask);
        if op == D::Bfc {
            kept
        } else {
            let n = self.read_a32(value.rn, pc, decoded.mode());
            let n = self.shift(n, Shift::Left, value.first, Width::W32);
            let n = self.a32_mask(n, mask);
            self.a32_bin(Binary::Or, kept, n)
        }
    }

    fn a32_dsp_extract_bitfield(
        &mut self,
        value: Dsp,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> VReg {
        let op = value.operation;
        let n = self.read_a32(value.rn, pc, decoded.mode());
        let n = self.shift(
            n,
            Shift::Left,
            31u8.wrapping_sub(value.first.wrapping_add(value.second)) & 31,
            Width::W32,
        );
        self.shift(
            n,
            if op == D::Sbfx {
                Shift::SignedRight
            } else {
                Shift::Right
            },
            31 - value.second,
            Width::W32,
        )
    }

    fn a32_dsp_extend(&mut self, value: Dsp, decoded: DecodedInstruction, pc: u64) -> VReg {
        let op = value.operation;
        let m = self.read_a32(value.rm, pc, decoded.mode());
        let m = self.shift(m, Shift::RotateRight, value.first, Width::W32);
        let signed = matches!(op, D::Sxtb | D::Sxth | D::Sxtb16);
        let bits = if matches!(op, D::Sxth | D::Uxth) {
            16
        } else {
            8
        };
        let n = (value.rn != 15).then(|| self.read_a32(value.rn, pc, decoded.mode()));
        if matches!(op, D::Sxtb16 | D::Uxtb16) {
            let mut result = self.constant(0);
            for shift in [0, 16] {
                let mut lane = self.a32_lane(m, shift, 8, signed);
                if let Some(n) = n {
                    let n = self.shift(n, Shift::Right, shift, Width::W32);
                    lane = self.a32_bin(Binary::Add, lane, n);
                }
                let lane = self.a32_mask(lane, 65535);
                let lane = self.shift(lane, Shift::Left, shift, Width::W32);
                result = self.a32_bin(Binary::Or, result, lane);
            }
            result
        } else {
            let m = self.a32_extend(m, bits, signed, Width::W32);
            n.map_or(m, |n| self.a32_bin(Binary::Add, n, m))
        }
    }

    fn a32_dsp_saturate(
        &mut self,
        value: Dsp,
        decoded: DecodedInstruction,
        pc: u64,
        predicate: Option<VReg>,
    ) -> VReg {
        let op = value.operation;
        let n = self.read_a32(value.rn, pc, decoded.mode());
        let signed = matches!(op, D::Ssat | D::Ssat16);
        let min = if signed {
            1i32.wrapping_shl(value.first.into()).wrapping_neg()
        } else {
            0
        };
        let max = 1i32.wrapping_shl(value.first.into()).wrapping_sub(1);
        if matches!(op, D::Ssat16 | D::Usat16) {
            let low = self.a32_lane(n, 0, 16, true);
            let low = self.a32_saturate(low, min, max, true, predicate);
            if value.rd == 15 {
                return self.a32_mask(low, 65535);
            }
            let high = self.a32_lane(n, 16, 16, true);
            let high = self.a32_saturate(high, min, max, true, predicate);
            let low = self.a32_mask(low, 65535);
            let high = self.shift(high, Shift::Left, 16, Width::W32);
            self.a32_bin(Binary::Or, low, high)
        } else {
            let n = self.shift(
                n,
                if value.arithmetic_shift {
                    Shift::SignedRight
                } else {
                    Shift::Left
                },
                if value.arithmetic_shift && value.second == 0 {
                    31
                } else {
                    value.second
                },
                Width::W32,
            );
            self.a32_saturate(n, min, max, true, predicate)
        }
    }

    fn a32_dsp_select_bytes(&mut self, value: Dsp, decoded: DecodedInstruction, pc: u64) -> VReg {
        let n = self.read_a32(value.rn, pc, decoded.mode());
        let m = self.read_a32(value.rm, pc, decoded.mode());
        let ge = self.snapshots(&[super::super::super::a32::ge_offset()])[0];
        let mut result = self.constant(0);
        for lane in 0..4 {
            let bit = self.flag_bit(ge, lane);
            let selected = self.ir.select(bit, n, m);
            let selected = self.a32_mask(selected, 255 << (lane * 8));
            result = self.a32_bin(Binary::Or, result, selected);
        }
        result
    }

    fn a32_dsp_parallel_bytes(
        &mut self,
        value: Dsp,
        decoded: DecodedInstruction,
        pc: u64,
        predicate: Option<VReg>,
    ) -> VReg {
        let op = value.operation;
        let n = self.read_a32(value.rn, pc, decoded.mode());
        let m = self.read_a32(value.rm, pc, decoded.mode());
        let unsigned = matches!(op, D::Uadd8 | D::Usub8);
        let add = matches!(op, D::Sadd8 | D::Uadd8);
        let mut result = self.constant(0);
        let mut ge = result;
        for lane in 0..4 {
            let n = self.a32_lane(n, lane * 8, 8, !unsigned);
            let m = self.a32_lane(m, lane * 8, 8, !unsigned);
            let sum = self.a32_bin(if add { Binary::Add } else { Binary::Subtract }, n, m);
            let byte = self.a32_mask(sum, 255);
            let byte = self.shift(byte, Shift::Left, lane * 8, Width::W32);
            result = self.a32_bin(Binary::Or, result, byte);
            let bit = if unsigned && add {
                self.shift(sum, Shift::Right, 8, Width::W32)
            } else {
                let sign = self.shift(sum, Shift::Right, 31, Width::W32);
                let one = self.constant(1);
                self.a32_bin(Binary::Xor, sign, one)
            };
            let bit = self.shift(bit, Shift::Left, lane, Width::W32);
            ge = self.a32_bin(Binary::Or, ge, bit);
        }
        let offset = super::super::super::a32::ge_offset();
        if let Some(predicate) = predicate {
            let old = self.snapshots(&[offset])[0];
            ge = self.ir.select(predicate, ge, old);
        }
        self.write_home(offset, ge);
        result
    }

    fn a32_dsp_halving_bytes(&mut self, value: Dsp, decoded: DecodedInstruction, pc: u64) -> VReg {
        let op = value.operation;
        let n = self.read_a32(value.rn, pc, decoded.mode());
        let m = self.read_a32(value.rm, pc, decoded.mode());
        let carry = self.a32_bin(Binary::Xor, n, m);
        let half = self.shift(carry, Shift::Right, 1, Width::W32);
        let result = if matches!(op, D::Shadd8 | D::Uhadd8) {
            let base = self.a32_bin(Binary::And, n, m);
            let half = self.a32_mask(half, 0x7f7f7f7f);
            self.a32_bin(Binary::Add, base, half)
        } else {
            // Halving subtraction of all four bytes at once: the bit 7 guards stop borrows from
            // crossing into the next byte.
            let top = self.constant(0x80808080);
            let half = self.a32_bin(Binary::Or, half, top);
            let borrow = self.a32_bin(Binary::And, carry, m);
            let difference = self.a32_bin(Binary::Subtract, half, borrow);
            self.a32_bin(Binary::Xor, difference, top)
        };
        if matches!(op, D::Shadd8 | D::Shsub8) {
            let sign = self.a32_mask(carry, 0x80808080);
            self.a32_bin(Binary::Xor, result, sign)
        } else {
            result
        }
    }

    fn a32_dsp_saturated_lanes(
        &mut self,
        value: Dsp,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> VReg {
        let op = value.operation;
        let n = self.read_a32(value.rn, pc, decoded.mode());
        let m = self.read_a32(value.rm, pc, decoded.mode());
        let signed = op == D::Qadd16;
        let bits = if matches!(op, D::Uqadd8 | D::Uqsub8) {
            8
        } else {
            16
        };
        let mask = (1u32 << bits) - 1;
        let mut result = self.constant(0);
        for lane in 0..32 / bits {
            let n = self.a32_lane(n, lane * bits, bits, signed);
            let m = self.a32_lane(m, lane * bits, bits, signed);
            let sum = self.a32_bin(
                if matches!(op, D::Uqsub8 | D::Uqsub16) {
                    Binary::Subtract
                } else {
                    Binary::Add
                },
                n,
                m,
            );
            let sum = if signed {
                let truncated = self.a32_extend(sum, 16, true, Width::W32);
                let overflow = self.ir.integer_compare(Width::W32, 1, sum, truncated);
                let sign = self.shift(sum, Shift::SignedRight, 31, Width::W32);
                let maximum = self.constant(32767);
                let saturated = self.a32_bin(Binary::Xor, sign, maximum);
                self.ir.select(overflow, saturated, sum)
            } else if matches!(op, D::Uqsub8 | D::Uqsub16) {
                let zero = self.constant(0);
                let underflow = self.ir.integer_compare_immediate(Width::W32, 11, sum, 0);
                self.ir.select(underflow, zero, sum)
            } else {
                let overflow = self.shift(sum, Shift::Right, bits, Width::W32);
                let maximum = self.constant(u64::from(mask));
                self.ir.select(overflow, maximum, sum)
            };
            let sum = self.a32_mask(sum, mask);
            let sum = self.shift(sum, Shift::Left, lane * bits, Width::W32);
            result = self.a32_bin(Binary::Or, result, sum);
        }
        result
    }

    fn a32_dsp_pack_halfwords(&mut self, value: Dsp, decoded: DecodedInstruction, pc: u64) -> VReg {
        let n = self.read_a32(value.rn, pc, decoded.mode());
        let m = self.read_a32(value.rm, pc, decoded.mode());
        let m = self.shift(
            m,
            if value.arithmetic_shift {
                Shift::SignedRight
            } else {
                Shift::Left
            },
            if value.arithmetic_shift && value.first == 0 {
                31
            } else {
                value.first
            },
            Width::W32,
        );
        let mask = if value.arithmetic_shift {
            0xffff0000
        } else {
            65535
        };
        let n = self.a32_mask(n, mask);
        let m = self.a32_mask(m, !mask);
        self.a32_bin(Binary::Or, n, m)
    }

    fn a32_dsp_crc(&mut self, value: Dsp, decoded: DecodedInstruction, pc: u64) -> VReg {
        let op = value.operation;
        let n = self.read_a32(value.rn, pc, decoded.mode());
        let m = self.read_a32(value.rm, pc, decoded.mode());
        let bytes = if matches!(op, D::Crc32b | D::Crc32cb) {
            1
        } else if matches!(op, D::Crc32h | D::Crc32ch) {
            2
        } else {
            4
        };
        let castagnoli = matches!(op, D::Crc32cb | D::Crc32ch | D::Crc32cw);
        self.ir.crc(
            bytes,
            castagnoli,
            super::super::super::crc::Strategy::host(castagnoli),
            n,
            m,
            self.abi,
        )
    }
}
