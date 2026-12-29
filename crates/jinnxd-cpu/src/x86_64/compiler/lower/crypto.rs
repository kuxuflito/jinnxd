use super::super::{
    crypto_call::{self, Kind},
    ir::{Binary, Node, Operation as IrOp},
    packed::Packed as P,
};
use super::Builder;
use crate::{
    a64::{Shift, Width},
    guest::{
        DecodedInstruction, ExecutionMode, Semantics,
        crypto::{Crypto, Operation, Sha1Function},
    },
};
use regalloc2::{Operand, PReg, PRegSet, RegClass, VReg};
impl Builder {
    /// Conditional crypto has one modified vector home. All arithmetic and calls
    /// stay in the taken block; only that destination needs a merge parameter.
    pub fn guarded_crypto(
        &mut self,
        decoded: DecodedInstruction,
    ) -> Option<super::GuardedInstruction> {
        let Semantics::Crypto(value) = decoded.semantics() else {
            return None;
        };
        let predicate = self.predicate(decoded)?;
        let mut body = self.guarded_body();
        body.unconditional_crypto = true;
        assert!(body.crypto_instruction(decoded));
        body.unconditional_crypto = false;
        let homes = vec![super::Home::Vector(super::super::super::fp::vector_offset(
            value.destination.register,
        ))];
        let written = body.snapshots_homes(&homes);
        self.ir.values = body.ir.values;
        let skipped = self.snapshots_homes(&homes);
        body.ir.values = self.ir.values;
        Some(super::GuardedInstruction {
            predicate,
            body,
            homes,
            skipped,
            written,
        })
    }
    fn crypto_helper(&mut self, kind: Kind, args: &[VReg]) -> VReg {
        if matches!(self.abi, super::super::super::Abi::SystemV) {
            let mut halves = Vec::new();
            for (v, vector) in args.iter().zip(kind.shape()) {
                if *vector {
                    halves.push(self.vector_get(*v, 8, 0));
                    halves.push(self.vector_get(*v, 8, 1));
                } else {
                    halves.push(*v);
                }
            }
            let lo = self.ir.value();
            let hi = self.ir.value();
            self.ir
                .nodes
                .push(crypto_call::node(kind, self.abi, &halves, &[lo, hi]));
            let lo = self.ir.vector_from_integer(lo, Width::X64);
            let hi = self.ir.vector_from_integer(hi, Width::X64);
            self.packed(P::Punpcklqdq, lo, hi)
        } else {
            let result = self.ir.vector_value();
            self.ir
                .nodes
                .push(crypto_call::node(kind, self.abi, args, &[result]));
            result
        }
    }
    fn sha256(&mut self, kind: u8, n: VReg, m: VReg, w: Option<VReg>) -> VReg {
        let result = self.ir.vector_value();
        let mut operands = vec![Operand::reg_use(n), Operand::reg_use(m)];
        if let Some(w) = w {
            operands.push(Operand::reg_fixed_use(w, PReg::new(0, RegClass::Float)));
        }
        operands.push(Operand::reg_reuse_def(result, 0));
        self.ir.nodes.push(Node {
            operation: IrOp::Sha256 { kind },
            operands,
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub(super) fn crypto_instruction(&mut self, decoded: DecodedInstruction) -> bool {
        let Semantics::Crypto(value) = decoded.semantics() else {
            return false;
        };
        let predicate = if self.unconditional_crypto {
            None
        } else {
            self.predicate(decoded)
        };
        let carryless = decoded.mode() == ExecutionMode::A64
            && matches!(value.operation, Operation::Polynomial { bits: 64, .. })
            && self.simd_features.pclmul;
        let scalar_polynomial = matches!(value.operation, Operation::Polynomial { .. })
            && (decoded.mode() != ExecutionMode::A64 || !self.simd_features.sse41)
            && !carryless;
        let n = if carryless || scalar_polynomial {
            self.read_vector(value.n.register)
        } else {
            self.vector_view(value.n)
        };
        let result = match value.operation {
            Operation::AesRound { decrypt } => self.crypto_aes_round(n, value, decrypt),
            Operation::AesMixColumns { inverse } => self.crypto_aes_mix(n, inverse),
            Operation::Sha1Rotate => self.crypto_sha1_rotate(n),
            Operation::Sha1Hash(f) => self.crypto_sha1_hash(n, value, f),
            Operation::Sha1Schedule0 | Operation::Sha256Schedule1 => {
                self.crypto_sha_schedule_three_inputs(n, value)
            }
            Operation::Sha1Schedule1 | Operation::Sha256Schedule0 => {
                self.crypto_sha_schedule_two_inputs(n, value)
            }
            Operation::Sha256Hash { part2 } => self.crypto_sha256_hash(n, value, part2),
            Operation::Polynomial { .. } => {
                self.crypto_polynomial(n, value, decoded, carryless || scalar_polynomial)
            }
        };
        self.finish_crypto(value, decoded.mode(), predicate, result);
        true
    }

    fn crypto_aes_round(&mut self, n: VReg, value: Crypto, decrypt: bool) -> VReg {
        let d = self.read_vector(value.destination.register);
        if self.simd_features.aes {
            let x = self.vector_xor(d, n);
            let z = self.vector_zero();
            self.packed(
                if decrypt {
                    P::Aesdeclast
                } else {
                    P::Aesenclast
                },
                x,
                z,
            )
        } else {
            self.crypto_helper(
                if decrypt {
                    Kind::Decrypt
                } else {
                    Kind::Encrypt
                },
                &[d, n],
            )
        }
    }

    fn crypto_aes_mix(&mut self, n: VReg, inverse: bool) -> VReg {
        if self.simd_features.aes {
            if inverse {
                self.packed_unary(P::Aesimc, n, 0)
            } else {
                let z = self.vector_zero();
                let x = self.packed(P::Aesdeclast, n, z);
                self.packed(P::Aesenc, x, z)
            }
        } else {
            self.crypto_helper(if inverse { Kind::InverseMix } else { Kind::Mix }, &[n])
        }
    }

    fn crypto_sha1_rotate(&mut self, n: VReg) -> VReg {
        let n = self.vector_get(n, 4, 0);
        let result = self.shift(n, Shift::RotateRight, 2, Width::W32);
        self.ir.vector_from_integer(result, Width::W32)
    }

    fn crypto_sha1_hash(&mut self, n: VReg, value: Crypto, f: Sha1Function) -> VReg {
        let d = self.read_vector(value.destination.register);
        let m = self.vector_view(value.m);
        let n = self.vector_get(n, 4, 0);
        self.crypto_helper(
            match f {
                Sha1Function::Choose => Kind::Choose,
                Sha1Function::Majority => Kind::Majority,
                Sha1Function::Parity => Kind::Parity,
            },
            &[d, n, m],
        )
    }

    fn crypto_sha_schedule_three_inputs(&mut self, n: VReg, value: Crypto) -> VReg {
        let d = self.read_vector(value.destination.register);
        let m = self.vector_view(value.m);
        if matches!(value.operation, Operation::Sha256Schedule1)
            && self.simd_features.sha
            && self.simd_features.ssse3
        {
            let extr = self.packed_immediate(P::Palignr, m, n, 4);
            let tmp = self.packed(P::Paddd, extr, d);
            self.sha256(1, tmp, m, None)
        } else {
            self.crypto_helper(
                if matches!(value.operation, Operation::Sha1Schedule0) {
                    Kind::Sha1Schedule0
                } else {
                    Kind::Sha256Schedule1
                },
                &[d, n, m],
            )
        }
    }

    fn crypto_sha_schedule_two_inputs(&mut self, n: VReg, value: Crypto) -> VReg {
        let d = self.read_vector(value.destination.register);
        if matches!(value.operation, Operation::Sha256Schedule0) && self.simd_features.sha {
            self.sha256(0, d, n, None)
        } else {
            self.crypto_helper(
                if matches!(value.operation, Operation::Sha1Schedule1) {
                    Kind::Sha1Schedule1
                } else {
                    Kind::Sha256Schedule0
                },
                &[d, n],
            )
        }
    }

    fn crypto_sha256_hash(&mut self, n: VReg, value: Crypto, part2: bool) -> VReg {
        let d = self.read_vector(value.destination.register);
        let m = self.vector_view(value.m);
        if self.simd_features.sha {
            let (x, y) = if part2 { (n, d) } else { (d, n) };
            let src1 = self.packed_immediate(P::Shufps, y, x, 0xbb);
            let src2 = self.packed_immediate(P::Shufps, y, x, 0x11);
            let w2 = self.packed(P::Punpckhqdq, m, m);
            let r2 = self.sha256(2, src1, src2, Some(m));
            let r4 = self.sha256(2, src2, r2, Some(w2));
            self.packed_immediate(P::Shufps, r4, r2, if part2 { 0x11 } else { 0xbb })
        } else {
            self.crypto_helper(if part2 { Kind::Upper } else { Kind::Lower }, &[d, n, m])
        }
    }

    fn crypto_polynomial(
        &mut self,
        n: VReg,
        value: Crypto,
        decoded: DecodedInstruction,
        full_inputs: bool,
    ) -> VReg {
        let Operation::Polynomial { bits, widen } = value.operation else {
            unreachable!()
        };
        let m = if full_inputs {
            self.read_vector(value.m.register)
        } else {
            self.vector_view(value.m)
        };
        if bits == 64 {
            if decoded.mode() == ExecutionMode::A64 && self.simd_features.pclmul {
                self.ir.vector_binary(
                    IrOp::CarrylessMultiply {
                        selector: if value.n.offset == 8 { 0x11 } else { 0 },
                        vex: self.simd_features.avx,
                    },
                    n,
                    m,
                )
            } else if decoded.mode() == ExecutionMode::A64 && self.simd_features.sse41 {
                self.polynomial_vector64(n, m)
            } else {
                let n = self.vector_get(n, 8, value.n.offset / 8);
                let m = self.vector_get(m, 8, value.m.offset / 8);
                self.crypto_helper(Kind::Polynomial, &[n, m])
            }
        } else if decoded.mode() == ExecutionMode::A64 && self.simd_features.sse41 {
            self.polynomial_vector8(n, m)
        } else {
            self.polynomial_scalar8(n, m, value, widen)
        }
    }

    fn finish_crypto(
        &mut self,
        value: Crypto,
        mode: ExecutionMode,
        predicate: Option<VReg>,
        result: VReg,
    ) {
        // A32 D-register destinations preserve the other half of their Q register.
        let old =
            if predicate.is_some() || mode != ExecutionMode::A64 && value.destination.bytes == 8 {
                Some(self.read_vector(value.destination.register))
            } else {
                None
            };
        let result = if mode != ExecutionMode::A64 && value.destination.bytes == 8 {
            if value.destination.offset == 8 {
                self.packed(P::Punpcklqdq, old.unwrap(), result)
            } else {
                let high = self.packed_unary(P::Psrldq, old.unwrap(), 8);
                self.packed(P::Punpcklqdq, result, high)
            }
        } else {
            result
        };
        let result = if let Some(predicate) = predicate {
            let zero = self.constant(0);
            let mask = self
                .ir
                .binary(Binary::Subtract, Width::X64, false, zero, predicate);
            let mask = self.ir.vector_from_integer(mask, Width::X64);
            let mask = self.packed(P::Punpcklqdq, mask, mask);
            self.vector_select(mask, result, old.unwrap())
        } else {
            result
        };
        self.write_vector(value.destination.register, result);
    }

    fn polynomial_vector64(&mut self, n: VReg, m: VReg) -> VReg {
        let n = self.packed(P::Punpcklqdq, n, n);
        let m = self.vector_clear(m, 8);
        let z = self.vector_zero();
        let mut r = z;
        for bit in 0..64 {
            let mask = self.packed_unary(P::Psllq, n, 63 - bit);
            let mask = self.packed_unary(P::Psrlq, mask, 63);
            let mask = self.packed(P::Psubq, z, mask);
            let shifted = if bit == 0 {
                m
            } else {
                let lo = self.packed_unary(P::Psllq, m, bit);
                let hi = self.packed_unary(P::Psrlq, m, 64 - bit);
                let hi = self.packed_unary(P::Pslldq, hi, 8);
                self.packed(P::Por, lo, hi)
            };
            let v = self.packed(P::Pand, shifted, mask);
            r = self.vector_xor(r, v);
        }
        r
    }

    fn polynomial_vector8(&mut self, n: VReg, m: VReg) -> VReg {
        let n = self.vector_widen(n, 2, false);
        let m = self.vector_widen(m, 2, false);
        let mut result = self.vector_zero();
        for bit in 0..8 {
            let mask = self.packed_unary(P::Psllw, n, 15 - bit);
            let mask = self.packed_unary(P::Psraw, mask, 15);
            let shifted = self.packed_unary(P::Psllw, m, bit);
            let v = self.packed(P::Pand, shifted, mask);
            result = self.vector_xor(result, v);
        }
        result
    }

    fn polynomial_scalar8(&mut self, n: VReg, m: VReg, value: Crypto, widen: bool) -> VReg {
        let mut result = self.vector_zero();
        for lane in 0..value.n.bytes {
            let a = self.vector_get(n, 1, lane + value.n.offset);
            let b = self.vector_get(m, 1, lane + value.m.offset);
            let mut product = self.constant(0);
            for bit in 0..8 {
                let bitmask = self.constant(1 << bit);
                let mask = self.ir.binary(Binary::And, Width::W32, false, a, bitmask);
                let v = self.ir.scalar_binary(IrOp::Multiply(Width::W32), b, mask);
                product = self.ir.binary(Binary::Xor, Width::W32, false, product, v);
            }
            result = self.vector_put(result, product, if widen { 2 } else { 1 }, lane);
        }
        result
    }
}
