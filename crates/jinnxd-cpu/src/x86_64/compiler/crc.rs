#![deny(clippy::float_arithmetic)]
use super::artifact::symbols::{Address, Symbol};
use super::{
    super::{Abi, NativeAssembler},
    encoding::{self, Extension, sse},
    ir::{Ir, Node, Operation},
};
use crate::a64::Width;
use dynasmrt::{DynasmApi, dynasm};
use regalloc2::{Operand, PReg, PRegSet, RegClass, VReg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Strategy {
    Software,
    Sse42,
    Pclmul,
}
impl Strategy {
    pub fn host(castagnoli: bool) -> Self {
        Self::select(
            castagnoli,
            std::is_x86_feature_detected!("sse4.2"),
            std::is_x86_feature_detected!("pclmulqdq"),
        )
    }
    fn select(castagnoli: bool, sse42: bool, pclmul: bool) -> Self {
        if castagnoli && sse42 {
            Self::Sse42
        } else if pclmul {
            Self::Pclmul
        } else {
            Self::Software
        }
    }
}
pub(super) fn integer_clobbers(abi: Abi) -> u16 {
    match abi {
        Abi::SystemV => {
            (1 << 0)
                | (1 << 1)
                | (1 << 2)
                | (1 << 6)
                | (1 << 7)
                | (1 << 8)
                | (1 << 9)
                | (1 << 10)
                | (1 << 11)
        }
        Abi::Windows => {
            (1 << 0) | (1 << 1) | (1 << 2) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11)
        }
    }
}
impl Ir {
    pub fn crc(
        &mut self,
        bytes: u8,
        castagnoli: bool,
        strategy: Strategy,
        crc: VReg,
        data: VReg,
        abi: Abi,
    ) -> VReg {
        if strategy == Strategy::Pclmul {
            let vex = std::is_x86_feature_detected!("avx");
            // Reflected Barrett reduction uses the polynomial and its reciprocal.
            let mu = self.unary(
                Operation::Constant(if castagnoli { 0x0dea713f1 } else { 0x1f7011641 }),
                None,
            );
            let poly = self.unary(
                Operation::Constant(if castagnoli { 0x105ec76f0 } else { 0x1db710641 }),
                None,
            );
            let mu = self.vector_from_integer(mu, Width::X64);
            let poly = self.vector_from_integer(poly, Width::X64);
            let crc = self.vector_from_integer(crc, Width::W32);
            let data = if bytes == 2 || (bytes == 1 && std::is_x86_feature_detected!("sse4.1")) {
                let zero = self.vector_unary(Operation::VectorZero { vex }, None);
                self.vector_binary(
                    Operation::VectorInsertLow {
                        bits: bytes * 8,
                        vex,
                    },
                    zero,
                    data,
                )
            } else {
                let data = if bytes == 1 {
                    // A known-zero vector needs no preserve/merge sequence on SSE2.
                    self.unary(
                        Operation::Extend {
                            width: Width::X64,
                            bits: 8,
                            signed: false,
                        },
                        Some(data),
                    )
                } else {
                    data
                };
                self.vector_from_integer(data, if bytes == 8 { Width::X64 } else { Width::W32 })
            };
            let mixed = self.vector_binary(Operation::VectorXor { vex }, crc, data);
            let mut value;
            if bytes == 8 {
                let folded = self.vector_unary(
                    Operation::VectorShift {
                        vex,
                        bytes: true,
                        amount: 4,
                    },
                    Some(mixed),
                );
                value = self.vector_binary(
                    Operation::CarrylessMultiply { selector: 0, vex },
                    folded,
                    mu,
                );
                value = self.vector_binary(
                    Operation::CarrylessMultiply { selector: 0, vex },
                    value,
                    poly,
                );
                value = self.vector_binary(Operation::VectorXor { vex }, value, folded);
                value = self.vector_unary(
                    Operation::VectorShift {
                        vex,
                        bytes: false,
                        amount: 32,
                    },
                    Some(value),
                );
                value = self.vector_binary(
                    Operation::CarrylessMultiply { selector: 1, vex },
                    value,
                    mu,
                );
                value = self.vector_binary(
                    Operation::CarrylessMultiply { selector: 0, vex },
                    value,
                    poly,
                );
            } else {
                value = self.vector_unary(
                    Operation::VectorShift {
                        vex,
                        bytes: false,
                        amount: 64 - bytes * 8,
                    },
                    Some(mixed),
                );
                value = self.vector_binary(
                    Operation::CarrylessMultiply { selector: 0, vex },
                    value,
                    mu,
                );
                value = self.vector_binary(
                    Operation::CarrylessMultiply { selector: 0, vex },
                    value,
                    poly,
                );
                if bytes < 4 {
                    let residual = self.vector_unary(
                        Operation::VectorShift {
                            vex,
                            bytes: true,
                            amount: 8 - bytes,
                        },
                        Some(crc),
                    );
                    value = self.vector_binary(Operation::VectorXor { vex }, value, residual);
                }
            }
            let result = self.value();
            self.nodes.push(Node {
                operation: Operation::VectorExtract32 {
                    vex,
                    lane: 2,
                    sse41: std::is_x86_feature_detected!("sse4.1"),
                },
                operands: vec![Operand::reg_use(value), Operand::reg_def(result)],
                clobbers: PRegSet::empty(),
            });
            return result;
        }
        let result = self.value();
        if strategy == Strategy::Sse42 {
            self.nodes.push(Node {
                operation: Operation::Crc32(bytes),
                operands: vec![
                    Operand::reg_use(crc),
                    Operand::reg_use(data),
                    Operand::reg_reuse_def(result, 0),
                ],
                clobbers: PRegSet::empty(),
            });
        } else {
            let (first, second) = match abi {
                Abi::SystemV => (7, 6),
                Abi::Windows => (1, 2),
            };
            let reg = |r| PReg::new(r, RegClass::Int);
            let mut clobbers: PRegSet = (0..16)
                .filter(|r| integer_clobbers(abi) & (1 << r) != 0 && *r != 0)
                .map(reg)
                .collect();
            for r in 0..if matches!(abi, Abi::SystemV) { 16 } else { 6 } {
                clobbers.add(PReg::new(r, RegClass::Float));
            }
            self.nodes.push(Node {
                operation: Operation::CrcCall {
                    bytes,
                    castagnoli,
                    abi,
                },
                operands: vec![
                    Operand::reg_fixed_use(crc, reg(first)),
                    Operand::reg_fixed_use(data, reg(second)),
                    Operand::reg_fixed_def(result, reg(0)),
                ],
                clobbers,
            });
        }
        result
    }
}

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn emit(asm: &mut NativeAssembler, operation: Operation, registers: &[u8]) {
    match operation {
        Operation::Crc32(bytes) => {
            let crc = registers[2];
            let data = registers[1];
            if bytes == 8 {
                dynasm!(asm; .arch x64; crc32 Rq(crc), Rq(data));
            } else {
                encoding::crc32(asm, Extension::of(bytes * 8), crc, data);
            }
        }
        Operation::VectorFromInteger { width, vex } => {
            let src = registers[0];
            let dest = registers[1];
            let opcode = match width {
                Width::W32 => sse::MOVD_INTO_VECTOR,
                Width::X64 => sse::MOVD_INTO_VECTOR.wide(),
            };
            if vex {
                encoding::vex_unary(asm, opcode, dest, src);
            } else {
                encoding::sse(asm, opcode, dest, src);
            }
        }
        Operation::VectorZero { vex } => {
            let dest = registers[0];
            if vex {
                encoding::vex(asm, sse::PXOR, dest, dest, dest);
            } else {
                encoding::sse(asm, sse::PXOR, dest, dest);
            }
        }
        Operation::VectorInsertLow { bits, vex } => {
            let dest = registers[2];
            let source = registers[1];
            let opcode = if bits == 8 { sse::PINSRB } else { sse::PINSRW };
            if vex {
                let old = registers[0];
                encoding::vex_immediate(asm, opcode, dest, old, source, 0);
            } else {
                encoding::sse_immediate(asm, opcode, dest, source, 0);
            }
        }
        Operation::VectorXor { vex } => {
            let dest = registers[2];
            let src = registers[1];
            if vex {
                let left = registers[0];
                encoding::vex(asm, sse::PXOR, dest, left, src);
            } else {
                encoding::sse(asm, sse::PXOR, dest, src);
            }
        }
        Operation::VectorShift { bytes, amount, vex } => {
            let dest = registers[1];
            let opcode = if bytes { sse::PSLLDQ } else { sse::PSLLQ };
            if vex {
                let source = registers[0];
                encoding::vex_shift(asm, opcode, dest, source, amount);
            } else {
                encoding::sse_shift(asm, opcode, dest, amount);
            }
        }
        Operation::CarrylessMultiply { selector, vex } => {
            let dest = registers[2];
            let src = registers[1];
            if vex {
                let left = registers[0];
                encoding::vex_immediate(asm, sse::PCLMULQDQ, dest, left, src, selector);
            } else {
                encoding::sse_immediate(asm, sse::PCLMULQDQ, dest, src, selector);
            }
        }
        Operation::VectorExtract32 { lane, sse41, vex } => {
            let src = registers[0];
            let dest = registers[1];
            if lane == 0 && vex {
                encoding::vex_unary(asm, sse::MOVD_FROM_VECTOR, src, dest);
            } else if lane == 0 {
                encoding::sse(asm, sse::MOVD_FROM_VECTOR, src, dest);
            } else if sse41 && vex {
                encoding::vex_unary_immediate(asm, sse::PEXTRD, src, dest, lane);
            } else if sse41 {
                encoding::sse_immediate(asm, sse::PEXTRD, src, dest, lane);
            } else {
                // Restore the source shuffle because this SSA input may remain live.
                let forward = 0xe4u8.rotate_right(u32::from(lane) * 2);
                let reverse = 0xe4u8.rotate_left(u32::from(lane) * 2);
                if vex {
                    encoding::vex_unary_immediate(asm, sse::PSHUFD, src, src, forward);
                    encoding::vex_unary(asm, sse::MOVD_FROM_VECTOR, src, dest);
                    encoding::vex_unary_immediate(asm, sse::PSHUFD, src, src, reverse);
                } else {
                    encoding::sse_immediate(asm, sse::PSHUFD, src, src, forward);
                    encoding::sse(asm, sse::MOVD_FROM_VECTOR, src, dest);
                    encoding::sse_immediate(asm, sse::PSHUFD, src, src, reverse);
                }
            }
        }
        Operation::CrcCall {
            bytes,
            castagnoli,
            abi,
        } => {
            let helper = helper(bytes, castagnoli, abi);
            let symbol = Symbol::Crc { bytes, castagnoli };
            super::fp_mode::guest_only(super::fp_mode::Callee::Helper(symbol));
            super::artifact::record_symbol(asm.offset().0 + 2, Address::new(helper, symbol));
            dynasm!(asm; .arch x64; mov rax, QWORD helper as i64; call rax);
        }
        _ => unreachable!("CRC primitive"),
    }
}

fn portable<const BYTES: u8, const CASTAGNOLI: bool>(mut crc: u32, mut value: u64) -> u32 {
    let poly = if CASTAGNOLI { 0x82f63b78 } else { 0xedb88320 };
    for _ in 0..BYTES {
        crc ^= u32::from(value as u8);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (poly & (crc & 1).wrapping_neg());
        }
        value >>= 8;
    }
    crc
}
extern "sysv64" fn sysv<const B: u8, const C: bool>(crc: u32, value: u64) -> u32 {
    portable::<B, C>(crc, value)
}
extern "win64" fn windows<const B: u8, const C: bool>(crc: u32, value: u64) -> u32 {
    portable::<B, C>(crc, value)
}
pub(super) fn helper(bytes: u8, castagnoli: bool, abi: Abi) -> usize {
    macro_rules! address {
        ($b:literal, $c:literal) => {
            match abi {
                Abi::SystemV => sysv::<$b, $c> as *const () as usize,
                Abi::Windows => windows::<$b, $c> as *const () as usize,
            }
        };
    }
    match (bytes, castagnoli) {
        (1, false) => address!(1, false),
        (2, false) => address!(2, false),
        (4, false) => address!(4, false),
        (8, false) => address!(8, false),
        (1, true) => address!(1, true),
        (2, true) => address!(2, true),
        (4, true) => address!(4, true),
        (8, true) => address!(8, true),
        _ => unreachable!(),
    }
}
