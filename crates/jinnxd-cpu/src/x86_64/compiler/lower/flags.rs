use super::{Binary, Builder};
use crate::a64::Width;
use regalloc2::VReg;

#[derive(Clone)]
pub(in crate::x86_64::compiler) enum Source {
    Arithmetic {
        operation: Binary,
        width: Width,
        left: VReg,
        right: VReg,
        result: VReg,
        immediate: Option<u64>,
    },
    Fp {
        n: VReg,
        m: VReg,
        first: Option<VReg>,
        double: bool,
        fallback: u8,
    },
    Chain {
        first: VReg,
        inner: Box<Source>,
        fallback: u8,
    },
}
impl Builder {
    pub fn packed_flags(&mut self) -> VReg {
        if super::super::flags::enabled() {
            self.snapshots(&[super::super::flags::OFFSET])[0]
        } else {
            self.flags()
        }
    }
    pub(super) fn write_packed(&mut self, value: VReg) {
        self.lazy_flags = None;
        self.write_home(
            if super::super::flags::enabled() {
                super::super::flags::OFFSET
            } else {
                Self::flags_offset()
            },
            value,
        );
    }
    pub fn condition(&mut self, condition: u8) -> VReg {
        if condition >= 14 {
            return self.constant(1);
        }
        if !super::super::flags::enabled() {
            let flags = self.flags();
            return self
                .ir
                .unary(super::Operation::Condition(condition), Some(flags));
        }
        if let Some(source) = self.lazy_flags.clone()
            && let Some(value) = self.lazy_condition(&source, condition)
        {
            return value;
        }
        let flags = self.packed_flags();
        self.ir.packed_condition(condition, flags)
    }
    fn lazy_condition(&mut self, source: &Source, condition: u8) -> Option<VReg> {
        match source {
            Source::Fp {
                n,
                m,
                first,
                double,
                fallback,
            } => Some(
                self.ir
                    .fp_flags(*n, *m, *first, *double, Some(condition), *fallback),
            ),
            Source::Arithmetic {
                operation,
                width,
                left,
                right,
                result,
                immediate,
            } => match operation {
                Binary::Subtract => Some(
                    self.ir
                        .flag_compare(*operation, *width, condition, *left, *right),
                ),
                Binary::And => match condition {
                    2 | 8 | 6 => Some(self.constant(0)),
                    3 | 9 | 7 => Some(self.constant(1)),
                    _ => Some(
                        self.ir
                            .flag_compare(*operation, *width, condition, *left, *right),
                    ),
                },
                Binary::Add => {
                    if let Some(immediate) = immediate
                        && matches!(condition, 0 | 1 | 10..=13)
                    {
                        let right = self.constant(0u64.wrapping_sub(*immediate));
                        return Some(self.ir.flag_compare(
                            Binary::Subtract,
                            *width,
                            condition,
                            *left,
                            right,
                        ));
                    }
                    let zero = self.constant(0);
                    let (a, b, cond) = match condition {
                        0 | 1 | 4 | 5 => (*result, zero, condition),
                        2 => (*result, *left, 3),
                        3 => (*result, *left, 2),
                        _ => return None,
                    };
                    Some(self.ir.flag_compare(Binary::Subtract, *width, cond, a, b))
                }
                _ => None,
            },
            Source::Chain {
                first,
                inner,
                fallback,
            } => {
                let inner = self.lazy_condition(inner, condition)?;
                let holds = crate::a64::condition_holds(
                    condition,
                    crate::a64::Nzcv::from_bits(u32::from(*fallback) << 28),
                );
                let other = self.constant(u64::from(holds));
                Some(self.ir.select(*first, inner, other))
            }
        }
    }
}

impl Builder {
    pub fn floating_flags(&mut self, decoded: crate::guest::DecodedInstruction) -> bool {
        if !super::super::flags::lazy_fp(decoded) {
            return false;
        }
        let crate::guest::Semantics::Floating(value) = decoded.semantics() else {
            unreachable!()
        };
        let n = self.read_vector(value.rn);
        let m = if value.zero {
            self.ir.vector_unary(
                super::Operation::VectorZero {
                    vex: decoded.options().avx,
                },
                None,
            )
        } else {
            self.read_vector(value.rm)
        };
        let (first, fallback) = if let Some((condition, fallback)) = value.conditional {
            (Some(self.condition(condition)), fallback)
        } else {
            (None, 0)
        };
        let flags = self
            .ir
            .fp_flags(n, m, first, value.double(), None, fallback);
        self.write_packed(flags);
        self.lazy_flags = Some(Source::Fp {
            n,
            m,
            first,
            double: value.double(),
            fallback,
        });
        true
    }
}

impl Builder {
    pub fn branch_condition(
        &mut self,
        condition: u8,
    ) -> (Option<super::super::flags::BranchComparison>, Vec<VReg>) {
        use super::super::flags::{BranchComparison, Comparison, Packed};
        let value = self.condition(condition);
        let Some(last) = self.ir.nodes.last() else {
            return (None, vec![value]);
        };
        let (compare, first, fallback) = if matches!(last.operation, super::Operation::Select)
            && last.operands[3].vreg() == value
        {
            let fallback = last.operands[2].vreg();
            let fallback = self
                .constants
                .iter()
                .find_map(|(constant, v)| (*v == fallback).then_some(*constant != 0));
            if let Some(fallback) = fallback {
                (
                    last.operands[1].vreg(),
                    Some(last.operands[0].vreg()),
                    Some(fallback),
                )
            } else {
                return (None, vec![value]);
            }
        } else {
            (value, None, None)
        };
        let Some(index) = self.ir.nodes.iter().rposition(|node| {
            node.operands
                .last()
                .is_some_and(|operand| operand.vreg() == compare)
        }) else {
            return (None, vec![value]);
        };
        let node = &self.ir.nodes[index];
        let (comparison, mut inputs, fallback) = match node.operation {
            super::Operation::PackedFlags(Packed::Compare {
                operation,
                width,
                condition,
                immediate: None,
            }) => (
                Comparison::Integer {
                    operation,
                    width,
                    condition,
                    immediate: None,
                },
                vec![node.operands[0].vreg(), node.operands[1].vreg()],
                fallback,
            ),
            super::Operation::PackedFlags(Packed::Fp {
                double,
                condition: Some(condition),
                fallback: rank,
                predicated,
            }) if first.is_none() => {
                let mut inputs = vec![node.operands[0].vreg(), node.operands[1].vreg()];
                if predicated {
                    inputs.insert(0, node.operands[2].vreg());
                }
                (
                    Comparison::Floating { double, condition },
                    inputs,
                    predicated.then(|| {
                        crate::a64::condition_holds(
                            condition,
                            crate::a64::Nzcv::from_bits(u32::from(rank) << 28),
                        )
                    }),
                )
            }
            _ => return (None, vec![value]),
        };
        if let Some(first) = first {
            self.ir.nodes.pop();
            inputs.insert(0, first);
        }
        self.ir.nodes.remove(index);
        (
            Some(BranchComparison {
                comparison,
                fallback,
            }),
            inputs,
        )
    }
}
