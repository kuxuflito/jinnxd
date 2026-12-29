use super::{Binary, Comparison, Logical, Operation, Saturating, Traversal, Unary, VectorInteger};
use crate::guest::{ExecutionMode, decode::Entry, vector_permutation::VectorOperand};

impl VectorInteger {
    pub(in crate::guest) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<Self> {
        if let Some(value) = super::high_narrow::decode(mode, word, entry) {
            return Some(value);
        }
        if let Some(value) = super::shifts::decode(mode, word, entry) {
            return Some(value);
        }
        if let Some(value) = super::narrowing::decode(mode, word, entry) {
            return Some(value);
        }
        if let Some(value) = super::widening::decode(mode, word, entry) {
            return Some(value);
        }
        let a64 = mode == ExecutionMode::A64;
        if !a64
            && (matches!(
                entry.emitter,
                "Vabs_V" | "Vneg_V" | "Vceq_Z" | "Vcge_Z" | "Vcgt_Z" | "Vcle_Z" | "Vclt_Z"
            ) && word & 1024 != 0
                || entry.factory == "OpCode32SimdRegElem" && word & 256 != 0
                || entry.emitter == "Vmul_I"
                    && word & (1 << if mode == ExecutionMode::Thumb { 28 } else { 24 }) != 0)
        {
            return None;
        }
        let operation = match entry.emitter {
            "Sdot_V" | "Udot_V" | "Sdot_Ve" | "Udot_Ve" => Operation::DotProduct,
            "Sqadd_S" | "Sqadd_V" | "Uqadd_S" | "Uqadd_V" | "Vqadd" => {
                Operation::Saturating(Saturating::Add)
            }
            "Sqsub_S" | "Sqsub_V" | "Uqsub_S" | "Uqsub_V" | "Vqsub" => {
                Operation::Saturating(Saturating::Subtract)
            }
            "Sqabs_S" | "Sqabs_V" => Operation::Saturating(Saturating::Absolute),
            "Sqneg_S" | "Sqneg_V" => Operation::Saturating(Saturating::Negate),
            "Sqdmulh_S" | "Sqdmulh_V" | "Sqdmulh_Ve" | "Vqdmulh" => {
                Operation::Saturating(Saturating::DoublingMultiplyHigh { round: false })
            }
            "Sqrdmulh_S" | "Sqrdmulh_V" | "Sqrdmulh_Ve" | "Vqrdmulh" => {
                Operation::Saturating(Saturating::DoublingMultiplyHigh { round: true })
            }
            "Suqadd_S" | "Suqadd_V" | "Usqadd_S" | "Usqadd_V" => {
                Operation::Saturating(Saturating::MixedAccumulate)
            }
            "Add_S" | "Addp_S" | "Addp_V" | "Addv_V" | "Vadd_I" | "Vpadd_I" => {
                Operation::Binary(Binary::Add)
            }
            "Sub_S" | "Vsub_I" => Operation::Binary(Binary::Subtract),
            "Mul_V" | "Mul_Ve" | "Vmul_I" | "Vmul_1" => Operation::Binary(Binary::Multiply),
            "Mla_V" | "Mla_Ve" | "Vmla_I" | "Vmla_1" => {
                Operation::MultiplyAccumulate { subtract: false }
            }
            "Mls_V" | "Mls_Ve" | "Vmls_I" | "Vmls_1" => {
                Operation::MultiplyAccumulate { subtract: true }
            }
            "Abs_S" | "Abs_V" | "Vabs_V" => Operation::Unary(Unary::Absolute),
            "Neg_S" | "Neg_V" | "Vneg_V" => Operation::Unary(Unary::Negate),
            "Cnt_V" | "Vcnt" => Operation::Unary(Unary::PopulationCount),
            "Cls_V" => Operation::Unary(Unary::LeadingSign),
            "Clz_V" => Operation::Unary(Unary::LeadingZero),
            "Rbit_V" => Operation::Unary(Unary::ReverseBits),
            "Shadd_V" | "Uhadd_V" | "Vhadd" => Operation::Half {
                subtract: false,
                round: false,
            },
            "Shsub_V" | "Uhsub_V" => Operation::Half {
                subtract: true,
                round: false,
            },
            "Srhadd_V" | "Urhadd_V" | "Vrhadd" => Operation::Half {
                subtract: false,
                round: true,
            },
            "Sabd_V" | "Uabd_V" | "Vabd_I" => Operation::AbsoluteDifference { accumulate: false },
            "Saba_V" | "Uaba_V" => Operation::AbsoluteDifference { accumulate: true },
            "Cmeq_S" | "Cmeq_V" | "Vceq_I" | "Vceq_Z" => Operation::Compare(Comparison::Equal),
            "Cmge_S" | "Cmge_V" | "Cmhs_S" | "Cmhs_V" | "Vcge_I" | "Vcge_Z" => {
                Operation::Compare(Comparison::GreaterEqual)
            }
            "Cmgt_S" | "Cmgt_V" | "Cmhi_S" | "Cmhi_V" | "Vcgt_I" | "Vcgt_Z" => {
                Operation::Compare(Comparison::Greater)
            }
            "Cmle_S" | "Cmle_V" | "Vcle_Z" => Operation::Compare(Comparison::LessEqual),
            "Cmlt_S" | "Cmlt_V" | "Vclt_Z" => Operation::Compare(Comparison::Less),
            "Cmtst_S" | "Cmtst_V" | "Vtst" => Operation::Compare(Comparison::Test),
            "Smax_V" | "Smaxp_V" | "Smaxv_V" | "Umax_V" | "Umaxp_V" | "Umaxv_V" | "Vmax_I"
            | "Vpmax_I" => Operation::MinMax { minimum: false },
            "Smin_V" | "Sminp_V" | "Sminv_V" | "Umin_V" | "Uminp_V" | "Uminv_V" | "Vmin_I"
            | "Vpmin_I" => Operation::MinMax { minimum: true },
            "Vand_I" => Operation::Logical(Logical::And),
            "Vbic_I" => Operation::Logical(Logical::AndNot),
            "Vorr_I" => Operation::Logical(Logical::Or),
            "Vorn_I" => Operation::Logical(Logical::OrNot),
            "Veor_I" => Operation::Logical(Logical::Xor),
            "Vmvn_I" => Operation::Logical(Logical::Not),
            "Vbsl" => Operation::Logical(Logical::Select),
            "Vbit" => Operation::Logical(Logical::Insert),
            "Vbif" => Operation::Logical(Logical::InsertNot),
            _ => return None,
        };
        let size = if a64 {
            (word >> 22) & 3
        } else if entry.factory == "OpCode32SimdCmpZ" {
            (word >> 18) & 3
        } else if entry.factory == "OpCode32SimdBinary" {
            3
        } else {
            (word >> 20) & 3
        };
        let element_bytes = if matches!(
            operation,
            Operation::Unary(Unary::PopulationCount | Unary::ReverseBits)
        ) {
            1
        } else {
            1 << size
        };
        let traversal = match entry.emitter {
            "Addp_S" | "Addp_V" | "Smaxp_V" | "Sminp_V" | "Umaxp_V" | "Uminp_V" | "Vpadd_I"
            | "Vpmax_I" | "Vpmin_I" => Traversal::Pair,
            "Addv_V" | "Smaxv_V" | "Sminv_V" | "Umaxv_V" | "Uminv_V" => Traversal::Across,
            _ => Traversal::Parallel,
        };
        let zero = matches!(operation, Operation::Compare(_))
            && matches!(entry.factory, "OpCodeSimd" | "OpCode32SimdCmpZ");
        let signed = if a64 {
            matches!(
                entry.emitter,
                "Sdot_V"
                    | "Sdot_Ve"
                    | "Abs_S"
                    | "Abs_V"
                    | "Neg_S"
                    | "Neg_V"
                    | "Sabd_V"
                    | "Saba_V"
                    | "Shadd_V"
                    | "Shsub_V"
                    | "Srhadd_V"
                    | "Cmge_S"
                    | "Cmge_V"
                    | "Cmgt_S"
                    | "Cmgt_V"
                    | "Cmle_S"
                    | "Cmle_V"
                    | "Cmlt_S"
                    | "Cmlt_V"
                    | "Smax_V"
                    | "Smaxp_V"
                    | "Smaxv_V"
                    | "Smin_V"
                    | "Sminp_V"
                    | "Sminv_V"
                    | "Sqabs_S"
                    | "Sqabs_V"
                    | "Sqneg_S"
                    | "Sqneg_V"
                    | "Sqadd_S"
                    | "Sqadd_V"
                    | "Sqsub_S"
                    | "Sqsub_V"
                    | "Sqdmulh_S"
                    | "Sqdmulh_V"
                    | "Sqdmulh_Ve"
                    | "Sqrdmulh_S"
                    | "Sqrdmulh_V"
                    | "Sqrdmulh_Ve"
                    | "Suqadd_S"
                    | "Suqadd_V"
            )
        } else {
            matches!(
                operation,
                Operation::Unary(Unary::Absolute | Unary::Negate)
                    | Operation::Saturating(Saturating::DoublingMultiplyHigh { .. })
            ) || zero
                || word & (1 << if mode == ExecutionMode::Thumb { 28 } else { 24 }) == 0
        };
        let (mut destination, mut n, mut m, m_element) = if a64 {
            let bytes = if word & (1 << 30) != 0 { 16 } else { 8 };
            let operand = |register| VectorOperand {
                register,
                offset: 0,
                bytes,
            };
            let element = if entry.factory == "OpCodeSimdRegElem" {
                Some(if size == 1 {
                    (((word >> 20) & 3) | ((word >> 9) & 4)) as u8
                } else {
                    (((word >> 21) & 1) | ((word >> 10) & 2)) as u8
                })
            } else {
                None
            };
            let m_index = ((word >> 16)
                & if element.is_some() && size == 1 {
                    15
                } else {
                    31
                }) as u8;
            (
                operand((word & 31) as u8),
                operand(((word >> 5) & 31) as u8),
                operand(m_index),
                element,
            )
        } else {
            let d = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
            let n = (((word >> 3) & 16) | ((word >> 16) & 15)) as u8;
            let m = (((word >> 1) & 16) | (word & 15)) as u8;
            let element = entry.factory == "OpCode32SimdRegElem";
            let quad = word
                & (1 << if element {
                    if mode == ExecutionMode::Thumb { 28 } else { 24 }
                } else {
                    6
                })
                != 0;
            let scalar_index = if size == 1 {
                ((word >> 3) & 1) | ((word >> 4) & 2) | ((word << 2) & 28)
            } else {
                ((word >> 5) & 1) | ((word << 1) & 30)
            };
            let m_operand = if element {
                VectorOperand {
                    register: (scalar_index >> (4 - size)) as u8,
                    offset: 0,
                    bytes: 16,
                }
            } else {
                VectorOperand::a32(m, quad)
            };
            let unary = matches!(entry.factory, "OpCode32SimdCmpZ")
                || matches!(operation, Operation::Logical(Logical::Not));
            (
                VectorOperand::a32(d, quad),
                VectorOperand::a32(if unary { m } else { n }, quad),
                m_operand,
                if element {
                    Some((scalar_index & ((1 << (4 - size)) - 1)) as u8)
                } else {
                    None
                },
            )
        };
        if a64 && (entry.emitter.ends_with("_S") || matches!(traversal, Traversal::Across)) {
            destination.bytes = element_bytes;
            if matches!(traversal, Traversal::Pair) {
                n.bytes = element_bytes * 2;
            }
        }
        if m_element.is_some() {
            m.bytes = 16;
        }
        Some(Self {
            operation,
            destination,
            n,
            m,
            element_bytes,
            m_element,
            traversal,
            signed,
            zero,
            a64,
        })
    }
}
