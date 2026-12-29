use super::{
    Builder,
    locals::{Invalidation, LocalOperation},
};
use crate::{
    a64::{A64State, Instruction, SimdInstruction},
    guest::{
        DecodedInstruction, ExecutionMode, Semantics,
        a32::{A32Instruction, alu},
        floating::{
            Operation, View,
            integer_convert::{Direction, View as IntegerView},
        },
        vector_permutation::Operation as Permutation,
    },
};
use std::mem::offset_of;

impl Builder {
    /// Discard only proven-dead NZCV before a native call or return boundary.
    /// The baseline local bank must forget its pending flag store as well.
    pub(crate) fn discard_call_flags(&mut self) {
        let offset = super::super::flags::OFFSET;
        self.dirty.remove(&offset);
        self.lazy_flags = None;
        self.invalidate_scalar(offset);
        let zero = self.constant(0);
        self.homes.insert(offset, zero);
    }

    /// A translated callee can change every architectural home. Context reads
    /// need fresh definitions, while pinned results come from the return ABI.
    pub(crate) fn invalidate_guest_call(&mut self) {
        assert!(self.dirty.is_empty() && self.dirty_vectors.is_empty());
        self.local_event(LocalOperation::Invalidate(Invalidation::All));
        self.homes.clear();
        self.vectors.clear();
        self.constants.clear();
        self.lazy_flags = None;
        self.context = None;
        self.memory_base = None;
        self.configure_pinned(self.pinned);
    }
    pub fn invalidate_native(&mut self, decoded: DecodedInstruction) {
        assert!(self.dirty.is_empty());
        if matches!(decoded.semantics(), Semantics::Trap(_)) {
            self.local_event(LocalOperation::Invalidate(Invalidation::All));
            self.homes.clear();
            self.vectors.clear();
            self.constants.clear();
            self.lazy_flags = None;
            self.context = None;
            self.memory_base = None;
            return;
        }
        if matches!(
            decoded.semantics(),
            Semantics::Floating(_)
                | Semantics::FloatConvert(_)
                | Semantics::IntegerConvert(_)
                | Semantics::VectorInteger(_)
        ) {
            self.invalidate_scalar(crate::x86_64::compiler::layout::registers(offset_of!(
                A64State, fpsr
            )));
        }
        let (general, vectors, flags) = match decoded.semantics() {
            Semantics::Noop
            | Semantics::Barrier
            | Semantics::ClearExclusive
            | Semantics::Trap(_) => (false, false, false),
            Semantics::Floating(value) => {
                let flags = matches!(value.operation, Operation::Flags(_));
                if flags && decoded.mode() != ExecutionMode::A64 {
                    self.invalidate_scalar(super::super::a32::fp_flags_offset());
                }
                if !flags {
                    let register = match value.view {
                        View::A64 { .. } => value.rd,
                        View::A32Scalar if !value.double() => value.rd / 4,
                        View::A32Scalar | View::A32Vector { .. } => value.rd / 2,
                    };
                    self.invalidate_vector(register);
                }
                (false, false, flags)
            }
            Semantics::VectorInteger(value) => {
                self.invalidate_vector(value.destination.register);
                (false, false, false)
            }
            Semantics::VectorPermutation(value) => {
                self.invalidate_vector(value.destination.register);
                if matches!(value.operation, Permutation::Swap)
                    || value.a32 && matches!(value.operation, Permutation::Shuffle { .. })
                {
                    self.invalidate_vector(value.m.register);
                }
                (false, false, false)
            }
            Semantics::Crypto(value) => {
                self.invalidate_vector(value.destination.register);
                (false, false, false)
            }
            Semantics::FloatConvert(_) => (false, true, false),
            Semantics::IntegerConvert(value) => match (value.view, value.direction) {
                (IntegerView::General, Direction::FloatToInteger(_)) => {
                    self.invalidate_general(value.rd);
                    (false, false, false)
                }
                _ => (false, true, false),
            },
            Semantics::A32(A32Instruction::Alu(value)) => {
                if !matches!(
                    value.operation,
                    alu::Operation::Cmp
                        | alu::Operation::Cmn
                        | alu::Operation::Tst
                        | alu::Operation::Teq
                ) && value.destination != 15
                {
                    self.invalidate_scalar(super::super::super::register_offset(value.destination));
                }
                (false, false, true)
            }
            _ => (true, true, true),
        };
        self.invalidate_banks(general, vectors, flags);
        if decoded.mode() == ExecutionMode::Thumb {
            self.invalidate_scalar(super::super::a32::it_offset());
        }
        if let Semantics::Floating(value) = decoded.semantics()
            && matches!(
                value.view,
                View::A64 { scalar: true, .. } | View::A64 { quad: false, .. }
            )
            && !matches!(value.operation, Operation::Flags(_))
        {
            let offset = super::super::super::fp::vector_offset(value.rd) + 8;
            let zero = self.constant(0);
            self.homes.insert(offset, zero);
            self.local_event(LocalOperation::Known {
                home: super::Home::Scalar(offset),
                value: zero,
            });
        }
        self.lazy_flags = None;
        self.constants.clear();
    }
    /// Inline emitters write guest state directly, so the home of every
    /// location they can write must be dropped before a later instruction
    /// reads it.
    pub(super) fn invalidate_inline(&mut self, instruction: Instruction) {
        match instruction {
            Instruction::Simd(simd) => match simd {
                SimdInstruction::ToGeneral { destination, .. } => {
                    self.invalidate_general(destination)
                }
                SimdInstruction::Duplicate { .. }
                | SimdInstruction::Insert { .. }
                | SimdInstruction::Logical { .. }
                | SimdInstruction::Arithmetic { .. } => self.invalidate_banks(false, true, false),
            },
            Instruction::Integer(_)
            | Instruction::Scalar(_)
            | Instruction::Tls(_)
            | Instruction::Branch(_) => self.invalidate_banks(true, false, true),
            _ => {
                self.local_event(LocalOperation::Invalidate(Invalidation::All));
                self.homes.clear();
                self.vectors.clear();
            }
        }
        self.lazy_flags = None;
        self.constants.clear();
    }
    /// Register 31 is XZR here, which has no home.
    fn invalidate_general(&mut self, register: u8) {
        if register != 31 {
            self.invalidate_scalar(super::super::super::register_offset(register));
        }
    }
    fn invalidate_scalar(&mut self, offset: i32) {
        self.homes.remove(&offset);
        self.local_event(LocalOperation::Invalidate(Invalidation::Scalar(offset)));
    }
    pub(super) fn invalidate_vector(&mut self, register: u8) {
        let offset = super::super::super::fp::vector_offset(register);
        self.local_event(LocalOperation::Invalidate(Invalidation::Vector(offset)));
        self.vectors.remove(&offset);
        self.homes.remove(&offset);
        self.homes.remove(&(offset + 8));
    }
    fn invalidate_banks(&mut self, general: bool, vectors: bool, flags: bool) {
        if general || vectors || flags {
            self.local_event(LocalOperation::Invalidate(Invalidation::Banks {
                general,
                vectors,
                flags,
            }));
        }
        if vectors {
            self.vectors.clear();
        }
        let vector_start = crate::x86_64::compiler::layout::registers(offset_of!(A64State, v));
        let vector_end = vector_start + 32 * 16;
        let it = super::super::a32::it_offset();
        self.homes.retain(|offset, _| {
            if *offset == it {
                return true;
            }
            if *offset == Self::flags_offset() || *offset == super::super::flags::OFFSET {
                !flags
            } else if (vector_start..vector_end).contains(offset) {
                !vectors
            } else {
                !general
            }
        });
    }
}
