//! Field reader for one 128-bit Ampere instruction. Every field a decoder reads
//! is recorded; [`Fields::finish`] rejects an instruction with a set bit no
//! decoder read, so an unknown modifier is a translation failure rather than
//! an ignored field.
use crate::ir::{Builder, Opcode, Value};
use std::ops::Range;

/// The opcode, execution predicate and scheduling controls are validated by
/// the instruction decoder before any family reads its fields.
const DECODED: u128 = 0xffff | (u128::MAX << 105);
const ZERO_UNIFORM: u32 = 63;
/// The register index of `PT`, the predicate that always holds and discards writes.
const TRUE_PREDICATE_INDEX: u8 = 7;

pub(super) struct Fields {
    bits: u128,
    read: u128,
}

impl Fields {
    pub(super) fn new([low, high]: [u64; 2]) -> Self {
        Self {
            bits: u128::from(low) | (u128::from(high) << 64),
            read: DECODED,
        }
    }

    pub(super) fn get(&mut self, range: Range<u32>) -> u32 {
        let width = range.end - range.start;
        let mask = (1u128 << width) - 1;
        self.read |= mask << range.start;
        ((self.bits >> range.start) & mask) as u32
    }

    pub(super) fn bit(&mut self, index: u32) -> bool {
        self.get(index..index + 1) != 0
    }

    /// A signed field, sign-extended from its top bit.
    pub(super) fn signed(&mut self, range: Range<u32>) -> i32 {
        let width = range.end - range.start;
        let value = self.get(range);
        ((value << (32 - width)) as i32) >> (32 - width)
    }

    /// Reads a field that must hold `expected`.
    pub(super) fn expect(&mut self, range: Range<u32>, expected: u32) -> Option<()> {
        (self.get(range) == expected).then_some(())
    }

    /// The decoded instruction when no unread bit is set.
    pub(super) fn finish<T>(self, decoded: T) -> Option<T> {
        (self.bits & !self.read == 0).then_some(decoded)
    }

    pub(super) fn gpr(&mut self, start: u32) -> u8 {
        self.get(start..start + 8) as u8
    }

    pub(super) fn gpr_value(&mut self, start: u32) -> Value {
        Value::gpr(self.gpr(start))
    }

    /// Uniform registers occupy six bits; the two bits after them must be clear.
    pub(super) fn uniform(&mut self, start: u32) -> Option<u8> {
        let index = self.get(start..start + 6) as u8;
        self.expect(start + 6..start + 8, 0)?;
        Some(index)
    }

    pub(super) fn uniform_value(&mut self, start: u32) -> Option<Value> {
        self.uniform(start).map(Value::uniform)
    }

    /// A predicate source: a three-bit index and its inversion bit.
    pub(super) fn predicate(&mut self, start: u32, invert: u32) -> Predicate {
        Predicate {
            index: self.get(start..start + 3) as u8,
            inverted: self.bit(invert),
            uniform: false,
        }
    }

    /// A predicate source whose three-bit field holds `PT`'s index minus the
    /// register's: 0 selects `PT` and 7 selects `P0`. Global loads encode their
    /// zero-fill predicate this way.
    pub(super) fn reversed_predicate(&mut self, start: u32, invert: u32) -> Predicate {
        Predicate {
            index: TRUE_PREDICATE_INDEX - self.get(start..start + 3) as u8,
            inverted: self.bit(invert),
            uniform: false,
        }
    }

    pub(super) fn uniform_predicate(&mut self, start: u32, invert: u32) -> Predicate {
        Predicate {
            uniform: true,
            ..self.predicate(start, invert)
        }
    }

    pub(super) fn predicate_destination(
        &mut self,
        start: u32,
        uniform: bool,
    ) -> PredicateDestination {
        PredicateDestination {
            index: self.get(start..start + 3) as u8,
            uniform,
        }
    }

    /// A 32-bit constant-buffer operand at bits 32..59, with the bindless flag
    /// at bit 91. Unaligned and bindless forms are unsupported.
    pub(super) fn constant_buffer(&mut self) -> Option<Value> {
        if self.bit(91) {
            return None;
        }
        self.expect(32..38, 0)?;
        let offset = self.get(38..54);
        let slot = self.get(54..59);
        constant_word(slot, offset)
    }

    pub(super) fn is_zero_uniform(index: u8) -> bool {
        u32::from(index) == ZERO_UNIFORM
    }
}

pub(super) fn constant_word(slot: u32, offset: u32) -> Option<Value> {
    (crate::readable_constant_word(slot, offset / 4) && offset.is_multiple_of(4)).then_some(
        Value::ConstantBuffer {
            slot: slot as u8,
            word: offset / 4,
        },
    )
}

/// A predicate operand; index 7 reads true in both register files.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Predicate {
    pub(super) index: u8,
    pub(super) inverted: bool,
    pub(super) uniform: bool,
}

impl Predicate {
    /// `PT`, which always holds.
    pub(super) const TRUE: Self = Self {
        index: TRUE_PREDICATE_INDEX,
        inverted: false,
        uniform: false,
    };

    pub(super) fn is_constant(self, value: bool) -> bool {
        self.index == TRUE_PREDICATE_INDEX && self.inverted != value
    }

    pub(super) fn and(self, other: Self, builder: &mut Builder) -> Value {
        let left = self.read(builder);
        let right = other.read(builder);
        builder.binary(Opcode::BitwiseAnd, left, right)
    }

    /// The predicate as zero or all ones, read at this point of the program.
    pub(super) fn read(self, builder: &mut Builder) -> Value {
        let value = if self.uniform {
            Value::uniform_predicate(self.index)
        } else {
            Value::predicate(self.index)
        };
        match (value, self.inverted) {
            (Value::Constant(constant), true) => Value::Constant(!constant),
            (value, true) => builder.unary(Opcode::BitwiseNot, value),
            (value, false) => value,
        }
    }
}

/// A predicate destination register in either file; `PT`'s index discards writes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PredicateDestination {
    pub(super) index: u8,
    pub(super) uniform: bool,
}

impl PredicateDestination {
    /// Whether writes to the destination are discarded.
    pub(super) fn is_discarded(self) -> bool {
        self.index == TRUE_PREDICATE_INDEX
    }

    pub(super) fn write(self, builder: &mut Builder, value: Value) {
        if self.is_discarded() {
            return;
        }
        let destination = if self.uniform {
            Value::uniform_predicate(self.index)
        } else {
            Value::predicate(self.index)
        };
        builder.copy(destination, value);
    }
}
