//! Integer arithmetic, logic and bit-field instructions in both register files.
use super::alu::{self, File, Operand};
use super::fields::{Fields, Predicate, PredicateDestination};
use super::shift::Funnel;
use crate::ir::{Builder, Opcode, Value};

#[derive(Clone, Copy)]
pub(super) struct Instruction {
    destination: Destination,
    kind: Kind,
}

/// A 32-bit destination register, or the first register of a pair.
#[derive(Clone, Copy)]
pub(super) struct Destination {
    file: File,
    index: u8,
}

impl Destination {
    pub(super) fn decode(fields: &mut Fields, file: File) -> Option<Self> {
        let index = match file {
            File::Ordinary => fields.gpr(16),
            File::Uniform => fields.uniform(16)?,
        };
        Some(Self { file, index })
    }

    pub(super) fn ordinary(index: u8) -> Self {
        Self {
            file: File::Ordinary,
            index,
        }
    }

    fn zero(self) -> u8 {
        match self.file {
            File::Ordinary => 255,
            File::Uniform => 63,
        }
    }

    /// The register `offset` places after this one; the zero register stays zero.
    pub(super) fn value(self, offset: u8) -> Value {
        if self.index == self.zero() {
            return Value::Constant(0);
        }
        let index = self.index.wrapping_add(offset);
        match self.file {
            File::Ordinary => Value::gpr(index),
            File::Uniform => Value::uniform(index),
        }
    }

    /// Whether `count` consecutive registers starting here are aligned to the
    /// count and end before the zero register.
    pub(super) fn is_aligned(self, count: u8) -> bool {
        self.index == self.zero()
            || (self.index.is_multiple_of(count)
                && u32::from(self.index) + u32::from(count) <= u32::from(self.zero()))
    }

    pub(super) fn write(self, builder: &mut Builder, values: &[Value]) {
        for (offset, &value) in values.iter().enumerate() {
            builder.copy(self.value(offset as u8), value);
        }
    }
}

/// An integer input with an optional negation, which is two's-complement in
/// ordinary forms and bitwise inversion in the extended carry forms.
#[derive(Clone, Copy)]
struct Term {
    value: Value,
    negated: bool,
}

impl Term {
    fn inverted(self, builder: &mut Builder) -> Value {
        if self.negated {
            builder.unary(Opcode::BitwiseNot, self.value)
        } else {
            self.value
        }
    }

    fn negate(self, builder: &mut Builder) -> Value {
        if self.negated {
            builder.unary(Opcode::Negate, self.value)
        } else {
            self.value
        }
    }
}

/// The word `LEA` shifts into the high result with `.HI`.
#[derive(Clone, Copy)]
enum HighWord {
    /// The low form shifts the low word alone.
    None,
    Register(Value),
    /// `.SX32`: the sign extension of the shifted operand.
    SignOfShifted,
}

#[derive(Clone, Copy)]
enum Kind {
    Move(Value),
    AddThree {
        terms: [Term; 3],
        extended: bool,
        carry: [Predicate; 2],
        overflow: [PredicateDestination; 2],
    },
    MultiplyAdd {
        sources: [Value; 2],
        addend: Term,
        carry: Option<Predicate>,
        overflow: PredicateDestination,
    },
    /// The high word of the product plus the 64-bit addend pair.
    MultiplyHigh {
        sources: [Value; 2],
        addend: [Value; 2],
        signed: bool,
        carry: Option<Predicate>,
        overflow: PredicateDestination,
    },
    MultiplyWide {
        sources: [Value; 2],
        addend: [Value; 2],
        signed: bool,
        carry: Option<Predicate>,
        overflow: PredicateDestination,
    },
    Logic {
        sources: [Value; 3],
        table: u8,
        nonzero: PredicateDestination,
    },
    ShiftAdd {
        shifted: Term,
        high: HighWord,
        addend: Term,
        shift: u32,
        carry: Option<Predicate>,
        overflow: PredicateDestination,
    },
    Funnel(Funnel, [Value; 3]),
    Select {
        sources: [Value; 2],
        condition: Predicate,
    },
    MinimumMaximum {
        sources: [Value; 2],
        minimum: Predicate,
        signed: bool,
    },
    Absolute(Value),
    Permute {
        sources: [Value; 3],
        mode: u32,
    },
    SignExtend {
        sources: [Value; 2],
        signed: bool,
        wrap: bool,
    },
    BitMask {
        sources: [Value; 2],
        wrap: bool,
    },
    BitCount(Term),
    Reverse(Value),
    FindLeading {
        source: Term,
        signed: bool,
        shift_amount: bool,
    },
    DotProduct {
        sources: [Value; 3],
        signed: [bool; 2],
    },
    AbsoluteDifference([Value; 3]),
    /// `I2I.SAT`: a signed word clamped to the range of a narrower type.
    Saturate {
        source: Value,
        range: [i32; 2],
    },
}

fn term(fields: &mut Fields, operand: Operand) -> Term {
    Term {
        value: operand.value,
        negated: operand.negated(fields),
    }
}

fn inverted(fields: &mut Fields, operand: Operand) -> Term {
    Term {
        value: operand.value,
        negated: operand.inverted(fields),
    }
}

pub(super) fn predicate(fields: &mut Fields, start: u32, file: File) -> Predicate {
    match file {
        File::Ordinary => fields.predicate(start, start + 3),
        File::Uniform => fields.uniform_predicate(start, start + 3),
    }
}

pub(super) fn predicate_destination(
    fields: &mut Fields,
    start: u32,
    file: File,
) -> PredicateDestination {
    fields.predicate_destination(start, file == File::Uniform)
}

fn values<const N: usize>(operands: [Operand; N]) -> [Value; N] {
    operands.map(|operand| operand.value)
}

/// `base` is the opcode without its operand form bits.
pub(super) fn decode(base: u32, fields: &mut Fields) -> Option<Instruction> {
    let file = if alu::UNIFORM_OPCODES.contains(&base) {
        fields.expect(91..92, 1)?;
        File::Uniform
    } else {
        File::Ordinary
    };
    let destination = Destination::decode(fields, file)?;
    let kind = match base {
        0x002 => {
            let source = alu::one(fields, file)?;
            // The quad lane mask must select every lane.
            fields.expect(72..76, 15)?;
            Kind::Move(source.value)
        }
        0x010 | 0x090 => add_three(fields, file)?,
        0x011 | 0x091 => shift_add(fields, file)?,
        0x012 | 0x092 => {
            let sources = values(alu::three(fields, file)?);
            let table = fields.get(72..80) as u8;
            // The predicate output reports a nonzero result. Its input must be
            // false and the AND form clear.
            fields.expect(80..81, 0)?;
            let nonzero = predicate_destination(fields, 81, file);
            if !predicate(fields, 87, file).is_constant(false) {
                return None;
            }
            Kind::Logic {
                sources,
                table,
                nonzero,
            }
        }
        0x013 => Kind::Absolute(alu::one(fields, file)?.value),
        0x014 => {
            let sources = values(alu::three(fields, file)?);
            fields.expect(81..84, 7)?;
            Kind::AbsoluteDifference(sources)
        }
        0x016 | 0x096 => {
            let sources = values(alu::three(fields, file)?);
            let mode = fields.get(72..75);
            if mode == 7 {
                return None;
            }
            Kind::Permute { sources, mode }
        }
        0x007 | 0x087 => Kind::Select {
            sources: values(alu::two(fields, file)?),
            condition: predicate(fields, 87, file),
        },
        0x017 => Kind::MinimumMaximum {
            sources: values(alu::two(fields, file)?),
            signed: fields.bit(73),
            minimum: predicate(fields, 87, file),
        },
        0x019 | 0x099 => {
            let sources = values(alu::three(fields, file)?);
            Kind::Funnel(super::shift::decode(fields)?, sources)
        }
        0x01a | 0x09a => Kind::SignExtend {
            sources: values(alu::two(fields, file)?),
            signed: fields.bit(73),
            wrap: fields.bit(75),
        },
        0x01b | 0x09b => Kind::BitMask {
            sources: values(alu::two(fields, file)?),
            wrap: fields.bit(75),
        },
        0x024 | 0x0a4 => multiply_add(fields, file)?,
        0x025 | 0x0a5 => multiply_wide(fields, file, destination)?,
        0x027 => {
            let [a, b, c] = alu::three(fields, file)?;
            let signed = fields.bit(73);
            let extended = fields.bit(74);
            let overflow = predicate_destination(fields, 81, file);
            let carry = predicate(fields, 87, file);
            if !extended && !carry.is_constant(false) {
                return None;
            }
            Kind::MultiplyHigh {
                sources: [a.value, b.value],
                addend: addend_pair(c, file)?,
                signed,
                carry: extended.then_some(carry),
                overflow,
            }
        }
        0x038 => {
            let source = alu::one(fields, file)?.value;
            // The source is a signed word and the result always saturates.
            let range = match fields.get(76..78) {
                0 => [0, 255],
                1 => [-128, 127],
                2 => [0, 65_535],
                _ => [-32_768, 32_767],
            };
            Kind::Saturate { source, range }
        }
        0x026 => Kind::DotProduct {
            sources: values(alu::three(fields, file)?),
            signed: [fields.bit(73), fields.bit(74)],
        },
        0x100 | 0x0bd => {
            let source = alu::one(fields, file)?;
            let source = inverted(fields, source);
            fields.expect(81..84, 7)?;
            Kind::FindLeading {
                source,
                signed: fields.bit(73),
                shift_amount: fields.bit(74),
            }
        }
        0x101 | 0x0be => Kind::Reverse(alu::one(fields, file)?.value),
        0x109 | 0x0bf => {
            let source = alu::one(fields, file)?;
            Kind::BitCount(inverted(fields, source))
        }
        _ => return None,
    };
    Some(Instruction { destination, kind })
}

fn add_three(fields: &mut Fields, file: File) -> Option<Kind> {
    let operands = alu::three(fields, file)?;
    let extended = fields.bit(74);
    let terms = operands.map(|operand| term(fields, operand));
    let carry = [predicate(fields, 87, file), predicate(fields, 77, file)];
    let overflow = [
        predicate_destination(fields, 81, file),
        predicate_destination(fields, 84, file),
    ];
    // The write order of two outputs to one predicate is not established.
    if overflow[0].index == overflow[1].index && !overflow[0].is_discarded() {
        return None;
    }
    if !extended && carry.iter().any(|carry| !carry.is_constant(false)) {
        return None;
    }
    Some(Kind::AddThree {
        terms,
        extended,
        carry,
        overflow,
    })
}

fn shift_add(fields: &mut Fields, file: File) -> Option<Kind> {
    let [a, b, c] = alu::three(fields, file)?;
    let extended = fields.bit(74);
    let high = fields.bit(80);
    // `.SX32` takes the high word from the sign of the shifted operand.
    let sign_extended = fields.bit(73);
    let shift = fields.get(75..80);
    let shifted = Term {
        value: a.value,
        negated: fields.bit(72),
    };
    // Forms 2, 3 and 7 place the addend in the register field, whose
    // negation bit is the low bit of the shift; they have no negation.
    // The register-field forms exist only with `.HI`.
    if b.in_register_field() && !high {
        return None;
    }
    let addend = if b.in_register_field() {
        Term {
            value: b.value,
            negated: false,
        }
    } else {
        term(fields, b)
    };
    let overflow = predicate_destination(fields, 81, file);
    let carry = predicate(fields, 87, file);
    if !extended && !carry.is_constant(false) {
        return None;
    }
    // The low and sign-extending forms leave the high-word operand as the
    // zero register.
    if (!high || sign_extended) && c.value != Value::Constant(0) {
        return None;
    }
    if sign_extended && !high {
        return None;
    }
    Some(Kind::ShiftAdd {
        shifted,
        high: if sign_extended {
            HighWord::SignOfShifted
        } else if high {
            HighWord::Register(c.value)
        } else {
            HighWord::None
        },
        addend,
        shift,
        carry: extended.then_some(carry),
        overflow,
    })
}

fn multiply_add(fields: &mut Fields, file: File) -> Option<Kind> {
    let [a, b, c] = alu::three(fields, file)?;
    let addend = term(fields, c);
    // Signed and unsigned multiplication agree in the low word.
    fields.bit(73);
    let overflow = predicate_destination(fields, 81, file);
    let extended = fields.bit(74);
    // The carry input contributes only to the extended form.
    let carry = predicate(fields, 87, file);
    Some(Kind::MultiplyAdd {
        sources: [a.value, b.value],
        addend,
        carry: extended.then_some(carry),
        overflow,
    })
}

fn multiply_wide(fields: &mut Fields, file: File, destination: Destination) -> Option<Kind> {
    if !destination.is_aligned(2) {
        return None;
    }
    let [a, b, c] = alu::three(fields, file)?;
    let signed = fields.bit(73);
    let extended = fields.bit(74);
    let overflow = predicate_destination(fields, 81, file);
    let carry = predicate(fields, 87, file);
    if !extended && !carry.is_constant(false) {
        return None;
    }
    Some(Kind::MultiplyWide {
        sources: [a.value, b.value],
        addend: addend_pair(c, file)?,
        signed,
        carry: extended.then_some(carry),
        overflow,
    })
}

/// The 64-bit product of `a` and `b` plus a 64-bit addend and optional carry-in,
/// writing the 64-bit unsigned carry-out to `overflow` when requested.
fn wide_multiply_add(
    builder: &mut Builder,
    [a, b]: [Value; 2],
    addend: [Value; 2],
    signed: bool,
    carry: Option<Predicate>,
    overflow: PredicateDestination,
) -> [Value; 2] {
    let product_low = builder.binary(Opcode::Multiply, a, b);
    let product_high = builder.binary(multiply_high(signed), a, b);
    let low1 = builder.binary(Opcode::Add, product_low, addend[0]);
    let c_lo1 = builder.binary(Opcode::CompareLessU32, low1, product_low);
    let (low, low_carry) = if let Some(carry) = carry {
        let c_in = carry_bit(builder, carry);
        let low2 = builder.binary(Opcode::Add, low1, c_in);
        let c_lo2 = builder.binary(Opcode::CompareLessU32, low2, low1);
        (low2, builder.binary(Opcode::BitwiseOr, c_lo1, c_lo2))
    } else {
        (low1, c_lo1)
    };
    let carry_word = builder.emit(
        Opcode::ConditionalSelect,
        [low_carry, Value::Constant(1), Value::Constant(0)],
    );
    let high_sum = builder.binary(Opcode::Add, product_high, addend[1]);
    let high = builder.binary(Opcode::Add, high_sum, carry_word);
    if !overflow.is_discarded() {
        let wrap1 = builder.binary(Opcode::CompareLessU32, high_sum, product_high);
        let wrap2 = builder.binary(Opcode::CompareLessU32, high, high_sum);
        let carry_out = builder.binary(Opcode::BitwiseOr, wrap1, wrap2);
        overflow.write(builder, carry_out);
    }
    [low, high]
}

/// The 64-bit addend of a wide or high multiply: an aligned register pair
/// or two consecutive constant-bank words.
fn addend_pair(c: Operand, file: File) -> Option<[Value; 2]> {
    match c.value {
        Value::ConstantBuffer { slot, word } if word.is_multiple_of(2) => Some([
            c.value,
            Value::ConstantBuffer {
                slot,
                word: word + 1,
            },
        ]),
        Value::Register(_) | Value::Constant(0) if !c.is_immediate() => {
            let pair = Destination {
                file,
                index: c.register_index(file)?,
            };
            pair.is_aligned(2).then(|| [pair.value(0), pair.value(1)])
        }
        _ => None,
    }
}

impl Instruction {
    pub(super) fn lower(self, builder: &mut Builder) {
        let results = match self.kind {
            Kind::Move(value) => vec![builder.unary(Opcode::Copy, value)],
            Kind::AddThree {
                terms,
                extended,
                carry,
                overflow,
            } => vec![add_three_lower(builder, terms, extended, carry, overflow)],
            Kind::MultiplyAdd {
                sources,
                addend,
                carry,
                overflow,
            } => vec![multiply_add_lower(
                builder, sources, addend, carry, overflow,
            )],
            Kind::MultiplyHigh {
                sources,
                addend,
                signed,
                carry,
                overflow,
            } => vec![wide_multiply_add(builder, sources, addend, signed, carry, overflow)[1]],
            Kind::MultiplyWide {
                sources,
                addend,
                signed,
                carry,
                overflow,
            } => wide_multiply_add(builder, sources, addend, signed, carry, overflow).to_vec(),
            Kind::Logic {
                sources,
                table,
                nonzero,
            } => {
                let result = crate::logical::truth_table(builder, sources, table);
                let value = builder.binary(Opcode::CompareNotEqual, result, Value::Constant(0));
                self.destination.write(builder, &[result]);
                nonzero.write(builder, value);
                return;
            }
            Kind::ShiftAdd {
                shifted,
                high,
                addend,
                shift,
                carry,
                overflow,
            } => vec![shift_add_lower(
                builder, shifted, high, addend, shift, carry, overflow,
            )],
            Kind::Funnel(funnel, sources) => vec![funnel.lower(builder, sources)],
            Kind::Select {
                sources: [a, b],
                condition,
            } => {
                let condition = condition.read(builder);
                vec![builder.emit(Opcode::ConditionalSelect, [condition, a, b])]
            }
            Kind::MinimumMaximum {
                sources: [a, b],
                minimum,
                signed,
            } => {
                let condition = minimum.read(builder);
                let (minimum, maximum) = if signed {
                    (Opcode::MinimumS32, Opcode::MaximumS32)
                } else {
                    (Opcode::MinimumU32, Opcode::MaximumU32)
                };
                let low = builder.binary(minimum, a, b);
                let high = builder.binary(maximum, a, b);
                vec![builder.emit(Opcode::ConditionalSelect, [condition, low, high])]
            }
            Kind::Absolute(value) => vec![builder.unary(Opcode::AbsoluteS32, value)],
            Kind::Permute { sources, mode } => vec![permute(builder, sources, mode)],
            Kind::SignExtend {
                sources: [value, bits],
                signed,
                wrap,
            } => {
                let bits = bounded(builder, bits, wrap);
                let opcode = if signed {
                    Opcode::BitfieldExtractS32
                } else {
                    Opcode::BitfieldExtractU32
                };
                // A zero-width extraction yields zero, which matches a count of zero.
                vec![builder.emit(opcode, [value, Value::Constant(0), bits])]
            }
            Kind::BitMask {
                sources: [position, width],
                wrap,
            } => vec![bit_mask(builder, position, width, wrap)],
            Kind::BitCount(source) => {
                let source = source.inverted(builder);
                vec![builder.unary(Opcode::BitCount, source)]
            }
            Kind::Reverse(source) => vec![builder.unary(Opcode::BitfieldReverse, source)],
            Kind::FindLeading {
                source,
                signed,
                shift_amount,
            } => vec![find_leading(builder, source, signed, shift_amount)],
            Kind::DotProduct { sources, signed } => vec![dot_product(builder, sources, signed)],
            Kind::Saturate {
                source,
                range: [minimum, maximum],
            } => {
                let low =
                    builder.binary(Opcode::MaximumS32, source, Value::Constant(minimum as u32));
                vec![builder.binary(Opcode::MinimumS32, low, Value::Constant(maximum as u32))]
            }
            Kind::AbsoluteDifference([a, b, c]) => {
                let high = builder.binary(Opcode::MaximumU32, a, b);
                let low = builder.binary(Opcode::MinimumU32, a, b);
                let difference = builder.binary(Opcode::Subtract, high, low);
                vec![builder.binary(Opcode::Add, difference, c)]
            }
        };
        self.destination.write(builder, &results);
    }
}

/// A predicate as zero or one.
pub(super) fn carry_bit(builder: &mut Builder, predicate: Predicate) -> Value {
    if predicate.is_constant(false) {
        return Value::Constant(0);
    }
    if predicate.is_constant(true) {
        return Value::Constant(1);
    }
    let value = predicate.read(builder);
    builder.binary(Opcode::BitwiseAnd, value, Value::Constant(1))
}

/// Zero or one: whether `after = before + addend` wrapped.
fn wrapped(builder: &mut Builder, after: Value, before: Value) -> Value {
    let wrapped = builder.binary(Opcode::CompareLessU32, after, before);
    builder.binary(Opcode::BitwiseAnd, wrapped, Value::Constant(1))
}

/// The 64-bit sum of two word pairs.
pub(super) fn add_pair(
    builder: &mut Builder,
    [a, b]: [Value; 2],
    [c, d]: [Value; 2],
) -> [Value; 2] {
    let low = builder.binary(Opcode::Add, a, c);
    let carry = wrapped(builder, low, a);
    let high = builder.binary(Opcode::Add, b, d);
    [low, builder.binary(Opcode::Add, high, carry)]
}

/// Sums three terms and two carries into a word, writing the predicates that
/// report a sum of at least 2^32 and at least 2^33. An ordinary negated term
/// contributes `!x + 1`, which is 2^32 for zero.
fn add_three_lower(
    builder: &mut Builder,
    terms: [Term; 3],
    extended: bool,
    carry: [Predicate; 2],
    overflow: [PredicateDestination; 2],
) -> Value {
    let observed = overflow.iter().any(|output| !output.is_discarded());
    let carries = carry.map(|carry| carry_bit(builder, carry));
    let mut high = Value::Constant(0);
    let mut parts = Vec::with_capacity(5);
    for term in terms {
        if extended || !term.negated {
            parts.push(term.inverted(builder));
        } else {
            parts.push(builder.unary(Opcode::Negate, term.value));
            if observed {
                let zero = builder.binary(Opcode::CompareEqual, term.value, Value::Constant(0));
                let zero = builder.binary(Opcode::BitwiseAnd, zero, Value::Constant(1));
                high = builder.binary(Opcode::Add, high, zero);
            }
        }
    }
    parts.extend(
        carries
            .into_iter()
            .filter(|&carry| carry != Value::Constant(0)),
    );
    let mut sum = parts[0];
    for &part in &parts[1..] {
        let next = builder.binary(Opcode::Add, sum, part);
        if observed {
            let wrap = wrapped(builder, next, sum);
            high = builder.binary(Opcode::Add, high, wrap);
        }
        sum = next;
    }
    if observed {
        let reaches = [
            builder.binary(Opcode::CompareNotEqual, high, Value::Constant(0)),
            builder.binary(Opcode::CompareGreaterOrEqualU32, high, Value::Constant(2)),
        ];
        for (output, value) in overflow.into_iter().zip(reaches) {
            output.write(builder, value);
        }
    }
    sum
}

/// `LEA`: the shifted operand plus the addend. The high form shifts the
/// 64-bit value of the high and low operands and keeps its high word.
fn shift_add_lower(
    builder: &mut Builder,
    shifted: Term,
    high: HighWord,
    addend: Term,
    shift: u32,
    carry: Option<Predicate>,
    overflow: PredicateDestination,
) -> Value {
    let carry = carry.map(|carry| carry_bit(builder, carry));
    let high = match high {
        HighWord::None => None,
        HighWord::Register(value) => Some(value),
        HighWord::SignOfShifted => {
            Some(builder.binary(Opcode::ShiftRightS32, shifted.value, Value::Constant(31)))
        }
    };
    let mut value = match high {
        Some(high) if shift == 0 => high,
        Some(high) => {
            let upper = builder.binary(Opcode::ShiftLeft, high, Value::Constant(shift));
            let lower = builder.binary(
                Opcode::ShiftRightU32,
                shifted.value,
                Value::Constant(32 - shift),
            );
            builder.binary(Opcode::BitwiseOr, upper, lower)
        }
        None => builder.binary(Opcode::ShiftLeft, shifted.value, Value::Constant(shift)),
    };
    let mut wraps = Vec::new();
    let extended = carry.is_some();
    if shifted.negated {
        if extended {
            value = builder.unary(Opcode::BitwiseNot, value);
        } else {
            wraps.push(builder.binary(Opcode::CompareEqual, value, Value::Constant(0)));
            value = builder.unary(Opcode::Negate, value);
        }
    }
    let addend = if addend.negated && !extended {
        wraps.push(builder.binary(Opcode::CompareEqual, addend.value, Value::Constant(0)));
        builder.unary(Opcode::Negate, addend.value)
    } else {
        addend.inverted(builder)
    };
    let mut result = builder.binary(Opcode::Add, value, addend);
    wraps.push(builder.binary(Opcode::CompareLessU32, result, value));
    if let Some(carry) = carry {
        let next = builder.binary(Opcode::Add, result, carry);
        wraps.push(builder.binary(Opcode::CompareLessU32, next, result));
        result = next;
    }
    if !overflow.is_discarded() {
        let mut any = wraps[0];
        for &wrap in &wraps[1..] {
            any = builder.binary(Opcode::BitwiseOr, any, wrap);
        }
        overflow.write(builder, any);
    }
    result
}

/// A shift count clamped to 32, or wrapped modulo 32.
fn bounded(builder: &mut Builder, count: Value, wrap: bool) -> Value {
    if wrap {
        builder.binary(Opcode::BitwiseAnd, count, Value::Constant(31))
    } else {
        builder.binary(Opcode::MinimumU32, count, Value::Constant(32))
    }
}

/// `BMSK`: `width` set bits starting at `position`, truncated at bit 31.
fn bit_mask(builder: &mut Builder, position: Value, width: Value, wrap: bool) -> Value {
    let position = bounded(builder, position, wrap);
    let width = bounded(builder, width, wrap);
    let end = builder.binary(Opcode::Add, position, width);
    let end = builder.binary(Opcode::MinimumU32, end, Value::Constant(32));
    let [below_end, below_start] = [end, position].map(|bits| {
        // Bits below `bits`, with 32 meaning every bit; host shifts stay below 32.
        let full = builder.binary(Opcode::CompareGreaterOrEqualU32, bits, Value::Constant(32));
        let count = builder.binary(Opcode::BitwiseAnd, bits, Value::Constant(31));
        let shifted = builder.binary(Opcode::ShiftLeft, Value::Constant(1), count);
        let mask = builder.binary(Opcode::Subtract, shifted, Value::Constant(1));
        builder.emit(
            Opcode::ConditionalSelect,
            [full, Value::Constant(u32::MAX), mask],
        )
    });
    let inverted = builder.unary(Opcode::BitwiseNot, below_start);
    builder.binary(Opcode::BitwiseAnd, below_end, inverted)
}

/// `PRMT`: each result byte selects one of the eight bytes of C:A, or, in
/// the index mode, may replicate the selected byte's sign bit. The other
/// modes use fixed selections derived from the low two selector bits.
fn permute(builder: &mut Builder, [a, selector, c]: [Value; 3], mode: u32) -> Value {
    let pick = |builder: &mut Builder, index: Value| {
        // Bytes 0..3 come from A and 4..7 from C.
        let high = builder.binary(Opcode::BitwiseAnd, index, Value::Constant(4));
        let source = builder.emit(Opcode::ConditionalSelect, [high, c, a]);
        let byte = builder.binary(Opcode::BitwiseAnd, index, Value::Constant(3));
        let offset = builder.binary(Opcode::ShiftLeft, byte, Value::Constant(3));
        builder.emit(
            Opcode::BitfieldExtractU32,
            [source, offset, Value::Constant(8)],
        )
    };
    let mut result = Value::Constant(0);
    for byte in 0..4u32 {
        let value = if mode == 0 {
            let index = builder.emit(
                Opcode::BitfieldExtractU32,
                [selector, Value::Constant(byte * 4), Value::Constant(4)],
            );
            let value = pick(builder, index);
            let sign = builder.binary(Opcode::BitwiseAnd, index, Value::Constant(8));
            let extended = builder.emit(
                Opcode::BitfieldExtractS32,
                [value, Value::Constant(7), Value::Constant(1)],
            );
            let extended = builder.binary(Opcode::BitwiseAnd, extended, Value::Constant(0xff));
            builder.emit(Opcode::ConditionalSelect, [sign, extended, value])
        } else {
            let low = builder.binary(Opcode::BitwiseAnd, selector, Value::Constant(3));
            let index = match mode {
                // Forward and backward four-byte extraction.
                1 => builder.binary(Opcode::Add, low, Value::Constant(byte)),
                2 => {
                    let index = builder.binary(Opcode::Subtract, low, Value::Constant(byte));
                    builder.binary(Opcode::BitwiseAnd, index, Value::Constant(7))
                }
                // Replicate the selected byte.
                3 => low,
                // Clamp at the selected byte toward the left or right edge.
                4 => builder.binary(Opcode::MaximumU32, low, Value::Constant(byte)),
                5 => builder.binary(Opcode::MinimumU32, low, Value::Constant(byte)),
                // Replicate the selected 16-bit half.
                _ => {
                    let half = builder.binary(Opcode::BitwiseAnd, low, Value::Constant(1));
                    let half = builder.binary(Opcode::ShiftLeft, half, Value::Constant(1));
                    builder.binary(Opcode::Add, half, Value::Constant(byte & 1))
                }
            };
            let index = builder.binary(Opcode::BitwiseAnd, index, Value::Constant(7));
            pick(builder, index)
        };
        let value = builder.binary(Opcode::ShiftLeft, value, Value::Constant(byte * 8));
        result = builder.binary(Opcode::BitwiseOr, result, value);
    }
    result
}

fn multiply_high(signed: bool) -> Opcode {
    if signed {
        Opcode::MultiplyHighS32
    } else {
        Opcode::MultiplyHighU32
    }
}

fn multiply_add_lower(
    builder: &mut Builder,
    [a, b]: [Value; 2],
    addend: Term,
    carry: Option<Predicate>,
    overflow: PredicateDestination,
) -> Value {
    // The extended form inverts its addend, as a borrow chain needs; the
    // plain form negates it.
    let extended = carry.is_some();
    let track_overflow = !overflow.is_discarded();
    let mut overflow_flag: Option<Value> = None;
    let mut record_wrap = |builder: &mut Builder, wrap: Value| {
        overflow_flag = Some(match overflow_flag {
            Some(prev) => builder.binary(Opcode::BitwiseOr, prev, wrap),
            None => wrap,
        });
    };
    let addend = if extended {
        addend.inverted(builder)
    } else {
        if track_overflow && addend.negated {
            let wrap = builder.binary(Opcode::CompareEqual, addend.value, Value::Constant(0));
            record_wrap(builder, wrap);
        }
        addend.negate(builder)
    };
    let carry = carry.map(|carry| carry_bit(builder, carry));
    let product = builder.binary(Opcode::Multiply, a, b);
    let mut result = builder.binary(Opcode::Add, product, addend);
    if track_overflow {
        let wrap = builder.binary(Opcode::CompareLessU32, result, product);
        record_wrap(builder, wrap);
    }
    if let Some(carry) = carry {
        let next = builder.binary(Opcode::Add, result, carry);
        if track_overflow {
            let wrap = builder.binary(Opcode::CompareLessU32, next, result);
            record_wrap(builder, wrap);
        }
        result = next;
    }
    if let Some(any) = overflow_flag {
        overflow.write(builder, any);
    }
    result
}

fn find_leading(builder: &mut Builder, source: Term, signed: bool, shift_amount: bool) -> Value {
    let source = source.inverted(builder);
    let opcode = if signed {
        Opcode::FindMSBS32
    } else {
        Opcode::FindMSBU32
    };
    let index = builder.unary(opcode, source);
    // FindMSB yields all ones without a set bit, which both forms keep.
    if !shift_amount {
        return index;
    }
    let missing = builder.binary(Opcode::CompareEqual, index, Value::Constant(u32::MAX));
    let amount = builder.binary(Opcode::Subtract, Value::Constant(31), index);
    builder.emit(
        Opcode::ConditionalSelect,
        [missing, Value::Constant(u32::MAX), amount],
    )
}

/// `IDP.4A`: the four byte products of A and B added to C.
fn dot_product(builder: &mut Builder, [a, b, c]: [Value; 3], signed: [bool; 2]) -> Value {
    let mut products = Vec::with_capacity(4);
    for byte in 0..4 {
        let offset = Value::Constant(byte * 8);
        let [a, b] = [(a, signed[0]), (b, signed[1])].map(|(value, signed)| {
            let opcode = if signed {
                Opcode::BitfieldExtractS32
            } else {
                Opcode::BitfieldExtractU32
            };
            builder.emit(opcode, [value, offset, Value::Constant(8)])
        });
        products.push(builder.binary(Opcode::Multiply, a, b));
    }
    products
        .into_iter()
        .fold(c, |sum, product| builder.binary(Opcode::Add, sum, product))
}
