use super::floating::zn_flags as float_flags;
use super::predicate::{copy_pair, logic, predicate};
use super::{constant_buffer, source_b, zn_flags};
use crate::float_ops::compare;
use crate::float_ops::modifier;
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let word = instruction.word;
    let double = matches!(
        instruction.encoding,
        DsetR | DsetI | DsetC | DsetpR | DsetpI | DsetpC
    );
    let a = if double {
        super::double::register(builder, (word >> 8) as u8)
    } else {
        Value::gpr((word >> 8) as u8)
    };
    match instruction.encoding {
        FcmpR | FcmpI | FcmpC | FcmpRc => {
            let b = source_b(instruction);
            let c = if instruction.encoding == FcmpRc {
                constant_buffer(word)
            } else {
                Value::gpr((word >> 39) as u8)
            };
            let condition = compare(
                builder,
                ((word >> 48) & 15) as u8,
                c,
                Value::Constant(0),
                false,
            );
            let result = builder.emit(Opcode::ConditionalSelect, [condition, a, b]);
            builder.copy(Value::gpr(word as u8), result);
        }
        FsetR | FsetI | FsetC | FsetpR | FsetpI | FsetpC | DsetR | DsetI | DsetC | DsetpR
        | DsetpI | DsetpC => {
            let paired = matches!(
                instruction.encoding,
                FsetpR | FsetpI | FsetpC | DsetpR | DsetpI | DsetpC
            );
            let bit = |index: u32| word & (1u64 << index) != 0u64;
            let b = if double {
                super::double::source_b(builder, instruction)
            } else {
                source_b(instruction)
            };
            let modifier = if double {
                super::double::modifier
            } else {
                modifier
            };
            let a = modifier(builder, a, bit(if paired { 7 } else { 54 }), bit(43));
            let b = modifier(builder, b, bit(44), bit(if paired { 6 } else { 53 }));
            let result = compare(builder, ((word >> 48) & 15) as u8, a, b, double);
            if paired {
                copy_pair(builder, word, result);
                // FSETP/DSETP leave the condition-code outputs unchanged, as in the recorded
                // reference.
            } else {
                let predicate = predicate(builder, ((word >> 39) & 7) as u8, bit(42));
                let mut result = logic(builder, (word >> 45) & 3, result, predicate);
                let float = bit(52);
                if float {
                    result = builder.emit(
                        Opcode::ConditionalSelect,
                        [result, Value::Constant(1f32.to_bits()), Value::Constant(0)],
                    );
                }
                builder.copy(Value::gpr(word as u8), result);
                if bit(47) {
                    if float {
                        float_flags(builder, result)
                    } else {
                        zn_flags(builder, result, false)
                    };
                }
            }
        }
        _ => return false,
    }
    true
}
