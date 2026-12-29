use super::ir::{Builder, Guard, InstructionBody, Opcode, Register, Value};
use super::{DecodedInstruction, Encoding, Stage};
use crate::InstructionContext;

mod attribute;
mod bitfield;
mod comparison;
mod constant_load;
mod conversion;
mod double;
mod floating;
mod floating_comparison;
mod floating_conversion;
mod global_atomic;
mod global_memory;
mod half;
mod half_comparison;
mod integer;
mod logical;
mod memory;
mod multifunction;
mod predicate;
mod program;
mod shared_atomic;
mod shift;
mod synchronization;
mod system;
mod texture;
mod unimplemented;
mod video;
mod warp;
mod xmad;
pub(crate) use attribute::decode as decode_attribute;
pub use program::AssemblyError;
pub(crate) use program::assemble_program_with_context;
pub(crate) use program::{assemble_raw_program, finalize_program};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoweringError {
    pub address: u64,
    pub encoding: Encoding,
}

impl std::fmt::Display for LoweringError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "unsupported Maxwell lowering at 0x{:x}: {:?}",
            self.address, self.encoding
        )
    }
}

impl std::error::Error for LoweringError {}

/// Lower with captured stage and host state. Built-in declarations remain the
/// responsibility of program emission.
pub(crate) fn lower_instruction_with_context(
    instruction: DecodedInstruction,
    context: &InstructionContext<'_>,
) -> Result<InstructionBody, LoweringError> {
    lower_instruction_internal(instruction, Some(context))
}

fn lower_instruction_internal(
    instruction: DecodedInstruction,
    context: Option<&InstructionContext<'_>>,
) -> Result<InstructionBody, LoweringError> {
    let word = instruction.word;
    let guard = if instruction.properties & super::table::NO_PRED != 0 {
        Guard::Always
    } else {
        instruction_guard(word)
    };
    let mut builder = Builder::new();
    if guard == Guard::Never {
        return Ok(InstructionBody {
            address: instruction.address,
            guard,
            operations: builder.operations,
            warnings: builder.warnings,
        });
    }
    use Encoding::*;
    let destination = Value::gpr(word as u8);
    match instruction.encoding {
        MovR | MovI | MovC | Mov32i => {
            let source = match instruction.encoding {
                MovR => Value::gpr((word >> 20) as u8),
                MovI => Value::Constant(immediate20(word)),
                MovC => constant_buffer(word),
                Mov32i => Value::Constant((word >> 20) as u32),
                _ => unreachable!(),
            };
            builder.copy(destination, source);
        }
        SelR | SelI | SelC => {
            let mut predicate = Value::predicate(((word >> 39) & 7) as u8);
            if word & (1 << 42) != 0 {
                predicate = builder.unary(Opcode::BitwiseNot, predicate);
            }
            let a = Value::gpr((word >> 8) as u8);
            let b = source_b(instruction);
            let result = builder.emit(Opcode::ConditionalSelect, [predicate, a, b]);
            builder.copy(destination, result);
        }
        Nop => {}
        Isberd => builder.copy(destination, Value::gpr((word >> 8) as u8)),
        Fswzadd => warp::swizzle_add(&mut builder, word),
        Ald | Ast | Ipa => attribute::lower(&mut builder, instruction, context)?,
        OutR | OutI | OutC => {
            if context.is_none_or(|context| context.stage().stage() != Stage::Geometry) {
                return Err(LoweringError {
                    address: instruction.address,
                    encoding: instruction.encoding,
                });
            }
            let kind = (instruction.word >> 39) & 3;
            if kind & 1 != 0 {
                builder.effect(Opcode::EmitVertex, []);
            }
            if kind & 2 != 0 {
                builder.effect(Opcode::EndPrimitive, []);
            }
            if kind == 0 {
                builder.warnings.push("Invalid OUT encoding.".into());
            }
        }
        Tex | TexB | Tld | TldB => texture::sample(&mut builder, instruction, context)?,
        Texs | Tlds | TexsF16 | TldsF16 => texture::compact(&mut builder, instruction, context)?,
        Tld4 | Tld4B | Tld4s | Tld4sF16 => texture::gather(&mut builder, instruction)?,
        Tmml | TmmlB => texture::lod_query(&mut builder, instruction)?,
        Txd | TxdB => texture::gradients(&mut builder, instruction)?,
        Txq | TxqB => texture::query(&mut builder, instruction)?,
        Suld | SuldB | SuldD | SuldDB | Sust | SustB | SustD | SustDB | Suatom | SuatomB
        | SuatomB2 | SuatomCas | SuatomCasB | Sured | SuredB => {
            texture::surface(&mut builder, instruction)?
        }
        Al2p => {
            let value = builder.binary(
                Opcode::Add,
                Value::gpr((word >> 8) as u8),
                Value::Constant(((word >> 20) & 0x7ff) as u32),
            );
            builder.copy(destination, value);
        }
        Ldc => constant_load::lower(&mut builder, instruction, context)?,
        Ldl | Lds | Stl | Sts => memory::lower(&mut builder, instruction, context)?,
        Ld | Ldg | St | Stg => global_memory::lower(&mut builder, instruction)?,
        Atom | Red => global_atomic::lower(&mut builder, instruction)?,
        Atoms => shared_atomic::lower(&mut builder, instruction, context)?,
        S2r | Vote | Shfl => {
            let context = context.ok_or(LoweringError {
                address: instruction.address,
                encoding: instruction.encoding,
            })?;
            if instruction.encoding == S2r {
                system::lower(&mut builder, instruction.word, context);
            } else if instruction.encoding == Vote {
                warp::vote(&mut builder, instruction.word, context);
            } else {
                warp::shuffle(&mut builder, instruction.word, context);
            }
        }
        _ if synchronization::lower(&mut builder, instruction)
            || integer::lower(&mut builder, instruction)
            || bitfield::lower(&mut builder, instruction)
            || logical::lower(&mut builder, instruction)
            || shift::lower(&mut builder, instruction)
            || predicate::lower(&mut builder, instruction)
            || comparison::lower(&mut builder, instruction)
            || conversion::lower(&mut builder, instruction)
            || floating_conversion::lower(&mut builder, instruction)
            || multifunction::lower(&mut builder, instruction)
            || half::lower(&mut builder, instruction)
            || half_comparison::lower(&mut builder, instruction)
            || video::lower(&mut builder, instruction)
            || unimplemented::lower(&mut builder, instruction)
            || double::lower(&mut builder, instruction)
            || floating::lower(&mut builder, instruction)
            || floating_comparison::lower(&mut builder, instruction)
            || xmad::lower(&mut builder, instruction) => {}
        _ => {
            return Err(LoweringError {
                address: instruction.address,
                encoding: instruction.encoding,
            });
        }
    }
    Ok(InstructionBody {
        address: instruction.address,
        guard,
        operations: builder.operations,
        warnings: builder.warnings,
    })
}

fn instruction_guard(word: u64) -> Guard {
    let index = ((word >> 16) & 7) as u8;
    let inverted = word & (1 << 19) != 0;
    match (index, inverted) {
        (7, false) => Guard::Always,
        (7, true) => Guard::Never,
        _ => Guard::Predicate { index, inverted },
    }
}

fn immediate20(word: u64) -> u32 {
    ((word >> 20) as u32 & 0x7ffff) | ((word >> 37) as u32 & 0x80000)
}

fn constant_buffer(word: u64) -> Value {
    Value::ConstantBuffer {
        slot: ((word >> 34) & 31) as u8,
        word: ((word >> 20) & 0x3fff) as u32,
    }
}

fn source_b(instruction: DecodedInstruction) -> Value {
    use Encoding::*;
    match instruction.encoding {
        IaddR | Iadd3R | ImadR | ImulR | IscaddR | LeaR | LeaHiR | XmadR | SelR | LopR | Lop3R
        | BfeR | BfiR | FloR | PopcR | ShlR | ShrR | ShfLR | ShfRR | R2pR | P2rR | IcmpR
        | IsetR | IsetpR | ImnmxR | I2iR | I2fR => Value::gpr((instruction.word >> 20) as u8),
        FaddR | FmulR | FfmaR | FmnmxR | FcmpR | FsetR | FsetpR | RroR => {
            Value::gpr((instruction.word >> 20) as u8)
        }
        IaddC | Iadd3C | ImadC | ImulC | IscaddC | LeaC | LeaHiC | XmadC | SelC | LopC | Lop3C
        | BfeC | BfiC | FloC | PopcC | ShlC | ShrC | R2pC | P2rC | IcmpC | IsetC | IsetpC
        | ImnmxC | I2iC | I2fC => constant_buffer(instruction.word),
        FaddC | FmulC | FfmaC | FmnmxC | FcmpC | FsetC | FsetpC | RroC => {
            constant_buffer(instruction.word)
        }
        Iadd32i | Imad32i | Imul32i | Iscadd32i | Lop32i => {
            Value::Constant((instruction.word >> 20) as u32)
        }
        Fadd32i | Fmul32i | Ffma32i => Value::Constant((instruction.word >> 20) as u32),
        FaddI | FmulI | FfmaI | FmnmxI | FcmpI | FsetI | FsetpI | RroI => {
            Value::Constant(immediate20(instruction.word) << 12)
        }
        IaddI | Iadd3I | ImadI | ImulI | IscaddI | LeaI | SelI | LopI | Lop3I | BfeI | BfiI
        | FloI | PopcI | ShlI | ShrI | R2pI | IcmpI | IsetI | IsetpI | ImnmxI | I2iI | I2fI => {
            Value::Constant(((immediate20(instruction.word) as i32) << 12 >> 12) as u32)
        }
        ShfLI | ShfRI => Value::Constant(((instruction.word >> 20) & 63) as u32),
        XmadI => Value::Constant(((instruction.word >> 20) & 0xffff) as u32),
        ImadRc | XmadRc | BfiRc | IcmpRc => Value::gpr((instruction.word >> 39) as u8),
        FfmaRc | FcmpRc => Value::gpr((instruction.word >> 39) as u8),
        _ => unreachable!(),
    }
}

fn flag(index: u8) -> Value {
    Value::Register(Register::Flag(index))
}

fn add_flags(builder: &mut Builder, result: Value, a: Value, b: Value, extended: bool) {
    let carry = if extended {
        let equal = builder.binary(Opcode::CompareEqual, result, a);
        let less = builder.binary(Opcode::CompareLessU32, result, a);
        let old_carry = builder.binary(Opcode::BitwiseAnd, equal, flag(2));
        builder.binary(Opcode::BitwiseOr, old_carry, less)
    } else {
        builder.binary(Opcode::CompareLessU32, result, a)
    };
    builder.copy(flag(2), carry);
    let changed = builder.binary(Opcode::BitwiseExclusiveOr, result, a);
    let signs = builder.binary(Opcode::BitwiseExclusiveOr, a, b);
    let same_sign = builder.unary(Opcode::BitwiseNot, signs);
    let overflow_bits = builder.binary(Opcode::BitwiseAnd, changed, same_sign);
    let overflow = builder.binary(Opcode::CompareLess, overflow_bits, Value::Constant(0));
    builder.copy(flag(3), overflow);
    zn_flags(builder, result, extended);
}

fn zn_flags(builder: &mut Builder, result: Value, extended: bool) {
    let mut zero = builder.binary(Opcode::CompareEqual, result, Value::Constant(0));
    if extended {
        zero = builder.binary(Opcode::BitwiseAnd, zero, flag(0));
    }
    builder.copy(flag(0), zero);
    let negative = builder.binary(Opcode::CompareLess, result, Value::Constant(0));
    builder.copy(flag(1), negative);
}

#[cfg(test)]
#[path = "../../tests/instruction_checks.rs"]
mod tests;
