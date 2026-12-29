//! Maxwell `ALD`, `AST` and `IPA` decode to the shared attribute access.
use super::{InstructionContext, LoweringError};
use crate::ir::{Builder, Value};
use crate::maxwell::{DecodedInstruction, Encoding};
use crate::stage_program::{
    AccessKind, AttributeAccess, Interpolation, InvalidAttribute, ZERO_REGISTER, lower_access,
};

pub(super) fn lower(
    b: &mut Builder,
    instruction: DecodedInstruction,
    context: Option<&InstructionContext<'_>>,
) -> Result<(), LoweringError> {
    let error = || LoweringError {
        address: instruction.address,
        encoding: instruction.encoding,
    };
    let context = context.ok_or_else(error)?;
    lower_access(b, decode(instruction), context).map_err(|InvalidAttribute| error())
}

pub(crate) fn decode(instruction: DecodedInstruction) -> AttributeAccess {
    let word = instruction.word;
    let register = |shift: u32| (word >> shift) as u8;
    if instruction.encoding == Encoding::Ipa {
        let indexed = word & (1 << 38) != 0;
        return AttributeAccess {
            kind: AccessKind::Interpolate(Interpolation {
                multiplier: ((word >> 54) & 3 == 1).then(|| register(20)),
                saturate: word & (1 << 51) != 0,
                centroid: false,
            }),
            // IPA.IDX takes the complete attribute address from its register.
            offset: if indexed {
                0
            } else {
                ((word >> 28) & 0x3ff) as u16
            },
            count: 1,
            patch: false,
            index: indexed.then(|| Value::gpr(register(8))),
            register: register(0),
            vertex: ZERO_REGISTER,
        };
    }
    let offset = ((word >> 20) & 0x7ff) as u16;
    let patch = word & (1 << 31) != 0;
    AttributeAccess {
        kind: if instruction.encoding == Encoding::Ast {
            AccessKind::Store
        } else {
            AccessKind::Load {
                output: word & (1 << 32) != 0,
            }
        },
        offset,
        count: ((word >> 47) & 3) as u8 + 1,
        patch,
        index: (!patch && offset == 0 && register(8) != ZERO_REGISTER)
            .then(|| Value::gpr(register(8))),
        register: register(0),
        vertex: register(39),
    }
}
