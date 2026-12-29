use super::{InstructionContext, Opcode, Value};
use crate::ir::Builder;
use crate::maxwell::Stage;
use rspirv::spirv::BuiltIn;

fn load(builder: &mut Builder, builtin: BuiltIn, component: u8) -> Value {
    builder.emit(Opcode::LoadInput { builtin, component }, [])
}

pub(super) fn lower(builder: &mut Builder, word: u64, context: &InstructionContext<'_>) {
    use BuiltIn::*;
    let register = (word >> 20) as u8;
    let value = match register {
        0 => {
            let lane = load(builder, SubgroupLocalInvocationId, 0);
            if context.host().subgroup_size <= 32 {
                lane
            } else {
                builder.binary(Opcode::BitwiseAnd, lane, Value::Constant(31))
            }
        }
        17 => load(builder, InvocationId, 0),
        18 => Value::Constant(1f32.to_bits()),
        19 if context.stage().stage() == Stage::Fragment => load(builder, HelperInvocation, 0),
        29 => context.invocation_info(builder),
        32 => {
            let x = load(builder, LocalInvocationId, 0);
            let y = load(builder, LocalInvocationId, 1);
            let z = load(builder, LocalInvocationId, 2);
            let y = builder.binary(Opcode::ShiftLeft, y, Value::Constant(16));
            let z = builder.binary(Opcode::ShiftLeft, z, Value::Constant(26));
            let yz = builder.binary(Opcode::BitwiseOr, y, z);
            builder.binary(Opcode::BitwiseOr, x, yz)
        }
        33..=35 => load(builder, LocalInvocationId, register - 33),
        37..=39 => load(builder, WorkgroupId, register - 37),
        56..=60 => {
            let builtin = [
                SubgroupEqMask,
                SubgroupLtMask,
                SubgroupLeMask,
                SubgroupGtMask,
                SubgroupGeMask,
            ][usize::from(register - 56)];
            mask(builder, builtin, context.host().subgroup_size)
        }
        _ => Value::Constant(0),
    };
    builder.copy(Value::gpr(word as u8), value);
}

fn mask(builder: &mut Builder, builtin: BuiltIn, subgroup_size: u32) -> Value {
    crate::subgroup_mask::subgroup_word(builder, subgroup_size, |builder, component| {
        load(builder, builtin, component)
    })
}
