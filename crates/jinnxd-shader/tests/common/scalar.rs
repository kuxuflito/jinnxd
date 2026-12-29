use crate::ir::{Guard, InstructionBody, Opcode, Register, Value};

pub fn evaluate(body: &InstructionBody, registers: &mut [u32; 266], cb: impl Fn(u8, u16) -> u32) {
    evaluate_with_inputs(body, registers, cb, |builtin, component| {
        panic!("uncaptured input {builtin:?}[{component}]")
    });
}

pub fn evaluate_with_inputs(
    body: &InstructionBody,
    registers: &mut [u32; 266],
    cb: impl Fn(u8, u16) -> u32,
    input: impl Fn(rspirv::spirv::BuiltIn, u8) -> u32,
) {
    evaluate_with_effects(body, registers, cb, input, |opcode| {
        panic!("uncaptured effect {opcode:?}")
    });
}

pub fn evaluate_with_effects(
    body: &InstructionBody,
    registers: &mut [u32; 266],
    cb: impl Fn(u8, u16) -> u32,
    input: impl Fn(rspirv::spirv::BuiltIn, u8) -> u32,
    mut effect: impl FnMut(Opcode),
) {
    evaluate_body(
        body,
        registers,
        |slot, word| cb(slot, word.try_into().expect("static CB offset")),
        input,
        &mut effect,
        &mut |opcode, _| panic!("uncaptured memory {opcode:?}"),
    );
}

pub fn evaluate_with_constant_buffers(
    body: &InstructionBody,
    registers: &mut [u32; 266],
    cb: impl Fn(u8, u32) -> u32,
) {
    evaluate_body(
        body,
        registers,
        cb,
        |builtin, component| panic!("uncaptured input {builtin:?}[{component}]"),
        &mut |opcode| panic!("uncaptured effect {opcode:?}"),
        &mut |opcode, _| panic!("uncaptured memory {opcode:?}"),
    );
}

pub fn evaluate_with_memory(
    body: &InstructionBody,
    registers: &mut [u32; 266],
    mut memory: impl FnMut(Opcode, &[u32]) -> u32,
) {
    evaluate_body(
        body,
        registers,
        |slot, word| panic!("uncaptured constant buffer {slot}[{word}]"),
        |builtin, component| panic!("uncaptured input {builtin:?}[{component}]"),
        &mut |opcode| panic!("uncaptured effect {opcode:?}"),
        &mut memory,
    );
}

fn evaluate_body(
    body: &InstructionBody,
    registers: &mut [u32; 266],
    cb: impl Fn(u8, u32) -> u32,
    input: impl Fn(rspirv::spirv::BuiltIn, u8) -> u32,
    effect: &mut dyn FnMut(Opcode),
    memory: &mut dyn FnMut(Opcode, &[u32]) -> u32,
) {
    let enabled = match body.guard {
        Guard::Always => true,
        Guard::Never => false,
        Guard::Predicate { index, inverted } => {
            (registers[255 + usize::from(index)] != 0) != inverted
        }
    };
    if !enabled {
        return;
    }
    // Expanded recorded expressions keep the surrounding IR's local identities.
    let mut locals = std::collections::BTreeMap::new();
    for operation in &body.operations {
        if operation.opcode == Opcode::Comment {
            continue;
        }
        if matches!(operation.opcode, Opcode::Synchronize { .. }) {
            assert!(operation.destinations.is_empty() && operation.sources.is_empty());
            effect(operation.opcode);
            continue;
        }
        let read = |value: Value| match value {
            Value::Undefined => 0,
            Value::Argument(_) => panic!("instruction bodies have no arguments"),
            Value::Constant(value) => u64::from(value),
            Value::Register(Register::Gpr(255)) => {
                panic!("a raw GPR255 operand has no SSA value")
            }
            Value::Register(Register::Gpr(index)) => u64::from(registers[usize::from(index)]),
            Value::Register(Register::Predicate(index)) => {
                u64::from(registers[255 + usize::from(index)])
            }
            Value::Register(Register::Flag(index)) => {
                u64::from(registers[262 + usize::from(index)])
            }
            Value::Register(Register::VertexOutput(_)) => {
                panic!("vertex temporaries require joined main SSA")
            }
            Value::Register(Register::Uniform(_) | Register::UniformPredicate(_)) => {
                panic!("Maxwell programs have no uniform registers")
            }
            Value::Local(index) => locals[&index],
            Value::ConstantBuffer { slot, word } => u64::from(cb(slot, word)),
        };
        let operands: Vec<_> = operation.sources.iter().copied().map(read).collect();
        if matches!(
            operation.opcode,
            Opcode::StoreMemory { .. } | Opcode::StoreGlobal { .. } | Opcode::StoreStorage { .. }
        ) || (matches!(operation.opcode, Opcode::Texture(_))
            && operation.destinations.is_empty())
        {
            assert!(operation.destinations.is_empty());
            memory(
                operation.opcode,
                &operands
                    .iter()
                    .map(|value| *value as u32)
                    .collect::<Vec<_>>(),
            );
            continue;
        }
        let result = if matches!(
            operation.opcode,
            Opcode::LoadMemory { .. }
                | Opcode::AtomicMemory { .. }
                | Opcode::AtomicGlobal { .. }
                | Opcode::CompareExchangeGlobal
                | Opcode::AtomicStorage { .. }
                | Opcode::LoadGlobal { .. }
                | Opcode::LoadStorage { .. }
                | Opcode::CompareExchangeStorage { .. }
                | Opcode::CompareExchangeMemory { .. }
                | Opcode::Texture(_)
        ) {
            assert_eq!(
                operation.destinations.len(),
                1,
                "scalar captured resource result"
            );
            u64::from(memory(
                operation.opcode,
                &operands
                    .iter()
                    .map(|value| *value as u32)
                    .collect::<Vec<_>>(),
            ))
        } else if let Opcode::LoadInput { builtin, component } = operation.opcode {
            u64::from(input(builtin, component))
        } else if operation.opcode == Opcode::SwizzleAdd {
            u64::from(swizzle_add(
                &operands,
                input(rspirv::spirv::BuiltIn::SubgroupLocalInvocationId, 0),
            ))
        } else if let Opcode::LoadConstantBuffer { slot } = operation.opcode {
            assert_eq!(operands.len(), 1);
            u64::from(cb(slot, operands[0] as u32))
        } else {
            apply_bits(operation.opcode, &operands)
        };
        match operation.destinations[0] {
            Value::Local(index) => {
                assert!(locals.insert(index, result).is_none());
            }
            Value::Register(Register::Gpr(index)) => registers[usize::from(index)] = result as u32,
            Value::Register(Register::Predicate(index)) => {
                registers[255 + usize::from(index)] = result as u32
            }
            Value::Register(Register::Flag(index)) => {
                registers[262 + usize::from(index)] = result as u32
            }
            Value::Constant(_) => {}
            other => panic!("unexpected destination {other:?}"),
        }
    }
}

pub fn swizzle_add(values: &[u64], lane: u32) -> u32 {
    let index = (values[2] as u32 >> ((lane & 3) * 2)) & 3;
    let x = f32::from_bits(values[0] as u32) * [1., -1., 1., 0.][index as usize];
    let y = f32::from_bits(values[1] as u32) * [1., 1., -1., 1.][index as usize];
    (x + y).to_bits()
}

pub fn apply_bits(opcode: Opcode, operands: &[u64]) -> u64 {
    let a = operands[0];
    let b = operands.get(1).copied().unwrap_or(0);
    let boolean = |value| if value { u64::from(u32::MAX) } else { 0 };
    match opcode {
        Opcode::Texture(_) => panic!("texture operations require captured native resources"),
        Opcode::LoadMemory { .. }
        | Opcode::StoreMemory { .. }
        | Opcode::AtomicMemory { .. }
        | Opcode::AtomicGlobal { .. }
        | Opcode::CompareExchangeGlobal
        | Opcode::AtomicStorage { .. }
        | Opcode::LoadGlobal { .. }
        | Opcode::StoreGlobal { .. }
        | Opcode::LoadStorage { .. }
        | Opcode::StoreStorage { .. } => {
            panic!("memory requires capture")
        }
        Opcode::CompareExchangeStorage { .. } | Opcode::CompareExchangeMemory { .. } => {
            panic!("memory requires capture")
        }
        Opcode::LoadConstantBuffer { .. }
        | Opcode::LoadProgramInfo
        | Opcode::LoadSupport
        | Opcode::LoadPushed(_) => {
            panic!("constant-buffer loads require captured memory")
        }
        Opcode::Synchronize { .. } | Opcode::InterlockBegin | Opcode::InterlockEnd => {
            panic!("synchronization requires effect capture")
        }
        Opcode::Copy => a,
        Opcode::ConditionalSelect => operands[if a != 0 { 1 } else { 2 }],
        Opcode::PackF64 => (a & u64::from(u32::MAX)) | (b << 32),
        Opcode::UnpackF64Low => u64::from(a as u32),
        Opcode::UnpackF64High => a >> 32,
        Opcode::ConvertF32ToF64 => f64::from(f32::from_bits(a as u32)).to_bits(),
        Opcode::ConvertF64ToF32 => u64::from((f64::from_bits(a) as f32).to_bits()),
        Opcode::ConvertF64ToS32 => u64::from(f64::from_bits(a) as i32 as u32),
        Opcode::ConvertF64ToU32 => u64::from(f64::from_bits(a) as u32),
        Opcode::ConvertS32ToF64 => f64::from(a as u32 as i32).to_bits(),
        Opcode::ConvertU32ToF64 => f64::from(a as u32).to_bits(),
        Opcode::RoundF64 => f64::from_bits(a).round_ties_even().to_bits(),
        Opcode::FloorF64 => f64::from_bits(a).floor().to_bits(),
        Opcode::CeilF64 => f64::from_bits(a).ceil().to_bits(),
        Opcode::TruncateF64 => f64::from_bits(a).trunc().to_bits(),
        Opcode::ClampF64 => f64::from_bits(a)
            .clamp(f64::from_bits(b), f64::from_bits(operands[2]))
            .to_bits(),
        Opcode::DivideF64 => (f64::from_bits(a) / f64::from_bits(b)).to_bits(),
        Opcode::ReciprocalSquareRootF64 => f64::from_bits(a).sqrt().recip().to_bits(),
        Opcode::AddF64 => (f64::from_bits(a) + f64::from_bits(b)).to_bits(),
        Opcode::MultiplyF64 => (f64::from_bits(a) * f64::from_bits(b)).to_bits(),
        Opcode::FusedMultiplyAddF64 => f64::from_bits(a)
            .mul_add(f64::from_bits(b), f64::from_bits(operands[2]))
            .to_bits(),
        Opcode::AbsoluteF64 => a & 0x7fff_ffff_ffff_ffff,
        Opcode::NegateF64 => a ^ 0x8000_0000_0000_0000,
        Opcode::CompareEqualF64 => boolean(f64::from_bits(a) == f64::from_bits(b)),
        Opcode::CompareLessF64 => boolean(f64::from_bits(a) < f64::from_bits(b)),
        Opcode::CompareNotEqualF64 => boolean(
            !f64::from_bits(a).is_nan()
                && !f64::from_bits(b).is_nan()
                && f64::from_bits(a) != f64::from_bits(b),
        ),
        Opcode::CompareLessOrEqualF64 => boolean(f64::from_bits(a) <= f64::from_bits(b)),
        Opcode::CompareGreaterF64 => boolean(f64::from_bits(a) > f64::from_bits(b)),
        Opcode::CompareGreaterOrEqualF64 => boolean(f64::from_bits(a) >= f64::from_bits(b)),
        Opcode::IsNanF64 => boolean(f64::from_bits(a).is_nan()),
        Opcode::MinimumF64 => f64::from_bits(a).min(f64::from_bits(b)).to_bits(),
        Opcode::MaximumF64 => f64::from_bits(a).max(f64::from_bits(b)).to_bits(),
        _ => u64::from(apply(
            opcode,
            &operands
                .iter()
                .map(|&value| value as u32)
                .collect::<Vec<_>>(),
        )),
    }
}

pub fn apply(opcode: Opcode, operands: &[u32]) -> u32 {
    let a = operands[0];
    let b = operands.get(1).copied().unwrap_or(0);
    let boolean = |value| if value { u32::MAX } else { 0 };
    match opcode {
        Opcode::Comment => unreachable!("instruction markers have no scalar result"),
        Opcode::Texture(_) => panic!("texture operations require captured native resources"),
        Opcode::LoadMemory { .. }
        | Opcode::StoreMemory { .. }
        | Opcode::StoreMeshOutput { .. }
        | Opcode::AtomicMemory { .. }
        | Opcode::AtomicGlobal { .. }
        | Opcode::CompareExchangeGlobal
        | Opcode::AtomicStorage { .. }
        | Opcode::LoadGlobal { .. }
        | Opcode::StoreGlobal { .. }
        | Opcode::LoadStorage { .. }
        | Opcode::StoreStorage { .. } => {
            panic!("memory requires capture")
        }
        Opcode::CompareExchangeStorage { .. } | Opcode::CompareExchangeMemory { .. } => {
            panic!("memory requires capture")
        }
        Opcode::LoadAddress { .. }
        | Opcode::StoreAddress { .. }
        | Opcode::AtomicAddress { .. }
        | Opcode::CompareExchangeAddress => panic!("address accesses require device tables"),
        Opcode::LoadConstantBuffer { .. }
        | Opcode::LoadProgramInfo
        | Opcode::LoadSupport
        | Opcode::LoadPushed(_) => {
            panic!("constant-buffer loads require captured memory")
        }
        Opcode::Synchronize { .. } | Opcode::InterlockBegin | Opcode::InterlockEnd => {
            panic!("synchronization requires effect capture")
        }
        Opcode::PackF64
        | Opcode::UnpackF64Low
        | Opcode::UnpackF64High
        | Opcode::ConvertF64ToF32
        | Opcode::ConvertF64ToS32
        | Opcode::ConvertF64ToU32
        | Opcode::ConvertS32ToF64
        | Opcode::ConvertU32ToF64
        | Opcode::RoundF64
        | Opcode::FloorF64
        | Opcode::CeilF64
        | Opcode::TruncateF64
        | Opcode::ClampF64
        | Opcode::ConvertF32ToF64
        | Opcode::DivideF64
        | Opcode::ReciprocalSquareRootF64
        | Opcode::AddF64
        | Opcode::MultiplyF64
        | Opcode::FusedMultiplyAddF64
        | Opcode::AbsoluteF64
        | Opcode::NegateF64
        | Opcode::CompareEqualF64
        | Opcode::CompareLessF64
        | Opcode::CompareNotEqualF64
        | Opcode::CompareLessOrEqualF64
        | Opcode::CompareGreaterF64
        | Opcode::CompareGreaterOrEqualF64
        | Opcode::IsNanF64
        | Opcode::MinimumF64
        | Opcode::MaximumF64 => {
            panic!("FP64 operations require wide temporary values")
        }
        Opcode::Call(_) => panic!("calls require a function execution context"),
        Opcode::LoadInput { .. } => panic!("input loads require an input capture"),
        Opcode::LoadAttribute { .. }
        | Opcode::StoreAttribute { .. }
        | Opcode::StoreShadingRateIndex
        | Opcode::LoadIndexedAttribute { .. }
        | Opcode::StoreIndexedAttribute { .. }
        | Opcode::LoadVertexAttribute { .. }
        | Opcode::StoreVertexAttribute { .. }
        | Opcode::EmitVertex
        | Opcode::EndPrimitive => {
            panic!("stage I/O requires an interface capture")
        }
        Opcode::Shuffle
        | Opcode::WarpShuffle { .. }
        | Opcode::WarpReduce(_)
        | Opcode::ShuffleXor { .. }
        | Opcode::MatrixMultiplyAdd { .. }
        | Opcode::SwizzleAdd
        | Opcode::DerivativeX
        | Opcode::DerivativeY
        | Opcode::DerivativeXCoarse
        | Opcode::DerivativeYCoarse
        | Opcode::Ballot { .. }
        | Opcode::VoteAll
        | Opcode::VoteAny
        | Opcode::VoteAllEqual => {
            panic!("collectives require captured invocations")
        }
        Opcode::DotF16PairAddF32 => {
            panic!("the host defines the mixed-precision dot product's rounding")
        }
        Opcode::Copy => a,
        Opcode::Add => a.wrapping_add(b),
        Opcode::Negate => a.wrapping_neg(),
        Opcode::AbsoluteS32 => (a as i32).wrapping_abs() as u32,
        Opcode::ClampU32 => a.clamp(b, operands[2]),
        Opcode::ClampS32 => (a as i32).clamp(b as i32, operands[2] as i32) as u32,
        Opcode::BitwiseAnd => a & b,
        Opcode::BitwiseOr => a | b,
        Opcode::BitwiseExclusiveOr => a ^ b,
        Opcode::BitwiseNot => !a,
        Opcode::CompareEqual => boolean(a == b),
        Opcode::CompareNotEqual => boolean(a != b),
        Opcode::CompareLess => boolean((a as i32) < (b as i32)),
        Opcode::CompareLessU32 => boolean(a < b),
        Opcode::CompareGreaterOrEqualU32 => boolean(a >= b),
        Opcode::MinimumU32 => a.min(b),
        Opcode::MinimumS32 => (a as i32).min(b as i32) as u32,
        Opcode::MaximumU32 => a.max(b),
        Opcode::MaximumS32 => (a as i32).max(b as i32) as u32,
        Opcode::CompareLessOrEqual => boolean((a as i32) <= (b as i32)),
        Opcode::CompareLessOrEqualU32 => boolean(a <= b),
        Opcode::CompareGreater => boolean((a as i32) > (b as i32)),
        Opcode::CompareGreaterU32 => boolean(a > b),
        Opcode::CompareGreaterOrEqual => boolean((a as i32) >= (b as i32)),
        Opcode::CompareEqualF32 => boolean(f32::from_bits(a) == f32::from_bits(b)),
        Opcode::CompareLessF32 => boolean(f32::from_bits(a) < f32::from_bits(b)),
        Opcode::CompareNotEqualF32 => boolean(
            !f32::from_bits(a).is_nan()
                && !f32::from_bits(b).is_nan()
                && f32::from_bits(a) != f32::from_bits(b),
        ),
        Opcode::CompareLessOrEqualF32 => boolean(f32::from_bits(a) <= f32::from_bits(b)),
        Opcode::CompareGreaterF32 => boolean(f32::from_bits(a) > f32::from_bits(b)),
        Opcode::CompareGreaterOrEqualF32 => boolean(f32::from_bits(a) >= f32::from_bits(b)),
        Opcode::IsNanF32 => boolean(f32::from_bits(a).is_nan()),
        Opcode::PackF16 => {
            u32::from(half::f16::from_f32(f32::from_bits(a)).to_bits())
                | (u32::from(half::f16::from_f32(f32::from_bits(b)).to_bits()) << 16)
        }
        Opcode::UnpackF16Low => half::f16::from_bits(a as u16).to_f32().to_bits(),
        Opcode::UnpackF16High => half::f16::from_bits((a >> 16) as u16).to_f32().to_bits(),
        Opcode::ConvertF32ToS32 => f32::from_bits(a) as i32 as u32,
        Opcode::ConvertF32ToU32 => f32::from_bits(a) as u32,
        Opcode::ConvertS32ToF32 => (a as i32 as f32).to_bits(),
        Opcode::ConvertU32ToF32 => (a as f32).to_bits(),
        Opcode::RoundF32 => f32::from_bits(a).round_ties_even().to_bits(),
        Opcode::RoundF32ToHalf => half::f16::from_f32(f32::from_bits(a)).to_f32().to_bits(),
        Opcode::FloorF32 => f32::from_bits(a).floor().to_bits(),
        Opcode::CeilF32 => f32::from_bits(a).ceil().to_bits(),
        Opcode::TruncateF32 => f32::from_bits(a).trunc().to_bits(),
        Opcode::CosineF32 => specified_angle(a).cos().to_bits(),
        Opcode::SineF32 => specified_angle(a).sin().to_bits(),
        Opcode::ExponentB2F32 => f32::from_bits(a).exp2().to_bits(),
        Opcode::LogarithmB2F32 => f32::from_bits(a).log2().to_bits(),
        Opcode::DivideF32 => (f32::from_bits(a) / f32::from_bits(b)).to_bits(),
        Opcode::ModuloF32 => {
            let a = f32::from_bits(a);
            let b = f32::from_bits(b);
            (a - b * (a / b).floor()).to_bits()
        }
        Opcode::ReciprocalSquareRootF32 => f32::from_bits(a).sqrt().recip().to_bits(),
        Opcode::SquareRootF32 => f32::from_bits(a).sqrt().to_bits(),
        Opcode::AddF32 => (f32::from_bits(a) + f32::from_bits(b)).to_bits(),
        Opcode::MultiplyF32 => (f32::from_bits(a) * f32::from_bits(b)).to_bits(),
        Opcode::FusedMultiplyAddF32 => f32::from_bits(a)
            .mul_add(f32::from_bits(b), f32::from_bits(operands[2]))
            .to_bits(),
        Opcode::AbsoluteF32 => a & 0x7fff_ffff,
        Opcode::NegateF32 => a ^ 0x8000_0000,
        Opcode::MinimumF32 => f32::from_bits(a).min(f32::from_bits(b)).to_bits(),
        Opcode::MaximumF32 => f32::from_bits(a).max(f32::from_bits(b)).to_bits(),
        Opcode::ClampF32 => f32::from_bits(a)
            .clamp(f32::from_bits(b), f32::from_bits(operands[2]))
            .to_bits(),
        Opcode::ConditionalSelect => operands[if a != 0 { 1 } else { 2 }],
        Opcode::ShiftLeft => a.wrapping_shl(b),
        Opcode::ShiftRightU32 => a.wrapping_shr(b),
        Opcode::ShiftRightS32 => (a as i32).wrapping_shr(b) as u32,
        Opcode::Multiply => a.wrapping_mul(b),
        Opcode::MultiplyHighU32 => ((u64::from(a) * u64::from(b)) >> 32) as u32,
        Opcode::MultiplyHighS32 => ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32,
        Opcode::Subtract => a.wrapping_sub(b),
        Opcode::BitfieldExtractS32 | Opcode::BitfieldExtractU32 => {
            let width = operands[2];
            assert!(
                b <= 32 && width <= 32 && b + width <= 32,
                "undefined bitfield input"
            );
            if width == 0 {
                0
            } else if opcode == Opcode::BitfieldExtractS32 {
                ((a >> b).wrapping_shl(32 - width) as i32 >> (32 - width)) as u32
            } else {
                (a >> b) & (u32::MAX >> (32 - width))
            }
        }
        Opcode::BitfieldInsert => {
            let position = operands[2];
            let width = operands[3];
            assert!(
                position <= 32 && width <= 32 && position + width <= 32,
                "undefined bitfield input"
            );
            if width == 0 {
                a
            } else {
                let mask = (u32::MAX >> (32 - width)) << position;
                (a & !mask) | ((b << position) & mask)
            }
        }
        Opcode::BitfieldReverse => a.reverse_bits(),
        Opcode::FindLSB => {
            if a == 0 {
                u32::MAX
            } else {
                a.trailing_zeros()
            }
        }
        Opcode::FindMSBU32 => {
            if a == 0 {
                u32::MAX
            } else {
                31 - a.leading_zeros()
            }
        }
        Opcode::FindMSBS32 => {
            let bits = if (a as i32) < 0 { !a } else { a };
            if bits == 0 {
                u32::MAX
            } else {
                31 - bits.leading_zeros()
            }
        }
        Opcode::BitCount => a.count_ones(),
    }
}

/// Vulkan specifies the precision of sine and cosine only from -pi to pi, and
/// some GPUs return unrelated values far outside it, so a translation must not
/// hand them a larger angle.
fn specified_angle(bits: u32) -> f32 {
    let angle = f32::from_bits(bits);
    assert!(
        !angle.is_finite() || angle.abs() <= std::f32::consts::PI,
        "sine or cosine of {angle}"
    );
    angle
}
