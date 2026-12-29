//! Global and shared atomics, reductions and memory barriers.
//!
//! Atomics are relaxed word operations at device scope for global memory and
//! workgroup scope for shared memory. Ordering across invocations comes from
//! `MEMBAR` and `BAR`. System scope orders the guest against its host CPU,
//! which the device scope covers for memory the GPU shares with the host
//! through the same storage buffers.
use super::fields::Fields;
use super::floating::F32_SIGN;
use super::integer::Destination;
use super::memory::{GlobalAddress, UniformAddress};
use crate::ir::{AtomicOperation, Builder, MemorySpace, MemoryWidth, Opcode, Value};
use rspirv::spirv::{MemorySemantics, Scope};

/// Global atomics place the uniform address at bit 64 and flag the
/// descriptor at bit 71.
const ATOMIC_UNIFORM: UniformAddress = UniformAddress {
    start: 64,
    descriptor: 71,
};
/// The `.F32.FTZ.RN` type of a global atomic, at bits 73..76.
const F32: u32 = 3;

#[derive(Clone, Copy)]
pub(super) enum Instruction {
    Global {
        destination: Option<Destination>,
        address: GlobalAddress,
        operation: Operation,
    },
    Shared {
        destination: Destination,
        address: SharedAddress,
        operation: Operation,
    },
    /// An acquire-release memory barrier at `Scope`.
    MemoryBarrier(Scope),
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Word(AtomicOperation, Value),
    CompareExchange {
        compare: Value,
        value: Value,
    },
    /// `INC`, `DEC` and the single-precision `ADD.F32.FTZ.RN`, which the
    /// host atomics lack: `INC` and `DEC` wrap at a bound, and the host's
    /// float atomic add, where it exists, has no defined denormal handling.
    /// They retry a compare-and-swap of the computed value until it
    /// succeeds.
    Retried {
        step: Step,
        operand: Value,
    },
}

#[derive(Clone, Copy)]
pub(super) enum Step {
    /// The old value plus one, or zero from the bound up.
    Increment,
    /// The old value minus one, or the bound from zero or above the bound.
    Decrement,
    /// The single-precision sum of the old value and the operand, rounded
    /// to nearest even, with denormal inputs and a denormal result flushed
    /// to zero of the same sign, as PTX defines `atom.add.f32` and
    /// `red.add.f32`.
    AddF32,
}

impl Step {
    /// The value to swap in for `old`; `operand` is the bound of `INC` and
    /// `DEC` and the addend of `ADD.F32`.
    fn next(self, builder: &mut Builder, old: Value, operand: Value) -> Value {
        match self {
            Self::Increment => {
                let wraps = builder.binary(Opcode::CompareGreaterOrEqualU32, old, operand);
                let next = builder.binary(Opcode::Add, old, Value::Constant(1));
                builder.emit(Opcode::ConditionalSelect, [wraps, Value::Constant(0), next])
            }
            Self::Decrement => {
                let above = builder.binary(Opcode::CompareGreaterU32, old, operand);
                let zero = builder.binary(Opcode::CompareEqual, old, Value::Constant(0));
                let next = builder.binary(Opcode::Subtract, old, Value::Constant(1));
                let next = builder.emit(Opcode::ConditionalSelect, [above, operand, next]);
                builder.emit(Opcode::ConditionalSelect, [zero, operand, next])
            }
            Self::AddF32 => {
                let old = flush_denormal(builder, old);
                let operand = flush_denormal(builder, operand);
                let sum = builder.binary(Opcode::AddF32, old, operand);
                flush_denormal(builder, sum)
            }
        }
    }
}

/// Replaces a single-precision denormal with zero of the same sign. The
/// test reads the exponent bits, so which values flush does not depend on
/// the host's float controls; the sign of a zero sum follows them, as for
/// `FADD`.
fn flush_denormal(builder: &mut Builder, value: Value) -> Value {
    let denormal = super::floating::zero_or_denormal(builder, value);
    let zero = builder.binary(Opcode::BitwiseAnd, value, Value::Constant(F32_SIGN));
    builder.emit(Opcode::ConditionalSelect, [denormal, zero, value])
}

#[derive(Clone, Copy)]
pub(super) struct SharedAddress {
    base: Value,
    uniform: Value,
    scale: u32,
    offset: i32,
}

/// The `width` bits from 87 select the operation (four for `ATOMG` and
/// `ATOMS`, three for `RED`) and bits 73..76 its signed or unsigned 32-bit
/// type; 64-bit types need host 64-bit atomics and are unsupported.
fn operation(fields: &mut Fields, width: u32, value: Value) -> Option<Operation> {
    let code = fields.get(87..87 + width);
    let step = match code {
        3 => Step::Increment,
        4 => Step::Decrement,
        _ => {
            return Some(Operation::Word(word_operation(fields, code)?, value));
        }
    };
    fields.expect(73..76, 0)?;
    Some(Operation::Retried {
        step,
        operand: value,
    })
}

/// A global atomic's operation: those of [`operation`], or with type 3
/// (`.F32.FTZ.RN`) a single-precision add, which `ptxas` emits for
/// `red.add.f32` and `atom.add.f32`. Other float operations and the
/// packed-half (4) and double (6) float types are unsupported. Shared
/// memory has no float atomics; the guest compiler loops on a
/// compare-and-swap instead.
fn global_operation(fields: &mut Fields, width: u32, value: Value) -> Option<Operation> {
    if fields.get(73..76) != F32 {
        return operation(fields, width, value);
    }
    fields.expect(87..87 + width, 0)?;
    Some(Operation::Retried {
        step: Step::AddF32,
        operand: value,
    })
}

fn word_operation(fields: &mut Fields, code: u32) -> Option<AtomicOperation> {
    let signed = match fields.get(73..76) {
        0 => false,
        1 => true,
        _ => return None,
    };
    use AtomicOperation::*;
    Some(match (code, signed) {
        (0, _) => Add,
        (1, false) => MinU32,
        (1, true) => MinS32,
        (2, false) => MaxU32,
        (2, true) => MaxS32,
        (5, _) => And,
        (6, _) => Or,
        (7, _) => Xor,
        (8, _) => Exchange,
        _ => return None,
    })
}

/// Weak ordering, or strong ordering at workgroup, device or system scope;
/// each executes as a relaxed device-scope atomic.
fn ordering(fields: &mut Fields) -> Option<()> {
    matches!(fields.get(77..81), 0 | 5 | 7 | 10).then_some(())
}

fn eviction(fields: &mut Fields) -> Option<()> {
    (fields.get(84..87) <= 5).then_some(())
}

fn shared_address(fields: &mut Fields, uniform: Option<u32>) -> Option<SharedAddress> {
    let uniform = match uniform {
        Some(start) => {
            fields.expect(91..92, 1)?;
            fields.uniform_value(start)?
        }
        None => Value::Constant(0),
    };
    Some(SharedAddress {
        base: fields.gpr_value(24),
        uniform,
        scale: 1 << [0, 2, 3, 4][fields.get(78..80) as usize],
        offset: fields.signed(40..64),
    })
}

pub(super) fn decode(opcode: u32, fields: &mut Fields) -> Option<Instruction> {
    let destination = |fields: &mut Fields| Destination::ordinary(fields.gpr(16));
    Some(match opcode {
        0x3a8 | 0x9a8 => {
            let uniform = opcode == 0x9a8;
            let address = if uniform {
                GlobalAddress::decode(fields, 70, Some(ATOMIC_UNIFORM))?
            } else {
                GlobalAddress::decode(fields, 72, None)?
            };
            let value = fields.gpr_value(32);
            let operation = global_operation(fields, 4, value)?;
            fields.expect(81..84, 7)?;
            ordering(fields)?;
            eviction(fields)?;
            Instruction::Global {
                destination: Some(destination(fields)),
                address,
                operation,
            }
        }
        0x98e => {
            // Without bit 91, `RED` has the Volta form: no uniform register,
            // and bit 72 makes the register address 64 bits wide.
            let address = if fields.bit(91) {
                GlobalAddress::decode(fields, 90, Some(ATOMIC_UNIFORM))?
            } else {
                fields.expect(64..72, 0)?;
                fields.expect(90..91, 0)?;
                GlobalAddress::decode(fields, 72, None)?
            };
            let value = fields.gpr_value(32);
            let operation = global_operation(fields, 3, value)?;
            ordering(fields)?;
            eviction(fields)?;
            Instruction::Global {
                destination: None,
                address,
                operation,
            }
        }
        0x3a9 => {
            let address = GlobalAddress::decode(fields, 72, None)?;
            fields.expect(73..76, 0)?;
            fields.expect(81..84, 7)?;
            ordering(fields)?;
            eviction(fields)?;
            Instruction::Global {
                destination: Some(destination(fields)),
                address,
                operation: Operation::CompareExchange {
                    compare: fields.gpr_value(32),
                    value: fields.gpr_value(64),
                },
            }
        }
        0x38c | 0x98c => {
            let address = shared_address(fields, (opcode == 0x98c).then_some(64))?;
            let value = fields.gpr_value(32);
            Instruction::Shared {
                destination: destination(fields),
                address,
                operation: operation(fields, 4, value)?,
            }
        }
        0xf8c => {
            // `ATOMS.POPC.INC` adds the number of active invocations that
            // address the word. Without a result that is each invocation
            // adding one; the result form returns a warp-aggregate value and
            // is unsupported.
            let address = shared_address(fields, Some(64))?;
            fields.expect(16..24, 255)?;
            fields.expect(32..40, 0)?;
            fields.expect(73..76, 0)?;
            fields.expect(87..91, 0b1010)?;
            Instruction::Shared {
                destination: Destination::ordinary(255),
                address,
                operation: Operation::Word(AtomicOperation::Add, Value::Constant(1)),
            }
        }
        0x38d => {
            let address = shared_address(fields, None)?;
            fields.expect(73..76, 0)?;
            Instruction::Shared {
                destination: destination(fields),
                address,
                operation: Operation::CompareExchange {
                    compare: fields.gpr_value(32),
                    value: fields.gpr_value(64),
                },
            }
        }
        0x992 => {
            // The sequentially consistent (0), all-access (1) and plain (2)
            // forms are acquire-release fences, the strongest Vulkan
            // defines; the memory-mapped form (3) is unsupported.
            fields.expect(72..73, 0)?;
            (fields.get(79..81) <= 2).then_some(())?;
            // Scope 5 is `.VC`, which neither NVIDIA's public headers nor
            // Mesa's NAK describe. A device-scope fence over every storage
            // class orders all of the guest's memory accesses, so it covers
            // whatever narrower set `.VC` orders.
            let scope = match fields.get(76..79) {
                0 => Scope::Workgroup,
                2 | 3 | 5 => Scope::Device,
                _ => return None,
            };
            Instruction::MemoryBarrier(scope)
        }
        0x98f => {
            // `CCTL.IVALL` invalidates the L1 cache. The guest compiler
            // places it after a strong load or atomic to give that access
            // acquire ordering, with no `MEMBAR`, so it is a device-scope
            // barrier; acquire-release is the fence form the shared emission
            // admits, and it includes the acquire.
            fields.expect(24..32, 255)?;
            fields.expect(87..91, 4)?;
            Instruction::MemoryBarrier(Scope::Device)
        }
        _ => return None,
    })
}

/// A retried atomic between attempts: its word, step and operand.
#[derive(Clone, Copy)]
pub(super) struct Attempt {
    target: Target,
    step: Step,
    operand: Value,
    destination: Option<Destination>,
}

#[derive(Clone, Copy)]
enum Target {
    Global([Value; 2]),
    /// The index of a shared word.
    Shared(Value),
}

impl Attempt {
    /// One attempt: reads the word atomically and swaps in the next value
    /// if the word still holds it. Returns the observed value and whether
    /// the swap succeeded.
    pub(super) fn lower(self, builder: &mut Builder) -> [Value; 2] {
        let (old, observed) = match self.target {
            Target::Global([low, high]) => {
                let old = builder.emit(
                    Opcode::AtomicGlobal {
                        operation: AtomicOperation::Or,
                    },
                    [low, high, Value::Constant(0)],
                );
                let next = self.step.next(builder, old, self.operand);
                let observed = builder.emit(Opcode::CompareExchangeGlobal, [low, high, old, next]);
                (old, observed)
            }
            Target::Shared(word) => {
                let old = builder.emit(
                    Opcode::AtomicMemory {
                        space: MemorySpace::Shared,
                        operation: AtomicOperation::Or,
                        scope: Scope::Workgroup,
                        semantics: MemorySemantics::empty(),
                    },
                    [word, Value::Constant(0)],
                );
                let next = self.step.next(builder, old, self.operand);
                let observed = builder.emit(
                    Opcode::CompareExchangeMemory {
                        space: MemorySpace::Shared,
                        scope: Scope::Workgroup,
                        semantics: MemorySemantics::empty(),
                    },
                    [word, old, next],
                );
                (old, observed)
            }
        };
        [
            observed,
            builder.binary(Opcode::CompareEqual, observed, old),
        ]
    }

    /// Writes the value the successful attempt observed.
    pub(super) fn finish(self, builder: &mut Builder, observed: Value) {
        if let Some(destination) = self.destination {
            destination.write(builder, &[observed]);
        }
    }
}

impl SharedAddress {
    /// The index of the addressed shared word.
    fn word(self, builder: &mut Builder) -> Value {
        let base = if self.scale == 1 {
            self.base
        } else {
            builder.binary(Opcode::Multiply, self.base, Value::Constant(self.scale))
        };
        let base = builder.binary(Opcode::Add, base, self.uniform);
        let bytes = builder.binary(Opcode::Add, base, Value::Constant(self.offset as u32));
        builder.binary(Opcode::ShiftRightU32, bytes, Value::Constant(2))
    }
}

impl Instruction {
    /// Whether the atomic retries a compare-and-swap through
    /// [`Self::begin_attempts`] instead of lowering in one block.
    pub(super) fn retries(&self) -> bool {
        matches!(
            self,
            Self::Global {
                operation: Operation::Retried { .. },
                ..
            } | Self::Shared {
                operation: Operation::Retried { .. },
                ..
            }
        )
    }

    /// Reads a retried atomic's address and operand before its first attempt,
    /// since its destination may be one of their registers.
    pub(super) fn begin_attempts(self, builder: &mut Builder) -> Attempt {
        match self {
            Self::Global {
                destination,
                address,
                operation: Operation::Retried { step, operand },
            } => {
                let [low, high] = address.lower(builder, 0);
                Attempt {
                    target: Target::Global(
                        [low, high].map(|value| builder.unary(Opcode::Copy, value)),
                    ),
                    step,
                    operand: builder.unary(Opcode::Copy, operand),
                    destination,
                }
            }
            Self::Shared {
                destination,
                address,
                operation: Operation::Retried { step, operand },
            } => {
                let operand = builder.unary(Opcode::Copy, operand);
                Attempt {
                    target: Target::Shared(address.word(builder)),
                    step,
                    operand,
                    destination: Some(destination),
                }
            }
            _ => unreachable!("only retried atomics have attempts"),
        }
    }
    /// The stage features the atomic needs.
    pub(super) fn usage(&self) -> u32 {
        match self {
            Self::Global { .. } => crate::Usage::STORE,
            Self::Shared { .. } => crate::Usage::SHARED_MEMORY,
            Self::MemoryBarrier(_) => 0,
        }
    }

    pub(super) fn lower(self, builder: &mut Builder) {
        match self {
            Self::Global {
                destination,
                address,
                operation,
            } => {
                let [low, high] = address.lower(builder, 0);
                let result = match operation {
                    Operation::Word(operation, value) => {
                        builder.emit(Opcode::AtomicGlobal { operation }, [low, high, value])
                    }
                    Operation::CompareExchange { compare, value } => {
                        builder.emit(Opcode::CompareExchangeGlobal, [low, high, compare, value])
                    }
                    Operation::Retried { .. } => unreachable!("retried atomics lower by attempts"),
                };
                if let Some(destination) = destination {
                    destination.write(builder, &[result]);
                }
            }
            Self::Shared {
                destination,
                address,
                operation,
            } => {
                let word = address.word(builder);
                let result = match operation {
                    Operation::Word(operation, value) => builder.emit(
                        Opcode::AtomicMemory {
                            space: MemorySpace::Shared,
                            operation,
                            scope: Scope::Workgroup,
                            semantics: MemorySemantics::empty(),
                        },
                        [word, value],
                    ),
                    Operation::CompareExchange { compare, value } => builder.emit(
                        Opcode::CompareExchangeMemory {
                            space: MemorySpace::Shared,
                            scope: Scope::Workgroup,
                            semantics: MemorySemantics::empty(),
                        },
                        [word, compare, value],
                    ),
                    Operation::Retried { .. } => unreachable!("retried atomics lower by attempts"),
                };
                destination.write(builder, &[result]);
            }
            Self::MemoryBarrier(scope) => builder.effect(
                Opcode::Synchronize {
                    execution_scope: None,
                    memory_scope: scope,
                    semantics: MemorySemantics::ACQUIRE_RELEASE
                        | MemorySemantics::IMAGE_MEMORY
                        | MemorySemantics::ATOMIC_COUNTER_MEMORY
                        | MemorySemantics::WORKGROUP_MEMORY
                        | MemorySemantics::UNIFORM_MEMORY,
                },
                [],
            ),
        }
    }
}

/// A byte or halfword store into shared memory through two atomics that
/// clear and then set the addressed bits, preserving the other bytes of the
/// word for concurrent writers.
pub(super) fn store_shared_subword(
    builder: &mut Builder,
    address: Value,
    value: Value,
    width: MemoryWidth,
) {
    let bits = if width == MemoryWidth::Byte {
        0xff
    } else {
        0xffff
    };
    let word = builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2));
    let offset = crate::functions::bit_offset(builder, address);
    let mask = builder.binary(Opcode::ShiftLeft, Value::Constant(bits), offset);
    let cleared = builder.unary(Opcode::BitwiseNot, mask);
    let value = builder.binary(Opcode::BitwiseAnd, value, Value::Constant(bits));
    let value = builder.binary(Opcode::ShiftLeft, value, offset);
    for (operation, operand) in [
        (AtomicOperation::And, cleared),
        (AtomicOperation::Or, value),
    ] {
        builder.emit(
            Opcode::AtomicMemory {
                space: MemorySpace::Shared,
                operation,
                scope: Scope::Workgroup,
                semantics: MemorySemantics::empty(),
            },
            [word, operand],
        );
    }
}
