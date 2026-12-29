//! Global, local, shared and constant-buffer loads and stores.
//!
//! Global addresses are a register or register pair, plus a uniform register
//! or pair, plus a signed 24-bit byte offset. With bit 76 set the uniform
//! pair is a memory descriptor that carries cache policy and does not take
//! part in the address. Global accesses lower to the shared `LoadGlobal` and
//! `StoreGlobal` operations, whose legalization binds the address to a
//! captured storage buffer or fails the translation. Weak and constant
//! accesses are plain loads and stores. Strong accesses are volatile loads
//! and stores in a draw or dispatch that may write memory; a strong load in
//! one that writes none is a plain load.
use super::alu::File;
use super::fields::{Fields, Predicate};
use super::integer::{Destination, add_pair};
use crate::ir::{
    Builder, MemoryLoadType, MemorySpace, MemoryWidth, Opcode, Register, Value, Volatility,
};
use crate::stage_program::ConcurrentWrites;

#[derive(Clone, Copy)]
pub(super) struct Instruction {
    access: Access,
    width: Width,
    address: Address,
    /// A strong global access, which other invocations may read or write
    /// concurrently; it is volatile when one may write.
    strong: bool,
    /// The zero-fill load predicate of `LDG` (`0x381`, `0x981`): when false,
    /// the load does not touch memory and writes zero to its destination
    /// registers. `Predicate::TRUE` for all other instructions.
    load_predicate: Predicate,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Width {
    U8,
    S8,
    U16,
    S16,
    Words(u8),
}

impl Width {
    pub(super) fn decode(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::U8,
            1 => Self::S8,
            2 => Self::U16,
            3 => Self::S16,
            4 => Self::Words(1),
            5 => Self::Words(2),
            6 => Self::Words(4),
            _ => return None,
        })
    }

    fn words(self) -> u8 {
        match self {
            Self::Words(count) => count,
            _ => 1,
        }
    }

    fn load_type(self) -> MemoryLoadType {
        match self {
            Self::U8 => MemoryLoadType::U8,
            Self::S8 => MemoryLoadType::S8,
            Self::U16 => MemoryLoadType::U16,
            Self::S16 => MemoryLoadType::S16,
            Self::Words(_) => MemoryLoadType::Word,
        }
    }

    fn store_width(self) -> MemoryWidth {
        match self {
            Self::U8 | Self::S8 => MemoryWidth::Byte,
            Self::U16 | Self::S16 => MemoryWidth::Half,
            Self::Words(_) => MemoryWidth::Word,
        }
    }
}

#[derive(Clone, Copy)]
enum Access {
    Load(Destination),
    Store(Destination),
}

#[derive(Clone, Copy)]
enum Address {
    Global(GlobalAddress),
    Memory {
        space: MemorySpace,
        base: Value,
        scale: u32,
        uniform: Value,
        offset: i32,
    },
    Constant {
        slot: u8,
        base: Value,
        offset: u32,
        /// `LDC.IS`: the high half of the index register is added to `slot`
        /// to give the bank.
        segmented: bool,
    },
}

/// A 64-bit global address: register words, uniform words and a byte offset.
#[derive(Clone, Copy)]
pub(super) struct GlobalAddress {
    register: [Value; 2],
    uniform: [Value; 2],
    offset: i32,
}

impl GlobalAddress {
    /// Reads the register address at bits 24..32 (64-bit when `wide_bit` is
    /// set), the uniform register and the offset at bits 40..64.
    pub(super) fn decode(
        fields: &mut Fields,
        wide_bit: u32,
        uniform: Option<UniformAddress>,
    ) -> Option<Self> {
        let register = Destination::ordinary(fields.gpr(24));
        let register_wide = fields.bit(wide_bit);
        let register = if register_wide {
            register
                .is_aligned(2)
                .then(|| [register.value(0), register.value(1)])?
        } else {
            [register.value(0), Value::Constant(0)]
        };
        let uniform = match uniform {
            Some(UniformAddress { start, descriptor }) => {
                fields.expect(91..92, 1)?;
                let index = fields.get(start..start + 6) as u8;
                // The two bits after the index are clear unless they hold the
                // register width or the descriptor flag.
                for bit in start + 6..start + 8 {
                    if bit != wide_bit && bit != descriptor {
                        fields.expect(bit..bit + 1, 0)?;
                    }
                }
                let wide = fields.bit(72);
                // The descriptor form names a cache-policy pair, not an addend.
                // The descriptor form takes a 64-bit address register.
                if fields.bit(descriptor) {
                    if !Fields::is_zero_uniform(index) && !index.is_multiple_of(2)
                        || !wide
                        || !register_wide
                    {
                        return None;
                    }
                    [Value::Constant(0); 2]
                } else if wide {
                    if !Fields::is_zero_uniform(index) && !index.is_multiple_of(2) {
                        return None;
                    }
                    [Value::uniform(index), uniform_next(index)]
                } else {
                    [Value::uniform(index), Value::Constant(0)]
                }
            }
            None => [Value::Constant(0); 2],
        };
        Some(Self {
            register,
            uniform,
            offset: fields.signed(40..64),
        })
    }

    /// The low and high words of the address plus `extra` bytes.
    pub(super) fn lower(self, builder: &mut Builder, extra: u32) -> [Value; 2] {
        let mut address = self.register;
        if self.uniform != [Value::Constant(0); 2] {
            address = add_pair(builder, address, self.uniform);
        }
        let offset = (self.offset as u32).wrapping_add(extra);
        if offset != 0 {
            let high = if (self.offset as i64 + i64::from(extra)) < 0 {
                u32::MAX
            } else {
                0
            };
            address = add_pair(
                builder,
                address,
                [Value::Constant(offset), Value::Constant(high)],
            );
        }
        address
    }
}

/// Where an instruction encodes its uniform address register and the flag
/// that makes that register a memory descriptor.
#[derive(Clone, Copy)]
pub(super) struct UniformAddress {
    pub(super) start: u32,
    pub(super) descriptor: u32,
}

/// Loads and stores flag the descriptor after their memory type.
const ACCESS_DESCRIPTOR: u32 = 76;

fn uniform_next(index: u8) -> Value {
    if Fields::is_zero_uniform(index) {
        Value::Constant(0)
    } else {
        Value::uniform(index + 1)
    }
}

/// Cache operations 0..5 (`.EF`, the default, `.EL`, `.LU`, `.EU` and `.NA`)
/// are hints without effect on results. `.LU` marks a last use, after which
/// the guest does not read the location again before writing it.
fn eviction(fields: &mut Fields) -> Option<()> {
    (fields.get(84..87) <= 5).then_some(())
}

/// Weak ordering, constant loads, or strong ordering at workgroup, device or
/// system scope, which reports `true`. Value 4 is `.CONSTANT` on a load and
/// `.STRONG.SM.PRIVATE` on a store. Strong accesses are volatile accesses,
/// which drivers perform at device scope; device scope covers a narrower
/// scope, and system scope is device scope because memory shared with the
/// CPU is the same storage buffer.
fn ordering(fields: &mut Fields, store: bool) -> Option<bool> {
    match fields.get(77..81) {
        0 => Some(false),
        4 => Some(store),
        5 | 7 | 10 => Some(true),
        _ => None,
    }
}

pub(super) fn decode(opcode: u32, fields: &mut Fields) -> Option<Instruction> {
    let register = |fields: &mut Fields, start| Destination::ordinary(fields.gpr(start));
    let mut strong = false;
    let mut load_predicate = Predicate::TRUE;
    let (access, width, address) = match opcode {
        0x381 | 0x981 => {
            let width = Width::decode(fields.get(73..76))?;
            let uniform = (opcode == 0x981).then_some(UniformAddress {
                start: 32,
                descriptor: ACCESS_DESCRIPTOR,
            });
            if uniform.is_none() {
                fields.expect(32..40, 0)?;
            }
            // The zero-fill load predicate of both forms, encoded in reverse (0 = PT, 7 = P0).
            load_predicate = fields.reversed_predicate(64, 67);
            let wide = if opcode == 0x981 { 90 } else { 72 };
            let address = GlobalAddress::decode(fields, wide, uniform)?;
            strong = ordering(fields, false)?;
            fields.expect(81..84, 7)?;
            eviction(fields)?;
            (
                Access::Load(register(fields, 16)),
                width,
                Address::Global(address),
            )
        }
        0x386 | 0x986 => {
            let data = register(fields, 32);
            let width = Width::decode(fields.get(73..76))?;
            let uniform = (opcode == 0x986).then_some(UniformAddress {
                start: 64,
                descriptor: ACCESS_DESCRIPTOR,
            });
            let wide = if opcode == 0x986 { 90 } else { 72 };
            let address = GlobalAddress::decode(fields, wide, uniform)?;
            strong = ordering(fields, true)?;
            eviction(fields)?;
            (Access::Store(data), width, Address::Global(address))
        }
        0x383 | 0x384 | 0x387 | 0x388 | 0x983 | 0x984 | 0x987 | 0x988 => {
            let load = matches!(opcode & 0x1ff, 0x183 | 0x184);
            let shared = matches!(opcode & 0x1ff, 0x184 | 0x188);
            let access = if load {
                Access::Load(register(fields, 16))
            } else {
                Access::Store(register(fields, 32))
            };
            let start = if load { 32 } else { 64 };
            // A uniform-capable store requires bit 91. Without it a load's
            // uniform field is clear and adds nothing.
            if opcode & 0x800 != 0 && !load {
                fields.expect(91..92, 1)?;
            }
            let uniform = if opcode & 0x800 != 0 && fields.bit(91) {
                fields.uniform_value(start)?
            } else {
                fields.expect(start..start + 8, 0)?;
                Value::Constant(0)
            };
            let width = Width::decode(fields.get(73..76))?;
            let scale = if shared {
                // Load results report no predicate.
                if load {
                    fields.expect(87..88, 0)?;
                }
                1 << [0, 2, 3, 4][fields.get(78..80) as usize]
            } else {
                eviction(fields)?;
                1
            };
            let address = Address::Memory {
                space: if shared {
                    MemorySpace::Shared
                } else {
                    MemorySpace::Local(0)
                },
                base: fields.gpr_value(24),
                scale,
                uniform,
                offset: fields.signed(40..64),
            };
            (access, width, address)
        }
        0xb82 | 0xabb => constant_load(opcode, fields)?,
        _ => return None,
    };
    let register = match access {
        Access::Load(register) | Access::Store(register) => register,
    };
    register.is_aligned(width.words()).then_some(Instruction {
        access,
        width,
        address,
        strong,
        load_predicate,
    })
}

/// Indexed loads from a bound constant buffer: `LDC` into an ordinary
/// register, and `ULDC` indexed by a uniform register into a uniform
/// register.
fn constant_load(opcode: u32, fields: &mut Fields) -> Option<(Access, Width, Address)> {
    // Bits 78..80 select the index mode: `LDC.IS` (2) takes the bank
    // offset from the high half of the index register; `.IL` (1) and
    // `.ISL` (3) are unsupported.
    fields.expect(76..78, 0)?;
    let segmented = match fields.get(78..80) {
        0 => false,
        2 if opcode == 0xb82 => true,
        _ => return None,
    };
    let width = Width::decode(fields.get(73..76))?;
    if matches!(width, Width::Words(4)) {
        return None;
    }
    let slot = fields.get(54..59);
    if !crate::readable_constant_bank(slot) {
        return None;
    }
    let (destination, base) = if opcode == 0xabb {
        // The uniform datapath flag.
        fields.expect(91..92, 1)?;
        (
            Destination::decode(fields, File::Uniform)?,
            fields.uniform_value(24)?,
        )
    } else {
        (Destination::ordinary(fields.gpr(16)), fields.gpr_value(24))
    };
    let address = Address::Constant {
        slot: slot as u8,
        base,
        offset: fields.signed(38..54) as u32,
        segmented,
    };
    Some((Access::Load(destination), width, address))
}

impl Instruction {
    /// Jump table discovery can check the destination of `LDC.IS` before
    /// the stage's bound-bank mask is available.
    pub(super) fn segmented_constant_destinations(self) -> Option<Vec<Register>> {
        let (
            Address::Constant {
                segmented: true, ..
            },
            Access::Load(destination),
        ) = (self.address, self.access)
        else {
            return None;
        };
        Some(
            (0..self.width.words())
                .filter_map(|word| match destination.value(word) {
                    Value::Register(register) => Some(register),
                    _ => None,
                })
                .collect(),
        )
    }

    /// The zero-fill load predicate (`Predicate::TRUE` when unconditional).
    pub(super) fn load_predicate(self) -> Predicate {
        self.load_predicate
    }

    /// Writes zero to every destination word when a predicated global load's
    /// predicate does not hold.
    pub(super) fn lower_zero(self, builder: &mut Builder) {
        if let Access::Load(destination) = self.access {
            let zeros = [Value::Constant(0); 4];
            destination.write(builder, &zeros[..usize::from(self.width.words())]);
        }
    }

    /// The stage features the access needs.
    pub(super) fn usage(&self) -> u32 {
        if self.load_predicate.is_constant(false) {
            return 0;
        }
        match (&self.access, &self.address) {
            (Access::Store(_), Address::Global(_)) => crate::Usage::STORE,
            (_, Address::Memory { space, .. }) => match space {
                MemorySpace::Local(_) => crate::Usage::LOCAL_MEMORY,
                MemorySpace::Shared => crate::Usage::SHARED_MEMORY,
                // The stage buffer is reached through its own instructions,
                // the fragment exchange only through matrix multiply-adds.
                MemorySpace::TaskPayload
                | MemorySpace::MeshAttributes
                | MemorySpace::MeshMap
                | MemorySpace::MeshPrimitiveCount
                | MemorySpace::FragmentExchange => 0,
            },
            _ => 0,
        }
    }

    pub(super) fn lower(self, builder: &mut Builder, context: super::Context<'_>) {
        if self.load_predicate.is_constant(false) {
            self.lower_zero(builder);
            return;
        }
        let count = self.width.words();
        match (self.address, self.access) {
            (Address::Global(address), access) => {
                let words = address.lower(builder, 0);
                // A strong store makes its own draw or dispatch one that may
                // write memory, so it is always volatile.
                let volatility =
                    if self.strong && context.concurrent_writes() == ConcurrentWrites::Possible {
                        Volatility::Volatile
                    } else {
                        Volatility::Plain
                    };
                match access {
                    Access::Load(destination) => {
                        let loaded = if count == 1 {
                            vec![builder.emit(
                                Opcode::LoadGlobal {
                                    data_type: self.width.load_type(),
                                    volatility,
                                    words: 1,
                                },
                                words,
                            )]
                        } else {
                            builder.emit_many(
                                Opcode::LoadGlobal {
                                    data_type: MemoryLoadType::Word,
                                    volatility,
                                    words: count,
                                },
                                usize::from(count),
                                words,
                            )
                        };
                        destination.write(builder, &loaded);
                    }
                    Access::Store(data) => {
                        let mut sources = Vec::with_capacity(2 + usize::from(count));
                        sources.extend_from_slice(&words);
                        for index in 0..count {
                            sources.push(data.value(index));
                        }
                        builder.effect(
                            Opcode::StoreGlobal {
                                width: self.width.store_width(),
                                volatility,
                                words: count,
                            },
                            sources,
                        );
                    }
                }
            }
            (
                Address::Memory {
                    space,
                    base,
                    scale,
                    uniform,
                    offset,
                },
                access,
            ) => {
                let base = if scale == 1 {
                    base
                } else {
                    builder.binary(Opcode::Multiply, base, Value::Constant(scale))
                };
                let base = builder.binary(Opcode::Add, base, uniform);
                let address = builder.binary(Opcode::Add, base, Value::Constant(offset as u32));
                match access {
                    Access::Load(destination) => {
                        let values = load_memory(builder, space, address, self.width);
                        destination.write(builder, &values);
                    }
                    Access::Store(data) => store_memory(builder, space, address, self.width, data),
                }
            }
            (
                Address::Constant {
                    slot,
                    base,
                    offset,
                    segmented,
                },
                Access::Load(destination),
            ) => {
                let (base, bank) = if segmented {
                    let (base, bank) = crate::constant_bank::segment(builder, base, slot);
                    (base, Some((bank, context.constant_buffer_use())))
                } else {
                    (base, None)
                };
                let address = builder.binary(Opcode::Add, base, Value::Constant(offset));
                let word = builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2));
                let mut values = Vec::with_capacity(usize::from(count));
                for index in 0..count {
                    let word = if index == 0 {
                        word
                    } else {
                        builder.binary(Opcode::Add, word, Value::Constant(u32::from(index)))
                    };
                    values.push(match bank {
                        Some((bank, banks)) => {
                            crate::constant_bank::select(builder, bank, banks, word)
                        }
                        None => builder.unary(Opcode::LoadConstantBuffer { slot }, word),
                    });
                }
                if count == 1 {
                    values[0] = extract(builder, values[0], address, self.width);
                }
                destination.write(builder, &values);
            }
            (Address::Constant { .. }, Access::Store(_)) => {
                unreachable!("constant buffers are read-only")
            }
        }
    }
}

/// The byte or halfword at `address` within a loaded word.
fn extract(builder: &mut Builder, word: Value, address: Value, width: Width) -> Value {
    if matches!(width, Width::Words(_)) {
        return word;
    }
    let offset = crate::functions::bit_offset(builder, address);
    extract_field(builder, word, offset, width)
}

/// The byte or halfword of `width` at `offset` bits within `word`, zero- or
/// sign-extended as `width` says; `word` itself for a word width.
pub(super) fn extract_field(
    builder: &mut Builder,
    word: Value,
    offset: Value,
    width: Width,
) -> Value {
    let (bits, signed) = match width {
        Width::U8 => (8, false),
        Width::S8 => (8, true),
        Width::U16 => (16, false),
        Width::S16 => (16, true),
        Width::Words(_) => return word,
    };
    builder.emit(
        if signed {
            Opcode::BitfieldExtractS32
        } else {
            Opcode::BitfieldExtractU32
        },
        [word, offset, Value::Constant(bits)],
    )
}

pub(super) fn load_memory(
    builder: &mut Builder,
    space: MemorySpace,
    address: Value,
    width: Width,
) -> Vec<Value> {
    let word = builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2));
    let count = width.words();
    let mut values = Vec::with_capacity(usize::from(count));
    for index in 0..count {
        let word = if index == 0 {
            word
        } else {
            builder.binary(Opcode::Add, word, Value::Constant(u32::from(index)))
        };
        values.push(builder.unary(Opcode::LoadMemory { space }, word));
    }
    if count == 1 {
        values[0] = extract(builder, values[0], address, width);
    }
    values
}

/// Shared subword stores update their bytes atomically. Local subword stores
/// merge into the containing word, which only this invocation owns.
fn store_memory(
    builder: &mut Builder,
    space: MemorySpace,
    address: Value,
    width: Width,
    data: Destination,
) {
    let word = builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2));
    if let Width::Words(count) = width {
        for index in 0..count {
            let word = if index == 0 {
                word
            } else {
                builder.binary(Opcode::Add, word, Value::Constant(u32::from(index)))
            };
            builder.effect(
                Opcode::StoreMemory {
                    space,
                    width: MemoryWidth::Word,
                },
                [word, data.value(index)],
            );
        }
        return;
    }
    let width = width.store_width();
    if space == MemorySpace::Shared {
        super::atomic::store_shared_subword(builder, address, data.value(0), width);
        return;
    }
    let bits = if width == MemoryWidth::Byte { 8 } else { 16 };
    let old = builder.unary(Opcode::LoadMemory { space }, word);
    let offset = crate::functions::bit_offset(builder, address);
    let merged = builder.emit(
        Opcode::BitfieldInsert,
        [old, data.value(0), offset, Value::Constant(bits)],
    );
    builder.effect(
        Opcode::StoreMemory {
            space,
            width: MemoryWidth::Word,
        },
        [word, merged],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_ldg_zero_fill_load_predicate() {
        // Both forms observed in Yoshi carry the predicate in the same field.
        for (form, words, index) in [
            (
                "LDG.E.EL.CONSTANT R1, [R1+UR4.64], !P0",
                [0x0000_0004_0101_7981u64, 0x000e_a800_081e_890fu64],
                0,
            ),
            (
                "LDG.E.CONSTANT R28, [R46+0x8], !P1",
                [0x0000_0800_2e1c_7381u64, 0x000e_a200_001e_890eu64],
                1,
            ),
        ] {
            let mut fields = Fields::new(words);
            let opcode = fields.get(0..12);
            fields.predicate(12, 15);
            let instruction = decode(opcode, &mut fields)
                .and_then(|decoded| fields.finish(decoded))
                .unwrap_or_else(|| panic!("{form} must decode completely"));
            assert!(
                instruction.load_predicate()
                    == Predicate {
                        index,
                        inverted: true,
                        uniform: false,
                    },
                "{form}"
            );
        }

        // Reversed encoding: 0x0 = PT, 0x7 = P0, 0x8 = !PT, 0xf = !P0, set in
        // the uniform-address word above.
        let yoshi = [0x0000_0004_0101_7981u64, 0x000e_a800_081e_890fu64];
        for (bits, index, inverted) in [
            (0x0u64, 7u8, false),
            (0x7, 0, false),
            (0x8, 7, true),
            (0xf, 0, true),
        ] {
            let words = [yoshi[0], (yoshi[1] & !0xf) | bits];
            let mut f = Fields::new(words);
            let op = f.get(0..12);
            f.predicate(12, 15);
            let inst = decode(op, &mut f)
                .and_then(|decoded| f.finish(decoded))
                .expect("LDG predicate variant must decode");
            assert!(
                inst.load_predicate()
                    == Predicate {
                        index,
                        inverted,
                        uniform: false,
                    }
            );
        }
    }
}
