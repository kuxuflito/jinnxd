//! Entries that only store or load fields of the object in `x0`: builders and state objects,
//! whose contents live in the game's storage. The builder, object and state layouts there are the
//! host's, one for every release, with one exception: an initialized buffer keeps its pool, offset
//! and size where the console driver keeps them, as a game may store a new offset there (`memory`).
//! Bind checks that each layout ends within what the release's own driver writes
//! (`release::fit`). One body serves the accessors, described by an `Accessor`.
use super::guest::{self, Result};
use jinnxd_cpu::guest::HostCall;
use std::ops::Range;

/// The largest `Accessor::Defaults` extent, a bound above every host builder layout.
pub(crate) const MAX_EXTENT: usize = 0x100;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Width {
    U8 = 1,
    U32 = 4,
    U64 = 8,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Field {
    pub(crate) offset: u32,
    pub(crate) width: Width,
}
pub(crate) const fn u8_at(offset: u32) -> Field {
    Field {
        offset,
        width: Width::U8,
    }
}
pub(crate) const fn u32_at(offset: u32) -> Field {
    Field {
        offset,
        width: Width::U32,
    }
}
pub(crate) const fn u64_at(offset: u32) -> Field {
    Field {
        offset,
        width: Width::U64,
    }
}

/// A bit field of the 32-bit word at `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bits {
    pub(crate) offset: u32,
    pub(crate) shift: u32,
    pub(crate) width: u32,
}
impl Bits {
    pub(crate) const fn new(offset: u32, shift: u32, width: u32) -> Self {
        Self {
            offset,
            shift,
            width,
        }
    }
    const fn mask(self) -> u32 {
        (u32::MAX >> (32 - self.width)) << self.shift
    }
    /// The field's value in `word`.
    pub(crate) const fn of(self, word: u32) -> u32 {
        (word & self.mask()) >> self.shift
    }
    /// `word` with the field set to `value`. A one-bit field holds an `NVNboolean`, whose value
    /// is its low byte.
    pub(crate) const fn with(self, word: u32, value: u64) -> u32 {
        let value = if self.width == 1 {
            (value as u8 != 0) as u32
        } else {
            value as u32
        };
        (word & !self.mask()) | ((value << self.shift) & self.mask())
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Accessor {
    /// Stores integer arguments 1.. in these bit fields.
    SetBits(&'static [Bits]),
    /// Returns the bit field in `x0`.
    GetBits(Bits),
    /// Stores each bit field through the pointer in arguments 1.., as a 32-bit value.
    GetBitsThrough(&'static [Bits]),
    /// Stores integer arguments 1.. in these fields.
    Set(&'static [Field]),
    /// Stores integer argument 1 in `value` and 1 in the byte `set`.
    SetMarked { value: Field, set: Field },
    /// Stores floating-point arguments 0.. in these 32-bit fields.
    SetFloats(&'static [Field]),
    /// Returns the field in `x0`.
    Get(Field),
    /// Returns the 32-bit field in `s0`.
    GetFloat(Field),
    /// Stores each field through the pointer in arguments 1.., as a 32-bit value, or 64-bit for
    /// a 64-bit field.
    GetThrough(&'static [Field]),
    /// Stores `value` through the pointer in argument 1 and returns the byte `set`.
    GetIfSet { value: Field, set: Field },
    /// Copies `length` bytes from the pointer in argument 1 to `offset`.
    SetFrom { offset: u32, length: u32 },
    /// Copies `length` bytes at `offset` to the pointer in argument 1.
    GetInto { offset: u32, length: u32 },
    /// Clears the bytes `cleared`, then stores the values. Builders keep the device they were
    /// given before their defaults, so the range starts after it.
    Defaults {
        cleared: Range<u32>,
        values: &'static [(Field, u64)],
    },
    /// Returns the value and does nothing else.
    Constant(u64),
    /// Does nothing: labels and hints with no effect on the host.
    Nothing,
}

/// Runs `accessor` for the call.
pub(crate) fn access(call: &mut HostCall<'_>, accessor: Accessor) -> Result {
    let object = guest::argument(call, 0);
    match accessor {
        Accessor::SetBits(fields) => {
            for (index, bits) in fields.iter().enumerate() {
                let value = guest::argument(call, index + 1);
                let address = object + u64::from(bits.offset);
                let word = guest::read_u32(call, address)?;
                guest::write_u32(call, address, bits.with(word, value))?;
            }
        }
        Accessor::GetBits(bits) => {
            let word = guest::read_u32(call, object + u64::from(bits.offset))?;
            guest::set_result(call, bits.of(word).into());
        }
        Accessor::GetBitsThrough(fields) => {
            for (index, bits) in fields.iter().enumerate() {
                let word = guest::read_u32(call, object + u64::from(bits.offset))?;
                let target = guest::argument(call, index + 1);
                guest::write_u32(call, target, bits.of(word))?;
            }
        }
        Accessor::Set(fields) => {
            for (index, field) in fields.iter().enumerate() {
                let value = guest::argument(call, index + 1);
                store(call, object, *field, value)?;
            }
        }
        Accessor::SetMarked { value, set } => {
            let argument = guest::argument(call, 1);
            store(call, object, value, argument)?;
            store(call, object, set, 1)?;
        }
        Accessor::SetFloats(fields) => {
            for (index, field) in fields.iter().enumerate() {
                let value = guest::float_argument(call, index);
                store(call, object, *field, u64::from(value.to_bits()))?;
            }
        }
        Accessor::Get(field) => {
            let value = load(call, object, field)?;
            guest::set_result(call, value);
        }
        Accessor::GetFloat(field) => {
            let value = load(call, object, field)?;
            guest::set_float_result(call, f32::from_bits(value as u32));
        }
        Accessor::GetThrough(fields) => {
            for (index, field) in fields.iter().enumerate() {
                let value = load(call, object, *field)?;
                let target = guest::argument(call, index + 1);
                match field.width {
                    Width::U64 => guest::write_u64(call, target, value)?,
                    _ => guest::write_u32(call, target, value as u32)?,
                }
            }
        }
        Accessor::GetIfSet { value, set } => {
            let stored = load(call, object, value)?;
            let target = guest::argument(call, 1);
            guest::write_u32(call, target, stored as u32)?;
            let set = load(call, object, set)?;
            guest::set_result(call, set);
        }
        Accessor::SetFrom { offset, length } => {
            let source = guest::argument(call, 1);
            let mut bytes = [0; MAX_EXTENT];
            let bytes = &mut bytes[..length as usize];
            guest::read(call, source, bytes)?;
            guest::write(call, object + u64::from(offset), bytes)?;
        }
        Accessor::GetInto { offset, length } => {
            let target = guest::argument(call, 1);
            let mut bytes = [0; MAX_EXTENT];
            let bytes = &mut bytes[..length as usize];
            guest::read(call, object + u64::from(offset), bytes)?;
            guest::write(call, target, bytes)?;
        }
        Accessor::Defaults { cleared, values } => {
            let length = (cleared.end - cleared.start) as usize;
            guest::write(
                call,
                object + u64::from(cleared.start),
                &[0; MAX_EXTENT][..length],
            )?;
            for &(field, value) in values {
                store(call, object, field, value)?;
            }
        }
        Accessor::Constant(value) => guest::set_result(call, value),
        Accessor::Nothing => {}
    }
    Ok(())
}

pub(crate) fn store(call: &HostCall<'_>, object: u64, field: Field, value: u64) -> Result {
    let bytes = value.to_le_bytes();
    guest::write(
        call,
        object + u64::from(field.offset),
        &bytes[..field.width as usize],
    )
}
pub(crate) fn load(call: &HostCall<'_>, object: u64, field: Field) -> Result<u64> {
    let mut bytes = [0; 8];
    guest::read(
        call,
        object + u64::from(field.offset),
        &mut bytes[..field.width as usize],
    )?;
    Ok(u64::from_le_bytes(bytes))
}
