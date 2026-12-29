//! The location-decorated interface variables of a stage's SPIR-V, read so
//! that their locations can be packed below the device's interface limits.
//!
//! Guest attributes and varyings keep their guest index as their location,
//! so a stage that uses few of them can still name locations past a device
//! limit. Packing moves them to the lowest locations by rewriting the
//! Location literals in place.
use super::StageSource;
use crate::{Error, Result};
use rspirv::spirv::{Decoration, Op, StorageClass};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

/// Words of the SPIR-V module header.
const HEADER_WORDS: usize = 5;
/// Locations a location mask can name.
const MASK_LOCATIONS: u32 = u32::BITS;
/// A variable whose type or location the mask cannot describe.
const UNSUPPORTED: Error = Error::Unsupported("shader interface type or location");

/// A type that interface variables can have, by the locations it occupies.
enum InterfaceType {
    /// A scalar or vector of `components`; `wide` for 64-bit components.
    Vector {
        components: u32,
        wide: bool,
    },
    Matrix {
        column: u32,
        columns: u32,
    },
    /// An array whose length is the constant with id `length`.
    Array {
        element: u32,
        length: u32,
    },
    Pointer {
        pointee: u32,
    },
}

/// One input or output variable of a module.
struct Variable {
    class: StorageClass,
    ty: u32,
    /// The location and the index of its literal in the module's words;
    /// `None` for a built-in.
    location: Option<(u32, usize)>,
    /// Decorated as a built-in, or a block of built-in members.
    built_in: bool,
}

/// The locations one variable occupies, and the index of its Location
/// literal in the module's words.
#[derive(Clone, Copy)]
pub(super) struct LocationRange {
    pub(super) first: u32,
    pub(super) count: u32,
    word: usize,
}

/// The input and output variables of a module with one entry point, so
/// every such variable belongs to that entry point's stage.
pub(super) struct Interface {
    pub(super) flat_vertex_input: bool,
    variables: Vec<Variable>,
    types: HashMap<u32, InterfaceType>,
    constants: HashMap<u32, u32>,
}

impl Interface {
    pub(super) fn scan(words: &[u32]) -> Result<Self> {
        let mut locations = HashMap::new();
        let mut built_ins = HashSet::new();
        let mut built_in_blocks = HashSet::new();
        let mut types = HashMap::new();
        let mut constants = HashMap::new();
        let mut declared = Vec::new();
        let mut flat = Vec::new();
        let mut per_primitive = Vec::new();
        let mut rest = words.get(HEADER_WORDS..).ok_or_else(truncated)?;
        while let Some(&first) = rest.first() {
            let position = words.len() - rest.len();
            let count = (first >> 16) as usize;
            let Some(instruction) = rest.get(..count).filter(|_| count != 0) else {
                return Err(truncated());
            };
            rest = &rest[count..];
            let operands = &instruction[1..];
            let opcode = first & 0xffff;
            let decorate = opcode == Op::Decorate as u32;
            match operands {
                [target, decoration] if decorate && *decoration == Decoration::Flat as u32 => {
                    flat.push(*target);
                }
                [target, decoration]
                    if decorate && *decoration == Decoration::PerPrimitiveEXT as u32 =>
                {
                    per_primitive.push(*target);
                }
                [target, decoration, value, ..]
                    if decorate && *decoration == Decoration::Location as u32 =>
                {
                    // The literal is the fourth word of the instruction.
                    locations.insert(*target, (*value, position + 3));
                }
                [target, decoration, ..]
                    if decorate && *decoration == Decoration::BuiltIn as u32 =>
                {
                    built_ins.insert(*target);
                }
                [block, _, decoration, ..]
                    if opcode == Op::MemberDecorate as u32
                        && *decoration == Decoration::BuiltIn as u32 =>
                {
                    built_in_blocks.insert(*block);
                }
                [id, width, ..]
                    if opcode == Op::TypeInt as u32 || opcode == Op::TypeFloat as u32 =>
                {
                    let wide = *width == 64;
                    types.insert(
                        *id,
                        InterfaceType::Vector {
                            components: 1,
                            wide,
                        },
                    );
                }
                [id, ..] if opcode == Op::TypeBool as u32 => {
                    types.insert(
                        *id,
                        InterfaceType::Vector {
                            components: 1,
                            wide: false,
                        },
                    );
                }
                [id, component, components] if opcode == Op::TypeVector as u32 => {
                    let wide = matches!(
                        types.get(component),
                        Some(InterfaceType::Vector { wide: true, .. })
                    );
                    let components = *components;
                    types.insert(*id, InterfaceType::Vector { components, wide });
                }
                [id, column, columns] if opcode == Op::TypeMatrix as u32 => {
                    let (column, columns) = (*column, *columns);
                    types.insert(*id, InterfaceType::Matrix { column, columns });
                }
                [id, element, length] if opcode == Op::TypeArray as u32 => {
                    let (element, length) = (*element, *length);
                    types.insert(*id, InterfaceType::Array { element, length });
                }
                [id, _, pointee] if opcode == Op::TypePointer as u32 => {
                    types.insert(*id, InterfaceType::Pointer { pointee: *pointee });
                }
                [_, id, value, ..] if opcode == Op::Constant as u32 => {
                    constants.insert(*id, *value);
                }
                [ty, id, class, ..]
                    if opcode == Op::Variable as u32
                        && (*class == StorageClass::Input as u32
                            || *class == StorageClass::Output as u32) =>
                {
                    let class = if *class == StorageClass::Input as u32 {
                        StorageClass::Input
                    } else {
                        StorageClass::Output
                    };
                    declared.push((class, *ty, *id));
                }
                _ => {}
            }
        }
        // A block of built-ins, or an array of them, carries its decorations
        // on its members.
        let block = |mut ty: u32| loop {
            match types.get(&ty) {
                Some(InterfaceType::Pointer { pointee: inner })
                | Some(InterfaceType::Array { element: inner, .. }) => ty = *inner,
                _ => break built_in_blocks.contains(&ty),
            }
        };
        let flat_vertex_input = declared.iter().any(|(class, _, id)| {
            *class == StorageClass::Input
                && locations.contains_key(id)
                && flat.contains(id)
                && !per_primitive.contains(id)
        });
        let variables = declared
            .into_iter()
            .map(|(class, ty, id)| Variable {
                class,
                ty,
                location: locations.get(&id).copied(),
                built_in: built_ins.contains(&id) || block(ty),
            })
            .collect();
        Ok(Self {
            flat_vertex_input,
            variables,
            types,
            constants,
        })
    }

    /// The locations of the `class` variables, one bit each, and the range
    /// of each variable.
    pub(super) fn locations(&self, class: StorageClass) -> Result<(u32, Vec<LocationRange>)> {
        let mut mask = 0u32;
        let mut ranges = Vec::new();
        for variable in self.variables.iter().filter(|v| v.class == class) {
            let Some((first, word)) = variable.location else {
                // Built-ins have no location; other variables must have one.
                if variable.built_in {
                    continue;
                }
                return Err(UNSUPPORTED);
            };
            let count = self.occupied(variable.ty)?;
            if count == 0 {
                continue;
            }
            if first
                .checked_add(count)
                .is_none_or(|end| end > MASK_LOCATIONS)
            {
                return Err(UNSUPPORTED);
            }
            mask |= range_mask(first, count);
            ranges.push(LocationRange { first, count, word });
        }
        Ok((mask, ranges))
    }

    /// The number of consecutive locations a variable of type `id` occupies.
    /// Array lengths must be plain constants.
    fn occupied(&self, id: u32) -> Result<u32> {
        match self.types.get(&id).ok_or(UNSUPPORTED)? {
            InterfaceType::Pointer { pointee } => self.occupied(*pointee),
            // A 64-bit vector of three or four components takes two locations.
            InterfaceType::Vector { components, wide } => {
                Ok(if *wide && *components > 2 { 2 } else { 1 })
            }
            InterfaceType::Matrix { column, columns } => self
                .occupied(*column)?
                .checked_mul(*columns)
                .ok_or(UNSUPPORTED),
            InterfaceType::Array { element, length } => self
                .occupied(*element)?
                .checked_mul(*self.constants.get(length).ok_or(UNSUPPORTED)?)
                .ok_or(UNSUPPORTED),
        }
    }
}

/// Moves the variables of `ranges` in `source` to the location `packed`
/// gives their first location, copying the module only when one moves.
pub(super) fn rewrite(
    source: &mut StageSource,
    ranges: &[LocationRange],
    packed: impl Fn(u32) -> u32,
) {
    if ranges
        .iter()
        .all(|range| packed(range.first) == range.first)
    {
        return;
    }
    let mut words = source.words.to_vec();
    for range in ranges {
        words[range.word] = packed(range.first);
    }
    source.words = words.into();
}

/// The mask of `count` locations from `first`.
pub(super) fn range_mask(first: u32, count: u32) -> u32 {
    (u32::MAX >> (MASK_LOCATIONS - count)) << first
}

/// The number of locations of `mask` below `location`.
pub(super) fn rank(mask: u32, location: u32) -> u32 {
    (mask & !(u32::MAX << location)).count_ones()
}

/// The error of a module that ends inside its header or an instruction.
fn truncated() -> Error {
    Error::Message("truncated shader SPIR-V".into())
}

/// The first eight bytes of the SHA-256 of a module, naming it in errors.
pub(super) fn module_hash(words: &[u32]) -> u64 {
    let hash = Sha256::digest(
        words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    u64::from_be_bytes(hash[..8].try_into().unwrap())
}
