use crate::ir::{MemorySpace, MemoryWidth, Opcode};
use std::collections::BTreeMap;

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Memory {
    pub words: BTreeMap<(MemorySpace, u32), u32>,
    pub accesses: Vec<(Opcode, Vec<u32>)>,
}

pub fn initial(space: MemorySpace, word: u32) -> u32 {
    0x80ff_7f01
        ^ if space == MemorySpace::Local(0) {
            0x0100_0000
        } else {
            0x1100_0000
        }
        ^ word.wrapping_mul(0x1020_4081)
}

impl Memory {
    pub fn access(&mut self, opcode: Opcode, operands: &[u32]) -> u32 {
        self.accesses.push((opcode, operands.to_vec()));
        match opcode {
            Opcode::AtomicMemory {
                space,
                operation,
                scope,
                semantics,
            } => {
                assert_eq!(operands.len(), 2);
                assert_eq!(scope, rspirv::spirv::Scope::Device);
                assert!(semantics.is_empty());
                let old = self
                    .words
                    .get(&(space, operands[0]))
                    .copied()
                    .unwrap_or_else(|| initial(space, operands[0]));
                let value = operands[1];
                use crate::ir::AtomicOperation::*;
                let next = match operation {
                    Add => old.wrapping_add(value),
                    MinS32 => (old as i32).min(value as i32) as u32,
                    MinU32 => old.min(value),
                    MaxS32 => (old as i32).max(value as i32) as u32,
                    MaxU32 => old.max(value),
                    And => old & value,
                    Or => old | value,
                    Xor => old ^ value,
                    Exchange => value,
                };
                self.words.insert((space, operands[0]), next);
                old
            }
            Opcode::LoadMemory { space } => {
                assert_eq!(operands.len(), 1);
                self.words
                    .get(&(space, operands[0]))
                    .copied()
                    .unwrap_or_else(|| initial(space, operands[0]))
            }
            Opcode::StoreMemory { space, width } => {
                assert_eq!(operands.len(), 2);
                let word = if width == MemoryWidth::Word {
                    operands[0]
                } else {
                    operands[0] >> 2
                };
                let value = if width == MemoryWidth::Word {
                    operands[1]
                } else {
                    assert_eq!(space, MemorySpace::Shared);
                    let old = self
                        .words
                        .get(&(space, word))
                        .copied()
                        .unwrap_or_else(|| initial(space, word));
                    let bits = if width == MemoryWidth::Byte { 8 } else { 16 };
                    let bit = (operands[0] & 3) * 8;
                    assert!(
                        bit + bits <= 32,
                        "undefined subword insertion beyond the word"
                    );
                    let mask = ((1u32 << bits) - 1) << bit;
                    (old & !mask) | ((operands[1] << bit) & mask)
                };
                self.words.insert((space, word), value);
                0
            }
            other => panic!("uncaptured memory operation {other:?}"),
        }
    }
}

pub fn check_local_allocation(
    capture: &crate::StageCapture,
    usage: &crate::stage_program::Usage,
    record: &serde_json::Value,
) {
    use crate::ResourceRegistry;
    let mut registry = ResourceRegistry::new(capture.stage(), false, false);
    let local = registry.register_local_memory(capture, usage);
    assert_eq!(
        local.map(i64::from).unwrap_or(-1),
        record["localId"].as_i64().unwrap()
    );
    let allocations: Vec<_> = registry
        .local_memories()
        .iter()
        .map(|allocation| serde_json::json!({"id": allocation.id, "words": allocation.words}))
        .collect();
    assert_eq!(serde_json::to_value(allocations).unwrap(), record["local"]);
}
