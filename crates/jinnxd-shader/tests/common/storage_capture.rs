use crate::ir::Opcode;
use std::collections::BTreeMap;

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Storage {
    pub words: BTreeMap<(u32, u32), u32>,
    pub writes: Vec<(u32, u32, u32, u32)>,
}
impl Storage {
    fn read(&self, binding: u32, word: u32) -> u32 {
        self.words
            .get(&(binding, word))
            .copied()
            .unwrap_or_else(|| 0x80ff_7f01 ^ (binding << 24) ^ word.wrapping_mul(0x1020_4081))
    }

    fn write(&mut self, binding: u32, word: u32, old: u32, value: u32) {
        self.words.insert((binding, word), value);
        self.writes.push((binding, word, old, value));
    }

    pub fn access(&mut self, opcode: Opcode, operands: &[u32]) -> u32 {
        match opcode {
            Opcode::LoadStorage { binding, .. } => {
                assert_eq!(operands.len(), 1);
                self.read(binding, operands[0])
            }
            Opcode::StoreStorage { binding, .. } => {
                assert_eq!(operands.len(), 2);
                let word = operands[0];
                let old = self.read(binding, word);
                self.write(binding, word, old, operands[1]);
                0
            }
            Opcode::CompareExchangeStorage {
                binding,
                scope,
                semantics,
            } => {
                assert_eq!(operands.len(), 3);
                assert_eq!(scope, rspirv::spirv::Scope::Device);
                assert!(semantics.is_empty());
                let old = self.read(binding, operands[0]);
                if old == operands[1] {
                    self.write(binding, operands[0], old, operands[2]);
                }
                old
            }
            other => panic!("unlegalized storage access {other:?}"),
        }
    }
}
