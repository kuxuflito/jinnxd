//! `OpFDot2MixAcc32VALVE` (`SPV_VALVE_mixed_float_dot_product`), which
//! rspirv's grammar does not have. The emitter writes each one as an
//! extended instruction of a placeholder instruction set, and assembly
//! rewrites those into the real instruction and declares its capability.
use super::*;

/// The extension that defines the instruction.
const EXTENSION: &str = "SPV_VALVE_mixed_float_dot_product";
/// The placeholder instruction set's name; assembly removes its import.
const PLACEHOLDER_SET: &str = "jinnxd.FDot2MixAcc32VALVE";
/// `DotProductFloat16AccFloat32VALVE`.
const CAPABILITY: u32 = 6912;
/// `OpFDot2MixAcc32VALVE`.
const OPCODE: u32 = 6916;

const OP_CAPABILITY: u32 = 17;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
/// The words of the module header before the first instruction.
const HEADER_WORDS: usize = 5;

impl Emitter {
    /// `accumulator` plus the dot product of the two half-precision pairs
    /// `vectors`, as a value of the single-precision type `ty`.
    pub(super) fn mixed_dot_product(
        &mut self,
        ty: u32,
        vectors: [u32; 2],
        accumulator: u32,
    ) -> u32 {
        let set = match self.mixed_dot_product_set {
            Some(set) => set,
            None => {
                self.b.extension(EXTENSION);
                *self
                    .mixed_dot_product_set
                    .insert(self.b.ext_inst_import(PLACEHOLDER_SET))
            }
        };
        let [first, second] = vectors;
        self.b
            .ext_inst(
                ty,
                None,
                set,
                0,
                [first, second, accumulator].map(Operand::IdRef),
            )
            .unwrap()
    }
}

/// Replaces the placeholder instructions of `words`, an assembled module
/// whose placeholder instruction set has the id `set`, and declares the
/// capability after the header, where the capabilities begin.
pub(super) fn finish(words: &[u32], set: u32) -> Vec<u32> {
    let mut finished = Vec::with_capacity(words.len() + 2);
    finished.extend_from_slice(&words[..HEADER_WORDS]);
    finished.extend([2 << 16 | OP_CAPABILITY, CAPABILITY]);
    let mut rest = &words[HEADER_WORDS..];
    while let Some(&first) = rest.first() {
        let (instruction, next) = rest.split_at((first >> 16) as usize);
        rest = next;
        match (first & 0xffff, instruction) {
            (OP_EXT_INST_IMPORT, [_, id, ..]) if *id == set => {}
            (OP_EXT_INST, [_, ty, result, used_set, _, operands @ ..]) if *used_set == set => {
                let count = 3 + operands.len() as u32;
                finished.extend([count << 16 | OPCODE, *ty, *result]);
                finished.extend_from_slice(operands);
            }
            _ => finished.extend_from_slice(instruction),
        }
    }
    finished
}
