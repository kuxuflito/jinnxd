use super::Builder;
use crate::guest::{DecodedInstruction, ExecutionMode, Semantics};

impl Builder {
    pub(super) fn vector_instruction(&mut self, decoded: DecodedInstruction) -> bool {
        if decoded.mode() != ExecutionMode::A64 {
            return false;
        }
        let Semantics::VectorMove(value) = decoded.semantics() else {
            return false;
        };
        self.simd_vector_move(value)
    }
}
