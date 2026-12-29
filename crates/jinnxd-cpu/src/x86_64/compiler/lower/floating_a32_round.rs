//! A32 integral rounding has native and math helper paths, not the software FP helper.
use super::{super::packed::Packed as P, Builder};
use crate::guest::{
    DecodedInstruction, ExecutionMode, Semantics,
    floating::{Operation, View, round::Mode},
};

impl Builder {
    pub(super) fn floating_a32_round(&mut self, decoded: DecodedInstruction) -> bool {
        if decoded.mode() == ExecutionMode::A64 {
            return false;
        }
        let Semantics::Floating(value) = decoded.semantics() else {
            return false;
        };
        let Operation::Round(round) = value.operation else {
            return false;
        };
        let scalar = matches!(value.view, View::A32Scalar);
        // Vector VRINTA always calls the math helper. Other fixed-mode vector rounding, and
        // rounding toward zero, use ROUND or its emulation without SSE4.1.
        let fixed_round = !matches!(round.mode, Mode::Guest)
            && (!scalar && !matches!(round.mode, Mode::Away) || matches!(round.mode, Mode::Zero));
        let emulated_round = fixed_round && !self.simd_features.sse41;
        let native_round = if !scalar || matches!(round.mode, Mode::Zero) {
            self.simd_features.sse41
        } else {
            decoded.options().sse41
        };
        let math = matches!(round.mode, Mode::Guest)
            || !native_round
            || !scalar && matches!(round.mode, Mode::Away);
        if !math {
            let input = self.floating_a32_input(value, value.rn, false);
            let result = self.floating_round(input, value.double(), scalar, round.mode);
            self.floating_a32_write(value, result, false);
            return true;
        }
        let input = self.floating_a32_input(value, value.rn, true);
        let bytes = if value.double() { 8 } else { 4 };
        let count = match value.view {
            View::A32Scalar => 1,
            View::A32Vector { quad } => (if quad { 16 } else { 8 }) / bytes,
            View::A64 { .. } => unreachable!(),
        };
        // The math helper fallback extracts each lane before its ABI call.
        // Snapshot input once so destination/source aliases cannot change it.
        for lane in 0..count {
            let element = if lane == 0 {
                input
            } else {
                self.packed_unary(P::Psrldq, input, lane * bytes)
            };
            let result = if emulated_round {
                self.floating_emulated_round_call(element, value.double(), round.mode)
            } else {
                self.floating_math_call(element, value.double(), 0, true, round.mode)
            };
            let register = if scalar {
                value.rd
            } else {
                value.rd * (8 / bytes) + lane
            };
            self.floating_a32_write_scalar(register, value.double(), result);
        }
        true
    }
}
