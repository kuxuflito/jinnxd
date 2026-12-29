//! Scalar width conversions preserve the other A32 physical register lanes.
use super::{super::packed::Packed as P, Builder};
use crate::guest::{
    DecodedInstruction, ExecutionMode, Semantics,
    floating::{convert::View, format::Format},
};

impl Builder {
    pub(super) fn floating_a32_width(&mut self, decoded: DecodedInstruction) -> bool {
        if decoded.mode() == ExecutionMode::A64 {
            return false;
        }
        let Semantics::FloatConvert(value) = decoded.semantics() else {
            return false;
        };
        let View::A32 { top } = value.view else {
            return false;
        };
        if (value.source == Format::Half || value.destination == Format::Half)
            && !decoded.options().f16c
        {
            // Without F16C, half-precision conversions call the software FP helper, which
            // publishes the context.
            return false;
        }
        let mut input = self.floating_a32_scalar(value.rn, value.source == Format::Double);
        if value.source == Format::Half {
            let bits = self.vector_get(input, 2, u8::from(top));
            let zero = self.vector_zero();
            input = self.vector_put(zero, bits, 2, 0);
        }
        let zero = self.vector_zero();
        let result = match (value.source, value.destination) {
            (Format::Single, Format::Double) => self.packed(P::Cvtss2sd, zero, input),
            (Format::Double, Format::Single) => self.packed(P::Cvtsd2ss, zero, input),
            (Format::Single, Format::Half) => self.packed_unary(P::Vcvtps2ph, input, 8),
            (Format::Double, Format::Half) => {
                let single = self.packed(P::Cvtsd2ss, zero, input);
                self.packed_unary(P::Vcvtps2ph, single, 8)
            }
            (Format::Half, Format::Single) => self.packed_unary(P::Vcvtph2ps, input, 0),
            (Format::Half, Format::Double) => {
                let single = self.packed_unary(P::Vcvtph2ps, input, 0);
                self.packed(P::Cvtss2sd, zero, single)
            }
            _ => unreachable!(),
        };
        if value.destination == Format::Half {
            let bits = self.vector_get(result, 2, 0);
            let old = self.read_vector(value.rd / 4);
            let result = self.vector_put(old, bits, 2, (value.rd % 4) * 2 + u8::from(top));
            self.write_vector(value.rd / 4, result);
        } else {
            self.floating_a32_write_scalar(value.rd, value.destination == Format::Double, result);
        }
        true
    }
}
