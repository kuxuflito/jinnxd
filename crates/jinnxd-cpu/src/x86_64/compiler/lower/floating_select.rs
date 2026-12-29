//! Packed NaN selection and min/max sequences.
use super::{
    super::{
        ir::{Node, Operation},
        packed::Packed as P,
    },
    Builder,
};
use regalloc2::{Operand, PReg, PRegSet, RegClass, VReg};
impl Builder {
    pub(super) fn floating_blend(&mut self, mask: VReg, yes: VReg, no: VReg) -> VReg {
        let result = self.ir.vector_value();
        let vex = self.simd_features.avx;
        self.ir.nodes.push(Node {
            operation: Operation::VectorBlend { vex },
            operands: vec![
                Operand::reg_use(no),
                Operand::reg_use(yes),
                if vex {
                    Operand::reg_use(mask)
                } else {
                    Operand::reg_fixed_use(mask, PReg::new(0, RegClass::Float))
                },
                if vex {
                    Operand::reg_def(result)
                } else {
                    Operand::reg_reuse_def(result, 0)
                },
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }
    fn floating_nan_masks(
        &mut self,
        n: VReg,
        double: bool,
        quiet_bit: VReg,
        want_quiet: bool,
        want_signal: bool,
    ) -> (Option<VReg>, Option<VReg>) {
        let cmp = if double { P::Cmppd } else { P::Cmpps };
        let nan = self.packed_immediate(cmp, n, n, 3);
        let bits = self.packed(P::Pand, n, quiet_bit);
        let quiet = self.packed_immediate(cmp, bits, quiet_bit, 0);
        (
            want_quiet.then(|| self.packed(P::Pand, quiet, nan)),
            want_signal.then(|| self.packed(P::Pandn, quiet, nan)),
        )
    }
    pub(super) fn floating_number_operands(
        &mut self,
        n: VReg,
        m: VReg,
        double: bool,
        maximum: bool,
    ) -> (VReg, VReg) {
        let bytes = if double { 8 } else { 4 };
        let quiet_bit = self.splat(1 << if double { 51 } else { 22 }, bytes);
        let (nq, _) = self.floating_nan_masks(n, double, quiet_bit, true, false);
        let nq = nq.unwrap();
        let (mq, _) = self.floating_nan_masks(m, double, quiet_bit, true, false);
        let mq = mq.unwrap();
        let nmask = self.packed(P::Pandn, mq, nq);
        let mmask = self.packed(P::Pandn, nq, mq);
        let infinity = (if double {
            0x7ff0000000000000
        } else {
            0x7f800000
        }) | if maximum {
            1 << if double { 63 } else { 31 }
        } else {
            0
        };
        let infinity = self.splat(infinity, bytes);
        let n = self.floating_blend(nmask, infinity, n);
        let m = self.floating_blend(mmask, infinity, m);
        (n, m)
    }
    pub(super) fn floating_minmax(
        &mut self,
        mut n: VReg,
        mut m: VReg,
        double: bool,
        number: bool,
        maximum: bool,
    ) -> VReg {
        let bytes = if double { 8 } else { 4 };
        if number {
            (n, m) = self.floating_number_operands(n, m, double, maximum);
        }
        let kind = match (maximum, double) {
            (false, false) => P::Minps,
            (false, true) => P::Minpd,
            (true, false) => P::Maxps,
            (true, true) => P::Maxpd,
        };
        let raw = self.packed(kind, n, m);
        let sign = self.splat(1 << if double { 63 } else { 31 }, bytes);
        let magnitude = self.packed(P::Pandn, sign, raw);
        let signs = self.packed(if maximum { P::Pand } else { P::Por }, n, m);
        let signs = self.packed(P::Pand, sign, signs);
        let finite = self.packed(P::Por, magnitude, signs);
        self.floating_process_nan(n, m, double, finite)
    }
    pub(super) fn floating_process_nan(
        &mut self,
        n: VReg,
        m: VReg,
        double: bool,
        finite: VReg,
    ) -> VReg {
        let bytes = if double { 8 } else { 4 };
        let quiet_bit = self.splat(1 << if double { 51 } else { 22 }, bytes);
        let (nq, ns) = self.floating_nan_masks(n, double, quiet_bit, true, true);
        let (nq, ns) = (nq.unwrap(), ns.unwrap());
        let (_, ms) = self.floating_nan_masks(m, double, quiet_bit, false, true);
        let ms = ms.unwrap();
        let selectn = self.packed(P::Pandn, ms, nq);
        let selectn = self.packed(P::Por, selectn, ns);
        let nan = self.floating_blend(selectn, n, m);
        let nan = self.packed(P::Por, nan, quiet_bit);
        let ordered = self.packed_immediate(if double { P::Cmppd } else { P::Cmpps }, n, m, 7);
        self.floating_blend(ordered, finite, nan)
    }
}
