use super::{
    lanes::{count, extract, inputs, insert},
    scalar, store,
};
use crate::{
    guest::floating::{Floating, LaneOperation, minmax::MinMax},
    x86_64::NativeAssembler,
};
use dynasmrt::{dynasm, x64::Rx};

// Each native operation uses volatile GPRs and XMM0/1/3. XMM2 retains the
// assembled result; XMM4/5 retain source snapshots across aliased destinations.
fn operation(asm: &mut NativeAssembler, double: bool, operation: MinMax) {
    // The shared guard admits only finite normal inputs; ARM-specific operand
    // classification and signed-zero selection belong to the exceptional helper.
    match (double, operation.maximum) {
        (false, false) => dynasm!(asm; .arch x64; minss xmm0, xmm1),
        (false, true) => dynasm!(asm; .arch x64; maxss xmm0, xmm1),
        (true, false) => dynasm!(asm; .arch x64; minsd xmm0, xmm1),
        (true, true) => dynasm!(asm; .arch x64; maxsd xmm0, xmm1),
    }
}

pub(super) fn emit(asm: &mut NativeAssembler, value: Floating, op: MinMax) {
    inputs(asm, value);
    dynasm!(asm; .arch x64; pxor xmm2, xmm2);
    match value.lanes {
        LaneOperation::Parallel => {
            for lane in 0..count(value) {
                extract(asm, value.double(), Rx::XMM4, lane, Rx::XMM0);
                extract(asm, value.double(), Rx::XMM5, lane, Rx::XMM1);
                operation(asm, value.double(), op);
                insert(asm, value.double(), lane);
            }
        }
        LaneOperation::Pair if scalar(value) => {
            extract(asm, value.double(), Rx::XMM4, 0, Rx::XMM0);
            extract(asm, value.double(), Rx::XMM4, 1, Rx::XMM1);
            operation(asm, value.double(), op);
            insert(asm, value.double(), 0);
        }
        LaneOperation::Pair => {
            let pairs = count(value) / 2;
            for (source, base) in [(Rx::XMM4, 0), (Rx::XMM5, pairs)] {
                for pair in 0..pairs {
                    extract(asm, value.double(), source, pair * 2, Rx::XMM0);
                    extract(asm, value.double(), source, pair * 2 + 1, Rx::XMM1);
                    operation(asm, value.double(), op);
                    insert(asm, value.double(), pair + base);
                }
            }
        }
        LaneOperation::Across => {
            extract(asm, false, Rx::XMM4, 0, Rx::XMM0);
            extract(asm, false, Rx::XMM4, 1, Rx::XMM1);
            operation(asm, false, op);
            dynasm!(asm; .arch x64; movdqa xmm2, xmm0);
            extract(asm, false, Rx::XMM4, 2, Rx::XMM0);
            extract(asm, false, Rx::XMM4, 3, Rx::XMM1);
            operation(asm, false, op);
            dynasm!(asm; .arch x64; movdqa xmm1, xmm0; movdqa xmm0, xmm2);
            operation(asm, false, op);
            dynasm!(asm; .arch x64; pxor xmm2, xmm2);
            insert(asm, false, 0);
        }
    }
    dynasm!(asm; .arch x64; movdqa xmm0, xmm2);
    store(asm, value);
}
