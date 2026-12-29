use super::{
    lanes::{classify_nans, count, extract, inputs, insert},
    scalar, store,
};
use crate::{
    guest::floating::{Floating, View},
    x86_64::NativeAssembler,
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rx};

fn add(asm: &mut NativeAssembler, value: Floating) {
    let vector_a64 = matches!(value.view, View::A64 { scalar: false, .. });
    if vector_a64 {
        dynasm!(asm; .arch x64; movq rax, xmm0; movq r10, xmm1);
        if !value.double() {
            dynasm!(asm; .arch x64; mov eax, eax; mov r10d, r10d);
        }
        classify_nans(asm, value.double());
        let nan_a = asm.new_dynamic_label();
        let nan_b = asm.new_dynamic_label();
        let done = asm.new_dynamic_label();
        let quiet = if value.double() { 51 } else { 22 };
        dynasm!(asm; .arch x64; test r8d, 2; jnz =>nan_a; test r9d, 2; jnz =>nan_b
            ; test r8d, 1; jnz =>nan_a; test r9d, 1; jnz =>nan_b);
        if value.double() {
            dynasm!(asm; .arch x64; addsd xmm0, xmm1);
        } else {
            dynasm!(asm; .arch x64; addss xmm0, xmm1);
        }
        dynasm!(asm; .arch x64; jmp =>done; =>nan_b; mov rax, r10
            ; =>nan_a; bts rax, BYTE quiet; movq xmm0, rax; =>done);
    } else if value.double() {
        dynasm!(asm; .arch x64; addsd xmm0, xmm1);
    } else {
        dynasm!(asm; .arch x64; addss xmm0, xmm1);
    }
}

pub(super) fn emit(asm: &mut NativeAssembler, value: Floating) {
    inputs(asm, value);
    dynasm!(asm; .arch x64; pxor xmm2, xmm2);
    if scalar(value) {
        extract(asm, value.double(), Rx::XMM4, 0, Rx::XMM0);
        extract(asm, value.double(), Rx::XMM4, 1, Rx::XMM1);
        add(asm, value);
        insert(asm, value.double(), 0);
    } else {
        let pairs = count(value) / 2;
        for (source, base) in [(Rx::XMM4, 0), (Rx::XMM5, pairs)] {
            for pair in 0..pairs {
                extract(asm, value.double(), source, pair * 2, Rx::XMM0);
                extract(asm, value.double(), source, pair * 2 + 1, Rx::XMM1);
                add(asm, value);
                insert(asm, value.double(), pair + base);
            }
        }
    }
    dynasm!(asm; .arch x64; movdqa xmm0, xmm2);
    store(asm, value);
}
