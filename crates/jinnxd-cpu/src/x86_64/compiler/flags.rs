//! A64 NZCV uses LAHF in AH and SETO in AL when packed context mode is enabled.
use super::{
    super::NativeAssembler,
    encoding::{self, Arithmetic, Condition, Extension, Size},
    ir::{Binary, Ir, Node, Operation},
};
use crate::a64::{A64State, Nzcv, Width};
use crate::x86_64::compiler::encoding::{R11, RAX};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};
use regalloc2::{Operand, PReg, PRegSet, RegClass, VReg};

pub(super) const OFFSET: i32 =
    crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, packed_nzcv));
pub(super) const fn pack(nibble: u8) -> u32 {
    ((nibble as u32 & 12) << 12) | ((nibble as u32 & 2) << 7) | (nibble as u32 & 1)
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Packed {
    /// Flag-setting arithmetic; an immediate replaces the right operand.
    Alu {
        operation: Binary,
        width: Width,
        carry: bool,
        capture: bool,
        immediate: Option<i32>,
    },
    Condition(u8),
    /// The lazy compare; an immediate replaces the right operand.
    Compare {
        operation: Binary,
        width: Width,
        condition: u8,
        immediate: Option<i32>,
    },
    Fp {
        double: bool,
        condition: Option<u8>,
        fallback: u8,
        predicated: bool,
    },
    /// A32 FPSCR NZCV as four canonical bool bytes; requires only SSE2.
    FpCanonical {
        double: bool,
    },
    Store,
}

impl Ir {
    pub fn packed_alu(
        &mut self,
        operation: Binary,
        width: Width,
        left: VReg,
        right: VReg,
        carry: Option<VReg>,
    ) -> (VReg, VReg) {
        let result = self.value();
        let flags = self.value();
        let mut operands = vec![Operand::reg_use(left), Operand::reg_use(right)];
        if let Some(carry) = carry {
            operands.push(Operand::reg_use(carry));
        }
        operands.push(Operand::reg_reuse_def(result, 0));
        operands.push(Operand::reg_fixed_def(flags, PReg::new(0, RegClass::Int)));
        self.nodes.push(Node {
            operation: Operation::PackedFlags(Packed::Alu {
                operation,
                width,
                carry: carry.is_some(),
                capture: true,
                immediate: None,
            }),
            operands,
            clobbers: PRegSet::empty(),
        });
        (result, flags)
    }
    pub fn packed_condition(&mut self, condition: u8, flags: VReg) -> VReg {
        let result = self.value();
        self.nodes.push(Node {
            operation: Operation::PackedFlags(Packed::Condition(condition)),
            operands: vec![
                Operand::reg_fixed_use(flags, PReg::new(0, RegClass::Int)),
                Operand::reg_def(result),
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub fn flag_compare(
        &mut self,
        operation: Binary,
        width: Width,
        condition: u8,
        left: VReg,
        right: VReg,
    ) -> VReg {
        let result = self.value();
        self.nodes.push(Node {
            operation: Operation::PackedFlags(Packed::Compare {
                operation,
                width,
                condition,
                immediate: None,
            }),
            operands: vec![
                Operand::reg_use(left),
                Operand::reg_use(right),
                Operand::reg_def(result),
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }
}

pub(super) fn emit(asm: &mut NativeAssembler, operation: Packed, regs: &[u8]) {
    match operation {
        Packed::FpCanonical { double } => {
            let n = regs[0];
            let m = regs[1];
            let done = asm.new_dynamic_label();
            encoding::compare_scalar(asm, double, n, m);
            // Unordered: N=Z=0, C=V=1. Ordered: C=!CF, Z=ZF, N=!C.
            // Capture C/Z before shifting; BT restores C for the final SETNC.
            dynasm!(asm; .arch x64; mov eax, 0x01010000; jp =>done
                ; setae ah; sete al; movzx eax, ax; shl eax, 8
                ; bt eax, 16; setnc al; =>done);
        }
        Packed::Fp {
            double,
            condition,
            fallback,
            predicated,
        } => {
            let n = regs[0];
            let m = regs[1];
            let done = asm.new_dynamic_label();
            let fallback = if let Some(condition) = condition {
                u32::from(crate::a64::condition_holds(
                    condition,
                    Nzcv::from_bits(u32::from(fallback) << 28),
                ))
            } else {
                pack(fallback)
            };
            if predicated {
                let first = regs[2];
                encoding::test(asm, Size::Dword, first, first);
                dynasm!(asm; .arch x64; mov eax, fallback as i32; jz =>done);
            }
            let (n, m) = condition.map_or((n, m), |condition| floating_operands(condition, n, m));
            encoding::compare_scalar(asm, double, n, m);
            if let Some(condition) = condition {
                match floating_predicate(condition) {
                    FloatingPredicate::OrderedEqual => {
                        dynasm!(asm; .arch x64; sete al; setnp ah; and al, ah);
                    }
                    FloatingPredicate::UnorderedNotEqual => {
                        dynasm!(asm; .arch x64; setne al; setp ah; or al, ah);
                    }
                    FloatingPredicate::Host(condition) => encoding::set(asm, condition, RAX),
                    FloatingPredicate::Unordered => dynasm!(asm; .arch x64; setp al),
                    FloatingPredicate::Ordered => dynasm!(asm; .arch x64; setnp al),
                    FloatingPredicate::Always => dynasm!(asm; .arch x64; mov al, 1),
                }
                dynasm!(asm; .arch x64; movzx eax, al);
            } else {
                pack_floating_flags(asm);
            }
            dynasm!(asm; .arch x64; =>done);
        }
        Packed::Store => {
            let base = regs[0];
            let value = regs[1];
            encoding::store(asm, Size::Dword, base, OFFSET, value);
        }
        Packed::Alu {
            operation,
            width,
            carry,
            capture,
            immediate: Some(immediate),
        } => {
            debug_assert!(!carry);
            let dest = regs[regs.len() - 1 - usize::from(capture)];
            encoding::arithmetic_immediate(
                asm,
                operation.into(),
                width == Width::X64,
                dest,
                immediate,
            );
            if capture {
                if operation == Binary::Subtract {
                    dynasm!(asm; .arch x64; cmc);
                }
                dynasm!(asm; .arch x64; lahf; seto al);
            }
        }
        Packed::Alu {
            operation,
            width,
            carry,
            capture,
            immediate: None,
        } => {
            let right = regs[1];
            let dest = regs[regs.len() - 1 - usize::from(capture)];
            if carry {
                let input = regs[2];
                encoding::bit_test(asm, false, input, 8);
            }
            if carry && operation == Binary::Subtract {
                dynasm!(asm; .arch x64; cmc);
            }
            let arithmetic = match (operation, carry) {
                (Binary::Add, false) => Arithmetic::Add,
                (Binary::Subtract, false) => Arithmetic::Subtract,
                (Binary::And, false) => Arithmetic::And,
                (Binary::Add, true) => Arithmetic::AddWithCarry,
                (Binary::Subtract, true) => Arithmetic::SubtractWithBorrow,
                _ => unreachable!("A64 flag arithmetic"),
            };
            encoding::arithmetic(asm, arithmetic, width == Width::X64, dest, right);
            if capture {
                if operation == Binary::Subtract {
                    dynasm!(asm; .arch x64; cmc);
                }
                dynasm!(asm; .arch x64; lahf; seto al);
            }
        }
        Packed::Condition(condition) => {
            if condition == 6 || condition == 7 || condition >= 10 {
                dynasm!(asm; .arch x64; cmp al, -127);
            }
            if condition != 6 && condition != 7 {
                dynasm!(asm; .arch x64; sahf);
            }
            if condition == 8 || condition == 9 {
                dynasm!(asm; .arch x64; cmc);
            }
            set_condition(asm, condition, regs[1], true);
        }
        Packed::Compare {
            operation,
            width,
            condition,
            immediate,
        } => {
            compare(asm, operation, width, regs[0], regs[1], immediate);
            set_condition(asm, condition, regs[regs.len() - 1], false);
        }
    }
}

/// The x86 condition of A64 `condition` after a fresh CMP, which has x86
/// borrow polarity; `None` for AL and NV. The table serves both boolean
/// materialization and compare/select.
fn host_condition(condition: u8) -> Option<Condition> {
    Some(match condition {
        0 => Condition::Equal,
        1 => Condition::NotEqual,
        2 => Condition::AboveOrEqual,
        3 => Condition::Below,
        4 => Condition::Sign,
        5 => Condition::NotSign,
        6 => Condition::Overflow,
        7 => Condition::NotOverflow,
        8 => Condition::Above,
        9 => Condition::BelowOrEqual,
        10 => Condition::GreaterOrEqual,
        11 => Condition::Less,
        12 => Condition::Greater,
        13 => Condition::LessOrEqual,
        _ => return None,
    })
}

/// Materializes A64 `condition` as 0 or 1 in `dest`. Packed carry has ARM
/// polarity.
pub(super) fn set_condition(asm: &mut NativeAssembler, condition: u8, dest: u8, packed: bool) {
    let condition = if packed && matches!(condition, 2 | 3) {
        condition ^ 1
    } else {
        condition
    };
    match host_condition(condition) {
        Some(condition) => {
            encoding::set(asm, condition, dest);
            encoding::zero_extend(asm, Extension::Byte, dest, dest);
        }
        None => encoding::move_immediate32(asm, dest, 1),
    }
}

pub(super) fn select_condition(asm: &mut NativeAssembler, condition: u8, dest: u8, taken: u8) {
    let condition = host_condition(condition).expect("fused integer predicate");
    encoding::conditional_move(asm, condition, true, dest, taken);
}

pub(super) fn compare(
    asm: &mut NativeAssembler,
    operation: Binary,
    width: Width,
    left: u8,
    right: u8,
    immediate: Option<i32>,
) {
    match (operation, width, immediate) {
        (Binary::Subtract, _, Some(value)) => encoding::arithmetic_immediate(
            asm,
            Arithmetic::Compare,
            width == Width::X64,
            left,
            value,
        ),
        (Binary::Subtract, _, None) => {
            encoding::arithmetic(asm, Arithmetic::Compare, width == Width::X64, left, right)
        }
        (Binary::And, _, None) => encoding::test(asm, width.into(), left, right),
        _ => unreachable!("integer comparison"),
    }
}

pub(super) fn memory_condition(asm: &mut NativeAssembler, condition: u8) {
    encoding::load(asm, Size::Dword, RAX, R11, OFFSET);
    emit(asm, Packed::Condition(condition), &[0, 8]);
}
pub(super) fn pack_nibble_eax(asm: &mut NativeAssembler) {
    dynasm!(asm; .arch x64; mov ecx, eax; and ecx, 12; shl ecx, 12
        ; mov edx, eax; and edx, 2; shl edx, 7; or ecx, edx; and eax, 1; or eax, ecx);
}

pub(super) fn discard_capture(
    operation: &mut Operation,
    operands: &mut Vec<Operand>,
    live: impl Fn(VReg) -> bool,
) {
    if let Operation::PackedFlags(Packed::Alu { capture, .. }) = operation
        && *capture
        && !live(operands.last().unwrap().vreg())
    {
        *capture = false;
        operands.pop();
    }
}

pub(super) fn inline(asm: &mut NativeAssembler, instruction: crate::a64::Instruction, pc: u64) {
    if enabled()
        && let crate::a64::Instruction::Branch(crate::a64::Branch::Conditional {
            offset,
            condition,
        }) = instruction
    {
        memory_condition(asm, condition);
        let taken = pc.wrapping_add_signed(offset) as i64;
        let next = pc.wrapping_add(4) as i64;
        dynasm!(asm; .arch x64; mov rax, QWORD next; mov r10, QWORD taken; test r8b, r8b; cmovne rax, r10);
    } else {
        super::super::emit_instruction(asm, instruction, pc);
    }
}

thread_local! { static PACKED_CONTEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub(super) struct ContextScope(bool);
impl ContextScope {
    pub fn new(enabled: bool) -> Self {
        Self(PACKED_CONTEXT.with(|value| value.replace(enabled && self::enabled())))
    }
}
impl Drop for ContextScope {
    fn drop(&mut self) {
        PACKED_CONTEXT.with(|value| value.set(self.0));
    }
}
pub(super) fn context_enabled() -> bool {
    PACKED_CONTEXT.with(|value| value.get())
}
pub(super) fn context_offset() -> i32 {
    if context_enabled() {
        OFFSET
    } else {
        crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, nzcv))
    }
}
pub(super) fn context_condition(asm: &mut NativeAssembler, condition: u8) {
    if context_enabled() {
        memory_condition(asm, condition);
    } else {
        super::super::control_flow::emit_condition(asm, condition);
    }
}

pub(super) fn lazy_fp(decoded: crate::guest::DecodedInstruction) -> bool {
    use crate::guest::{
        Semantics,
        floating::{Operation, View},
    };
    enabled()
        && matches!(decoded.semantics(), Semantics::Floating(value) if matches!(value.view, View::A64 { .. })
        && matches!(value.operation,Operation::Flags(signaling) if !signaling || decoded.options().avx) && decoded.options().fast_fp)
}

impl Ir {
    pub fn fp_canonical_flags(&mut self, n: VReg, m: VReg, double: bool) -> VReg {
        let result = self.value();
        self.nodes.push(Node {
            operation: Operation::PackedFlags(Packed::FpCanonical { double }),
            operands: vec![
                Operand::reg_use(n),
                Operand::reg_use(m),
                Operand::reg_fixed_def(result, PReg::new(0, RegClass::Int)),
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }

    pub fn fp_flags(
        &mut self,
        n: VReg,
        m: VReg,
        first: Option<VReg>,
        double: bool,
        condition: Option<u8>,
        fallback: u8,
    ) -> VReg {
        let result = self.value();
        let mut operands = vec![Operand::reg_use(n), Operand::reg_use(m)];
        if let Some(first) = first {
            operands.push(Operand::reg_use(first));
        }
        operands.push(Operand::reg_fixed_def(result, PReg::new(0, RegClass::Int)));
        self.nodes.push(Node {
            operation: Operation::PackedFlags(Packed::Fp {
                double,
                condition,
                fallback,
                predicated: first.is_some(),
            }),
            operands,
            clobbers: PRegSet::empty(),
        });
        result
    }
}

fn jump_condition(
    asm: &mut NativeAssembler,
    condition: Option<Condition>,
    target: dynasmrt::DynamicLabel,
) {
    match condition {
        Some(Condition::Equal) => dynasm!(asm; .arch x64; je =>target),
        Some(Condition::NotEqual) => dynasm!(asm; .arch x64; jne =>target),
        Some(Condition::AboveOrEqual) => dynasm!(asm; .arch x64; jae =>target),
        Some(Condition::Below) => dynasm!(asm; .arch x64; jb =>target),
        Some(Condition::Sign) => dynasm!(asm; .arch x64; js =>target),
        Some(Condition::NotSign) => dynasm!(asm; .arch x64; jns =>target),
        Some(Condition::Overflow) => dynasm!(asm; .arch x64; jo =>target),
        Some(Condition::NotOverflow) => dynasm!(asm; .arch x64; jno =>target),
        Some(Condition::Above) => dynasm!(asm; .arch x64; ja =>target),
        Some(Condition::BelowOrEqual) => dynasm!(asm; .arch x64; jbe =>target),
        Some(Condition::GreaterOrEqual) => dynasm!(asm; .arch x64; jge =>target),
        Some(Condition::Less) => dynasm!(asm; .arch x64; jl =>target),
        Some(Condition::Greater) => dynasm!(asm; .arch x64; jg =>target),
        Some(Condition::LessOrEqual) => dynasm!(asm; .arch x64; jle =>target),
        None => dynasm!(asm; .arch x64; jmp =>target),
    }
}

enum FloatingPredicate {
    OrderedEqual,
    UnorderedNotEqual,
    Host(Condition),
    Unordered,
    Ordered,
    Always,
}

fn floating_predicate(condition: u8) -> FloatingPredicate {
    match condition {
        0 => FloatingPredicate::OrderedEqual,
        1 => FloatingPredicate::UnorderedNotEqual,
        2 | 5 | 13 => FloatingPredicate::Host(Condition::BelowOrEqual),
        3 | 4 | 12 => FloatingPredicate::Host(Condition::Above),
        6 => FloatingPredicate::Unordered,
        7 => FloatingPredicate::Ordered,
        8 | 11 => FloatingPredicate::Host(Condition::Below),
        9 | 10 => FloatingPredicate::Host(Condition::AboveOrEqual),
        _ => FloatingPredicate::Always,
    }
}

fn floating_operands(condition: u8, n: u8, m: u8) -> (u8, u8) {
    if matches!(condition, 2..=5 | 8 | 9) {
        (m, n)
    } else {
        (n, m)
    }
}

pub(super) fn pack_floating_flags(asm: &mut NativeAssembler) {
    let unordered = asm.new_dynamic_label();
    dynasm!(asm; .arch x64; mov eax, 0x101; jp =>unordered; lahf; setb al
        ; imul eax, eax, 0x8001; xor eax, 0x100; and eax, 0xc100; =>unordered);
}

pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        // LAHF/SAHF in long mode: CPUID leaf 0x80000001, ECX bit 0.
        unsafe {
            std::arch::x86_64::__cpuid(0x80000000).eax >= 0x80000001
                && std::arch::x86_64::__cpuid(0x80000001).ecx & 1 != 0
        }
    });
    *ENABLED
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Comparison {
    Integer {
        operation: Binary,
        width: Width,
        condition: u8,
        /// Replaces the right operand register.
        immediate: Option<i32>,
    },
    Floating {
        double: bool,
        condition: u8,
    },
}
#[derive(Clone, Copy, Debug)]
pub(super) struct BranchComparison {
    pub comparison: Comparison,
    pub fallback: Option<bool>,
}
impl BranchComparison {
    pub fn inputs(self) -> usize {
        let operands = match self.comparison {
            Comparison::Integer {
                immediate: Some(_), ..
            } => 1,
            _ => 2,
        };
        operands + usize::from(self.fallback.is_some())
    }
}
pub(super) fn branch(
    asm: &mut NativeAssembler,
    comparison: BranchComparison,
    registers: &[u8],
    taken: dynasmrt::DynamicLabel,
    other: dynasmrt::DynamicLabel,
) {
    let start = usize::from(comparison.fallback.is_some());
    if let Some(fallback) = comparison.fallback {
        let first = registers[0];
        encoding::test(asm, Size::Dword, first, first);
        if fallback {
            dynasm!(asm; .arch x64; jz =>taken);
        } else {
            dynasm!(asm; .arch x64; jz =>other);
        }
    }
    let n = registers[start];
    match comparison.comparison {
        Comparison::Integer {
            operation,
            width,
            condition,
            immediate,
        } => {
            let m = if immediate.is_some() {
                0
            } else {
                registers[start + 1]
            };
            compare(asm, operation, width, n, m, immediate);
            jump_condition(asm, host_condition(condition), taken);
        }
        Comparison::Floating { double, condition } => {
            let m = registers[start + 1];
            let (n, m) = floating_operands(condition, n, m);
            encoding::compare_scalar(asm, double, n, m);
            match floating_predicate(condition) {
                FloatingPredicate::OrderedEqual => dynasm!(asm; .arch x64; jp =>other; je =>taken),
                FloatingPredicate::UnorderedNotEqual => {
                    dynasm!(asm; .arch x64; jp =>taken; jne =>taken)
                }
                FloatingPredicate::Host(condition) => jump_condition(asm, Some(condition), taken),
                FloatingPredicate::Unordered => dynasm!(asm; .arch x64; jp =>taken),
                FloatingPredicate::Ordered => dynasm!(asm; .arch x64; jnp =>taken),
                FloatingPredicate::Always => dynasm!(asm; .arch x64; jmp =>taken),
            }
        }
    }
}
