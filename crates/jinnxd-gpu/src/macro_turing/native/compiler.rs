use super::{Action, Header};
use crate::{
    macro_engine::{MacroArgument, MacroError},
    macro_native::{Abi, FRAME, Image, Save},
    macro_turing::{
        Group, INCREMENT_FIELD, METHOD_FIELD, METHOD_SPACE, Machine, NO_METHOD, Operation,
        Register,
        decode::{self, OutputValue},
        immediate32,
        memory::{DATA_OFFSET, DATA_RAM_WORDS, LOADABLE_OFFSET},
    },
};
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, VecAssembler, dynasm, x64::X64Relocation};
use reachable::{Edge, Layout, Taken, Variant};
use std::{collections::BTreeMap, mem::offset_of};
#[path = "reachable.rs"]
mod reachable;

type Assembler = VecAssembler<X64Relocation>;
const HEADER_SAVE: i32 = 32;
const MACHINE_SAVE: i32 = 40;
const REGISTERS: i32 = offset_of!(Machine<'_>, registers) as i32;
const WRITTEN: i32 = offset_of!(Machine<'_>, written) as i32;
const LOADS: i32 = offset_of!(Machine<'_>, loads) as i32;
const RESULTS: i32 = offset_of!(Machine<'_>, results) as i32;
const CARRY: i32 = offset_of!(Machine<'_>, carry) as i32;
const METHOD: i32 = offset_of!(Machine<'_>, method) as i32;
const INCREMENT: i32 = offset_of!(Machine<'_>, increment) as i32;
const MEMORY: i32 = offset_of!(Machine<'_>, memory) as i32;
const FIRST: i32 = offset_of!(Machine<'_>, first) as i32;
const FIRST_PENDING: i32 = offset_of!(Machine<'_>, first_pending) as i32;
const NEXT: i32 = offset_of!(Machine<'_>, next) as i32;
const ARGUMENTS: i32 = offset_of!(Header, arguments) as i32;
const ARGUMENT_COUNT: i32 = offset_of!(Header, argument_count) as i32;
const ARGUMENT_BYTES: i32 = std::mem::size_of::<MacroArgument>() as i32;
const ARGUMENT_VALUE: i32 = offset_of!(MacroArgument, value) as i32;
const OPAQUE: i32 = offset_of!(Header, opaque) as i32;
const REMAINING: i32 = offset_of!(Header, remaining) as i32;
const ENABLED: i32 = offset_of!(Header, enabled) as i32;
const TAKEN: i32 = offset_of!(Header, taken) as i32;
const COUNT: i32 = offset_of!(Header, count) as i32;
const OPERANDS: i32 = offset_of!(Header, operands) as i32;
const REPEAT_ACTIVE: i32 = offset_of!(Header, repeat_active) as i32;
const REPEAT_START: i32 = offset_of!(Header, repeat_start) as i32;
const REPEAT_END: i32 = offset_of!(Header, repeat_end) as i32;
const REPEAT_REMAINING: i32 = offset_of!(Header, repeat_remaining) as i32;

pub(super) struct Compilation {
    pub image: Image,
    pub offsets: Box<[i32]>,
    pub actions: Box<[Action]>,
}

/// A bridge native code calls: its slot in `Header`.
#[derive(Clone, Copy)]
enum Bridge {
    Load,
    Read,
    Write,
    Action,
}
impl Bridge {
    fn slot(self) -> i32 {
        (match self {
            Self::Load => offset_of!(Header, load),
            Self::Read => offset_of!(Header, read),
            Self::Write => offset_of!(Header, write),
            Self::Action => offset_of!(Header, action),
        }) as i32
    }
}

struct Emitter {
    asm: Assembler,
    abi: Abi,
    actions: Vec<Action>,
    /// The entry of each compiled group variant.
    blocks: BTreeMap<(usize, Variant), DynamicLabel>,
    /// The common epilogue; a stopped bridge and a finished macro return
    /// through it.
    ret: DynamicLabel,
    /// Fails with `GroupLimit`: the invocation ran its last group.
    limit: DynamicLabel,
    /// Reaches a group past the instruction RAM: fails with `GroupLimit`
    /// when no group is left to run, as the check at the start of each
    /// group does, and with `InvalidCodeAddress` otherwise.
    past_end: DynamicLabel,
}
impl Emitter {
    /// Calls `bridge` with the frame and the argument registers the caller
    /// set, the first argument after the frame in `eax` and the second in
    /// `ecx`.
    fn call(&mut self, bridge: Bridge, arguments: usize) {
        match self.abi {
            Abi::SystemV => {
                if arguments >= 2 {
                    dynasm!(self.asm; mov edx, ecx);
                }
                if arguments >= 1 {
                    dynasm!(self.asm; mov esi, eax);
                }
                dynasm!(self.asm; mov rdi, [r12 + OPAQUE]);
            }
            Abi::Windows => {
                if arguments >= 2 {
                    dynasm!(self.asm; mov r8d, ecx);
                }
                if arguments >= 1 {
                    dynasm!(self.asm; mov edx, eax);
                }
                dynasm!(self.asm; mov rcx, [r12 + OPAQUE]);
            }
        }
        dynasm!(self.asm; call QWORD [r12 + bridge.slot()]);
    }
    /// Calls a bridge whose result word holds a value or `STOPPED`, and
    /// returns when it stopped; the value is left in `eax`.
    fn call_value(&mut self, bridge: Bridge, arguments: usize) {
        self.call(bridge, arguments);
        dynasm!(self.asm; mov rdx, rax; shr rdx, 32; jnz =>self.ret);
    }
    /// Calls a bridge whose result is nonzero when it stopped, and returns
    /// then.
    fn call_status(&mut self, bridge: Bridge, arguments: usize) {
        self.call(bridge, arguments);
        dynasm!(self.asm; test eax, eax; jnz =>self.ret);
    }
    fn action(&mut self, action: Action) {
        let index = self.actions.len() as i32;
        self.actions.push(action);
        dynasm!(self.asm; mov eax, index);
        self.call_status(Bridge::Action, 1);
    }
    fn fault(&mut self, error: MacroError) {
        self.action(Action::Fault(error));
        dynasm!(self.asm; jmp =>self.ret);
    }
    fn source(&mut self, group: &Group, alu: usize, source: Register) {
        match source {
            Register::General(index) => {
                let valid = self.asm.new_dynamic_label();
                let mask = 1i32 << index;
                dynasm!(self.asm; test DWORD [r13 + WRITTEN], mask; jnz =>valid);
                self.fault(MacroError::UnwrittenRegister(index));
                dynasm!(self.asm; =>valid; mov eax, [r13 + REGISTERS + i32::from(index) * 4]);
            }
            Register::Zero => dynasm!(self.asm; xor eax, eax),
            Register::Immediate => {
                let value = group.immediates[alu] as i16 as i32;
                dynasm!(self.asm; mov eax, value);
            }
            Register::ImmediatePair => {
                let value = group.immediates[1 - alu] as i16 as i32;
                dynasm!(self.asm; mov eax, value);
            }
            Register::Immediate32 => dynasm!(self.asm; mov eax, immediate32(group) as i32),
            Register::Load0 => dynasm!(self.asm; mov eax, [r13 + LOADS]),
            Register::Load1 => dynasm!(self.asm; mov eax, [r13 + LOADS + 4]),
        }
    }
    fn condition(&mut self, operation: Operation) {
        match operation {
            Operation::SetLess | Operation::BranchLess => dynasm!(self.asm; setl al),
            Operation::SetLessUnsigned | Operation::BranchLessUnsigned => {
                dynasm!(self.asm; setb al)
            }
            Operation::SetLessEqual | Operation::BranchLessEqual => dynasm!(self.asm; setle al),
            Operation::SetLessEqualUnsigned | Operation::BranchLessEqualUnsigned => {
                dynasm!(self.asm; setbe al)
            }
            _ => dynasm!(self.asm; sete al),
        }
    }
    fn alu(&mut self, group: &Group, index: usize) {
        let alu = group.alus[index];
        if alu.operation == Operation::Extended {
            self.action(Action::Alu(*group, index));
            return;
        }
        let operands = OPERANDS + index as i32 * 8;
        dynasm!(self.asm; mov eax, [r12 + operands]; mov ecx, [r12 + operands + 4]);
        match alu.operation {
            Operation::Add => {
                dynasm!(self.asm; add eax, ecx; setc dl; movzx edx, dl; mov [r13 + CARRY], edx)
            }
            Operation::AddCarry => dynasm!(self.asm; add eax, ecx; add eax, [r13 + CARRY]),
            Operation::Subtract => {
                dynasm!(self.asm; sub eax, ecx; setb dl; movzx edx, dl; mov [r13 + CARRY], edx)
            }
            Operation::SubtractBorrow => dynasm!(self.asm; sub eax, ecx; sub eax, [r13 + CARRY]),
            Operation::Multiply | Operation::MultiplyUnsigned => {
                if alu.operation == Operation::Multiply {
                    dynasm!(self.asm; movsxd rax, eax; movsxd rcx, ecx);
                }
                dynasm!(self.asm; imul rax, rcx; mov rdx, rax; shr rdx, 32; mov [r13 + CARRY], edx);
            }
            Operation::MultiplyHigh => dynasm!(self.asm; mov eax, [r13 + CARRY]),
            Operation::CountLeadingZeros => {
                let valid = self.asm.new_dynamic_label();
                dynasm!(self.asm; test eax, eax; jnz =>valid);
                self.fault(MacroError::LeadingZerosOfZero(group.word));
                dynasm!(self.asm; =>valid; bsr eax, eax; xor eax, 31);
            }
            Operation::ShiftLeft => dynasm!(self.asm; shl eax, cl),
            Operation::ShiftRight => dynasm!(self.asm; shr eax, cl),
            Operation::ShiftRightArithmetic => dynasm!(self.asm; sar eax, cl),
            Operation::And => dynasm!(self.asm; and eax, ecx),
            Operation::Nand => dynasm!(self.asm; and eax, ecx; not eax),
            Operation::Or => dynasm!(self.asm; or eax, ecx),
            Operation::Xor => dynasm!(self.asm; xor eax, ecx),
            Operation::Merge => {
                let immediate = group.immediates[index];
                let destination = (immediate >> 10) as u8;
                let bits = (immediate >> 5) & 31;
                let source = (immediate & 31) as u8;
                let mask = (1u32 << bits) - 1;
                dynasm!(self.asm
                    ; shr ecx, source as i8
                    ; and ecx, mask as i32
                    ; shl ecx, destination as i8
                    ; and eax, !(mask << destination) as i32
                    ; or eax, ecx);
            }
            Operation::SetLess
            | Operation::SetLessUnsigned
            | Operation::SetLessEqual
            | Operation::SetLessEqualUnsigned
            | Operation::SetEqual => {
                dynasm!(self.asm; cmp eax, ecx);
                self.condition(alu.operation);
                dynasm!(self.asm; movzx eax, al; neg eax);
            }
            // The class register at the operands' 16-bit sum, in words.
            Operation::State => {
                dynasm!(self.asm; add eax, ecx; movzx eax, ax; shl eax, 2);
                self.call_value(Bridge::Read, 1);
            }
            Operation::Loop => dynasm!(self.asm
                ; mov DWORD [r12 + TAKEN], 1
                ; mov [r12 + COUNT], eax
                ; xor eax, eax),
            Operation::JumpAndLink => dynasm!(self.asm; mov DWORD [r12 + TAKEN], 1; xor eax, eax),
            Operation::BranchLess
            | Operation::BranchLessUnsigned
            | Operation::BranchLessEqual
            | Operation::BranchLessEqualUnsigned
            | Operation::BranchEqual => {
                let branch = decode::branch(group.immediates[index]);
                let skip = self.asm.new_dynamic_label();
                dynasm!(self.asm; cmp eax, ecx);
                self.condition(alu.operation);
                dynasm!(self.asm
                    ; cmp al, i8::from(branch.expected)
                    ; jne =>skip
                    ; mov DWORD [r12 + TAKEN], 1
                    ; =>skip
                    ; xor eax, eax);
            }
            // The data RAM word at operand 0; a word past it fails in the
            // interpreter's handler.
            Operation::DataRead | Operation::DataWrite => {
                let inside = self.asm.new_dynamic_label();
                dynasm!(self.asm; cmp eax, DATA_RAM_WORDS as i32; jb =>inside);
                self.action(Action::Alu(*group, index));
                dynasm!(self.asm
                    ; jmp =>self.ret
                    ; =>inside
                    ; mov rdx, [r13 + MEMORY]
                    ; mov rdx, [rdx + DATA_OFFSET as i32]);
                if alu.operation == Operation::DataRead {
                    dynasm!(self.asm; mov eax, [rdx + rax * 4]);
                } else {
                    dynasm!(self.asm; mov [rdx + rax * 4], ecx; xor eax, eax);
                }
            }
            Operation::Extended => unreachable!(),
        }
        dynasm!(self.asm; mov [r13 + RESULTS + index as i32 * 4], eax);
        match alu.destination {
            Register::General(register) => dynasm!(self.asm
                ; mov [r13 + REGISTERS + i32::from(register) * 4], eax
                ; or DWORD [r13 + WRITTEN], 1i32 << register),
            Register::Zero => {}
            _ => self.fault(MacroError::InvalidInstruction(group.word)),
        }
    }
    /// Loads an output operand's value into `eax`.
    fn output_value(&mut self, group: &Group, value: OutputValue) {
        match value {
            OutputValue::None => dynasm!(self.asm; xor eax, eax),
            OutputValue::Alu(index) => {
                dynasm!(self.asm; mov eax, [r13 + RESULTS + index as i32 * 4])
            }
            OutputValue::Load(index) => {
                dynasm!(self.asm; mov eax, [r13 + LOADS + index as i32 * 4])
            }
            OutputValue::Immediate(index) => {
                dynasm!(self.asm; mov eax, i32::from(group.immediates[index]))
            }
            OutputValue::ImmediateHigh(index) => {
                dynasm!(self.asm; mov eax, i32::from(group.immediates[index] >> 12))
            }
            OutputValue::Immediate32 => dynasm!(self.asm; mov eax, immediate32(group) as i32),
        }
    }
    /// Output `index` of `group`, as `Machine::output` runs it: the method
    /// operand selects the method and increment, and the emit operand sends
    /// a value to the method, which then advances.
    fn output(&mut self, group: &Group, index: usize) {
        let output = group.outputs[index];
        if output.method != OutputValue::None {
            self.output_value(group, output.method);
            dynasm!(self.asm
                ; mov ecx, eax
                ; and eax, METHOD_FIELD as i32
                ; mov [r13 + METHOD], eax
                ; shr ecx, 12
                ; and ecx, INCREMENT_FIELD as i32
                ; mov [r13 + INCREMENT], ecx);
        } else if output.emit != OutputValue::None {
            let selected = self.asm.new_dynamic_label();
            dynasm!(self.asm; cmp DWORD [r13 + METHOD], NO_METHOD as i32; jne =>selected);
            self.fault(MacroError::NoMethod(group.word));
            dynasm!(self.asm; =>selected);
        }
        if output.emit == OutputValue::None {
            return;
        }
        self.output_value(group, output.emit);
        dynasm!(self.asm; mov ecx, eax; mov eax, [r13 + METHOD]);
        self.call_status(Bridge::Write, 2);
        dynasm!(self.asm
            ; mov eax, [r13 + METHOD]
            ; add eax, [r13 + INCREMENT]
            ; and eax, METHOD_SPACE as i32
            ; mov [r13 + METHOD], eax);
    }
    /// The next parameter into `eax`, as `Machine::load` takes it. With no
    /// FIFOed word loadable, native code takes the CALL_MME_MACRO value or
    /// the next data word; the bridge handles the FIFO and a missing
    /// parameter.
    fn load(&mut self) {
        let bridge = self.asm.new_dynamic_label();
        let arguments = self.asm.new_dynamic_label();
        let done = self.asm.new_dynamic_label();
        dynasm!(self.asm
            ; mov rax, [r13 + MEMORY]
            ; cmp QWORD [rax + LOADABLE_OFFSET as i32], 0
            ; jne =>bridge
            ; cmp DWORD [r13 + FIRST_PENDING], 0
            ; je =>arguments
            ; mov DWORD [r13 + FIRST_PENDING], 0
            ; mov eax, [r13 + FIRST]
            ; jmp =>done
            ; =>arguments
            ; mov rcx, [r13 + NEXT]
            ; cmp rcx, [r12 + ARGUMENT_COUNT]
            ; jae =>bridge
            ; lea rdx, [rcx + 1]
            ; mov [r13 + NEXT], rdx
            ; imul rcx, rcx, ARGUMENT_BYTES
            ; add rcx, [r12 + ARGUMENTS]
            ; mov eax, [rcx + ARGUMENT_VALUE]
            ; jmp =>done
            ; =>bridge);
        self.call_value(Bridge::Load, 0);
        dynasm!(self.asm; =>done);
    }
    fn guarded(&mut self, group: &Group, bit: usize, emit: impl FnOnce(&mut Self)) {
        let mask = 1 << bit;
        if (group.when_zero | group.when_nonzero) & mask == 0 {
            return;
        }
        let skip = self.asm.new_dynamic_label();
        if (group.when_zero & group.when_nonzero) & mask == 0 {
            dynasm!(self.asm; test DWORD [r12 + ENABLED], i32::from(mask); jz =>skip);
        }
        emit(self);
        dynasm!(self.asm; =>skip);
    }
    /// The work of `group`: its loads, predicate, ALUs and outputs.
    fn body(&mut self, group: &Group) {
        for index in 0..2 {
            if group.loads[index] {
                self.load();
                dynasm!(self.asm; mov [r13 + LOADS + index as i32 * 4], eax);
            }
        }
        if group.conditional {
            let zero = self.asm.new_dynamic_label();
            dynasm!(self.asm; mov DWORD [r12 + ENABLED], i32::from(group.when_zero));
            self.source(group, 0, group.predicate);
            dynasm!(self.asm
                ; test eax, eax
                ; jz =>zero
                ; mov DWORD [r12 + ENABLED], i32::from(group.when_nonzero)
                ; =>zero);
        }
        if group.alus[0].operation.is_control_flow() {
            dynasm!(self.asm; mov DWORD [r12 + TAKEN], 0);
        }
        // Both ALUs read their operands before either writes its
        // destination.
        for index in 0..2 {
            self.guarded(group, index, |this| {
                for operand in 0..2 {
                    this.source(group, index, group.alus[index].sources[operand]);
                    let slot = OPERANDS + index as i32 * 8 + operand as i32 * 4;
                    dynasm!(this.asm; mov [r12 + slot], eax);
                }
            });
        }
        for index in 0..2 {
            self.guarded(group, index, |this| this.alu(group, index));
        }
        for index in 0..2 {
            let output = group.outputs[index];
            if output.method != OutputValue::None || output.emit != OutputValue::None {
                self.guarded(group, index + 2, |this| this.output(group, index));
            }
        }
    }
    /// The label of a group variant or of the past-the-end check. A jump
    /// before the instruction RAM has no label: it fails at once, without
    /// the group-limit check, so `jump` faults instead of calling this.
    fn target(&self, edge: Edge) -> DynamicLabel {
        match edge {
            Edge::Group { pc, variant } => self.blocks[&(pc, variant)],
            Edge::PastEnd => self.past_end,
            Edge::Before => unreachable!("a jump before the instruction RAM faults in `jump`"),
        }
    }
    /// Continues at `edge`.
    fn jump(&mut self, edge: Edge) {
        if edge == Edge::Before {
            return self.fault(MacroError::InvalidCodeAddress);
        }
        let label = self.target(edge);
        dynasm!(self.asm; jmp =>label);
    }
    /// Continues at `edge` from group `pc`, unless `pc` ends the body of the
    /// active `LOOP` (one of `loops`) and repetitions are left: then the
    /// body runs again from its first group, in `variant`.
    fn leave(
        &mut self,
        pc: usize,
        edge: Edge,
        variant: Variant,
        loops: Option<&[usize]>,
        groups: usize,
    ) {
        let Some(loops) = loops.filter(|_| edge != Edge::Before) else {
            return self.jump(edge);
        };
        let onward = self.asm.new_dynamic_label();
        let deactivate = self.asm.new_dynamic_label();
        dynasm!(self.asm
            ; cmp DWORD [r12 + REPEAT_ACTIVE], 0
            ; je =>onward
            ; cmp DWORD [r12 + REPEAT_END], pc as i32
            ; jne =>onward
            ; cmp DWORD [r12 + REPEAT_REMAINING], 0
            ; je =>deactivate
            ; dec DWORD [r12 + REPEAT_REMAINING]);
        let first =
            |emitter: &Self, start| emitter.target(reachable::edge(start, 1, variant, groups));
        let (&last, others) = loops.split_last().expect("a loop end has its loop");
        for &start in others {
            let label = first(self, start);
            dynasm!(self.asm; cmp DWORD [r12 + REPEAT_START], start as i32; je =>label);
        }
        let label = first(self, last);
        dynasm!(self.asm
            ; jmp =>label
            ; =>deactivate
            ; mov DWORD [r12 + REPEAT_ACTIVE], 0
            ; =>onward);
        self.jump(edge);
    }
    /// Group `pc` in `variant`; the ending variant returns after the
    /// group.
    fn block(&mut self, layout: &Layout, pc: usize, variant: Variant, groups: usize) {
        let label = self.blocks[&(pc, variant)];
        dynasm!(self.asm
            ; =>label
            ; sub DWORD [r12 + REMAINING], 1
            ; jb =>self.limit);
        let group = match layout.groups[&pc] {
            Ok(group) => group,
            Err(error) => return self.fault(error),
        };
        self.body(&group);
        if variant == Variant::Ending {
            dynasm!(self.asm; jmp =>self.ret);
            return;
        }
        let exits = reachable::exits(&group, pc, groups);
        let loops: Option<Vec<usize>> = layout
            .loop_ends
            .get(&pc)
            .map(|starts| starts.iter().copied().collect());
        let loops = loops.as_deref();
        if let Some(taken) = exits.taken {
            let not_taken = self.asm.new_dynamic_label();
            if exits.next.is_some() {
                dynasm!(self.asm; cmp DWORD [r12 + TAKEN], 0; je =>not_taken);
            }
            match taken {
                Taken::Exit => dynasm!(self.asm; jmp =>self.ret),
                Taken::Jump(edge) => {
                    self.leave(pc, edge, Variant::taken(&group), loops, groups);
                }
                Taken::Loop { body, first, skip } => self.start_loop(&group, pc, body, first, skip),
            }
            dynasm!(self.asm; =>not_taken);
        }
        if let Some(next) = exits.next {
            self.leave(pc, next, Variant::next(&group), loops, groups);
        }
    }
    /// A taken `LOOP` at `pc`: runs its `body - 1` groups after it `count`
    /// times, or skips them for a zero count. Loops do not nest.
    fn start_loop(&mut self, group: &Group, pc: usize, body: u16, first: Edge, skip: Edge) {
        let inactive = self.asm.new_dynamic_label();
        let counted = self.asm.new_dynamic_label();
        dynasm!(self.asm; cmp DWORD [r12 + REPEAT_ACTIVE], 0; je =>inactive);
        self.fault(MacroError::InvalidInstruction(group.word));
        dynasm!(self.asm
            ; =>inactive
            ; mov ecx, [r12 + COUNT]
            ; test ecx, ecx
            ; jnz =>counted);
        self.jump(skip);
        dynasm!(self.asm
            ; =>counted
            ; dec ecx
            ; mov [r12 + REPEAT_REMAINING], ecx
            ; mov DWORD [r12 + REPEAT_START], pc as i32
            ; mov DWORD [r12 + REPEAT_END], (pc + usize::from(body) - 1) as i32
            ; mov DWORD [r12 + REPEAT_ACTIVE], 1);
        self.jump(first);
    }
}

/// Whether the code reachable from group `start` may read or write data
/// RAM: a group with `DREAD` or `DWRITE`, or one that does not decode.
pub(super) fn uses_data_ram(words: &[u32], start: u32) -> bool {
    Layout::new(words, &[start]).groups.values().any(|group| {
        group.as_ref().map_or(true, |group| {
            group
                .alus
                .iter()
                .any(|alu| matches!(alu.operation, Operation::DataRead | Operation::DataWrite))
        })
    })
}

pub(super) fn compile(words: &[u32], starts: &[u32], abi: Abi) -> Result<Compilation, MacroError> {
    if words.len() > crate::macro_engine::INSTRUCTION_RAM_WORDS {
        return Err(MacroError::NativeEncoding);
    }
    let groups = words.len() / 3;
    let layout = Layout::new(words, starts);
    let mut asm = Assembler::new(0);
    let ret = asm.new_dynamic_label();
    let limit = asm.new_dynamic_label();
    let past_end = asm.new_dynamic_label();
    dynasm!(asm; .arch x64; sub rsp, DWORD FRAME; mov [rsp + HEADER_SAVE], r12);
    let mut saves = vec![Save {
        register: 12,
        offset: HEADER_SAVE,
        end: asm.offset().0,
    }];
    dynasm!(asm; mov [rsp + MACHINE_SAVE], r13);
    saves.push(Save {
        register: 13,
        offset: MACHINE_SAVE,
        end: asm.offset().0,
    });
    match abi {
        Abi::SystemV => dynasm!(asm; mov r12, rdi),
        Abi::Windows => dynasm!(asm; mov r12, rcx),
    }
    // The entry group's ordinary variant, through the offset table.
    dynasm!(asm
        ; mov r13, [r12 + offset_of!(Header, machine) as i32]
        ; mov eax, [r12 + offset_of!(Header, pc) as i32]
        ; cmp eax, groups as i32
        ; jae =>past_end
        ; mov r11, [r12 + offset_of!(Header, offsets) as i32]
        ; movsxd rax, DWORD [r11 + rax * 4]
        ; add rax, [r12 + offset_of!(Header, base) as i32]
        ; jmp rax);
    let blocks = layout
        .blocks
        .iter()
        .map(|&block| (block, asm.new_dynamic_label()))
        .collect();
    let mut emitter = Emitter {
        asm,
        abi,
        actions: Vec::new(),
        blocks,
        ret,
        limit,
        past_end,
    };
    let mut entries = Vec::new();
    for &(pc, variant) in &layout.blocks {
        if variant == Variant::Ordinary {
            entries.push((pc, emitter.asm.offset().0));
        }
        emitter.block(&layout, pc, variant, groups);
    }
    dynasm!(emitter.asm
        ; =>past_end
        ; cmp DWORD [r12 + REMAINING], 0
        ; je =>limit);
    let invalid_offset =
        i32::try_from(emitter.asm.offset().0).map_err(|_| MacroError::NativeEncoding)?;
    emitter.fault(MacroError::InvalidCodeAddress);
    dynasm!(emitter.asm; =>limit);
    emitter.fault(MacroError::GroupLimit);
    dynasm!(emitter.asm
        ; =>ret
        ; mov r13, [rsp + MACHINE_SAVE]
        ; mov r12, [rsp + HEADER_SAVE]
        ; add rsp, DWORD FRAME);
    #[cfg(target_os = "linux")]
    let restored = emitter.asm.offset().0;
    dynasm!(emitter.asm; ret);
    let bytes = emitter
        .asm
        .finalize()
        .map_err(|_| MacroError::NativeEncoding)?;
    let length = bytes.len();
    let mut offsets = vec![invalid_offset; groups];
    for (pc, offset) in entries {
        offsets[pc] = i32::try_from(offset).map_err(|_| MacroError::NativeEncoding)?;
    }
    Ok(Compilation {
        image: Image {
            bytes,
            length,
            saves,
            #[cfg(target_os = "linux")]
            restored,
        },
        offsets: offsets.into_boxed_slice(),
        actions: emitter.actions.into_boxed_slice(),
    })
}
