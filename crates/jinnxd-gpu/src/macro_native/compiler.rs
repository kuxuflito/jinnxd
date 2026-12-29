use super::{Abi, Callbacks};
use crate::macro_engine::MacroError;
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, VecAssembler, dynasm, x64::X64Relocation};
use std::{collections::HashMap, mem::offset_of};

type Assembler = VecAssembler<X64Relocation>;
pub(crate) const FRAME: i32 = 168;
const TEMP: i32 = 128;
const VALUE: i32 = 132;
const HEADER: i32 = 144;
// Macro registers stay in host registers across arithmetic and control flow.
const REG: [u8; 8] = [0, 3, 5, 12, 13, 14, 15, 8];
#[derive(Clone, Copy)]
pub(crate) struct Save {
    pub register: u8,
    pub offset: i32,
    pub end: usize,
}
pub(crate) struct Image {
    pub bytes: Vec<u8>,
    pub length: usize,
    pub saves: Vec<Save>,
    #[cfg(target_os = "linux")]
    pub(crate) restored: usize,
}
struct Emitter {
    asm: Assembler,
    abi: Abi,
    used: u8,
    carry: bool,
    methods: bool,
    ret: DynamicLabel,
    callbacks: usize,
}
#[expect(
    clippy::useless_conversion,
    reason = "dynasm emits u8 conversions for dynamic register operands that are already u8"
)]
impl Emitter {
    fn load(&mut self, target: u8, source: usize) {
        if source == 0 {
            dynasm!(self.asm; xor Rd(target), Rd(target));
        } else {
            let source = REG[source];
            dynasm!(self.asm; mov Rd(target), Rd(source));
        }
    }
    fn store(&mut self, dst: usize) {
        if dst != 0 {
            let dst = REG[dst];
            dynasm!(self.asm; mov Rd(dst), eax);
        }
    }
    fn set_method(&mut self) {
        if !self.methods {
            return;
        }
        dynasm!(self.asm; mov edi, eax; and edi, 0xfff; mov esi, eax; shr esi, 12; and esi, 0x3f);
    }
    fn volatile(&mut self, restore: bool) {
        for (index, register) in [8u8, 9, 7, 6].into_iter().enumerate() {
            if index == 0 && self.used & (1 << 7) == 0 {
                continue;
            }
            if index == 1 && !self.carry {
                continue;
            }
            if index >= 2 && (!self.methods || self.abi == Abi::Windows) {
                continue;
            }
            let slot = 96 + index as i32 * 8;
            if restore {
                dynasm!(self.asm; mov Rq(register), [rsp + slot]);
            } else {
                dynasm!(self.asm; mov [rsp + slot], Rq(register));
            }
        }
    }
    // Input EAX is a byte offset for the read callback; fetch has no inputs.
    // Preserve live volatile registers across callbacks.
    fn callback(&mut self, field: usize) {
        self.callbacks += 1; // Exact prepass bounds this count before emission.
        self.volatile(false);
        dynasm!(self.asm; mov r11, [rsp + HEADER]);
        match self.abi {
            Abi::SystemV => {
                if field == offset_of!(Callbacks, read) {
                    dynasm!(self.asm; mov esi, eax);
                }
                if field == offset_of!(Callbacks, send) {
                    dynasm!(self.asm; mov esi, edi; shl esi, 2; mov edx, [rsp + VALUE]);
                }
                dynasm!(self.asm; mov rdi, [r11 + offset_of!(Callbacks, opaque) as i32]);
            }
            Abi::Windows => {
                if field == offset_of!(Callbacks, read) {
                    dynasm!(self.asm; mov edx, eax);
                }
                if field == offset_of!(Callbacks, send) {
                    dynasm!(self.asm; mov edx, edi; shl edx, 2; mov r8d, [rsp + VALUE]);
                }
                dynasm!(self.asm; mov rcx, [r11 + offset_of!(Callbacks, opaque) as i32]);
            }
        }
        dynasm!(self.asm; call QWORD [r11 + field as i32]);
        self.volatile(true);
        if field != offset_of!(Callbacks, send) {
            let good = self.asm.new_dynamic_label();
            let ret = self.ret;
            dynasm!(self.asm; mov rdx, rax; shr rdx, 32; test edx, edx; jz =>good; mov eax, edx; jmp =>ret; =>good);
        }
    }
    fn send(&mut self) {
        dynasm!(self.asm; mov [rsp + VALUE], eax);
        self.callback(offset_of!(Callbacks, send));
        let ret = self.ret;
        dynasm!(self.asm; test eax, eax; jnz =>ret; add edi, esi);
    }
    fn alu(&mut self, word: u32) -> Result<(), MacroError> {
        let a = ((word >> 11) & 7) as usize;
        let b = ((word >> 14) & 7) as usize;
        self.load(0, a);
        let immediate = (word as i32) >> 14;
        match word & 7 {
            0 => {
                self.load(2, b);
                match (word >> 17) & 31 {
                    op @ 0..=3 => {
                        if !self.carry {
                            if op == 0 {
                                dynasm!(self.asm; add eax, edx);
                            } else {
                                dynasm!(self.asm; sub eax, edx);
                            }
                            return Ok(());
                        }
                        if op <= 1 {
                            dynasm!(self.asm; add rax, rdx);
                            if op == 1 {
                                dynasm!(self.asm; add rax, r9);
                            }
                        } else {
                            dynasm!(self.asm; sub rax, rdx);
                            if op == 3 {
                                dynasm!(self.asm; mov ecx, 1; sub ecx, r9d; sub rax, rcx);
                            }
                        }
                        dynasm!(self.asm; mov rdx, rax; shr rdx, 32; mov r9d, 0; test rdx, rdx);
                        if op <= 1 {
                            dynasm!(self.asm; setnz r9b);
                        } else {
                            dynasm!(self.asm; setz r9b);
                        }
                    }
                    8 => dynasm!(self.asm; xor eax, edx),
                    9 => dynasm!(self.asm; or eax, edx),
                    10 => dynasm!(self.asm; and eax, edx),
                    11 => dynasm!(self.asm; not edx; and eax, edx),
                    12 => dynasm!(self.asm; and eax, edx; not eax),
                    _ => return Err(MacroError::InvalidInstruction(word)),
                }
            }
            1 => dynasm!(self.asm; add eax, immediate),
            op @ 2..=4 => {
                self.load(2, b);
                let source = ((word >> 17) & 31) as u8;
                let size = (word >> 22) & 31;
                let destination = ((word >> 27) & 31) as u8;
                let mask = (1u32 << size).wrapping_sub(1);
                match op {
                    2 => {
                        dynasm!(self.asm; shr edx, source as i8; and edx, mask as i32; shl edx, destination as i8; and eax, !(mask << destination) as i32; or eax, edx)
                    }
                    3 => {
                        dynasm!(self.asm; mov ecx, eax; mov eax, edx; shr eax, cl; and eax, mask as i32; shl eax, destination as i8)
                    }
                    _ => {
                        dynasm!(self.asm; mov ecx, eax; mov eax, edx; shr eax, source as i8; and eax, mask as i32; shl eax, cl)
                    }
                }
            }
            5 => {
                dynasm!(self.asm; add eax, immediate; shl eax, 2);
                self.callback(offset_of!(Callbacks, read));
            }
            _ => return Err(MacroError::InvalidInstruction(word)),
        }
        Ok(())
    }
    fn assignment(&mut self, word: u32) -> Result<(), MacroError> {
        self.alu(word)?;
        let dst = ((word >> 8) & 7) as usize;
        match (word >> 4) & 7 {
            0 => {
                self.callback(offset_of!(Callbacks, fetch));
                self.store(dst);
            }
            1 => self.store(dst),
            2 => {
                self.store(dst);
                self.set_method();
            }
            3 | 5 => {
                dynasm!(self.asm; mov [rsp + TEMP], eax);
                self.callback(offset_of!(Callbacks, fetch));
                self.store(dst);
                dynasm!(self.asm; mov eax, [rsp + TEMP]);
                if (word >> 4) & 7 == 3 {
                    self.send();
                } else {
                    self.set_method();
                }
            }
            4 => {
                self.store(dst);
                self.send();
            }
            6 => {
                self.store(dst);
                self.set_method();
                self.callback(offset_of!(Callbacks, fetch));
                self.send();
            }
            7 => {
                self.store(dst);
                self.set_method();
                dynasm!(self.asm; shr eax, 12; and eax, 0x3f);
                self.send();
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

enum Task {
    Emit(usize),
    Jump(DynamicLabel),
    Mark(DynamicLabel),
}

struct Analysis {
    labels: HashMap<i32, DynamicLabel>,
    end: usize,
    exact_copies: usize,
    exact_calls: usize,
    used: u8,
    carry: bool,
    methods: bool,
}

fn collect_labels(code: &[u32], asm: &mut Assembler) -> (HashMap<i32, DynamicLabel>, usize) {
    // Collect branch labels before emission, including unreachable paths.
    let mut labels = HashMap::new();
    let mut last_target = 0i32;
    let mut end = code.len();
    for (i, &word) in code.iter().enumerate() {
        if word & 7 == 7 {
            let target = (i as i32).wrapping_add((word as i32) >> 14);
            labels
                .entry(target)
                .or_insert_with(|| asm.new_dynamic_label());
            last_target = last_target.max(target);
        }
        if word & 0x80 != 0 && i as i32 >= last_target {
            end = i + 1;
            break;
        }
    }
    (labels, end)
}

fn analyze(code: &[u32], asm: &mut Assembler) -> Result<Analysis, MacroError> {
    let (labels, end) = collect_labels(code, asm);
    // Count recursive instruction emission without native host recursion.
    // Delay branches can produce quadratic code; do not silently cap/fallback.
    // All main roots are within `end`; an exit adds its following delay.
    // Emission only recurses to the next word for a delayed branch, so extending
    // the greatest root through that chain covers every required source word.
    let mut extent = end;
    if end != 0 && code[end - 1] & 0x80 != 0 {
        extent = extent.checked_add(1).ok_or(MacroError::NativeEncoding)?;
    }
    while extent != 0 {
        let word = *code.get(extent - 1).ok_or(MacroError::InvalidCodeAddress)?;
        if word & 7 != 7 || word & 0x20 != 0 {
            break;
        }
        extent = extent.checked_add(1).ok_or(MacroError::NativeEncoding)?;
    }
    let entries = extent.checked_add(1).ok_or(MacroError::NativeEncoding)?;
    let mut copies = vec![None; entries];
    let mut masks = vec![0u8; entries];
    let mut calls = vec![None; entries];
    let mut flags = vec![0u8; entries];
    for i in (0..extent).rev() {
        let word = code[i];
        let delayed = word & 7 == 7 && word & 0x20 == 0;
        copies[i] = if delayed {
            copies[i + 1].and_then(|n: usize| n.checked_add(1))
        } else {
            Some(1)
        };
        let mut used = 1 << ((word >> 11) & 7);
        if word & 7 != 7 {
            used |= 1 << ((word >> 8) & 7);
            if matches!(word & 7, 0 | 2..=4) {
                used |= 1 << ((word >> 14) & 7);
            }
        }
        masks[i] = used | if delayed { masks[i + 1] } else { 0 };
        let assignment = (word >> 4) & 7;
        let own_calls = if word & 7 == 7 {
            0usize
        } else {
            usize::from(word & 7 == 5)
                + usize::from(matches!(assignment, 0 | 3 | 5 | 6))
                + usize::from(matches!(assignment, 3 | 4 | 6 | 7))
        };
        flags[i] = u8::from(word & 7 == 0 && matches!((word >> 17) & 31, 1 | 3))
            | if word & 7 != 7 && matches!(assignment, 3 | 4 | 6 | 7) {
                2
            } else {
                0
            }
            | if delayed { flags[i + 1] } else { 0 };
        calls[i] = if delayed {
            calls[i + 1].and_then(|n: usize| n.checked_add(own_calls))
        } else {
            Some(own_calls)
        };
    }
    let mut exact_copies = 0usize;
    let mut exact_calls = 0usize;
    let mut needed = 0u8;
    let mut used = 0u8;
    for (i, &word) in code.iter().enumerate().take(end) {
        for at in [Some(i), (word & 0x80 != 0).then_some(i + 1)]
            .into_iter()
            .flatten()
        {
            exact_copies = exact_copies
                .checked_add(
                    copies
                        .get(at)
                        .copied()
                        .flatten()
                        .ok_or(MacroError::InvalidCodeAddress)?,
                )
                .ok_or(MacroError::NativeEncoding)?;
            exact_calls = exact_calls
                .checked_add(calls[at].ok_or(MacroError::InvalidCodeAddress)?)
                .ok_or(MacroError::NativeEncoding)?;
            used |= masks[at];
            needed |= flags[at];
        }
    }
    Ok(Analysis {
        labels,
        end,
        exact_copies,
        exact_calls,
        used,
        carry: needed & 1 != 0,
        methods: needed & 2 != 0,
    })
}

#[expect(
    clippy::useless_conversion,
    reason = "dynasm dynamic u8 register encoding"
)]
pub(super) fn compile(code: &[u32], abi: Abi) -> Result<Image, MacroError> {
    let mut asm = Assembler::new(0);
    let Analysis {
        labels,
        end,
        exact_copies,
        exact_calls,
        used,
        carry,
        methods,
    } = analyze(code, &mut asm)?;
    let done = asm.new_dynamic_label();
    let ret = asm.new_dynamic_label();
    dynasm!(asm; .arch x64; sub rsp, DWORD FRAME);
    let mut saves = Vec::new();
    for register in [3u8, 5, 12, 13, 14, 15, 7, 6] {
        if (register == 7 || register == 6) && (abi != Abi::Windows || !methods) {
            continue;
        }
        if let Some(index) = REG.iter().position(|&r| r == register)
            && used & (1 << index) == 0
        {
            continue;
        }
        let offset = 32 + saves.len() as i32 * 8;
        dynasm!(asm; mov [rsp + offset], Rq(register));
        saves.push(Save {
            register,
            offset,
            end: asm.offset().0,
        });
    }
    // The macro argument is register 1's initial value.
    let argument = match abi {
        Abi::SystemV => {
            dynasm!(asm; mov [rsp + HEADER], rsi);
            7
        }
        Abi::Windows => {
            dynasm!(asm; mov [rsp + HEADER], rdx);
            1
        }
    };
    for (i, &register) in REG.iter().enumerate().skip(1) {
        if used & (1 << i) != 0 {
            if i == 1 {
                dynasm!(asm; mov Rd(register), Rd(argument));
            } else {
                dynasm!(asm; xor Rd(register), Rd(register));
            }
        }
    }
    if methods {
        dynasm!(asm; xor edi, edi; xor esi, esi);
    }
    if carry {
        dynasm!(asm; xor r9d, r9d);
    }
    let mut emitter = Emitter {
        asm,
        abi,
        used,
        carry,
        methods,
        ret,
        callbacks: 0,
    };
    let mut tasks = Vec::new();
    let mut emitted = 0usize;
    for i in 0..end {
        if let Some(&label) = labels.get(&(i as i32)) {
            dynasm!(emitter.asm; =>label);
        }
        if code[i] & 0x80 != 0 {
            tasks.push(Task::Jump(done));
            tasks.push(Task::Emit(i + 1));
        }
        tasks.push(Task::Emit(i));
        while let Some(task) = tasks.pop() {
            match task {
                Task::Jump(label) => dynasm!(emitter.asm; jmp =>label),
                Task::Mark(label) => dynasm!(emitter.asm; =>label),
                Task::Emit(at) => {
                    emitted += 1;
                    let word = *code.get(at).ok_or(MacroError::InvalidCodeAddress)?;
                    if word & 7 != 7 {
                        emitter.assignment(word)?;
                    } else {
                        let skip = emitter.asm.new_dynamic_label();
                        emitter.load(0, ((word >> 11) & 7) as usize);
                        dynasm!(emitter.asm; test eax, eax);
                        if word & 0x10 != 0 {
                            dynasm!(emitter.asm; jz =>skip);
                        } else {
                            dynasm!(emitter.asm; jnz =>skip);
                        }
                        let target = (at as i32).wrapping_add((word as i32) >> 14);
                        let target = *labels.get(&target).ok_or(MacroError::InvalidCodeAddress)?;
                        tasks.push(Task::Mark(skip));
                        tasks.push(Task::Jump(target));
                        if word & 0x20 == 0 {
                            tasks.push(Task::Emit(at + 1));
                        }
                    }
                }
            }
            // Vec/host offsets must remain representable. Actual relative
            // branch displacements are checked by finalize, without a size cap.
            isize::try_from(emitter.asm.offset().0).map_err(|_| MacroError::NativeEncoding)?;
        }
    }
    if emitted != exact_copies || emitter.callbacks != exact_calls {
        return Err(MacroError::NativeEncoding);
    }
    dynasm!(emitter.asm; =>done; xor eax, eax; =>ret);
    for save in saves.iter().rev() {
        let register = save.register;
        let offset = save.offset;
        dynasm!(emitter.asm; mov Rq(register), [rsp + offset]);
    }
    dynasm!(emitter.asm; add rsp, DWORD FRAME);
    #[cfg(target_os = "linux")]
    let restored = emitter.asm.offset().0;
    dynasm!(emitter.asm; ret);
    let bytes = emitter
        .asm
        .finalize()
        .map_err(|_| MacroError::NativeEncoding)?;
    let length = bytes.len();
    Ok(Image {
        bytes,
        length,
        saves,
        #[cfg(target_os = "linux")]
        restored,
    })
}
