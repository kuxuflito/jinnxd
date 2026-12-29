//! Shortest encodings for operands whose registers are chosen at emission time. dynasm encodes a
//! dynamic `[Rq(base) + offset]` with a SIB byte and, without a size hint, a 32-bit displacement,
//! and it prefixes every dynamic register operand with REX. These helpers emit SIB only for an
//! RSP/R12 base, a displacement only when it is non-zero or the base is RBP/R13, a byte
//! displacement when it fits, and REX only when a register, the operand width or a byte register
//! 4-7 needs it, for memory operands and for instructions on registers.
use super::super::NativeAssembler;
use dynasmrt::DynasmApi;

pub(in crate::x86_64) mod sse;
mod vector;
pub(in crate::x86_64) use vector::{
    Sse, SseShift, sse, sse_immediate, sse_memory, sse_shift, vex, vex_immediate, vex_shift,
    vex_unary, vex_unary_immediate,
};

/// Operand width of a memory access.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::x86_64) enum Size {
    Byte,
    Word,
    Dword,
    Qword,
}
impl Size {
    /// The size of a `bytes`-byte operand (1, 2, 4 or 8).
    pub(in crate::x86_64) fn from_bytes(bytes: u8) -> Self {
        match bytes {
            1 => Self::Byte,
            2 => Self::Word,
            4 => Self::Dword,
            8 => Self::Qword,
            _ => unreachable!("integer operand width"),
        }
    }
    /// The opcode for this size: `byte` for a byte operand, else `other`
    /// with the operand-size prefix for a word and REX.W for a quadword.
    /// ModRM.reg holds an opcode extension.
    fn opcode<'a>(self, byte: &'a [u8], other: &'a [u8]) -> Opcode<'a> {
        match self {
            Self::Byte => Opcode::new(false, byte),
            Self::Word => Opcode {
                prefix: Some(0x66),
                ..Opcode::new(false, other)
            },
            Self::Dword => Opcode::new(false, other),
            Self::Qword => Opcode::new(true, other),
        }
    }
    /// As `opcode`, with a register of this size in ModRM.reg.
    fn register_opcode<'a>(self, byte: &'a [u8], other: &'a [u8]) -> Opcode<'a> {
        let opcode = self.opcode(byte, other);
        match self {
            Self::Byte => Opcode {
                byte_registers: ByteRegisters::Reg,
                ..opcode
            },
            _ => opcode,
        }
    }
}

impl From<crate::a64::Width> for Size {
    fn from(width: crate::a64::Width) -> Self {
        match width {
            crate::a64::Width::W32 => Self::Dword,
            crate::a64::Width::X64 => Self::Qword,
        }
    }
}

pub(in crate::x86_64) const RAX: u8 = 0;
pub(in crate::x86_64) const RCX: u8 = 1;
pub(in crate::x86_64) const RDX: u8 = 2;
pub(in crate::x86_64) const RSP: u8 = 4;
const RBP: u8 = 5;
pub(in crate::x86_64) const RSI: u8 = 6;
/// The chain pointer in a compact frame; the System V first argument.
pub(in crate::x86_64) const RDI: u8 = 7;
pub(in crate::x86_64) const R8: u8 = 8;
pub(in crate::x86_64) const R9: u8 = 9;
/// Scratch for published PCs and dynamic targets.
pub(in crate::x86_64) const R10: u8 = 10;
/// The guest state pointer at publication and helper boundaries.
pub(in crate::x86_64) const R11: u8 = 11;

/// The first integer argument register of `abi`.
pub(in crate::x86_64) fn first_argument(abi: crate::x86_64::Abi) -> u8 {
    match abi {
        crate::x86_64::Abi::SystemV => RDI,
        crate::x86_64::Abi::Windows => 1,
    }
}

/// A memory operand `[base + index * scale + displacement]`.
#[derive(Clone, Copy)]
pub(in crate::x86_64) struct Address {
    pub(in crate::x86_64) base: u8,
    /// The index register and its scale (1, 2, 4 or 8), if any.
    pub(in crate::x86_64) index: Option<(u8, u8)>,
    pub(in crate::x86_64) displacement: i32,
}
impl Address {
    pub(in crate::x86_64) const fn based(base: u8, displacement: i32) -> Self {
        Self {
            base,
            index: None,
            displacement,
        }
    }
}

/// Which register operands of an instruction are byte registers. A byte
/// register numbered 4-7 needs an empty REX to mean SPL-DIL, not AH-BH.
#[derive(Clone, Copy)]
enum ByteRegisters {
    Neither,
    /// The ModRM reg field.
    Reg,
    /// The ModRM rm field of a register form.
    Rm,
    Both,
}

/// REX for `reg` in the ModRM reg field and the operand's registers (a
/// register form's rm register as its base), emitted only when an extended
/// register, the operand width or a byte register needs it.
fn rex(asm: &mut NativeAssembler, wide: bool, reg: u8, operand: Address, bytes: ByteRegisters) {
    let index = operand.index.map_or(0, |(index, _)| index);
    let value = 0x40
        | (u8::from(wide) << 3)
        | ((reg & 8) >> 1)
        | ((index & 8) >> 2)
        | ((operand.base & 8) >> 3);
    let high_byte = |register: u8| (4..8).contains(&register);
    let byte_register = match bytes {
        ByteRegisters::Neither => false,
        ByteRegisters::Reg => high_byte(reg),
        ByteRegisters::Rm => high_byte(operand.base),
        ByteRegisters::Both => high_byte(reg) || high_byte(operand.base),
    };
    if value != 0x40 || byte_register {
        asm.push(value);
    }
}

/// REX for an instruction that encodes `reg` in the low bits of its opcode.
fn opcode_register_rex(asm: &mut NativeAssembler, wide: bool, reg: u8) {
    rex(asm, wide, 0, Address::based(reg, 0), ByteRegisters::Neither);
}

/// ModRM, SIB and displacement for the operand.
fn address(asm: &mut NativeAssembler, reg: u8, operand: Address) {
    let Address {
        base,
        index,
        displacement,
    } = operand;
    let short = i8::try_from(displacement).ok();
    let mode = if displacement == 0 && base & 7 != RBP {
        0
    } else if short.is_some() {
        1
    } else {
        2
    };
    match index {
        Some((index, scale)) => {
            debug_assert!(index != RSP, "RSP cannot index");
            asm.push((mode << 6) | ((reg & 7) << 3) | RSP);
            asm.push((scale.trailing_zeros() as u8) << 6 | ((index & 7) << 3) | (base & 7));
        }
        None => {
            asm.push((mode << 6) | ((reg & 7) << 3) | (base & 7));
            if base & 7 == RSP {
                asm.push(0x24);
            }
        }
    }
    match mode {
        1 => asm.push(displacement as u8),
        2 => asm.extend(displacement.to_le_bytes()),
        _ => {}
    }
}

/// The fixed part of an instruction: mandatory prefix, REX.W, opcode bytes,
/// and which register operands are byte registers.
#[derive(Clone, Copy)]
struct Opcode<'a> {
    prefix: Option<u8>,
    wide: bool,
    bytes: &'a [u8],
    byte_registers: ByteRegisters,
}
impl<'a> Opcode<'a> {
    const fn new(wide: bool, bytes: &'a [u8]) -> Self {
        Self {
            prefix: None,
            wide,
            bytes,
            byte_registers: ByteRegisters::Neither,
        }
    }
}

/// One `opcode reg, [base + displacement]` instruction. `reg` is a register
/// or an opcode extension; a mandatory prefix precedes REX.
fn memory(asm: &mut NativeAssembler, opcode: Opcode, reg: u8, base: u8, displacement: i32) {
    instruction(asm, opcode, reg, Address::based(base, displacement));
}
fn instruction(asm: &mut NativeAssembler, opcode: Opcode, reg: u8, operand: Address) {
    if let Some(prefix) = opcode.prefix {
        asm.push(prefix);
    }
    rex(asm, opcode.wide, reg, operand, opcode.byte_registers);
    asm.extend(opcode.bytes.iter().copied());
    address(asm, reg, operand);
}

/// One `opcode reg, rm` instruction on two registers; `reg` is a register or
/// an opcode extension.
fn registers(asm: &mut NativeAssembler, opcode: Opcode, reg: u8, rm: u8) {
    if let Some(prefix) = opcode.prefix {
        asm.push(prefix);
    }
    rex(
        asm,
        opcode.wide,
        reg,
        Address::based(rm, 0),
        opcode.byte_registers,
    );
    asm.extend(opcode.bytes.iter().copied());
    asm.push(0xc0 | ((reg & 7) << 3) | (rm & 7));
}

/// One guest access of `bytes` at `segment:operand`: a load into `value`,
/// or a store from it for `write`, through a vector register for `vector`.
/// Narrow integer loads zero-extend to 32 bits.
pub(in crate::x86_64) fn guest_access(
    asm: &mut NativeAssembler,
    (bytes, write, vector): (u8, bool, bool),
    segment: Segment,
    value: u8,
    operand: Address,
) {
    segment.emit(asm);
    let with_prefix = |prefix, bytes| Opcode {
        prefix: Some(prefix),
        ..Opcode::new(false, bytes)
    };
    let opcode = match (bytes, write, vector) {
        (1, false, false) => Opcode::new(false, &[0x0f, 0xb6]),
        (2, false, false) => Opcode::new(false, &[0x0f, 0xb7]),
        (4, false, false) => Opcode::new(false, &[0x8b]),
        (8, false, false) => Opcode::new(true, &[0x8b]),
        (1, true, false) => Opcode {
            byte_registers: ByteRegisters::Reg,
            ..Opcode::new(false, &[0x88])
        },
        (2, true, false) => with_prefix(0x66, &[0x89]),
        (4, true, false) => Opcode::new(false, &[0x89]),
        (8, true, false) => Opcode::new(true, &[0x89]),
        (4, false, true) => with_prefix(0x66, &[0x0f, 0x6e]),
        (8, false, true) => with_prefix(0xf3, &[0x0f, 0x7e]),
        (16, false, true) => MOVDQU,
        (4, true, true) => with_prefix(0x66, &[0x0f, 0x7e]),
        (8, true, true) => with_prefix(0x66, &[0x0f, 0xd6]),
        (16, true, true) => with_prefix(0xf3, &[0x0f, 0x7f]),
        _ => unreachable!("lowered guest width"),
    };
    instruction(asm, opcode, value, operand);
}

/// `mov reg, [base + displacement]`; a byte load zero-extends to 32 bits.
pub(in crate::x86_64) fn load(
    asm: &mut NativeAssembler,
    size: Size,
    reg: u8,
    base: u8,
    displacement: i32,
) {
    load_from(asm, size, reg, Address::based(base, displacement));
}

/// `mov reg, operand`; byte and word loads zero-extend to 32 bits.
pub(in crate::x86_64) fn load_from(
    asm: &mut NativeAssembler,
    size: Size,
    reg: u8,
    operand: Address,
) {
    let opcode = match size {
        Size::Byte => Opcode::new(false, &[0x0f, 0xb6]),
        Size::Word => Opcode::new(false, &[0x0f, 0xb7]),
        Size::Dword => Opcode::new(false, &[0x8b]),
        Size::Qword => Opcode::new(true, &[0x8b]),
    };
    instruction(asm, opcode, reg, operand);
}

/// `movsx reg, operand` from a byte or a word, or `movsxd` from a doubleword,
/// to 32 or 64 bits (`wide`).
pub(in crate::x86_64) fn sign_extend_load(
    asm: &mut NativeAssembler,
    size: Size,
    wide: bool,
    reg: u8,
    operand: Address,
) {
    let bytes: &[u8] = match size {
        Size::Byte => &[0x0f, 0xbe],
        Size::Word => &[0x0f, 0xbf],
        Size::Dword => &[0x63],
        Size::Qword => unreachable!("sign-extending load width"),
    };
    instruction(asm, Opcode::new(wide, bytes), reg, operand);
}

/// `mov reg8, byte operand`, which keeps the rest of the register.
pub(in crate::x86_64) fn load_low_byte(asm: &mut NativeAssembler, reg: u8, operand: Address) {
    instruction(asm, Size::Byte.register_opcode(&[0x8a], &[]), reg, operand);
}

/// `mov [base + displacement], reg`.
pub(in crate::x86_64) fn store(
    asm: &mut NativeAssembler,
    size: Size,
    base: u8,
    displacement: i32,
    reg: u8,
) {
    store_to(asm, size, Address::based(base, displacement), reg);
}

/// `mov operand, reg`.
pub(in crate::x86_64) fn store_to(
    asm: &mut NativeAssembler,
    size: Size,
    operand: Address,
    reg: u8,
) {
    instruction(asm, size.register_opcode(&[0x88], &[0x89]), reg, operand);
}

const MOVDQU: Opcode<'static> = Opcode {
    prefix: Some(0xf3),
    ..Opcode::new(false, &[0x0f, 0x6f])
};

/// `movdqu xmm, [base + displacement]`.
pub(in crate::x86_64) fn load_vector(
    asm: &mut NativeAssembler,
    reg: u8,
    base: u8,
    displacement: i32,
) {
    memory(asm, MOVDQU, reg, base, displacement);
}

/// `movdqu [base + displacement], xmm`.
pub(in crate::x86_64) fn store_vector(
    asm: &mut NativeAssembler,
    base: u8,
    displacement: i32,
    reg: u8,
) {
    let opcode = Opcode {
        bytes: &[0x0f, 0x7f],
        ..MOVDQU
    };
    memory(asm, opcode, reg, base, displacement);
}

/// `mov size [base + displacement], immediate`; a quadword sign-extends it.
pub(in crate::x86_64) fn store_immediate(
    asm: &mut NativeAssembler,
    size: Size,
    base: u8,
    displacement: i32,
    immediate: i32,
) {
    store_immediate_to(asm, size, Address::based(base, displacement), immediate);
}

/// `mov size operand, immediate`; a quadword sign-extends it.
pub(in crate::x86_64) fn store_immediate_to(
    asm: &mut NativeAssembler,
    size: Size,
    operand: Address,
    immediate: i32,
) {
    instruction(asm, size.opcode(&[0xc6], &[0xc7]), 0, operand);
    immediate_of(asm, size, immediate);
}

/// The immediate of a `size` operation without a byte form: 8, 16 or 32 bits.
fn immediate_of(asm: &mut NativeAssembler, size: Size, immediate: i32) {
    match size {
        Size::Byte => asm.push(immediate as u8),
        Size::Word => asm.extend((immediate as u16).to_le_bytes()),
        Size::Dword | Size::Qword => asm.extend(immediate.to_le_bytes()),
    }
}

/// `cmp size [base + displacement], immediate`, with a byte immediate when
/// the sign-extended value fits.
pub(in crate::x86_64) fn compare_immediate(
    asm: &mut NativeAssembler,
    size: Size,
    base: u8,
    displacement: i32,
    immediate: i32,
) {
    let operand = Address::based(base, displacement);
    arithmetic_memory(asm, Arithmetic::Compare, size, operand, immediate);
}

/// `op size operand, immediate`, with a byte immediate when the
/// sign-extended value fits.
pub(in crate::x86_64) fn arithmetic_memory(
    asm: &mut NativeAssembler,
    operation: Arithmetic,
    size: Size,
    operand: Address,
    immediate: i32,
) {
    let short = size == Size::Byte || i8::try_from(immediate).is_ok();
    let opcode = size.opcode(&[0x80], if short { &[0x83] } else { &[0x81] });
    instruction(asm, opcode, operation as u8, operand);
    if short {
        asm.push(immediate as u8);
    } else {
        immediate_of(asm, size, immediate);
    }
}

/// `op reg, size operand`.
pub(in crate::x86_64) fn arithmetic_load(
    asm: &mut NativeAssembler,
    operation: Arithmetic,
    size: Size,
    reg: u8,
    operand: Address,
) {
    let row = (operation as u8) << 3;
    instruction(
        asm,
        size.register_opcode(&[row | 2], &[row | 3]),
        reg,
        operand,
    );
}

/// `op size operand, reg`.
pub(in crate::x86_64) fn arithmetic_store(
    asm: &mut NativeAssembler,
    operation: Arithmetic,
    size: Size,
    operand: Address,
    reg: u8,
) {
    let row = (operation as u8) << 3;
    instruction(asm, size.register_opcode(&[row], &[row | 1]), reg, operand);
}

/// `test size operand, immediate`, which has no byte-immediate form.
pub(in crate::x86_64) fn test_memory(
    asm: &mut NativeAssembler,
    size: Size,
    operand: Address,
    immediate: i32,
) {
    instruction(asm, size.opcode(&[0xf6], &[0xf7]), 0, operand);
    immediate_of(asm, size, immediate);
}

/// `cmp reg, [base + displacement]` on quadwords.
pub(in crate::x86_64) fn compare_load(
    asm: &mut NativeAssembler,
    reg: u8,
    base: u8,
    displacement: i32,
) {
    memory(asm, Opcode::new(true, &[0x3b]), reg, base, displacement);
}

/// `cmp size [base + displacement], reg`.
pub(in crate::x86_64) fn compare_store(
    asm: &mut NativeAssembler,
    size: Size,
    base: u8,
    displacement: i32,
    reg: u8,
) {
    debug_assert!(
        size != Size::Byte,
        "byte compares have no register form here"
    );
    let opcode = Opcode::new(size == Size::Qword, &[0x39]);
    memory(asm, opcode, reg, base, displacement);
}

/// `ldmxcsr [base + displacement]`.
pub(in crate::x86_64) fn load_mxcsr(asm: &mut NativeAssembler, base: u8, displacement: i32) {
    memory(
        asm,
        Opcode::new(false, &[0x0f, 0xae]),
        2,
        base,
        displacement,
    );
}

/// `stmxcsr [base + displacement]`.
pub(in crate::x86_64) fn store_mxcsr(asm: &mut NativeAssembler, base: u8, displacement: i32) {
    memory(
        asm,
        Opcode::new(false, &[0x0f, 0xae]),
        3,
        base,
        displacement,
    );
}

/// `call [base + displacement]`.
pub(in crate::x86_64) fn call_memory(asm: &mut NativeAssembler, base: u8, displacement: i32) {
    memory(asm, Opcode::new(false, &[0xff]), 2, base, displacement);
}

/// Group-1 arithmetic: the opcode extension of the immediate forms and the
/// row of the register forms.
#[derive(Clone, Copy)]
pub(in crate::x86_64) enum Arithmetic {
    Add = 0,
    Or = 1,
    AddWithCarry = 2,
    SubtractWithBorrow = 3,
    And = 4,
    Subtract = 5,
    Xor = 6,
    Compare = 7,
}

impl From<super::ir::Binary> for Arithmetic {
    fn from(operation: super::ir::Binary) -> Self {
        match operation {
            super::ir::Binary::Add => Self::Add,
            super::ir::Binary::Subtract => Self::Subtract,
            super::ir::Binary::And => Self::And,
            super::ir::Binary::Or => Self::Or,
            super::ir::Binary::Xor => Self::Xor,
        }
    }
}

/// `op reg, immediate` on 32 or 64 bits (`wide`), with a byte immediate when
/// the sign-extended value fits.
pub(in crate::x86_64) fn arithmetic_immediate(
    asm: &mut NativeAssembler,
    operation: Arithmetic,
    wide: bool,
    reg: u8,
    immediate: i32,
) {
    match i8::try_from(immediate) {
        Ok(short) => {
            registers(asm, Opcode::new(wide, &[0x83]), operation as u8, reg);
            asm.push(short as u8);
        }
        Err(_) => {
            registers(asm, Opcode::new(wide, &[0x81]), operation as u8, reg);
            asm.extend(immediate.to_le_bytes());
        }
    }
}

/// `op dest, source` on 32 or 64 bits (`wide`).
pub(in crate::x86_64) fn arithmetic(
    asm: &mut NativeAssembler,
    operation: Arithmetic,
    wide: bool,
    dest: u8,
    source: u8,
) {
    let opcode = [((operation as u8) << 3) | 1];
    registers(asm, Opcode::new(wide, &opcode), source, dest);
}

/// `test left, right` on the low `size` of both registers.
pub(in crate::x86_64) fn test(asm: &mut NativeAssembler, size: Size, left: u8, right: u8) {
    let opcode = match size {
        Size::Byte => Opcode {
            byte_registers: ByteRegisters::Both,
            ..Opcode::new(false, &[0x84])
        },
        Size::Word => Opcode {
            prefix: Some(0x66),
            ..Opcode::new(false, &[0x85])
        },
        Size::Dword => Opcode::new(false, &[0x85]),
        Size::Qword => Opcode::new(true, &[0x85]),
    };
    registers(asm, opcode, right, left);
}

/// `test r32, immediate`.
pub(in crate::x86_64) fn test_immediate(asm: &mut NativeAssembler, reg: u8, immediate: u32) {
    registers(asm, Opcode::new(false, &[0xf7]), 0, reg);
    asm.extend(immediate.to_le_bytes());
}

/// `mov dest, source` on 32 or 64 bits; the 32-bit form zero-extends.
pub(in crate::x86_64) fn move_register(
    asm: &mut NativeAssembler,
    wide: bool,
    dest: u8,
    source: u8,
) {
    registers(asm, Opcode::new(wide, &[0x89]), source, dest);
}

/// `movdqa dest, source` between vector registers.
pub(in crate::x86_64) fn move_vector(asm: &mut NativeAssembler, dest: u8, source: u8) {
    let opcode = Opcode {
        prefix: Some(0x66),
        ..MOVDQU
    };
    registers(asm, opcode, dest, source);
}

/// `bt reg, bit`, which copies the bit into CF.
pub(in crate::x86_64) fn bit_test(asm: &mut NativeAssembler, wide: bool, reg: u8, bit: u8) {
    registers(asm, Opcode::new(wide, &[0x0f, 0xba]), 4, reg);
    asm.push(bit);
}

/// x86 condition codes, numbered as the low nibble of Jcc, SETcc and CMOVcc.
#[derive(Clone, Copy)]
pub(in crate::x86_64) enum Condition {
    Overflow = 0,
    NotOverflow = 1,
    Below = 2,
    AboveOrEqual = 3,
    Equal = 4,
    NotEqual = 5,
    BelowOrEqual = 6,
    Above = 7,
    Sign = 8,
    NotSign = 9,
    Less = 12,
    GreaterOrEqual = 13,
    LessOrEqual = 14,
    Greater = 15,
}

/// `setcc reg` on the register's low byte.
pub(in crate::x86_64) fn set(asm: &mut NativeAssembler, condition: Condition, reg: u8) {
    let opcode = [0x0f, 0x90 | condition as u8];
    let opcode = Opcode {
        byte_registers: ByteRegisters::Rm,
        ..Opcode::new(false, &opcode)
    };
    registers(asm, opcode, 0, reg);
}

/// `setcc byte operand`.
pub(in crate::x86_64) fn set_memory(
    asm: &mut NativeAssembler,
    condition: Condition,
    operand: Address,
) {
    let opcode = [0x0f, 0x90 | condition as u8];
    instruction(asm, Opcode::new(false, &opcode), 0, operand);
}

/// `cmovcc dest, source` on 32 or 64 bits.
pub(in crate::x86_64) fn conditional_move(
    asm: &mut NativeAssembler,
    condition: Condition,
    wide: bool,
    dest: u8,
    source: u8,
) {
    let opcode = [0x0f, 0x40 | condition as u8];
    registers(asm, Opcode::new(wide, &opcode), dest, source);
}

/// Zero-extends the low `size` of `source` into the 32-bit `dest`, which
/// clears the upper half of the full register.
pub(in crate::x86_64) fn zero_extend(
    asm: &mut NativeAssembler,
    size: Extension,
    dest: u8,
    source: u8,
) {
    let opcode = match size {
        Extension::Byte => Opcode {
            byte_registers: ByteRegisters::Rm,
            ..Opcode::new(false, &[0x0f, 0xb6])
        },
        Extension::Word => Opcode::new(false, &[0x0f, 0xb7]),
        Extension::Dword => return move_register(asm, false, dest, source),
    };
    registers(asm, opcode, dest, source);
}

/// Sign-extends the low `size` of `source` into 32 or 64 bits (`wide`) of
/// `dest`.
pub(in crate::x86_64) fn sign_extend(
    asm: &mut NativeAssembler,
    size: Extension,
    wide: bool,
    dest: u8,
    source: u8,
) {
    let opcode = match size {
        Extension::Byte => Opcode {
            byte_registers: ByteRegisters::Rm,
            ..Opcode::new(wide, &[0x0f, 0xbe])
        },
        Extension::Word => Opcode::new(wide, &[0x0f, 0xbf]),
        Extension::Dword => {
            debug_assert!(wide, "movsxd extends into 64 bits");
            Opcode::new(true, &[0x63])
        }
    };
    registers(asm, opcode, dest, source);
}

/// The source width of a register extension.
#[derive(Clone, Copy)]
pub(in crate::x86_64) enum Extension {
    Byte,
    Word,
    Dword,
}

impl Extension {
    /// The extension from the low `bits` (8, 16 or 32) of a register.
    pub(in crate::x86_64) fn of(bits: u8) -> Self {
        match bits {
            8 => Self::Byte,
            16 => Self::Word,
            32 => Self::Dword,
            _ => unreachable!("register extension width"),
        }
    }
}

/// The group-2 opcode extension of `shift`.
fn shift_extension(shift: crate::a64::Shift) -> u8 {
    match shift {
        crate::a64::Shift::RotateRight => 1,
        crate::a64::Shift::Left => 4,
        crate::a64::Shift::Right => 5,
        crate::a64::Shift::SignedRight => 7,
    }
}

/// `shift reg, amount` on 32 or 64 bits.
pub(in crate::x86_64) fn shift_immediate(
    asm: &mut NativeAssembler,
    shift: crate::a64::Shift,
    wide: bool,
    reg: u8,
    amount: u8,
) {
    registers(asm, Opcode::new(wide, &[0xc1]), shift_extension(shift), reg);
    asm.push(amount);
}

/// `shift reg, cl` on 32 or 64 bits.
pub(in crate::x86_64) fn shift_count(
    asm: &mut NativeAssembler,
    shift: crate::a64::Shift,
    wide: bool,
    reg: u8,
) {
    registers(asm, Opcode::new(wide, &[0xd3]), shift_extension(shift), reg);
}

/// `lea dest, operand` on 32 or 64 bits.
pub(in crate::x86_64) fn load_address(
    asm: &mut NativeAssembler,
    wide: bool,
    dest: u8,
    operand: Address,
) {
    instruction(asm, Opcode::new(wide, &[0x8d]), dest, operand);
}

/// `imul dest, source` on 32 or 64 bits.
pub(in crate::x86_64) fn multiply(asm: &mut NativeAssembler, wide: bool, dest: u8, source: u8) {
    registers(asm, Opcode::new(wide, &[0x0f, 0xaf]), dest, source);
}

/// `imul dest, source, immediate` on 32 or 64 bits, with a byte immediate
/// when it fits.
pub(in crate::x86_64) fn multiply_immediate(
    asm: &mut NativeAssembler,
    wide: bool,
    dest: u8,
    source: u8,
    immediate: i32,
) {
    match i8::try_from(immediate) {
        Ok(short) => {
            registers(asm, Opcode::new(wide, &[0x6b]), dest, source);
            asm.push(short as u8);
        }
        Err(_) => {
            registers(asm, Opcode::new(wide, &[0x69]), dest, source);
            asm.extend(immediate.to_le_bytes());
        }
    }
}

/// Group-3 operations on one register, numbered by opcode extension.
#[derive(Clone, Copy)]
pub(in crate::x86_64) enum Unary {
    Negate = 3,
    Divide = 6,
    SignedDivide = 7,
}

/// `op reg` on 32 or 64 bits.
pub(in crate::x86_64) fn unary(asm: &mut NativeAssembler, operation: Unary, wide: bool, reg: u8) {
    registers(asm, Opcode::new(wide, &[0xf7]), operation as u8, reg);
}

/// `bsr dest, source` on 32 or 64 bits.
pub(in crate::x86_64) fn bit_scan_reverse(
    asm: &mut NativeAssembler,
    wide: bool,
    dest: u8,
    source: u8,
) {
    registers(asm, Opcode::new(wide, &[0x0f, 0xbd]), dest, source);
}

/// `bswap reg` on 32 or 64 bits.
pub(in crate::x86_64) fn byte_swap(asm: &mut NativeAssembler, wide: bool, reg: u8) {
    opcode_register_rex(asm, wide, reg);
    asm.extend([0x0f, 0xc8 | (reg & 7)]);
}

/// `ucomiss left, right`, or `ucomisd` for `double`.
pub(in crate::x86_64) fn compare_scalar(
    asm: &mut NativeAssembler,
    double: bool,
    left: u8,
    right: u8,
) {
    let opcode = Opcode {
        prefix: double.then_some(0x66),
        ..Opcode::new(false, &[0x0f, 0x2e])
    };
    registers(asm, opcode, left, right);
}

/// `cvtss2si dest, source`, or `cvtsd2si` for `double`, into 32 or 64 bits.
pub(in crate::x86_64) fn convert_to_integer(
    asm: &mut NativeAssembler,
    double: bool,
    wide: bool,
    dest: u8,
    source: u8,
) {
    let opcode = Opcode {
        prefix: Some(if double { 0xf2 } else { 0xf3 }),
        ..Opcode::new(wide, &[0x0f, 0x2d])
    };
    registers(asm, opcode, dest, source);
}

/// `crc32 crc, data` on the low `size` of `data`.
/// The operand-size prefix precedes F2.
pub(in crate::x86_64) fn crc32(asm: &mut NativeAssembler, size: Extension, crc: u8, data: u8) {
    if let Extension::Word = size {
        asm.push(0x66);
    }
    let opcode = Opcode {
        prefix: Some(0xf2),
        ..match size {
            Extension::Byte => Opcode {
                byte_registers: ByteRegisters::Rm,
                ..Opcode::new(false, &[0x0f, 0x38, 0xf0])
            },
            Extension::Word | Extension::Dword => Opcode::new(false, &[0x0f, 0x38, 0xf1]),
        }
    };
    registers(asm, opcode, crc, data);
}

/// The segment of a memory operand.
#[derive(Clone, Copy)]
pub(in crate::x86_64) enum Segment {
    Default,
    /// GS, which addresses guest memory.
    Guest,
}
impl Segment {
    fn emit(self, asm: &mut NativeAssembler) {
        if let Self::Guest = self {
            asm.push(0x65);
        }
    }
}

/// A read-modify-write of memory that LOCK makes atomic.
#[derive(Clone, Copy)]
pub(in crate::x86_64) enum Locked {
    /// `xadd`: adds the register to memory and returns the prior value in it.
    ExchangeAdd,
    /// `xchg`: swaps the register with memory.
    Exchange,
    /// `cmpxchg`: stores the register if memory equals the accumulator, and
    /// otherwise loads memory into the accumulator.
    CompareExchange,
    /// `add`, `or`, `and` or `xor` of the register into memory.
    Arithmetic(Arithmetic),
}

/// `lock operation size segment:[pointer], reg`. LOCK precedes the segment
/// override and the operand-size prefix.
pub(in crate::x86_64) fn locked(
    asm: &mut NativeAssembler,
    operation: Locked,
    size: Size,
    segment: Segment,
    pointer: u8,
    reg: u8,
) {
    let row = match operation {
        Locked::Arithmetic(operation) => (operation as u8) << 3,
        _ => 0,
    };
    let arithmetic = [row, row | 1];
    let opcode = match operation {
        Locked::ExchangeAdd => size.register_opcode(&[0x0f, 0xc0], &[0x0f, 0xc1]),
        Locked::Exchange => size.register_opcode(&[0x86], &[0x87]),
        Locked::CompareExchange => size.register_opcode(&[0x0f, 0xb0], &[0x0f, 0xb1]),
        Locked::Arithmetic(_) => size.register_opcode(&arithmetic[..1], &arithmetic[1..]),
    };
    asm.push(LOCK);
    segment.emit(asm);
    memory(asm, opcode, reg, pointer, 0);
}

const LOCK: u8 = 0xf0;

/// `mov r32, immediate`, which zero-extends into the full register.
pub(in crate::x86_64) fn move_immediate32(asm: &mut NativeAssembler, reg: u8, immediate: u32) {
    opcode_register_rex(asm, false, reg);
    asm.push(0xb8 | (reg & 7));
    asm.extend(immediate.to_le_bytes());
}

/// `mov r64, immediate` with the full 64-bit immediate.
fn move_immediate64(asm: &mut NativeAssembler, reg: u8, immediate: u64) {
    opcode_register_rex(asm, true, reg);
    asm.push(0xb8 | (reg & 7));
    asm.extend(immediate.to_le_bytes());
}

/// Stores the guest address `value` to `[base + displacement]`: a
/// sign-extended immediate when it fits, otherwise through `scratch`.
pub(in crate::x86_64) fn store_address(
    asm: &mut NativeAssembler,
    base: u8,
    displacement: i32,
    value: u64,
    scratch: u8,
) {
    match i32::try_from(value as i64) {
        Ok(immediate) => store_immediate(asm, Size::Qword, base, displacement, immediate),
        Err(_) => {
            move_immediate64(asm, scratch, value);
            store(asm, Size::Qword, base, displacement, scratch);
        }
    }
}

/// `xor r32, r32`, which clears the full register.
pub(in crate::x86_64) fn zero(asm: &mut NativeAssembler, reg: u8) {
    arithmetic(asm, Arithmetic::Xor, false, reg, reg);
}

fn stack(asm: &mut NativeAssembler, extension: u8, size: u32) {
    asm.push(0x48);
    if let Ok(short) = i8::try_from(size) {
        asm.push(0x83);
        asm.push(0xc0 | (extension << 3) | RSP);
        asm.push(short as u8);
    } else {
        asm.push(0x81);
        asm.push(0xc0 | (extension << 3) | RSP);
        asm.extend((size as i32).to_le_bytes());
    }
}

/// `sub rsp, size`, with a byte immediate when it fits.
pub(in crate::x86_64) fn reserve_stack(asm: &mut NativeAssembler, size: u32) {
    stack(asm, 5, size);
}

/// `add rsp, size`, with a byte immediate when it fits.
pub(in crate::x86_64) fn release_stack(asm: &mut NativeAssembler, size: u32) {
    stack(asm, 0, size);
}

#[cfg(all(test, target_os = "linux"))]
mod guest_access_faults;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_byte_registers_four_to_seven_need_empty_rex() {
        const RBP: u8 = 5;
        const RSI: u8 = 6;
        const RDI: u8 = 7;
        let field = Address::based(RDI, 0x54);
        let encode = |emit: &dyn Fn(&mut NativeAssembler)| {
            let mut asm = NativeAssembler::new(0);
            emit(&mut asm);
            asm.finalize().unwrap()
        };
        // mov [rdi+0x54], sil needs REX to name SIL; the wider forms need none.
        assert_eq!(
            encode(&|asm| store_to(asm, Size::Byte, field, RSI)),
            [0x40, 0x88, 0x77, 0x54]
        );
        assert_eq!(
            encode(&|asm| store_to(asm, Size::Dword, field, RSI)),
            [0x89, 0x77, 0x54]
        );
        assert_eq!(
            encode(&|asm| arithmetic_store(asm, Arithmetic::Add, Size::Dword, field, RBP)),
            [0x01, 0x6f, 0x54]
        );
        assert_eq!(
            encode(&|asm| arithmetic_load(asm, Arithmetic::Add, Size::Word, RSI, field)),
            [0x66, 0x03, 0x77, 0x54]
        );
    }
}
