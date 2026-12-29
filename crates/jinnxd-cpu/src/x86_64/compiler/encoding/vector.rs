//! Legacy SSE and VEX encodings of one opcode entry: one opcode serves both forms and the emitter
//! chooses the encoding. VEX uses the two-byte form whenever REX.W, REX.X and REX.B are clear and
//! the opcode map is 0F, and the three-byte form otherwise.
use super::{super::super::NativeAssembler, Address, Opcode, instruction, registers};
use dynasmrt::DynasmApi;

/// An SSE opcode: mandatory prefix, opcode bytes and the operand width bit
/// (REX.W or VEX.W).
#[derive(Clone, Copy)]
pub(in crate::x86_64) struct Sse {
    prefix: Option<u8>,
    bytes: &'static [u8],
    wide: bool,
}
impl Sse {
    pub(super) const fn new(prefix: Option<u8>, bytes: &'static [u8]) -> Self {
        Self {
            prefix,
            bytes,
            wide: false,
        }
    }
    /// The same opcode with REX.W or VEX.W set.
    pub(in crate::x86_64) const fn wide(self) -> Self {
        Self { wide: true, ..self }
    }
    /// The same opcode with REX.W or VEX.W set when `wide`.
    pub(in crate::x86_64) const fn wide_if(self, wide: bool) -> Self {
        Self {
            wide: self.wide || wide,
            ..self
        }
    }
    fn legacy(self) -> Opcode<'static> {
        Opcode {
            prefix: self.prefix,
            ..Opcode::new(self.wide, self.bytes)
        }
    }
}

/// An SSE shift by an immediate: the opcode and its ModRM extension.
#[derive(Clone, Copy)]
pub(in crate::x86_64) struct SseShift {
    opcode: Sse,
    extension: u8,
}
impl SseShift {
    pub(super) const fn new(prefix: Option<u8>, bytes: &'static [u8], extension: u8) -> Self {
        Self {
            opcode: Sse::new(prefix, bytes),
            extension,
        }
    }
}

/// `op reg, rm` in the legacy encoding; either operand is a vector or a
/// general register as the opcode defines.
pub(in crate::x86_64) fn sse(asm: &mut NativeAssembler, operation: Sse, reg: u8, rm: u8) {
    registers(asm, operation.legacy(), reg, rm);
}

/// `op reg, rm, immediate` in the legacy encoding.
pub(in crate::x86_64) fn sse_immediate(
    asm: &mut NativeAssembler,
    operation: Sse,
    reg: u8,
    rm: u8,
    immediate: u8,
) {
    registers(asm, operation.legacy(), reg, rm);
    asm.push(immediate);
}

/// `op reg, operand` in the legacy encoding; the opcode defines whether the
/// memory operand is the source or the destination.
pub(in crate::x86_64) fn sse_memory(
    asm: &mut NativeAssembler,
    operation: Sse,
    reg: u8,
    operand: Address,
) {
    instruction(asm, operation.legacy(), reg, operand);
}

/// `op vector, amount` in the legacy encoding.
pub(in crate::x86_64) fn sse_shift(
    asm: &mut NativeAssembler,
    operation: SseShift,
    vector: u8,
    amount: u8,
) {
    registers(asm, operation.opcode.legacy(), operation.extension, vector);
    asm.push(amount);
}

/// The VEX prefix, opcode and register ModRM for `reg`, the VEX.vvvv
/// register `source` (0 encodes the unused field) and `rm`.
fn encode(asm: &mut NativeAssembler, operation: Sse, reg: u8, source: u8, rm: u8) {
    let (map, opcode) = match *operation.bytes {
        [0x0f, 0x38, opcode] => (2, opcode),
        [0x0f, 0x3a, opcode] => (3, opcode),
        [0x0f, opcode] => (1, opcode),
        _ => unreachable!("VEX opcode map"),
    };
    let pp = match operation.prefix {
        None => 0,
        Some(0x66) => 1,
        Some(0xf3) => 2,
        Some(0xf2) => 3,
        Some(_) => unreachable!("VEX mandatory prefix"),
    };
    let inverted_r = u8::from(reg & 8 == 0) << 7;
    let tail = ((!source & 15) << 3) | pp;
    if !operation.wide && rm & 8 == 0 && map == 1 {
        asm.extend([0xc5, inverted_r | tail]);
    } else {
        let inverted_xb = 0x40 | (u8::from(rm & 8 == 0) << 5);
        asm.extend([
            0xc4,
            inverted_r | inverted_xb | map,
            (u8::from(operation.wide) << 7) | tail,
        ]);
    }
    asm.extend([opcode, 0xc0 | ((reg & 7) << 3) | (rm & 7)]);
}

/// `op reg, source, rm` in the VEX encoding.
pub(in crate::x86_64) fn vex(
    asm: &mut NativeAssembler,
    operation: Sse,
    reg: u8,
    source: u8,
    rm: u8,
) {
    encode(asm, operation, reg, source, rm);
}

/// `op reg, source, rm, immediate` in the VEX encoding.
pub(in crate::x86_64) fn vex_immediate(
    asm: &mut NativeAssembler,
    operation: Sse,
    reg: u8,
    source: u8,
    rm: u8,
    immediate: u8,
) {
    encode(asm, operation, reg, source, rm);
    asm.push(immediate);
}

/// `op reg, rm` in the VEX encoding, without a VEX.vvvv operand.
pub(in crate::x86_64) fn vex_unary(asm: &mut NativeAssembler, operation: Sse, reg: u8, rm: u8) {
    encode(asm, operation, reg, 0, rm);
}

/// `op reg, rm, immediate` in the VEX encoding, without a VEX.vvvv operand.
pub(in crate::x86_64) fn vex_unary_immediate(
    asm: &mut NativeAssembler,
    operation: Sse,
    reg: u8,
    rm: u8,
    immediate: u8,
) {
    encode(asm, operation, reg, 0, rm);
    asm.push(immediate);
}

/// `op destination, source, amount` in the VEX encoding: the destination is
/// VEX.vvvv and the ModRM reg field holds the extension.
pub(in crate::x86_64) fn vex_shift(
    asm: &mut NativeAssembler,
    operation: SseShift,
    destination: u8,
    source: u8,
    amount: u8,
) {
    encode(
        asm,
        operation.opcode,
        operation.extension,
        destination,
        source,
    );
    asm.push(amount);
}
