//! Encodes Turing macro (MME64) instruction groups with the field layout of
//! NVIDIA's MME64 notes: three words, high bits first.

/// Registers and sources, by encoding.
pub const ZERO: u32 = 24;
pub const IMMED: u32 = 25;
pub const IMMEDPAIR: u32 = 26;
pub const IMMED32: u32 = 27;
pub const LOAD0: u32 = 28;
pub const LOAD1: u32 = 29;

/// The ALU operations the tests use, by encoding.
pub const ADD: u32 = 0;
pub const ADDC: u32 = 1;
pub const SUB: u32 = 2;
pub const SUBB: u32 = 3;
pub const MUL: u32 = 4;
pub const MULH: u32 = 5;
pub const MULU: u32 = 6;
pub const EXTENDED: u32 = 7;
pub const CLZ: u32 = 8;
pub const SRA: u32 = 11;
pub const MERGE: u32 = 16;
pub const SLT: u32 = 17;
pub const SLTU: u32 = 18;
pub const SLE: u32 = 19;
pub const STATE: u32 = 22;
pub const LOOP: u32 = 23;
pub const JAL: u32 = 24;
pub const BLT: u32 = 25;
pub const BLTU: u32 = 26;
pub const BLE: u32 = 27;
pub const BLEU: u32 = 28;
pub const BEQ: u32 = 29;
pub const DREAD: u32 = 30;
pub const DWRITE: u32 = 31;

/// Output operands, by encoding.
pub const OUT_ALU0: u32 = 1;
pub const OUT_ALU1: u32 = 2;
pub const OUT_LOAD0: u32 = 3;
pub const OUT_LOAD1: u32 = 4;
pub const OUT_IMMED0: u32 = 5;
pub const OUT_IMMED1: u32 = 6;
pub const OUT_IMMEDHIGH0: u32 = 8;
pub const OUT_IMMEDHIGH1: u32 = 9;
pub const OUT_IMMED32: u32 = 10;

#[derive(Clone, Copy)]
pub struct Alu {
    pub op: u32,
    pub dst: u32,
    pub src: [u32; 2],
}

/// `ADD ZERO, ZERO, ZERO`, which changes nothing but the carry.
pub const NOP: Alu = Alu {
    op: ADD,
    dst: ZERO,
    src: [ZERO, ZERO],
};

pub const fn alu(op: u32, dst: u32, src0: u32, src1: u32) -> Alu {
    Alu {
        op,
        dst,
        src: [src0, src1],
    }
}

#[derive(Clone, Copy)]
pub struct Group {
    pub end_next: bool,
    pub mode: u32,
    pub predicate: u32,
    pub alu: [Alu; 2],
    pub imm: [u16; 2],
    /// Each output's method and emit operands.
    pub out: [(u32, u32); 2],
}

/// A group that does nothing.
pub const GROUP: Group = Group {
    end_next: false,
    mode: 0,
    predicate: ZERO,
    alu: [NOP; 2],
    imm: [0; 2],
    out: [(0, 0); 2],
};

impl Group {
    pub fn encode(self) -> [u32; 3] {
        let mut bits = u128::from(self.end_next) | u128::from(self.mode) << 1;
        bits |= u128::from(self.predicate) << 5;
        for (index, (alu, imm)) in self.alu.iter().zip(self.imm).enumerate() {
            let base = 10 + 36 * index as u32;
            bits |= u128::from(alu.op) << base
                | u128::from(alu.dst) << (base + 5)
                | u128::from(alu.src[0]) << (base + 10)
                | u128::from(alu.src[1]) << (base + 15)
                | u128::from(imm) << (base + 20);
        }
        for (index, (method, emit)) in self.out.iter().enumerate() {
            let base = 82 + 7 * index as u32;
            bits |= u128::from(*method) << base | u128::from(*emit) << (base + 3);
        }
        [(bits >> 64) as u32, (bits >> 32) as u32, bits as u32]
    }
}

/// A group that emits the value of `source` to byte offset `offset`
/// through ALU 0 and output 0.
pub fn emit(offset: u32, source: u32) -> Group {
    Group {
        alu: [alu(ADD, ZERO, source, ZERO), NOP],
        imm: [0, (offset / 4) as u16],
        out: [(OUT_IMMED1, OUT_ALU0), (0, 0)],
        ..GROUP
    }
}

/// The program's words, ending after its last group.
pub fn program(groups: &[Group]) -> Vec<u32> {
    let mut groups = groups.to_vec();
    if let Some(last) = groups.last_mut() {
        last.end_next = true;
    }
    groups.push(GROUP);
    groups.into_iter().flat_map(Group::encode).collect()
}

/// A group that sends the 16-bit `value` to byte offset `offset`.
pub fn send(offset: u32, value: u16) -> Group {
    Group {
        imm: [value, (offset / 4) as u16],
        out: [(OUT_IMMED1, OUT_IMMED0), (0, 0)],
        ..GROUP
    }
}
