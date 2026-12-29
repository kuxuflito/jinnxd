//! The jump table a `BRX` reads its register from.
//!
//! The guest compiler loads the branch register with `LDC` from a table in
//! the compiler constant bank, indexed by a value times four, and bounds the
//! value before the load: with a mask (`LOP3.LUT` with an immediate), an
//! unsigned minimum with an immediate (`IMNMX.U32`) or an unsigned
//! comparison whose result branches around the table. A `BRXU` follows the
//! same sequence on the uniform datapath: `ULDC` with a uniform index,
//! `USHF.L.U32` by two and a `ULOP3.LUT` mask or an unsigned minimum by
//! `UISETP.LT.U32` and `USEL` with an immediate or a constant register.
//! Discovery walks back from the branch, checking that each value comes from
//! the expected step without intervening writes. The walk reads each
//! instruction's register writes from its lowering or decoded destinations.
//! The steps up to the load fall through to one another. Between the load
//! and the branch the compiler may place forward branches that rejoin before
//! the branch, such as an `if` around unrelated work; the walk crosses them
//! and counts the writes of every instruction in between, whichever path
//! runs it. Discovery checks the edges into that stretch once every edge is
//! known.
//!
//! The branch reads its register and the next as one 64-bit offset; the
//! compiler fills the high register from the loaded word with
//! `SHF.R.S32.HI` before the branch. Only the last write to the high
//! register before the branch decides the offset: once the walk meets an
//! unguarded extension that no jump bypasses, earlier writes are
//! overwritten on every path. A write the branch can see must be that sign
//! extension, or a move of zero where no table word is negative; any other
//! stops the walk. A high register the stretch does not write is taken as
//! the sign extension.
use super::Context;
use super::INSTRUCTION_BYTES;
use super::decode::{Decoded, Instruction};
use super::fields::Fields;
use crate::COMPILER_CONSTANT_BANK;
use crate::ir::Register;

/// The most entries a table may have.
pub(super) const MAX_ENTRIES: u32 = 1024;
const ZERO_REGISTER: u32 = 255;
const TRUE_PREDICATE: u32 = 7;

/// A table of `entries` words from byte `offset` of the compiler constant
/// bank, and the instructions its bound depends on.
pub(super) struct Table {
    pub(super) offset: u32,
    pub(super) entries: u32,
    pub(super) proof: Proof,
    /// Whether the high register of the branch pair is set to zero between
    /// the load and the branch, so the table words must not be negative.
    pub(super) zero_extended: bool,
}

/// Where the proof of a table's bound lies. Control must reach the load
/// from `bound` by falling through. After the load, control may enter an
/// instruction up to and including the branch only by a forward jump from
/// after the load.
#[derive(Clone, Copy)]
pub(super) struct Proof {
    /// The first instruction the proof depends on.
    pub(super) bound: u64,
    /// The load of the branch register from the table.
    pub(super) load: u64,
}

/// The value the walk follows back from the branch.
#[derive(Clone, Copy)]
enum Step {
    /// The branch register, which an `LDC` from the table loads.
    Load(u32),
    /// The table byte index, the bounded value times four.
    Index { register: u32, offset: u32 },
    /// The bounded value.
    Bound { register: u32, offset: u32 },
    /// The bounded value after a branch taken on `predicate`, which an
    /// unsigned comparison of the value sets.
    Comparison {
        predicate: u32,
        register: u32,
        offset: u32,
    },
    /// The value a uniform minimum selects from, before the comparison
    /// that sets its predicate.
    Minimum { minimum: Minimum, offset: u32 },
    /// The two operands of a register minimum before their definitions.
    ConstantBound {
        candidates: [Option<Register>; 2],
        offset: u32,
    },
}

impl Step {
    /// Skips an instruction if at least one possible proof of the bound
    /// survives its writes.
    fn skip(self, written: &[Register], uniform: bool) -> Option<Self> {
        let (register, predicate) = match self {
            Self::Load(register) | Self::Index { register, .. } | Self::Bound { register, .. } => {
                (register, None)
            }
            Self::Comparison {
                predicate,
                register,
                ..
            } => (register, Some(predicate)),
            Self::Minimum { minimum, .. } => {
                if let MinimumOperand::Register(right) = minimum.right
                    && written.contains(&Register::Uniform(right))
                {
                    return None;
                }
                (minimum.left, Some(minimum.predicate))
            }
            Self::ConstantBound { candidates, offset } => {
                let candidates = candidates
                    .map(|candidate| candidate.filter(|register| !written.contains(register)));
                return candidates
                    .iter()
                    .any(Option::is_some)
                    .then_some(Self::ConstantBound { candidates, offset });
            }
        };
        let (followed, predicate) = if uniform {
            (
                Register::Uniform(register as u8),
                predicate.map(|predicate| Register::UniformPredicate(predicate as u8)),
            )
        } else {
            (
                Register::Gpr(register as u8),
                predicate.map(|predicate| Register::Predicate(predicate as u8)),
            )
        };
        (!written
            .iter()
            .any(|&written| written == followed || Some(written) == predicate))
        .then_some(self)
    }
}

/// Finds the table of the `BRX` at `branch` that reads `register`, given the
/// discovered instruction and its words at each address and whether a jump
/// enters an address, or none where the walk must stop.
pub(super) fn find<'a>(
    instruction: impl Fn(u64) -> Option<(&'a Decoded, [u64; 2])>,
    entered: impl Fn(u64) -> bool,
    context: Context<'_>,
    branch: u64,
    register: Register,
) -> Option<Table> {
    let (register, uniform) = match register {
        Register::Gpr(index) => (index, false),
        Register::Uniform(index) => (index, true),
        _ => return None,
    };
    let file = if uniform { &UNIFORM } else { &ORDINARY };
    let mut step = Step::Load(register.into());
    let high = register.checked_add(1)?;
    let high_register = if uniform {
        Register::Uniform(high)
    } else {
        Register::Gpr(high)
    };
    let mut zero_extended = false;
    // Whether an extension the walk has passed writes the high register on
    // every path to the branch, after any write the walk meets from here.
    let mut high_overwritten = false;
    // Whether a jump enters, or may enter, an instruction after the current
    // one, through the branch.
    let mut joined = false;
    let mut table_load = None;
    let mut address = branch;
    // Each step moves back one instruction. The walk ends at the start of
    // the program or where `instruction` returns none.
    loop {
        // Past the load, the walk follows only instructions that fall
        // through to the next.
        let reached_load = table_load.is_some();
        let entry = entered(address);
        if reached_load && entry {
            return None;
        }
        joined |= entry;
        address = address.checked_sub(INSTRUCTION_BYTES)?;
        let (decoded, words) = instruction(address)?;
        let fields = &mut Fields::new(words);
        let unguarded = decoded.guard.is_constant(true)
            && match decoded.instruction {
                Instruction::Branch { condition, .. } | Instruction::Exit { condition } => {
                    condition.is_constant(true)
                }
                _ => true,
            };
        let written = match &decoded.instruction {
            // Control cannot fall through these, and a call's callee may
            // write anything.
            Instruction::Call { .. } => return None,
            // Between the load and the branch, the edges these leave are
            // checked once discovery is complete.
            Instruction::Branch { .. } | Instruction::Exit { .. } | Instruction::Kill
                if !reached_load =>
            {
                Vec::new()
            }
            Instruction::Branch { .. }
            | Instruction::Exit { .. }
            | Instruction::Kill
            | Instruction::Return { .. }
            | Instruction::IndirectBranch { .. }
                if unguarded =>
            {
                return None;
            }
            Instruction::Operation(operation) => operation.written(context)?,
            _ => Vec::new(),
        };
        if matches!(decoded.instruction, Instruction::IndirectBranch { .. }) {
            // Discovery may find its targets after this walk, so it may
            // jump past any instruction the walk has passed.
            joined = true;
            high_overwritten = false;
        }
        if !reached_load && !high_overwritten && written.contains(&high_register) {
            match extension(fields, file, register.into())? {
                Extension::Sign => {}
                Extension::Zero => zero_extended = true,
            }
            high_overwritten = unguarded && !joined;
        }
        let found = match step {
            Step::Load(register) => load(fields, file, register),
            Step::Index { register, offset } => index(fields, file, register, offset),
            Step::Bound { register, offset } => bound(fields, file, register, offset, address),
            Step::Comparison {
                predicate,
                register,
                offset,
            } => comparison(fields, predicate, register, offset, address),
            Step::Minimum { minimum, offset } => minimum.comparison(fields, offset, address),
            Step::ConstantBound { candidates, offset } => {
                constant_bound(fields, candidates, offset, address)
            }
        };
        step = match found {
            Match::Table {
                offset,
                entries,
                bound,
            } => {
                return Some(Table {
                    offset,
                    entries,
                    proof: Proof {
                        bound,
                        load: table_load?,
                    },
                    zero_extended,
                });
            }
            Match::Step(next) => {
                if matches!(step, Step::Load(_)) {
                    table_load = Some(address);
                }
                next
            }
            Match::Other => step.skip(&written, uniform)?,
        };
    }
}

enum Match {
    /// The instruction completes the table, bounded by the instruction at
    /// `bound`.
    Table {
        offset: u32,
        entries: u32,
        bound: u64,
    },
    /// The instruction is the expected step and the walk follows `Step`.
    Step(Step),
    /// The instruction is not part of the sequence.
    Other,
}

/// How a write to the high register of the branch pair extends the loaded
/// word.
enum Extension {
    Sign,
    Zero,
}

/// The extension an instruction writing the high register of the pair of
/// `register` makes: `SHF.R.S32.HI h, RZ, 0x1f, r` or `MOV h, 0x0`, or their
/// uniform forms. A guarded write may be skipped, which leaves the high
/// register as an earlier write set it, or as it was before the load.
fn extension(fields: &mut Fields, file: &File, register: u32) -> Option<Extension> {
    let code = opcode(fields);
    let sign = code == file.shift
        && fields.get(24..32) == file.zero
        && fields.get(32..64) == 31
        && fields.get(64..72) == register
        && fields.get(72..96) == file.sign_modes;
    let zero = code == file.move_immediate
        && fields.get(32..64) == 0
        && fields.get(72..96) == file.move_modes;
    if sign {
        Some(Extension::Sign)
    } else if zero {
        Some(Extension::Zero)
    } else {
        None
    }
}

/// The encodings of one register file's steps.
struct File {
    load: u32,
    load_modes: u32,
    shift: u32,
    shift_modes: u32,
    mask: u32,
    mask_modes: u32,
    zero: u32,
    /// The modes of `SHF.R.S32.HI` with an immediate shift.
    sign_modes: u32,
    move_immediate: u32,
    /// The modes of a move of a whole immediate word.
    move_modes: u32,
    /// The ordinary file, which also scales with `IMAD.SHL` and bounds with
    /// `IMNMX` or a comparison a branch tests; the walk takes no uniform
    /// form of those.
    ordinary: bool,
}

const ORDINARY: File = File {
    load: LDC,
    load_modes: 0x8,
    shift: SHF_IMMEDIATE,
    shift_modes: 0x6,
    mask: LOP3_IMMEDIATE,
    mask_modes: 0x078ec0,
    zero: ZERO_REGISTER,
    sign_modes: 0x114,
    move_immediate: MOV_IMMEDIATE,
    move_modes: 0xf,
    ordinary: true,
};

/// `ULDC`, `USHF`, `ULOP3.LUT` with no predicate result and `UMOV`; each sets
/// bit 91.
const UNIFORM: File = File {
    load: ULDC_INDEXED,
    load_modes: 0x08_0008,
    shift: USHF_IMMEDIATE,
    shift_modes: 0x08_0006,
    mask: ULOP3_IMMEDIATE,
    mask_modes: 0x0f8ec0,
    zero: ZERO_UNIFORM,
    sign_modes: 0x08_0114,
    move_immediate: UMOV_IMMEDIATE,
    move_modes: 0x08_0000,
    ordinary: false,
};

fn load(fields: &mut Fields, file: &File, register: u32) -> Match {
    if opcode(fields) != file.load || destination(fields) != register {
        return Match::Other;
    }
    // An unguarded 32-bit load from the compiler constant bank, without
    // addressing modes.
    let plain = unguarded(fields)
        && fields.get(32..38) == 0
        && fields.get(54..59) == COMPILER_CONSTANT_BANK
        && fields.get(72..96) == file.load_modes;
    match u32::try_from(fields.signed(38..54)) {
        Ok(offset) if plain => Match::Step(Step::Index {
            register: fields.get(24..32),
            offset,
        }),
        _ => Match::Other,
    }
}

fn index(fields: &mut Fields, file: &File, register: u32, offset: u32) -> Match {
    // `IMAD.SHL.U32 x, y, 4, RZ` or `SHF.L.U32 x, y, 2, RZ`, or
    // `USHF.L.U32 x, y, 2, URZ`.
    let code = opcode(fields);
    let times_four = if code == file.shift {
        fields.get(32..64) == 2 && fields.get(72..96) == file.shift_modes
    } else {
        code == IMAD_IMMEDIATE
            && file.ordinary
            && fields.get(32..64) == 4
            && fields.get(72..96) == 0x078e00
    };
    if times_four
        && destination(fields) == register
        && unguarded(fields)
        && fields.get(64..72) == file.zero
    {
        Match::Step(Step::Bound {
            register: fields.get(24..32),
            offset,
        })
    } else {
        Match::Other
    }
}

fn bound(fields: &mut Fields, file: &File, register: u32, offset: u32, address: u64) -> Match {
    let code = opcode(fields);
    // `LOP3.LUT y, z, mask, RZ, 0xc0, !PT`: `z & mask`, with a mask of
    // low bits so that every value below `mask + 1` occurs.
    if code == file.mask && destination(fields) == register {
        let mask = fields.get(32..64);
        let and = unguarded(fields)
            && fields.get(64..72) == file.zero
            && fields.get(72..96) == file.mask_modes
            && mask & mask.wrapping_add(1) == 0;
        return match mask.checked_add(1) {
            Some(entries) if and => table(offset, entries, address),
            _ => Match::Other,
        };
    }
    // `IMNMX.U32 y, z, limit, PT` or a `USEL` after a comparison computes
    // the unsigned minimum, so the index cannot exceed the limit.
    if !file.ordinary {
        return match Minimum::select(fields, register) {
            Some(minimum) => Match::Step(Step::Minimum { minimum, offset }),
            None => Match::Other,
        };
    }
    if code == IMNMX_IMMEDIATE && destination(fields) == register {
        let minimum = unguarded(fields) && fields.get(72..96) == 0x038000;
        return match fields.get(32..64).checked_add(1) {
            Some(entries) if minimum => table(offset, entries, address),
            _ => Match::Other,
        };
    }
    // `@P BRA` leaves the fall-through path when P is set. A branch with a
    // condition predicate other than `PT` leaves it only when that holds
    // too, so it bounds nothing.
    if code == BRA {
        let guard = fields.get(12..16);
        let predicate = guard & 7;
        let unconditioned = fields.get(87..91) == TRUE_PREDICATE;
        if predicate != TRUE_PREDICATE && guard & 8 == 0 && unconditioned {
            return Match::Step(Step::Comparison {
                predicate,
                register,
                offset,
            });
        }
    }
    Match::Other
}

fn comparison(
    fields: &mut Fields,
    predicate: u32,
    register: u32,
    offset: u32,
    address: u64,
) -> Match {
    if opcode(fields) != ISETP_IMMEDIATE {
        return Match::Other;
    }
    // `ISETP.GT.U32.AND P, PT, y, N, PT` or `ISETP.GE.U32.AND`, alone.
    let alone = unguarded(fields)
        && fields.get(24..32) == register
        && fields.get(64..68) == 0
        && fields.get(68..72) == TRUE_PREDICATE
        && fields.get(72..76) == 0
        && fields.get(81..84) == predicate
        && fields.get(84..87) == TRUE_PREDICATE
        && fields.get(87..91) == TRUE_PREDICATE;
    let limit = fields.get(32..64);
    let entries = match fields.get(76..79) {
        GREATER => limit.checked_add(1),
        GREATER_OR_EQUAL => Some(limit),
        _ => None,
    };
    match entries {
        Some(entries) if alone => table(offset, entries, address),
        _ => Match::Other,
    }
}

/// `USEL` selects one of the two operands of a uniform unsigned comparison.
#[derive(Clone, Copy)]
struct Minimum {
    /// The uniform predicate the selection reads, complemented when
    /// `inverted`.
    predicate: u32,
    inverted: bool,
    left: u32,
    right: MinimumOperand,
}

#[derive(Clone, Copy)]
enum MinimumOperand {
    Immediate(u32),
    Register(u8),
}

impl Minimum {
    /// The selection of the minimum into `register`. A selection on `UPT`
    /// never takes the limit, so it bounds nothing.
    fn select(fields: &mut Fields, register: u32) -> Option<Self> {
        let right = match opcode(fields) {
            USEL_IMMEDIATE => MinimumOperand::Immediate(fields.get(32..64)),
            USEL_REGISTER => MinimumOperand::Register(fields.uniform(32)?),
            _ => return None,
        };
        let plain = destination(fields) == register
            && unguarded(fields)
            && fields.get(64..87) == 0
            && fields.get(87..90) != TRUE_PREDICATE
            && fields.bit(91);
        plain.then(|| Self {
            predicate: fields.get(87..90),
            inverted: fields.bit(90),
            left: fields.get(24..32),
            right,
        })
    }

    /// The comparison that makes the selection choose the smaller operand.
    fn comparison(&self, fields: &mut Fields, offset: u32, address: u64) -> Match {
        let (comparison, right) = match self.right {
            MinimumOperand::Immediate(limit) => (UISETP_IMMEDIATE, limit),
            MinimumOperand::Register(register) => (UISETP_REGISTER, u32::from(register)),
        };
        if opcode(fields) != comparison {
            return Match::Other;
        }
        // `UISETP.cc.U32.AND UP, UPT, a, b, UPT`, alone.
        let alone = unguarded(fields)
            && fields.get(24..32) == self.left
            && fields.get(32..64) == right
            && fields.get(64..68) == 0
            && fields.get(68..72) == TRUE_PREDICATE
            && fields.get(72..76) == 0
            && fields.get(81..84) == self.predicate
            && fields.get(84..87) == TRUE_PREDICATE
            && fields.get(87..91) == TRUE_PREDICATE
            && fields.bit(91);
        // On a tie either operand supplies the minimum.
        let keeps_minimum = matches!(
            (fields.get(76..79), self.inverted),
            (LESS | LESS_OR_EQUAL, false) | (GREATER_OR_EQUAL | GREATER, true)
        );
        if !alone || !keeps_minimum {
            return Match::Other;
        }
        match self.right {
            MinimumOperand::Immediate(limit) => table_through(offset, limit, address),
            MinimumOperand::Register(right) => Match::Step(Step::ConstantBound {
                candidates: [self.left as u8, right].map(|index| Some(Register::Uniform(index))),
                offset,
            }),
        }
    }
}

/// Either operand can establish the upper bound. The bound starts at the
/// move so the control-flow check also catches edges that bypass it.
fn constant_bound(
    fields: &mut Fields,
    candidates: [Option<Register>; 2],
    offset: u32,
    address: u64,
) -> Match {
    if opcode(fields) == UMOV_IMMEDIATE
        && unguarded(fields)
        && candidates.contains(&Some(Register::Uniform(destination(fields) as u8)))
    {
        return table_through(offset, fields.get(32..64), address);
    }
    Match::Other
}

fn table_through(offset: u32, limit: u32, bound: u64) -> Match {
    limit
        .checked_add(1)
        .map_or(Match::Other, |entries| table(offset, entries, bound))
}

fn table(offset: u32, entries: u32, bound: u64) -> Match {
    if (1..=MAX_ENTRIES).contains(&entries) {
        Match::Table {
            offset,
            entries,
            bound,
        }
    } else {
        Match::Other
    }
}

const LDC: u32 = 0xb82;
const ULDC_INDEXED: u32 = 0xabb;
const USHF_IMMEDIATE: u32 = 0x899;
const ULOP3_IMMEDIATE: u32 = 0x892;
const ZERO_UNIFORM: u32 = 0x3f;
const IMAD_IMMEDIATE: u32 = 0x824;
const SHF_IMMEDIATE: u32 = 0x819;
const LOP3_IMMEDIATE: u32 = 0x812;
const IMNMX_IMMEDIATE: u32 = 0x817;
const ISETP_IMMEDIATE: u32 = 0x80c;
const UISETP_REGISTER: u32 = 0x28c;
const UISETP_IMMEDIATE: u32 = 0x88c;
const USEL_REGISTER: u32 = 0x287;
const USEL_IMMEDIATE: u32 = 0x887;
const UMOV_IMMEDIATE: u32 = 0x882;
const MOV_IMMEDIATE: u32 = 0x802;
const BRA: u32 = 0x947;
const LESS: u32 = 1;
const LESS_OR_EQUAL: u32 = 3;
const GREATER: u32 = 4;
const GREATER_OR_EQUAL: u32 = 6;

fn opcode(fields: &mut Fields) -> u32 {
    fields.get(0..12)
}

fn destination(fields: &mut Fields) -> u32 {
    fields.get(16..24)
}

fn unguarded(fields: &mut Fields) -> bool {
    fields.get(12..16) == TRUE_PREDICATE
}
