//! The lookup tables of a game's own NVN driver, read from its module image: the procedure
//! names and procedures its `nvnDeviceGetProcAddress` answers, and the names its miss path
//! answers after them.
//!
//! The driver keeps its names as one sorted pool of NUL-terminated identifiers, with or
//! without the `nvn` prefix, and a table of 32-bit offsets into the pool that the lookup
//! searches; the procedure for the name at index `i` of the offset table is the pointer at
//! index `i` of the procedure table, which the lookup addresses after it loads the offset
//! table. Miss-path names are compared one at a time, each loaded by address in the code.
use super::{module::ModuleImage, names};
use jinnxd_cpu::{
    a64::{
        A64State, Address, Branch, Instruction, LoadStore, Operation, RegisterBank, Transfer, Width,
    },
    guest::{DecodedInstruction, ExecutionMode, Semantics},
};
use std::fmt;

/// The name the pool is found by: every release has it.
const ANCHOR: &[u8] = b"DeviceGetProcAddress";
const PREFIX: &str = "nvn";
/// The longest name read.
const MAX_NAME: usize = 128;
/// The names whose offsets identify the offset table.
const IDENTIFYING_NAMES: usize = 8;
/// How far after loading the offset table the lookup loads the procedure table, and how far
/// after an ADRP its ADD or LDR comes, in instructions.
const PROCEDURE_TABLE_REACH: u64 = 96;
const PAGE_OFFSET_REACH: u64 = 8;
/// The instructions of a procedure searched for the branch that marks a stub: a branch through
/// a register other than the link register, which a return branches through.
const STUB_LENGTH: u64 = 4;
const LINK_REGISTER: u8 = 30;
/// The words that pad code between procedures: zero and `nop`.
const PADDING: [u32; 2] = [0, 0xd503_201f];

/// What the driver's lookup answers.
pub(crate) struct Lookup {
    /// The procedure names with the `nvn` prefix, in the pool's order, and the module offset
    /// of each name's procedure.
    procedures: Vec<(String, u64)>,
    /// Names answered by string compares after the table search misses.
    miss_names: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupError {
    /// No pool of names holds `DeviceGetProcAddress`.
    NoNamePool,
    /// No table of offsets matches the pool.
    NoOffsetTable,
    /// No table of procedures follows a load of the offset table.
    NoProcedureTable,
}
impl fmt::Display for LookupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoNamePool => "no pool of entry names",
            Self::NoOffsetTable => "no table of offsets into the entry names",
            Self::NoProcedureTable => "no procedure table",
        })
    }
}

impl Lookup {
    pub(crate) fn read(image: &ModuleImage) -> Result<Self, LookupError> {
        let run = name_run(image).ok_or(LookupError::NoNamePool)?;
        let (table, names) = offset_table(image, &run).ok_or(LookupError::NoOffsetTable)?;
        let procedures =
            procedure_table(image, table, names.len()).ok_or(LookupError::NoProcedureTable)?;
        let procedures: Vec<_> = names
            .into_iter()
            .zip(procedures)
            .map(|(name, procedure)| (with_prefix(&name), procedure))
            .collect();
        let miss_names = miss_names(image, &procedures);
        Ok(Self {
            procedures,
            miss_names,
        })
    }

    /// The module offset of the procedure the lookup answers for `name`.
    pub(crate) fn procedure(&self, name: &str) -> Option<u64> {
        self.procedures
            .iter()
            .find(|(entry, _)| entry == name)
            .map(|&(_, procedure)| procedure)
    }
    /// Each procedure of the table that one name answers alone, with that name and the bytes
    /// from its start that are its own: up to the next procedure of the table, and, when a
    /// return or an unconditional branch ends it earlier, up to the first word after that branch
    /// that is not padding.
    pub(crate) fn own_procedures<'a>(
        &'a self,
        image: &'a ModuleImage,
    ) -> impl Iterator<Item = (&'a str, u64, u64)> + 'a {
        let mut starts: Vec<u64> = self.procedures.iter().map(|&(_, start)| start).collect();
        starts.sort_unstable();
        self.procedures.iter().filter_map(move |(name, start)| {
            let first = starts.partition_point(|&other| other < *start);
            let after = starts.partition_point(|&other| other <= *start);
            if after - first > 1 {
                return None;
            }
            let next = starts.get(after).copied().unwrap_or(image.text().end);
            Some((name.as_str(), *start, own_bytes(image, *start, next)))
        })
    }
    /// The number of names read from miss-path answering branches.
    pub(crate) fn miss_names_read(&self, available: impl Fn(&str) -> bool) -> usize {
        self.miss_names
            .iter()
            .filter(|name| available(name))
            .count()
    }
    /// Whether the lookup answers `name`, from its tables or its miss path.
    pub(crate) fn answers(&self, name: &str) -> bool {
        self.procedure(name).is_some() || self.miss_names.iter().any(|entry| entry == name)
    }
}

/// The bytes from `start` up to `next` that belong to the procedure at `start`.
fn own_bytes(image: &ModuleImage, start: u64, next: u64) -> u64 {
    let word = |at: u64| image.u32_at(at);
    let mut at = start;
    while let Some(instruction) = word(at).filter(|_| at < next) {
        at += 4;
        if ends_procedure(instruction) {
            while at < next && word(at).is_some_and(|word| PADDING.contains(&word)) {
                at += 4;
            }
            break;
        }
    }
    at - start
}

/// Whether `word` is a return or an unconditional branch without a link.
fn ends_procedure(word: u32) -> bool {
    matches!(
        semantics(word),
        Some(Semantics::A64(Instruction::Branch(
            Branch::Register { link: false, .. } | Branch::Direct { link: false, .. }
        )))
    )
}

fn with_prefix(name: &str) -> String {
    match name.starts_with(PREFIX) {
        true => name.to_owned(),
        false => format!("{PREFIX}{name}"),
    }
}

/// A NUL-terminated identifier of the pool: a name with an upper-case first letter, after the
/// prefix if it has one.
fn is_name(bytes: &[u8]) -> bool {
    let name = bytes.strip_prefix(PREFIX.as_bytes()).unwrap_or(bytes);
    name.first().is_some_and(u8::is_ascii_uppercase)
        && name
            .iter()
            .all(|&byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// The offsets of the longest run of consecutive names in read-only data that holds the
/// anchor, with their lengths. The pool's first name can follow other bytes without a NUL,
/// so the run can start at the pool's second name; the offset table settles where it starts.
fn name_run(image: &ModuleImage) -> Option<Vec<(u64, usize)>> {
    let read_only = image.read_only();
    let data = image.bytes(read_only.clone())?;
    let mut best: Vec<(u64, usize)> = Vec::new();
    let anchors = data
        .windows(ANCHOR.len() + 1)
        .enumerate()
        .filter(|(_, window)| window[..ANCHOR.len()] == *ANCHOR && window[ANCHOR.len()] == 0);
    for (at, _) in anchors {
        let mut start =
            match at >= PREFIX.len() && data[at - PREFIX.len()..at] == *PREFIX.as_bytes() {
                true => at - PREFIX.len(),
                false => at,
            };
        if start == 0 || data[start - 1] != 0 {
            continue;
        }
        // Back over the names before the anchor, each NUL-terminated.
        while start >= 2 {
            let previous = data[..start - 1]
                .iter()
                .rposition(|&byte| byte == 0)
                .map_or(0, |nul| nul + 1);
            if !is_name(&data[previous..start - 1]) {
                break;
            }
            start = previous;
        }
        let mut run = Vec::new();
        let mut at = start;
        while let Some(length) = data[at..]
            .iter()
            .take(MAX_NAME + 1)
            .position(|&byte| byte == 0)
        {
            if !is_name(&data[at..at + length]) {
                break;
            }
            run.push((read_only.start + at as u64, length));
            at += length + 1;
        }
        if run.len() > best.len() {
            best = run;
        }
    }
    (best.len() > IDENTIFYING_NAMES).then_some(best)
}

/// The offset table that indexes the pool around `run`: its module offset and the names in its
/// order. It is found by the differences between the offsets of the run's names, which do not
/// depend on where the pool starts.
fn offset_table(image: &ModuleImage, run: &[(u64, usize)]) -> Option<(u64, Vec<String>)> {
    let steps: Vec<u32> = run[..IDENTIFYING_NAMES]
        .iter()
        .map(|&(_, length)| length as u32 + 1)
        .collect();
    let read_only = image.read_only();
    let words: Vec<u32> = image
        .bytes(read_only.start..read_only.end - (read_only.end - read_only.start) % 4)?
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let matches = |index: usize| {
        steps.iter().enumerate().all(|(step, &length)| {
            words[index + step + 1].wrapping_sub(words[index + step]) == length
        })
    };
    let found =
        (0..words.len().saturating_sub(IDENTIFYING_NAMES + 1)).find(|&index| matches(index))?;
    // The pool starts where the table's first offset, zero, points.
    let pool = run[0].0.checked_sub(u64::from(words[found]))?;
    let mut first = found;
    while first > 0 && words[first - 1] < words[first] {
        first -= 1;
    }
    if words[first] != 0 {
        return None;
    }
    let mut names = Vec::new();
    for index in first..words.len() {
        if index > first && words[index] <= words[index - 1] {
            break;
        }
        let Some(name) = image
            .string_at(pool + u64::from(words[index]), MAX_NAME)
            .filter(|name| is_name(name))
        else {
            break;
        };
        names.push(String::from_utf8_lossy(name).into_owned());
    }
    let table = read_only.start + 4 * first as u64;
    (names.len() > found - first + IDENTIFYING_NAMES).then_some((table, names))
}

/// The procedures of the table the lookup loads after it loads the offset table at `offsets`:
/// `count` pointers into code. A table whose every entry is a stub that branches through a table
/// filled at run time is passed over for the next one.
///
/// The names do not depend on this table, so a wrong table only misplaces procedures. Bind reads
/// one of them, `nvnDeviceGetInteger`, and refuses the module unless the code it finds answers
/// the API version and computes the items exactly as a recorded release does.
fn procedure_table(image: &ModuleImage, offsets: u64, count: usize) -> Option<Vec<u64>> {
    let text = image.text();
    let code = |at: u64| image.u32_at(at);
    let procedures = |table: u64| -> Option<Vec<u64>> {
        (0..count as u64)
            .map(|index| {
                image
                    .pointer_at(table.checked_add(8 * index)?)
                    .filter(|&target| text.contains(&target) && target % 4 == 0)
            })
            .collect()
    };
    let is_stub = |procedure: u64| {
        (0..STUB_LENGTH).any(|index| {
            code(procedure + 4 * index).is_some_and(|word| {
                matches!(
                    semantics(word),
                    Some(Semantics::A64(Instruction::Branch(Branch::Register {
                        register,
                        link: false,
                    }))) if register != LINK_REGISTER
                )
            })
        })
    };
    for site in (text.start..text.end).step_by(4) {
        if table_page_address(image, site, PAGE_OFFSET_REACH) != Some(offsets) {
            continue;
        }
        for near in (1..PROCEDURE_TABLE_REACH).map(|index| site + 4 * index) {
            let Some(table) = table_page_address(image, near, PAGE_OFFSET_REACH) else {
                continue;
            };
            if let Some(found) =
                procedures(table).filter(|found| !found.iter().all(|&entry| is_stub(entry)))
            {
                return Some(found);
            }
        }
    }
    None
}

/// Names loaded for a compare whose equal branch returns a code pointer. Scan the text once;
/// bounded instruction windows cover the string reference and its answering block.
fn miss_names(image: &ModuleImage, procedures: &[(String, u64)]) -> Vec<String> {
    let text = image.text();
    let read_only = image.read_only();
    let mut names = Vec::new();
    for site in (text.start..text.end).step_by(4) {
        let Some(reference) = miss_path_reference(image, site, PAGE_OFFSET_REACH)
            .filter(|reference| reference.register == 1 && read_only.contains(&reference.target))
        else {
            continue;
        };
        let Some(name) = image
            .string_at(reference.target, MAX_NAME)
            .filter(|name| is_name(name))
            .and_then(|name| std::str::from_utf8(name).ok())
        else {
            continue;
        };
        if names::index(name).is_none() || procedures.iter().any(|(entry, _)| entry == name) {
            continue;
        }
        let answered = compared_answer(image, reference.next);
        if answered && !names.iter().any(|entry| entry == name) {
            names.push(name.to_owned());
        }
    }
    names
}

/// ADR and ADRP share bits 28..24 `10000`; bit 31 selects the page form.
const ADDRESS_MASK: u32 = 0x1f00_0000;
const ADDRESS: u32 = 0x1000_0000;
const PAGE: u32 = 0x8000_0000;
/// Calls and compare branches in the miss chain.
const BL_MASK: u32 = 0xfc00_0000;
const BL: u32 = 0x9400_0000;
const BLR_MASK: u32 = 0xffff_fc1f;
const BLR: u32 = 0xd63f_0000;
const CBZ_W0_MASK: u32 = 0xff00_001f;
const CBZ_W0: u32 = 0x3400_0000;

/// The first call after a string argument must branch on its result to an answering block.
fn compared_answer(image: &ModuleImage, start: u64) -> bool {
    for at in (start..start + 4 * PAGE_OFFSET_REACH).step_by(4) {
        let Some(word) = image.u32_at(at) else {
            return false;
        };
        if word & BL_MASK != BL && word & BLR_MASK != BLR {
            if !semantics(word).is_some_and(|instruction| preserves_register(instruction, 1)) {
                return false;
            }
            continue;
        }
        let branch = at + 4;
        let Some(word) = image
            .u32_at(branch)
            .filter(|word| word & CBZ_W0_MASK == CBZ_W0)
        else {
            return false;
        };
        let displacement = ((word as i32) << 8 >> 13) * 4;
        let target = branch.wrapping_add_signed(i64::from(displacement));
        return answers_with_pointer(image, target);
    }
    false
}

/// Whether the taken block loads a code address into x0 and returns it through stack restores
/// and direct branches to a shared epilogue.
fn answers_with_pointer(image: &ModuleImage, mut at: u64) -> bool {
    let mut loaded = false;
    for _ in 0..2 * PAGE_OFFSET_REACH {
        if !loaded && let Some(reference) = miss_path_reference(image, at, PAGE_OFFSET_REACH) {
            if reference.register != 0
                || !image.text().contains(&reference.target)
                || reference.target % 4 != 0
            {
                return false;
            }
            loaded = true;
            at = reference.next;
            continue;
        }
        let Some(word) = image.u32_at(at) else {
            return false;
        };
        // RETAA (0xd65f_0bff) and RETAB (0xd65f_0fff), which Switch 2 drivers return with.
        if word & 0xffff_fbff == 0xd65f_0bff {
            return loaded;
        }
        match semantics(word) {
            // Entry padding and return-address authentication preserve the result in x0.
            Some(Semantics::Noop) => {}
            Some(Semantics::A64(Instruction::Branch(Branch::Register {
                register: LINK_REGISTER,
                link: false,
            }))) => return loaded,
            Some(Semantics::A64(Instruction::Branch(Branch::Direct {
                offset,
                link: false,
            }))) => {
                at = at.wrapping_add_signed(offset);
                continue;
            }
            Some(Semantics::A64(Instruction::AddSub(add)))
                if add.destination() == 31 && add.source() == 31 => {}
            Some(Semantics::Memory(load))
                if load.transfer() == Transfer::LoadZero
                    && load.bank() == RegisterBank::Integer
                    && load.bytes() == 8
                    && matches!(load.address(), Address::Immediate { base: 31, .. })
                    && load.registers()[..usize::from(load.count())]
                        .iter()
                        .all(|&register| (19..=30).contains(&register)) => {}
            _ => return false,
        }
        at += 4;
    }
    false
}

/// Only decoded straight-line operations with known destinations may separate a reference
/// from its use. Memory writeback also counts as a write to its base register.
fn preserves_register(instruction: Semantics, register: u8) -> bool {
    match instruction {
        Semantics::A64(Instruction::AddSub(add)) => add.destination() != register,
        Semantics::A64(Instruction::Move(mov)) => mov.destination() != register,
        Semantics::A64(Instruction::Integer(integer)) => integer.destination() != register,
        Semantics::A64(Instruction::Scalar(scalar)) => scalar.destination() != register,
        Semantics::Memory(load) => {
            let writes_value = load.transfer() != Transfer::Store
                && load.bank() == RegisterBank::Integer
                && load.registers()[..usize::from(load.count())].contains(&register);
            let writes_base = matches!(load.address(), Address::Immediate { base, mode, .. }
                if base == register && mode != jinnxd_cpu::a64::Index::Offset);
            !writes_value && !writes_base
        }
        _ => false,
    }
}

fn semantics(word: u32) -> Option<Semantics> {
    DecodedInstruction::decode(ExecutionMode::A64, word)
        .ok()
        .map(DecodedInstruction::semantics)
}

/// An address or relocated pointer formed in a register, and the next instruction.
struct AddressReference {
    target: u64,
    register: u8,
    next: u64,
}

/// ADRP's fixed opcode bits for the table reader's permissive pairing.
const ADRP_MASK: u32 = 0x9f00_0000;
const ADRP: u32 = 0x9000_0000;

/// The address an ADRP at `site` forms with the ADD or 64-bit LDR from its register that
/// completes it within `reach` instructions: for an ADD the address, for an LDR the pointer it
/// loads once the module has relocated itself.
fn table_page_address(image: &ModuleImage, site: u64, reach: u64) -> Option<u64> {
    let word = image.u32_at(site)?;
    if word & ADRP_MASK != ADRP {
        return None;
    }
    let Some(Semantics::A64(adrp @ Instruction::Scalar(scalar))) = semantics(word) else {
        return None;
    };
    let register = usize::from(scalar.destination());
    let mut state = A64State::default();
    adrp.execute(site, &mut state);
    // An ADRP to the zero register forms no address.
    let page = *state.x.get(register)?;
    for near in (1..reach).map(|index| site + 4 * index) {
        match semantics(image.u32_at(near)?) {
            Some(Semantics::A64(Instruction::AddSub(add)))
                if usize::from(add.source()) == register
                    && add.width() == Width::X64
                    && add.operation() == Operation::Add
                    && !add.sets_flags() =>
            {
                return Some(page.wrapping_add(add.immediate()));
            }
            Some(Semantics::Memory(load)) if pointer_load(load, register) => {
                let Address::Immediate { offset, .. } = load.address() else {
                    return None;
                };
                return image.pointer_at(page.wrapping_add(offset as u64));
            }
            _ => {}
        }
    }
    None
}
/// A miss-path address reference whose base survives to the ADD or pointer load.
fn miss_path_reference(image: &ModuleImage, site: u64, reach: u64) -> Option<AddressReference> {
    let word = image.u32_at(site)?;
    if word & ADDRESS_MASK != ADDRESS {
        return None;
    }
    let Some(Semantics::A64(address @ Instruction::Scalar(scalar))) = semantics(word) else {
        return None;
    };
    let register = scalar.destination();
    let mut state = A64State::default();
    address.execute(site, &mut state);
    // ADR and ADRP to the zero register form no address.
    let page = *state.x.get(usize::from(register))?;
    if word & PAGE == 0 {
        return Some(AddressReference {
            target: page,
            register,
            next: site + 4,
        });
    }
    for near in (1..reach).map(|index| site + 4 * index) {
        match semantics(image.u32_at(near)?) {
            Some(Semantics::A64(Instruction::AddSub(add)))
                if add.source() == register
                    && add.width() == Width::X64
                    && add.operation() == Operation::Add
                    && !add.sets_flags() =>
            {
                return Some(AddressReference {
                    target: page.wrapping_add(add.immediate()),
                    register: add.destination(),
                    next: near + 4,
                });
            }
            Some(Semantics::Memory(load)) if pointer_load(load, usize::from(register)) => {
                let Address::Immediate { offset, .. } = load.address() else {
                    return None;
                };
                return Some(AddressReference {
                    target: image.pointer_at(page.wrapping_add(offset as u64))?,
                    register: load.registers()[0],
                    next: near + 4,
                });
            }
            Some(instruction) if preserves_register(instruction, register) => {}
            _ => return None,
        }
    }
    None
}
/// Whether `load` loads one 64-bit integer register from `register` plus an immediate.
fn pointer_load(load: LoadStore, register: usize) -> bool {
    load.transfer() == Transfer::LoadZero
        && load.bank() == RegisterBank::Integer
        && load.count() == 1
        && load.bytes() == 8
        && matches!(load.address(), Address::Immediate { base, .. } if usize::from(base) == register)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_with_pointer_accepts_pauth_returns() {
        for ret in [0xd65f_0bffu32, 0xd65f_0fffu32] {
            let mut memory = vec![0u8; 0x3000];
            memory[4..8].copy_from_slice(&8u32.to_le_bytes());
            memory[8..12].copy_from_slice(b"MOD0");
            memory[12..16].copy_from_slice(&((0x2000 - 8) as u32).to_le_bytes());
            // ADR X0, .+0x10; RETAA/RETAB.
            for (index, word) in [0x1000_0080u32, ret].into_iter().enumerate() {
                let at = 0x100 + index * 4;
                memory[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
            let image = ModuleImage::new(memory, [0x0..0x1000, 0x1000..0x2000]).unwrap();
            assert!(answers_with_pointer(&image, 0x100), "ret={ret:#010x}");
        }
    }
}
