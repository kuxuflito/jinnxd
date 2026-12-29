//! AArch64 switch jump-table recovery for static precompilation.
use super::{in_text, read, signed};
use jinnxd_memory::GuestMemory;
use std::{collections::BTreeSet, ops::Range};

const MAX_JUMP_TABLE_ENTRIES: usize = 4096;
const BACKWARD_WINDOW: usize = 32;

/// Returns whether `word` is an unlinked register branch (`BR`, `BRAA`, `BRAB`),
/// returning the target register index.
pub(super) fn indirect_branch_register(word: u32) -> Option<u8> {
    if word & 0xffff_fc1f == 0xd61f_0000 {
        return Some(((word >> 5) & 31) as u8);
    }
    if word & 0xfedf_f800 == 0xd61f_0800
        && (word & (1 << 24) != 0 || word & 31 == 31)
        && word & (1 << 21) == 0
    {
        return Some(((word >> 5) & 31) as u8);
    }
    None
}

#[derive(Clone, Copy)]
enum EntryKind {
    ByteUnsigned,
    ByteSigned,
    HalfUnsigned,
    HalfSigned,
    WordUnsigned,
    WordSigned,
    Pointer64,
}

impl EntryKind {
    fn byte_size(self) -> u64 {
        match self {
            Self::ByteUnsigned | Self::ByteSigned => 1,
            Self::HalfUnsigned | Self::HalfSigned => 2,
            Self::WordUnsigned | Self::WordSigned => 4,
            Self::Pointer64 => 8,
        }
    }
}

struct TableLoad {
    pc: u64,
    table_reg: u8,
    index_reg: u8,
    kind: EntryKind,
}

/// Inspects a bounded backward instruction window before `BR` / `BRAA` / `BRAB`
/// for compiler-emitted switch jump-table patterns and inserts recovered targets
/// when every bounded table entry lands inside `text_ranges`.
pub(super) fn recover(
    memory: &dyn GuestMemory,
    image_base: u64,
    target_reg: u8,
    window: &[(u64, u32)],
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    let start = window.len().saturating_sub(BACKWARD_WINDOW);
    let slice = &window[start..];
    if target_reg >= 31 || slice.is_empty() {
        return;
    }

    // Offset table: a loaded entry added to a code base, `ADD Xd, Xbase, Xentry[, shift]`.
    if let Some((add_index, base_reg, off_reg, shift)) = find_add(slice, target_reg)
        && let Some(base_addr) = resolve_pc_relative(&slice[..add_index], base_reg)
        && let Some(load) = find_table_load(&slice[..add_index], off_reg, false)
        && let Some(table_addr) =
            resolve_pc_relative(&slice[..slice_index(slice, load.pc)], load.table_reg)
        && let Some(count) = find_bounds(slice, load.pc, load.index_reg)
    {
        collect_targets(count, text_ranges, candidates, |index| {
            let entry_addr = table_addr.checked_add((index as u64) * load.kind.byte_size())?;
            let offset = read_entry_offset(memory, entry_addr, load.kind)?;
            base_addr.checked_add_signed(offset << shift)
        });
        return;
    }

    // Pointer table: `LDR Xd, [Xtable, Xindex, LSL #3]`.
    if let Some(load) = find_table_load(slice, target_reg, true)
        && let Some(table_addr) =
            resolve_pc_relative(&slice[..slice_index(slice, load.pc)], load.table_reg)
        && let Some(count) = find_bounds(slice, load.pc, load.index_reg)
    {
        collect_targets(count, text_ranges, candidates, |index| {
            let entry_addr = table_addr.checked_add((index as u64) * 8)?;
            let raw = u64::from_le_bytes(read::<8>(memory, entry_addr)?);
            super::tables::slot_target(image_base, raw, text_ranges)
        });
    }
}

fn collect_targets(
    count: usize,
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
    mut resolve: impl FnMut(usize) -> Option<u64>,
) {
    let mut targets = Vec::with_capacity(count);
    for index in 0..count {
        let Some(target) = resolve(index) else {
            return;
        };
        if !in_text(text_ranges, target) {
            return;
        }
        targets.push(target);
    }
    candidates.extend(targets);
}

fn slice_index(slice: &[(u64, u32)], pc: u64) -> usize {
    slice.iter().position(|&(at, _)| at == pc).unwrap_or(0)
}

fn find_add(slice: &[(u64, u32)], dst: u8) -> Option<(usize, u8, u8, u8)> {
    for (index, &(_, word)) in slice.iter().enumerate().rev() {
        let rd = (word & 31) as u8;
        if rd != dst {
            continue;
        }
        // ADD Xd, Xn, Xm, LSL #amount
        if word & 0xff20_0000 == 0x8b00_0000 {
            let rn = ((word >> 5) & 31) as u8;
            let rm = ((word >> 16) & 31) as u8;
            let shift = ((word >> 10) & 63) as u8;
            if rn < 31 && rm < 31 && shift <= 4 {
                return Some((index, rn, rm, shift));
            }
        }
        // ADD Xd, Xn, Rm, extend #amount
        if word & 0xffe0_0000 == 0x8b20_0000 {
            let rn = ((word >> 5) & 31) as u8;
            let rm = ((word >> 16) & 31) as u8;
            let option = (word >> 13) & 7;
            let shift = ((word >> 10) & 7) as u8;
            if rn < 31 && rm < 31 && matches!(option, 2 | 3 | 6 | 7) && shift <= 4 {
                return Some((index, rn, rm, shift));
            }
        }
        // Destination was written by an unrelated instruction before the branch.
        return None;
    }
    None
}

fn find_table_load(slice: &[(u64, u32)], dst: u8, pointer64: bool) -> Option<TableLoad> {
    for &(pc, word) in slice.iter().rev() {
        let rt = (word & 31) as u8;
        if rt != dst {
            continue;
        }
        // LDRB, LDRSB, LDRH, LDRSH, LDR, LDRSW Rt, [Xn, Rm, extend]
        if word & 0x3f20_0c00 != 0x3820_0800 {
            return None;
        }
        let size = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let option = (word >> 13) & 7;
        if !matches!(option, 2 | 3 | 6 | 7) {
            return None;
        }
        let kind = match (pointer64, size, opc) {
            (true, 3, 1) => EntryKind::Pointer64,
            (false, 0, 1) => EntryKind::ByteUnsigned,
            (false, 0, 2 | 3) => EntryKind::ByteSigned,
            (false, 1, 1) => EntryKind::HalfUnsigned,
            (false, 1, 2 | 3) => EntryKind::HalfSigned,
            (false, 2, 1) => EntryKind::WordUnsigned,
            (false, 2, 2) => EntryKind::WordSigned,
            _ => return None,
        };
        let table_reg = ((word >> 5) & 31) as u8;
        let index_reg = ((word >> 16) & 31) as u8;
        if table_reg >= 31 || index_reg >= 31 {
            return None;
        }
        return Some(TableLoad {
            pc,
            table_reg,
            index_reg,
            kind,
        });
    }
    None
}

fn resolve_pc_relative(slice: &[(u64, u32)], target_reg: u8) -> Option<u64> {
    let mut reg = target_reg;
    let mut addend = 0u64;
    for &(pc, word) in slice.iter().rev() {
        let rd = (word & 31) as u8;
        if rd != reg {
            continue;
        }
        if word & 0x9f00_0000 == 0x1000_0000 {
            let immediate = ((word >> 5) & 0x7ffff) << 2 | ((word >> 29) & 3);
            let target = pc.wrapping_add_signed(signed(immediate, 21));
            return Some(target.wrapping_add(addend));
        }
        if word & 0x9f00_0000 == 0x9000_0000 {
            let immediate = ((word >> 5) & 0x7ffff) << 2 | ((word >> 29) & 3);
            let page = (pc & !4095).wrapping_add_signed(signed(immediate, 21) << 12);
            return Some(page.wrapping_add(addend));
        }
        if word & 0xff80_0000 == 0x9100_0000 {
            let mut imm = u64::from((word >> 10) & 0xfff);
            if word & (1 << 22) != 0 {
                imm <<= 12;
            }
            addend = addend.wrapping_add(imm);
            reg = ((word >> 5) & 31) as u8;
            if reg >= 31 {
                return None;
            }
            continue;
        }
        return None;
    }
    None
}

fn find_bounds(slice: &[(u64, u32)], load_pc: u64, index_reg: u8) -> Option<usize> {
    let before = &slice[..slice_index(slice, load_pc)];
    // Direct AND bitmask on index_reg: `AND wIdx, wSrc, #mask` (32/64-bit immediate)
    for &(_, word) in before.iter().rev() {
        let rd = (word & 31) as u8;
        if rd != index_reg {
            continue;
        }
        if word & 0x7f80_0000 == 0x1200_0000
            && let Ok(alu) = crate::a64::IntegerAlu::decode(word)
            && alu.operation() == crate::a64::AluOperation::And
            && !alu.sets_flags()
            && let crate::a64::Operand::Immediate(mask) = alu.operand()
            && mask < MAX_JUMP_TABLE_ENTRIES as u64
            && (mask + 1).is_power_of_two()
        {
            return Some(mask as usize + 1);
        }
        break;
    }

    // Look for `CMP index_reg, #imm` (`SUBS xzr/wzr, reg, #imm`) followed by `B.HI`/`B.HS`/`B.LS`/`B.LO`.
    for (idx, &(_, word)) in before.iter().enumerate().rev() {
        if word & 0x7f80_001f != 0x7100_001f {
            continue;
        }
        let rn = ((word >> 5) & 31) as u8;
        if rn != index_reg {
            continue;
        }
        let mut imm = u64::from((word >> 10) & 0xfff);
        if word & (1 << 22) != 0 {
            imm <<= 12;
        }
        for &(_, branch) in before[idx + 1..].iter().take(4) {
            if branch & 0xff00_0010 != 0x5400_0000 {
                continue;
            }
            let cond = branch & 15;
            let count = match cond {
                8 | 9 => imm.checked_add(1)?, // HI (> imm) or LS (<= imm)
                2 | 3 => imm,                 // HS (>= imm) or LO (< imm)
                _ => continue,
            };
            if (1..=MAX_JUMP_TABLE_ENTRIES as u64).contains(&count) {
                return Some(count as usize);
            }
        }
    }
    None
}

fn read_entry_offset(memory: &dyn GuestMemory, address: u64, kind: EntryKind) -> Option<i64> {
    match kind {
        EntryKind::ByteUnsigned => Some(i64::from(read::<1>(memory, address)?[0])),
        EntryKind::ByteSigned => Some(i64::from(read::<1>(memory, address)?[0] as i8)),
        EntryKind::HalfUnsigned => Some(i64::from(u16::from_le_bytes(read::<2>(memory, address)?))),
        EntryKind::HalfSigned => Some(i64::from(i16::from_le_bytes(read::<2>(memory, address)?))),
        EntryKind::WordUnsigned => Some(i64::from(u32::from_le_bytes(read::<4>(memory, address)?))),
        EntryKind::WordSigned => Some(i64::from(i32::from_le_bytes(read::<4>(memory, address)?))),
        EntryKind::Pointer64 => None,
    }
}
