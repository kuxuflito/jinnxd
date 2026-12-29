//! Static seed extraction from `MOD0`, `.eh_frame_hdr` FDE tables, and ELF `.dynamic` tables.
use super::{in_text, mapped, read};
use jinnxd_memory::GuestMemory;
use std::{collections::BTreeSet, ops::Range};

const MAX_TABLE_ENTRIES: u64 = 1 << 20;
const MAX_RELOC_BYTES: u64 = 256 << 20;

const DT_PLTRELSZ: u64 = 2;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_INIT: u64 = 12;
const DT_FINI: u64 = 13;
const DT_PLTREL: u64 = 20;
const DT_JMPREL: u64 = 23;
const DT_INIT_ARRAY: u64 = 25;
const DT_FINI_ARRAY: u64 = 26;
const DT_INIT_ARRAYSZ: u64 = 27;
const DT_FINI_ARRAYSZ: u64 = 28;
const DT_PREINIT_ARRAY: u64 = 32;
const DT_PREINIT_ARRAYSZ: u64 = 33;
const DT_RELRSZ: u64 = 35;
const DT_RELR: u64 = 36;
const DT_RELRENT: u64 = 37;
const DT_GNU_HASH: u64 = 0x6fff_fef5;

const R_AARCH64_ABS64: u32 = 257;
const R_AARCH64_RELATIVE: u32 = 1027;

#[derive(Default)]
struct DynamicTags {
    hash: u64,
    gnu_hash: u64,
    strtab: u64,
    symtab: u64,
    rela: u64,
    relasz: u64,
    jmprel: u64,
    pltrel: u64,
    pltrelsz: u64,
    relr: u64,
    relrsz: u64,
    relrent: u64,
    init: u64,
    fini: u64,
    init_array: u64,
    init_arraysz: u64,
    fini_array: u64,
    fini_arraysz: u64,
    preinit_array: u64,
    preinit_arraysz: u64,
}

/// Discovers function entry seeds from `MOD0`, `.eh_frame_hdr`, and `.dynamic`.
/// Each table is validated independently so one absent or malformed table does
/// not discard valid seeds from sibling tables. Returns whether a valid `MOD0`
/// header was found at `base`.
pub(super) fn discover_image_tables(
    memory: &dyn GuestMemory,
    base: u64,
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) -> bool {
    let Some(mod0_offset) = read::<4>(memory, base.wrapping_add(4)).map(u32::from_le_bytes) else {
        return false;
    };
    let Some(mod0) = base.checked_add(u64::from(mod0_offset)) else {
        return false;
    };
    if read::<4>(memory, mod0).as_ref() != Some(b"MOD0") {
        return false;
    }

    if let (Some(eh_start_off), Some(eh_end_off)) = (
        read::<4>(memory, mod0.wrapping_add(0x10)).map(i32::from_le_bytes),
        read::<4>(memory, mod0.wrapping_add(0x14)).map(i32::from_le_bytes),
    ) && let (Some(eh_start), Some(eh_end)) = (
        mod0.checked_add_signed(i64::from(eh_start_off)),
        mod0.checked_add_signed(i64::from(eh_end_off)),
    ) && eh_end > eh_start
    {
        read_eh_frame_hdr(memory, eh_start, eh_end, text_ranges, candidates);
    }

    let Some(dyn_off) = read::<4>(memory, mod0.wrapping_add(4)).map(i32::from_le_bytes) else {
        return true;
    };
    let Some(dynamic) = mod0.checked_add_signed(i64::from(dyn_off)) else {
        return true;
    };
    let Some(tags) = read_dynamic_tags(memory, dynamic) else {
        return true;
    };

    if tags.rela != 0 && tags.relasz != 0 {
        read_rela_table(
            memory,
            base,
            tags.rela,
            tags.relasz,
            text_ranges,
            candidates,
        );
    }
    if tags.jmprel != 0 && tags.pltrelsz != 0 && tags.pltrel == DT_RELA {
        read_rela_table(
            memory,
            base,
            tags.jmprel,
            tags.pltrelsz,
            text_ranges,
            candidates,
        );
    }
    if tags.relr != 0 && tags.relrsz != 0 && (tags.relrent == 0 || tags.relrent == 8) {
        read_relr_table(
            memory,
            base,
            tags.relr,
            tags.relrsz,
            text_ranges,
            candidates,
        );
    }
    for function in [tags.init, tags.fini] {
        if function != 0
            && let Some(target) = base.checked_add(function)
            && in_text(text_ranges, target)
        {
            candidates.insert(target);
        }
    }
    for (array, size) in [
        (tags.preinit_array, tags.preinit_arraysz),
        (tags.init_array, tags.init_arraysz),
        (tags.fini_array, tags.fini_arraysz),
    ] {
        if array != 0 && size != 0 {
            read_pointer_array(memory, base, array, size, text_ranges, candidates);
        }
    }
    if tags.symtab != 0 {
        read_symbol_table(memory, base, &tags, text_ranges, candidates);
    }
    true
}

fn read_dynamic_tags(memory: &dyn GuestMemory, mut dynamic: u64) -> Option<DynamicTags> {
    let mut tags = DynamicTags::default();
    for _ in 0..1024 {
        let bytes = read::<16>(memory, dynamic)?;
        let tag = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let value = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        if tag == 0 {
            return Some(tags);
        }
        match tag {
            DT_PLTRELSZ => tags.pltrelsz = value,
            DT_HASH => tags.hash = value,
            DT_STRTAB => tags.strtab = value,
            DT_SYMTAB => tags.symtab = value,
            DT_RELA => tags.rela = value,
            DT_RELASZ => tags.relasz = value,
            DT_INIT => tags.init = value,
            DT_FINI => tags.fini = value,
            DT_PLTREL => tags.pltrel = value,
            DT_JMPREL => tags.jmprel = value,
            DT_INIT_ARRAY => tags.init_array = value,
            DT_FINI_ARRAY => tags.fini_array = value,
            DT_INIT_ARRAYSZ => tags.init_arraysz = value,
            DT_FINI_ARRAYSZ => tags.fini_arraysz = value,
            DT_PREINIT_ARRAY => tags.preinit_array = value,
            DT_PREINIT_ARRAYSZ => tags.preinit_arraysz = value,
            DT_RELRSZ => tags.relrsz = value,
            DT_RELR => tags.relr = value,
            DT_RELRENT => tags.relrent = value,
            DT_GNU_HASH => tags.gnu_hash = value,
            _ => {}
        }
        dynamic = dynamic.checked_add(16)?;
    }
    None
}

fn read_rela_table(
    memory: &dyn GuestMemory,
    base: u64,
    offset: u64,
    size: u64,
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    let Some(start) = base.checked_add(offset) else {
        return;
    };
    if size > MAX_RELOC_BYTES || !size.is_multiple_of(24) || !mapped(memory, start, size) {
        return;
    }
    for index in 0..size / 24 {
        let Some(entry_addr) = start.checked_add(index * 24) else {
            break;
        };
        let Some(bytes) = read::<24>(memory, entry_addr) else {
            break;
        };
        let kind = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let symbol = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        // A symbol-relative ABS64 resolves through another image's symbol;
        // only one without a symbol names an address in this image.
        if kind == R_AARCH64_RELATIVE || (kind == R_AARCH64_ABS64 && symbol == 0) {
            let addend = i64::from_le_bytes(bytes[16..24].try_into().unwrap());
            if let Some(target) = base.checked_add_signed(addend)
                && in_text(text_ranges, target)
            {
                candidates.insert(target);
            }
        }
    }
}

fn read_relr_table(
    memory: &dyn GuestMemory,
    base: u64,
    offset: u64,
    size: u64,
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    let Some(start) = base.checked_add(offset) else {
        return;
    };
    if size > MAX_RELOC_BYTES || !size.is_multiple_of(8) || !mapped(memory, start, size) {
        return;
    }
    let mut where_addr: Option<u64> = None;
    for index in 0..size / 8 {
        let Some(entry_addr) = start.checked_add(index * 8) else {
            break;
        };
        let Some(entry) = read::<8>(memory, entry_addr).map(u64::from_le_bytes) else {
            break;
        };
        if entry & 1 == 0 {
            let Some(slot) = base.checked_add(entry) else {
                where_addr = None;
                continue;
            };
            seed_relocated_slot(memory, base, slot, text_ranges, candidates);
            where_addr = slot.checked_add(8);
        } else if let Some(current) = where_addr {
            let mut bitmap = entry >> 1;
            let mut bit = 0u64;
            while bitmap != 0 {
                if bitmap & 1 != 0
                    && let Some(slot) = current.checked_add(bit * 8)
                {
                    seed_relocated_slot(memory, base, slot, text_ranges, candidates);
                }
                bitmap >>= 1;
                bit += 1;
            }
            where_addr = current.checked_add(63 * 8);
        }
    }
}

fn seed_relocated_slot(
    memory: &dyn GuestMemory,
    base: u64,
    slot: u64,
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    if let Some(raw) = read::<8>(memory, slot).map(u64::from_le_bytes)
        && let Some(target) = slot_target(base, raw, text_ranges)
    {
        candidates.insert(target);
    }
}

/// The code address a pointer slot of the image at `base` holds. Precompilation
/// runs before the runtime relocator, so slots normally hold image-relative
/// offsets; a slot already fixed up holds the address itself.
pub(super) fn slot_target(base: u64, raw: u64, text_ranges: &[Range<u64>]) -> Option<u64> {
    base.checked_add(raw)
        .filter(|&target| in_text(text_ranges, target))
        .or_else(|| in_text(text_ranges, raw).then_some(raw))
}

fn read_pointer_array(
    memory: &dyn GuestMemory,
    base: u64,
    offset: u64,
    size: u64,
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    let Some(start) = base.checked_add(offset) else {
        return;
    };
    if size > MAX_TABLE_ENTRIES * 8 || !size.is_multiple_of(8) || !mapped(memory, start, size) {
        return;
    }
    for index in 0..size / 8 {
        let Some(slot) = start.checked_add(index * 8) else {
            break;
        };
        seed_relocated_slot(memory, base, slot, text_ranges, candidates);
    }
}

fn read_symbol_table(
    memory: &dyn GuestMemory,
    base: u64,
    tags: &DynamicTags,
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    let count = symbol_count(memory, base, tags);
    let Some(count) = count.filter(|&count| count > 0 && count <= MAX_TABLE_ENTRIES) else {
        return;
    };
    let Some(start) = base.checked_add(tags.symtab) else {
        return;
    };
    if !mapped(memory, start, count * 24) {
        return;
    }
    for index in 0..count {
        let Some(entry_addr) = start.checked_add(index * 24) else {
            break;
        };
        let Some(bytes) = read::<24>(memory, entry_addr) else {
            break;
        };
        let value = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        if bytes[4] & 15 == 2
            && u16::from_le_bytes(bytes[6..8].try_into().unwrap()) != 0
            && value != 0
            && let Some(target) = base.checked_add(value)
            && in_text(text_ranges, target)
        {
            candidates.insert(target);
        }
    }
}

fn symbol_count(memory: &dyn GuestMemory, base: u64, tags: &DynamicTags) -> Option<u64> {
    if tags.hash != 0
        && let Some(hash) = base.checked_add(tags.hash)
        && mapped(memory, hash, 8)
    {
        return Some(u64::from(u32::from_le_bytes(read(
            memory,
            hash.checked_add(4)?,
        )?)));
    }
    if tags.gnu_hash != 0
        && let Some(count) = gnu_hash_symbol_count(memory, base, tags.gnu_hash)
    {
        return Some(count);
    }
    if tags.strtab > tags.symtab {
        return Some((tags.strtab - tags.symtab) / 24);
    }
    None
}

fn gnu_hash_symbol_count(memory: &dyn GuestMemory, base: u64, offset: u64) -> Option<u64> {
    let gnu_hash = base.checked_add(offset)?;
    let header = read::<16>(memory, gnu_hash)?;
    let nbuckets = u64::from(u32::from_le_bytes(header[0..4].try_into().unwrap()));
    let symoffset = u64::from(u32::from_le_bytes(header[4..8].try_into().unwrap()));
    let bloom_size = u64::from(u32::from_le_bytes(header[8..12].try_into().unwrap()));
    if nbuckets == 0 || nbuckets > MAX_TABLE_ENTRIES || bloom_size > MAX_TABLE_ENTRIES {
        return None;
    }
    let buckets_addr = gnu_hash
        .checked_add(16)?
        .checked_add(bloom_size.checked_mul(8)?)?;
    if !mapped(memory, buckets_addr, nbuckets.checked_mul(4)?) {
        return None;
    }
    let mut max_sym = 0u64;
    for index in 0..nbuckets {
        let bucket = u64::from(u32::from_le_bytes(read(
            memory,
            buckets_addr.checked_add(index * 4)?,
        )?));
        if bucket > max_sym {
            max_sym = bucket;
        }
    }
    if max_sym < symoffset {
        return Some(symoffset);
    }
    let chains_addr = buckets_addr.checked_add(nbuckets * 4)?;
    let mut sym = max_sym;
    for _ in 0..MAX_TABLE_ENTRIES {
        let chain_addr = chains_addr.checked_add((sym - symoffset).checked_mul(4)?)?;
        let word = u32::from_le_bytes(read(memory, chain_addr)?);
        if word & 1 != 0 {
            return sym.checked_add(1);
        }
        sym += 1;
    }
    None
}

fn read_eh_frame_hdr(
    memory: &dyn GuestMemory,
    start: u64,
    end: u64,
    text_ranges: &[Range<u64>],
    candidates: &mut BTreeSet<u64>,
) {
    if end.saturating_sub(start) < 4 || !mapped(memory, start, end - start) {
        return;
    }
    let Some(header) = read::<4>(memory, start) else {
        return;
    };
    if header[0] != 1 {
        return;
    }
    let eh_frame_ptr_enc = header[1];
    let fde_count_enc = header[2];
    let table_enc = header[3];
    if table_enc == 0xff {
        return;
    }
    let mut cursor = start + 4;
    let Some((_, next)) = read_dwarf_encoded(memory, cursor, end, start, eh_frame_ptr_enc) else {
        return;
    };
    cursor = next;
    let Some((Some(fde_count), next)) =
        read_dwarf_encoded(memory, cursor, end, start, fde_count_enc)
    else {
        return;
    };
    cursor = next;
    let Some(entry_size) = dwarf_encoded_size(table_enc) else {
        return;
    };
    if fde_count > MAX_TABLE_ENTRIES
        || cursor
            .checked_add(fde_count.saturating_mul(entry_size * 2))
            .is_none_or(|table_end| table_end > end)
    {
        return;
    }
    for _ in 0..fde_count {
        let Some((Some(initial_location), next)) =
            read_dwarf_encoded(memory, cursor, end, start, table_enc)
        else {
            break;
        };
        if in_text(text_ranges, initial_location) {
            candidates.insert(initial_location);
        }
        cursor = next + entry_size;
    }
}

fn dwarf_encoded_size(encoding: u8) -> Option<u64> {
    if encoding == 0xff {
        return Some(0);
    }
    match encoding & 0x0f {
        0x00 | 0x04 | 0x0c => Some(8),
        0x02 | 0x0a => Some(2),
        0x03 | 0x0b => Some(4),
        _ => None,
    }
}

fn read_dwarf_encoded(
    memory: &dyn GuestMemory,
    at: u64,
    end: u64,
    data_base: u64,
    encoding: u8,
) -> Option<(Option<u64>, u64)> {
    if encoding == 0xff {
        return Some((None, at));
    }
    let size = dwarf_encoded_size(encoding)?;
    if at.checked_add(size).is_none_or(|limit| limit > end) {
        return None;
    }
    let raw_signed: i64 = match encoding & 0x0f {
        0x02 => i64::from(u16::from_le_bytes(read(memory, at)?)),
        0x03 => i64::from(u32::from_le_bytes(read(memory, at)?)),
        0x04 => u64::from_le_bytes(read(memory, at)?).cast_signed(),
        0x00 => u64::from_le_bytes(read(memory, at)?).cast_signed(),
        0x0a => i64::from(i16::from_le_bytes(read(memory, at)?)),
        0x0b => i64::from(i32::from_le_bytes(read(memory, at)?)),
        0x0c => i64::from_le_bytes(read(memory, at)?),
        _ => return None,
    };
    let value = match encoding & 0x70 {
        0x00 => raw_signed.cast_unsigned(),
        0x10 => at.checked_add_signed(raw_signed)?,
        0x30 => data_base.checked_add_signed(raw_signed)?,
        _ => return None,
    };
    Some((Some(value), at + size))
}
