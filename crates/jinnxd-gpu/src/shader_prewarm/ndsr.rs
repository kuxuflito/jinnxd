//! The shader containers of the console's video library: NDSR shader tables, and NDVE files,
//! which hold one such table and an archive of compressed compute shaders.
use super::archive::{self, RecordedShader};
use super::scanner::{StaticProgram, range, u32_at};
use std::{collections::BTreeSet, io};

/// Where an NDSR table's entry count and its entries are.
const NDSR_COUNT: usize = 0xc;
const NDSR_ENTRIES: usize = 0x14;
const NDSR_ENTRY_BYTES: usize = 8;
/// The unit of an NDSR entry's size.
const NDSR_SIZE_UNIT: u64 = 16;
/// The NDSR entry tags of a stage's control; the stage's code is the entry after it.
const NDSR_VERTEX_CONTROL: u8 = 0;
const NDSR_FRAGMENT_CONTROL: u8 = 3;
const NDSR_COMPUTE_CONTROL: u8 = 6;

/// Where an NDVE file's NDSR table starts, and where the file states that table's size.
const NDVE_TABLE: usize = 0x28;
const NDVE_TABLE_SIZE: usize = 0xc;
/// The magic an NDVE file's archive ends with; the word before it is where the archive's
/// directory starts.
const NDVE_ARCHIVE_MAGIC: &[u8] = b"1ALR";
/// The size of a directory entry of the archive (kind, offset, size). A section starts with
/// its shader count and its data block count, then lists the blocks (offset, size) and the
/// shaders (offset, stored size, code size, reserved).
const ARCHIVE_ENTRY_BYTES: usize = 12;
const SECTION_SHADERS: usize = 8;
const SECTION_BLOCK_BYTES: usize = 8;
const SECTION_SHADER_BYTES: usize = 16;

/// What receives each program a container holds; its error ends the read.
type Sink<'a> = &'a mut dyn FnMut(StaticProgram) -> io::Result<()>;

/// The stage shader the NDSR control entry at `index` and the code entry after it describe,
/// with the control entry's tag.
fn ndsr_shader(data: &[u8], index: usize) -> Option<(u8, RecordedShader<'_>)> {
    let entry = |index: usize| {
        let at = NDSR_ENTRIES + index * NDSR_ENTRY_BYTES;
        let tagged = u32_at(data, at + 4)?;
        Some((u32_at(data, at)?, tagged as u8, tagged >> 8))
    };
    let (control_at, tag, _) = entry(index)?;
    if !matches!(
        tag,
        NDSR_VERTEX_CONTROL | NDSR_FRAGMENT_CONTROL | NDSR_COMPUTE_CONTROL
    ) {
        return None;
    }
    let (code_at, _, code_units) = entry(index + 1)?;
    let control = archive::parse_nvn_control(data.get(usize::try_from(control_at).ok()?..)?)?;
    let blob = range(data, code_at.into(), u64::from(code_units) * NDSR_SIZE_UNIT)?;
    (blob.len() == usize::try_from(control.stage_size).ok()?)
        .then_some((tag, RecordedShader { control, blob }))
}

/// Reads the programs of an NDSR table: each compute shader, and each vertex shader with the
/// fragment shader the table lists after it.
pub(super) fn read_ndsr(data: &[u8], sink: Sink<'_>) -> io::Result<()> {
    let count = u32_at(data, NDSR_COUNT).map_or(0, |count| count as usize);
    let count = count.min(data.len() / NDSR_ENTRY_BYTES);
    let mut index = 0;
    while index < count {
        // A stage takes two entries, its control and its code.
        let (program, entries) = match ndsr_shader(data, index) {
            Some((NDSR_COMPUTE_CONTROL, shader)) => (shader.compute_program(), 2),
            Some((NDSR_VERTEX_CONTROL, vertex)) => match ndsr_shader(data, index + 2) {
                Some((NDSR_FRAGMENT_CONTROL, fragment)) => (vertex.graphics_program(&fragment), 4),
                _ => (None, 2),
            },
            Some(_) => (None, 2),
            None => (None, 1),
        };
        if let Some(program) = program {
            sink(program)?;
        }
        index += entries;
    }
    Ok(())
}

/// The compute program of the stored shader that `entry` of an NDVE archive section lists. A
/// stored shader starts with its control, and its code section follows it.
fn archive_shader(section: &[u8], entry: usize) -> Option<StaticProgram> {
    let offset = u64::from(u32_at(section, entry)?);
    let stored_bytes = u64::from(u32_at(section, entry + 4)?);
    let control = archive::parse_nvn_control(range(section, offset, stored_bytes)?)?;
    let blob = range(
        section,
        offset + stored_bytes,
        u32_at(section, entry + 8)?.into(),
    )?;
    (blob.len() == usize::try_from(control.stage_size).ok()?).then_some(())?;
    RecordedShader { control, blob }.compute_program()
}

/// Reads the compute programs of one section of an NDVE archive: none unless the section
/// starts with a table of stored shaders.
fn read_archive_section(section: &[u8], sink: Sink<'_>) -> io::Result<()> {
    let count = u32_at(section, 0).map_or(0, |count| count as usize);
    // The section's second word counts the data blocks listed before its shaders.
    let blocks = u32_at(section, 4).map_or(0, |blocks| blocks as usize);
    let shaders = SECTION_SHADERS.saturating_add(blocks.saturating_mul(SECTION_BLOCK_BYTES));
    for index in 0..count.min(section.len() / SECTION_SHADER_BYTES) {
        let entry = shaders.saturating_add(index * SECTION_SHADER_BYTES);
        if let Some(program) = archive_shader(section, entry) {
            sink(program)?;
        }
    }
    Ok(())
}

/// Reads the programs of an NDVE file: those of its NDSR table and the compute shaders of its
/// archive. A section the directory lists again is read once.
pub(super) fn read_ndve(data: &[u8], sink: Sink<'_>) -> io::Result<()> {
    let table_size = u32_at(data, NDVE_TABLE_SIZE).map_or(0, |size| size as usize);
    let Some((table, archive)) = data
        .get(NDVE_TABLE..)
        .and_then(|rest| rest.split_at_checked(table_size))
    else {
        return Ok(());
    };
    if table.starts_with(b"NDSR") {
        read_ndsr(table, sink)?;
    }
    let Some(directory) = archive
        .strip_suffix(NDVE_ARCHIVE_MAGIC)
        .and_then(|body| u32_at(body, body.len().checked_sub(4)?))
        .and_then(|at| archive.get(at as usize..))
    else {
        return Ok(());
    };
    let count = u32_at(directory, 4).map_or(0, |count| count as usize);
    let mut read = BTreeSet::new();
    for index in 0..count.min(directory.len() / ARCHIVE_ENTRY_BYTES) {
        let entry = 8 + index * ARCHIVE_ENTRY_BYTES;
        let Some((offset, size)) = u32_at(directory, entry + 4).zip(u32_at(directory, entry + 8))
        else {
            break;
        };
        if read.insert((offset, size))
            && let Some(section) = range(archive, offset.into(), size.into())
        {
            read_archive_section(section, sink)?;
        }
    }
    Ok(())
}
