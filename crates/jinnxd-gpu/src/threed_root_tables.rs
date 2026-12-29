//! The Ampere 3D class's root tables: eight 256-byte tables that
//! `LOAD_ROOT_TABLE` fills word by word and shaders read as constant banks
//! 24 to 31. NVIDIA's C797 header names `SET_ROOT_TABLE_SELECTOR`, with a
//! table in bits 2:0 and a byte offset in bits 15:8, and `LOAD_ROOT_TABLE`;
//! Mesa's Vulkan driver gives the table size and the first bank, and loads
//! consecutive words after one selector write, so each load advances the
//! offset by a word.
use crate::ThreedError;
use crate::threed_ampere::{AmpereMethodError, Rejection};
use jinnxd_shader::ROOT_TABLE_BANKS;

/// Tables, one per bank of the shader crate's `ROOT_TABLE_BANKS`.
pub(crate) const TABLES: usize = (ROOT_TABLE_BANKS.end - ROOT_TABLE_BANKS.start) as usize;
/// Words in a table, 256 bytes.
pub(crate) const TABLE_WORDS: usize = 64;
/// The constant bank that table 0 is read as.
pub(crate) const FIRST_BANK: u32 = ROOT_TABLE_BANKS.start;
/// `SET_ROOT_TABLE_SELECTOR`'s fields.
const SELECTOR_TABLE: u32 = 7;
const SELECTOR_OFFSET_SHIFT: u32 = 8;
const SELECTOR_OFFSET: u32 = 0xff;
/// `LOAD_ROOT_TABLE`, which errors name.
pub(crate) const LOAD_ROOT_TABLE: u32 = 0x508;

/// The root tables and the load position `SET_ROOT_TABLE_SELECTOR` sets.
#[derive(Clone, Debug)]
pub struct RootTables {
    tables: [[u32; TABLE_WORDS]; TABLES],
    table: usize,
    /// The byte offset of the next load in `table`.
    offset: u32,
}

impl RootTables {
    pub(crate) const fn new() -> Self {
        Self {
            tables: [[0; TABLE_WORDS]; TABLES],
            table: 0,
            offset: 0,
        }
    }
    /// `SET_ROOT_TABLE_SELECTOR`: the table and byte offset of the next load.
    pub(crate) fn select(&mut self, value: u32) {
        self.table = (value & SELECTOR_TABLE) as usize;
        self.offset = (value >> SELECTOR_OFFSET_SHIFT) & SELECTOR_OFFSET;
    }
    /// `LOAD_ROOT_TABLE`: writes `value` at the load position, then
    /// advances it a word. A load at an unaligned offset or past the table's
    /// end fails; no source gives what the hardware does with it.
    pub(crate) fn load(&mut self, value: u32) -> Result<(), ThreedError> {
        let word = self.offset as usize / 4;
        if !self.offset.is_multiple_of(4) || word >= TABLE_WORDS {
            return Err(ThreedError::backend(AmpereMethodError {
                offset: LOAD_ROOT_TABLE,
                value,
                rejection: Rejection::RootTableOffset,
            }));
        }
        self.tables[self.table][word] = value;
        self.offset += 4;
        Ok(())
    }
    /// The words of constant bank `bank`, when it is a root table's.
    pub fn bank(&self, bank: u32) -> Option<&[u32; TABLE_WORDS]> {
        Some(&self.tables[table_of_bank(bank)?])
    }
}

/// The table that constant bank `bank` reads, when it is a root table bank.
pub(crate) fn table_of_bank(bank: u32) -> Option<usize> {
    let table = usize::try_from(bank.checked_sub(FIRST_BANK)?).ok()?;
    (table < TABLES).then_some(table)
}
