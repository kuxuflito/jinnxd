//! The host uniform buffer that holds the Ampere root tables, which shaders
//! read as constant banks 24 to 31. Root tables live in 3D class state, not
//! in guest memory, so an Ampere draw whose program declares one of those
//! banks copies them here and each bank binds as its table's 256-byte range.
//! Vulkan's uniform offset alignment is at most 256 bytes, so every table's
//! offset is aligned.
use crate::buffers::BufferUpdater;
use crate::threed_root_tables::{FIRST_BANK, RootTables, TABLE_WORDS, TABLES, table_of_bank};
use jinnxd_vulkan::gal::{BufferRange, GalProducer};

const TABLE_BYTES: usize = TABLE_WORDS * 4;

/// The root tables of the last Ampere draw whose program declares a root
/// table bank, shared by every channel like the support buffer: a copy
/// rewrites the words that differ.
#[derive(Default)]
pub(crate) struct RootTableBuffer(BufferUpdater<{ TABLES * TABLE_BYTES }>);

impl RootTableBuffer {
    /// Copies `tables` and uploads the words that changed; the first copy
    /// creates the buffer even when every word is zero.
    fn copy(&mut self, tables: &RootTables, gal: &GalProducer) -> jinnxd_vulkan::Result<()> {
        for (index, bank) in (0..TABLES).zip(FIRST_BANK..) {
            let Some(words) = tables.bank(bank) else {
                continue;
            };
            for (word, value) in words.iter().enumerate() {
                self.0.set(index * TABLE_BYTES + word * 4, *value);
            }
        }
        if self.0.range().is_none() {
            self.0.write(0, &[self.0.word(0)]);
        }
        self.0.commit(gal)
    }
}

/// One Ampere draw's root tables and the buffer their banks bind from. The
/// first root table bank a stage declares copies the tables, so a draw whose
/// program declares none copies nothing.
pub(crate) struct DrawRootTables<'a> {
    buffer: &'a mut RootTableBuffer,
    /// The draw's tables until they are copied.
    uncopied: Option<&'a RootTables>,
}

impl<'a> DrawRootTables<'a> {
    pub(crate) fn new(buffer: &'a mut RootTableBuffer, tables: &'a RootTables) -> Self {
        Self {
            buffer,
            uncopied: Some(tables),
        }
    }

    /// The range constant bank `bank` binds, when it is a root table's. The
    /// draw's first root table bank copies the tables before its range is
    /// returned, which creates the buffer on first use.
    pub(crate) fn bank(
        &mut self,
        bank: u8,
        gal: &GalProducer,
    ) -> jinnxd_vulkan::Result<Option<BufferRange>> {
        let Some(table) = table_of_bank(u32::from(bank)) else {
            return Ok(None);
        };
        if let Some(tables) = self.uncopied.take() {
            self.buffer.copy(tables, gal)?;
        }
        Ok(self.buffer.0.range().map(|whole| BufferRange {
            offset: whole.offset + (table * TABLE_BYTES) as i32,
            size: TABLE_BYTES as i32,
            ..*whole
        }))
    }
}
