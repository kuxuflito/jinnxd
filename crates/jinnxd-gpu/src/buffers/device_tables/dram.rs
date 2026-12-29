//! The guest DRAM pages copy table entries point at, imported into Vulkan by
//! page ranges. Only pages that hold data are imported: an import pins its
//! pages, and udmabuf allocates every page it pins that the memfd does not
//! hold, so importing a page that reads zero would make it resident. A page
//! that holds no data has a hole entry instead.
use super::{BufferCacheError, PAGE_BITS, PAGE_SIZE};
use jinnxd_memory::{GuestBacking, GuestPhysicalSegment};
use jinnxd_shader::device_address::LEAF_PAGES;
use jinnxd_vulkan::{
    GUEST_IMPORT_MAX_BYTES, GuestMemoryImport, GuestMemoryPages,
    gal::{GalProducer, ImportedGuestMemory},
};
use std::ops::Range;

/// The bits of a page's position in its import, in an import map entry.
const POSITION_BITS: u32 = (GUEST_IMPORT_MAX_BYTES >> PAGE_BITS).trailing_zeros();

/// The imported pages of every DRAM backing the process's pages reach.
pub(super) struct Dram {
    import: GuestMemoryImport,
    backings: Vec<ImportedBacking>,
    /// The ranges to import, with the index of their backing, gathered
    /// while the mappings are captured and imported after.
    pending: Vec<(usize, Range<u64>)>,
}

struct ImportedBacking {
    backing: GuestBacking,
    /// Per [`LEAF_PAGES`] pages of the backing, once one is imported, an
    /// entry per page: its import's index plus one, shifted left by
    /// [`POSITION_BITS`], with its page position in the import; 0 for a
    /// page not imported.
    pages: Vec<Option<Box<[u32]>>>,
    /// The imports, which stay until the session ends.
    imports: Vec<ImportedGuestMemory>,
}

impl Dram {
    pub(super) fn new(import: GuestMemoryImport) -> Self {
        Self {
            import,
            backings: Vec::new(),
            pending: Vec::new(),
        }
    }

    /// The device address of the page at byte `offset` of `backing`, when
    /// it is imported.
    pub(super) fn address(&self, backing: &GuestBacking, offset: u64) -> Option<u64> {
        let imported = self
            .backings
            .iter()
            .find(|imported| imported.backing.shares_storage_with(backing))?;
        let page = offset >> PAGE_BITS;
        let entry =
            imported.pages.get(page as usize / LEAF_PAGES)?.as_ref()?[page as usize % LEAF_PAGES];
        let import = (entry >> POSITION_BITS).checked_sub(1)?;
        let position = u64::from(entry & ((1 << POSITION_BITS) - 1));
        Some(imported.imports[import as usize].device_address + (position << PAGE_BITS))
    }

    /// Queues the pages of `segment` that are not imported and hold data.
    pub(super) fn reach(&mut self, segment: &GuestPhysicalSegment) -> Result<(), BufferCacheError> {
        let index = match self
            .backings
            .iter()
            .position(|imported| imported.backing.shares_storage_with(segment.backing()))
        {
            Some(index) => index,
            None => {
                self.backings.push(ImportedBacking {
                    backing: segment.backing().clone(),
                    pages: Vec::new(),
                    imports: Vec::new(),
                });
                self.backings.len() - 1
            }
        };
        let imported = &self.backings[index];
        let end = segment.offset() + segment.size();
        let mut offset = segment.offset();
        while offset < end {
            if imported.is_imported(offset) {
                offset += PAGE_SIZE;
                continue;
            }
            let start = offset;
            while offset < end && !imported.is_imported(offset) {
                offset += PAGE_SIZE;
            }
            imported
                .backing
                .resident_ranges(start, offset - start, |first, last| {
                    self.pending.push((index, first..last));
                })?;
        }
        Ok(())
    }

    /// Imports the queued pages, as few imports as the import's limits
    /// allow.
    pub(super) fn import_pending(&mut self, gal: &GalProducer) -> Result<(), BufferCacheError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let alignment = self.import.alignment();
        for (_, range) in &mut self.pending {
            range.start -= range.start % alignment;
            range.end = range.end.next_multiple_of(alignment);
        }
        self.pending
            .sort_unstable_by_key(|(index, range)| (*index, range.start));
        let mut ranges = Vec::new();
        let mut size = 0;
        let mut current = self.pending[0].0;
        for position in 0..self.pending.len() {
            let (index, mut range) = self.pending[position].clone();
            // Ranges of one backing are sorted; skip what an earlier range
            // covers.
            if index == current {
                if let Some(last) = ranges
                    .last_mut()
                    .filter(|last: &&mut Range<u64>| last.end >= range.start)
                {
                    let end = range.end.max(last.end);
                    range = last.end..end;
                }
            } else {
                self.import(gal, current, std::mem::take(&mut ranges))?;
                size = 0;
                current = index;
            }
            while range.start < range.end {
                if size == GUEST_IMPORT_MAX_BYTES || ranges.len() == self.import.max_ranges() {
                    self.import(gal, current, std::mem::take(&mut ranges))?;
                    size = 0;
                }
                let piece = (range.end - range.start).min(GUEST_IMPORT_MAX_BYTES - size);
                match ranges.last_mut() {
                    Some(last) if last.end == range.start => last.end += piece,
                    _ => ranges.push(range.start..range.start + piece),
                }
                size += piece;
                range.start += piece;
            }
        }
        self.import(gal, current, ranges)?;
        self.pending.clear();
        Ok(())
    }

    /// Imports `ranges` of backing `index` back to back and records the
    /// position of each page.
    fn import(
        &mut self,
        gal: &GalProducer,
        index: usize,
        ranges: Vec<Range<u64>>,
    ) -> Result<(), BufferCacheError> {
        if ranges.is_empty() {
            return Ok(());
        }
        let imported = &mut self.backings[index];
        let import = u32::try_from(imported.imports.len() + 1)
            .ok()
            .filter(|import| *import < 1 << (32 - POSITION_BITS))
            .ok_or(jinnxd_vulkan::Error::Unsupported(
                "more guest memory imports of one backing than the import map indexes",
            ))?;
        let pages = GuestMemoryPages::new(&imported.backing, ranges.clone(), self.import)?;
        let memory = gal.import_guest_memory(pages, jinnxd_vulkan::GuestMemoryUse::Addresses)?;
        super::copy_address(memory.device_address)?;
        imported.imports.push(memory);
        let mut position = 0;
        for range in ranges {
            for page in range.start >> PAGE_BITS..range.end >> PAGE_BITS {
                let leaf = page as usize / LEAF_PAGES;
                if imported.pages.len() <= leaf {
                    imported.pages.resize_with(leaf + 1, || None);
                }
                let entries = imported.pages[leaf]
                    .get_or_insert_with(|| vec![0; LEAF_PAGES].into_boxed_slice());
                entries[page as usize % LEAF_PAGES] = import << POSITION_BITS | position;
                position += 1;
            }
        }
        Ok(())
    }
}

impl ImportedBacking {
    fn is_imported(&self, offset: u64) -> bool {
        let page = (offset >> PAGE_BITS) as usize;
        self.pages
            .get(page / LEAF_PAGES)
            .and_then(Option::as_ref)
            .is_some_and(|entries| entries[page % LEAF_PAGES] != 0)
    }
}
