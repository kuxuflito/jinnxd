//! Shared-fill reservations with private pages materialized on their accessing thread.

use crate::{
    Access, FaultRange, FixedMemory, HostMemoryLayout, Protection, SharedMemory, SharedView,
};
use std::{
    io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

const MAP_GRANULARITY: usize = 1 << 17;
type PageInit = dyn Fn(&mut [u8]) + Send + Sync;

struct Mappings {
    reservation: FixedMemory,
    blocks: Vec<Block>,
    used: usize,
}

struct Block {
    storage: SharedMemory,
    view: SharedView,
}

struct SparseState {
    base: usize,
    size: usize,
    page_size: usize,
    mapped: Box<[AtomicU64]>,
    fill: Option<SharedMemory>,
    mappings: Mutex<Mappings>,
    initialize: Arc<PageInit>,
}

impl SparseState {
    fn ensure_mapped(&self, offset: usize) -> io::Result<()> {
        if offset >= self.size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sparse offset exceeds reservation",
            ));
        }
        let page = offset / self.page_size;
        let word = &self.mapped[page / 64];
        let bit = 1 << (page % 64);
        if word.load(Ordering::Acquire) & bit != 0 {
            return Ok(());
        }
        let mut mappings = self.mappings.lock().unwrap();
        if word.load(Ordering::Acquire) & bit != 0 {
            return Ok(());
        }
        self.fill_chunk(&mut mappings, offset)?;
        if mappings.blocks.is_empty() || mappings.used == MAP_GRANULARITY {
            mappings.blocks.try_reserve(1).map_err(io::Error::other)?;
            let storage = SharedMemory::new(MAP_GRANULARITY)?;
            let view = storage.map(0, MAP_GRANULARITY, Access::ReadWrite)?;
            mappings.blocks.push(Block { storage, view });
            mappings.used = 0;
        }
        let block = mappings.blocks.last().unwrap();
        let storage = block.storage.clone();
        let used = mappings.used;
        // SAFETY: this page is not published into the reservation yet. Its only
        // mapping is this initializer view; older pages occupy disjoint bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(block.view.as_ptr().add(used).cast_mut(), self.page_size)
        };
        (self.initialize)(bytes);
        mappings.reservation.map(
            page * self.page_size,
            &storage,
            used,
            self.page_size,
            Protection::ReadWrite,
        )?;
        mappings.used += self.page_size;
        word.fetch_or(bit, Ordering::Release);
        Ok(())
    }

    /// Makes `offset` readable: maps the fill over its chunk, or without a
    /// fill materializes its private page.
    fn ensure_readable(&self, offset: usize) -> io::Result<()> {
        if self.fill.is_none() {
            return self.ensure_mapped(offset);
        }
        self.fill_chunk(&mut self.mappings.lock().unwrap(), offset)
    }

    /// Maps the fill over the fill-sized chunk that holds `offset`, unless the
    /// page at `offset` is mapped. Private pages are mapped only into filled
    /// chunks, so an unmapped page means an unfilled chunk and the fill never
    /// replaces a private page. A poisoned reservation reports every page
    /// unmapped and refuses the mapping.
    fn fill_chunk(&self, mappings: &mut Mappings, offset: usize) -> io::Result<()> {
        let Some(fill) = &self.fill else {
            return Ok(());
        };
        let page_start = offset - offset % self.page_size;
        if mappings
            .reservation
            .is_range_mapped(page_start, self.page_size)
        {
            return Ok(());
        }
        let length = fill.size();
        let start = offset - offset % length;
        mappings.reservation.map(
            start,
            fill,
            0,
            length.min(self.size - start),
            Protection::ReadWrite,
        )
    }
}

/// Stable host cells backed by a shared fill until explicitly materialized.
///
/// The fill is mapped one fill-sized chunk at a time, when a cell in the chunk
/// is first read or materialized, so a large reservation costs only the
/// mappings of the chunks in use. Without a fill, the first read of a page
/// materializes it.
///
/// Native readers may retain the raw base while pages are materialized. Writers
/// must call ensure_mapped before writing a cell; the shared fill is mapped
/// read/write, so an unchecked write could otherwise modify every fill alias.
/// End native access before dropping the last owner. The initializer runs under
/// the mapping lock and must not reenter this block or access its reservation.
pub struct SparseMemoryBlock {
    _registration: FaultRange,
    state: Arc<SparseState>,
}

impl SparseMemoryBlock {
    pub fn new(
        size: usize,
        fill: Option<SharedMemory>,
        initialize: Arc<PageInit>,
    ) -> io::Result<Arc<Self>> {
        let page_size = HostMemoryLayout::query().page_size;
        if !MAP_GRANULARITY.is_multiple_of(page_size) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "sparse page size exceeds backing granularity",
            ));
        }
        let reservation = FixedMemory::new(size)?;
        let words = (size / page_size).div_ceil(64);
        let mut mapped = Vec::new();
        mapped.try_reserve_exact(words).map_err(io::Error::other)?;
        mapped.resize_with(words, || AtomicU64::new(0));
        let state = Arc::new(SparseState {
            base: reservation.as_ptr() as usize,
            size,
            page_size,
            mapped: mapped.into_boxed_slice(),
            fill,
            mappings: Mutex::new(Mappings {
                reservation,
                blocks: Vec::new(),
                used: 0,
            }),
            initialize,
        });
        let callback = state.clone();
        // SAFETY: the registration retains the reservation. Its callback maps
        // the accessed chunk or page synchronously and never retires its
        // registration. It runs on the faulting thread, takes the mapping
        // lock, maps memory and may allocate, so a reader must not hold the
        // mapping lock or be inside the allocator. Only generated code reads
        // cells; Rust code writes them after ensure_mapped.
        let registration = unsafe {
            FaultRange::new(
                state.base as *mut u8,
                size,
                state.clone(),
                move |offset, _, write| {
                    let mapped = if write {
                        callback.ensure_mapped(offset)
                    } else {
                        callback.ensure_readable(offset)
                    };
                    if mapped.is_ok() {
                        // A Windows view split can fault on an already-published
                        // neighbor. Wait for the replacement before retrying.
                        drop(callback.mappings.lock().unwrap());
                        callback.base + offset
                    } else {
                        0
                    }
                },
            )?
        };
        Ok(Arc::new(Self {
            _registration: registration,
            state,
        }))
    }

    /// Raw base; synchronization and atomic cell accesses belong to the caller.
    pub fn as_ptr(&self) -> *mut u8 {
        self.state.base as *mut u8
    }

    pub fn ensure_mapped(&self, offset: usize) -> io::Result<()> {
        self.state.ensure_mapped(offset)
    }
}
