//! Placement of physical pool ranges on resident chunks or import pieces, for buffer bindings
//! and address table copies.
use super::{HostPools, PoolBacking, RangeAccess, resident};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::{
    driver::{DriverRange, DriverRecorder},
    gal::ThreadedRenderer,
};
use std::ops::Range;

/// Where the address tables reach one chunk of a resident pool.
enum CopyPlacement {
    /// Through the import fallback, in runs of at most `max_ranges` segments.
    Imported { max_ranges: usize },
    /// Through the resident chunk, created in the given memory.
    Resident(resident::ChunkMemory),
}

impl HostPools {
    /// Places a contiguous physical run clamped to a single import piece or resident chunk.
    pub(super) fn place_physical_subspan(
        &mut self,
        id: u32,
        start: u64,
        max_size: u64,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        renderer: &ThreadedRenderer,
    ) -> Result<DriverRange, HostDriverError> {
        let use_resident = match &self.backing {
            PoolBacking::Resident {
                fallback: Some(_), ..
            } => self.takes_resident(id, (start, 1), recorder),
            PoolBacking::Resident { fallback: None, .. } => true,
            _ => false,
        };
        if use_resident && let PoolBacking::Resident { resident, .. } = &mut self.backing {
            let size = max_size.min(resident.chunk_extent(id, start).end - start);
            let placed = resident
                .range(id, start, size, recorder)?
                .expect("size was clamped inside one resident chunk");
            if let Some(materialized) = placed.newly_materialized {
                self.chunk_materialized(materialized, recorder)?;
            }
            return Ok(placed.range);
        }
        let piece = self.piece(id, start..start + 1, entry, recorder, renderer)?;
        let mut size = max_size.min(piece.end - start);
        // A range from a first unit trimmed off the chunks ends where their bytes start.
        if let PoolBacking::Resident { resident, .. } = &self.backing {
            let chunks_start = resident.chunks_start(id);
            if start < chunks_start {
                size = size.min(chunks_start - start);
            }
        }
        Ok(DriverRange {
            buffer: piece.index,
            offset: piece.offset_of(start),
            size,
        })
    }

    #[cold]
    pub(super) fn gather_cross_chunk(
        &mut self,
        id: u32,
        start: u64,
        size: u64,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        renderer: &ThreadedRenderer,
    ) -> Result<DriverRange, HostDriverError> {
        self.access_storage((start, size), RangeAccess::Read, recorder)?;
        let scratch = recorder.device_transfer_buffer(size);
        let mut copied = 0;
        while copied < size {
            let source = self.place_physical_subspan(
                id,
                start + copied,
                size - copied,
                entry,
                recorder,
                renderer,
            )?;
            let destination = DriverRange {
                offset: scratch.offset + copied,
                size: source.size,
                ..scratch
            };
            recorder.copy_buffer(source, &destination);
            copied += source.size;
        }
        Ok(scratch)
    }

    pub(super) fn fill_copy_span_backing(
        &mut self,
        id: u32,
        span: Range<u64>,
        leaf_entries: (u64, &mut [u64]),
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        match &mut self.backing {
            PoolBacking::Imported { import, .. } => {
                let max_ranges = import.max_ranges();
                self.fill_imported_copy_span(
                    (id, span),
                    leaf_entries,
                    max_ranges,
                    entry,
                    recorder,
                    context,
                )
            }
            PoolBacking::Resident { .. } => {
                let (pool_storage, pool_end) = {
                    let pool = self.pools[id as usize].as_ref().expect("a listed pool");
                    (pool.storage, pool.storage + pool.size)
                };
                let mut cursor = span.start;
                while cursor < span.end {
                    let chunk_idx = ((cursor - pool_storage) / resident::CHUNK_BYTES) as usize;
                    let chunk_start = pool_storage + chunk_idx as u64 * resident::CHUNK_BYTES;
                    let chunk_end = (chunk_start + resident::CHUNK_BYTES).min(pool_end);
                    let next = span.end.min(chunk_end);
                    match self.copy_placement(id, chunk_idx) {
                        CopyPlacement::Imported { max_ranges } => self.fill_imported_copy_span(
                            (id, cursor..next),
                            (leaf_entries.0, leaf_entries.1),
                            max_ranges,
                            entry,
                            recorder,
                            context,
                        )?,
                        CopyPlacement::Resident(memory) => {
                            let PoolBacking::Resident { resident, .. } = &mut self.backing else {
                                unreachable!("the backing is resident");
                            };
                            resident.fill_copy_subspan(
                                id,
                                chunk_idx,
                                cursor..next,
                                (leaf_entries.0, leaf_entries.1),
                                memory,
                                recorder,
                            )?;
                        }
                    }
                    cursor = next;
                }
                Ok(())
            }
            PoolBacking::Unstarted => unreachable!("the executor starts before address copies"),
        }
    }

    /// Where the address tables reach chunk `chunk_idx` of resident pool `id`.
    fn copy_placement(&self, id: u32, chunk_idx: usize) -> CopyPlacement {
        let PoolBacking::Resident {
            resident, fallback, ..
        } = &self.backing
        else {
            unreachable!("the backing is resident");
        };
        if !resident.should_use_address_fallback(id, chunk_idx) {
            return CopyPlacement::Resident(resident::ChunkMemory::ByPolicy);
        }
        match fallback {
            Some((_, import)) => CopyPlacement::Imported {
                max_ranges: import.max_ranges(),
            },
            None => CopyPlacement::Resident(resident::ChunkMemory::HostMemory),
        }
    }
}
