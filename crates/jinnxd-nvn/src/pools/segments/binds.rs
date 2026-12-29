//! Pool storage and virtual mappings in the GPU address space, in executor order: the address
//! space binds each GPU-visible pool's storage at its own address and each mapped virtual unit
//! at its GPU address, and binds again where a pool, a release, a remap or a resident chunk's
//! arrival or departure changes what a unit shows.
use super::{AddressSpace, Rebind, UnitRun, imports::CELL_BYTES, units_over};
use crate::{
    pools::{HostPools, PoolBacking, live::LivePools},
    virtual_pools::{self, BackingAddress, MAPPING_UNIT},
};
use jinnxd_gpu::HostDriverError;
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_shader::device_address::{SEGMENT_STRIDE_BITS, SEGMENT_UNIT_BYTES};
use jinnxd_vulkan::{
    driver::{BufferIndex, DriverRecorder},
    gal::{OwnedBuffer, ThreadedRenderer},
};
use std::{cell::Cell, ops::Range};

// A virtual mapping unit binds as one unit of its segment.
const _: () = assert!(MAPPING_UNIT == SEGMENT_UNIT_BYTES);

impl HostPools {
    /// Whether binds wait for the end of the command.
    #[inline]
    pub(crate) fn has_deferred_binds(&self) -> bool {
        self.has_arrivals()
            || self
                .address_space
                .as_ref()
                .is_some_and(AddressSpace::has_deferred)
    }

    /// Sends the binds held until the end of a command, once its work was handed over.
    pub(crate) fn send_deferred_binds(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        match &mut self.address_space {
            Some(space) => space.send_deferred(recorder),
            None => Ok(()),
        }
    }

    /// The address space, started with nothing bound at its first use.
    pub(in crate::pools) fn address_space(
        &mut self,
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<&mut AddressSpace, HostDriverError> {
        if self.address_space.is_none() {
            let import = (!self.unit_homes()).then(|| self.segment_import());
            self.address_space = Some(AddressSpace::new(recorder, renderer.clone(), import)?);
        }
        Ok(self
            .address_space
            .as_mut()
            .expect("the address space started"))
    }

    /// Binds every GPU-visible pool's storage and the mappings of every addressed virtual pool
    /// (`VirtualExtents`) at the first command whose program accesses addresses, which reach
    /// memory the executor does not see.
    #[cold]
    pub(in crate::pools) fn bind_everything(
        &mut self,
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.address_space(renderer, recorder)?;
        let mut space = self
            .address_space
            .take()
            .expect("the address space started");
        let bound = self.bind_all(&mut space, recorder);
        space.everything_bound = bound.is_ok();
        self.address_space = Some(space);
        bound
    }

    fn bind_all(
        &self,
        space: &mut AddressSpace,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let covered = visible_storage(&self.live_pools, &(0..u64::MAX));
        let runs: Vec<UnitRun> = joined(covered.iter().map(units_over))
            .into_iter()
            .map(|gpu| UnitRun {
                process: gpu.start,
                gpu,
                pool: None,
            })
            .collect();
        let addressed: Vec<(u64, BackingAddress)> = self
            .virtual_addresses
            .iter()
            .filter(|(gpu, _)| self.virtual_pools.is_addressed(*gpu))
            .copied()
            .collect();
        let mut batch = Rebind::new();
        space.bind(
            &mut batch,
            &runs,
            &PoolView::new(&self.live_pools, &self.backing, &self.memory),
            recorder,
        )?;
        space.bind(
            &mut batch,
            &virtual_runs(&addressed),
            &PoolView::new(&self.live_pools, &self.backing, &self.memory),
            recorder,
        )?;
        space.commit(batch, recorder)
    }

    /// Binds the mapped units in `pool`, a virtual pool the game got its first address in, where
    /// everything programs can address is bound.
    pub(in crate::pools) fn bind_addressed(
        &mut self,
        pool: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if !self
            .address_space
            .as_ref()
            .is_some_and(AddressSpace::everything_bound)
        {
            return Ok(());
        }
        let first = self
            .virtual_addresses
            .partition_point(|&(gpu, _)| gpu < pool.start);
        let end = self
            .virtual_addresses
            .partition_point(|&(gpu, _)| gpu < pool.end);
        let units: Vec<u64> = self.virtual_addresses[first..end]
            .iter()
            .map(|&(gpu, _)| gpu)
            .collect();
        self.rebind_virtual(&units, recorder)
    }

    /// Binds the unbound units of the cells over `gpu`, a unit-aligned range that a buffer use
    /// reaches, to what the live pools or the virtual mappings hold there: a cell's units bind
    /// in one batch, so each run of them over one import or chunk is one sparse range. Units no
    /// pool or mapping reaches stay unbound.
    pub(in crate::pools) fn bind_for_use(
        &mut self,
        gpu: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(space) = &mut self.address_space else {
            return Ok(());
        };
        if space.unbound_runs(gpu.clone()).is_empty() {
            return Ok(());
        }
        let cells = gpu.start / CELL_BYTES * CELL_BYTES..gpu.end.next_multiple_of(CELL_BYTES);
        let unbound = space.unbound_runs(cells.clone());
        let mut batch = Rebind::new();
        if virtual_pools::WINDOW.contains(&gpu.start) {
            let first = self
                .virtual_addresses
                .partition_point(|&(unit, _)| unit < cells.start);
            let end = self
                .virtual_addresses
                .partition_point(|&(unit, _)| unit < cells.end);
            let mapped: Vec<(u64, BackingAddress)> = self.virtual_addresses[first..end]
                .iter()
                .filter(|(unit, _)| !space.is_bound(*unit))
                .copied()
                .collect();
            space.bind(
                &mut batch,
                &virtual_runs(&mapped),
                &PoolView::new(&self.live_pools, &self.backing, &self.memory),
                recorder,
            )?;
        } else {
            let covered = visible_storage(&self.live_pools, &cells);
            let runs: Vec<UnitRun> = unbound
                .iter()
                .flat_map(|run| {
                    covered.iter().filter_map(move |range| {
                        let units = units_over(range);
                        let start = units.start.max(run.start);
                        let end = units.end.min(run.end);
                        (start < end).then_some(start..end)
                    })
                })
                .map(|gpu| UnitRun {
                    process: gpu.start,
                    gpu,
                    pool: None,
                })
                .collect();
            space.bind(
                &mut batch,
                &runs,
                &PoolView::new(&self.live_pools, &self.backing, &self.memory),
                recorder,
            )?;
        }
        space.commit(batch, recorder)
    }

    /// Binds the bound units over `storage`, a GPU-visible pool's that was added or released,
    /// to what the live pools hold there, and every unit there once everything is bound; a
    /// unit that no live pool reaches is unbound. The units' attention bits are set: what they
    /// show changed.
    pub(in crate::pools) fn bind_storage(
        &mut self,
        storage: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(space) = &mut self.address_space else {
            return Ok(());
        };
        let span = units_over(storage);
        space.attend(span.clone());
        let covered = visible_storage(&self.live_pools, &span);
        let mut runs: Vec<UnitRun> = Vec::new();
        let mut unreached: Vec<Range<u64>> = Vec::new();
        for unit in span.clone().step_by(SEGMENT_UNIT_BYTES as usize) {
            let reached = covered
                .iter()
                .any(|range| range.start < unit + SEGMENT_UNIT_BYTES && unit < range.end);
            if !reached {
                match unreached.last_mut().filter(|run| run.end == unit) {
                    Some(run) => run.end += SEGMENT_UNIT_BYTES,
                    None => unreached.push(unit..unit + SEGMENT_UNIT_BYTES),
                }
            } else if !space.everything_bound() && !space.is_bound(unit) {
                continue;
            } else if let Some(run) = runs.last_mut().filter(|run| run.gpu.end == unit) {
                run.gpu.end += SEGMENT_UNIT_BYTES;
            } else {
                runs.push(UnitRun {
                    gpu: unit..unit + SEGMENT_UNIT_BYTES,
                    process: unit,
                    pool: None,
                });
            }
        }
        let mut batch = Rebind::new();
        for run in unreached {
            space.unbind(&mut batch, run);
        }
        space.bind(
            &mut batch,
            &runs,
            &PoolView::new(&self.live_pools, &self.backing, &self.memory),
            recorder,
        )?;
        space.commit(batch, recorder)
    }

    /// Binds again the units that show the bytes of `storage`, a resident chunk's that arrived or
    /// left: its identity units and the virtual units mapped onto it.
    pub(in crate::pools) fn rebind_chunk(
        &mut self,
        storage: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(space) = &self.address_space else {
            return Ok(());
        };
        if space.any_bound(units_over(storage)) {
            self.bind_storage(storage, recorder)?;
        }
        let space = self
            .address_space
            .as_ref()
            .expect("the address space started");
        let mapped: Vec<(u64, BackingAddress)> = self
            .virtual_addresses
            .iter()
            .filter(|(gpu, backing)| {
                backing.address < storage.end
                    && storage.start < backing.address + MAPPING_UNIT
                    && (space.is_bound(*gpu)
                        || space.everything_bound() && self.virtual_pools.is_addressed(*gpu))
            })
            .copied()
            .collect();
        if mapped.is_empty() {
            return Ok(());
        }
        let mut batch = Rebind::new();
        let space = self
            .address_space
            .as_mut()
            .expect("the address space started");
        space.bind(
            &mut batch,
            &virtual_runs(&mapped),
            &PoolView::new(&self.live_pools, &self.backing, &self.memory),
            recorder,
        )?;
        space.commit(batch, recorder)
    }

    /// Releases `buffers`, the buffers of resident chunks that left `storage`, once the binds
    /// that make the units that showed their memory show other memory are sent.
    pub(in crate::pools) fn release_chunk_buffers(
        &mut self,
        storage: &[Range<u64>],
        buffers: &[BufferIndex],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        for range in storage {
            self.rebind_chunk(range, recorder)?;
        }
        match &mut self.address_space {
            Some(space) => space.release_buffers(buffers, recorder),
            None => {
                for &buffer in buffers {
                    recorder.release_buffer(buffer);
                }
            }
        }
        Ok(())
    }

    /// Removes the imports that no unit shows and that a remap retired or no live pool
    /// overlaps, and returns their buffers, which the work recorded before may still read.
    pub(in crate::pools) fn release_unused_imports(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Vec<OwnedBuffer> {
        let Some(space) = &mut self.address_space else {
            return Vec::new();
        };
        let live_pools = &self.live_pools;
        let released =
            space.release_unused_imports(|span| live_pools.any_overlapping(span.clone()), recorder);
        released
            .into_iter()
            .map(|(buffer, index)| {
                self.composite.retire_source(index, recorder);
                buffer
            })
            .collect()
    }

    /// Gives the segments of the virtual units in `mapped` fresh written-page bitmaps before
    /// their mappings change, while a store in flight can still mark their old pages.
    pub(in crate::pools) fn replace_virtual_marks(
        &mut self,
        mapped: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(space) = &mut self.address_space else {
            return Ok(());
        };
        let strides = mapped.start >> SEGMENT_STRIDE_BITS..=(mapped.end - 1) >> SEGMENT_STRIDE_BITS;
        space.replace_marks(
            strides.map(|stride| stride as usize),
            &self.virtual_addresses,
            recorder,
        )
    }

    /// Binds the bound virtual units in `changed`, a mapping request's units in increasing
    /// order, and every one of an addressed pool once everything is bound, to what the mappings
    /// show now; an unmapped one is unbound. Their attention bits are set: what they show
    /// changed.
    pub(in crate::pools) fn rebind_virtual(
        &mut self,
        changed: &[u64],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(space) = &mut self.address_space else {
            return Ok(());
        };
        for run in unit_runs(changed) {
            space.attend(run);
        }
        let mut batch = Rebind::new();
        batch.follows_work = false;
        let changed: Vec<u64> = changed
            .iter()
            .copied()
            .filter(|&unit| {
                space.is_bound(unit)
                    || space.everything_bound() && self.virtual_pools.is_addressed(unit)
            })
            .collect();
        for run in unit_runs(&changed) {
            let at = self
                .virtual_addresses
                .partition_point(|&(gpu, _)| gpu < run.start);
            let shown = self
                .virtual_addresses
                .get(at)
                .filter(|(gpu, _)| *gpu == run.start);
            match shown {
                Some(&(_, backing)) => space.bind(
                    &mut batch,
                    &[UnitRun {
                        gpu: run,
                        process: backing.address,
                        pool: Some(backing.pool),
                    }],
                    &PoolView::new(&self.live_pools, &self.backing, &self.memory),
                    recorder,
                )?,
                None => space.unbind(&mut batch, run),
            }
        }
        space.commit(batch, recorder)
    }
}

fn visible_storage(live_pools: &LivePools, span: &Range<u64>) -> Vec<Range<u64>> {
    joined(
        live_pools
            .overlapping(span.clone())
            .filter(|pool| pool.in_segments)
            .map(crate::pools::live::LivePool::storage),
    )
}

/// `ranges` sorted, with overlapping and touching ranges joined.
fn joined(ranges: impl Iterator<Item = Range<u64>>) -> Vec<Range<u64>> {
    let mut ranges: Vec<_> = ranges.collect();
    ranges.sort_unstable_by_key(|range| range.start);
    let mut joined: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match joined.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => joined.push(range),
        }
    }
    joined
}

/// The runs of consecutive units among `units`, which are in increasing order.
fn unit_runs(units: &[u64]) -> impl Iterator<Item = Range<u64>> + '_ {
    units
        .chunk_by(|left, right| left + SEGMENT_UNIT_BYTES == *right)
        .map(|run| run[0]..run[run.len() - 1] + SEGMENT_UNIT_BYTES)
}

/// The mapped virtual units as runs onto consecutive storage of one physical pool.
fn virtual_runs(mappings: &[(u64, BackingAddress)]) -> Vec<UnitRun> {
    mappings
        .chunk_by(|(gpu, backing), (next_gpu, next)| {
            gpu + MAPPING_UNIT == *next_gpu
                && backing.pool == next.pool
                && backing.address + MAPPING_UNIT == next.address
        })
        .map(|run| UnitRun {
            gpu: run[0].0..run[run.len() - 1].0 + MAPPING_UNIT,
            process: run[0].1.address,
            pool: Some(run[0].1.pool),
        })
        .collect()
}

/// The pools' views of the memory units show: the storage and resident chunk over an address,
/// and the process memory.
pub(in crate::pools) struct PoolView<'a> {
    live_pools: &'a LivePools,
    backing: &'a PoolBacking,
    pub(in crate::pools) memory: &'a RetainedProcessMemory,
    /// Single-entry cursor `(min_unit, max_unit, id)` caching the sole `in_segments` live pool
    /// across sequential units inside a run.
    cached_pool: Cell<Option<(u64, u64, u32)>>,
}

impl<'a> PoolView<'a> {
    /// The view of the pools, borrowed apart from the address space that binds through it.
    pub(in crate::pools) fn new(
        live_pools: &'a LivePools,
        backing: &'a PoolBacking,
        memory: &'a RetainedProcessMemory,
    ) -> Self {
        Self {
            live_pools,
            backing,
            memory,
            cached_pool: Cell::new(None),
        }
    }
    /// The memory of the resident chunk that holds the whole unit at process address `unit`, of
    /// physical pool `pool` for a virtual unit and of the GPU-visible pool there otherwise.
    pub(in crate::pools) fn chunk_memory(
        &self,
        pool: Option<u32>,
        unit: u64,
    ) -> Option<(BufferIndex, u64)> {
        let PoolBacking::Resident { resident, .. } = self.backing else {
            return None;
        };
        let id = pool.or_else(|| {
            if let Some((min_unit, max_unit, cached_id)) = self.cached_pool.get()
                && unit >= min_unit
                && unit <= max_unit
            {
                return Some(cached_id);
            }
            let (id, cache_until) = self
                .live_pools
                .first_in_segments_overlapping(unit, SEGMENT_UNIT_BYTES)?;
            if let Some(max_unit) = cache_until {
                self.cached_pool.set(Some((unit, max_unit, id)));
            }
            Some(id)
        })?;
        resident.unit_memory(id, unit)
    }
}
