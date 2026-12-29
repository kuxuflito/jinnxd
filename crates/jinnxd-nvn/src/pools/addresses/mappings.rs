//! Resolves table entries against the executor's pool snapshots and virtual mappings.
use crate::{
    pools::{HostPools, windows},
    virtual_pools::{self, BackingAddress},
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_memory::PAGE_SIZE;
use jinnxd_vulkan::driver::DriverRecorder;
use std::ops::Range;

impl HostPools {
    /// Fills one copy leaf from windows over live pools visible to this submission; `entry`
    /// names the request in a fault.
    pub(super) fn fill_address_copies(
        &mut self,
        leaf: Range<u64>,
        entries: &mut [u64],
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        for index in 0..self.ranges.ranges.len() {
            let (start, end, id) = self.ranges.ranges[index];
            if start >= leaf.end {
                break;
            }
            if end > leaf.start {
                let span = start.max(leaf.start)..end.min(leaf.end);
                self.fill_copy_span(id, span, (leaf.start, entries), entry, recorder, context)?;
            }
        }
        Ok(())
    }

    pub(super) fn fill_copy_span(
        &mut self,
        id: u32,
        span: Range<u64>,
        leaf_entries: (u64, &mut [u64]),
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        self.fill_copy_span_backing(id, span, leaf_entries, entry, recorder, context)
    }

    /// Splits large address spans up to the DMA-buf segment limit when importing.
    pub(in crate::pools) fn fill_imported_copy_span(
        &mut self,
        (id, span): (u32, Range<u64>),
        (leaf_start, entries): (u64, &mut [u64]),
        max_ranges: usize,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let mut start = span.start;
        while start < span.end {
            let end = ((start / windows::STRIDE + 1) * windows::STRIDE).min(span.end);
            let piece = match self.windows_find(&(start..end)) {
                Some(piece) => piece,
                None => {
                    let end = self.address_backing_end(start..end, max_ranges);
                    self.piece(id, start..end, entry, recorder, context.gal())?
                }
            };
            let next = end.min(piece.end);
            for address in (start..next).step_by(PAGE_SIZE as usize) {
                entries[((address - leaf_start) / PAGE_SIZE) as usize] =
                    piece.device_address_of(address);
            }
            start = next;
        }
        Ok(())
    }

    /// Applies validated mapping units in command order. Old and new physical copy leaves
    /// may lose or gain pages even when the physical pool's identity address is unavailable;
    /// the address space binds the units a request changed. Each request replaces its run of
    /// units at once.
    pub(crate) fn map_virtual(
        &mut self,
        mappings: &[virtual_pools::AddressMapping],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        use virtual_pools::MAPPING_UNIT;
        let mut changed = false;
        let mut changed_units = Vec::new();
        for mapping in mappings {
            let first = self
                .virtual_addresses
                .partition_point(|&(gpu, _)| gpu < mapping.gpu.start);
            let end = self
                .virtual_addresses
                .partition_point(|&(gpu, _)| gpu < mapping.gpu.end);
            // The pool's checked storage holds every unit of the physical range, so the
            // backing addresses stay inside process memory.
            let unit = |gpu: u64| {
                mapping.storage.map(|backing| BackingAddress {
                    address: backing.address + (gpu - mapping.gpu.start),
                    ..backing
                })
            };
            let mut old = self.virtual_addresses[first..end].iter().peekable();
            changed_units.clear();
            for gpu in mapping.gpu.clone().step_by(MAPPING_UNIT as usize) {
                let previous = old
                    .next_if(|&&(at, _)| at == gpu)
                    .map(|&(_, backing)| backing);
                let storage = unit(gpu);
                if previous == storage {
                    continue;
                }
                changed_units.push(gpu);
                if let Some(dirty) = &mut self.address_dirty {
                    dirty.push(gpu..gpu + MAPPING_UNIT);
                    dirty.extend(
                        previous
                            .into_iter()
                            .chain(storage)
                            .map(|backing| backing.address..backing.address + MAPPING_UNIT),
                    );
                }
            }
            if changed_units.is_empty() {
                continue;
            }
            self.replace_virtual_marks(&mapping.gpu, recorder)?;
            let mapped: Vec<(u64, BackingAddress)> = mapping
                .gpu
                .clone()
                .step_by(MAPPING_UNIT as usize)
                .filter_map(|gpu| Some((gpu, unit(gpu)?)))
                .collect();
            let replaced: Vec<(u64, BackingAddress)> = self
                .virtual_addresses
                .splice(first..end, mapped.iter().copied())
                .collect();
            if recorder.address_segments() {
                if !replaced.is_empty() {
                    for (gpu, backing) in replaced {
                        self.virtual_by_storage.remove(&(backing.address, gpu));
                    }
                    self.virtual_storage_filter.mark_removed();
                }
                for &(gpu, backing) in &mapped {
                    self.virtual_by_storage.insert((backing.address, gpu));
                    self.virtual_storage_filter.insert(backing.address);
                }
            }
            self.composite.invalidate(&mapping.gpu, recorder);
            self.rebind_virtual(&changed_units, recorder)?;
            changed = true;
        }
        if changed {
            self.generation += 1;
        }
        Ok(())
    }

    pub(super) fn fill_virtual_pages(&self, leaf: Range<u64>, entries: &mut [u32]) {
        use virtual_pools::MAPPING_UNIT;
        let first = self
            .virtual_addresses
            .partition_point(|&(gpu, _)| gpu < leaf.start);
        for &(gpu, storage) in self.virtual_addresses[first..]
            .iter()
            .take_while(|&&(gpu, _)| gpu < leaf.end)
        {
            let start = ((gpu - leaf.start) / PAGE_SIZE) as usize;
            let first_page = (storage.address / PAGE_SIZE) as u32;
            for (index, entry) in entries[start..][..(MAPPING_UNIT / PAGE_SIZE) as usize]
                .iter_mut()
                .enumerate()
            {
                *entry = first_page + index as u32;
            }
        }
    }

    pub(super) fn fill_virtual_copies(
        &mut self,
        leaf: Range<u64>,
        entries: &mut [u64],
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        for index in 0..self.virtual_addresses.len() {
            let (_, backing) = self.virtual_addresses[index];
            let storage = backing.address;
            let start = storage.max(leaf.start);
            let end = (storage + virtual_pools::MAPPING_UNIT).min(leaf.end);
            if start >= end {
                continue;
            }
            let first = ((start - leaf.start) / PAGE_SIZE) as usize;
            let count = ((end - start) / PAGE_SIZE) as usize;
            if entries[first..first + count]
                .iter()
                .all(|&entry| entry != 0)
            {
                continue;
            }
            self.fill_copy_span(
                backing.pool,
                start..end,
                (leaf.start, entries),
                entry,
                recorder,
                context,
            )?;
        }
        Ok(())
    }

    /// A single import can span consecutive guest pages on the same backing up to its range limit.
    fn address_backing_end(&self, span: Range<u64>, max_ranges: usize) -> u64 {
        let mapped = self
            .memory
            .device_view()
            .resolve_mapped(span.start, span.end - span.start);
        let Some((_, first)) = mapped.first().filter(|(start, _)| *start == span.start) else {
            return span.end;
        };
        let mut end = span.start;
        let mut previous_end = None;
        let mut ranges = 0;
        for (start, pages) in &mapped {
            if *start != end || !first.backing().shares_storage_with(pages.backing()) {
                break;
            }
            if previous_end != Some(pages.offset()) {
                if ranges == max_ranges {
                    break;
                }
                ranges += 1;
            }
            end += pages.size();
            previous_end = Some(pages.offset() + pages.size());
        }
        end
    }
}
