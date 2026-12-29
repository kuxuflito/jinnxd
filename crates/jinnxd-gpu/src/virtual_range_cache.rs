//! Physical translations cached by their GPU virtual range.
use crate::{GpuAddressSpace, MapError, buffers::SPARSE_BUFFER_ALIGNMENT_SIZE};
use jinnxd_memory::{MemoryRange, MultiRange, NonOverlappingRange, NonOverlappingRangeList};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

struct VirtualRange {
    address: u64,
    size: u64,
    range: MultiRange,
}
impl NonOverlappingRange for VirtualRange {
    fn address(&self) -> u64 {
        self.address
    }
    fn end_address(&self) -> u64 {
        self.address + self.size
    }
}

#[derive(Default)]
pub(super) struct VirtualRangeCache {
    ranges: Mutex<NonOverlappingRangeList<VirtualRange>>,
    deferred_unmaps: Mutex<Vec<MemoryRange>>,
    has_deferred_unmaps: AtomicBool,
}
impl VirtualRangeCache {
    pub(super) fn enqueue_unmap(&self, address: u64, size: u64) {
        self.deferred_unmaps
            .lock()
            .unwrap()
            .push(MemoryRange::new(address, size));
        self.has_deferred_unmaps.store(true, Ordering::Release);
    }

    pub(super) fn get_or_add(
        &self,
        maps: &GpuAddressSpace,
        address: u64,
        size: u64,
    ) -> Result<(bool, MultiRange), MapError> {
        let mut ranges = self.ranges.lock().unwrap();
        if self.has_deferred_unmaps.swap(false, Ordering::AcqRel) {
            for unmapped in self.deferred_unmaps.lock().unwrap().drain(..) {
                let overlaps = ranges.find_overlaps(unmapped.address, unmapped.size);
                ranges.remove_range(overlaps);
            }
        }
        let overlaps = ranges.find_overlaps(address, size);
        let (found, range) = if overlaps.is_empty() {
            let range = maps.physical_regions(address, size)?;
            ranges.add(VirtualRange {
                address,
                size,
                range: range.clone(),
            });
            (false, range)
        } else {
            let first = &ranges.items()[overlaps.start];
            let end = address.checked_add(size).ok_or(MapError::OutOfRange)?;
            if first.address <= address && first.end_address() >= end {
                let found = first.range.count() == 1 || is_sparse_aligned(&first.range);
                (found, first.range.slice(address - first.address, size))
            } else {
                let start = address.min(first.address);
                let end = end.max(ranges.items()[overlaps.end - 1].end_address());
                let range = maps.physical_regions(start, end - start)?;
                ranges.remove_range(overlaps);
                ranges.add(VirtualRange {
                    address: start,
                    size: end - start,
                    range: range.clone(),
                });
                (false, range.slice(address - start, size))
            }
        };
        Ok((found, range))
    }
}

pub(super) fn normalize(range: MultiRange, size: u64) -> MultiRange {
    if is_sparse_aligned(&range) {
        range
    } else {
        // Ranges outside sparse alignment rules become one contiguous range
        // from the first CPU address. Guest compatibility is unverified.
        MultiRange::new(range.sub_range(0).address, size)
    }
}

fn is_sparse_aligned(range: &MultiRange) -> bool {
    let mask = SPARSE_BUFFER_ALIGNMENT_SIZE - 1;
    if range.count() == 1 {
        return range.sub_range(0).address & mask == 0;
    }
    range.sub_ranges().enumerate().all(|(index, sub_range)| {
        (index == 0 || sub_range.is_unmapped() || sub_range.address & mask == 0)
            && (index == range.count() - 1 || sub_range.size & mask == 0)
    })
}
