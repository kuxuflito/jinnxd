//! Ranges written by the GPU, each with the sync number of its last write.
use super::SharedBufferWeak;
use super::{
    BufferCacheError, BufferContext, BufferFlushAction,
    migration::{BufferMigration, BufferMigrationSpan},
};
use jinnxd_memory::{NonOverlappingRange, NonOverlappingRangeList};
use jinnxd_vulkan::GpuQueues;
use std::sync::{Arc, Mutex, RwLock, Weak};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferModifiedRange {
    pub(super) address: u64,
    pub(super) size: u64,
    pub(super) sync_number: u64,
    /// The queues of the channels whose work wrote the range.
    pub(super) queues: GpuQueues,
}

impl BufferModifiedRange {
    fn end(&self) -> u64 {
        self.address + self.size
    }
}

impl NonOverlappingRange for BufferModifiedRange {
    fn address(&self) -> u64 {
        self.address
    }
    fn end_address(&self) -> u64 {
        self.end()
    }
}

struct RangeSnapshot<'a> {
    spare: &'a Mutex<Vec<BufferModifiedRange>>,
    ranges: Vec<BufferModifiedRange>,
}
impl Drop for RangeSnapshot<'_> {
    fn drop(&mut self) {
        self.ranges.clear();
        let mut spare = self.spare.lock().unwrap();
        if spare.capacity() < self.ranges.capacity() {
            std::mem::swap(&mut *spare, &mut self.ranges);
        }
    }
}

/// Modified ranges shared by GPU writes and CPU-access flush callbacks.
/// A reader-writer lock protects the ranges. Separate migration locks allow
/// links to be read before taking the range lock and followed during flushes.
///
/// A flush holds the range lock from collecting its ranges until it has
/// written them to guest memory and marked them in the memory tracker, so a
/// precise write's `clear` falls wholly before or after the flush. The range
/// lock therefore comes before the tracker's monitor in the lock order, and
/// nothing takes it while holding that monitor: the tracker runs precise
/// actions, which clear ranges, after releasing it. The flush also holds it
/// across its wait for the render thread, so the render thread never takes it.
pub(crate) struct BufferModifiedRangeList {
    context: Arc<BufferContext>,
    /// The owning buffer and its flush action. Lists of multi-range buffers
    /// have neither.
    parent: Option<(SharedBufferWeak, BufferFlushAction)>,
    ranges: RwLock<NonOverlappingRangeList<BufferModifiedRange>>,
    /// Inactive metadata storage; callbacks own their snapshot without either lock.
    snapshot: Mutex<Vec<BufferModifiedRange>>,
    source: Mutex<Option<Arc<BufferMigration>>>,
    /// The list that inherited these ranges; flushes go there instead.
    migration_target: Mutex<Weak<BufferModifiedRangeList>>,
}

impl BufferModifiedRangeList {
    pub(super) fn new(
        context: Arc<BufferContext>,
        parent: Option<(SharedBufferWeak, BufferFlushAction)>,
    ) -> Self {
        Self {
            context,
            parent,
            ranges: RwLock::default(),
            snapshot: Mutex::default(),
            source: Mutex::new(None),
            migration_target: Mutex::new(Weak::new()),
        }
    }

    pub(crate) fn has_ranges(&self) -> bool {
        !self.ranges.read().unwrap().is_empty()
    }

    /// Calls `action` for parts of the range no modified range covers,
    /// under the read lock except for the
    /// part after the last overlap.
    pub(crate) fn exclude_modified_regions(
        &self,
        mut address: u64,
        mut size: u64,
        mut action: impl FnMut(u64, u64),
    ) {
        {
            let ranges = self.ranges.read().unwrap();
            for overlap in &ranges.items()[ranges.find_overlaps(address, size)] {
                if overlap.address > address {
                    action(address, overlap.address - address);
                }
                size = size.wrapping_sub(overlap.end().wrapping_sub(address));
                address = overlap.end();
            }
        }
        if (size as i64) > 0 {
            action(address, size);
        }
    }

    /// Marks the range modified at the current sync number, cutting into
    /// the ranges it overlaps.
    pub(crate) fn signal_modified(&self, address: u64, size: u64) {
        let end = address + size;
        let sync_number = self.context.sync.sync_number();
        let queues = GpuQueues::from(self.context.sync.channel_queue());
        let new = BufferModifiedRange {
            address,
            size,
            sync_number,
            queues,
        };
        let mut ranges = self.ranges.write().unwrap();
        let overlaps = ranges.find_overlaps(address, size);
        if overlaps.is_empty() {
            ranges.add(new);
            return;
        }
        let (first, last) = (overlaps.start, overlaps.end - 1);
        if first == last {
            let overlap = ranges.items()[first];
            if overlap.address == address && overlap.end() == end {
                ranges.update(first, |item| {
                    item.sync_number = sync_number;
                    item.queues |= queues;
                });
                return;
            }
            if overlap.address < address {
                ranges.update(first, |item| item.size = address - overlap.address);
                if overlap.end() > end {
                    ranges.add(BufferModifiedRange {
                        address: end,
                        size: overlap.end() - end,
                        sync_number: overlap.sync_number,
                        queues: overlap.queues,
                    });
                }
            } else if overlap.end() > end {
                ranges.update(first, |item| {
                    item.address = end;
                    item.size = overlap.end() - end;
                });
            } else {
                ranges.update(first, |item| *item = new);
                return;
            }
            ranges.add(new);
            return;
        }
        let (mut first_kept, mut last_kept) = (first as isize, last as isize);
        if ranges.items()[first].address < address {
            ranges.update(first, |item| item.size = address - item.address);
            first_kept += 1;
        }
        if ranges.items()[last].end() > end {
            ranges.update(last, |item| {
                item.size = item.end() - end;
                item.address = end;
            });
            last_kept -= 1;
        }
        if first_kept <= last_kept {
            let first_kept = first_kept as usize;
            ranges.remove_range(first_kept + 1..last_kept as usize + 1);
            ranges.update(first_kept, |item| *item = new);
        } else {
            ranges.add(new);
        }
    }

    /// Visits overlapping modified ranges, releasing the list lock before
    /// callbacks.
    pub(crate) fn get_ranges(
        &self,
        address: u64,
        size: u64,
        mut action: impl FnMut(u64, u64) -> Result<(), BufferCacheError>,
    ) -> Result<(), BufferCacheError> {
        let mut snapshot = RangeSnapshot {
            spare: &self.snapshot,
            ranges: std::mem::take(&mut *self.snapshot.lock().unwrap()),
        };
        {
            let ranges = self.ranges.read().unwrap();
            for overlap in &ranges.items()[ranges.find_overlaps(address, size)] {
                snapshot.ranges.try_reserve(1)?;
                snapshot.ranges.push(*overlap);
            }
        }
        for overlap in &snapshot.ranges {
            action(overlap.address, overlap.size)?;
        }
        Ok(())
    }

    /// Whether a modified range overlaps the region in the list its flushes
    /// reach, the migration target when there is one.
    pub(crate) fn has_unflushed_range(&self, address: u64, size: u64) -> bool {
        let target = self.migration_target.lock().unwrap().upgrade();
        match target {
            Some(target) => target.has_unflushed_range(address, size),
            None => self.has_range(address, size),
        }
    }

    pub(crate) fn has_range(&self, address: u64, size: u64) -> bool {
        let ranges = self.ranges.read().unwrap();
        ranges.find_overlap_fast(address, size).is_some()
    }

    /// Uses `action`, or reads the retained backing for an earlier sync
    /// when a migration is present.
    fn range_action_with_migration(
        &self,
        offset: u64,
        size: u64,
        sync_number: u64,
        action: &BufferFlushAction,
    ) -> Result<(), BufferCacheError> {
        let source = self.source.lock().unwrap().clone();
        match source {
            Some(source) => source.range_action_with_migration(offset, size, sync_number, action),
            None => action(offset, size, sync_number),
        }
    }

    /// Flushes the data of ranges completed by the waited sync within
    /// `address..end` and removes the flushed parts. A failed flush leaves
    /// its range and the later ones modified.
    fn remove_ranges_and_flush(
        &self,
        ranges: &mut NonOverlappingRangeList<BufferModifiedRange>,
        overlaps: &[BufferModifiedRange],
        highest_diff: i64,
        current_sync: u64,
        (address, end): (u64, u64),
    ) -> Result<(), BufferCacheError> {
        let Some((_, flush)) = &self.parent else {
            return Ok(());
        };
        let wait_sync = current_sync.wrapping_add(highest_diff as u64);
        for (index, overlap) in overlaps.iter().enumerate() {
            let diff = overlap.sync_number.wrapping_sub(current_sync) as i64;
            if diff > highest_diff {
                continue;
            }
            let clamp_address = address.max(overlap.address);
            let clamp_end = end.min(overlap.end());
            self.range_action_with_migration(
                clamp_address,
                clamp_end - clamp_address,
                wait_sync,
                flush,
            )?;
            if index == 0 || index == overlaps.len() - 1 {
                clear_part(ranges, overlap, clamp_address, clamp_end);
            } else if let Some(position) = position_of(ranges, overlap) {
                ranges.remove_at(position);
            }
        }
        Ok(())
    }

    /// On the CPU-access thread, waits for the latest sync older than the
    /// current one that wrote part of the region,
    /// then flushes and removes the ranges it completed. Ranges of the
    /// current sync stay modified.
    pub(crate) fn wait_for_and_flush_ranges(
        &self,
        address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        let end = address + size;
        let current_sync = self.context.sync.sync_number();
        let target = self.migration_target.lock().unwrap().upgrade();
        if let Some(target) = target {
            return target.wait_for_and_flush_ranges(address, size);
        }
        // Keep range updates excluded until the wait and flush complete.
        let mut ranges = self.ranges.write().unwrap();
        // Inheritance can publish its redirect while this access waits for
        // the range lock. Derive overlaps and markers only in its destination.
        let target = self.migration_target.lock().unwrap().upgrade();
        if let Some(target) = target {
            drop(ranges);
            return target.wait_for_and_flush_ranges(address, size);
        }
        let overlaps = ranges.items()[ranges.find_overlaps(address, size)].to_vec();
        let highest_diff = overlaps
            .iter()
            .map(|overlap| overlap.sync_number.wrapping_sub(current_sync) as i64)
            .filter(|diff| *diff < 0)
            .max();
        let Some(highest_diff) = highest_diff else {
            return Ok(());
        };
        // Only the work of the channels that wrote the ranges is waited for.
        let queues = overlaps
            .iter()
            .filter(|overlap| overlap.sync_number.wrapping_sub(current_sync) as i64 <= highest_diff)
            .fold(GpuQueues::NONE, |queues, overlap| queues | overlap.queues);
        self.context
            .renderer
            .wait_channel_sync(current_sync.wrapping_add(highest_diff as u64), queues)?;
        self.remove_ranges_and_flush(
            &mut ranges,
            &overlaps,
            highest_diff,
            current_sync,
            (address, end),
        )
    }

    /// Takes over `from`'s ranges and returns their write markers for arming.
    /// The migration retains its backing until the copy completes.
    pub(crate) fn inherit_ranges(
        self: &Arc<Self>,
        from: &BufferModifiedRangeList,
    ) -> Vec<BufferModifiedRange> {
        // Exclude source flushes until the destination owns the snapshot.
        let from_ranges = from.ranges.write().unwrap();
        let inherited = from_ranges.items().to_vec();
        if let Some((parent, flush)) = &from.parent
            && let Some(parent) = parent.upgrade()
        {
            let old_migration = from.source.lock().unwrap().clone();
            parent.increment_reference_count();
            let dispose_parent = parent.clone();
            let span = BufferMigrationSpan::new(
                &parent,
                Arc::new(move || dispose_parent.decrement_reference_count()),
                flush.clone(),
                old_migration,
            );
            let mut source = self.source.lock().unwrap();
            match &*source {
                Some(migration) => migration.add_span_to_end(span),
                None => {
                    let migration = Arc::new(BufferMigration::new(
                        vec![span],
                        Arc::downgrade(self),
                        self.context.sync.sync_number(),
                    ));
                    *source = Some(migration.clone());
                    self.context.sync.register_buffer_migration(migration);
                }
            }
        }
        {
            let mut ranges = self.ranges.write().unwrap();
            for range in &inherited {
                ranges.add(*range);
            }
            // A callback that follows this redirect must find every inherited
            // range, even when it bypasses the source range lock.
            *from.migration_target.lock().unwrap() = Arc::downgrade(self);
        }
        drop(from_ranges);
        inherited
    }

    /// Until the current sync completes, flushes read
    /// the parent's current backing, which a backing change replaces.
    pub(crate) fn self_migration(self: &Arc<Self>) {
        let Some((parent, _)) = &self.parent else {
            return;
        };
        let Some(parent) = parent.upgrade() else {
            return;
        };
        let source = self.source.lock().unwrap().clone();
        let span = BufferMigrationSpan::new(
            &parent,
            parent.snapshot_dispose_action(),
            parent.snapshot_flush_action(),
            source,
        );
        let migration = Arc::new(BufferMigration::new(
            vec![span],
            Arc::downgrade(self),
            self.context.sync.sync_number(),
        ));
        self.context
            .sync
            .register_buffer_migration(migration.clone());
        *self.source.lock().unwrap() = Some(migration);
    }

    pub(crate) fn remove_migration(&self, migration: &BufferMigration) {
        let mut source = self.source.lock().unwrap();
        if source
            .as_ref()
            .is_some_and(|source| std::ptr::eq(Arc::as_ptr(source), migration))
        {
            *source = None;
        }
    }

    pub(crate) fn clear(&self, address: u64, size: u64) {
        let end = address + size;
        let mut ranges = self.ranges.write().unwrap();
        let overlaps = ranges.find_overlaps(address, size);
        if overlaps.is_empty() {
            return;
        }
        let first = ranges.items()[overlaps.start];
        let last = ranges.items()[overlaps.end - 1];
        ranges.remove_range(overlaps);
        if first.address < address {
            ranges.add(BufferModifiedRange {
                address: first.address,
                size: address - first.address,
                sync_number: first.sync_number,
                queues: first.queues,
            });
        }
        if last.end() > end {
            ranges.add(BufferModifiedRange {
                address: end,
                size: last.end() - end,
                sync_number: last.sync_number,
                queues: last.queues,
            });
        }
    }

    pub(crate) fn clear_all(&self) {
        self.ranges.write().unwrap().clear();
    }
}

/// The position of `overlap` in `ranges`, if it is still there.
fn position_of(
    ranges: &NonOverlappingRangeList<BufferModifiedRange>,
    overlap: &BufferModifiedRange,
) -> Option<usize> {
    let positions = ranges.find_overlaps(overlap.address, overlap.size);
    ranges.items()[positions.clone()]
        .iter()
        .position(|item| item == overlap)
        .map(|index| positions.start + index)
}

/// Removes `address..end` of `overlap`, keeping its parts outside.
fn clear_part(
    ranges: &mut NonOverlappingRangeList<BufferModifiedRange>,
    overlap: &BufferModifiedRange,
    address: u64,
    end: u64,
) {
    let Some(position) = position_of(ranges, overlap) else {
        return;
    };
    if overlap.address < address {
        ranges.update(position, |item| item.size = address - overlap.address);
        if overlap.end() > end {
            ranges.add(BufferModifiedRange {
                address: end,
                size: overlap.end() - end,
                sync_number: overlap.sync_number,
                queues: overlap.queues,
            });
        }
    } else if overlap.end() > end {
        ranges.update(position, |item| {
            item.address = end;
            item.size = overlap.end() - end;
        });
    } else {
        ranges.remove_at(position);
    }
}
