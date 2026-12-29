use super::{
    Inner, Permission, RegionProtection, RegionTarget, monitor::Guard, region::RegionState,
};
use crate::GuestMemoryError;
use std::{
    cell::UnsafeCell,
    collections::{BTreeMap, VecDeque},
    convert::Infallible,
    ops::Range,
    sync::{Arc, Weak},
};

/// Weak backlinks avoid a cycle with virtual regions' retained handle owners.
/// Every access holds the owning tracking monitor; none invokes callbacks.
#[derive(Default)]
pub(super) struct ChildRegions(UnsafeCell<Vec<Weak<VirtualRegion>>>);
// SAFETY: every access uses with under the owning tracker's monitor guard;
// no child-vector borrow survives its closure.
unsafe impl Sync for ChildRegions {}
impl ChildRegions {
    pub(super) fn len(&self, guard: &Guard<'_>) -> usize {
        self.with(guard, |children| children.len())
    }
    fn with<R>(
        &self,
        _guard: &Guard<'_>,
        action: impl FnOnce(&mut Vec<Weak<VirtualRegion>>) -> R,
    ) -> R {
        // SAFETY: the caller holds the owning monitor; actions neither lend the
        // vector nor invoke callbacks that could reenter and mutate it.
        action(unsafe { &mut *self.0.get() })
    }
    fn add(&self, region: &Arc<VirtualRegion>, guard: &Guard<'_>) {
        self.with(guard, |children| children.push(Arc::downgrade(region)));
    }
    fn remove(&self, region: &Arc<VirtualRegion>, guard: &Guard<'_>) {
        self.with(guard, |children| {
            children.retain(|child| !std::ptr::eq(child.as_ptr(), Arc::as_ptr(region)))
        });
    }
    fn clear(&self, guard: &Guard<'_>) {
        self.with(guard, Vec::clear);
    }
    pub(super) fn update(
        &self,
        inner: &Inner,
        guard: &Guard<'_>,
    ) -> Result<bool, GuestMemoryError> {
        self.with(guard, |children| {
            let mut changed = false;
            // Protection updates only replace atomic tags or call the host
            // protection syscall. They cannot call back, unlock, split or remove
            // children while this iterator borrows the vector.
            for child in children.iter().filter_map(Weak::upgrade) {
                changed |= child.update(inner, guard)?;
            }
            Ok(changed)
        })
    }
    /// Adds the protection changes of these regions to `batch`; returns
    /// whether any region changes.
    pub(super) fn collect(&self, batch: &mut ProtectionBatch, guard: &Guard<'_>) -> bool {
        self.with(guard, |children| {
            let mut changed = false;
            for child in children.iter().filter_map(Weak::upgrade) {
                changed |= batch.add(child, guard);
            }
            changed
        })
    }
    /// Adds protection changes when tightening a handle to `required`. Regions whose applied
    /// protection is already at least as strict as `required` skip scanning sibling handles.
    pub(super) fn collect_tighten(
        &self,
        required: Permission,
        batch: &mut ProtectionBatch,
        guard: &Guard<'_>,
    ) -> bool {
        self.with(guard, |children| {
            let mut changed = false;
            for child in children.iter().filter_map(Weak::upgrade) {
                if child.already_at_least_as_strict(required, guard) {
                    continue;
                }
                changed |= batch.add(child, guard);
            }
            changed
        })
    }
}

/// Whether applying `protection` over `last`, the region's last applied protection, changes
/// its permission; a change of the notice state alone needs no protection call.
fn permission_changes(last: Option<RegionProtection>, protection: RegionProtection) -> bool {
    last.is_none_or(|last| last.permission != protection.permission)
}

/// Protection changes of several virtual regions, each with whether its permission changes.
/// Adjacent regions of one target that change to the same permission share one protection
/// call; a region whose permission stays makes none.
#[derive(Default)]
pub(super) struct ProtectionBatch(Vec<(Arc<VirtualRegion>, RegionProtection, bool)>);
impl ProtectionBatch {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }
    fn add(&mut self, region: Arc<VirtualRegion>, guard: &Guard<'_>) -> bool {
        let (_, protection, last) = region.required(guard);
        if last == Some(protection) {
            return false;
        }
        self.0
            .push((region, protection, permission_changes(last, protection)));
        true
    }
    pub(super) fn apply(
        &mut self,
        inner: &Inner,
        guard: &Guard<'_>,
    ) -> Result<(), GuestMemoryError> {
        let result = self.apply_changes(inner, guard);
        self.0.clear();
        result
    }
    fn apply_changes(&mut self, inner: &Inner, guard: &Guard<'_>) -> Result<(), GuestMemoryError> {
        let key = |region: &VirtualRegion| {
            (
                region.target == RegionTarget::Guest,
                region.range(guard).start,
            )
        };
        self.0.sort_unstable_by_key(|(region, _, _)| key(region));
        self.0
            .dedup_by(|(next, _, _), (region, _, _)| Arc::ptr_eq(next, region));
        let mut first = 0;
        while first < self.0.len() {
            let (region, protection, protect) = &self.0[first];
            let target = region.target;
            let mut range = region.range(guard);
            let mut next = first + 1;
            while *protect
                && let Some((following, following_protection, true)) = self.0.get(next)
                && following.target == target
                && following_protection.permission == protection.permission
                && following.range(guard).start == range.end
            {
                range.end = following.range(guard).end;
                next += 1;
            }
            if *protect {
                inner.reprotect_range(range, protection.permission, target)?;
            }
            for (region, protection, _) in &self.0[first..next] {
                region.applied(*protection, inner, guard);
            }
            first = next;
        }
        Ok(())
    }
}

struct RegionData {
    range: Range<u64>,
    handles: Vec<Arc<RegionState>>,
    last: Option<RegionProtection>,
}

/// Every data access is scoped under this tracker's recursive monitor. No data
/// reference survives a callback; signals retain individual region owners.
pub(super) struct VirtualRegion {
    target: RegionTarget,
    data: UnsafeCell<RegionData>,
}
// SAFETY: the owning tracker's monitor serializes every RegionData access.
unsafe impl Send for VirtualRegion {}
// SAFETY: metadata borrows end before callbacks release or reenter that monitor.
unsafe impl Sync for VirtualRegion {}
impl VirtualRegion {
    fn with<R>(&self, _guard: &Guard<'_>, action: impl FnOnce(&mut RegionData) -> R) -> R {
        // SAFETY: callers hold the owning tracking monitor, and these private
        // metadata closures neither invoke user code nor lend data outside.
        action(unsafe { &mut *self.data.get() })
    }
    fn new(
        range: Range<u64>,
        target: RegionTarget,
        last: Option<RegionProtection>,
        handles: Vec<Arc<RegionState>>,
        guard: &Guard<'_>,
    ) -> Arc<Self> {
        let region = Arc::new(Self {
            target,
            data: UnsafeCell::new(RegionData {
                range,
                handles,
                last,
            }),
        });
        region.with(guard, |data| {
            for handle in &data.handles {
                handle.children.add(&region, guard);
            }
        });
        region
    }
    pub fn range(&self, guard: &Guard<'_>) -> Range<u64> {
        self.with(guard, |data| data.range.clone())
    }
    pub fn handle(&self, guard: &Guard<'_>, index: usize) -> Option<Arc<RegionState>> {
        self.with(guard, |data| data.handles.get(index).cloned())
    }
    pub fn handles(&self, guard: &Guard<'_>) -> Vec<Arc<RegionState>> {
        self.with(guard, |data| data.handles.clone())
    }
    pub fn invalidate(&self, guard: &Guard<'_>) {
        self.with(guard, |data| data.last = None);
    }
    fn tracks(&self, id: i32, guard: &Guard<'_>) -> bool {
        self.with(guard, |data| {
            data.handles.iter().any(|handle| handle.id == id)
        })
    }
    /// Whether the applied protection already restricts the access `required` restricts. A
    /// region of notice pages is reconsidered: the tightening handle may end its notices.
    fn already_at_least_as_strict(&self, required: Permission, guard: &Guard<'_>) -> bool {
        self.with(guard, |data| {
            matches!(
                (data.last, required),
                (
                    Some(RegionProtection {
                        permission: Permission::None,
                        ..
                    }),
                    _
                ) | (
                    Some(RegionProtection {
                        permission: Permission::Read,
                        noticed: false,
                    }),
                    Permission::Read
                )
            )
        })
    }
    /// The range, the protection its handles require and the last applied protection. The
    /// pages of a managed region are notice pages when it is write-tracked only for handles
    /// with write notices.
    fn required(
        &self,
        guard: &Guard<'_>,
    ) -> (Range<u64>, RegionProtection, Option<RegionProtection>) {
        self.with(guard, |data| {
            let mut permission = Permission::ReadWrite;
            let mut noticed = self.target == RegionTarget::Managed;
            for handle in &data.handles {
                let required = handle.required_permission();
                noticed &= required != Permission::Read || handle.has_write_notices();
                permission = permission.intersection(required);
                if permission == Permission::None {
                    break;
                }
            }
            let protection = RegionProtection {
                permission,
                noticed: noticed && permission == Permission::Read,
            };
            (data.range.clone(), protection, data.last)
        })
    }
    pub(super) fn update(
        &self,
        inner: &Inner,
        guard: &Guard<'_>,
    ) -> Result<bool, GuestMemoryError> {
        let (range, protection, last) = self.required(guard);
        if last == Some(protection) {
            return Ok(false);
        }
        if permission_changes(last, protection) {
            inner.reprotect_range(range, protection.permission, self.target)?;
        }
        self.applied(protection, inner, guard);
        Ok(true)
    }
    /// Records `protection` as applied after its permission was, and makes the pages notice
    /// pages or ends their notices when that changed or is unknown.
    fn applied(&self, protection: RegionProtection, inner: &Inner, guard: &Guard<'_>) {
        let (range, last) = self.with(guard, |data| {
            (data.range.clone(), data.last.replace(protection))
        });
        if self.target == RegionTarget::Managed
            && last.is_none_or(|last| last.noticed != protection.noticed)
        {
            inner.set_notices(range, protection.noticed);
        }
    }
    fn split(&self, address: u64, guard: &Guard<'_>) -> Arc<Self> {
        self.with(guard, |data| {
            let upper = Self::new(
                address..data.range.end,
                self.target,
                data.last,
                data.handles.clone(),
                guard,
            );
            data.range.end = address;
            upper
        })
    }
    fn add(self: &Arc<Self>, handle: &Arc<RegionState>, guard: &Guard<'_>) {
        self.with(guard, |data| data.handles.push(handle.clone()));
        handle.children.add(self, guard);
    }
    fn remove(&self, handle: &Arc<RegionState>, guard: &Guard<'_>) -> bool {
        self.remove_many(std::iter::once(handle), guard)
    }
    fn remove_many<'a>(
        &self,
        handles: impl IntoIterator<Item = &'a Arc<RegionState>>,
        guard: &Guard<'_>,
    ) -> bool {
        self.with(guard, |data| {
            for handle in handles {
                if let Some(pos) = data
                    .handles
                    .iter()
                    .position(|entry| Arc::ptr_eq(entry, handle))
                {
                    data.handles.swap_remove(pos);
                }
            }
            data.handles.is_empty()
        })
    }
}

#[derive(Default)]
pub(super) struct Regions(BTreeMap<u64, Arc<VirtualRegion>>);
impl Regions {
    /// Regions overlapping the range. An empty range selects the region that
    /// strictly contains its address.
    pub fn select(&self, range: Range<u64>, guard: &Guard<'_>) -> Vec<Arc<VirtualRegion>> {
        self.overlapping(range, guard).cloned().collect()
    }
    /// The regions `select` returns that hold a handle of `id`.
    pub(super) fn select_tracking(
        &self,
        range: Range<u64>,
        id: i32,
        guard: &Guard<'_>,
    ) -> Vec<Arc<VirtualRegion>> {
        self.overlapping(range, guard)
            .filter(|region| region.tracks(id, guard))
            .cloned()
            .collect()
    }
    fn overlapping<'a>(
        &'a self,
        range: Range<u64>,
        guard: &'a Guard<'_>,
    ) -> impl Iterator<Item = &'a Arc<VirtualRegion>> {
        let leading = self
            .0
            .range(..range.start)
            .next_back()
            .map(|(_, region)| region)
            .filter(|region| region.range(guard).end > range.start);
        let tail = if range.start < range.end {
            Some(
                self.0
                    .range(range.start..range.end)
                    .map(|(_, region)| region),
            )
        } else {
            None
        };
        leading.into_iter().chain(tail.into_iter().flatten())
    }
    pub fn insert(
        &mut self,
        range: Range<u64>,
        handle: &Arc<RegionState>,
        target: RegionTarget,
        guard: &Guard<'_>,
    ) {
        if let Some((_, prev)) = self.0.range(..range.start).next_back()
            && prev.range(guard).end > range.start
        {
            let upper = prev.split(range.start, guard);
            self.0.insert(range.start, upper);
        }
        let mut cursor = range.start;
        while cursor < range.end {
            match self.0.range(cursor..range.end).next() {
                None => {
                    self.0.insert(
                        cursor,
                        VirtualRegion::new(
                            cursor..range.end,
                            target,
                            None,
                            vec![handle.clone()],
                            guard,
                        ),
                    );
                    cursor = range.end;
                }
                Some((&start, _)) if start > cursor => {
                    self.0.insert(
                        cursor,
                        VirtualRegion::new(
                            cursor..start,
                            target,
                            None,
                            vec![handle.clone()],
                            guard,
                        ),
                    );
                    cursor = start;
                }
                Some((_, region)) => {
                    let region = region.clone();
                    if region.range(guard).end > range.end {
                        let upper = region.split(range.end, guard);
                        self.0.insert(range.end, upper);
                    }
                    cursor = region.range(guard).end;
                    region.add(handle, guard);
                }
            }
        }
    }
    pub fn remove(
        &mut self,
        handle: &Arc<RegionState>,
        inner: &Inner,
        range: Range<u64>,
        guard: &Guard<'_>,
    ) -> Result<(), GuestMemoryError> {
        self.remove_from_overlapping(handle, range, guard, |region| {
            region.update(inner, guard)?;
            handle.children.remove(region, guard);
            Ok(())
        })
    }
    /// Removes `handle` from the regions overlapping `range`, passing each to `left` before
    /// dropping the regions it leaves empty.
    fn remove_from_overlapping<E>(
        &mut self,
        handle: &Arc<RegionState>,
        range: Range<u64>,
        guard: &Guard<'_>,
        mut left: impl FnMut(&Arc<VirtualRegion>) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut empty_keys = Vec::new();
        for region in self.overlapping(range, guard) {
            let empty = region.remove(handle, guard);
            left(region)?;
            if empty {
                empty_keys.push(region.range(guard).start);
            }
        }
        for key in empty_keys {
            self.0.remove(&key);
        }
        Ok(())
    }
    /// Inserts a batch of `(range, handle)` entries under the caller's monitor guard.
    pub(super) fn insert_batch(
        &mut self,
        items: &[(Range<u64>, Arc<RegionState>)],
        target: RegionTarget,
        guard: &Guard<'_>,
    ) {
        if let [(range, handle)] = items {
            self.insert(range.clone(), handle, target, guard);
            return;
        }
        let mut sorted: Vec<(u64, u64, &Arc<RegionState>)> = items
            .iter()
            .filter(|(range, _)| range.start < range.end)
            .map(|(range, handle)| (range.start, range.end, handle))
            .collect();
        if sorted.is_empty() {
            return;
        }
        sorted.sort_unstable_by_key(|&(start, end, _)| (start, end));
        let mut index = 0;
        while index < sorted.len() {
            let start = sorted[index].0;
            let mut end = sorted[index].1;
            let mut end_index = index + 1;
            while let Some(&(next_start, next_end, _)) = sorted.get(end_index)
                && next_start <= end
            {
                end = end.max(next_end);
                end_index += 1;
            }
            self.insert_cluster(&sorted[index..end_index], start..end, target, guard);
            index = end_index;
        }
    }
    fn insert_cluster(
        &mut self,
        cluster: &[(u64, u64, &Arc<RegionState>)],
        span: Range<u64>,
        target: RegionTarget,
        guard: &Guard<'_>,
    ) {
        let has_leading_overlap = self
            .0
            .range(..span.start)
            .next_back()
            .is_some_and(|(_, region)| region.range(guard).end > span.start);
        let has_interior_overlap = self.0.range(span.clone()).next().is_some();
        let incoming_disjoint = cluster.windows(2).all(|pair| pair[0].1 <= pair[1].0);
        if !has_leading_overlap && !has_interior_overlap && incoming_disjoint {
            for &(start, end, handle) in cluster {
                self.0.insert(
                    start,
                    VirtualRegion::new(start..end, target, None, vec![handle.clone()], guard),
                );
            }
            return;
        }
        if has_leading_overlap {
            let (_, prev) = self.0.range(..span.start).next_back().unwrap();
            let upper = prev.split(span.start, guard);
            self.0.insert(span.start, upper);
        }
        if let Some((_, last)) = self.0.range(span.clone()).next_back()
            && last.range(guard).end > span.end
        {
            let tail = last.split(span.end, guard);
            self.0.insert(span.end, tail);
        }
        let keys: Vec<u64> = self.0.range(span.clone()).map(|(&key, _)| key).collect();
        let mut existing: VecDeque<Arc<VirtualRegion>> = keys
            .into_iter()
            .filter_map(|key| self.0.remove(&key))
            .collect();
        let mut cursor = span.start;
        let mut next_item = 0usize;
        let mut active: Vec<(u64, &Arc<RegionState>)> = Vec::new();
        while cursor < span.end {
            while let Some(&(item_start, item_end, handle)) = cluster.get(next_item)
                && item_start <= cursor
            {
                if item_end > cursor {
                    active.push((item_end, handle));
                }
                next_item += 1;
            }
            let mut next = span.end;
            if let Some(&(item_start, _, _)) = cluster.get(next_item) {
                next = next.min(item_start);
            }
            for &(item_end, _) in &active {
                next = next.min(item_end);
            }
            if let Some(ex) = existing.front() {
                let ex_range = ex.range(guard);
                if ex_range.start == cursor {
                    let cur = existing.pop_front().unwrap();
                    next = next.min(ex_range.end);
                    if next < ex_range.end {
                        let tail = cur.split(next, guard);
                        existing.push_front(tail);
                    }
                    for &(_, handle) in &active {
                        cur.add(handle, guard);
                    }
                    self.0.insert(cursor, cur);
                } else {
                    next = next.min(ex_range.start);
                    if !active.is_empty() {
                        let handles = active.iter().map(|&(_, handle)| handle.clone()).collect();
                        self.0.insert(
                            cursor,
                            VirtualRegion::new(cursor..next, target, None, handles, guard),
                        );
                    }
                }
            } else if !active.is_empty() {
                let handles = active.iter().map(|&(_, handle)| handle.clone()).collect();
                self.0.insert(
                    cursor,
                    VirtualRegion::new(cursor..next, target, None, handles, guard),
                );
            }
            cursor = next;
            active.retain(|&(item_end, _)| item_end > cursor);
        }
    }
    /// Removes `handles` from every region they track, queueing coalesced protection updates
    /// into `batch` instead of reprotecting each region individually.
    pub(super) fn remove_batch(
        &mut self,
        handles: &[&Arc<RegionState>],
        batch: &mut ProtectionBatch,
        guard: &Guard<'_>,
    ) {
        if handles.is_empty() || self.0.is_empty() {
            return;
        }
        if let [handle] = handles {
            let Ok(()) = self.remove_from_overlapping::<Infallible>(
                handle,
                handle.aligned.clone(),
                guard,
                |region| {
                    batch.add(region.clone(), guard);
                    Ok(())
                },
            );
            handle.children.clear(guard);
            return;
        }
        let mut sorted: Vec<(u64, u64, &Arc<RegionState>)> = handles
            .iter()
            .map(|handle| (handle.aligned.start, handle.aligned.end, *handle))
            .collect();
        sorted.sort_unstable_by_key(|&(start, end, _)| (start, end));
        let mut empty_keys = Vec::new();
        let mut touched: Vec<Arc<VirtualRegion>> = Vec::with_capacity(sorted.len());
        let mut index = 0;
        let mut active: Vec<(u64, u64, &Arc<RegionState>)> = Vec::new();
        while index < sorted.len() {
            let (end_index, span) = Self::next_remove_cluster(&sorted, index);
            self.remove_cluster(
                &sorted[index..end_index],
                span,
                &mut active,
                &mut touched,
                &mut empty_keys,
                guard,
            );
            index = end_index;
        }
        for handle in handles {
            handle.children.clear(guard);
        }
        for region in touched {
            batch.add(region, guard);
        }
        for key in empty_keys {
            self.0.remove(&key);
        }
    }
    /// The end index and byte span of the cluster of overlapping or touching ranges that starts
    /// at `sorted[index]`.
    fn next_remove_cluster(
        sorted: &[(u64, u64, &Arc<RegionState>)],
        index: usize,
    ) -> (usize, Range<u64>) {
        let start = sorted[index].0;
        let mut end = sorted[index].1;
        let mut end_index = index + 1;
        while let Some(&(next_start, next_end, _)) = sorted.get(end_index)
            && next_start <= end
        {
            end = end.max(next_end);
            end_index += 1;
        }
        (end_index, start..end)
    }
    fn remove_cluster<'a>(
        &self,
        cluster: &[(u64, u64, &'a Arc<RegionState>)],
        span: Range<u64>,
        active: &mut Vec<(u64, u64, &'a Arc<RegionState>)>,
        touched: &mut Vec<Arc<VirtualRegion>>,
        empty_keys: &mut Vec<u64>,
        guard: &Guard<'_>,
    ) {
        let mut next_item = 0usize;
        active.clear();
        for region in self.overlapping(span, guard) {
            let r_range = region.range(guard);
            while let Some(&item) = cluster.get(next_item)
                && item.0 < r_range.end
            {
                active.push(item);
                next_item += 1;
            }
            active.retain(|&(_, item_end, _)| item_end > r_range.start);
            if active.is_empty() {
                continue;
            }
            let empty = region.remove_many(active.iter().map(|&(_, _, handle)| handle), guard);
            if touched.last().is_none_or(|prev| !Arc::ptr_eq(prev, region)) {
                touched.push(region.clone());
            }
            if empty {
                empty_keys.push(r_range.start);
            }
        }
    }
    pub fn all(&self) -> Vec<Arc<VirtualRegion>> {
        self.0.values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracking::{
        HostMemoryLayout, ManagedAccess, MemoryTracker, RegionFlags, RegionHandle,
    };

    fn region_layout(tracker: &MemoryTracker) -> Vec<(Range<u64>, usize, RegionProtection)> {
        let guard = tracker.0.gate.enter();
        tracker
            .0
            .regions
            .lock()
            .unwrap()
            .all()
            .into_iter()
            .map(|region| {
                let (range, perm, _) = region.required(&guard);
                let count = region.handles(&guard).len();
                (range, count, perm)
            })
            .collect()
    }

    #[test]
    fn batch_insert_and_remove_match_sequential_regions() {
        let page = HostMemoryLayout::query().page_size as u64;
        let base = 0x10_0000;
        let total = page * 32;
        let seq = MemoryTracker::new(base, total).unwrap();
        let batched = MemoryTracker::new(base, total).unwrap();
        seq.notify_map(base, total).unwrap();
        batched.notify_map(base, total).unwrap();

        // Out-of-order, nested, overlapping, touching, and disjoint clusters.
        let spans = [
            (base + page * 10, page * 4),
            (base + page * 2, page * 6),
            (base + page * 4, page * 2),
            (base + page * 6, page * 6),
            (base + page * 20, page * 3),
            (base + page * 23, page * 2),
            (base + page * 20, page * 5),
        ];

        let mut seq_handles = Vec::new();
        for &(addr, size) in &spans {
            seq_handles.push(
                seq.begin_tracking(addr, size, 1, RegionFlags::NONE)
                    .unwrap(),
            );
        }
        let batch_handles = batched
            .begin_tracking_batch(&spans, 1, RegionFlags::NONE)
            .unwrap();
        assert_eq!(region_layout(&seq), region_layout(&batched));

        RegionHandle::reprotect_all_clean(&seq_handles).unwrap();
        RegionHandle::reprotect_all_clean(&batch_handles).unwrap();
        assert_eq!(region_layout(&seq), region_layout(&batched));

        // Arm pending actions on a subset including overlapping handles on [page*4..page*6).
        let noop: crate::FallibleRegionSignal = Arc::new(|_, _| Ok(()));
        RegionHandle::register_fallible_actions_batch([
            (&seq_handles[2], Some(noop.clone())),
            (&seq_handles[4], Some(noop.clone())),
        ])
        .unwrap();
        RegionHandle::register_fallible_actions_batch([
            (&batch_handles[2], Some(noop.clone())),
            (&batch_handles[4], Some(noop)),
        ])
        .unwrap();
        assert_eq!(region_layout(&seq), region_layout(&batched));

        // Split existing protected and clean regions with a follow-up unsorted batch.
        let extra = [(base + page * 12, page * 4), (base + page * 3, page * 4)];
        for &(addr, size) in &extra {
            seq_handles.push(
                seq.begin_tracking(addr, size, 1, RegionFlags::NONE)
                    .unwrap(),
            );
        }
        let mut batch_handles = batch_handles;
        batch_handles.extend(
            batched
                .begin_tracking_batch(&extra, 1, RegionFlags::NONE)
                .unwrap(),
        );
        assert_eq!(region_layout(&seq), region_layout(&batched));

        // Remove overlapping pending and clean handles plus separate clusters in one batch.
        let drop_indices = [4, 2, 1, 6, 8];
        for &idx in &drop_indices {
            seq_handles[idx].dispose().unwrap();
        }
        let drop_batch: Vec<&RegionHandle> = drop_indices
            .iter()
            .map(|&idx| &batch_handles[idx])
            .collect();
        RegionHandle::dispose_all(drop_batch).unwrap();
        assert_eq!(region_layout(&seq), region_layout(&batched));

        // Freed pages [20..23) must restore ReadWrite access while [23..25) stays tracked by
        // handle 5.
        for p in 20..23 {
            assert!(!batched.reads_signal(base + page * p, page).unwrap());
            assert!(matches!(
                batched.0.pages.signal_memory_tracking(page * p, page, true),
                ManagedAccess::Untracked
            ));
        }
        for p in 23..25 {
            assert!(matches!(
                batched.0.pages.signal_memory_tracking(page * p, page, true),
                ManagedAccess::Tracked
            ));
        }

        let remaining_seq: Vec<&RegionHandle> = seq_handles
            .iter()
            .enumerate()
            .filter(|(idx, _)| !drop_indices.contains(idx))
            .map(|(_, h)| h)
            .collect();
        let remaining_batch: Vec<&RegionHandle> = batch_handles
            .iter()
            .enumerate()
            .filter(|(idx, _)| !drop_indices.contains(idx))
            .map(|(_, h)| h)
            .collect();
        RegionHandle::dispose_all(remaining_seq).unwrap();
        RegionHandle::dispose_all(remaining_batch).unwrap();
        assert!(region_layout(&batched).is_empty());
    }
}
