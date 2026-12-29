use super::{BufferRange, IndexPattern, IndirectIndexRequest, NativeBuffer};
use crate::graphics::render_access::{RenderAccess, RenderCell};
use crate::{Error, Result};
use std::sync::{Arc, Weak};

#[derive(Clone)]
pub(super) struct IndirectLayout {
    pattern: IndexPattern,
    stride: u32,
    max_count: u32,
    count: Option<(Weak<NativeBuffer>, u64)>,
}
impl IndirectLayout {
    pub(super) fn of(request: &IndirectIndexRequest) -> Self {
        Self {
            pattern: request.pattern,
            stride: request.stride,
            max_count: request.max_count,
            count: request
                .count
                .as_ref()
                .map(|range| (Arc::downgrade(&range.buffer), range.offset)),
        }
    }
    fn equal(&self, other: &Self) -> bool {
        self.pattern == other.pattern
            && self.stride == other.stride
            && self.max_count == other.max_count
            && match (&self.count, &other.count) {
                (Some((a, x)), Some((b, y))) => x == y && Weak::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}
#[derive(Clone)]
pub(super) enum Key {
    Direct {
        pattern: IndexPattern,
        width: u32,
    },
    Index {
        layout: IndirectLayout,
        width: u32,
        commands: Weak<NativeBuffer>,
        offset: u64,
        size: u64,
    },
    Commands(IndirectLayout),
    Count,
}
impl Key {
    fn equal(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Direct {
                    pattern: a,
                    width: b,
                },
                Self::Direct {
                    pattern: c,
                    width: d,
                },
            ) => a == c && b == d,
            (
                Self::Index {
                    layout: a,
                    width: b,
                    commands: c,
                    offset: d,
                    size: e,
                },
                Self::Index {
                    layout: f,
                    width: g,
                    commands: h,
                    offset: i,
                    size: j,
                },
            ) => a.equal(f) && b == g && Weak::ptr_eq(c, h) && d == i && e == j,
            (Self::Commands(a), Self::Commands(b)) => a.equal(b),
            (Self::Count, Self::Count) => true,
            _ => false,
        }
    }
}
#[derive(Clone)]
pub(super) struct Slot {
    pub range: BufferRange,
    revision: u64,
}
impl Slot {
    pub(super) fn new(range: BufferRange) -> Self {
        Self { range, revision: 0 }
    }
    fn unchanged(&self, access: &RenderAccess) -> bool {
        self.revision != u64::MAX && self.revision == self.range.buffer.write_revision(access)
    }
}
/// These three node kinds only link count -> commands -> indices. Output versions
/// remain independent: a shared command rewrite must not invalidate old indices.
///
/// An entry's state is reached only through the device's [`RenderAccess`].
/// A dropped entry invalidates nothing: entries keyed on a dropped buffer
/// can no longer be found, since their keys and observers hold it weakly.
pub(super) struct Entry {
    pub key: Key,
    pub offset: u64,
    pub size: u64,
    valid: RenderCell<bool>,
    slot: RenderCell<Option<Slot>>,
    links: RenderCell<Vec<Weak<Entry>>>,
}
impl Entry {
    pub(super) fn slot(&self, access: &mut RenderAccess) -> Option<Slot> {
        if !*self.valid.ro(access) {
            return None;
        }
        let value = self.slot.ro(access).clone();
        if value.as_ref().is_some_and(|slot| !slot.unchanged(access)) {
            self.invalidate(access);
            return None;
        }
        value
    }
    pub(super) fn present(&self, access: &RenderAccess) -> bool {
        *self.valid.ro(access)
    }
    pub(super) fn update(&self, access: &mut RenderAccess, mut slot: Slot) {
        slot.revision = slot.range.buffer.write_revision(access);
        *self.slot.rw(access) = Some(slot);
    }
    pub(super) fn link(&self, access: &mut RenderAccess, target: &Arc<Self>) {
        let links = self.links.rw(access);
        links.retain(|link| link.strong_count() != 0);
        if !links
            .iter()
            .any(|link| std::ptr::eq(link.as_ptr(), Arc::as_ptr(target)))
        {
            links.push(Arc::downgrade(target));
        }
    }
    pub(super) fn invalidate(&self, access: &mut RenderAccess) {
        let valid = self.valid.rw(access);
        if !*valid {
            return;
        }
        *valid = false;
        // An invalid entry stays invalid, so its links are spent. The fixed
        // dependency depth is two; no traversal queue or allocation.
        let links = std::mem::take(self.links.rw(access));
        for link in &links {
            if let Some(entry) = link.upgrade() {
                entry.invalidate(access);
            }
        }
        *self.slot.rw(access) = None;
    }
}
struct Observer {
    offset: u64,
    size: u64,
    entry: Weak<Entry>,
}
#[derive(Default)]
pub(in crate::graphics) struct Cache {
    entries: Vec<Arc<Entry>>,
    observers: Vec<Observer>,
}
impl Cache {
    fn find(&self, access: &RenderAccess, offset: u64, size: u64, key: &Key) -> Option<Arc<Entry>> {
        self.entries
            .iter()
            .find(|entry| {
                entry.offset == offset
                    && entry.size == size
                    && entry.key.equal(key)
                    && entry.present(access)
            })
            .cloned()
    }
    pub(super) fn publish(&mut self, entry: Arc<Entry>) {
        self.entries.push(entry);
    }
    pub(super) fn prepare_observer(
        &mut self,
        offset: u64,
        size: u64,
        entry: &Arc<Entry>,
    ) -> Result<bool> {
        self.observers
            .retain(|observer| observer.entry.strong_count() != 0);
        if self.observers.iter().any(|observer| {
            observer.offset == offset
                && observer.size == size
                && std::ptr::eq(observer.entry.as_ptr(), Arc::as_ptr(entry))
        }) {
            return Ok(false);
        }
        self.observers
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("index conversion observer allocation"))?;
        Ok(true)
    }
    pub(super) fn observe(&mut self, offset: u64, size: u64, entry: &Arc<Entry>) {
        self.observers.push(Observer {
            offset,
            size,
            entry: Arc::downgrade(entry),
        });
    }
    /// Holder disposal invalidates all owned entries and observer dependencies
    /// before dropping the table, even when native storage remains directly bound.
    pub(in crate::graphics) fn dispose(self, access: &mut RenderAccess) {
        for entry in self.entries {
            entry.invalidate(access);
        }
        for observer in self.observers {
            if let Some(entry) = observer.entry.upgrade() {
                entry.invalidate(access);
            }
        }
    }
    fn collect_invalidated(&self, offset: u64, size: u64) -> Vec<Arc<Entry>> {
        let mut targets = Vec::new();
        for entry in &self.entries {
            if overlaps(offset, size, entry.offset, entry.size) {
                targets.push(entry.clone());
            }
        }
        for observer in &self.observers {
            if overlaps(offset, size, observer.offset, observer.size)
                && let Some(entry) = observer.entry.upgrade()
            {
                targets.push(entry);
            }
        }
        targets
    }
}
fn overlaps(a: u64, an: u64, b: u64, bn: u64) -> bool {
    a < b + bn && b < a + an
}
/// The valid entry of `key` for the range of `buffer`.
pub(super) fn find(
    access: &RenderAccess,
    buffer: &NativeBuffer,
    offset: u64,
    size: u64,
    key: &Key,
) -> Option<Arc<Entry>> {
    buffer
        .converted
        .ro(access)
        .indices
        .find(access, offset, size, key)
}
/// A new entry for the range of `buffer`, with room to publish it in the
/// buffer's table.
pub(super) fn prepare(
    access: &mut RenderAccess,
    buffer: &NativeBuffer,
    offset: u64,
    size: u64,
    key: Key,
    slot: Option<Slot>,
) -> Result<Arc<Entry>> {
    // The table is moved out while the entries' validity is read.
    let mut entries = std::mem::take(&mut buffer.converted.rw(access).indices.entries);
    entries.retain(|entry| entry.present(access));
    let reserved = entries.try_reserve(1);
    buffer.converted.rw(access).indices.entries = entries;
    reserved.map_err(|_| Error::Unsupported("index conversion table allocation"))?;
    Ok(Arc::new(Entry {
        key,
        offset,
        size,
        valid: RenderCell::new(true),
        slot: RenderCell::new(slot),
        links: RenderCell::default(),
    }))
}
impl NativeBuffer {
    pub(in crate::graphics) fn invalidate_index_conversions(
        &self,
        access: &mut RenderAccess,
        offset: u64,
        size: u64,
    ) {
        let targets = self
            .converted
            .ro(access)
            .indices
            .collect_invalidated(offset, size);
        for entry in targets {
            entry.invalidate(access);
        }
    }
}
pub(super) struct PreparedObserver {
    buffer: Arc<NativeBuffer>,
    offset: u64,
    size: u64,
    entry: Arc<Entry>,
}
impl PreparedObserver {
    pub(super) fn publish(self, access: &mut RenderAccess) {
        self.buffer
            .converted
            .rw(access)
            .indices
            .observe(self.offset, self.size, &self.entry);
    }
}
pub(super) fn observers(
    access: &mut RenderAccess,
    source: &BufferRange,
    entry: &Arc<Entry>,
) -> Result<Vec<PreparedObserver>> {
    let mut prepared = Vec::new();
    if let Some(sparse) = &source.buffer.sparse {
        prepared
            .try_reserve_exact(sparse.ranges.len())
            .map_err(|_| Error::Unsupported("index conversion physical observation allocation"))?;
        let mut virtual_offset = 0;
        for range in &sparse.ranges {
            let start = source.offset.max(virtual_offset);
            let end = (source.offset + source.size).min(virtual_offset + range.size);
            if start < end {
                let offset = range.offset + start - virtual_offset;
                let size = end - start;
                if !prepared.iter().any(|observer: &PreparedObserver| {
                    Arc::ptr_eq(&observer.buffer, &range.buffer)
                        && observer.offset == offset
                        && observer.size == size
                        && Arc::ptr_eq(&observer.entry, entry)
                }) && range
                    .buffer
                    .converted
                    .rw(access)
                    .indices
                    .prepare_observer(offset, size, entry)?
                {
                    prepared.push(PreparedObserver {
                        buffer: range.buffer.clone(),
                        offset,
                        size,
                        entry: entry.clone(),
                    });
                }
            }
            virtual_offset += range.size;
        }
    }
    Ok(prepared)
}
