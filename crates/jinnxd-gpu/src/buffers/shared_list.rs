//! The cache owns its buffer views; other threads read only their shared
//! signal and flush objects, under the list lock.
use super::SharedBuffer;
use super::{Buffer, BufferOwner};
use jinnxd_memory::NonOverlappingRangeList;
use std::{
    cell::UnsafeCell,
    marker::PhantomData,
    rc::Rc,
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

type Buffers = NonOverlappingRangeList<Arc<BufferOwner>>;
struct Shared {
    lock: RwLock<()>,
    value: UnsafeCell<Option<Buffers>>,
}
// SAFETY: only the unique ListOwner changes the list, under the write lock.
// Readers hold the read lock and access only each view's immutable Buffer projection.
// The owner takes and drops every owner view before it can leave the thread.
unsafe impl Sync for Shared {}
// SAFETY: Shared exposes only the thread-safe projection to its readers;
// owner views are taken and dropped by ListOwner (see Sync).
unsafe impl Send for Shared {}

static NEXT_LIST_ID: AtomicU64 = AtomicU64::new(1);

/// A binding slot's last selected buffer. A rebound slot keeps it: the next
/// selection reuses it when the new range lies in the same buffer, which
/// saves the list lookup for ranges that move within one buffer from draw to
/// draw. It names a list position, valid while the list's id and epoch match.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BufferSelection(Option<SelectedBuffer>);
#[derive(Clone, Copy, Debug)]
struct SelectedBuffer {
    list_id: u64,
    epoch: u64,
    index: usize,
}

pub(super) struct ListOwner {
    id: Option<u64>,
    epoch: Option<u64>,
    shared: Arc<Shared>,
    _owner: PhantomData<Rc<()>>,
}
pub(super) struct ListReader(Arc<Shared>);
impl ListOwner {
    pub(super) fn new() -> Self {
        Self {
            id: NEXT_LIST_ID
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .ok(),
            epoch: Some(0),
            shared: Arc::new(Shared {
                lock: RwLock::new(()),
                value: UnsafeCell::new(Some(Buffers::default())),
            }),
            _owner: PhantomData,
        }
    }
    pub(super) fn storage_range_generation(&self) -> Option<(u64, u64)> {
        self.id.zip(self.epoch)
    }
    pub(super) fn invalidate_selections(&mut self) {
        // Exhaustion disables selection and storage range reuse for this owner.
        self.epoch = self.epoch.and_then(|epoch| epoch.checked_add(1));
    }
    pub(super) fn reader(&self) -> ListReader {
        ListReader(self.shared.clone())
    }
    pub(super) fn get(&self) -> &Buffers {
        // SAFETY: changes need &mut self; readers access only the projection.
        unsafe { (&*self.shared.value.get()).as_ref().unwrap() }
    }
    pub(super) fn select(
        &self,
        address: u64,
        size: u64,
        selection: &mut BufferSelection,
    ) -> Option<&Arc<BufferOwner>> {
        let buffers = self.get();
        let Some((list_id, epoch)) = self
            .id
            .zip(self.epoch)
            .filter(|_| size != 0 && address.checked_add(size).is_some())
        else {
            selection.0 = None;
            return buffers
                .find_overlap(address, size)
                .map(|index| &buffers.items()[index]);
        };
        // Every list change bumps the epoch first, so an unchanged id and
        // epoch keep the selected position in bounds and naming the same
        // buffer. The buffers do not overlap, so a buffer that contains the
        // range is the only one that overlaps it: the lookup would return it.
        if let Some(selected) = &selection.0
            && selected.list_id == list_id
            && selected.epoch == epoch
        {
            let buffer = &buffers.items()[selected.index];
            if buffer.covers(address, size) {
                return Some(buffer);
            }
        }
        selection.0 = None;
        let index = buffers.find_overlap(address, size)?;
        selection.0 = Some(SelectedBuffer {
            list_id,
            epoch,
            index,
        });
        Some(&buffers.items()[index])
    }
    pub(super) fn modify<R>(&mut self, change: impl FnOnce(&mut Buffers) -> R) -> R {
        // Invalidate before mutations whose caller can fail or reenter.
        self.invalidate_selections();
        let _excluded = self.shared.lock.write().unwrap();
        // SAFETY: exclusive owner borrow and write lock exclude every reader.
        change(unsafe { (&mut *self.shared.value.get()).as_mut().unwrap() })
    }
}
impl Drop for ListOwner {
    fn drop(&mut self) {
        let _excluded = self.shared.lock.write().unwrap();
        // SAFETY: the owner drops all non-Sync views on its own thread;
        // future readers see None, and the write lock excludes current ones.
        drop(unsafe { (&mut *self.shared.value.get()).take() });
    }
}
impl ListReader {
    pub(super) fn overlaps(&self, address: u64, size: u64, mut visit: impl FnMut(&Buffer)) {
        let _excluded = self.0.lock.read().unwrap();
        // SAFETY: the read lock excludes list changes and owner destruction.
        let Some(buffers) = (unsafe { &*self.0.value.get() }).as_ref() else {
            return;
        };
        // Address probes and projection read only immutable shared fields.
        for buffer in &buffers.items()[buffers.find_overlaps(address, size)] {
            visit(buffer);
        }
    }
    pub(super) fn all(&self) -> Vec<SharedBuffer> {
        let _excluded = self.0.lock.read().unwrap();
        // SAFETY: as overlaps; each clone yields only the shared projection.
        unsafe { &*self.0.value.get() }
            .as_ref()
            .map_or_else(Vec::new, |buffers| {
                buffers.items().iter().map(BufferOwner::shared).collect()
            })
    }
}
