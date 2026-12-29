//! Tracking handles for a texture group's subresource range, their GPU
//! modification state, host sync actions and copy dependencies.
use super::{TextureGroup, TextureId, TextureShared};
use crate::{
    TextureCacheError,
    host_sync::{SyncActionError, SyncActionHandler},
};
use jinnxd_memory::RegionHandle;
use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering},
};

const FLUSH_BALANCE_INCREMENT: i32 = 6;
const FLUSH_BALANCE_WRITE_COST: i32 = 1;
const FLUSH_BALANCE_THRESHOLD: i32 = 7;
const FLUSH_BALANCE_MAX: i32 = 60;
const FLUSH_BALANCE_MIN: i32 = -10;

/// One side of a copy dependency between two
/// handles. Each handle owns its side; the sides refer to each other weakly.
pub(crate) struct TextureDependency {
    pub(crate) handle: Weak<TextureGroupHandle>,
    pub(crate) other: Mutex<Weak<TextureDependency>>,
}
impl TextureDependency {
    fn other_handle(&self) -> Option<Arc<TextureGroupHandle>> {
        self.other.lock().unwrap().upgrade()?.handle.upgrade()
    }

    fn signal_modified(&self) {
        if let (Some(other), Some(handle)) = (self.other_handle(), self.handle.upgrade()) {
            other.defer_copy(&handle);
        }
    }
}

pub(crate) struct TextureGroupHandle {
    group: Weak<TextureGroup>,
    first_layer: i32,
    first_level: i32,
    pub(crate) offset: i64,
    pub(crate) size: i64,
    pub(crate) base_slice: i32,
    pub(crate) slice_count: i32,
    /// Read by the tracking dirty event on CPU fault threads, under the
    /// tracking monitor. A leaf lock: no holder calls into the tracker or
    /// drops a texture reference while holding it, since a last reference
    /// drops region handles, which enter the tracking monitor. The same holds
    /// for `deferred_copy` and `disposed_textures`.
    pub(crate) overlaps: Mutex<Vec<Arc<TextureShared>>>,
    pub(crate) handles: Vec<RegionHandle>,
    modified: AtomicBool,
    dependencies: Mutex<Vec<Arc<TextureDependency>>>,
    deferred_copy: Mutex<Weak<TextureGroupHandle>>,
    bind_count: AtomicI32,
    registered_sync: AtomicU64,
    registered_buffer_sync: AtomicU64,
    registered_buffer_guest_sync: AtomicU64,
    modified_sync: AtomicU64,
    action_registered: AtomicBool,
    sync_action_registered: AtomicBool,
    /// Set by `dispose`: its sync actions no longer flush or register
    /// tracking, as the group that does both is gone.
    disposed: AtomicBool,
    /// The storage and overlapping views of a handle disposed with a sync
    /// action pending, which that action still signals modified-dirty. They
    /// are weak: through their groups they hold the sync registry that holds
    /// the action.
    disposed_textures: Mutex<Vec<Weak<TextureShared>>>,
    flush_balance: AtomicI32,
}

impl TextureGroupHandle {
    /// A handle of `size` bytes at `offset` in the storage, starting at
    /// `(first_layer, first_level)` and covering `(base_slice, slice_count)`
    /// of the group's views.
    pub(crate) fn new(
        group: &Arc<TextureGroup>,
        offset: i64,
        size: u64,
        (first_layer, first_level): (i32, i32),
        (base_slice, slice_count): (i32, i32),
        handles: Vec<RegionHandle>,
    ) -> Arc<Self> {
        let linear = group.is_linear();
        let handle = Arc::new(Self {
            group: Arc::downgrade(group),
            first_layer,
            first_level,
            offset,
            size: size as i64,
            base_slice,
            slice_count,
            overlaps: Mutex::new(Vec::new()),
            handles,
            modified: AtomicBool::new(false),
            dependencies: Mutex::new(Vec::new()),
            deferred_copy: Mutex::new(Weak::new()),
            bind_count: AtomicI32::new(0),
            registered_sync: AtomicU64::new(0),
            registered_buffer_sync: AtomicU64::new(u64::MAX),
            registered_buffer_guest_sync: AtomicU64::new(u64::MAX),
            modified_sync: AtomicU64::new(0),
            action_registered: AtomicBool::new(false),
            sync_action_registered: AtomicBool::new(false),
            disposed: AtomicBool::new(false),
            disposed_textures: Mutex::new(Vec::new()),
            // Linear textures are presumed to be used for readback initially.
            flush_balance: AtomicI32::new(if linear {
                FLUSH_BALANCE_THRESHOLD + FLUSH_BALANCE_INCREMENT
            } else {
                0
            }),
        });
        for region in &handle.handles {
            let weak = Arc::downgrade(&handle);
            region.register_dirty_event(Arc::new(move || {
                if let Some(handle) = weak.upgrade() {
                    handle.dirty_action();
                }
            }));
        }
        handle
    }

    pub(crate) fn group(&self) -> Option<Arc<TextureGroup>> {
        self.group.upgrade()
    }

    pub(crate) fn modified(&self) -> bool {
        self.modified.load(Ordering::Acquire)
    }

    pub(crate) fn set_modified(&self, modified: bool) {
        self.modified.store(modified, Ordering::Release);
    }

    fn deferred_copy(&self) -> Option<Arc<TextureGroupHandle>> {
        self.deferred_copy.lock().unwrap().upgrade()
    }

    pub(crate) fn set_deferred_copy(&self, from: Option<&Arc<TextureGroupHandle>>) {
        *self.deferred_copy.lock().unwrap() = from.map_or_else(Weak::new, Arc::downgrade);
    }

    pub(crate) fn needs_copy(&self) -> bool {
        self.deferred_copy().is_some()
    }

    /// Runs on the thread whose CPU access made a region dirty.
    fn dirty_action(&self) {
        if let Some(storage) = self.group().and_then(|group| group.storage()) {
            storage.signal_group_dirty();
        }
        for overlap in self.overlaps.lock().unwrap().iter() {
            overlap.signal_group_dirty();
        }
        self.set_deferred_copy(None);
    }

    pub(crate) fn discard_data(&self) -> Result<(), TextureCacheError> {
        self.set_deferred_copy(None);
        for handle in &self.handles {
            if handle.dirty() {
                handle.reprotect(false)?;
            }
        }
        Ok(())
    }

    /// The views whose data overlaps this handle, from their offsets in the
    /// group storage.
    pub(crate) fn recalculate_overlaps(&self, views: &[(Arc<TextureShared>, i64)]) {
        let end_offset = self.offset + self.size;
        let overlapping = views
            .iter()
            .filter(|(view, offset)| {
                *offset < end_offset && self.offset < *offset + view.size() as i64
            })
            .map(|(view, _)| view.clone())
            .collect();
        // The previous views drop after the lock is released.
        let previous = std::mem::replace(&mut *self.overlaps.lock().unwrap(), overlapping);
        drop(previous);
    }

    fn next_sync_copies(&self) -> bool {
        self.flush_balance.load(Ordering::Acquire) - FLUSH_BALANCE_WRITE_COST
            > FLUSH_BALANCE_THRESHOLD
    }

    fn modify_flush_balance(&self, modifier: i32) -> bool {
        let previous = self
            .flush_balance
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |balance| {
                Some((balance + modifier).clamp(FLUSH_BALANCE_MIN, FLUSH_BALANCE_MAX))
            })
            .unwrap();
        (previous + modifier).clamp(FLUSH_BALANCE_MIN, FLUSH_BALANCE_MAX) > FLUSH_BALANCE_THRESHOLD
    }

    pub(crate) fn add_overlap(&self, offset: i64, view: &Arc<TextureShared>) {
        if self.overlaps_with(offset, view.size() as i64) {
            self.overlaps.lock().unwrap().push(view.clone());
        }
    }

    pub(crate) fn remove_overlap(&self, offset: i64, view: &Arc<TextureShared>) {
        if self.overlaps_with(offset, view.size() as i64) {
            let removed = {
                let mut overlaps = self.overlaps.lock().unwrap();
                let index = overlaps.iter().position(|other| Arc::ptr_eq(other, view));
                index.map(|index| overlaps.remove(index))
            };
            drop(removed);
        }
    }

    fn register_sync(
        self: &Arc<Self>,
        group: &Arc<TextureGroup>,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        if !self.sync_action_registered.load(Ordering::Acquire) {
            let sync = group.context().sync.clone();
            self.modified_sync
                .store(sync.sync_number(), Ordering::Release);
            owner.register_sync_action(self.clone(), true);
            self.sync_action_registered.store(true, Ordering::Release);
        }
        if !self.action_registered.swap(true, Ordering::AcqRel) {
            group.register_action(self)?;
        }
        Ok(())
    }

    /// Marks the handle modified by the GPU; `group` is its group.
    pub(crate) fn signal_modified(
        self: &Arc<Self>,
        group: &Arc<TextureGroup>,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        self.set_modified(true);
        // A copy dependency's other side must copy from this handle.
        let dependencies = self.dependencies.lock().unwrap().clone();
        for dependency in dependencies {
            dependency.signal_modified();
        }
        self.register_sync(group, owner)
    }

    /// True when an unbound handle that flushes often asks for a host sync,
    /// so its result can be read as soon as possible.
    pub(crate) fn signal_modifying(
        self: &Arc<Self>,
        group: &Arc<TextureGroup>,
        bound: bool,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<bool, TextureCacheError> {
        self.signal_modified(group, owner)?;
        let force_sync = !bound
            && self.sync_action_registered.load(Ordering::Acquire)
            && self.next_sync_copies();
        // The bind count resets on inherit, as the handle and view relation can change.
        let count = self.bind_count.load(Ordering::Acquire);
        self.bind_count.store(
            (count + if bound { 1 } else { -1 }).max(0),
            Ordering::Release,
        );
        Ok(force_sync)
    }

    /// The storages of the handles with a deferred copy from this one.
    pub(crate) fn deferred_copy_storages(self: &Arc<Self>) -> Vec<TextureId> {
        let dependencies = self.dependencies.lock().unwrap().clone();
        dependencies
            .iter()
            .filter_map(|dependency| dependency.other_handle())
            .filter(|other| {
                other
                    .deferred_copy()
                    .is_some_and(|from| Arc::ptr_eq(&from, self))
            })
            .filter_map(|other| other.group().map(|group| group.storage_id()))
            .collect()
    }

    /// Waits for the GPU data on a guest thread before a flush. True when the
    /// data is in the flush buffer.
    pub(crate) fn sync(&self, group: &TextureGroup) -> Result<bool, TextureCacheError> {
        let buffer_guest_sync = self.registered_buffer_guest_sync.load(Ordering::Acquire);
        let in_buffer = buffer_guest_sync != u64::MAX;
        let sync = if in_buffer {
            buffer_guest_sync
        } else {
            self.registered_sync.load(Ordering::Acquire)
        };
        let context = group.context();
        let difference = context.sync.sync_number().wrapping_sub(sync) as i64;
        self.modify_flush_balance(FLUSH_BALANCE_INCREMENT);
        if difference > 0 {
            context.renderer.wait_sync(sync)?;
            if self
                .modified_sync
                .load(Ordering::Acquire)
                .wrapping_sub(sync) as i64
                > 0
            {
                // Flush the data of the waited state, keeping the modified flag
                // for the newer write.
                return Ok(in_buffer);
            }
            self.set_modified(false);
            return Ok(in_buffer);
        }
        // Nothing is ready yet; flush what is there without waiting.
        Ok(false)
    }

    pub(crate) fn clear_action_registered(&self) {
        self.action_registered.store(false, Ordering::Release);
    }

    fn defer_copy(&self, from: &Arc<TextureGroupHandle>) {
        self.set_modified(false);
        self.set_deferred_copy(Some(from));
        if let Some(storage) = self.group().and_then(|group| group.storage()) {
            storage.signal_group_dirty();
        }
        for overlap in self.overlaps.lock().unwrap().iter() {
            overlap.signal_group_dirty();
        }
    }

    fn has_dependency_with(&self, other: &Arc<TextureGroupHandle>) -> bool {
        self.dependencies.lock().unwrap().iter().any(|existing| {
            existing
                .other_handle()
                .is_some_and(|h| Arc::ptr_eq(&h, other))
        })
    }

    pub(crate) fn create_copy_dependency(
        self: &Arc<Self>,
        other: &Arc<TextureGroupHandle>,
        copy_to_other: bool,
    ) {
        if self.has_dependency_with(other) {
            return;
        }
        if let Some(group) = self.group() {
            group.set_has_copy_dependencies();
        }
        if let Some(group) = other.group() {
            group.set_has_copy_dependencies();
        }
        let dependency = Arc::new(TextureDependency {
            handle: Arc::downgrade(self),
            other: Mutex::new(Weak::new()),
        });
        let other_dependency = Arc::new(TextureDependency {
            handle: Arc::downgrade(other),
            other: Mutex::new(Arc::downgrade(&dependency)),
        });
        *dependency.other.lock().unwrap() = Arc::downgrade(&other_dependency);
        self.dependencies.lock().unwrap().push(dependency.clone());
        other
            .dependencies
            .lock()
            .unwrap()
            .push(other_dependency.clone());
        // All of this handle's dependencies must depend on the other.
        let existing = self.dependencies.lock().unwrap().clone();
        for entry in existing {
            if !Arc::ptr_eq(&entry, &dependency)
                && let Some(handle) = entry.other_handle()
                && !Arc::ptr_eq(&handle, other)
            {
                handle.create_copy_dependency(other, false);
            }
        }
        // All of the other handle's dependencies must depend on this.
        let existing = other.dependencies.lock().unwrap().clone();
        for entry in existing {
            if !Arc::ptr_eq(&entry, &other_dependency)
                && let Some(handle) = entry.other_handle()
                && !Arc::ptr_eq(&handle, self)
            {
                handle.create_copy_dependency(self, false);
                if copy_to_other && self.modified() {
                    handle.defer_copy(self);
                }
            }
        }
    }

    fn remove_dependency(&self, dependency: &Arc<TextureDependency>) {
        let mut dependencies = self.dependencies.lock().unwrap();
        if let Some(index) = dependencies
            .iter()
            .position(|existing| Arc::ptr_eq(existing, dependency))
        {
            dependencies.remove(index);
        }
    }

    fn check_dirty(&self) -> bool {
        self.handles.iter().any(RegionHandle::dirty)
    }

    /// The handle a copy into this one reads: `from`, or the deferred copy
    /// when `from` is `None`. `None` when nothing is copied.
    pub(crate) fn copy_source(
        &self,
        from: Option<&Arc<TextureGroupHandle>>,
    ) -> Option<Arc<TextureGroupHandle>> {
        match from {
            None => {
                let from = self.deferred_copy()?;
                // A deferred copy repeats while its source stays bound.
                if from.bind_count.load(Ordering::Acquire) == 0 {
                    self.set_deferred_copy(None);
                }
                Some(from)
            }
            // A CPU-dirty copy source is not selected.
            Some(from) => {
                (!from.check_dirty() && (from.modified() || !self.modified())).then(|| from.clone())
            }
        }
    }

    /// After a copy from `from`: a modified source makes this handle
    /// modified.
    pub(crate) fn copied_from(
        self: &Arc<Self>,
        from: &TextureGroupHandle,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        if from.modified() {
            self.set_modified(true);
            if let Some(group) = self.group() {
                self.register_sync(&group, owner)?;
            }
        }
        Ok(())
    }

    /// The first layer and level of the handle in its storage.
    pub(crate) fn position(&self) -> (i32, i32) {
        (self.first_layer, self.first_level)
    }

    pub(crate) fn has_dependency_to(&self, group: &TextureGroup) -> bool {
        self.dependencies.lock().unwrap().iter().any(|dependency| {
            dependency
                .other_handle()
                .is_some_and(|handle| std::ptr::eq(handle.group.as_ptr(), group))
        })
    }

    pub(crate) fn inherit(self: &Arc<Self>, old: &Arc<TextureGroupHandle>, with_copies: bool) {
        if old.modified() {
            self.set_modified(true);
        }
        if with_copies {
            let dependencies = old.dependencies.lock().unwrap().clone();
            for dependency in dependencies {
                let Some(other) = dependency.other_handle() else {
                    continue;
                };
                self.create_copy_dependency(&other, false);
                if other
                    .deferred_copy()
                    .is_some_and(|from| Arc::ptr_eq(&from, old))
                {
                    other.set_deferred_copy(Some(self));
                }
            }
            *self.deferred_copy.lock().unwrap() = old.deferred_copy.lock().unwrap().clone();
        }
    }

    pub(crate) fn overlaps_with(&self, offset: i64, size: i64) -> bool {
        self.offset < offset + size && offset < self.offset + self.size
    }

    /// Ends tracking and the copy dependencies of the handle.
    pub(crate) fn dispose(&self) -> Result<(), TextureCacheError> {
        let storage = self.group().and_then(|group| group.storage());
        let views = {
            // Under the overlaps lock, as the sync action: a pending one
            // still signals the storage and the views modified-dirty, as the
            // texture can live on in another group.
            let mut overlaps = self.overlaps.lock().unwrap();
            self.disposed.store(true, Ordering::Release);
            let views = std::mem::take(&mut *overlaps);
            if self.sync_action_registered.load(Ordering::Acquire) {
                *self.disposed_textures.lock().unwrap() =
                    storage.iter().chain(&views).map(Arc::downgrade).collect();
            }
            views
        };
        // The texture references drop after the lock is released.
        drop((storage, views));
        for handle in &self.handles {
            handle.dispose()?;
        }
        let dependencies = self.dependencies.lock().unwrap().clone();
        for dependency in dependencies {
            let other_dependency = dependency.other.lock().unwrap().upgrade();
            if let Some(other_dependency) = other_dependency
                && let Some(other) = other_dependency.handle.upgrade()
            {
                other.remove_dependency(&other_dependency);
            }
        }
        Ok(())
    }
}

// SAFETY: retained texture, tracking and flush-buffer fields are Send + Sync,
// including destruction; no field binds this handler to a host thread.
// Owner operations require the registry and its exclusive sync context,
// which shared aliases cannot obtain. Graph transfer preserves that access.
unsafe impl SyncActionHandler for TextureGroupHandle {
    fn sync_pre_action(
        &self,
        syncpoint: bool,
        context: &mut dyn crate::host_sync::SyncContext,
    ) -> Result<bool, SyncActionError> {
        // Registered sync actions can outlive the handle's tracking. Skip
        // texture flushes after disposal.
        if self.disposed.load(Ordering::Acquire) {
            return Ok(true);
        }
        if (syncpoint || self.next_sync_copies())
            && self.modify_flush_balance(0)
            && self.registered_buffer_sync.load(Ordering::Acquire)
                != self.modified_sync.load(Ordering::Acquire)
            && let Some(group) = self.group()
            && group.flush_into_buffer(self, context)?
        {
            self.registered_buffer_sync.store(
                self.modified_sync.load(Ordering::Acquire),
                Ordering::Release,
            );
        }
        Ok(true)
    }

    fn sync_action(
        self: Arc<Self>,
        syncpoint: bool,
        _context: &mut dyn crate::host_sync::SyncContext,
    ) -> Result<bool, SyncActionError> {
        let group = self.group();
        let storage = group.as_ref().and_then(|group| group.storage());
        let (last_in_buffer, disposed, disposed_textures) = {
            let overlaps = self.overlaps.lock().unwrap();
            let disposed = self.disposed.load(Ordering::Acquire);
            let mut disposed_textures = Vec::new();
            // The storage must signal modified again to update the sync number.
            if disposed {
                let textures = std::mem::take(&mut *self.disposed_textures.lock().unwrap());
                disposed_textures = textures.iter().filter_map(Weak::upgrade).collect();
                for texture in &disposed_textures {
                    texture.signal_modified_dirty();
                }
            } else if let Some(storage) = &storage {
                storage.signal_modified_dirty();
            }
            let modified_sync = self.modified_sync.load(Ordering::Acquire);
            let last_in_buffer =
                self.registered_buffer_sync.load(Ordering::Acquire) == modified_sync;
            if !last_in_buffer {
                self.registered_buffer_sync
                    .store(u64::MAX, Ordering::Release);
            }
            for texture in overlaps.iter() {
                texture.signal_modified_dirty();
            }
            self.registered_sync.store(modified_sync, Ordering::Release);
            self.sync_action_registered.store(false, Ordering::Release);
            (last_in_buffer, disposed, disposed_textures)
        };
        // The texture references drop after the lock is released.
        drop((storage, disposed_textures));
        // A disposed handle's tracking action and flush buffer went with its
        // group.
        if !disposed
            && !self.action_registered.swap(true, Ordering::AcqRel)
            && let Some(group) = &group
        {
            group.register_action(&self)?;
        }
        if syncpoint {
            self.registered_buffer_guest_sync.store(
                self.registered_buffer_sync.load(Ordering::Acquire),
                Ordering::Release,
            );
        }
        // A modification still in the flush buffer stays alive until a
        // syncpoint; a disposed handle has none.
        Ok(disposed || syncpoint || !last_in_buffer)
    }
}
