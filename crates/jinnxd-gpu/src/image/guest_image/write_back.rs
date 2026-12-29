//! The texels saves and write-backs write into an image's storage.
//!
//! While a part of the epoch of a region's newest write is not submitted, the region does not
//! count as saved and the next access saves it again. The game may have waited for its last use
//! of the image and store other data in its place by then. A save therefore leaves a snapshot of
//! the storage's bytes as the image held them, and the next one writes only the texels that
//! differ from it. The snapshot serves until the executor finds the image saved
//! (`SurfaceSave::end_saves`) or a GPU write to the storage ends it (`SurfaceSave::changed`). It
//! outlasts the GPU writes to the image, as the executor gives the image the CPU's stores that
//! precede a write before it (`cpu_stores`). So an image holds at most one snapshot, of the size of
//! its storage, from a save that left out writes to the next one that leaves out none; only an
//! image that write-backs serve keeps it longer. The first save that compares the image with the
//! snapshot adds a buffer of the same size (`SavedCopy::scratch`), which stays as long: the image
//! then holds twice the size of its storage.
//!
//! The snapshot holds the storage's bytes where the save left out a load not yet submitted. The
//! load gives the image those bytes. If it brings newer ones, it renews the snapshot, or
//! `changed` counted the write they came from. It also holds the storage's bytes in a region
//! whose newest write the save left out: the image can hold that write by the time it is read,
//! and the save that stores it must find it changed.
//!
//! A save that left out writes takes a snapshot of the storage when it wrote none itself
//! (`SurfaceSave::hold_storage`): the CPU's stores after it then differ from the snapshot, and
//! the next save leaves them. The storage must hold every GPU write to it that precedes the
//! image's, or a write that lands later would stay where the image's texels equal the bytes
//! before it. The executor asks the pools for writes it lacks when the GPU first writes the image
//! after the storage held all its texels. While there are any, the save takes no snapshot, and the
//! next one writes every texel, also over the CPU's stores.
//!
//! Write-backs serve the GPU-written images the CPU reads. The executor stages such an image's
//! texels with the hand-over of each epoch that writes it, and the completion thread writes
//! them into the image's storage once that epoch completed, before it completes the fence
//! values that follow the epoch. The storage holds the texels whenever the game's waits for that
//! work return, and the game's threads take no fault at an access. An event inside the epoch can
//! show the game the write before that: the call that reads the event then protects the storage
//! (`open_saves`), and the access that faults takes the staged texels, or reads the image while
//! the epoch is still open.
//!
//! The storage is not protected meanwhile, so the CPU may write it between the GPU's write and
//! the write-back. The snapshot of such an image therefore stays, and holds the storage's bytes
//! as the image held them at the newest save, write-back or reload. Between those points only GPU
//! commands change the image: a load of bytes the CPU wrote renews the snapshot, and GPU writes
//! to the storage either renew it (`SurfaceSave::take_storage`) or end it
//! (`SurfaceSave::forget_cpu_read`). The snapshot takes a reload's bytes when the executor sends
//! the reload; no save compares the image with it before the reload is submitted (`loads`). A
//! save or write-back therefore writes only the texels that differ from the snapshot, those the
//! GPU changed, and a CPU write to any other texel stays. A CPU write to a texel the GPU changed
//! is lost, also where a colour write mask kept the GPU from the component it wrote: the game has
//! not ordered the two.
//!
//! The save of another surface over the same storage stores bytes the snapshot lacks too
//! (`storage_order`). The next save of a write that replaced the whole region takes them into the
//! snapshot first, so that it writes over them.
use super::{
    LoadedBytes, SurfaceSave, region_writes::RegionTexels, spans::Spans, storage_order::Stores,
};
use crate::{
    host_driver::HostDriverError,
    image::{
        TextureCacheError, chunk_writes_reach, read_guest_waited, read_into_waited, wait_for_stores,
    },
};
use jinnxd_memory::MultiRange;
use jinnxd_vulkan::driver::{ImageRegionRead, Parts, PendingImageRead};
use smallvec::SmallVec;
use std::{
    ops::Range,
    sync::{Arc, Mutex, PoisonError, atomic::Ordering},
};

/// An image's texels in a staged readback shared by the images of one hand-over.
#[derive(Clone)]
pub(super) struct StagedTexels {
    read: Arc<StagedRead>,
    bytes: Range<usize>,
    /// The regions written so far and the writes the texels hold.
    regions: SmallVec<[RegionTexels; 1]>,
}

/// The readback the executor staged with one hand-over, for every image it staged then.
pub struct StagedRead {
    epoch: u64,
    state: Mutex<StagedState>,
}
enum StagedState {
    Pending(PendingImageRead),
    Read(Arc<Vec<u8>>),
}
impl StagedRead {
    /// Shares `read`, the readback of the images staged in the open epoch.
    #[must_use]
    pub fn new(read: PendingImageRead) -> Arc<Self> {
        Arc::new(Self {
            epoch: read.epoch(),
            state: Mutex::new(StagedState::Pending(read)),
        })
    }
    /// The staged bytes, once the epoch that holds their copies completed.
    fn bytes(&self, parts: &Parts) -> jinnxd_vulkan::Result<Arc<Vec<u8>>> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let bytes = match &*state {
            StagedState::Read(bytes) => return Ok(bytes.clone()),
            StagedState::Pending(read) => Arc::new(read.finish(parts)?),
        };
        *state = StagedState::Read(bytes.clone());
        Ok(bytes)
    }
}

/// What the storage of an image received, kept under its save's lock.
#[derive(Default)]
pub(super) struct SavedCopy {
    /// The storage's bytes as the image held them at the newest save, write-back or reload; the
    /// CPU's writes since then differ from it.
    snapshot: Option<Vec<u8>>,
    /// The count of `SurfaceSave::changes` the snapshot belongs to. That of an image the CPU
    /// reads outlasts it.
    snapshot_changes: u64,
    /// Whether a CPU access saved the image, which can write back when it is of the staged shape.
    pub(super) cpu_accessed: bool,
    /// The bytes that replace the snapshot, kept for reuse as long as it.
    scratch: Vec<u8>,
    /// The newest staging epoch whose texels the storage received.
    written_back: u64,
    /// Whether the image no longer owns its storage, which then takes none of its texels.
    pub(super) retired: bool,
}

impl SavedCopy {
    fn free_snapshot(&mut self) {
        self.snapshot = None;
        self.scratch = Vec::new();
    }
}

/// One image's staged texels, which its storage takes once the epoch that staged them
/// completed.
pub struct StagedWriteBack {
    save: Arc<SurfaceSave>,
    texels: StagedTexels,
}
impl StagedWriteBack {
    /// Writes the texels into the storage, unless a save or a later write-back replaced them or
    /// the image retired, and tells the executor. The epoch that staged them has completed.
    ///
    /// # Errors
    /// Returns the device error of the staged read, or the memory or layout error of the write
    /// into the storage.
    pub fn write(&self) -> Result<(), HostDriverError> {
        let save = &self.save;
        let mut copy = save.lock_saving();
        if save.write_staged(&mut copy, &self.texels)? {
            drop(copy);
            (save.ended)();
        }
        Ok(())
    }
}

impl SurfaceSave {
    pub(super) fn lock_saving(&self) -> std::sync::MutexGuard<'_, SavedCopy> {
        self.saving.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// The image's readback into a staged buffer from the first texel boundary at or after
    /// `start`, when a CPU access read the image before, the storage lacks GPU writes and no
    /// staged readback holds them.
    #[must_use]
    pub fn staged_region(&self, start: usize) -> Option<ImageRegionRead> {
        let [bytes, texel] = self.staged_bytes?;
        let last_write = self.last_write.load(Ordering::Acquire);
        if !self.cpu_read.load(Ordering::Acquire)
            || self.is_saved()
            || self
                .lock_staged()
                .last()
                .is_some_and(|staged| staged.read.epoch >= last_write)
        {
            return None;
        }
        let image = self.lock_image();
        let [width, height, _] = image.info.image.extent;
        let start = start.next_multiple_of(texel);
        Some(ImageRegionRead {
            view: image.view.clone(),
            offset: [0, 0, 0],
            extent: [width, height, 1],
            destination: start..start + bytes,
        })
    }
    /// `read` holds the image's texels at `bytes`, staged after every write recorded so far.
    /// Returns their write-back, which runs once the epoch that staged them completed.
    #[must_use]
    pub fn staged(
        self: &Arc<Self>,
        read: &Arc<StagedRead>,
        bytes: Range<usize>,
    ) -> StagedWriteBack {
        let texels = StagedTexels {
            read: read.clone(),
            bytes,
            regions: self.writes.staged(&self.layout, Parts::end_of(read.epoch)),
        };
        let mut staged = self.lock_staged();
        staged.retain(|staged| !self.holds_epoch(staged.read.epoch));
        staged.push(texels.clone());
        drop(staged);
        StagedWriteBack {
            save: self.clone(),
            texels,
        }
    }
    fn lock_staged(&self) -> std::sync::MutexGuard<'_, SmallVec<[StagedTexels; 2]>> {
        self.staged.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// Before a GPU write is recorded: brings the image onto write-backs when it can write back,
    /// its storage holds every earlier GPU write and no save waits for an access.
    pub fn enter_write_backs(&self) {
        if self.is_cpu_read() && self.is_saved() && !self.is_armed() {
            self.writes_back.store(true, Ordering::Release);
        }
    }
    /// Whether write-backs bring the image's GPU writes into its storage.
    #[must_use]
    pub fn writes_back(&self) -> bool {
        self.writes_back.load(Ordering::Acquire)
    }
    /// The storage, which holds every GPU write to the image, takes bytes that no `reload` gives
    /// the save: the next GPU write to the image protects the storage again.
    pub fn leave_write_backs(&self) {
        self.changed();
        if self.is_cpu_read() {
            self.forget_cpu_read();
        }
        self.writes_back.store(false, Ordering::Release);
    }
    /// The executor wrote an image on write-backs: an event before the write-back shows the write.
    pub fn list_open(self: &Arc<Self>) {
        if !self.listed.load(Ordering::Relaxed) {
            self.open_saves.list(self);
        }
    }
    /// Whether the image's GPU writes can reach its storage by write-back: a save for a CPU
    /// access gave the storage a snapshot that stays.
    #[must_use]
    pub fn is_cpu_read(&self) -> bool {
        self.cpu_read.load(Ordering::Acquire)
    }
    /// `is_cpu_read` once a save in progress, which can bring the image onto write-backs, ended.
    pub fn is_cpu_read_after_saves(&self) -> bool {
        let _copy = self.lock_saving();
        self.is_cpu_read()
    }
    /// A GPU write ends the snapshot: one to the storage, or one to the image over texels another
    /// surface saved. The next save of an image the CPU does not read writes every texel of the
    /// regions it stores.
    pub fn changed(&self) {
        self.changes.fetch_add(1, Ordering::AcqRel);
        // Frees the snapshot the count ended. While a save holds the lock, that is left to the
        // next save.
        if let Ok(mut copy) = self.saving.try_lock()
            && copy.snapshot_changes != self.changes.load(Ordering::Acquire)
            && !self.is_cpu_read()
        {
            copy.free_snapshot();
        }
    }
    /// Whether there can be a snapshot for `changed` to end: one is held, or a save runs that can
    /// make one.
    pub fn may_hold_snapshot(&self) -> bool {
        let saving = self.saving.try_lock();
        !self.is_cpu_read() && saving.map_or(true, |copy| copy.snapshot.is_some())
    }
    /// Prepares `copy` for a save of the image as `changes` changes left it.
    pub(super) fn begin_save(&self, copy: &mut SavedCopy, changes: u64) {
        if copy.snapshot_changes != changes && !self.is_cpu_read() {
            copy.snapshot = None;
        }
        copy.snapshot_changes = changes;
    }
    /// The GPU writes the storage beside the image's saves.
    pub fn storage_written(&self) {
        self.lacks_storage_writes.store(true, Ordering::Release);
    }
    /// Whether the storage can lack a GPU write to it that was not followed by `storage_complete`.
    pub fn lacks_storage_writes(&self) -> bool {
        self.lacks_storage_writes.load(Ordering::Acquire)
    }
    /// The storage holds every GPU write recorded to it so far.
    pub fn storage_complete(&self) {
        self.lacks_storage_writes.store(false, Ordering::Release);
    }
    /// Gives `copy`, of a save that left out writes, a snapshot that serves the save that writes
    /// them, as the CPU may store into the storage before it. The one the save made does not
    /// when the executor counted a write meanwhile and the image is not one the CPU reads.
    /// Without such a snapshot this reads the whole storage, unless that can lack a GPU write.
    pub(super) fn hold_storage(&self, copy: &mut SavedCopy) -> Result<(), HostDriverError> {
        loop {
            let changes = self.changes.load(Ordering::Acquire);
            if self.current_snapshot(copy).is_some() {
                return Ok(());
            }
            if self.lacks_storage_writes() {
                return Ok(());
            }
            let held = self.finalized.hold_to_read(&self.context)?;
            if held.finalized(self.address.pool) {
                return Ok(());
            }
            let size = self.layout.guest_size() as u64;
            let range = MultiRange::new(self.address.address, size);
            copy.snapshot = Some(read_guest_waited(&self.context, &range)?);
            copy.snapshot_changes = changes;
        }
    }
    /// The executor found the storage to hold every GPU write and handles later marks of CPU
    /// writes without a save: an image the CPU does not read needs no snapshot before the next
    /// GPU write. A save does not end the snapshot itself, as the load of an earlier mark the
    /// executor still handles leaves the image unsaved again. After this call the image stays
    /// saved until the next GPU write or load: an access that faults before the protection ends
    /// writes nothing.
    pub fn end_saves(&self) {
        let mut copy = self.lock_saving();
        if self.is_saved() {
            self.writes.all_stored();
            let last_write = self.last_write.load(Ordering::Acquire);
            self.saved
                .fetch_max(Parts::end_of(last_write), Ordering::AcqRel);
        }
        if !self.is_cpu_read() {
            copy.free_snapshot();
        }
    }
    /// A load the executor began replaces every GPU write to the image with the bytes of the
    /// storage, which needs none of them then. The image counts as saved only after its next save,
    /// which stores nothing of them: a later GPU write can belong to the epoch of the load.
    pub fn writes_replaced(&self) {
        let _copy = self.lock_saving();
        self.writes.all_stored();
    }
    /// Reloads the image from its storage with `reload`, which returns the bytes it loaded, if
    /// it loaded any. The newest staged texels reach the storage first, waiting for their epoch:
    /// their GPU writes precede the CPU write that caused the reload, and the reload must not take
    /// the storage without them. The loaded bytes renew the snapshot.
    ///
    /// # Errors
    /// Returns the error of the write-back or of `reload`.
    pub fn reload_with(
        &self,
        reload: impl FnOnce() -> Result<Option<LoadedBytes>, HostDriverError>,
    ) -> Result<(), HostDriverError> {
        let mut copy = self.lock_saving();
        self.write_newest_staged(&mut copy)?;
        let loaded = self.order.load(reload, |loaded| {
            let at = &loaded.as_ref()?.at;
            Some(at.start as u64..at.end as u64)
        })?;
        let Some(loaded) = loaded else {
            return Ok(());
        };
        if let Some(snapshot) = &mut copy.snapshot {
            snapshot[loaded.at].copy_from_slice(&loaded.bytes);
        }
        Ok(())
    }
    /// Renews the snapshot with `bytes` of the storage, which stores through GPU addresses
    /// wrote and the image loads next. The newest staged texels reach the storage first, as in
    /// `reload_with`.
    ///
    /// # Errors
    /// Returns the error of the write-back, or the memory error when the storage cannot be read.
    pub fn take_storage(&self, bytes: Range<usize>) -> Result<(), HostDriverError> {
        let mut copy = self.lock_saving();
        self.write_newest_staged(&mut copy)?;
        let loaded = bytes.start as u64..bytes.end as u64;
        self.order.load(
            || {
                let Some(snapshot) = &mut copy.snapshot else {
                    return Ok(());
                };
                let held = self.finalized.hold_to_read(&self.context)?;
                if !held.finalized(self.address.pool) {
                    let address = self.address.address + loaded.start;
                    let span = MultiRange::new(address, bytes.len() as u64);
                    read_into_waited(&self.context, &span, &mut snapshot[bytes])?;
                }
                Ok(())
            },
            |()| Some(loaded.clone()),
        )
    }
    /// The storage, which holds every GPU write to the image, takes bytes the snapshot lacks:
    /// the image leaves write-backs until a CPU access reads it again, whose save starts without a
    /// snapshot. Staged texels not yet written back are dropped, as the storage holds them.
    fn forget_cpu_read(&self) {
        let mut copy = self.lock_saving();
        self.cpu_read.store(false, Ordering::Release);
        copy.snapshot = None;
        copy.cpu_accessed = false;
        let staged = std::mem::take(&mut *self.lock_staged());
        if let Some(newest) = staged.last() {
            copy.written_back = copy.written_back.max(newest.read.epoch);
        }
    }
    /// The image no longer owns its storage: the saves and write-backs not yet run write nothing.
    pub fn retire(&self) {
        self.lock_saving().retired = true;
        // No save lists it from here on.
        self.open_saves.unlist(self);
    }
    /// The snapshot of `copy`, unless a GPU write to the storage ended it.
    pub(super) fn current_snapshot<'a>(&self, copy: &'a mut SavedCopy) -> Option<&'a mut Vec<u8>> {
        let is_current = copy.snapshot_changes == self.changes.load(Ordering::Acquire);
        copy.snapshot
            .as_mut()
            .filter(|_| is_current || self.is_cpu_read())
    }
    /// Writes the oldest staged texels that hold every submitted write through timeline value
    /// `through` into the storage: a newer readback also waits for later writes. True when there
    /// were some.
    pub(super) fn save_staged(
        &self,
        copy: &mut SavedCopy,
        through: u64,
    ) -> Result<bool, HostDriverError> {
        let oldest = self
            .lock_staged()
            .iter()
            .find(|staged| through <= self.parts.submitted_through(staged.read.epoch))
            .cloned();
        let Some(texels) = oldest else {
            return Ok(false);
        };
        match self.write_staged(copy, &texels) {
            // The game's stop left the readback out. The image itself holds the submitted writes.
            Err(error) if matches!(error.downcast_ref(), Some(jinnxd_vulkan::Error::Stopped)) => {
                Ok(false)
            }
            written => written.map(|_| true),
        }
    }
    /// `write_staged` for the texels staged last, if any.
    pub(super) fn write_newest_staged(&self, copy: &mut SavedCopy) -> Result<(), HostDriverError> {
        let newest = self.lock_staged().last().cloned();
        if let Some(texels) = newest {
            self.write_staged(copy, &texels)?;
        }
        Ok(())
    }
    /// Writes `texels` into the storage, waiting for the epoch that staged them, unless the
    /// storage holds that epoch's writes already: a newer write-back or a save that followed
    /// the epoch wrote them, or the image retired. True when the storage took them.
    fn write_staged(
        &self,
        copy: &mut SavedCopy,
        texels: &StagedTexels,
    ) -> Result<bool, HostDriverError> {
        let epoch = texels.read.epoch;
        if copy.retired
            || epoch <= copy.written_back
            || self
                .parts
                .holds_epoch(self.saved.load(Ordering::Acquire), epoch)
        {
            return Ok(false);
        }
        let bytes = texels.read.bytes(&self.parts)?;
        let regions = self.writes.lacking(&texels.regions);
        self.write_texels(copy, (&regions, &[]), |guest| {
            self.layout
                .swizzle_slice(0, 0, 0, 0, &bytes[texels.bytes.clone()], guest)?;
            Ok(())
        })?;
        self.writes.stored(&regions, &[]);
        copy.written_back = epoch;
        self.saved.fetch_max(Parts::end_of(epoch), Ordering::AcqRel);
        Ok(true)
    }
    /// Writes the regions `texels`, as `fill` writes them over the storage's layout, into the
    /// storage, except the bytes in `left` and those that hold another surface's newer texels.
    /// With a snapshot only the texels that differ from it are written, and they renew it.
    /// Without one all other bytes of the regions are written, and the image's bytes become the
    /// snapshot, with the storage's in `left` and in the regions left out for a newer write. An
    /// image a CPU access saved whole leaves its texels to write-backs from then on when it is of
    /// the staged shape; its snapshot outlasts `changed`, so no load may be pending.
    pub(super) fn write_texels(
        &self,
        copy: &mut SavedCopy,
        (texels, left): (&[RegionTexels], &[Range<u64>]),
        fill: impl FnOnce(&mut [u8]) -> Result<(), TextureCacheError>,
    ) -> Result<(), TextureCacheError> {
        let size = self.layout.guest_size() as u64;
        let SavedCopy {
            snapshot,
            scratch,
            cpu_accessed,
            ..
        } = copy;
        let cpu_read = left.is_empty() && *cpu_accessed && self.staged_bytes.is_some();
        let indices = |bytes: &Range<u64>| bytes.start as usize..bytes.end as usize;
        let storage = self.address.address..self.address.address + size;
        let written_below = || chunk_writes_reach(&self.context, &storage);
        let kept = left
            .iter()
            .chain(self.order.padding(&self.layout, written_below)?)
            .cloned();
        if let Some(snapshot) = snapshot {
            let replaced = self.order.take_older(texels, Stores::Changed);
            self.wait_to_renew()?;
            self.renew(snapshot, &replaced)?;
            scratch.clear();
            scratch.extend_from_slice(snapshot);
            fill(scratch)?;
            self.wait_to_renew()?;
            let turn = self.order.store_turn(texels, Stores::Changed, kept, size);
            self.renew(snapshot, &turn.replaced)?;
            for bytes in &turn.kept {
                scratch[indices(bytes)].copy_from_slice(&snapshot[indices(bytes)]);
            }
            let mut changed = turn.is_shared().then(Spans::new);
            self.write_changed(scratch, snapshot, changed.as_mut())?;
            if let Some(changed) = changed {
                self.order.changed_in_turn(&turn, texels, &changed);
            }
            drop(turn);
            std::mem::swap(snapshot, scratch);
            if cpu_read {
                self.cpu_read.store(true, Ordering::Release);
            }
            return Ok(());
        }
        let range = MultiRange::new(self.address.address, size);
        self.finalized
            .writeback_in_turn(&self.context, self.address.pool, &range, |guest| {
                let surface = (&self.layout, &*self.parts);
                let beside = self.writes.unstored_beside(surface, texels);
                let left_out: Spans = beside.iter().chain(left).cloned().collect();
                let storage: Vec<Vec<u8>> = left_out
                    .iter()
                    .map(|bytes| guest[indices(bytes)].to_vec())
                    .collect();
                fill(guest)?;
                let mut held = guest.to_vec();
                for (bytes, storage) in left_out.iter().zip(&storage) {
                    held[indices(bytes)].copy_from_slice(storage);
                }
                // The image can hold a write to another region logged since, whose bytes `held`
                // must not take. The save is incomplete then and reads the storage
                // (`hold_storage`).
                let is_storage = self.writes.unstored_beside(surface, texels) == beside;
                *snapshot = is_storage.then_some(held);
                if cpu_read {
                    self.cpu_read.store(true, Ordering::Release);
                }
                Ok(self.order.store_turn(texels, Stores::All, kept, size))
            })
    }
    /// Waits for the pending stores through device addresses, which `renew` must see. Not during
    /// the store's turn, which must not wait for the GPU.
    fn wait_to_renew(&self) -> Result<(), TextureCacheError> {
        match self.order.is_shared() {
            true => wait_for_stores(&self.context),
            false => Ok(()),
        }
    }
    /// Renews `snapshot` with `replaced`, bytes of the storage that hold another surface's
    /// texels: the image's differ from them wherever the store must write. The caller waited
    /// (`wait_to_renew`).
    fn renew(&self, snapshot: &mut [u8], replaced: &[Range<u64>]) -> Result<(), TextureCacheError> {
        if replaced.is_empty() {
            return Ok(());
        }
        let held = self.finalized.hold();
        if held.finalized(self.address.pool) {
            return Ok(());
        }
        for bytes in replaced {
            let span = MultiRange::new(self.address.address + bytes.start, bytes.end - bytes.start);
            let bytes = bytes.start as usize..bytes.end as usize;
            read_into_waited(&self.context, &span, &mut snapshot[bytes])?;
        }
        Ok(())
    }
    /// Writes the texels of `new` that differ from `old` into the storage, both over its
    /// layout, adds the bytes written to `changed`, and marks the pool chunks and code watches
    /// over them. Finalized storage takes nothing.
    fn write_changed(
        &self,
        new: &[u8],
        old: &[u8],
        mut changed: Option<&mut Spans>,
    ) -> Result<(), TextureCacheError> {
        let range = MultiRange::new(self.address.address, new.len() as u64);
        let held = self.finalized.hold();
        if held.finalized(self.address.pool) {
            return Ok(());
        }
        let texel = self.layout.descriptor().bytes_per_block;
        let differing = |bytes: Range<usize>, write: &mut dyn FnMut(Range<usize>)| {
            for_each_texel_difference(texel, &new[bytes.clone()], &old[bytes], write);
        };
        crate::image::write_parts(&self.context, &range, new, differing, |run| {
            if let Some(changed) = changed.as_deref_mut() {
                changed.push(run.start as u64..run.end as u64);
            }
        })
    }
}

/// `for_each_difference` over texels of `texel` bytes.
pub(super) fn for_each_texel_difference(
    texel: u32,
    first: &[u8],
    second: &[u8],
    each: impl FnMut(Range<usize>),
) {
    let is_whole = first.len().is_multiple_of(texel as usize);
    match texel {
        2 if is_whole => for_each_difference::<2>(first, second, each),
        4 if is_whole => for_each_difference::<4>(first, second, each),
        8 if is_whole => for_each_difference::<8>(first, second, each),
        16 if is_whole => for_each_difference::<16>(first, second, each),
        // A 12-byte texel can cross the 16-byte segments of block-linear storage.
        _ => for_each_difference::<1>(first, second, each),
    }
}

/// Calls `each` with the bytes of every run of `UNIT`-byte units that differ between `first` and
/// `second`, in order.
///
/// # Panics
/// Panics when a slice does not hold whole units.
pub fn for_each_difference<const UNIT: usize>(
    first: &[u8],
    second: &[u8],
    mut each: impl FnMut(Range<usize>),
) {
    /// The bytes compared at once while both slices agree.
    const BLOCK: usize = 64;
    let ((first, []), (second, [])) = (first.as_chunks::<UNIT>(), second.as_chunks::<UNIT>())
    else {
        panic!("compared slices of partial units");
    };
    let mut at = 0;
    while at < first.len() {
        let block = at..(at + BLOCK / UNIT).min(first.len());
        if first[block.clone()] == second[block.clone()] {
            at = block.end;
            continue;
        }
        let start = at
            + first[block.clone()]
                .iter()
                .zip(&second[block])
                .position(|(a, b)| a != b)
                .expect("the blocks differ");
        let len = first[start..]
            .iter()
            .zip(&second[start..])
            .position(|(a, b)| a == b)
            .unwrap_or(first.len() - start);
        at = start + len;
        each(start * UNIT..at * UNIT);
    }
}
