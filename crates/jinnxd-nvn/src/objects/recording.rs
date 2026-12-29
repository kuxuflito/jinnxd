//! Indexed storage for recording threads. Slot directories grow only during object creation.
use crate::{
    commands::CommandBuffer,
    program::Binding,
    texture::{NumberedTexture, Texture, ids::TextureName},
};
use std::{
    ops::{Deref, DerefMut},
    ptr,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicPtr, AtomicUsize, Ordering},
    },
};

const PAGE_BITS: u32 = 16;
const PAGE_SIZE: usize = 1 << PAGE_BITS;
const PAGE_MASK: usize = PAGE_SIZE - 1;

/// Padded command-buffer slots use smaller pages (256 × 64 B = 16 KiB per page) so concurrent
/// recording threads do not false-share a cache line when taking and returning buffers.
const BUFFER_PAGE_BITS: u32 = 8;
const BUFFER_PAGE_SIZE: usize = 1 << BUFFER_PAGE_BITS;
const BUFFER_PAGE_MASK: usize = BUFFER_PAGE_SIZE - 1;
const BUFFER_PAGES: usize = 1 << 14;
/// Maximum live command buffer IDs covered by `BufferSlots` (4,194,304 slots).
const MAX_BUFFER_SLOTS: usize = BUFFER_PAGES * BUFFER_PAGE_SIZE;

/// Cache-line-isolated reader count shards so concurrent recording threads do not contend on a
/// single atomic counter.
const READER_SHARDS: usize = 32;

#[repr(align(64))]
struct PaddedCount(AtomicUsize);
impl Default for PaddedCount {
    fn default() -> Self {
        Self(AtomicUsize::new(0))
    }
}

/// Sharded reader count: each reader increments its thread's shard; reclamation checks all shards.
struct ReaderCount {
    shards: Box<[PaddedCount]>,
}
impl Default for ReaderCount {
    fn default() -> Self {
        Self {
            shards: (0..READER_SHARDS).map(|_| PaddedCount::default()).collect(),
        }
    }
}
impl ReaderCount {
    #[inline]
    fn thread_shard(&self) -> &AtomicUsize {
        static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);
        thread_local! {
            static SHARD: usize = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) % READER_SHARDS;
        }
        let index = SHARD.with(|&index| index);
        &self.shards[index].0
    }
    fn any_active(&self) -> bool {
        self.shards
            .iter()
            .any(|shard| shard.0.load(Ordering::SeqCst) != 0)
    }
}

#[repr(align(64))]
struct PaddedPtr<T>(AtomicPtr<T>);
impl<T> Default for PaddedPtr<T> {
    fn default() -> Self {
        Self(AtomicPtr::default())
    }
}

type BufferSlotPage = OnceLock<Box<[PaddedPtr<CommandBuffer>]>>;

/// Cache-line-isolated ownership slots for command buffers so concurrent recording threads do not
/// false-share adjacent `AtomicPtr` slots.
struct BufferSlots {
    pages: Box<[BufferSlotPage]>,
}
impl Default for BufferSlots {
    fn default() -> Self {
        Self {
            pages: (0..BUFFER_PAGES).map(|_| OnceLock::new()).collect(),
        }
    }
}
impl BufferSlots {
    #[inline]
    fn slot(&self, id: u32) -> Option<&AtomicPtr<CommandBuffer>> {
        let page = self.pages.get((id >> BUFFER_PAGE_BITS) as usize)?.get()?;
        Some(&page[id as usize & BUFFER_PAGE_MASK].0)
    }
    fn create_slot(&self, id: u32) -> &AtomicPtr<CommandBuffer> {
        assert!(
            (id as usize) < MAX_BUFFER_SLOTS,
            "command buffer id {id} exceeds {MAX_BUFFER_SLOTS} slot directory"
        );
        let page = self.pages[(id >> BUFFER_PAGE_BITS) as usize].get_or_init(|| {
            (0..BUFFER_PAGE_SIZE)
                .map(|_| PaddedPtr::default())
                .collect()
        });
        &page[id as usize & BUFFER_PAGE_MASK].0
    }
    fn replace(&self, id: u32, value: Option<CommandBuffer>) -> Option<Retired<CommandBuffer>> {
        let pointer = value.map_or(ptr::null_mut(), |v| Box::into_raw(Box::new(v)));
        let old = self.create_slot(id).swap(pointer, Ordering::SeqCst);
        if old.is_null() {
            None
        } else {
            Some(Retired(old))
        }
    }
    fn take(&self, id: u32) -> Option<Box<CommandBuffer>> {
        let pointer = self.slot(id)?.swap(ptr::null_mut(), Ordering::AcqRel);
        if pointer.is_null() {
            None
        } else {
            // SAFETY: the swap transfers this slot's unique Box to the caller.
            Some(unsafe { Box::from_raw(pointer) })
        }
    }
}
impl Drop for BufferSlots {
    fn drop(&mut self) {
        for page in self.pages.iter_mut().filter_map(OnceLock::get_mut) {
            for slot in page.iter_mut() {
                let pointer = *slot.0.get_mut();
                if !pointer.is_null() {
                    // SAFETY: exclusive access to the directory excludes every slot user.
                    drop(unsafe { Box::from_raw(pointer) });
                }
            }
        }
    }
}
// SAFETY: each non-null slot uniquely owns one Box<CommandBuffer> transferred atomically.
unsafe impl Send for BufferSlots {}
// SAFETY: concurrent callers claim exclusive ownership of a slot's Box through an atomic swap.
unsafe impl Sync for BufferSlots {}

/// Each non-null slot owns one Box. Pages and the directory remain at stable addresses until
/// the driver drops. Readers access only published immutable values or transfer a slot's Box.
struct Slots<T> {
    pages: Box<[OnceLock<Page<T>>]>,
}
/// `PAGE_SIZE` slots, allocated when the first of them is created.
type Page<T> = Box<[AtomicPtr<T>]>;
impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self {
            pages: (0..PAGE_SIZE).map(|_| OnceLock::new()).collect(),
        }
    }
}
impl<T> Slots<T> {
    fn slot(&self, id: u32) -> Option<&AtomicPtr<T>> {
        Some(&self.pages[(id >> PAGE_BITS) as usize].get()?[id as usize & PAGE_MASK])
    }
    fn is_null_at(&self, id: u32) -> bool {
        self.slot(id)
            .is_none_or(|slot| slot.load(Ordering::SeqCst).is_null())
    }
    fn create_slot(&self, id: u32) -> &AtomicPtr<T> {
        &self.pages[(id >> PAGE_BITS) as usize]
            .get_or_init(|| (0..PAGE_SIZE).map(|_| AtomicPtr::default()).collect())
            [id as usize & PAGE_MASK]
    }
    fn replace_boxed(&self, id: u32, value: Option<Box<T>>) -> Option<Retired<T>> {
        let pointer = value.map_or(ptr::null_mut(), Box::into_raw);
        let old = self.create_slot(id).swap(pointer, Ordering::SeqCst);
        if old.is_null() {
            None
        } else {
            Some(Retired(old))
        }
    }
}
impl<T> Drop for Slots<T> {
    fn drop(&mut self) {
        for page in self.pages.iter_mut().filter_map(OnceLock::get_mut) {
            for slot in page.iter_mut() {
                let pointer = *slot.get_mut();
                if !pointer.is_null() {
                    // SAFETY: exclusive access to the directory excludes every slot user.
                    drop(unsafe { Box::from_raw(pointer) });
                }
            }
        }
    }
}
// SAFETY: slots own their values and transfer ownership atomically. Shared references to a
// value are admitted only by Published<T>, which requires T: Sync and defers reclamation.
unsafe impl<T: Send> Send for Slots<T> {}
// SAFETY: each non-null slot uniquely owns a Box; taking it requires an atomic swap. Shared
// reads require an admission to the published values; mutable access requires taking the Box
// from its slot.
unsafe impl<T: Send> Sync for Slots<T> {}

/// An unpublished allocation, reclaimed only after every admitted reader has returned.
struct Retired<T>(*mut T);
// SAFETY: the pointer owns a retired allocation of T in the shared, mutex-guarded retirement
// list. Reclamation requires exclusive list access and no admitted readers.
unsafe impl<T: Send> Send for Retired<T> {}
impl<T> Retired<T> {
    /// The retired allocation, once no reader can hold it.
    fn into_box(self) -> Box<T> {
        let pointer = std::mem::ManuallyDrop::new(self).0;
        // SAFETY: retirement owns the allocation, and the caller excludes admitted readers.
        unsafe { Box::from_raw(pointer) }
    }
}
impl<T> Drop for Retired<T> {
    fn drop(&mut self) {
        // SAFETY: retirement owns the allocation and reclamation excludes admitted readers.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

/// The emptied boxes of reclaimed values kept for the next publications, so that publishing
/// allocates only while the published set grows.
const VACANT_BOXES: usize = 64;

/// Values published under the driver's object mutex for readers admitted by a reader count.
/// Sequentially consistent admission, slot swap and zero-reader checks ensure a reader either
/// sees the replacement or prevents the replaced box from being reclaimed. Retired values survive
/// until a publication observes no readers, or driver drop; continuously overlapping readers
/// leave no fixed bound on the retirement list's size.
struct Published<T> {
    slots: Slots<Option<T>>,
    retirement: Mutex<Retirement<T>>,
}
struct Retirement<T> {
    retired: Vec<Retired<Option<T>>>,
    vacant: Vec<Box<Option<T>>>,
}
impl<T> Default for Published<T> {
    fn default() -> Self {
        Self {
            slots: Slots::default(),
            retirement: Mutex::new(Retirement {
                retired: Vec::new(),
                vacant: Vec::new(),
            }),
        }
    }
}
impl<T: Send + Sync> Published<T> {
    /// Publishes `value` at `id` and returns the replaced value when no reader of `readers` can
    /// hold it; otherwise the value is retired.
    fn publish_reclaiming(&self, readers: &ReaderCount, id: u32, value: Option<T>) -> Option<T> {
        let retirement = self
            .retirement
            .lock()
            .expect("recording snapshot retirement poisoned");
        self.publish_retiring(retirement, readers, id, value)
    }
    /// Publishes `value` at `id` under the held retirement lock; see `publish_reclaiming`.
    fn publish_retiring(
        &self,
        mut retirement: std::sync::MutexGuard<'_, Retirement<T>>,
        readers: &ReaderCount,
        id: u32,
        value: Option<T>,
    ) -> Option<T> {
        let Retirement { retired, vacant } = &mut *retirement;
        let boxed = value.map(|value| match vacant.pop() {
            Some(mut boxed) => {
                *boxed = Some(value);
                boxed
            }
            None => Box::new(Some(value)),
        });
        let old = self.slots.replace_boxed(id, boxed);
        if readers.any_active() {
            retired.extend(old);
            return None;
        }
        // Extract retired values under the lock so empty boxes return to `vacant`, then drop the
        // extracted values after releasing `retirement` so guest threads never stall dropping
        // accumulated recordings or prepared reaches under the lock.
        let mut to_drop = smallvec::SmallVec::<[T; 4]>::new();
        for reclaimed in retired.drain(..) {
            let mut boxed = reclaimed.into_box();
            if let Some(value) = boxed.take() {
                to_drop.push(value);
            }
            if vacant.len() < VACANT_BOXES {
                vacant.push(boxed);
            }
        }
        let value = old.and_then(|old| {
            let mut old = old.into_box();
            let value = old.take();
            if vacant.len() < VACANT_BOXES {
                vacant.push(old);
            }
            value
        });
        drop(retirement);
        drop(to_drop);
        value
    }
    /// The value at `id`, for a reader of the count this set is published under.
    fn get<'a>(&'a self, _admission: &'a Admission<'_>, id: u32) -> Option<&'a T> {
        let pointer = self
            .slots
            .slot(id)
            .map_or(ptr::null_mut(), |slot| slot.load(Ordering::SeqCst));
        // SAFETY: the admission retains replaced values while it lives. Published values are
        // immutable and T: Sync permits concurrent shared readers.
        unsafe { pointer.as_ref() }?.as_ref()
    }
}

/// A reader admitted to the values published under one reader count, until dropped.
struct Admission<'a>(&'a AtomicUsize);
impl<'a> Admission<'a> {
    #[inline]
    fn new(readers: &'a ReaderCount) -> Self {
        let shard = readers.thread_shard();
        shard.fetch_add(1, Ordering::SeqCst);
        Self(shard)
    }
}
impl Drop for Admission<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Values published under the retirement mutex: by object creation, mutation and finalization
/// under the driver's object mutex, and by the executor where a set says so. Readers never take
/// the retirement mutex and admit through per-thread counter shards.
pub(crate) struct Snapshots<T> {
    published: Published<T>,
    readers: ReaderCount,
}
impl<T> Default for Snapshots<T> {
    fn default() -> Self {
        Self {
            published: Published::default(),
            readers: ReaderCount::default(),
        }
    }
}
impl<T: Send + Sync> Snapshots<T> {
    pub(crate) fn is_null_at(&self, id: u32) -> bool {
        self.published.slots.is_null_at(id)
    }
    pub(crate) fn publish(&self, id: u32, value: Option<T>) {
        drop(self.published.publish_reclaiming(&self.readers, id, value));
    }
    /// Publishes `value` at `id` if `current` holds for it under the retirement mutex, which
    /// orders the test with every other publication.
    pub(crate) fn publish_when(&self, id: u32, value: T, current: impl FnOnce(&T) -> bool) {
        let retirement = self
            .published
            .retirement
            .lock()
            .expect("recording snapshot retirement poisoned");
        if current(&value) {
            drop(
                self.published
                    .publish_retiring(retirement, &self.readers, id, Some(value)),
            );
        }
    }
    pub(crate) fn read<R>(&self, id: u32, read: impl FnOnce(Option<&T>) -> R) -> R {
        let admission = Admission::new(&self.readers);
        read(self.published.get(&admission, id))
    }
    /// A reader of the published values for several reads, until dropped.
    pub(crate) fn admit(&self) -> SnapshotAdmission<'_, T> {
        SnapshotAdmission {
            snapshots: self,
            admission: Admission::new(&self.readers),
        }
    }
}
/// A reader of a [`Snapshots`], until dropped.
pub(crate) struct SnapshotAdmission<'a, T> {
    snapshots: &'a Snapshots<T>,
    admission: Admission<'a>,
}
impl<T: Send + Sync> SnapshotAdmission<'_, T> {
    pub(crate) fn get(&self, id: u32) -> Option<&T> {
        self.snapshots.published.get(&self.admission, id)
    }
}

/// Two sets of values published under one reader count, so that one admission reads both.
pub(crate) struct SnapshotPair<A, B> {
    first: Published<A>,
    second: Published<B>,
    readers: ReaderCount,
}
impl<A, B> Default for SnapshotPair<A, B> {
    fn default() -> Self {
        Self {
            first: Published::default(),
            second: Published::default(),
            readers: ReaderCount::default(),
        }
    }
}
impl<A: Send + Sync, B: Send + Sync> SnapshotPair<A, B> {
    /// Publishes `value` as the first set's `id`, returning the replaced value when no reader
    /// can hold it.
    pub(crate) fn publish_first(&self, id: u32, value: Option<A>) -> Option<A> {
        self.first.publish_reclaiming(&self.readers, id, value)
    }
    /// Publishes `value` as the second set's `id`, returning the replaced value when no reader
    /// can hold it.
    pub(crate) fn publish_second(&self, id: u32, value: Option<B>) -> Option<B> {
        self.second.publish_reclaiming(&self.readers, id, value)
    }
    pub(crate) fn admit(&self) -> PairAdmission<'_, A, B> {
        PairAdmission {
            pair: self,
            admission: Admission::new(&self.readers),
        }
    }
}
/// A reader of both sets of a [`SnapshotPair`], until dropped.
pub(crate) struct PairAdmission<'a, A, B> {
    pair: &'a SnapshotPair<A, B>,
    admission: Admission<'a>,
}
impl<A: Send + Sync, B: Send + Sync> PairAdmission<'_, A, B> {
    pub(crate) fn first(&self, id: u32) -> Option<&A> {
        self.pair.first.get(&self.admission, id)
    }
    pub(crate) fn second(&self, id: u32) -> Option<&B> {
        self.pair.second.get(&self.admission, id)
    }
}

pub(crate) struct RecordingObjects {
    pub(crate) textures: Snapshots<NumberedTexture>,
    pub(crate) programs: Snapshots<Binding>,
    /// Shared with the executor, which prepares the reach of contents.
    pub(crate) recordings: Arc<crate::commands::RecordingSnapshots>,
    buffers: BufferSlots,
}
impl RecordingObjects {
    pub(crate) fn new(recordings: Arc<crate::commands::RecordingSnapshots>) -> Self {
        Self {
            textures: Snapshots::default(),
            programs: Snapshots::default(),
            recordings,
            buffers: BufferSlots::default(),
        }
    }
    /// Runs `read` on the state of the texture `name` names, none once its pool was finalized.
    pub(crate) fn with_texture<R>(
        &self,
        name: TextureName,
        read: impl FnOnce(Option<&Texture>) -> R,
    ) -> R {
        self.textures.read(name.id, |current| {
            let named = current.filter(|current| current.number == name.number);
            read(named.map(|current| &current.texture))
        })
    }
    /// The state of the texture `name` names, none once its pool was finalized.
    pub(crate) fn texture(&self, name: TextureName) -> Option<Texture> {
        self.with_texture(name, |texture| texture.copied())
    }
    pub(crate) fn insert_buffer(&self, id: u32, buffer: CommandBuffer) {
        self.buffers.replace(id, Some(buffer));
    }
    pub(crate) fn remove_buffer(&self, id: u32) -> Option<Box<CommandBuffer>> {
        self.buffers.take(id)
    }
    #[inline]
    pub(crate) fn buffer(&self, id: u32) -> Option<Recorder<'_>> {
        let slot = self.buffers.slot(id)?;
        let pointer = slot.swap(ptr::null_mut(), Ordering::AcqRel);
        if pointer.is_null() {
            return None;
        }
        // SAFETY: the swap transfers this slot's unique Box to the returned Recorder.
        let buffer = unsafe { Box::from_raw(pointer) };
        Some(Recorder {
            slot,
            buffer: Some(buffer),
        })
    }
}

/// The entry owns the command buffer until it returns it to its slot. A simultaneous entry
/// on the same buffer sees an empty slot and faults; entries on other buffers are independent.
pub(crate) struct Recorder<'a> {
    slot: &'a AtomicPtr<CommandBuffer>,
    buffer: Option<Box<CommandBuffer>>,
}
impl Deref for Recorder<'_> {
    type Target = CommandBuffer;
    fn deref(&self) -> &Self::Target {
        self.buffer.as_ref().expect("a recorder owns its buffer")
    }
}
impl DerefMut for Recorder<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buffer.as_mut().expect("a recorder owns its buffer")
    }
}
impl Drop for Recorder<'_> {
    fn drop(&mut self) {
        let buffer = self
            .buffer
            .take()
            .expect("a recorder returns its buffer once");
        self.slot.store(Box::into_raw(buffer), Ordering::Release);
    }
}
