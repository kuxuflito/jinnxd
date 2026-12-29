//! The order of the saves of surfaces that share storage.
//!
//! Process memory holds, for each byte a save writes, the texels of the newest write among the
//! surfaces that saved it. A save leaves out the bytes another surface stored under a newer
//! number, and tells the surfaces that share its storage which bytes it stores. A save of the
//! older surface can run second, because an access to the storage runs the saves of every surface
//! over it in no set order, and write-backs run on a thread of their own. Padding holds no texels
//! and is left out of these stores.
//!
//! Plain storage orders the saves and copies no texels between the images. The texels a write
//! left as they were can therefore be older in the image than those another surface stored. Which
//! texels a write left is known only from the snapshot:
//!
//! - A save with a snapshot writes the texels that changed, and only those count as stored under
//!   a write that did not replace the whole region. A texel such a write gave the value it had
//!   counts as left. The texels of a whole write that the storage still lacked count with the
//!   later write, because the snapshot cannot tell the two apart.
//! - A save without a snapshot stores the region as the image holds it.
//! - A draw counts as replacing its whole target. Another surface's newer texels outside its
//!   scissor or its triangles are overwritten with the image's older ones.
use super::{
    SurfaceSave,
    region_writes::RegionTexels,
    spans::{Spans, intersection, merged, outside, within, without},
};
use crate::image::TextureCacheError;
use jinnxd_texture::{TexelRegion, TextureLayout};
use std::{
    ops::Range,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

/// Held for each store of texels into storage that surfaces share, so that these stores happen
/// one at a time and each sees the numbers of those before it. GPU waits and readbacks run
/// without it.
pub(super) type StorageStores = Arc<Mutex<()>>;

/// Another surface over a part of this one's storage: the shared bytes from the start of each.
struct Sharer {
    save: Weak<SurfaceSave>,
    own: Range<u64>,
    others: Range<u64>,
}

/// Bytes of a surface's storage that hold another surface's texels, and the number of their
/// write.
struct OtherTexels {
    bytes: Range<u64>,
    number: u64,
}

/// A surface's place among the surfaces that share its storage.
pub(super) struct StorageOrder {
    stores: StorageStores,
    /// Whether `sharers` was ever filled.
    shared: AtomicBool,
    /// Listed by the executor, read by saves on other threads.
    sharers: Mutex<Vec<Sharer>>,
    /// What the saves of other surfaces stored since this one's last store, in disjoint ranges.
    stored_by_others: Mutex<Vec<OtherTexels>>,
    /// The bytes of the storage that hold no texel, found at the first store that leaves them out.
    padding: OnceLock<Spans>,
}

/// The turn of one store.
#[derive(Default)]
pub(super) struct StoreTurn<'a> {
    /// The bytes the store leaves as they are.
    pub(super) kept: Spans,
    /// The bytes that hold another surface's older texels, stored since `take_older`.
    pub(super) replaced: Spans,
    stores: Option<MutexGuard<'a, ()>>,
}
impl StoreTurn<'_> {
    /// Whether it is a turn among surfaces that share the storage.
    pub(super) fn is_shared(&self) -> bool {
        self.stores.is_some()
    }
    /// A store that leaves out `kept` and needs no order.
    pub(super) fn leaving(kept: &[Range<u64>]) -> Self {
        Self {
            kept: kept.iter().cloned().collect(),
            ..Self::default()
        }
    }
}

/// How a store writes the texels of its regions.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Stores {
    /// Those that differ from the snapshot.
    Changed,
    All,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl StorageOrder {
    pub(super) fn new(stores: StorageStores) -> Self {
        Self {
            stores,
            shared: AtomicBool::new(false),
            sharers: Mutex::default(),
            stored_by_others: Mutex::default(),
            padding: OnceLock::new(),
        }
    }
    /// Whether another surface with a save lies over the storage.
    pub(super) fn is_shared(&self) -> bool {
        self.shared.load(Ordering::Acquire)
    }
    /// The bytes of storage of `layout` that hold no texel; none where a store may write them, as
    /// neither another surface (`is_shared`) lies over the storage nor, which `written_below` tells,
    /// a GPU write in a pool chunk reached it.
    pub(super) fn padding(
        &self,
        layout: &TextureLayout,
        written_below: impl FnOnce() -> bool,
    ) -> Result<&[Range<u64>], TextureCacheError> {
        if !self.is_shared() && !written_below() {
            return Ok(&[]);
        }
        if let Some(padding) = self.padding.get() {
            return Ok(padding);
        }
        let padding = padding_of(layout)?;
        Ok(self.padding.get_or_init(|| padding))
    }
    /// Takes the bytes that hold another surface's older texels, which a store of `texels` is
    /// about to replace.
    pub(super) fn take_older(&self, texels: &[RegionTexels], stores: Stores) -> Spans {
        if !self.is_shared() {
            return Spans::new();
        }
        self.take_older_except(texels, stores, |_| {})
    }
    /// `take_older`, and calls `newer` with the bytes that hold newer texels.
    fn take_older_except(
        &self,
        texels: &[RegionTexels],
        stores: Stores,
        mut newer: impl FnMut(Range<u64>),
    ) -> Spans {
        let regions = merged(texels.iter().map(|texels| texels.bytes.clone()));
        let mut older = Spans::new();
        let mut others = lock(&self.stored_by_others);
        for OtherTexels { bytes, number } in std::mem::take(&mut *others) {
            let mut left = without(&bytes, &regions);
            for texels in texels {
                let bytes = intersection(&bytes, &texels.bytes);
                if bytes.is_empty() {
                    continue;
                }
                if number > texels.number {
                    newer(bytes.clone());
                    left.push(bytes);
                } else if number > texels.whole && stores == Stores::Changed {
                    left.push(bytes);
                } else {
                    older.push(bytes);
                }
            }
            others.extend(left.into_iter().map(|bytes| OtherTexels { bytes, number }));
        }
        older
    }
    /// Starts the store of `texels` into the surface's storage of `size` bytes, except the bytes
    /// in `left`.
    pub(super) fn store_turn(
        &self,
        texels: &[RegionTexels],
        stores: Stores,
        left: impl Iterator<Item = Range<u64>>,
        size: u64,
    ) -> StoreTurn<'_> {
        let regions = merged(texels.iter().map(|texels| texels.bytes.clone()));
        let mut turn = StoreTurn {
            kept: outside(&regions, size),
            ..StoreTurn::default()
        };
        turn.kept.extend(left);
        if self.is_shared() {
            turn.stores = Some(lock(&self.stores));
            turn.replaced = self.take_older_except(texels, stores, |bytes| turn.kept.push(bytes));
        }
        turn.kept = merged(turn.kept);
        if turn.stores.is_some() {
            for texels in texels {
                if texels.is_whole() || stores == Stores::All {
                    self.tell_sharers(&without(&texels.bytes, &turn.kept), texels.number);
                } else if !texels.whole_is_stored {
                    // Only the changed texels are known to be those of the newest write
                    // (`changed_in_turn`). The others are those of the whole write before it,
                    // where no other surface stored newer ones.
                    let newer = lock(&self.stored_by_others)
                        .iter()
                        .filter(|other| other.number > texels.whole)
                        .map(|other| other.bytes.clone())
                        .chain(turn.kept.iter().cloned())
                        .collect::<Spans>();
                    let stored = without(&texels.bytes, &merged(newer));
                    self.tell_sharers(&stored, texels.whole);
                }
            }
        }
        turn
    }
    /// The store in its turn changed the bytes `changed`, apart and in ascending order: those of
    /// a write that left texels count as stored under its number.
    pub(super) fn changed_in_turn(
        &self,
        _turn: &StoreTurn<'_>,
        texels: &[RegionTexels],
        changed: &[Range<u64>],
    ) {
        for texels in texels.iter().filter(|texels| !texels.is_whole()) {
            self.tell_sharers(&within(&texels.bytes, changed), texels.number);
        }
    }
    /// Records with the surfaces that share the storage that the bytes `stored`, apart and in
    /// ascending order, take the texels of write `number`.
    fn tell_sharers(&self, stored: &[Range<u64>], number: u64) {
        for sharer in lock(&self.sharers).iter() {
            let Some(save) = sharer.save.upgrade() else {
                continue;
            };
            let at = |byte: u64| byte - sharer.own.start + sharer.others.start;
            let stored: Spans = within(&sharer.own, stored)
                .into_iter()
                .map(|bytes| at(bytes.start)..at(bytes.end))
                .collect();
            if !stored.is_empty() {
                note_stored(&mut lock(&save.order.stored_by_others), &stored, number);
            }
        }
    }
    /// Whether other surfaces stored texels since this one's last store, or have texels of their
    /// writes so far to store.
    pub(super) fn takes_others(&self) -> bool {
        // A surface counts as saved after it told this one what it stored.
        self.is_shared()
            && (lock(&self.sharers)
                .iter()
                .filter_map(|sharer| sharer.save.upgrade())
                .any(|save| !save.is_saved())
                || self.holds_others())
    }
    /// Whether other surfaces stored texels since this one's last store.
    fn holds_others(&self) -> bool {
        self.is_shared() && !lock(&self.stored_by_others).is_empty()
    }
    /// Runs `read`, which reads the storage, unless it holds texels other surfaces stored.
    pub(super) fn read_unshared<T>(&self, read: impl FnOnce() -> T) -> Option<T> {
        let _stores = self.is_shared().then(|| lock(&self.stores));
        (!self.holds_others()).then(read)
    }
    /// Runs `load`, which reads bytes of the storage for the image and returns the range it read.
    /// The image then holds the texels other surfaces stored there, so a later save compares with
    /// them as with its own. What others store during the load is kept.
    pub(super) fn load<T, E>(
        &self,
        load: impl FnOnce() -> Result<T, E>,
        loaded: impl FnOnce(&T) -> Option<Range<u64>>,
    ) -> Result<T, E> {
        if !self.is_shared() {
            return load();
        }
        let before = {
            // A store tells its bytes before it writes them. Between two turns the storage holds
            // the bytes of every entry, so the load reads them.
            let _stores = lock(&self.stores);
            std::mem::take(&mut *lock(&self.stored_by_others))
        };
        let result = load();
        let loaded = result.as_ref().ok().and_then(loaded);
        let mut others = lock(&self.stored_by_others);
        let known = merged(others.iter().map(|other| other.bytes.clone()).chain(loaded));
        others.extend(
            before
                .into_iter()
                .flat_map(|OtherTexels { bytes, number }| {
                    without(&bytes, &known)
                        .into_iter()
                        .map(move |bytes| OtherTexels { bytes, number })
                }),
        );
        drop(others);
        result
    }
}

/// Records that the bytes `stored`, apart and in ascending order, hold the texels of write
/// `number`.
fn note_stored(others: &mut Vec<OtherTexels>, stored: &[Range<u64>], number: u64) {
    let mut now = Vec::with_capacity(others.len() + stored.len());
    for OtherTexels { bytes, number } in others.drain(..) {
        now.extend(
            without(&bytes, stored)
                .into_iter()
                .map(|bytes| OtherTexels { bytes, number }),
        );
    }
    now.extend(stored.iter().map(|bytes| OtherTexels {
        bytes: bytes.clone(),
        number,
    }));
    *others = now;
}

/// The bytes of storage of `layout` that hold no texel.
pub(super) fn padding_of(layout: &TextureLayout) -> Result<Spans, TextureCacheError> {
    let mut storage = vec![0; layout.guest_size()];
    for (level, mip) in (0..).zip(layout.mips()) {
        let slice = vec![TEXEL; mip.host_slice_stride];
        for layer in 0..layout.descriptor().layers {
            for z in 0..mip.depth {
                layout.swizzle_slice(level, layer, z, 0, &slice, &mut storage)?;
            }
        }
    }
    Ok(unmarked(&storage))
}

/// The bytes of `size` bytes of storage of `layout`, from offset `start`, that hold no texel of
/// `regions`.
pub(super) fn bytes_beside(
    layout: &TextureLayout,
    (start, size): (usize, usize),
    regions: impl Iterator<Item = TexelRegion>,
) -> Result<Spans, TextureCacheError> {
    let mut storage = vec![0; size];
    for region in regions {
        let texels = vec![TEXEL; layout.region_size(region)];
        layout.swizzle_region(region, start, &texels, &mut storage)?;
    }
    Ok(unmarked(&storage))
}

/// Marks a byte that holds a texel.
const TEXEL: u8 = u8::MAX;

/// The runs of bytes of `storage` not marked `TEXEL`.
fn unmarked(storage: &[u8]) -> Spans {
    let mut unmarked = Spans::new();
    let mut at = 0;
    for run in storage.chunk_by(|a, b| a == b) {
        let end = at + run.len() as u64;
        if run[0] != TEXEL {
            unmarked.push(at..end);
        }
        at = end;
    }
    unmarked
}

impl SurfaceSave {
    /// Orders the saves of the image and of `other`, whose storage overlaps, from now on. The
    /// image was not written yet. Waits for a save of `other` in progress, which knows nothing of
    /// the image.
    pub fn share_storage_with(self: &Arc<Self>, other: &Arc<Self>) {
        let [own, others] = [self, other].map(|save| {
            save.address.address..save.address.address + save.layout.guest_size() as u64
        });
        let shared = own.start.max(others.start)..own.end.min(others.end);
        if shared.is_empty() {
            return;
        }
        let shared_in =
            |storage: &Range<u64>| shared.start - storage.start..shared.end - storage.start;
        let (own, others) = (shared_in(&own), shared_in(&others));
        for (save, sharer) in [
            (
                self,
                Sharer {
                    save: Arc::downgrade(other),
                    own: own.clone(),
                    others: others.clone(),
                },
            ),
            (
                other,
                Sharer {
                    save: Arc::downgrade(self),
                    own: others,
                    others: own,
                },
            ),
        ] {
            let mut sharers = lock(&save.order.sharers);
            sharers.retain(|sharer| sharer.save.strong_count() > 0);
            sharers.push(sharer);
            save.order.shared.store(true, Ordering::Release);
        }
        drop(other.lock_saving());
    }
    /// Whether a surface that shares the storage was written after this image's newest write.
    pub fn is_written_over(&self) -> bool {
        let newest = self.writes.newest();
        self.order.is_shared()
            && lock(&self.order.sharers)
                .iter()
                .filter_map(|sharer| sharer.save.upgrade())
                .any(|save| save.writes.newest() > newest)
    }
}
