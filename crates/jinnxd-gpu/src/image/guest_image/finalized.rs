//! Finalized storage: the memory pool registrations whose storage the game finalized. Every
//! access of a host driver's images to a pool's storage in process memory (loads, reloads, block
//! reads and saves) names the registration it was made for, holds the record and does nothing
//! for finalized storage, which the game may have unmapped or reused. Finalizing waits for the
//! accesses in progress, so none runs once the call returns.
use super::{
    ImagePageMapping,
    spans::{outside, within},
    storage_order::StoreTurn,
};
use crate::image::{self, TextureCacheError, TextureContext};
use jinnxd_memory::MultiRange;
use std::{
    num::NonZeroU64,
    ops::Range,
    sync::{Arc, PoisonError, RwLock, RwLockReadGuard},
};

/// One registration of a memory pool: its id, which a later pool may reuse, and a number no
/// other registration has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolRegistration {
    pub id: u32,
    pub number: NonZeroU64,
}

/// A process address in the storage of the memory pool registration `pool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolAddress {
    pub pool: PoolRegistration,
    pub address: u64,
}

impl PoolAddress {
    /// The address `offset` bytes further in the same pool's storage.
    #[must_use]
    pub fn offset(self, offset: u64) -> Self {
        Self {
            address: self.address + offset,
            ..self
        }
    }
}

/// The live registration of each pool id; storage of any other registration is finalized. One
/// number per id, so the record stays as small as the pool table.
///
/// Invariant: the record is a leaf lock. A thread holds it at most once, only across reads
/// and writes of process memory, and takes no other lock while it holds it: tracking, the
/// page-save index, a surface save's lock, the turn of a store into shared storage and waits for
/// pending stores all come before it or after its release. There are two exceptions. A load's read
/// that divides across helper threads shares a lock of that read's own with them: no thread
/// holding that lock waits for the record. A write of texels over unsaved GPU writes
/// (`jinnxd_memory::UnsavedWrites`) and the save of those take the lock of the pool chunk that
/// holds them, both after the record: no thread holding that lock takes the record or waits for
/// the GPU. A nested hold would deadlock while a finalize waits for the
/// write lock, and a hold across a GPU readback would make the finalize, and every driver call
/// behind its objects lock, wait for the GPU.
#[derive(Clone, Default)]
pub struct FinalizedPools(Arc<RwLock<Registrations>>);

#[derive(Default)]
struct Registrations {
    /// The number of the newest registration, none before the first.
    newest: Option<NonZeroU64>,
    /// The live registration's number by pool id; none once the pool is finalized, or before
    /// the id was registered.
    live: Vec<Option<NonZeroU64>>,
}

impl FinalizedPools {
    /// A registration number no other registration has, for a pool about to be registered.
    pub fn new_number(&self) -> NonZeroU64 {
        let mut registrations = self.0.write().unwrap_or_else(PoisonError::into_inner);
        let number = registrations
            .newest
            .map_or(NonZeroU64::MIN, |newest| newest.saturating_add(1));
        registrations.newest = Some(number);
        number
    }
    /// Makes `pool` the live registration of its id, whose storage no finalized registration
    /// names.
    pub fn register(&self, pool: PoolRegistration) {
        let mut registrations = self.0.write().unwrap_or_else(PoisonError::into_inner);
        let index = pool.id as usize;
        if registrations.live.len() <= index {
            registrations.live.resize(index + 1, None);
        }
        registrations.live[index] = Some(pool.number);
    }
    /// Records pool `id`'s storage as finalized. Returns once no access to it runs; none starts
    /// afterwards.
    pub fn finalize(&self, id: u32) {
        let mut registrations = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(live) = registrations.live.get_mut(id as usize) {
            *live = None;
        }
    }
    /// Writes `convert`'s change of the bytes of `range`, storage of `pool`, back into process
    /// memory, preserving the bytes it leaves; finalized storage takes nothing. The bytes `kept`,
    /// from the start of `range`, are not written, so a CPU write to them meanwhile stays. The
    /// record is held for the read and for the write, not across `convert`, which may wait for
    /// the GPU.
    pub(crate) fn writeback(
        &self,
        context: &TextureContext,
        pool: PoolRegistration,
        range: &MultiRange,
        kept: &[Range<u64>],
        convert: impl FnOnce(&mut [u8]) -> Result<(), TextureCacheError>,
    ) -> Result<(), TextureCacheError> {
        self.writeback_in_turn(context, pool, range, |guest| {
            convert(guest)?;
            Ok(StoreTurn::leaving(kept))
        })
    }
    /// `writeback`, with the bytes it leaves and its turn among the stores into shared storage
    /// known once `convert` returns.
    pub(super) fn writeback_in_turn<'a>(
        &self,
        context: &TextureContext,
        pool: PoolRegistration,
        range: &MultiRange,
        convert: impl FnOnce(&mut [u8]) -> Result<StoreTurn<'a>, TextureCacheError>,
    ) -> Result<(), TextureCacheError> {
        self.writeback_with(context, pool, range, ExistingBytes::Preserve, convert)
    }
    /// `writeback_in_turn`, where `existing` tells whether `convert` leaves any byte of `range`.
    pub(super) fn writeback_with<'a>(
        &self,
        context: &TextureContext,
        pool: PoolRegistration,
        range: &MultiRange,
        existing: ExistingBytes,
        convert: impl FnOnce(&mut [u8]) -> Result<StoreTurn<'a>, TextureCacheError>,
    ) -> Result<(), TextureCacheError> {
        let mut guest = {
            let held = self.hold_to_read(context)?;
            if held.finalized(pool) {
                return Ok(());
            }
            match existing {
                ExistingBytes::Preserve => image::read_guest_waited(context, range)?,
                ExistingBytes::Overwrite => {
                    crate::texture_upload::zeroed_bytes(range.size() as usize)?.into_vec()
                }
            }
        };
        let turn = convert(&mut guest)?;
        let held = self.hold();
        if held.finalized(pool) {
            return Ok(());
        }
        if turn.kept.is_empty() {
            return image::write_range(context, range, &guest, None);
        }
        let written = outside(&turn.kept, range.size());
        let outside_kept = |bytes: Range<usize>, write: &mut dyn FnMut(Range<usize>)| {
            let storage = bytes.start as u64..bytes.end as u64;
            for part in within(&storage, &written) {
                write(part.start as usize - bytes.start..part.end as usize - bytes.start);
            }
        };
        image::write_parts(context, range, &guest, outside_kept, |_| {})
    }
    /// Runs `access` while holding the live-pool read lock if `pool` is still live; returns `None`
    /// once `pool` has been finalized or replaced. `access` only reads and writes process memory:
    /// it makes no tracking call, does not wait for the GPU and takes no lock but the one of a
    /// pool chunk with unsaved GPU writes (the invariant of [`FinalizedPools`]).
    pub fn access_if_live<R>(
        &self,
        pool: PoolRegistration,
        access: impl FnOnce() -> R,
    ) -> Option<R> {
        let held = self.hold();
        (!held.finalized(pool)).then(access)
    }
    /// Holds the record for an access to pool storage; a finalize waits until it is released.
    pub(crate) fn hold(&self) -> Held<'_> {
        Held(self.0.read().unwrap_or_else(PoisonError::into_inner))
    }
    /// Waits for the pending stores through device addresses, then holds the record for a
    /// read of pool storage, which reads with the `_waited` functions of `image`.
    pub(crate) fn hold_to_read(
        &self,
        context: &TextureContext,
    ) -> Result<Held<'_>, TextureCacheError> {
        image::wait_for_stores(context)?;
        Ok(self.hold())
    }
}

/// How [`FinalizedPools::writeback_with`] prepares the destination buffer before `convert` runs.
pub(super) enum ExistingBytes {
    /// It reads them, for those that `convert` leaves.
    Preserve,
    /// It reads nothing, as `convert` writes every byte.
    Overwrite,
}

/// The live registrations while an access to pool storage runs.
pub(crate) struct Held<'a>(RwLockReadGuard<'a, Registrations>);

impl Held<'_> {
    /// Whether `pool`'s storage is finalized: a later finalize or registration replaced it.
    pub(crate) fn finalized(&self, pool: PoolRegistration) -> bool {
        self.0.live.get(pool.id as usize) != Some(&Some(pool.number))
    }
    /// `mapping` as an image maps it: a range over finalized storage is a hole, because the
    /// pool's queued retirement unmaps it.
    pub(crate) fn applied(&self, mapping: ImagePageMapping) -> ImagePageMapping {
        let address = mapping.address.filter(|at| !self.finalized(at.pool));
        ImagePageMapping {
            address,
            cpu_mappable: mapping.cpu_mappable && address.is_some(),
            ..mapping
        }
    }
}
