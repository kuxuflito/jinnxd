//! Which surfaces and mapped pages lie over pool bytes that buffer writes reach. A buffer write
//! under one of them has rendered texels to save before it (`HostImages::unsaved_under`) and texels
//! to refresh after it (`HostImages::begin_storage_loads`). Few writes are, so a writer keeps what a
//! check found and compares two counters until a surface comes to storage or leaves it.
use super::{HostImages, storage_index::StorageIndex};
use jinnxd_memory::PAGE_SIZE;
use std::ops::Range;

/// The changes to what lies over storage.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct StorageChanges {
    /// Counts the surfaces and mapped pages that came to storage and the eviction saves started.
    pub(super) arrivals: u64,
    /// Counts the surfaces and mapped pages that left their storage and the eviction saves that
    /// ended: the texels saved into storage before leave nothing over it
    /// (`HostImages::storage_departures`).
    pub(super) departures: u64,
}

impl StorageChanges {
    /// Whether what a check found when the changes were at `self` holds at `now`. Bytes with
    /// nothing over them (`unclaimed`) stay so until something comes to storage.
    fn stand(self, now: Self, unclaimed: bool) -> bool {
        match unclaimed {
            true => self.arrivals == now.arrivals,
            false => self == now,
        }
    }
}

/// The pool bytes a shader's storage binding can write, by their first address and size.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WrittenBytes {
    /// The bytes of a bound range.
    Bound(u64, u64),
    /// The bytes from an address a shader found itself, of a size nobody states. The storage that
    /// holds the address is what the shader writes; other surfaces in the range lie past its end.
    Inferred(u64, u64),
}

/// What a check found over `written`.
#[derive(Clone, Copy)]
pub(crate) struct StorageClaim {
    written: WrittenBytes,
    /// The part of `written` that surfaces share with it, by its first address and size; none
    /// when nothing lies over it.
    shared: Option<(u64, u64)>,
    at: StorageChanges,
}

/// What the last check found over a page of process addresses (`storage_unclaimed`).
#[derive(Clone, Copy)]
pub(super) struct PageClaim {
    page: u64,
    /// Whether no surface storage, mapped page or eviction save in flight covered the page.
    unclaimed: bool,
    at: StorageChanges,
}

impl HostImages {
    /// The surfaces and mapped pages that left their storage and the eviction saves that ended so
    /// far. Saves write rendered texels only into the storage of a surface or mapped page, during
    /// an eviction save also after the page left, so pool bytes with none of them over them
    /// (`has_native_storage`) and no departure since a point took no save since.
    pub(crate) fn storage_departures(&self) -> u64 {
        self.storage_changes.departures
    }

    /// The part of `written` that surfaces share, by its first address and size, which the writer
    /// saves before the write and refreshes after it. `kept` holds the writer's last check.
    #[inline]
    pub(crate) fn shared_storage(
        &self,
        written: WrittenBytes,
        kept: &mut Option<StorageClaim>,
    ) -> Option<(u64, u64)> {
        if let Some(claim) = kept
            && claim.written == written
            && claim.at.stand(self.storage_changes, claim.shared.is_none())
        {
            return claim.shared;
        }
        let shared = self.find_shared_storage(written);
        *kept = Some(StorageClaim {
            written,
            shared,
            at: self.storage_changes,
        });
        shared
    }

    #[cold]
    fn find_shared_storage(&self, written: WrittenBytes) -> Option<(u64, u64)> {
        match written {
            WrittenBytes::Bound(start, size) => self
                .is_claimed(&(start..start + size))
                .then_some((start, size)),
            WrittenBytes::Inferred(start, size) => {
                let end = self.claimed_through(start, start + size);
                (end > start).then_some((start, end - start))
            }
        }
    }

    /// Where the surfaces that hold `start`, or the pages from it that are mapped or that eviction
    /// saves in flight cover, end, at most `limit`; `start` when nothing holds it.
    fn claimed_through(&self, start: u64, limit: u64) -> u64 {
        let mut end = start;
        while end < limit {
            let page = end..(end / PAGE_SIZE + 1) * PAGE_SIZE;
            if !self.has_mapped_pages(page.clone()) && !self.has_eviction_save(&page) {
                break;
            }
            end = page.end;
        }
        self.by_storage.end_of_holders(start).max(end).min(limit)
    }

    /// Whether an eviction save in flight covers one of `bytes`.
    fn has_eviction_save(&self, bytes: &Range<u64>) -> bool {
        self.pending_eviction_saves
            .iter()
            .any(|save| save.overlaps(bytes))
    }

    /// Whether pool bytes have rendered texels to order against a buffer use: a host image, a
    /// mapped page or an eviction save in flight covers one of them.
    pub(crate) fn has_native_storage(&self, address: u64, size: u64) -> bool {
        self.is_covered(&(address..address + size), &self.in_use, |id| {
            self.image(id).host.is_some()
        })
    }

    /// Whether surface storage, a mapped page or an eviction save in flight covers one of `bytes`.
    fn is_claimed(&self, bytes: &Range<u64>) -> bool {
        self.is_covered(bytes, &self.by_storage, |_| true)
    }

    /// Whether the storage of a surface that `surfaces` lists and `accept` takes, a mapped page or
    /// an eviction save in flight covers one of `bytes`.
    fn is_covered(
        &self,
        bytes: &Range<u64>,
        surfaces: &StorageIndex,
        accept: impl FnMut(u32) -> bool,
    ) -> bool {
        self.has_mapped_pages(bytes.clone())
            || surfaces.any_overlapping(bytes.start, bytes.end, accept)
            || self.has_eviction_save(bytes)
    }

    /// Whether nothing claims a byte of `address..address + size`, which lies in one page: a
    /// buffer write there then has nothing to save before it and nothing to refresh after it.
    /// Consecutive reports land in one page, which the last check covers.
    pub(crate) fn storage_unclaimed(&mut self, (address, size): (u64, u64)) -> bool {
        let page = address / PAGE_SIZE;
        if (address + size).saturating_sub(1) / PAGE_SIZE != page {
            return false;
        }
        if let Some(claim) = self.page_claim
            && claim.page == page
            && claim.at.stand(self.storage_changes, claim.unclaimed)
        {
            return claim.unclaimed;
        }
        let unclaimed = !self.is_claimed(&(page * PAGE_SIZE..(page + 1) * PAGE_SIZE));
        self.page_claim = Some(PageClaim {
            page,
            unclaimed,
            at: self.storage_changes,
        });
        unclaimed
    }
}
