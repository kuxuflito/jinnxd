//! Fixed backing aliases inside an owned address reservation.

use super::{Backing, HostMemoryLayout, SharedMemory, checked_range, invalid, validate_size};
use crate::{Protection, SharedAllocation};
use std::{io, ops::Range, ptr::NonNull, sync::Arc};

#[cfg(target_os = "linux")]
#[path = "fixed/linux.rs"]
mod platform;
#[cfg(target_os = "windows")]
#[path = "fixed/windows.rs"]
mod platform;

#[derive(Clone, Debug)]
struct Mapping {
    backing: Arc<Backing>,
    offset: usize,
    protection: Protection,
    _allocation: Option<SharedAllocation>,
}

#[derive(Clone, Debug)]
struct Region {
    range: Range<usize>,
    mapping: Option<Mapping>,
}

/// A stable shared-view address range, initially inaccessible; movable between threads, but not Sync.
///
/// Every address remains owned until release. Mapped regions retain their backing.
/// Transitions require all mapped Rust references to end. Raw accesses must end
/// or use the retained fault-range protocol: Windows can temporarily unmap
/// neighboring pages when splitting a view, and the partial-unmap reader waits
/// for survivor mappings before retrying. Other owners' aliases remain mapped.
///
/// Validation and metadata allocation errors leave native state unchanged. Native
/// transition errors poison the owner: stop all access until `reset` succeeds, or
/// release it. On Linux, a failed MAP_FIXED replacement instead aborts the process
/// with a diagnostic: the kernel may have removed the old mapping, so returning an
/// owner or attempting to reacquire the address could corrupt unrelated memory.
/// Drop attempts cleanup; a native cleanup failure may leak addresses.
#[derive(Debug)]
pub struct FixedMemory {
    ptr: NonNull<u8>,
    size: usize,
    page_size: usize,
    regions: Vec<Region>,
    poisoned: bool,
    reserved: bool,
}

// SAFETY: virtual reservations and their platform handles are thread-neutral.
// Moving the owner exposes no references. Callers must end or synchronize every
// raw access before ownership transfer, transitions and release; &mut operations
// remain exclusive and this type is not Sync.
unsafe impl Send for FixedMemory {}

impl FixedMemory {
    /// Reserves a nonzero host-page-aligned length fitting `isize`.
    /// Windows requires placeholder APIs (Windows 10 version 1803 or later).
    pub fn new(size: usize) -> io::Result<Self> {
        let page_size = HostMemoryLayout::query().page_size;
        validate_size(size, page_size)?;
        let mut regions = Vec::new();
        regions.try_reserve(1).map_err(io::Error::other)?;
        regions.push(Region {
            range: 0..size,
            mapping: None,
        });
        Ok(Self {
            ptr: platform::reserve(size)?,
            size,
            page_size,
            regions,
            poisoned: false,
            reserved: true,
        })
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Tests mapping presence for an arbitrary byte range, independent of
    /// permissions. Empty ranges at or below the reservation end are vacuous.
    /// Poisoned owners report false until reset succeeds.
    pub fn is_range_mapped(&self, offset: usize, size: usize) -> bool {
        let Some(end) = offset.checked_add(size).filter(|end| *end <= self.size) else {
            return false;
        };
        if self.poisoned {
            return false;
        }
        if size == 0 {
            return true;
        }
        let first = self
            .regions
            .partition_point(|region| region.range.end <= offset);
        self.regions[first..]
            .iter()
            .take_while(|region| region.range.start < end)
            .all(|region| region.mapping.is_some())
    }

    /// Stable raw address. Dereference only known mapped pages with appropriate
    /// permissions while unpoisoned, synchronizing conflicting alias access.
    /// Never externally unmap or replace any part of this owner. An externally
    /// coordinated tracking protocol may overlay protections while retaining this
    /// owner and excluding transitions. Reapply tracking permissions after every
    /// mapping change: Windows splits may remap neighboring pages with the stored
    /// mapping protection. Tracking must retire before release.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Reserves metadata for `transitions` later map, unmap or protect calls,
    /// so that an owner keeping several views in step can fail before it
    /// changes any of them.
    pub(crate) fn reserve_transitions(
        &mut self,
        transitions: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        self.regions.try_reserve(2 * transitions)
    }

    /// Replaces a range with a backing alias. All offsets and lengths use host
    /// page alignment, including Windows backing offsets below 64 KiB.
    /// Backing contents are preserved, and aliases may have different permissions.
    pub fn map(
        &mut self,
        offset: usize,
        backing: &SharedMemory,
        backing_offset: usize,
        size: usize,
        protection: Protection,
    ) -> io::Result<()> {
        self.map_retained(offset, backing, backing_offset, size, protection, None)
    }

    /// Maps a leased allocation and retains it across partial unmaps, splits and
    /// protection changes. Its backing range cannot be recycled until the last
    /// mapped alias retires. Offsets and size must use host-page alignment.
    pub fn map_allocation(
        &mut self,
        offset: usize,
        allocation: &SharedAllocation,
        allocation_offset: usize,
        size: usize,
        protection: Protection,
    ) -> io::Result<()> {
        checked_range(allocation_offset, size, allocation.size())?;
        self.map_retained(
            offset,
            allocation.backing(),
            allocation.offset() + allocation_offset,
            size,
            protection,
            Some(allocation.clone()),
        )
    }

    fn map_retained(
        &mut self,
        offset: usize,
        backing: &SharedMemory,
        backing_offset: usize,
        size: usize,
        protection: Protection,
        allocation: Option<SharedAllocation>,
    ) -> io::Result<()> {
        let range = self.range(offset, size)?;
        checked_range(backing_offset, size, backing.0.size)?;
        if !backing_offset.is_multiple_of(self.page_size) {
            return Err(invalid("backing offset is not page-aligned"));
        }
        self.prepare()?;
        let mapping = Mapping {
            backing: backing.0.clone(),
            offset: backing_offset,
            protection,
            _allocation: allocation,
        };
        let result = self.map_range(range, mapping);
        self.finish(result)
    }

    /// Restores inaccessible reservation without discarding backing contents.
    /// Already unmapped pages are accepted. The range must be nonempty and aligned.
    pub fn unmap(&mut self, offset: usize, size: usize) -> io::Result<()> {
        let range = self.range(offset, size)?;
        self.prepare()?;
        let result = self.clear_range(range);
        self.finish(result)
    }

    /// Changes data permissions on an entirely mapped, nonempty aligned range.
    /// None retains the backing and bytes; it is distinct from `unmap`.
    pub fn protect(
        &mut self,
        offset: usize,
        size: usize,
        protection: Protection,
    ) -> io::Result<()> {
        let range = self.range(offset, size)?;
        let first = self.regions.partition_point(|r| r.range.end <= range.start);
        if self.regions[first..]
            .iter()
            .take_while(|r| r.range.start < range.end)
            .any(|r| r.mapping.is_none())
        {
            return Err(invalid("protection range contains unmapped pages"));
        }
        self.prepare()?;
        let result = self.protect_range(range, protection);
        self.finish(result)
    }

    /// Removes every view, preserving the base reservation, and clears poisoning
    /// on success. Retry after an error; contents remain in other backing aliases.
    pub fn reset(&mut self) -> io::Result<()> {
        let result = self.clear_range(0..self.size);
        self.poisoned = result.is_err();
        result
    }

    /// Releases all addresses. On failure returns the still-owned complete range;
    /// views may already have been removed and the owner is poisoned.
    pub fn release(mut self) -> Result<(), (Self, io::Error)> {
        if let Err(error) = self.release_inner() {
            return Err((self, error));
        }
        Ok(())
    }

    fn range(&self, offset: usize, size: usize) -> io::Result<Range<usize>> {
        validate_size(size, self.page_size)?;
        checked_range(offset, size, self.size)?;
        if !offset.is_multiple_of(self.page_size) {
            return Err(invalid("offset is not page-aligned"));
        }
        Ok(offset..offset + size)
    }

    fn prepare(&mut self) -> io::Result<()> {
        if self.poisoned {
            return Err(io::Error::other(
                "fixed memory is poisoned; reset or release it",
            ));
        }
        // At most two boundary splits, before any native state changes.
        self.regions.try_reserve(2).map_err(io::Error::other)
    }

    fn finish(&mut self, result: io::Result<()>) -> io::Result<()> {
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn bounds(&mut self, range: &Range<usize>) -> io::Result<Range<usize>> {
        self.split(range.start)?;
        self.split(range.end)?;
        Ok(self.regions.partition_point(|r| r.range.end <= range.start)
            ..self.regions.partition_point(|r| r.range.start < range.end))
    }

    fn split(&mut self, at: usize) -> io::Result<()> {
        let index = self.regions.partition_point(|r| r.range.end <= at);
        if index == self.regions.len() || self.regions[index].range.start == at {
            return Ok(());
        }
        let old = self.regions[index].clone();
        #[cfg(target_os = "windows")]
        let _partial_unmap = old
            .mapping
            .as_ref()
            .map(|_| crate::partial_unmap::begin_split());
        #[cfg(target_os = "windows")]
        {
            self.clear_region(index)?;
            // SAFETY: this exact native placeholder belongs to this owner.
            unsafe {
                platform::split(self.ptr.as_ptr().add(old.range.start), at - old.range.start)?;
            }
        }
        let mut right = old.clone();
        right.range.start = at;
        if let Some(mapping) = &mut right.mapping {
            mapping.offset += at - old.range.start;
        }
        self.regions[index].range.end = at;
        #[cfg(target_os = "windows")]
        {
            right.mapping = None;
        }
        self.regions.insert(index + 1, right);
        #[cfg(target_os = "windows")]
        if let Some(mapping) = old.mapping {
            let mut right = mapping.clone();
            right.offset += at - old.range.start;
            self.map_region(index, mapping)?;
            self.map_region(index + 1, right)?;
            if let Some(split) = &_partial_unmap {
                // SAFETY: both survivors are remapped, each within one native view.
                unsafe {
                    split.restore(self.ptr.as_ptr().add(old.range.start), at - old.range.start)?;
                    split.restore(self.ptr.as_ptr().add(at), old.range.end - at)?;
                }
            }
        }
        Ok(())
    }

    fn map_range(&mut self, range: Range<usize>, mapping: Mapping) -> io::Result<()> {
        let indices = self.bounds(&range)?;
        #[cfg(target_os = "windows")]
        {
            for index in indices.clone() {
                self.clear_region(index)?;
            }
            self.coalesce(indices)?;
            let index = self.regions.partition_point(|r| r.range.end <= range.start);
            self.map_region(index, mapping)
        }
        #[cfg(target_os = "linux")]
        {
            // SAFETY: checked range remains completely owned, even across aliases.
            unsafe {
                platform::map(
                    self.ptr.as_ptr().add(range.start),
                    range.len(),
                    &mapping.backing.handle,
                    mapping.offset,
                    mapping.protection,
                )?;
            }
            self.regions[indices.start] = Region {
                range,
                mapping: Some(mapping),
            };
            self.regions.drain(indices.start + 1..indices.end);
            Ok(())
        }
    }

    #[cfg(target_os = "windows")]
    fn map_region(&mut self, index: usize, mapping: Mapping) -> io::Result<()> {
        let region = &mut self.regions[index];
        let protection = mapping.protection;
        // SAFETY: exact owned placeholder and live immutable backing range.
        unsafe {
            platform::map(
                self.ptr.as_ptr().add(region.range.start),
                region.range.len(),
                &mapping.backing.handle,
                mapping.offset,
            )?;
        }
        // Record the native mapping before a fallible permission change.
        region.mapping = Some(mapping);
        // SAFETY: successful map above covers this complete region.
        unsafe {
            platform::protect(
                self.ptr.as_ptr().add(region.range.start),
                region.range.len(),
                protection,
            )
        }
    }

    fn clear_region(&mut self, index: usize) -> io::Result<()> {
        let region = &mut self.regions[index];
        if region.mapping.is_some() {
            // SAFETY: exact owned native view on Windows, owned subrange on Linux.
            unsafe {
                platform::unmap(
                    self.ptr.as_ptr().add(region.range.start),
                    region.range.len(),
                )?;
            }
            region.mapping = None;
        }
        Ok(())
    }

    fn clear_range(&mut self, range: Range<usize>) -> io::Result<()> {
        let indices = self.bounds(&range)?;
        for index in indices.clone() {
            self.clear_region(index)?;
        }
        // Join the cleared run with any immediately adjacent holes so metadata stays compact.
        let start = if indices.start > 0 && self.regions[indices.start - 1].mapping.is_none() {
            indices.start - 1
        } else {
            indices.start
        };
        let end = if indices.end < self.regions.len() && self.regions[indices.end].mapping.is_none()
        {
            indices.end + 1
        } else {
            indices.end
        };
        self.coalesce(start..end)
    }

    fn coalesce(&mut self, indices: Range<usize>) -> io::Result<()> {
        if indices.len() <= 1 {
            return Ok(());
        }
        let end = self.regions[indices.end - 1].range.end;
        #[cfg(target_os = "windows")]
        {
            let start = self.regions[indices.start].range.start;
            // SAFETY: consecutive complete owned placeholders, with no views.
            unsafe {
                platform::coalesce(self.ptr.as_ptr().add(start), end - start)?;
            }
        }
        self.regions[indices.start].range.end = end;
        self.regions.drain(indices.start + 1..indices.end);
        Ok(())
    }

    fn protect_range(&mut self, range: Range<usize>, protection: Protection) -> io::Result<()> {
        let indices = self.bounds(&range)?;
        for index in indices {
            let region = &mut self.regions[index];
            // SAFETY: validation confirmed all pages mapped; splitting retained them.
            unsafe {
                platform::protect(
                    self.ptr.as_ptr().add(region.range.start),
                    region.range.len(),
                    protection,
                )?;
            }
            if let Some(mapping) = &mut region.mapping {
                mapping.protection = protection;
            }
        }
        Ok(())
    }

    fn release_inner(&mut self) -> io::Result<()> {
        #[cfg(target_os = "windows")]
        self.reset()?;
        // SAFETY: still owns every address; Windows reset leaves one placeholder.
        let result = unsafe { platform::release(self.ptr, self.size) };
        self.finish(result)?;
        self.reserved = false;
        Ok(())
    }
}

impl Drop for FixedMemory {
    fn drop(&mut self) {
        if self.reserved && self.release_inner().is_err() {
            // A leaked native view remains an alias. Keep its allocation
            // leases alive so their backing ranges cannot be recycled.
            std::mem::forget(std::mem::take(&mut self.regions));
        }
    }
}
