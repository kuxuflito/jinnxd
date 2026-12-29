//! Storage changes of a process: the host views and mapping metadata of its
//! address space, the list of mapped pages with their references, and the
//! tracker's view of what is mapped.
//!
//! Every change does its fallible work first (references for split entries,
//! reserved metadata, tracker pages, the list of replaced ranges) and then
//! changes the views, invalidates translations, notifies tracking and edits
//! the page list, in that order. An error therefore leaves the process as it
//! was, except for a host failure while a view changes, which poisons the
//! address space. After views are mapped, tracking reprotection failure is
//! logged and mapping succeeds, matching host-mapped tracking's best effort.
//!
//! Replaced pages lose their references after view and tracking publication.
//! Access callbacks use the current VA through a retained memory owner, without
//! holding the mapping-data guard. Raw copies retain reservations and do not
//! borrow mapping metadata across synchronous tracking actions.

use crate::process::MemoryInner;
use crate::{MemoryPages, PageState, PreparationError, RetainedProcessMemory};
use jinnxd_memory::GuestAddressSpace;
use std::ops::Range;

pub(crate) struct StorageMapping {
    range: Range<u64>,
    pub(crate) pages: MemoryPages,
}

/// A page list change whose fallible part is done: the surviving parts of
/// split entries hold their own references.
struct StorageEdit {
    range: Range<u64>,
    head: Option<StorageMapping>,
    pages: Option<MemoryPages>,
    tail: Option<StorageMapping>,
}

impl MemoryInner {
    pub(crate) fn allocate_ipc_page(&self) -> Result<MemoryPages, PreparationError> {
        if let Some((pools, region)) = &self.pools {
            pools.allocate_ipc_page(*region, !self.aslr_enabled)
        } else {
            MemoryPages::new(0x1000)
        }
    }
    pub(crate) fn allocate_storage(
        &self,
        size: u64,
        state: PageState,
    ) -> Result<MemoryPages, PreparationError> {
        if let Some((pools, region)) = &self.pools {
            if state == PageState::ThreadLocal {
                pools.allocate_tls(size / 0x1000)
            } else {
                pools.allocate(*region, size / 0x1000)
            }
        } else {
            MemoryPages::new(size)
        }
    }
    /// Indices of the page list entries overlapping `range`.
    fn storage_overlapping(storage: &[StorageMapping], range: &Range<u64>) -> Range<usize> {
        let first = storage.partition_point(|entry| entry.range.end <= range.start);
        let count = storage[first..].partition_point(|entry| entry.range.start < range.end);
        first..first + count
    }
    /// Prepares replacing `range` in the page list. The caller reserves room
    /// for two more entries per edit.
    fn prepare_storage_edit(
        &self,
        range: Range<u64>,
        pages: Option<MemoryPages>,
    ) -> Result<StorageEdit, PreparationError> {
        let overlap = Self::storage_overlapping(&self.storage, &range);
        let mut edit = StorageEdit {
            range: range.clone(),
            head: None,
            pages,
            tail: None,
        };
        if let Some(old) = self.storage[overlap.clone()].first()
            && old.range.start < range.start
        {
            edit.head = Some(StorageMapping {
                range: old.range.start..range.start,
                pages: old.pages.slice(0, range.start - old.range.start)?,
            });
        }
        if let Some(old) = self.storage[overlap].last()
            && old.range.end > range.end
        {
            edit.tail = Some(StorageMapping {
                range: range.end..old.range.end,
                pages: old
                    .pages
                    .slice(range.end - old.range.start, old.range.end - range.end)?,
            });
        }
        Ok(edit)
    }
    /// Replaces the entries the edit covers, in place and without allocating.
    /// Dropping them releases their page references.
    fn apply_storage_edit(&mut self, edit: StorageEdit) {
        let StorageEdit {
            range,
            head,
            pages,
            tail,
        } = edit;
        let overlap = Self::storage_overlapping(&self.storage, &range);
        let added = pages.map(|pages| StorageMapping { range, pages });
        let mut position = overlap.start;
        let mut removed = overlap.end;
        for entry in [head, added, tail].into_iter().flatten() {
            if position < removed {
                self.storage[position] = entry;
            } else {
                self.storage.insert(position, entry);
                removed = position + 1;
            }
            position += 1;
        }
        self.storage.drain(position..removed);
    }
    /// The mapped parts of `range`, recorded before a change replaces them.
    fn mapped_parts(&self, range: Range<u64>) -> Result<Vec<Range<u64>>, PreparationError> {
        let mut parts = Vec::new();
        parts.try_reserve_exact(self.memory.mapped_ranges_in(range.clone()).count())?;
        parts.extend(self.memory.mapped_ranges_in(range));
        Ok(parts)
    }
    /// Publishes host-mapped presence independently of guest permission metadata.
    fn publish_mapping(&self, range: Range<u64>) {
        if let Err(error) = self
            .tracker
            .notify_map(range.start, range.end - range.start)
        {
            log::error!(
                "failed to reprotect mapped tracking range 0x{:016X}..0x{:016X}: {error}",
                range.start,
                range.end
            );
        }
    }
    pub(crate) fn resolve_pages_storage(
        &self,
        address: u64,
        size: u64,
    ) -> Result<MemoryPages, PreparationError> {
        Self::resolve_in(&self.memory, &self.storage, address, size)
    }
    /// Page-list lookup reads PTE geometry before checked CPU access.
    /// A zero PTE is an explicit descriptor, rather than a dereferenceable page.
    pub(crate) fn resolve_page_descriptors(
        &self,
        address: u64,
        size: u64,
    ) -> Result<MemoryPages, PreparationError> {
        let mut pages = MemoryPages::empty();
        if size == 0 {
            return Ok(pages);
        }
        let end = address
            .checked_add(size)
            .filter(|end| *end <= self.memory.size())
            .ok_or(crate::KernelError::InvalidMemoryRange)?;
        let start = address & !jinnxd_memory::PAGE_MASK;
        let count = (end - start).div_ceil(0x1000);
        pages.reserve_segments(
            usize::try_from(count).map_err(|_| PreparationError::SizeOverflow)?,
        )?;
        for position in (start..end).step_by(0x1000) {
            if self.memory.is_mapped(position) {
                pages.append(self.resolve_pages_storage(position, 0x1000)?)?;
            } else {
                pages.push_zero_pte();
            }
        }
        Ok(pages)
    }
    fn resolve_in(
        memory: &GuestAddressSpace,
        storage: &[StorageMapping],
        address: u64,
        size: u64,
    ) -> Result<MemoryPages, PreparationError> {
        // Validate host backing for the complete range before retaining physical descriptors.
        let fallback = MemoryPages::resolve(memory, address, size)?;
        if storage.is_empty() {
            return Ok(fallback);
        }
        let mut result = MemoryPages::empty();
        let end = address
            .checked_add(size)
            .ok_or(crate::KernelError::InvalidMemoryRange)?;
        let mut position = address;
        for mapping in &storage[Self::storage_overlapping(storage, &(address..end))] {
            if position < mapping.range.start {
                result.append(MemoryPages::resolve(
                    memory,
                    position,
                    mapping.range.start - position,
                )?)?;
                position = mapping.range.start;
            }
            let limit = mapping.range.end.min(end);
            result.append(
                mapping
                    .pages
                    .descriptor_slice(position - mapping.range.start, limit - position)?,
            )?;
            position = limit;
        }
        if position < end {
            result.append(MemoryPages::resolve(memory, position, end - position)?)?;
        }
        Ok(result)
    }
    pub(crate) fn map_pages_storage(
        &mut self,
        address: u64,
        pages: &MemoryPages,
    ) -> Result<(), PreparationError> {
        let mapped = pages.acquire_mapping()?;
        self.map_acquired_storage(address, pages, mapped)
    }
    /// A TLS page maps its single physical allocation without a KScopedPageList.
    pub(crate) fn map_tls_storage(
        &mut self,
        address: u64,
        pages: &MemoryPages,
    ) -> Result<(), PreparationError> {
        self.map_acquired_storage(address, pages, pages.clone())
    }
    fn map_acquired_storage(
        &mut self,
        address: u64,
        pages: &MemoryPages,
        mapped: MemoryPages,
    ) -> Result<(), PreparationError> {
        let end = address
            .checked_add(pages.size())
            .ok_or(crate::KernelError::InvalidMemoryRange)?;
        self.storage.try_reserve(2)?;
        let edit = self.prepare_storage_edit(address..end, Some(mapped))?;
        let replaced = self.mapped_parts(address..end)?;
        // Validates every run and reserves the views before changing any.
        let tracker = &self.tracker;
        let translations = &self.translations;
        self.memory
            .map_runs_after_prepare(pages.runs(address)?, || {
                for old in &replaced {
                    if let Some(translations) = translations {
                        translations.invalidate(old.start, old.end - old.start);
                    }
                    tracker.notify_unmap(old.start, old.end - old.start)?;
                }
                Ok(())
            })?;
        self.publish_mapping(address..end);
        self.apply_storage_edit(edit);
        Ok(())
    }
    /// Maps pieces at offsets of `address..address + size`, in increasing
    /// order, as one change; parts of the range between pieces keep their
    /// mappings. Returns the pages of the whole range afterwards.
    pub(crate) fn map_pieces_storage(
        &mut self,
        address: u64,
        size: u64,
        pieces: &[(u64, MemoryPages)],
    ) -> Result<MemoryPages, PreparationError> {
        let limit = address
            .checked_add(size)
            .ok_or(crate::KernelError::InvalidMemoryRange)?;
        let mut ranges = Vec::new();
        ranges.try_reserve_exact(pieces.len())?;
        let mut previous = address;
        for (offset, pages) in pieces {
            let start = address
                .checked_add(*offset)
                .filter(|start| *start >= previous)
                .ok_or(crate::KernelError::InvalidMemoryRange)?;
            let end = start
                .checked_add(pages.size())
                .filter(|end| *end <= limit)
                .ok_or(crate::KernelError::InvalidMemoryRange)?;
            ranges.push(start..end);
            previous = end;
        }
        self.storage.try_reserve(2 * pieces.len())?;
        let mut edits = Vec::new();
        edits.try_reserve_exact(pieces.len())?;
        let mut replaced = Vec::new();
        replaced.try_reserve_exact(pieces.len())?;
        // The pages of the whole range after the change: unchanged parts as
        // they resolve now, pieces as they will be mapped.
        let mut result = MemoryPages::empty();
        let mut position = address;
        let mut touched = 0;
        for ((_, pages), range) in pieces.iter().zip(&ranges) {
            // Each edit is prepared against the current list, so two pieces
            // must not split the same entry.
            let overlap = Self::storage_overlapping(&self.storage, range);
            if overlap.start < touched {
                return Err(crate::KernelError::InvalidMemoryRange.into());
            }
            touched = touched.max(overlap.end);
            let mapped = pages.acquire_mapping()?;
            if position < range.start {
                result.append(self.resolve_pages_storage(position, range.start - position)?)?;
            }
            result.append(mapped.descriptor_slice(0, mapped.size())?)?;
            position = range.end;
            edits.push(self.prepare_storage_edit(range.clone(), Some(mapped))?);
            replaced.push(self.mapped_parts(range.clone())?);
        }
        if position < limit {
            result.append(self.resolve_pages_storage(position, limit - position)?)?;
        }
        let mut runs = Vec::new();
        runs.try_reserve_exact(pieces.len())?;
        for ((_, pages), range) in pieces.iter().zip(&ranges) {
            runs.push(pages.runs(range.start)?);
        }
        let tracker = &self.tracker;
        let translations = &self.translations;
        self.memory
            .map_runs_after_prepare(runs.into_iter().flatten(), || {
                for old in replaced.iter().flatten() {
                    if let Some(translations) = translations {
                        translations.invalidate(old.start, old.end - old.start);
                    }
                    tracker.notify_unmap(old.start, old.end - old.start)?;
                }
                Ok(())
            })?;
        // Each piece notifies tracking for itself only, so mappings the range
        // keeps between pieces stay tracked as they are.
        for range in ranges {
            self.publish_mapping(range);
        }
        for edit in edits {
            self.apply_storage_edit(edit);
        }
        Ok(result)
    }
    pub(crate) fn unmap_storage(
        &mut self,
        address: u64,
        size: u64,
    ) -> Result<(), PreparationError> {
        let end = address
            .checked_add(size)
            .ok_or(crate::KernelError::InvalidMemoryRange)?;
        self.storage.try_reserve(2)?;
        let edit = self.prepare_storage_edit(address..end, None)?;
        self.invalidate_translations(address, size);
        self.tracker.notify_unmap(address, size)?;
        self.memory.unmap(address, size)?;
        self.apply_storage_edit(edit);
        Ok(())
    }
}
impl RetainedProcessMemory {
    pub fn allocate_ipc_page(&self) -> Result<MemoryPages, PreparationError> {
        self.lock().allocate_ipc_page()
    }
}
