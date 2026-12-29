//! The imports of process memory that the address segments' units and the pools' import windows
//! show. An import spans up to one cell, `CELL_BYTES` of process addresses on a unit grid, and
//! lays them out at their own offsets from its start: the pages the process maps there, and
//! zero pages where it maps none. Every unit and window over a cell takes the one import there,
//! so the imports follow the cells of process memory the pools use, not the pools.
//!
//! Units bind an import at their offset in it, which must be a whole number of units: a unit
//! whose process address lies off the unit grid, a virtual unit mapped onto a physical pool off
//! the grid, takes the import on its own grid. Windows take the imports on the zero grid.
//!
//! An import lives while a live pool overlaps it or a unit shows it. A pool added over pages
//! that an import maps elsewhere than the process does now takes the import off the list; its
//! units keep it until they show other memory.
use super::super::windows::Piece;
use crate::memory::ADDRESS_SPACE_SIZE;
use jinnxd_gpu::HostDriverError;
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{GuestBacking, GuestPhysicalSegment, PAGE_SIZE};
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;
use jinnxd_vulkan::{
    GUEST_IMPORT_MAX_BYTES, GUEST_IMPORT_MAX_RANGES, GuestMemoryImport, GuestMemoryPages,
    GuestMemoryUse,
    driver::{BufferIndex, DriverRecorder},
    gal::{OwnedBuffer, ThreadedRenderer},
};
use std::{collections::BTreeMap, ops::Range};

/// The process addresses one import spans at most, and the GPU addresses whose unbound units a
/// buffer use binds together.
pub(super) const CELL_BYTES: u64 = GUEST_IMPORT_MAX_BYTES;

/// The imports of process memory, each in a slot that units name.
pub(in crate::pools) struct GuestImports {
    import: GuestMemoryImport,
    slots: Vec<Option<CellImport>>,
    free: Vec<usize>,
    /// The imports new users take, by unit grid (the process address of their start modulo a
    /// unit) and start.
    listed: BTreeMap<(u64, u64), usize>,
    /// The pages that show the process addresses an import spans but the process does not map.
    zero: GuestBacking,
}

struct CellImport {
    span: Range<u64>,
    buffer: OwnedBuffer,
    index: BufferIndex,
    device_address: u64,
    /// The bound units that show the import.
    units: u32,
    listed: bool,
    pages: Pages,
}

/// Process pages as import ranges, back to back.
struct Pages {
    backings: Vec<GuestBacking>,
    ranges: Vec<(usize, Range<u64>)>,
}

impl GuestImports {
    pub(in crate::pools) fn new(import: GuestMemoryImport) -> Result<Self, HostDriverError> {
        Ok(Self {
            import,
            slots: Vec::new(),
            free: Vec::new(),
            listed: BTreeMap::new(),
            zero: GuestBacking::new(CELL_BYTES as usize)?,
        })
    }

    /// The slot of the import that shows the unit at process address `unit`, imported at its
    /// first use, and the unit's offset in it.
    pub(in crate::pools) fn unit(
        &mut self,
        unit: u64,
        memory: &RetainedProcessMemory,
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<(usize, u64), HostDriverError> {
        let held = unit..unit + SEGMENT_UNIT_BYTES;
        let grid = unit % SEGMENT_UNIT_BYTES;
        let slot = match self.listed_holding(grid, &held) {
            Some(slot) => slot,
            None => self.create(grid, unit, memory, renderer, recorder)?,
        };
        let start = self.import(slot).span.start;
        Ok((slot, unit - start))
    }

    /// The piece of the import on the zero grid that holds `range` of pool storage, imported at
    /// its first use; none when the range ends past that import.
    pub(in crate::pools) fn piece(
        &mut self,
        range: &Range<u64>,
        memory: &RetainedProcessMemory,
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<Piece>, HostDriverError> {
        let slot = match self.listed_holding(0, &(range.start..range.start + 1)) {
            Some(slot) => slot,
            None => self.create(0, range.start, memory, renderer, recorder)?,
        };
        let import = self.import(slot);
        Ok((range.end <= import.span.end)
            .then(|| Piece::whole(import.index, import.span.clone(), import.device_address)))
    }

    /// The buffer over the import in `slot`.
    pub(in crate::pools) fn buffer(&self, slot: usize) -> BufferIndex {
        self.import(slot).index
    }

    /// A unit shows the import in `slot`.
    pub(in crate::pools) fn hold(&mut self, slot: usize) {
        self.import_mut(slot).units += 1;
    }

    /// A unit no longer shows the import in `slot`.
    pub(in crate::pools) fn unit_left(&mut self, slot: usize) {
        self.import_mut(slot).units -= 1;
    }

    /// Takes the imports that hold other pages under `storage`, a pool's that was added, than
    /// the process maps there now off the list, and returns their slots and spans. Pages outside
    /// the pool are not compared: no access within the pools reaches them, and the pages of the
    /// live pools under an import do not change while they live.
    pub(in crate::pools) fn retire_remapped(
        &mut self,
        storage: &Range<u64>,
        memory: &RetainedProcessMemory,
    ) -> Vec<(usize, Range<u64>)> {
        let view = memory.device_view();
        let remapped: Vec<((u64, u64), usize)> = self
            .listed
            .iter()
            .filter(|&(_, &slot)| {
                let import = self.import(slot);
                let start = import.span.start.max(storage.start);
                let end = import.span.end.min(storage.end);
                start < end && !import.shows(start..end, &view.resolve_mapped(start, end - start))
            })
            .map(|(&key, &slot)| (key, slot))
            .collect();
        remapped
            .into_iter()
            .map(|(key, slot)| {
                self.listed.remove(&key);
                let import = self.import_mut(slot);
                import.listed = false;
                (slot, import.span.clone())
            })
            .collect()
    }

    /// Removes the imports that no unit shows and that are off the list or no live pool
    /// overlaps (`overlaps_live_pool`), and returns their buffers.
    pub(in crate::pools) fn release_unused(
        &mut self,
        overlaps_live_pool: impl Fn(&Range<u64>) -> bool,
    ) -> Vec<(OwnedBuffer, BufferIndex)> {
        let mut released = Vec::new();
        for at in 0..self.slots.len() {
            let Some(import) = &self.slots[at] else {
                continue;
            };
            if import.units != 0 || (import.listed && overlaps_live_pool(&import.span)) {
                continue;
            }
            let import = self.slots[at].take().expect("a live slot");
            if import.listed {
                self.listed
                    .remove(&(import.span.start % SEGMENT_UNIT_BYTES, import.span.start));
            }
            self.free.push(at);
            released.push((import.buffer, import.index));
        }
        released
    }

    fn import(&self, slot: usize) -> &CellImport {
        self.slots[slot].as_ref().expect("a named import is live")
    }

    fn import_mut(&mut self, slot: usize) -> &mut CellImport {
        self.slots[slot].as_mut().expect("a named import is live")
    }

    /// The listed import on unit grid `grid` that holds `range`.
    fn listed_holding(&self, grid: u64, range: &Range<u64>) -> Option<usize> {
        let (_, &slot) = self.listed.range(..=(grid, range.start)).next_back()?;
        let span = &self.import(slot).span;
        (span.start % SEGMENT_UNIT_BYTES == grid
            && span.start <= range.start
            && range.end <= span.end)
            .then_some(slot)
    }

    /// Imports the cell on unit grid `grid` around `address`, between the listed imports beside
    /// it and without the units at its ends the process maps no page of, within what one
    /// import takes, and lists it.
    #[cold]
    fn create(
        &mut self,
        grid: u64,
        address: u64,
        memory: &RetainedProcessMemory,
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<usize, HostDriverError> {
        let unit = address - (address - grid) % SEGMENT_UNIT_BYTES;
        let cell = grid + (address - grid) / CELL_BYTES * CELL_BYTES;
        let previous_end = self
            .listed
            .range((grid, 0)..(grid, address))
            .next_back()
            .map_or(cell, |(_, &slot)| self.import(slot).span.end);
        let next = self
            .listed
            .range((grid, address)..(grid + 1, 0))
            .next()
            .map_or(u64::MAX, |(&(_, start), _)| start);
        let span = cell.max(previous_end)..(cell + CELL_BYTES).min(next).min(ADDRESS_SPACE_SIZE);
        let mapped = memory
            .device_view()
            .resolve_mapped(span.start, span.end - span.start);
        let span = self.trimmed(span, unit, &mapped);
        let (span, pages) = self.fitted(span, unit, &mapped);
        let guest = GuestMemoryPages::of_backings(
            pages.backings.clone(),
            pages.ranges.clone(),
            self.import,
        )?;
        let imported = renderer.import_guest_memory(guest, GuestMemoryUse::Bindings)?;
        let index = recorder.add_buffer(*imported.buffer)?;
        let import = CellImport {
            span: span.clone(),
            buffer: imported.buffer,
            index,
            device_address: imported.device_address,
            units: 0,
            listed: true,
            pages,
        };
        let slot = match self.free.pop() {
            Some(at) => {
                self.slots[at] = Some(import);
                at
            }
            None => {
                self.slots.push(Some(import));
                self.slots.len() - 1
            }
        };
        self.listed.insert((grid, span.start), slot);
        Ok(slot)
    }

    /// `span` without the units at its ends that hold no page of `mapped`, keeping `unit`.
    fn trimmed(
        &self,
        span: Range<u64>,
        unit: u64,
        mapped: &[(u64, GuestPhysicalSegment)],
    ) -> Range<u64> {
        let grid = span.start % SEGMENT_UNIT_BYTES;
        let down = |address: u64| address - (address - grid) % SEGMENT_UNIT_BYTES;
        let first = mapped
            .first()
            .map_or(unit, |(start, _)| down((*start).max(span.start)));
        let last = mapped
            .last()
            .map_or(unit + SEGMENT_UNIT_BYTES, |(start, segment)| {
                down((start + segment.size()).min(span.end) - 1) + SEGMENT_UNIT_BYTES
            });
        first.min(unit)..last.max(unit + SEGMENT_UNIT_BYTES)
    }

    /// The units of `span` around `unit` whose pages one import takes, and their pages: from the
    /// span's start, or from the first unit after it that keeps `unit` in one import.
    fn fitted(
        &self,
        span: Range<u64>,
        unit: u64,
        mapped: &[(u64, GuestPhysicalSegment)],
    ) -> (Range<u64>, Pages) {
        let mut start = span.start;
        let mut pages = Pages::new();
        let mut list = PageList::new(mapped, &self.zero);
        let mut address = span.start;
        while address < span.end {
            let (backings, ranges) = (pages.backings.len(), pages.ranges.len());
            let last = pages.ranges.last().cloned();
            list.push_unit(address, &mut pages);
            if pages.ranges.len() <= GUEST_IMPORT_MAX_RANGES {
                address += SEGMENT_UNIT_BYTES;
                continue;
            }
            if address > unit {
                pages.backings.truncate(backings);
                pages.ranges.truncate(ranges);
                if let (Some(last), Some(kept)) = (last, pages.ranges.last_mut()) {
                    *kept = last;
                }
                return (start..address, pages);
            }
            // The import starts at this unit once the earlier units fill one.
            start = address;
            pages = Pages::new();
            list.push_unit(address, &mut pages);
            address += SEGMENT_UNIT_BYTES;
        }
        (start..span.end, pages)
    }
}

impl CellImport {
    /// Whether the import holds the pages `mapped`, the process mapping of `range` within its
    /// span, at their addresses: every page of the range mapped and held as mapped.
    fn shows(&self, range: Range<u64>, mapped: &[(u64, GuestPhysicalSegment)]) -> bool {
        let mut held = self
            .pages
            .ranges
            .iter()
            .scan(0, |offset, (backing, pages)| {
                let start = *offset;
                *offset += pages.end - pages.start;
                Some((start, *backing, pages.clone()))
            });
        let mut current = held.next();
        let mut at = 0;
        for address in range.step_by(PAGE_SIZE as usize) {
            let offset = address - self.span.start;
            while current
                .as_ref()
                .is_some_and(|(start, _, pages)| start + (pages.end - pages.start) <= offset)
            {
                current = held.next();
            }
            while mapped
                .get(at)
                .is_some_and(|(start, segment)| start + segment.size() <= address)
            {
                at += 1;
            }
            let Some((start, backing, pages)) = &current else {
                return false;
            };
            let Some((mapped_start, segment)) =
                mapped.get(at).filter(|(start, _)| *start <= address)
            else {
                return false;
            };
            let held_page = pages.start + (offset - start);
            let mapped_page = segment.offset() + (address - mapped_start);
            if held_page != mapped_page
                || !self.pages.backings[*backing].shares_storage_with(segment.backing())
            {
                return false;
            }
        }
        true
    }
}

impl Pages {
    fn new() -> Self {
        Self {
            backings: Vec::new(),
            ranges: Vec::new(),
        }
    }

    /// Appends the page at `offset` of `backing`, joined to the last range where it continues it.
    fn push(&mut self, backing: &GuestBacking, offset: u64) {
        let index = match self
            .backings
            .iter()
            .position(|known| known.shares_storage_with(backing))
        {
            Some(index) => index,
            None => {
                self.backings.push(backing.clone());
                self.backings.len() - 1
            }
        };
        match self.ranges.last_mut() {
            Some((last, range)) if *last == index && range.end == offset => range.end += PAGE_SIZE,
            _ => self.ranges.push((index, offset..offset + PAGE_SIZE)),
        }
    }
}

/// A walk over process pages in increasing address order: the pages of `mapped`, and where it
/// maps none the zero page at the address's offset in its cell.
struct PageList<'a> {
    mapped: &'a [(u64, GuestPhysicalSegment)],
    zero: &'a GuestBacking,
    at: usize,
}

impl<'a> PageList<'a> {
    fn new(mapped: &'a [(u64, GuestPhysicalSegment)], zero: &'a GuestBacking) -> Self {
        Self {
            mapped,
            zero,
            at: 0,
        }
    }

    /// Appends the pages of the unit at `unit` to `pages`.
    fn push_unit(&mut self, unit: u64, pages: &mut Pages) {
        for address in (unit..unit + SEGMENT_UNIT_BYTES).step_by(PAGE_SIZE as usize) {
            while self
                .mapped
                .get(self.at)
                .is_some_and(|(start, segment)| start + segment.size() <= address)
            {
                self.at += 1;
            }
            match self
                .mapped
                .get(self.at)
                .filter(|(start, _)| *start <= address)
            {
                Some((start, segment)) => {
                    pages.push(segment.backing(), segment.offset() + (address - start));
                }
                None => pages.push(self.zero, address % CELL_BYTES),
            }
        }
    }
}
