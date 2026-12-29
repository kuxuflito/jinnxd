//! The import windows of pool storage. A window imports the process memory of up to
//! `WINDOW_BYTES` of address space that is mapped to one backing, its islands concatenated in
//! address order, and serves every pool whose ranges lie in it, so the buffers a submission lists
//! follow the storage the GPU touches, not the number of pools.
//!
//! Windows start at multiples of `STRIDE`, half their size, so every range of up to `STRIDE`
//! bytes lies inside the window of the slot it starts in. At its first use a window covers every
//! island of its `WINDOW_BYTES` of address space on the range's backing, up to the ranges one
//! import takes, so a pool carved later from heap the window already covers needs no import of
//! its own.
//! Holes between islands take no buffer space, so an address's place in the buffer depends on
//! the islands before it: each pool keeps its piece of every window it uses (`Piece`), and its
//! ranges resolve against that piece. A range that such a window does not hold, or storage that
//! one import cannot take, takes its pool's window that starts at a multiple of `STRIDE` from
//! the pool's start: every range of a pool of up to `WINDOW_BYTES` lies in one.
//!
//! An import pins the pages it covers. A window lives while a live pool overlaps it; a pool added
//! over pages a window maps elsewhere than the process does now retires that window, and a
//! window imported over every island of an older one retires the older one.
use super::{
    super::{memory::ADDRESS_SPACE_SIZE, unsupported::unsupported},
    DEVICE_ADDRESS_ALIGNMENT,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{GuestBacking, GuestPhysicalSegment};
use jinnxd_vulkan::{
    GUEST_IMPORT_MAX_BYTES, GuestMemoryImport, GuestMemoryPages,
    driver::{BufferIndex, DriverRange, DriverRecorder},
    gal::{OwnedBuffer, ThreadedRenderer},
};
use smallvec::SmallVec;
use std::ops::Range;

/// The maximum bytes of address space one import window spans.
pub(super) const WINDOW_BYTES: u64 = GUEST_IMPORT_MAX_BYTES;
/// The distance between the starts of windows: half a window, so that windows overlap and every
/// range of up to this many bytes lies inside one.
pub(super) const STRIDE: u64 = WINDOW_BYTES / 2;
/// The slots before a range's own that can hold a window over its start: a window spans at most
/// two strides, and a pool's window can start inside a slot.
const SLOTS_BEFORE: usize = 2;

/// Process memory as it is mapped: guest address and pages.
type Mapped = Vec<(u64, GuestPhysicalSegment)>;

/// One mapped segment of a window: its guest address, its pages, and where its first byte lies
/// in the window's buffer.
struct Imported {
    address: u64,
    segment: GuestPhysicalSegment,
    offset: u64,
}

/// A window's buffer over the islands it imported, between the process addresses `start..end`.
struct Window {
    start: u64,
    end: u64,
    buffer: OwnedBuffer,
    index: BufferIndex,
    device_address: u64,
    /// By address, next to each other in the buffer.
    segments: Vec<Imported>,
}

/// One run of process addresses that a window's buffer holds without a hole: `start..end`,
/// with `start` at `offset` in the buffer.
#[derive(Clone, Copy)]
pub(super) struct Piece {
    pub(super) index: BufferIndex,
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) offset: u64,
    device_address: u64,
}

impl Piece {
    /// The piece of buffer `index` at `device_address` that holds `span` from its first byte.
    pub(super) fn whole(index: BufferIndex, span: Range<u64>, device_address: u64) -> Self {
        Self {
            index,
            start: span.start,
            end: span.end,
            offset: 0,
            device_address,
        }
    }
    pub(super) fn holds(&self, range: &Range<u64>) -> bool {
        self.start <= range.start && range.end <= self.end
    }
    /// The buffer offset of `address`, which the piece holds.
    pub(super) fn offset_of(&self, address: u64) -> u64 {
        self.offset + (address - self.start)
    }
    /// The device address of a byte in the piece.
    pub(super) fn device_address_of(&self, address: u64) -> u64 {
        self.device_address + self.offset_of(address)
    }
    /// The part of the piece in `storage`, which overlaps it.
    pub(super) fn within(self, storage: &Range<u64>) -> Self {
        let start = self.start.max(storage.start);
        Self {
            offset: self.offset_of(start),
            start,
            end: self.end.min(storage.end),
            ..self
        }
    }
}

/// The pools' import windows.
#[derive(Default)]
pub(super) struct Windows {
    /// The windows by the slot of their start, `start / STRIDE`.
    slots: Vec<SmallVec<[Window; 1]>>,
    /// Windows retired by a remap or a newer window, released with the next pool release.
    retired: Vec<(OwnedBuffer, BufferIndex)>,
}

impl Windows {
    /// The piece of a window that holds `range`.
    pub(super) fn find(&self, range: &Range<u64>) -> Option<Piece> {
        let own = (range.start / STRIDE) as usize;
        self.slots
            .get(own.saturating_sub(SLOTS_BEFORE)..=own.min(self.slots.len().saturating_sub(1)))?
            .iter()
            .flatten()
            .find_map(|window| window.piece(range))
    }
    /// Imports the window for `range`, which no window holds, of the pool at `pool`; `entry`
    /// names the request in a fault. Returns the piece that holds the range and the extents of
    /// the windows the new one retired.
    #[cold]
    pub(super) fn import(
        &mut self,
        range: Range<u64>,
        pool: Range<u64>,
        entry: &'static str,
        memory: &RetainedProcessMemory,
        recorder: &mut DriverRecorder,
        renderer: &ThreadedRenderer,
    ) -> Result<(Piece, Vec<Range<u64>>), HostDriverError> {
        let import = renderer.device().capabilities().device_addresses.import()?;
        let (pages, segments) = import_plan(&range, &pool, entry, memory, import)?;
        let imported =
            renderer.import_guest_memory(pages, jinnxd_vulkan::GuestMemoryUse::Bindings)?;
        debug_assert_eq!(imported.device_address % DEVICE_ADDRESS_ALIGNMENT, 0);
        let index = recorder.add_buffer(*imported.buffer)?;
        let window = Window {
            start: segments.first().map_or(0, |imported| imported.address),
            end: segments.last().map_or(0, Imported::end),
            buffer: imported.buffer,
            index,
            device_address: imported.device_address,
            segments,
        };
        let piece = window
            .piece(&range)
            .ok_or_else(|| across_windows(entry, &range, &pool))?;
        let retired = self.retire_covered(&window);
        let slot = (window.start / STRIDE) as usize;
        if self.slots.len() <= slot {
            self.slots.resize_with(slot + 1, SmallVec::new);
        }
        self.slots[slot].push(window);
        Ok((piece, retired))
    }
    /// Retires the windows over `storage` that import pages the process no longer maps there,
    /// and returns their extents.
    pub(super) fn retire_remapped(
        &mut self,
        storage: Range<u64>,
        memory: &RetainedProcessMemory,
    ) -> Vec<Range<u64>> {
        let view = memory.device_view();
        let mut extents = Vec::new();
        for windows in slots_over(&mut self.slots, &storage) {
            take_where(
                windows,
                |window| {
                    let start = window.start.max(storage.start);
                    let end = window.end.min(storage.end);
                    start < end
                        && !window.maps_as(&view.resolve_mapped(start, end - start), start..end)
                },
                |window| {
                    extents.push(window.start..window.end);
                    self.retired.push((window.buffer, window.index));
                },
            );
        }
        extents
    }
    /// Retires the windows whose every imported page `newer` imports at the same address, and
    /// returns their extents.
    fn retire_covered(&mut self, newer: &Window) -> Vec<Range<u64>> {
        let mut extents = Vec::new();
        for windows in slots_over(&mut self.slots, &(newer.start..newer.end)) {
            take_where(
                windows,
                |window| {
                    window.segments.iter().all(|imported| {
                        same_placement(
                            imported.address..imported.end(),
                            |address| Some(imported.placed(address)),
                            |address| newer.placed_at(address),
                        )
                    })
                },
                |window| {
                    extents.push(window.start..window.end);
                    self.retired.push((window.buffer, window.index));
                },
            );
        }
        extents
    }
    /// Removes the windows over `storage` of a released pool that no live pool overlaps, and
    /// those retired, and returns their buffers.
    pub(super) fn release(
        &mut self,
        storage: Range<u64>,
        overlaps_live_pool: impl Fn(&Range<u64>) -> bool,
        mut retire_source: impl FnMut(BufferIndex, &mut DriverRecorder),
        recorder: &mut DriverRecorder,
    ) -> Vec<OwnedBuffer> {
        let mut released: Vec<(OwnedBuffer, BufferIndex)> = std::mem::take(&mut self.retired);
        for windows in slots_over(&mut self.slots, &storage) {
            take_where(
                windows,
                |window| {
                    let covered = window.start..window.end;
                    covered.start < storage.end
                        && storage.start < covered.end
                        && !overlaps_live_pool(&covered)
                },
                |window| released.push((window.buffer, window.index)),
            );
        }
        released
            .into_iter()
            .map(|(buffer, index)| {
                retire_source(index, recorder);
                recorder.release_buffer(index);
                buffer
            })
            .collect()
    }
}

impl Window {
    /// The run of the window's buffer without a hole that holds `range`.
    fn piece(&self, range: &Range<u64>) -> Option<Piece> {
        let (start, end, offset) = run_holding(&self.segments, range)?;
        Some(Piece {
            index: self.index,
            start,
            end,
            offset,
            device_address: self.device_address,
        })
    }
    /// Whether `current`, the mapping of `range` now, places every page the window imported
    /// there where the window imported it.
    fn maps_as(&self, current: &[(u64, GuestPhysicalSegment)], range: Range<u64>) -> bool {
        let first = self
            .segments
            .partition_point(|imported| imported.end() <= range.start);
        self.segments[first..]
            .iter()
            .take_while(|imported| imported.address < range.end)
            .all(|imported| {
                same_placement(
                    imported.address.max(range.start)..imported.end().min(range.end),
                    |address| Some(imported.placed(address)),
                    |address| placed_at(current, address),
                )
            })
    }
    /// Where the window's buffer imports the pages of `address`; none when it does not.
    fn placed_at(&self, address: u64) -> Option<Placed<'_>> {
        let at = self
            .segments
            .partition_point(|imported| imported.address <= address);
        let imported = self.segments.get(at.checked_sub(1)?)?;
        (address < imported.end()).then(|| imported.placed(address))
    }
}

impl Imported {
    fn end(&self) -> u64 {
        self.address + self.segment.size()
    }
    /// Where the segment places `address`, which it holds.
    fn placed(&self, address: u64) -> Placed<'_> {
        Placed {
            backing: self.segment.backing(),
            offset: self.segment.offset() + (address - self.address),
            end: self.end(),
        }
    }
}

/// Where a mapping places one guest address: its backing, the offset there, and the end of the
/// segment that holds it.
struct Placed<'a> {
    backing: &'a GuestBacking,
    offset: u64,
    end: u64,
}

/// Whether `expected` places every address of `range`, and `actual` places each the same.
fn same_placement<'a, 'b>(
    range: Range<u64>,
    expected: impl Fn(u64) -> Option<Placed<'a>>,
    actual: impl Fn(u64) -> Option<Placed<'b>>,
) -> bool {
    let mut address = range.start;
    while address < range.end {
        let (Some(expected), Some(actual)) = (expected(address), actual(address)) else {
            return false;
        };
        if !expected.backing.shares_storage_with(actual.backing) || expected.offset != actual.offset
        {
            return false;
        }
        address = expected.end.min(actual.end);
    }
    true
}

/// Removes the windows of `windows` that `selected` picks and passes each to `take`, last
/// first, keeping the order of the rest.
fn take_where(
    windows: &mut SmallVec<[Window; 1]>,
    mut selected: impl FnMut(&Window) -> bool,
    mut take: impl FnMut(Window),
) {
    for index in (0..windows.len()).rev() {
        if selected(&windows[index]) {
            take(windows.remove(index));
        }
    }
}

/// The slots whose windows can overlap `storage`.
fn slots_over<'a>(
    slots: &'a mut [SmallVec<[Window; 1]>],
    storage: &Range<u64>,
) -> impl Iterator<Item = &'a mut SmallVec<[Window; 1]>> {
    let first = ((storage.start / STRIDE) as usize).saturating_sub(SLOTS_BEFORE);
    let last = (storage.end.saturating_sub(1) / STRIDE) as usize;
    slots.iter_mut().take(last + 1).skip(first)
}

/// Where `segments` place `address`; none when no segment holds it.
fn placed_at(segments: &[(u64, GuestPhysicalSegment)], address: u64) -> Option<Placed<'_>> {
    let at = segments.partition_point(|(start, _)| *start <= address);
    let (start, segment) = segments.get(at.checked_sub(1)?)?;
    let end = start + segment.size();
    (address < end).then(|| Placed {
        backing: segment.backing(),
        offset: segment.offset() + (address - start),
        end,
    })
}

/// The run of `segments` next to each other in process memory that holds `range`: its start,
/// end, and the buffer offset of its start.
fn run_holding(segments: &[Imported], range: &Range<u64>) -> Option<(u64, u64, u64)> {
    let at = segments.partition_point(|imported| imported.address <= range.start);
    let first = at.checked_sub(1)?;
    if range.start >= segments[first].end() {
        return None;
    }
    let joins = |left: &Imported, right: &Imported| left.end() == right.address;
    let mut low = first;
    while low > 0 && joins(&segments[low - 1], &segments[low]) {
        low -= 1;
    }
    let mut high = first;
    while high + 1 < segments.len() && joins(&segments[high], &segments[high + 1]) {
        high += 1;
    }
    let end = segments[high].end();
    (range.end <= end).then(|| (segments[low].address, end, segments[low].offset))
}

/// The islands of `mapped` on the backing of the segment that holds `range`'s start, in address
/// order, up to `max_ranges` import ranges: from the first island, or from the one holding the
/// range when the earlier ones leave no room for it. None when they do not hold the range.
fn islands(mapped: &Mapped, range: &Range<u64>, max_ranges: usize) -> Option<Vec<Imported>> {
    let holder = mapped.iter().position(|(start, segment)| {
        *start <= range.start && range.start < start + segment.size()
    })?;
    let backing = mapped[holder].1.backing();
    let on_backing = |(_, segment): &&(u64, GuestPhysicalSegment)| {
        segment.backing().shares_storage_with(backing)
    };
    let from_first = take_ranges(mapped.iter().filter(on_backing), max_ranges);
    if run_holding(&from_first, range).is_some() {
        return Some(from_first);
    }
    let from_holder = take_ranges(mapped[holder..].iter().filter(on_backing), max_ranges);
    run_holding(&from_holder, range).map(|_| from_holder)
}

/// The segments of `mapped` in order, concatenated, while their pages fit in `max_ranges`
/// import ranges.
fn take_ranges<'a>(
    mapped: impl Iterator<Item = &'a (u64, GuestPhysicalSegment)>,
    max_ranges: usize,
) -> Vec<Imported> {
    let mut segments: Vec<Imported> = Vec::new();
    let mut ranges = 0;
    for (address, segment) in mapped {
        let joins_pages = segments
            .last()
            .is_some_and(|last| last.segment.offset() + last.segment.size() == segment.offset());
        if !joins_pages {
            if ranges == max_ranges {
                break;
            }
            ranges += 1;
        }
        let offset = segments
            .last()
            .map_or(0, |last| last.offset + last.segment.size());
        segments.push(Imported {
            address: *address,
            segment: segment.clone(),
            offset,
        });
    }
    segments
}

/// The window of the pool at `pool` that holds `range`: from the multiple of `STRIDE` from the
/// pool's start below the range, to a window's size later or the pool's end.
fn pool_window(
    range: &Range<u64>,
    pool: &Range<u64>,
    entry: &'static str,
    memory: &RetainedProcessMemory,
    max_ranges: usize,
) -> Result<Vec<Imported>, HostDriverError> {
    let start = pool.start + (range.start - pool.start) / STRIDE * STRIDE;
    let end = (start + WINDOW_BYTES).min(pool.end);
    if range.end > end {
        return Err(across_windows(entry, range, pool));
    }
    let mut address = start;
    let mapped: Mapped = memory
        .device_view()
        .resolve_physical(start, end - start)?
        .into_iter()
        .map(|segment| {
            let at = address;
            address += segment.size();
            (at, segment)
        })
        .collect();
    if let Some(segments) = islands(&mapped, range, max_ranges) {
        return Ok(segments);
    }
    // The import reports why the window cannot hold the range.
    Ok(mapped
        .into_iter()
        .map(|(address, segment)| Imported {
            address,
            offset: address - start,
            segment,
        })
        .collect())
}

/// Whether the range fits in one import given its physical placement and the device's import;
/// `entry` names the request.
pub(super) fn can_import(
    range: &Range<u64>,
    pool: &Range<u64>,
    entry: &'static str,
    memory: &RetainedProcessMemory,
    import: GuestMemoryImport,
) -> bool {
    import_plan(range, pool, entry, memory, import).is_ok()
}

/// The pages and address layout of the window that will be imported.
fn import_plan(
    range: &Range<u64>,
    pool: &Range<u64>,
    entry: &'static str,
    memory: &RetainedProcessMemory,
    import: GuestMemoryImport,
) -> Result<(GuestMemoryPages, Vec<Imported>), HostDriverError> {
    let span = (range.start / STRIDE) * STRIDE;
    let span = span..(span + WINDOW_BYTES).min(ADDRESS_SPACE_SIZE);
    let mapped = memory
        .device_view()
        .resolve_mapped(span.start, span.end - span.start);
    // The address window is the first choice; storage that one import cannot cover takes
    // the pool's window, which fails as the range does.
    let address_window = islands(&mapped, range, import.max_ranges())
        .and_then(|segments| Some((import_pages(&segments, import).ok()?, segments)));
    match address_window {
        Some(window) => Ok(window),
        None => {
            let segments = pool_window(range, pool, entry, memory, import.max_ranges())?;
            Ok((import_pages(&segments, import)?, segments))
        }
    }
}

/// Imports a sparse source with its first storage byte at native offset zero. Broad windows
/// may start earlier or concatenate islands that shift a mapped unit off sparse alignment.
pub(super) fn import_alias_source(
    span: Range<u64>,
    memory: &RetainedProcessMemory,
    recorder: &mut DriverRecorder,
    context: &mut HostDriverContext<'_>,
) -> Result<Option<(OwnedBuffer, DriverRange)>, HostDriverError> {
    let import = context
        .gal()
        .device()
        .capabilities()
        .device_addresses
        .import()?;
    let size = span.end - span.start;
    let mapped = memory.device_view().resolve_mapped(span.start, size);
    let Some(segments) = islands(&mapped, &span, import.max_ranges()) else {
        return Ok(None);
    };
    let Ok(pages) = import_pages(&segments, import) else {
        return Ok(None);
    };
    let imported = context
        .gal()
        .import_guest_memory(pages, jinnxd_vulkan::GuestMemoryUse::Bindings)?;
    let buffer = recorder.add_buffer(*imported.buffer)?;
    Ok(Some((
        imported.buffer,
        DriverRange {
            buffer,
            offset: 0,
            size,
        },
    )))
}

/// The pages of `segments`, concatenated in order, for one import; an error when one import
/// cannot cover them.
fn import_pages(
    segments: &[Imported],
    import: GuestMemoryImport,
) -> Result<GuestMemoryPages, HostDriverError> {
    let backing = segments
        .first()
        .ok_or_else(|| unsupported("nvnMemoryPoolInitialize", "an empty memory pool"))?
        .segment
        .backing()
        .clone();
    let mut ranges: Vec<Range<u64>> = Vec::with_capacity(segments.len());
    for imported in segments {
        let segment = &imported.segment;
        if !segment.backing().shares_storage_with(&backing) {
            return Err(unsupported(
                "nvnMemoryPoolInitialize",
                "a memory pool over several guest memory backings",
            ));
        }
        let range = segment.offset()..segment.offset() + segment.size();
        match ranges.last_mut() {
            Some(last) if last.end == range.start => last.end = range.end,
            _ => ranges.push(range),
        }
    }
    Ok(GuestMemoryPages::new(&backing, ranges, import)?)
}

/// The fault of a range of more than `STRIDE` bytes across its pool window's end: no window holds
/// it without a copy.
#[cold]
fn across_windows(entry: &'static str, range: &Range<u64>, pool: &Range<u64>) -> HostDriverError {
    unsupported(
        entry,
        format!(
            "a buffer range of more than {} MiB across a {} MiB import window: pool of \
             {:#x} bytes, range {:#x}+{:#x}",
            STRIDE >> 20,
            WINDOW_BYTES >> 20,
            pool.end - pool.start,
            range.start - pool.start,
            range.end - range.start
        ),
    )
}
