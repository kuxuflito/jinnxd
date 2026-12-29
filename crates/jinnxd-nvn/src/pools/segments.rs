//! The GPU address space as address segments, which shader address accesses reach through the
//! device's own translation. The 40-bit space is cut every `SEGMENT_STRIDE` bytes; segment `i`
//! is a sparse buffer whose units the executor binds, in command order, to the memory its pool's
//! backend holds at those GPU addresses: a GPU-visible pool's storage at its own address, a
//! virtual pool's mapped units at theirs. Where the device imports guest pages, a unit shows a
//! resident chunk's memory where the chunk holds it alone, and otherwise the import of the
//! process memory around it (`imports`), so the pages of a unit that no live pool holds show the
//! process memory there, which no access within the pools reaches; a store there writes guest
//! memory, even pages read-only to the guest CPU, and memory outside the guest backings stays
//! unreachable. Where units bind device memory only, each unit a live pool holds bytes of shows
//! its home (`homes`), and the pools' chunks are views of the segments. The bytes of a segment
//! past its stride, its tail, show the start of the next stride as far as ranges cross into it.
//! The segment table gives each access its segment's device address and written-page bitmap; an
//! entry without a segment names the empty segment, which has nothing bound.
mod attention;
mod binds;
mod homes;
mod imports;

pub(crate) use attention::AttentionStamp;

pub(super) use binds::PoolView;

use super::{BackingAddress, unsupported, virtual_pools};
use jinnxd_gpu::HostDriverError;
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::PAGE_SIZE;
use jinnxd_shader::device_address::{
    SEGMENT_BYTES, SEGMENT_ENTRIES, SEGMENT_ENTRY_BYTES, SEGMENT_STRIDE, SEGMENT_STRIDE_BITS,
    SEGMENT_SUMMARY_BYTES, SEGMENT_TABLE_BYTES, SEGMENT_UNIT_BYTES, SEGMENT_WRITTEN_ADDRESS_OFFSET,
    SEGMENT_WRITTEN_BYTES, set_bits,
};
use jinnxd_vulkan::{
    GuestMemoryImport,
    driver::{
        AddressSegment, BindOrder, BufferIndex, DriverPoolBuffer, DriverRange, DriverRecorder,
        SegmentShows, UnitBind, UnitMemory,
    },
    gal::{BufferAccess, MappedBuffer, OwnedBuffer, ThreadedRenderer},
};
use std::{collections::BTreeMap, ops::Range};

/// The most bytes of a segment past its stride, which show the first units of the next stride.
const TAIL_MAX_BYTES: u64 = SEGMENT_BYTES - SEGMENT_STRIDE;

/// A run of units at consecutive GPU addresses that shows the process pages from `process`;
/// `pool` names the source pool of a virtual run.
pub(super) struct UnitRun {
    pub(super) gpu: Range<u64>,
    pub(super) process: u64,
    pub(super) pool: Option<u32>,
}

/// What a bound unit shows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shown {
    /// The import in a slot of [`imports::GuestImports`], from an offset in it.
    Import(usize, u64),
    /// The memory of a resident chunk's buffer, from an offset in it.
    Chunk(BufferIndex, u64),
}

/// A host-mapped bitmap that shaders mark, held in the driver's table.
struct Marks(MappedBuffer);

impl Marks {
    fn new(
        size: u64,
        recorder: &mut DriverRecorder,
        renderer: &ThreadedRenderer,
    ) -> Result<Self, HostDriverError> {
        let buffer = renderer.create_mapped_buffer(size as i32)?;
        recorder.add_buffer(*buffer.buffer)?;
        Ok(Self(buffer))
    }

    fn address(&self) -> u64 {
        self.0.device_address
    }

    /// Hands the index of each bit set in the bitmap's first `size` bytes to `visit`, in
    /// ascending order, and clears the bits.
    fn take(&mut self, size: u64, visit: impl FnMut(usize)) -> Result<(), HostDriverError> {
        // SAFETY: The owner takes the marks once the last store's completion retired, and only
        // the owner reads them.
        unsafe { self.0.take_bits(0, size, visit)? };
        Ok(())
    }
}

struct Segment {
    segment: AddressSegment,
    written: Marks,
    /// The bytes past the stride, whole units, that show the start of the next stride. They grow
    /// to the end of the ranges that cross into it (`bind_tail`) and never shrink, as a range
    /// placed over them stands until its units' attention is set.
    tail: u64,
}

/// A segment's written-page bitmap set aside by a remap while stores in flight can mark it,
/// and the virtual mappings of the segment it was marked under.
struct ReplacedMarks {
    index: usize,
    written: Marks,
    mappings: Vec<(u64, BackingAddress)>,
}

/// The binds of one change to the address space, sent as one sparse bind batch.
pub(super) struct Rebind {
    /// The units' binds in command order, by GPU address.
    binds: Vec<(u64, Option<UnitMemory>)>,
    /// Whether a bind changes or removes what a bound unit shows, which work recorded before
    /// the batch may still read.
    replaces: bool,
    /// Whether replacing binds follow the work recorded before them, as a change of the memory
    /// that shows a unit's bytes does; a remap does not, as work the game submitted before it
    /// may see either mapping.
    follows_work: bool,
}

/// Replacing binds that follow the work recorded before them, held until the command or
/// resource work that queued them ends, with the buffers whose memory units showed that leave
/// once they are sent.
#[derive(Default)]
struct Deferred {
    binds: Vec<(u64, Option<UnitMemory>)>,
    buffers: Vec<BufferIndex>,
}

impl Rebind {
    pub(super) fn new() -> Self {
        Self {
            binds: Vec::new(),
            replaces: false,
            follows_work: true,
        }
    }
}

/// The segments, the segment table and the units bound in them.
pub(super) struct AddressSpace {
    renderer: ThreadedRenderer,
    _table: OwnedBuffer,
    table_address: u64,
    table_range: DriverRange,
    summary: Marks,
    /// The written-page bitmap of the entries without a segment, whose marks are not read.
    _unread: Marks,
    segments: Box<[Option<Segment>]>,
    /// The bound units by GPU address and what each shows.
    units: BTreeMap<u64, Shown>,
    /// The imports units show where the device imports guest pages.
    imports: Option<imports::GuestImports>,
    /// The units' homes where units bind device memory only.
    homes: Option<homes::UnitHomes>,
    /// The completion and the driver epoch of the last command whose program stores through
    /// addresses, until its marks are taken.
    last_store: Option<(u64, u64)>,
    replaced: Vec<ReplacedMarks>,
    spare: Vec<Marks>,
    /// Every GPU-visible pool and every mapping of an addressed virtual pool is bound, as the
    /// first program that accesses addresses needs. Before it, and in the other virtual pools,
    /// units bind at their first buffer use. Units with homes bind when their pools are added.
    everything_bound: bool,
    attention: attention::Attention,
    deferred: Deferred,
}

impl AddressSpace {
    /// The address space with nothing bound, whose units show imports of `import` or, without
    /// one, homes of device memory.
    pub(super) fn new(
        recorder: &mut DriverRecorder,
        renderer: ThreadedRenderer,
        import: Option<GuestMemoryImport>,
    ) -> Result<Self, HostDriverError> {
        let table = renderer
            .create_owned_buffer(SEGMENT_TABLE_BYTES as i32, BufferAccess::DEVICE_MEMORY)?;
        let table_address = renderer.buffer_device_address(&table)?;
        let table_range = DriverRange {
            buffer: recorder.add_buffer(*table)?,
            offset: 0,
            size: SEGMENT_TABLE_BYTES,
        };
        // Entries without a segment name one with nothing bound.
        let empty = recorder.address_segment(SegmentShows::PhysicalPools)?;
        let unread = Marks::new(SEGMENT_WRITTEN_BYTES, recorder, &renderer)?;
        let entry = entry_bytes(empty.device_address, unread.address());
        let entries: Vec<u8> = (0..SEGMENT_ENTRIES).flat_map(|_| entry).collect();
        recorder.write_buffer(&table_range, &entries)?;
        Ok(Self {
            summary: Marks::new(SEGMENT_SUMMARY_BYTES, recorder, &renderer)?,
            renderer,
            _table: table,
            table_address,
            table_range,
            _unread: unread,
            segments: (0..SEGMENT_ENTRIES).map(|_| None).collect(),
            units: BTreeMap::new(),
            imports: import.map(imports::GuestImports::new).transpose()?,
            homes: import.is_none().then(homes::UnitHomes::default),
            last_store: None,
            replaced: Vec::new(),
            spare: Vec::new(),
            everything_bound: import.is_none(),
            attention: attention::Attention::new(),
            deferred: Deferred::default(),
        })
    }

    /// The device addresses of the segment table and the segment summary.
    pub(super) fn bindings(&self) -> [u64; 2] {
        [self.table_address, self.summary.address()]
    }

    /// Binds the units of `runs` in `batch`, replacing what they showed: to the chunk memory
    /// `pools` names for a unit's process address and physical pool, or else to the home of the
    /// process unit or the import of the process memory around it.
    pub(super) fn bind(
        &mut self,
        batch: &mut Rebind,
        runs: &[UnitRun],
        pools: &PoolView<'_>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        for run in runs {
            for gpu in run.gpu.clone().step_by(SEGMENT_UNIT_BYTES as usize) {
                let process = run.process + (gpu - run.gpu.start);
                // Chunks hold whole units of the grid; a unit over pool storage off the grid,
                // which an ordinary source pool can have, takes the import.
                let chunk = process
                    .is_multiple_of(SEGMENT_UNIT_BYTES)
                    .then(|| pools.chunk_memory(run.pool, process))
                    .flatten();
                let shown = match (chunk, &mut self.imports) {
                    (Some((buffer, offset)), _) => Shown::Chunk(buffer, offset),
                    (None, Some(imports)) => {
                        let (slot, offset) =
                            imports.unit(process, pools.memory, &self.renderer, recorder)?;
                        Shown::Import(slot, offset)
                    }
                    (None, None) => {
                        // A home is one whole unit of process memory, which a virtual unit over
                        // a source pool's storage off the unit grid would show only in part.
                        if !process.is_multiple_of(SEGMENT_UNIT_BYTES) {
                            return Err(unsupported(
                                "nvnMemoryPoolMapVirtual",
                                "a mapping onto pool storage off the 64 KiB unit grid",
                            ));
                        }
                        let memory = self
                            .homes
                            .as_ref()
                            .and_then(|homes| homes.memory(process))
                            .expect("a unit a live pool holds bytes of has a home");
                        Shown::Chunk(memory.buffer, memory.offset)
                    }
                };
                self.show(batch, gpu, shown);
            }
        }
        Ok(())
    }

    /// The piece of an import that holds `range` of pool storage, for an import window; none
    /// when no one import holds it.
    pub(super) fn window_piece(
        &mut self,
        range: &Range<u64>,
        memory: &RetainedProcessMemory,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<super::windows::Piece>, HostDriverError> {
        match &mut self.imports {
            Some(imports) => imports.piece(range, memory, &self.renderer, recorder),
            None => Ok(None),
        }
    }

    /// Removes the imports no unit shows that are retired or no live pool overlaps
    /// (`overlaps_live_pool`), once the held binds that move units off them are sent, and returns
    /// their buffers.
    pub(super) fn release_unused_imports(
        &mut self,
        overlaps_live_pool: impl Fn(&Range<u64>) -> bool,
        recorder: &mut DriverRecorder,
    ) -> Vec<(OwnedBuffer, BufferIndex)> {
        let Some(imports) = &mut self.imports else {
            return Vec::new();
        };
        let released = imports.release_unused(overlaps_live_pool);
        let buffers: Vec<BufferIndex> = released.iter().map(|(_, index)| *index).collect();
        self.release_buffers(&buffers, recorder);
        released
    }

    /// Points the unit at `gpu` at `shown`, unless it shows those bytes already.
    fn show(&mut self, batch: &mut Rebind, gpu: u64, shown: Shown) {
        if self.units.get(&gpu) == Some(&shown) {
            return;
        }
        if let Shown::Import(slot, _) = shown {
            self.guest_imports().hold(slot);
        }
        let memory = self.memory(shown);
        if let Some(previous) = self.units.insert(gpu, shown) {
            self.left(previous);
            batch.replaces = true;
        }
        batch.binds.push((gpu, Some(memory)));
    }

    /// The memory a unit that shows `shown` binds.
    fn memory(&self, shown: Shown) -> UnitMemory {
        match shown {
            Shown::Import(slot, offset) => UnitMemory {
                buffer: self
                    .imports
                    .as_ref()
                    .expect("units show imports only where the device imports guest pages")
                    .buffer(slot),
                offset,
            },
            Shown::Chunk(buffer, offset) => UnitMemory { buffer, offset },
        }
    }

    /// The imports units show, on a device that imports guest pages.
    fn guest_imports(&mut self) -> &mut imports::GuestImports {
        self.imports
            .as_mut()
            .expect("units show imports only where the device imports guest pages")
    }

    /// Counts a live pool over each unit of `units`, a unit-aligned range, giving homes to the
    /// units that have none; units then bind to them.
    pub(super) fn add_home_users(
        &mut self,
        units: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        match &mut self.homes {
            Some(homes) => homes.add_users(units, recorder),
            None => Ok(()),
        }
    }

    /// Counts one live pool less over each unit of `units`, a unit-aligned range, and returns
    /// the buffers of the homes' memory no unit needs any more (`release_buffers`).
    pub(super) fn remove_home_users(&mut self, units: Range<u64>) -> Vec<BufferIndex> {
        match &mut self.homes {
            Some(homes) => homes.remove_users(units),
            None => Vec::new(),
        }
    }

    /// The bytes `gpu` as a pool chunk's buffer over the units that show them; none when they end
    /// past the segment of the stride they start in.
    pub(super) fn chunk_view(
        &mut self,
        gpu: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverPoolBuffer>, HostDriverError> {
        let size = gpu.end - gpu.start;
        let Some(range) = self.attended_range(gpu.start, size, recorder)? else {
            return Ok(None);
        };
        let segment = self.segments[(gpu.start >> SEGMENT_STRIDE_BITS) as usize]
            .as_ref()
            .expect("the segment of a range");
        Ok(Some(segment.segment.chunk_view(range.offset, size)))
    }

    /// A unit no longer shows `previous`.
    fn left(&mut self, previous: Shown) {
        if let Shown::Import(slot, _) = previous {
            self.guest_imports().unit_left(slot);
        }
    }

    /// Takes the imports over an added pool's `storage` that import other pages than the
    /// process maps there now off the list, unbinds the units that show them, and returns
    /// their spans.
    pub(super) fn retire_remapped(
        &mut self,
        storage: &Range<u64>,
        memory: &RetainedProcessMemory,
        recorder: &mut DriverRecorder,
    ) -> Result<Vec<Range<u64>>, HostDriverError> {
        let Some(imports) = &mut self.imports else {
            return Ok(Vec::new());
        };
        let retired = imports.retire_remapped(storage, memory);
        if retired.is_empty() {
            return Ok(Vec::new());
        }
        // The units leave a retired import after the work before them, so it goes before an
        // import over the same pages adds up; they bind again at their next use.
        let slots: Vec<usize> = retired.iter().map(|&(slot, _)| slot).collect();
        let showing: Vec<u64> = self
            .units
            .iter()
            .filter(|&(_, shown)| matches!(shown, Shown::Import(slot, _) if slots.contains(slot)))
            .map(|(&gpu, _)| gpu)
            .collect();
        if !showing.is_empty() {
            let mut batch = Rebind::new();
            for gpu in showing {
                self.unbind(&mut batch, gpu..gpu + SEGMENT_UNIT_BYTES);
            }
            self.everything_bound = false;
            self.commit(batch, recorder)?;
        }
        Ok(retired.into_iter().map(|(_, span)| span).collect())
    }

    /// Unbinds the bound units in `gpu` in `batch`; they then read zero and drop writes.
    pub(super) fn unbind(&mut self, batch: &mut Rebind, gpu: Range<u64>) {
        let bound: Vec<_> = self
            .units
            .range(gpu.clone())
            .map(|(&unit, &shown)| (unit, shown))
            .collect();
        if !bound.is_empty() {
            self.attend(gpu.clone());
        }
        for (unit, shown) in bound {
            self.units.remove(&unit);
            self.left(shown);
            batch.binds.push((unit, None));
            batch.replaces = true;
        }
    }

    /// The range of `start..start + size` in the segment of the stride it starts in, unless a
    /// unit in it needs attention, it ends past the segment's tail or the segment does not exist
    /// yet. The units past the stride belong to the next stride's attention bitmap.
    #[inline]
    pub(super) fn range(&self, start: u64, size: u64) -> Option<DriverRange> {
        let range = self.placed(start, size)?;
        (!self.attention.needs_attention(start, size)).then_some(range)
    }

    /// The range of `start..start + size` in the segment of the stride it starts in whatever
    /// its units' attention, once the caller attended them, with the segment's tail bound to the
    /// range's end; none when it ends past the segment.
    pub(super) fn attended_range(
        &mut self,
        start: u64,
        size: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        self.bind_tail(start..start + size, recorder)?;
        Ok(self.placed(start, size))
    }

    /// The range of `start..start + size` in the segment of the stride it starts in; none when
    /// it ends past the segment's tail or the segment does not exist.
    #[inline]
    fn placed(&self, start: u64, size: u64) -> Option<DriverRange> {
        let segment = self
            .segments
            .get((start >> SEGMENT_STRIDE_BITS) as usize)?
            .as_ref()?;
        let offset = start & (SEGMENT_STRIDE - 1);
        (offset + size <= SEGMENT_STRIDE + segment.tail).then_some(DriverRange {
            buffer: segment.segment.buffer,
            offset,
            size,
        })
    }

    /// Makes the tail of the segment `gpu` starts in reach `gpu`'s end where `gpu` crosses into
    /// the next stride and ends in the segment: its units show what the units there show, and
    /// follow them from now on (`send_binds`).
    fn bind_tail(
        &mut self,
        gpu: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let index = (gpu.start >> SEGMENT_STRIDE_BITS) as usize;
        let next = (index as u64 + 1) << SEGMENT_STRIDE_BITS;
        if gpu.end <= next || index >= self.segments.len() {
            return Ok(());
        }
        let tail = (gpu.end - next).next_multiple_of(SEGMENT_UNIT_BYTES);
        if tail > TAIL_MAX_BYTES {
            return Ok(());
        }
        let native = self.segment(index, recorder)?;
        let segment = self.segments[index].as_mut().expect("created above");
        if tail <= segment.tail {
            return Ok(());
        }
        let grown = next + segment.tail..next + tail;
        segment.tail = tail;
        let binds = joined_binds(self.units.range(grown).map(|(&unit, &shown)| {
            let offset = SEGMENT_STRIDE + (unit - next);
            (offset, Some(self.memory(shown)))
        }));
        if !binds.is_empty() {
            recorder.bind_units(vec![(native, binds)], BindOrder::BeforeLaterWork)?;
        }
        Ok(())
    }

    /// Sets the attention bits of the units in `gpu`, a unit-aligned range, for work other than
    /// a waiting update; a stride without a segment needs attention throughout already.
    pub(super) fn attend(&mut self, gpu: Range<u64>) {
        self.attention.attend(gpu);
    }

    /// Sets the attention bits of the units in `gpu`, a unit-aligned range that holds bytes of
    /// an update waiting for its commit.
    pub(super) fn attend_waiting(&mut self, gpu: Range<u64>) {
        self.attention.attend_waiting(gpu);
    }

    /// Sets the attention bits of the units in `gpu`, a unit-aligned range that holds bytes of
    /// report `report`, in flight until its completion.
    pub(super) fn attend_report(&mut self, gpu: Range<u64>, report: u64) {
        self.attention.attend_report(gpu, report);
    }

    /// Whether the units in `gpu`, a unit-aligned range, need attention for waiting updates
    /// and reports in flight alone, which a range that overlaps none of their bytes passes by.
    pub(super) fn only_passable(&self, gpu: Range<u64>) -> bool {
        self.attention.only_passable(gpu)
    }

    /// A range over the units in `gpu`, a unit-aligned range, passed their waiting updates and
    /// reports in flight.
    pub(super) fn passed_units(&mut self, gpu: Range<u64>) {
        self.attention.passed_units(gpu);
    }

    /// The waiting updates were committed: units that need attention for them alone need none.
    pub(super) fn updates_committed(&mut self) {
        self.attention.updates_committed();
    }

    /// The reports before `end` completed: units that need attention for them alone need none.
    pub(super) fn reports_completed(&mut self, end: u64) {
        self.attention.reports_completed(end);
    }

    /// Clears the attention bits of the units in `gpu`, a unit-aligned range that the slow path
    /// bound and brought up to date; a unit that holds a waiting update or a report in flight
    /// keeps its bit, and the range passed it.
    pub(super) fn attended(&mut self, gpu: Range<u64>) {
        self.attention.attended(gpu);
    }

    /// The attention events so far.
    #[inline]
    pub(super) fn attention_stamp(&self) -> AttentionStamp {
        self.attention.events()
    }

    /// Whether no attention was set on a unit of `start..start + size` after stamp `since`, so
    /// that a range of those bytes read then still stands (`AttentionStamp`).
    pub(super) fn unchanged_since(&self, start: u64, size: u64, since: AttentionStamp) -> bool {
        self.attention.unchanged_since(start, size, since)
    }

    /// Whether any virtual-window unit has been attended and had its attention cleared.
    #[inline]
    pub(super) fn has_attended_virtual(&self) -> bool {
        self.attention.has_attended_virtual()
    }

    /// Whether every GPU-visible pool and every mapping of an addressed virtual pool is bound.
    pub(super) fn everything_bound(&self) -> bool {
        self.everything_bound
    }

    /// The runs of unbound units in `gpu`, a unit-aligned range.
    pub(super) fn unbound_runs(&self, gpu: Range<u64>) -> Vec<Range<u64>> {
        let mut runs: Vec<Range<u64>> = Vec::new();
        for unit in gpu.step_by(SEGMENT_UNIT_BYTES as usize) {
            if self.units.contains_key(&unit) {
                continue;
            }
            match runs.last_mut().filter(|run| run.end == unit) {
                Some(run) => run.end += SEGMENT_UNIT_BYTES,
                None => runs.push(unit..unit + SEGMENT_UNIT_BYTES),
            }
        }
        runs
    }

    /// Whether the unit at `gpu` is bound.
    pub(super) fn is_bound(&self, gpu: u64) -> bool {
        self.units.contains_key(&gpu)
    }

    /// Whether any unit in `gpu` is bound.
    pub(super) fn any_bound(&self, gpu: Range<u64>) -> bool {
        self.units.range(gpu).next().is_some()
    }

    /// Sends the binds of `batch` in one sparse bind batch. Binds that change the memory bound
    /// units show wait for the end of the command or resource work that queued them, whose work
    /// may still read the memory they showed (`send_deferred`); until then the units show the
    /// bytes they showed, which equal the new memory's for that command.
    pub(super) fn commit(
        &mut self,
        mut batch: Rebind,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if batch.binds.is_empty() {
            return Ok(());
        }
        if batch.replaces && batch.follows_work {
            self.deferred.binds.append(&mut batch.binds);
            return Ok(());
        }
        if !self.deferred.binds.is_empty() {
            // Binds sent now supersede the held binds of the same units.
            let mut sent: Vec<u64> = batch.binds.iter().map(|&(gpu, _)| gpu).collect();
            sent.sort_unstable();
            self.deferred
                .binds
                .retain(|(gpu, _)| sent.binary_search(gpu).is_err());
        }
        self.send_binds(&mut batch.binds, BindOrder::BeforeLaterWork, recorder)
    }

    /// Whether binds wait for the end of the command.
    #[inline]
    pub(super) fn has_deferred(&self) -> bool {
        !self.deferred.binds.is_empty() || !self.deferred.buffers.is_empty()
    }

    /// Releases `buffers`, buffers whose memory units showed, after the held binds that make
    /// the units show other memory.
    pub(super) fn release_buffers(
        &mut self,
        buffers: &[BufferIndex],
        recorder: &mut DriverRecorder,
    ) {
        if self.deferred.binds.is_empty() {
            for &buffer in buffers {
                recorder.release_unit_memory(buffer);
            }
        } else {
            self.deferred.buffers.extend_from_slice(buffers);
        }
    }

    /// Sends the held binds after the work handed over before them, then releases what they
    /// replaced; the caller handed the command's work over.
    pub(super) fn send_deferred(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut deferred = std::mem::take(&mut self.deferred);
        if !deferred.binds.is_empty() {
            self.send_binds(&mut deferred.binds, BindOrder::AfterSubmittedWork, recorder)?;
        }
        for buffer in deferred.buffers {
            recorder.release_unit_memory(buffer);
        }
        Ok(())
    }

    /// Sends `binds`, by GPU address, to their segments in one batch, joining runs of units that
    /// show consecutive bytes of one import. A unit bound more than once takes its last bind.
    fn send_binds(
        &mut self,
        binds: &mut Vec<(u64, Option<UnitMemory>)>,
        order: BindOrder,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        binds.sort_by_key(|&(gpu, _)| gpu);
        binds.dedup_by(|next, kept| {
            let same = next.0 == kept.0;
            if same {
                *kept = *next;
            }
            same
        });
        // Each unit binds in the segment of its stride, and also in the tail of the segment below
        // where that reaches it.
        let mut entries: Vec<(usize, u64, Option<UnitMemory>)> = Vec::with_capacity(binds.len());
        for &(gpu, source) in binds.iter() {
            let index = (gpu >> SEGMENT_STRIDE_BITS) as usize;
            let offset = gpu & (SEGMENT_STRIDE - 1);
            self.segment(index, recorder)?;
            entries.push((index, offset, source));
            if let Some(below) = index.checked_sub(1)
                && let Some(segment) = &self.segments[below]
                && offset < segment.tail
            {
                entries.push((below, SEGMENT_STRIDE + offset, source));
            }
        }
        entries.sort_by_key(|&(index, offset, _)| (index, offset));
        let segments: Vec<_> = entries
            .chunk_by(|left, right| left.0 == right.0)
            .map(|stride| {
                let segment = self.segments[stride[0].0]
                    .as_ref()
                    .expect("a segment with binds");
                let binds =
                    joined_binds(stride.iter().map(|&(_, offset, source)| (offset, source)));
                (segment.segment.clone(), binds)
            })
            .collect();
        if !segments.is_empty() {
            recorder.bind_units(segments, order)?;
        }
        binds.clear();
        Ok(())
    }

    /// The segment of table entry `index`, created and entered in the table at its first use.
    fn segment(
        &mut self,
        index: usize,
        recorder: &mut DriverRecorder,
    ) -> Result<AddressSegment, HostDriverError> {
        if let Some(segment) = &self.segments[index] {
            return Ok(segment.segment.clone());
        }
        let shows = if index as u64 >= virtual_pools::WINDOW.start >> SEGMENT_STRIDE_BITS {
            SegmentShows::VirtualPools
        } else {
            SegmentShows::PhysicalPools
        };
        let segment = recorder.address_segment(shows)?;
        let written = Marks::new(SEGMENT_WRITTEN_BYTES, recorder, &self.renderer)?;
        recorder.write_buffer(
            &self.entry_range(index, 0),
            &entry_bytes(segment.device_address, written.address()),
        )?;
        self.segments[index] = Some(Segment {
            segment: segment.clone(),
            written,
            tail: 0,
        });
        self.attention.add_stride(index);
        Ok(segment)
    }

    fn entry_range(&self, index: usize, offset: u64) -> DriverRange {
        DriverRange {
            offset: index as u64 * SEGMENT_ENTRY_BYTES + offset,
            size: SEGMENT_ENTRY_BYTES - offset,
            ..self.table_range
        }
    }

    /// A program that stores through addresses runs in driver epoch `epoch`, before completion
    /// `completion`.
    pub(super) fn record_store(&mut self, completion: u64, epoch: u64) {
        self.last_store = Some((completion, epoch));
    }

    /// Whether a store's completion is not known yet.
    pub(super) fn has_unfinished_store(&self) -> bool {
        self.last_store.is_some()
    }

    /// Whether a store recorded for completion `completion` waits for its completion.
    pub(super) fn has_store_at(&self, completion: u64) -> bool {
        self.last_store
            .is_some_and(|(store_completion, _)| store_completion == completion)
    }

    /// Gives the segments of `indices` fresh written-page bitmaps before their virtual mappings
    /// change, while stores in flight can mark the bitmaps, which keep `mappings`, the mappings by
    /// virtual mapping unit, of their pages.
    pub(super) fn replace_marks(
        &mut self,
        indices: impl Iterator<Item = usize>,
        mappings: &[(u64, BackingAddress)],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if self.last_store.is_none() {
            return Ok(());
        }
        for index in indices {
            if self.segments[index].is_none() {
                continue;
            }
            let fresh = match self.spare.pop() {
                Some(marks) => marks,
                None => Marks::new(SEGMENT_WRITTEN_BYTES, recorder, &self.renderer)?,
            };
            recorder.write_buffer(
                &self.entry_range(index, SEGMENT_WRITTEN_ADDRESS_OFFSET),
                &fresh.address().to_le_bytes(),
            )?;
            let segment = self.segments[index].as_mut().expect("checked above");
            let written = std::mem::replace(&mut segment.written, fresh);
            let stride = (index as u64) << SEGMENT_STRIDE_BITS;
            let first = mappings.partition_point(|&(gpu, _)| gpu < stride);
            let end = mappings.partition_point(|&(gpu, _)| gpu < stride + SEGMENT_STRIDE);
            self.replaced.push(ReplacedMarks {
                index,
                written,
                mappings: mappings[first..end].to_vec(),
            });
        }
        Ok(())
    }

    /// Takes the process addresses of the pages stores wrote once no store in flight can mark the
    /// bitmaps: a GPU page below the virtual window is its process page, one in it the page its
    /// mapping in `mappings`, or in the set-aside bitmap's own, shows. Returns the driver epoch
    /// of the last store when its marks were taken.
    pub(super) fn take_written(
        &mut self,
        retired: u64,
        mappings: &[(u64, BackingAddress)],
        addresses: &mut Vec<u64>,
    ) -> Result<Option<u64>, HostDriverError> {
        let Some((completion, epoch)) = self.last_store else {
            return Ok(None);
        };
        if completion > retired {
            return Ok(None);
        }
        self.last_store = None;
        let mut summary = [0u64; SEGMENT_SUMMARY_BYTES as usize / size_of::<u64>()];
        self.summary.take(SEGMENT_SUMMARY_BYTES, |index| {
            summary[index / 64] |= 1 << (index % 64);
        })?;
        for index in set_bits(&summary) {
            if let Some(segment) = &mut self.segments[index] {
                take_pages(&mut segment.written, index, mappings, addresses)?;
            }
        }
        for mut replaced in std::mem::take(&mut self.replaced) {
            take_pages(
                &mut replaced.written,
                replaced.index,
                &replaced.mappings,
                addresses,
            )?;
            self.spare.push(replaced.written);
        }
        Ok(Some(epoch))
    }
}

/// A segment table entry: the segment's device address and its written-page bitmap's.
fn entry_bytes(segment: u64, written: u64) -> [u8; SEGMENT_ENTRY_BYTES as usize] {
    let mut bytes = [0; SEGMENT_ENTRY_BYTES as usize];
    bytes[..8].copy_from_slice(&segment.to_le_bytes());
    bytes[SEGMENT_WRITTEN_ADDRESS_OFFSET as usize..].copy_from_slice(&written.to_le_bytes());
    bytes
}

/// Takes the pages `written` marks in segment `index` and adds the process address of each; a
/// page of the virtual window that `mappings` does not map is dropped.
fn take_pages(
    written: &mut Marks,
    index: usize,
    mappings: &[(u64, BackingAddress)],
    addresses: &mut Vec<u64>,
) -> Result<(), HostDriverError> {
    let stride = (index as u64) << SEGMENT_STRIDE_BITS;
    written.take(SEGMENT_WRITTEN_BYTES, |page| {
        let gpu = stride + page as u64 * PAGE_SIZE;
        if !crate::virtual_pools::WINDOW.contains(&gpu) {
            addresses.push(gpu);
            return;
        }
        let unit = gpu & !(SEGMENT_UNIT_BYTES - 1);
        let at = mappings.partition_point(|&(mapped, _)| mapped < unit);
        if let Some(&(mapped, backing)) = mappings.get(at)
            && mapped == unit
        {
            addresses.push(backing.address + (gpu - unit));
        }
    })
}

/// The binds of `units`, by increasing segment offset, joining the runs of units that show
/// consecutive bytes of one buffer.
fn joined_binds(units: impl Iterator<Item = (u64, Option<UnitMemory>)>) -> Vec<UnitBind> {
    let mut runs: Vec<UnitBind> = Vec::new();
    for (offset, source) in units {
        if let Some(last) = runs.last_mut()
            && last.segment_offset + last.size == offset
            && continues(last, source)
        {
            last.size += SEGMENT_UNIT_BYTES;
            continue;
        }
        runs.push(UnitBind {
            segment_offset: offset,
            size: SEGMENT_UNIT_BYTES,
            source,
        });
    }
    runs
}

/// Whether `source` continues the run `last` in its memory.
fn continues(last: &UnitBind, source: Option<UnitMemory>) -> bool {
    match (last.source, source) {
        (None, None) => true,
        (Some(memory), Some(next)) => {
            memory.buffer == next.buffer && memory.offset + last.size == next.offset
        }
        _ => false,
    }
}

/// The units that hold any byte of `range`.
pub(super) fn units_over(range: &Range<u64>) -> Range<u64> {
    range.start & !(SEGMENT_UNIT_BYTES - 1)..range.end.next_multiple_of(SEGMENT_UNIT_BYTES)
}
