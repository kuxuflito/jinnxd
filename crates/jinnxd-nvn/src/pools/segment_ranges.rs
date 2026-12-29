//! Buffer ranges in the address segments. On a device with segments, a vertex, index,
//! indirect or transfer range at GPU address `a` is segment `a >> SEGMENT_STRIDE_BITS` at offset
//! `a & (SEGMENT_STRIDE - 1)`, found by arithmetic while its units' attention bits are clear.
//! A set bit routes the range to the slow path. Units that need attention only for waiting
//! updates and reports in flight let a range that overlaps none of their bytes pass
//! (`pass_units`). Otherwise `attend_units` does what range resolution does on the other path
//! for those bytes: the containing-pool check, the arrival of absent resident chunks at the end
//! of the command and the upload of CPU writes to present ones, the commit of waiting updates
//! and the first bind of the units.
use super::{
    HostPools, PoolBacking, PoolSpan, buffer_outside_pool,
    resident::BufferHome,
    segments::{AddressSpace, AttentionStamp, units_over},
    virtual_pools::{self, MAPPING_UNIT},
    waiting::intersect,
};
use crate::images::Access;
use jinnxd_gpu::HostDriverError;
use jinnxd_shader::device_address::{SEGMENT_BYTES, SEGMENT_STRIDE};
use jinnxd_vulkan::{
    driver::{DriverRange, DriverRecorder},
    gal::ThreadedRenderer,
};
use std::{collections::BTreeSet, ops::Range};

/// Shift from a byte address to its 2 MiB superpage in [`VirtualStorageFilter`].
const VIRTUAL_FILTER_SHIFT: u32 = 21;
/// Words in the 512-bit (one cache line) superpage filter.
const VIRTUAL_FILTER_WORDS: usize = 8;
const VIRTUAL_FILTER_BITS: usize = VIRTUAL_FILTER_WORDS * u64::BITS as usize;
const VIRTUAL_FILTER_MAX_SUPERPAGES: u64 = 4;

/// Single-cache-line superpage filter over `HostPools::virtual_by_storage` so ranges that share
/// no 2 MiB superpage with any virtual mapping skip the `BTreeSet` range scan.
pub(super) struct VirtualStorageFilter {
    words: [u64; VIRTUAL_FILTER_WORDS],
    lowest: u64,
    highest: u64,
    dirty: bool,
}
impl Default for VirtualStorageFilter {
    fn default() -> Self {
        Self {
            words: [0; VIRTUAL_FILTER_WORDS],
            lowest: u64::MAX,
            highest: 0,
            dirty: false,
        }
    }
}
impl VirtualStorageFilter {
    #[inline]
    fn bit(superpage: u64) -> (usize, u64) {
        const GOLDEN_RATIO_64: u64 = 0x9E37_79B9_7F4A_7C15;
        let slot = (superpage.wrapping_mul(GOLDEN_RATIO_64)
            >> (64 - VIRTUAL_FILTER_BITS.trailing_zeros())) as usize;
        (slot / 64, 1u64 << (slot % 64))
    }
    pub(super) fn insert(&mut self, storage: u64) {
        if self.dirty {
            return;
        }
        self.lowest = self.lowest.min(storage);
        self.highest = self.highest.max(storage);
        let (word, mask) = Self::bit(storage >> VIRTUAL_FILTER_SHIFT);
        self.words[word] |= mask;
    }
    pub(super) fn mark_removed(&mut self) {
        self.dirty = true;
    }
    #[cold]
    fn rebuild(&mut self, set: &BTreeSet<(u64, u64)>) {
        self.words = [0; VIRTUAL_FILTER_WORDS];
        self.lowest = u64::MAX;
        self.highest = 0;
        self.dirty = false;
        for &(storage, _) in set {
            self.insert(storage);
        }
    }
    /// Whether `set` may contain any entry `(storage, _)` with `from <= storage < end`.
    #[inline]
    fn may_overlap(&mut self, from: u64, end: u64, set: &BTreeSet<(u64, u64)>) -> bool {
        if set.is_empty() {
            return false;
        }
        if self.dirty {
            self.rebuild(set);
        }
        if end <= self.lowest || from > self.highest {
            return false;
        }
        let first = from >> VIRTUAL_FILTER_SHIFT;
        let last = (end - 1) >> VIRTUAL_FILTER_SHIFT;
        if last - first < VIRTUAL_FILTER_MAX_SUPERPAGES {
            let mut sp = first;
            while sp <= last {
                let (word, mask) = Self::bit(sp);
                if (self.words[word] & mask) != 0 {
                    return true;
                }
                sp += 1;
            }
            return false;
        }
        true
    }
}

/// How much of a buffer write the executor reports to the images in command order
/// (`HostImages::begin_storage_loads`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reported {
    Whole,
    /// The bytes before this address. A write of an inferred range can reach surfaces past them,
    /// which learn of it when the pool saves the write.
    Before(u64),
}

/// How a command uses a buffer range.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RangeAccess {
    Read,
    /// A read whose reader takes the bytes of the uniform updates waiting over the range from a
    /// version: the updates stay waiting where the range is placed in its own storage.
    ReadBesideUpdates,
    Written(Reported),
}
impl RangeAccess {
    pub(crate) fn is_written(self) -> bool {
        matches!(self, Self::Written(_))
    }
}
impl From<Access> for RangeAccess {
    fn from(access: Access) -> Self {
        match access {
            Access::Read => Self::Read,
            Access::Written => Self::Written(Reported::Whole),
        }
    }
}

/// What of an attended range must lie in one live pool.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Containment {
    /// The whole range, as for a range the command sizes.
    Whole,
    /// Its first byte, as for the indices an indirect draw may read, whose count the GPU holds.
    Start,
}

impl HostPools {
    /// Records that `(start, size)` was read through address segments in `epoch`.
    #[inline]
    pub(crate) fn record_segment_read(&mut self, (start, size): (u64, u64), epoch: u64) {
        if let PoolBacking::Resident { resident, .. } = &mut self.backing {
            resident.record_segment_read(start, size, epoch);
        }
    }

    /// The range of `start..start + size` in its address segment when none of its units needs
    /// attention.
    #[inline]
    pub(crate) fn segment_range(
        &mut self,
        (start, size): (u64, u64),
        epoch: u64,
    ) -> Option<DriverRange> {
        let range = self.address_space.as_ref()?.range(start, size)?;
        self.record_segment_read((start, size), epoch);
        Some(range)
    }

    /// Whether a range of `start..start + size` in its segment, read at stamp `since`, still
    /// shows the bytes it read: no attention was set on its units since (`AttentionStamp`).
    #[inline]
    pub(crate) fn segment_unchanged_since(
        &self,
        (start, size): (u64, u64),
        since: AttentionStamp,
    ) -> bool {
        self.address_space
            .as_ref()
            .is_some_and(|space| space.unchanged_since(start, size, since))
    }

    /// Whether buffer ranges resolve through the address segments.
    #[inline]
    pub(crate) fn uses_segments(&self) -> bool {
        self.address_space.is_some()
    }

    /// The attention events so far, which a range kept from an earlier resolution keeps as the
    /// stamp it was read at.
    #[inline]
    pub(crate) fn attention_stamp(&self) -> AttentionStamp {
        self.address_space
            .as_ref()
            .map_or_else(AttentionStamp::default, AddressSpace::attention_stamp)
    }

    /// Sets the attention bits of the units that hold `range`, whose bytes wait for work that a
    /// buffer range over them does first, and of the virtual units mapped onto those bytes.
    pub(crate) fn attend(&mut self, range: Range<u64>) {
        self.attend_units_over(range, AddressSpace::attend);
    }

    /// Sets the attention bits of the units that hold `range`, the bytes of an update waiting
    /// for its commit, and of the virtual units mapped onto them.
    pub(crate) fn attend_waiting(&mut self, range: Range<u64>) {
        self.attend_units_over(range, AddressSpace::attend_waiting);
    }

    /// Sets the attention bits of the units that hold `range`, the bytes of report `report` in
    /// flight, and of the virtual units mapped onto them.
    pub(crate) fn attend_report(&mut self, range: Range<u64>, report: u64) {
        self.attend_units_over(range, |space, units| space.attend_report(units, report));
    }

    /// The reports before `end` completed: pool memory holds their bytes.
    pub(crate) fn reports_completed(&mut self, end: u64) {
        if let Some(space) = &mut self.address_space {
            space.reports_completed(end);
        }
    }

    /// Sets the attention bits of the virtual units that show `range`: its own units when it is
    /// virtual, and the virtual units mapped onto it otherwise. Only a virtual range saves the
    /// rendered texels of its bytes. While no virtual unit has had its attention cleared, every
    /// virtual unit already needs attention, so this is a no-op.
    pub(crate) fn attend_virtual_views(&mut self, range: Range<u64>) {
        if !self
            .address_space
            .as_ref()
            .is_some_and(AddressSpace::has_attended_virtual)
        {
            return;
        }
        if virtual_pools::WINDOW.contains(&range.start) {
            return self.attend(range);
        }
        let Some(space) = &mut self.address_space else {
            return;
        };
        if range.start >= range.end {
            return;
        }
        let from = range.start.saturating_sub(MAPPING_UNIT - 1);
        if !self
            .virtual_storage_filter
            .may_overlap(from, range.end, &self.virtual_by_storage)
        {
            return;
        }
        for &(_, gpu) in self.virtual_by_storage.range((from, 0)..(range.end, 0)) {
            space.attend(gpu..gpu + MAPPING_UNIT);
        }
    }

    fn attend_units_over(
        &mut self,
        range: Range<u64>,
        attend: impl Fn(&mut AddressSpace, Range<u64>),
    ) {
        let Some(space) = &mut self.address_space else {
            return;
        };
        if range.start >= range.end {
            return;
        }
        attend(space, units_over(&range));
        let from = range.start.saturating_sub(MAPPING_UNIT - 1);
        if !self
            .virtual_storage_filter
            .may_overlap(from, range.end, &self.virtual_by_storage)
        {
            return;
        }
        for &(_, gpu) in self.virtual_by_storage.range((from, 0)..(range.end, 0)) {
            attend(space, gpu..gpu + MAPPING_UNIT);
        }
    }

    /// Whether the units of `start..start + size` need attention only for waiting updates and
    /// reports in flight, which `pass_units` lets the range pass.
    pub(crate) fn only_passable(&self, (start, size): (u64, u64)) -> bool {
        self.address_space.as_ref().is_some_and(|space| {
            !past_segment(start, size)
                && space.only_passable(units_over(&(start..start + size.max(1))))
        })
    }

    /// The range of `start..start + size` in its segment, whose units need attention only for
    /// waiting updates and reports in flight (`only_passable`), after committing the updates if
    /// the range overlaps their bytes and `access` does not read beside them. The caller
    /// publishes the reports the range overlaps.
    #[cold]
    pub(crate) fn pass_units(
        &mut self,
        (start, size): (u64, u64),
        access: RangeAccess,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let end = start + size.max(1);
        self.commit_updates_for(access, start..end, recorder)?;
        let Some(space) = self.address_space.as_mut() else {
            return Ok(None);
        };
        space.passed_units(units_over(&(start..end)));
        let range = space.attended_range(start, size, recorder)?;
        if range.is_some() {
            self.record_segment_read((start, size), recorder.epoch());
        }
        Ok(range)
    }

    /// Whether an update waiting for its commit writes bytes of `range`, physical or virtual.
    pub(crate) fn waiting_overlaps(&self, range: Range<u64>) -> bool {
        if !virtual_pools::WINDOW.contains(&range.start) {
            return self.waiting.touches(&range);
        }
        let span = self.virtual_span(range.start, range.end - range.start, "");
        let mut cursor = 0;
        while let Some(run) = self.next_buffer_segment(span, &mut cursor) {
            let (run_start, run_size) = run.storage();
            if run.id.is_some() && self.waiting.touches(&(run_start..run_start + run_size)) {
                return true;
            }
        }
        false
    }

    /// Brings the units of physical `start..start + size` up to date and returns the range in
    /// its segment: none on a device without segments or for a range that ends past the segment
    /// of the stride it starts in. `containment` names the bytes that must lie in one live pool.
    /// The waiting updates are committed when the range overlaps their bytes and `access` does
    /// not read beside them.
    #[cold]
    pub(crate) fn attend_units(
        &mut self,
        (start, size): (u64, u64),
        (containment, access): (Containment, RangeAccess),
        entry: &'static str,
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let end = start + size.max(1);
        if !recorder.address_segments() || past_segment(start, size) {
            return Ok(None);
        }
        let Some(_) = (match containment {
            Containment::Whole => self.containing(start, size),
            Containment::Start => self.containing(start, 1),
        }) else {
            return Err(buffer_outside_pool(entry));
        };
        self.address_space(renderer, recorder)?;
        let units = units_over(&(start..end));
        let mut reached: Vec<(u32, Range<u64>)> = self
            .live_pools
            .overlapping(units.clone())
            .filter(|pool| pool.in_segments)
            .filter_map(|pool| {
                let part = pool.start.max(units.start)..pool.end.min(units.end);
                (part.start < part.end).then_some((pool.id, part))
            })
            .collect();
        reached.sort_unstable_by_key(|&(id, _)| id);
        for (id, part) in reached {
            self.attend_pool_bytes(id, part, recorder)?;
        }
        self.commit_updates_for(access, start..end, recorder)?;
        self.finish_attending(units, (start, size), recorder)
    }

    /// Binds the unbound units of virtual `start..start + size`, brings the physical bytes of
    /// `extent`, the mappings of its whole units, up to date and returns the range in its
    /// segment: none on a device without segments or for a range that ends past the segment of
    /// the stride it starts in. The waiting updates are committed when the range overlaps
    /// their bytes and `access` does not read beside them.
    #[cold]
    pub(crate) fn attend_virtual_units(
        &mut self,
        (start, size): (u64, u64),
        (extent, access): (PoolSpan, RangeAccess),
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let end = start + size.max(1);
        if !recorder.address_segments()
            || !virtual_pools::WINDOW.contains(&start)
            || past_segment(start, size)
        {
            return Ok(None);
        }
        self.address_space(renderer, recorder)?;
        let mut cursor = 0;
        while let Some(run) = self.next_buffer_segment(extent, &mut cursor) {
            if let Some(id) = run.id {
                let (run_start, run_size) = run.storage();
                self.attend_pool_bytes(id, run_start..run_start + run_size, recorder)?;
            }
        }
        self.commit_updates_for(access, start..end, recorder)?;
        self.finish_attending(units_over(&(start..end)), (start, size), recorder)
    }

    /// Binds the unbound units in `units`, clears their attention and returns the range
    /// `(start, size)` in its segment.
    fn finish_attending(
        &mut self,
        units: Range<u64>,
        (start, size): (u64, u64),
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        self.bind_for_use(units.clone(), recorder)?;
        let space = self
            .address_space
            .as_mut()
            .expect("the address space started");
        // The tail can create the segment, whose units all need attention until attended.
        let range = space.attended_range(start, size, recorder)?;
        space.attended(units);
        if range.is_some() {
            self.record_segment_read((start, size), recorder.epoch());
        }
        Ok(range)
    }

    /// Queues the arrival of the absent resident chunks over `bytes` of pool `id` that a range
    /// there uses and uploads the CPU writes of the present ones.
    fn attend_pool_bytes(
        &mut self,
        id: u32,
        bytes: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut at = bytes.start;
        while at < bytes.end {
            let PoolBacking::Resident { resident, .. } = &self.backing else {
                break;
            };
            let chunk = resident.chunk_extent(id, at);
            let part = at..chunk.end.min(bytes.end);
            at = part.end;
            let size = part.end - part.start;
            // A unit shows its own import of the guest pages wherever no chunk backs it.
            match resident.buffer_home(id, part.start, size) {
                BufferHome::Import => continue,
                BufferHome::Absent(chunk_idx) => {
                    self.defer_arrival((id, chunk_idx));
                    continue;
                }
                BufferHome::Resident => {}
            }
            // The chunk is present: the range records its use and uploads its CPU writes.
            let PoolBacking::Resident { resident, .. } = &mut self.backing else {
                unreachable!("the backing is resident");
            };
            resident.range(id, part.start, size, recorder)?;
        }
        self.sync_placed_in_pool(id, bytes.start, bytes.end - bytes.start, recorder)
    }
}

impl HostPools {
    /// Where a buffer range in resident pool `id` lies for its command. On a device with
    /// address segments an absent chunk arrives at the end of the command
    /// (`materialize_arrivals`) and the range takes the import until then, so every write the
    /// command records lands in memory the chunk copies its bytes from. Such a device has the
    /// import fallback, as its segment probe imports guest pages for bindings.
    pub(super) fn takes_resident(
        &mut self,
        id: u32,
        (start, size): (u64, u64),
        recorder: &DriverRecorder,
    ) -> bool {
        let PoolBacking::Resident { resident, .. } = &self.backing else {
            return false;
        };
        match resident.buffer_home(id, start, size) {
            BufferHome::Resident => true,
            BufferHome::Import => false,
            BufferHome::Absent(chunk_idx) if !recorder.address_segments() => {
                // The chunk takes its bytes from guest memory at once, which lacks the
                // unfinished writes, so it stays on the import until they ran.
                let bytes = resident.chunk_range(id, chunk_idx);
                !self.may_lack_writes(&bytes)
            }
            BufferHome::Absent(chunk_idx) => {
                self.defer_arrival((id, chunk_idx));
                false
            }
        }
    }

    /// Queues the arrival of chunk `chunk`, as `(pool, chunk)`, unless it is queued.
    #[cold]
    pub(super) fn defer_arrival(&mut self, chunk: (u32, usize)) {
        if self.unit_homes() {
            return;
        }
        if let PoolBacking::Resident { resident, .. } = &mut self.backing
            && resident.join_arrivals(chunk)
        {
            self.arrivals.push(chunk);
        }
    }

    /// Whether chunks wait to arrive at the end of the command.
    #[inline]
    pub(crate) fn has_arrivals(&self) -> bool {
        !self.arrivals.is_empty()
    }

    /// Materializes the chunks the command wanted, after its work and before it is handed over:
    /// a copy in command order out of memory that shows the chunk's guest pages, after every
    /// GPU write recorded through it, gives each chunk its bytes. The binds that make the units
    /// show the chunks wait for that work (`send_deferred_binds`).
    #[cold]
    pub(crate) fn materialize_arrivals(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        // The copies read the reports in flight too.
        recorder.publish_reports();
        for chunk in std::mem::take(&mut self.arrivals) {
            let PoolBacking::Resident { resident, .. } = &mut self.backing else {
                return Ok(());
            };
            resident.leave_arrivals(chunk);
            let Some(bytes) = resident.arrival_bytes(chunk.0, chunk.1) else {
                continue;
            };
            let renderer = resident.renderer().clone();
            let sources = match self.unit_source(chunk.0, &bytes, &renderer, recorder)? {
                Some(source) => vec![(source, 0)],
                None => self.window_sources(&bytes, &renderer, recorder)?,
            };
            let unfinished = self.unfinished_writes(&bytes);
            let PoolBacking::Resident { resident, .. } = &mut self.backing else {
                unreachable!("the backing is resident");
            };
            if let Some(materialized) =
                resident.materialize_copied(chunk, sources, unfinished, recorder)?
            {
                self.generation += 1;
                self.chunk_materialized(materialized, recorder)?;
            }
        }
        Ok(())
    }

    /// The guest ranges of recorded GPU writes over `bytes` that may not have finished: all of
    /// `bytes` while a program that stores through addresses may still run, as the pages it
    /// writes are known once it finished.
    fn unfinished_writes(&self, bytes: &Range<u64>) -> Vec<Range<u64>> {
        if self.has_unfinished_store() {
            return vec![bytes.clone()];
        }
        let mut unfinished = self.gpu_writes.over(bytes);
        unfinished.extend(
            self.uniform_writes
                .iter()
                .map(|&(start, size, _)| start..start + size)
                .filter(|written| intersect(written, bytes)),
        );
        unfinished
    }

    /// The segment range of `bytes` of pool `id` after binding its units, when the pool is
    /// GPU-visible, so that its units show its bytes, and the bytes lie in a segment.
    fn unit_source(
        &mut self,
        id: u32,
        bytes: &Range<u64>,
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let visible = self.pools[id as usize]
            .as_ref()
            .is_some_and(|pool| pool.gpu_visible);
        if !visible || past_segment(bytes.start, bytes.end - bytes.start) {
            return Ok(None);
        }
        self.address_space(renderer, recorder)?;
        self.bind_for_use(units_over(bytes), recorder)?;
        self.address_space
            .as_mut()
            .expect("the address space started")
            .attended_range(bytes.start, bytes.end - bytes.start, recorder)
    }

    /// The pieces of the imports over `bytes`, with each one's offset in them, for a pool whose
    /// own units show nothing: a physical pool only virtual mappings reach. Each piece comes from
    /// the import that holds it, so the copy reads the memory the units and windows show.
    fn window_sources(
        &mut self,
        bytes: &Range<u64>,
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<Vec<(DriverRange, u64)>, HostDriverError> {
        self.address_space(renderer, recorder)?;
        let space = self
            .address_space
            .as_mut()
            .expect("the address space started");
        let mut sources = Vec::new();
        let mut at = bytes.start;
        while at < bytes.end {
            let piece = space
                .window_piece(&(at..at + 1), &self.memory, recorder)?
                .expect("an import holds the byte it is imported at");
            let end = bytes.end.min(piece.end);
            let source = DriverRange {
                buffer: piece.index,
                offset: piece.offset_of(at),
                size: end - at,
            };
            sources.push((source, at - bytes.start));
            at = end;
        }
        Ok(sources)
    }
}

/// Whether `start..start + size` ends past the segment of the stride it starts in.
fn past_segment(start: u64, size: u64) -> bool {
    (start & (SEGMENT_STRIDE - 1)) + size > SEGMENT_BYTES
}
