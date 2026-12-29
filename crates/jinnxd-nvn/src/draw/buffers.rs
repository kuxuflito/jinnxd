//! Buffer commands hand their mapped physical spans to image and report tracking.
use super::DrawState;
use crate::{
    images::{Access, WrittenBytes},
    pools::{Containment, NewPool, PoolSpan, RangeAccess, Reported},
    reports::ReportWord,
    virtual_pools::{self, AddressMapping},
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;
use jinnxd_vulkan::driver::DriverRange;

impl DrawState {
    pub(crate) fn add_buffer_pool(&mut self, pool: NewPool) -> Result<(), HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.pools.add(pool, recorder)
    }

    pub(crate) fn map_buffer_storage(
        &mut self,
        mappings: &[AddressMapping],
    ) -> Result<(), HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.pools.map_virtual(mappings, recorder)
    }

    pub(crate) fn address_virtual_pool(&mut self, start: u64) -> Result<(), HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.pools.address_virtual_pool(start, recorder)
    }

    pub(crate) fn save_buffer_storage(&mut self, span: PoolSpan) -> Result<(), HostDriverError> {
        if !span.is_composite() {
            return self.save_rendered_storage(span.storage());
        }
        let mut cursor = 0;
        while let Some(segment) = self.pools.next_buffer_segment(span, &mut cursor) {
            self.save_rendered_storage(segment.storage())?;
        }
        Ok(())
    }

    /// Saves the rendered texels under the bytes the storage buffer at `place` of NVN stage `nvn`'s
    /// storage buffers writes, `written` from the start of the physical `span`, and has the draw
    /// refresh the surfaces there after it: their bytes join `buffer_writes`. Where no surface
    /// shares the bytes, this compares the kept check. The runs of a composite span are saved
    /// where the span is gathered or its units attended. Returns how much of the write the draw
    /// reports to the images.
    #[inline]
    pub(super) fn save_under_storage_write(
        &mut self,
        (nvn, place): (usize, usize),
        (span, written): (PoolSpan, WrittenBytes),
        buffer_writes: &mut Vec<PoolSpan>,
    ) -> Result<Reported, HostDriverError> {
        if span.is_composite() {
            return Ok(Reported::Whole);
        }
        let mut unkept = None;
        let kept = self.storage_claims[nvn].get_mut(place);
        let kept = kept.unwrap_or(&mut unkept);
        let shared = self.images.shared_storage(written, kept);
        if let Some(shared @ (_, size)) = shared {
            buffer_writes.push(span.with_size(size));
            self.save_rendered_storage(shared)?;
        }
        let WrittenBytes::Inferred(start, size) = written else {
            return Ok(Reported::Whole);
        };
        let end = shared.map_or(start, |(start, size)| start + size);
        Ok(if end == start + size {
            Reported::Whole
        } else {
            Reported::Before(end)
        })
    }

    /// Saves the rendered texels under a report's bytes, unless nothing claims their page.
    pub(crate) fn save_report_storage(&mut self, span: PoolSpan) -> Result<(), HostDriverError> {
        if self.report_storage_unclaimed(span) {
            return Ok(());
        }
        self.save_buffer_storage(span)
    }

    /// Refreshes the surfaces over a report's bytes, unless nothing claims their page.
    pub(crate) fn report_storage_written(
        &mut self,
        span: PoolSpan,
        entry: &'static str,
    ) -> Result<(), HostDriverError> {
        if self.report_storage_unclaimed(span) {
            return Ok(());
        }
        self.buffer_storage_written(span, entry)
    }

    fn report_storage_unclaimed(&mut self, span: PoolSpan) -> bool {
        !span.is_composite() && self.images.storage_unclaimed(span.storage())
    }

    pub(crate) fn read_buffer_storage(&mut self, span: PoolSpan) {
        if !span.is_composite() {
            return self.gpu_reads(span.start, span.size);
        }
        let mut cursor = 0;
        while let Some(segment) = self.pools.next_buffer_segment(span, &mut cursor) {
            self.gpu_reads(segment.start, segment.size);
        }
    }

    pub(super) fn note_buffer_write(&mut self, span: PoolSpan) -> Result<(), HostDriverError> {
        if !span.is_composite() {
            return self.gpu_writes(span.start, span.size);
        }
        let mut cursor = 0;
        while let Some(segment) = self.pools.next_buffer_segment(span, &mut cursor) {
            self.gpu_writes(segment.start, segment.size)?;
        }
        Ok(())
    }

    pub(super) fn finish_buffer_writes(&mut self) {
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.pools.finish_buffer_writes(recorder);
    }

    pub(crate) fn buffer_storage_written(
        &mut self,
        span: PoolSpan,
        entry: &'static str,
    ) -> Result<(), HostDriverError> {
        if !span.is_composite() {
            return self.storage_written(span.storage(), entry);
        }
        self.finish_buffer_writes();
        let mut cursor = 0;
        while let Some(segment) = self.pools.next_buffer_segment(span, &mut cursor) {
            if self.images.has_native_storage(segment.start, segment.size) {
                self.gpu_reads(segment.start, segment.size);
            }
            self.storage_written(segment.storage(), entry)?;
        }
        Ok(())
    }

    pub(crate) fn record_buffer_report(&mut self, span: PoolSpan, report: u64, word: ReportWord) {
        if span.is_composite() {
            // The report's words can land in different pools, or be dropped. Publish the
            // command itself before scatter or readers can observe any of those words.
            self.recorder().publish_reports();
        } else {
            self.report(span.start, report, word);
        }
    }

    /// The range of a transfer's GPU `bytes`, which the pools resolve to `span`: in its address
    /// segment, or else placed through the pools.
    pub(crate) fn transfer_range(
        &mut self,
        (bytes, span): ((u64, u64), PoolSpan),
        access: Access,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        if let Some(range) =
            self.segment_buffer_range(bytes, Containment::Whole, access.into(), entry, context)?
        {
            return Ok(range);
        }
        self.place_buffer(span, access.into(), entry, context)
    }

    /// The range of `span`, a vertex, index, indirect or transfer use of `(address, size)`, in
    /// its address segment; none where ranges do not resolve through segments, which the
    /// caller then resolves through the pools.
    #[inline]
    pub(crate) fn segment_buffer_range(
        &mut self,
        span: (u64, u64),
        containment: Containment,
        access: RangeAccess,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let epoch = self.recorder.as_ref().map_or(0, |r| r.epoch());
        let range = match self.pools.segment_range(span, epoch) {
            Some(range) => range,
            None => match self.attend_segment_units(span, (containment, access), entry, context)? {
                Some(range) => range,
                None => return Ok(None),
            },
        };
        if access.is_written() {
            self.segment_written(span, entry)?;
        }
        Ok(Some(range))
    }

    /// Records a write through a segment range to `(address, size)` in each physical run it
    /// reaches: reports and conditions over the bytes, and the pools' GPU-written pages.
    fn segment_written(
        &mut self,
        (address, size): (u64, u64),
        entry: &'static str,
    ) -> Result<(), HostDriverError> {
        if !virtual_pools::WINDOW.contains(&address) {
            self.gpu_writes(address, size)?;
            let recorder = self.recorder.as_mut().expect("an active executor");
            return self.pools.access_storage(
                (address, size),
                RangeAccess::Written(Reported::Whole),
                recorder,
            );
        }
        let span = self.pools.resolve_range((address, size), 1, entry)?;
        self.note_buffer_write(span)?;
        let mut cursor = 0;
        while let Some(run) = self.pools.next_buffer_segment(span, &mut cursor) {
            if run.id.is_some() {
                let recorder = self.recorder.as_mut().expect("an active executor");
                self.pools.access_storage(
                    run.storage(),
                    RangeAccess::Written(Reported::Whole),
                    recorder,
                )?;
            }
        }
        Ok(())
    }

    /// The slow path of a segment range whose units need attention: publishes the reports in
    /// flight the range overlaps, and lets it pass where its units need attention only for
    /// waiting updates and reports in flight. Otherwise it saves the rendered texels a virtual
    /// range's mappings show before the pools attend the units. Either way the waiting updates
    /// over the range are committed unless `access` reads beside them.
    #[cold]
    fn attend_segment_units(
        &mut self,
        (address, size): (u64, u64),
        (containment, access): (Containment, RangeAccess),
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        if !self.recorder().address_segments() {
            return Ok(None);
        }
        let virtual_range = virtual_pools::WINDOW.contains(&address);
        if virtual_range {
            let read = self.pools.resolve_range((address, size.max(1)), 1, entry)?;
            self.read_buffer_storage(read);
        } else {
            self.gpu_reads(address, size.max(1));
        }
        if self.pools.only_passable((address, size)) {
            let recorder = self.recorder.as_mut().expect("an active executor");
            return self.pools.pass_units((address, size), access, recorder);
        }
        let renderer = &**context.gal();
        if virtual_range {
            // The work covers the whole units, whose bits the pools clear after it.
            let first = address & !(SEGMENT_UNIT_BYTES - 1);
            let end = (address + size.max(1)).next_multiple_of(SEGMENT_UNIT_BYTES);
            let extent = self.pools.resolve_range((first, end - first), 1, entry)?;
            self.save_buffer_storage(extent)?;
            let recorder = self.recorder.as_mut().expect("an active executor");
            return self.pools.attend_virtual_units(
                (address, size),
                (extent, access),
                renderer,
                recorder,
            );
        }
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.pools.attend_units(
            (address, size),
            (containment, access),
            entry,
            renderer,
            recorder,
        )
    }
}
