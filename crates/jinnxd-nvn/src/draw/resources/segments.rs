//! Uniform and storage words on a device with address segments. A binding's word is the range of
//! the bytes it reaches in their address segment, found by arithmetic while none of their units
//! needs attention. A binding over units that need it takes the slow path, which does the work
//! the attention stands for and clears it (`segment_buffer_range`), or reads a version where
//! updates waiting for their commit write the bytes a program reads. A kept word resolves again
//! once attention was set on its units since the stage read it (`attended_segment_words`). A storage buffer a program
//! only loads from has no word: the shader translates the address it computes, and the stage
//! attends the buffer's bytes in the same way (`attend_storage_addresses`).
use super::{
    BIND_STORAGE, BIND_UNIFORM, BufferBinding, GAME_STORAGE_BYTES, StorageBinding, StorageRange,
    StorageUse, VERSION_BYTES,
};
use crate::{
    draw::{DrawState, ResolvedRange, blocks::Dirty},
    images::{Access, WrittenBytes},
    pools::{Containment, PoolSpan, RangeAccess, Reported},
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_shader::device_address::SEGMENT_STRIDE;
use jinnxd_vulkan::driver::{DriverRange, DriverRecorder};

/// A uniform buffer's word on a device with address segments.
pub(super) enum SegmentUniform {
    /// The range of the bytes a program reads in their address segment, which holds `held` of
    /// them: fewer than the program reads where their pool ends before them.
    Range { range: DriverRange, held: u64 },
    /// A version of those bytes, which updates waiting for their commit write.
    Version(ResolvedRange),
    /// No bytes: no pool holds the buffer's address.
    Unheld,
}

/// Where a storage binding's size comes from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StorageSource {
    /// The binding's own size, cut at its pool's end.
    Bound(BufferBinding),
    /// The bytes inferred from an address a shader reads from a game uniform buffer.
    Inferred,
}

/// The pool span of the storage binding at a place of a stage's storage buffers, which stands
/// while its address, size and source and the pool generation stay the same; none for an
/// address no pool holds.
#[derive(Clone, Copy)]
pub(in crate::draw) struct StorageExtent {
    address: u64,
    size: u64,
    source: StorageSource,
    generation: u64,
    span: Option<PoolSpan>,
}

impl DrawState {
    /// Whether the device lays the GPU address space out as address segments.
    pub(super) fn has_address_segments(&self) -> bool {
        self.recorder
            .as_ref()
            .is_some_and(DriverRecorder::address_segments)
    }

    /// The bank words and storage of NVN stage `nvn` whose address segment ranges had attention
    /// set on them since the stage read them.
    pub(super) fn attended_segment_words(&mut self, nvn: usize) -> Dirty {
        let epoch = self.recording_epoch();
        let shadow = &mut self.blocks.stages[nvn];
        if shadow.read_epoch != epoch {
            shadow.read_epoch = epoch;
            let pools = &mut self.pools;
            shadow.for_each_segment_range(|range| pools.record_segment_read(range, epoch));
        }
        let now = self.pools.attention_stamp();
        let Some(since) = shadow.attention_since(now) else {
            return Dirty::NONE;
        };
        let pools = &self.pools;
        shadow.attended(|range| !pools.segment_unchanged_since(range, since))
    }

    /// The word of the `extent` bytes a program reads of a uniform buffer at `address`: their
    /// segment range, or a version; none where the range does not resolve through segments.
    pub(super) fn segment_uniform(
        &mut self,
        (address, extent): (u64, u64),
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<SegmentUniform>, HostDriverError> {
        let epoch = self.recording_epoch();
        match self.pools.segment_range((address, extent), epoch) {
            Some(range) => Ok(Some(SegmentUniform::Range {
                range,
                held: extent,
            })),
            None => self.attend_uniform((address, extent), context),
        }
    }

    /// The slow path of `segment_uniform`: no bytes for an address no pool holds, otherwise the
    /// read bytes up to their pool's end. They are a version where an update waiting for its
    /// commit writes them and they are few enough to copy, otherwise the segment range once the
    /// units are attended, which commits the updates over them.
    #[cold]
    fn attend_uniform(
        &mut self,
        (address, extent): (u64, u64),
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<SegmentUniform>, HostDriverError> {
        let Some(span) = self.pools.resolve_bound((address, extent), 1, BIND_UNIFORM) else {
            return Ok(Some(SegmentUniform::Unheld));
        };
        let held = span.size;
        if held <= VERSION_BYTES
            && self.pools.waiting_overlaps(address..address + held)
            && let Some(version) = self.uniform_version(span)?
        {
            return Ok(Some(SegmentUniform::Version(version)));
        }
        let range = self.segment_buffer_range(
            (address, held),
            Containment::Whole,
            RangeAccess::Read,
            BIND_UNIFORM,
            context,
        )?;
        Ok(range.map(|range| SegmentUniform::Range { range, held }))
    }

    /// A version of the bytes of `span`; none for bytes of a virtual range that lie in several
    /// pool runs, or that the CPU cannot know (`HostPools::version_base`).
    fn uniform_version(
        &mut self,
        span: PoolSpan,
    ) -> Result<Option<ResolvedRange>, HostDriverError> {
        if span.is_composite() {
            return Ok(None);
        }
        let (start, held) = span.storage();
        let Some(version) = self.version(start..start + held)? else {
            return Ok(None);
        };
        let generation = self.pools.version_generation();
        Ok(Some(ResolvedRange::new(
            version,
            (start, held),
            None,
            Some(generation),
            &self.pools,
        )))
    }

    /// The word of `binding`, the storage buffer at `place` of NVN stage `nvn`'s storage
    /// buffers: the segment range from its address aligned down to the host's storage
    /// alignment, or the range of `absent_storage` for no buffer; none where the range does not
    /// resolve through segments. A read binding whose units need no attention takes its range by
    /// arithmetic over its address and size. A written binding records its write in `writes`:
    /// the composite spans whose surfaces the draw refreshes, and whether it overlaps the
    /// indirect draw parameters.
    pub(super) fn segment_storage(
        &mut self,
        (nvn, place): (usize, usize),
        binding: &StorageBinding,
        access: Access,
        writes: (Option<StorageRange>, &mut Vec<PoolSpan>, &mut StorageUse),
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let Some(request) = self.storage_request(nvn, binding)? else {
            return self.absent_storage(access, context).map(Some);
        };
        if access == Access::Read {
            let reached = self.storage_reach(request);
            let epoch = self.recording_epoch();
            if let Some(range) = self.pools.segment_range(reached, epoch) {
                self.blocks.stages[nvn].storage_ranges.push(reached);
                return Ok(Some(range));
            }
        }
        self.resolve_segment_storage((nvn, place), request, access, writes, context)
    }

    /// The slow path of `segment_storage`: the range of the binding's pool span, cut at its
    /// pool's end, once its units are attended, and the bookkeeping of a written binding.
    fn resolve_segment_storage(
        &mut self,
        (nvn, place): (usize, usize),
        (address, size, source): (u64, u64, StorageSource),
        access: Access,
        writes: (Option<StorageRange>, &mut Vec<PoolSpan>, &mut StorageUse),
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let Some(span) = self.storage_extent((nvn, place), (address, size), source)? else {
            return self.absent_storage(access, context).map(Some);
        };
        let prefix = address % self.storage_alignment;
        let reached = (address - prefix, span.size);
        let mut reported = Reported::Whole;
        if access == Access::Written {
            let span = span.suffix(prefix);
            let written = match source {
                StorageSource::Bound(_) => WrittenBytes::Bound(span.start, span.size),
                StorageSource::Inferred => WrittenBytes::Inferred(span.start, span.size),
            };
            reported = self.save_under_storage_write((nvn, place), (span, written), writes.1)?;
        }
        let Some(range) = self.segment_buffer_range(
            reached,
            Containment::Whole,
            RangeAccess::Read,
            BIND_STORAGE,
            context,
        )?
        else {
            return Ok(None);
        };
        self.blocks.stages[nvn].storage_ranges.push(reached);
        if access == Access::Written {
            self.segment_storage_written((span.suffix(prefix), reported), writes)?;
        }
        Ok(Some(range))
    }

    /// The address of `binding`, a storage buffer of NVN stage `nvn`, the bytes it reaches from
    /// there and where that size comes from; none for no buffer.
    fn storage_request(
        &mut self,
        nvn: usize,
        binding: &StorageBinding,
    ) -> Result<Option<(u64, u64, StorageSource)>, HostDriverError> {
        Ok(match *binding {
            StorageBinding::Driver {
                binding,
                span: Some((address, size)),
                ..
            } => Some((address, size, StorageSource::Bound(binding))),
            StorageBinding::Driver { span: None, .. } => None,
            StorageBinding::Game { binding, offset } => self
                .game_storage_address(nvn, binding, offset)?
                .map(|address| (address, GAME_STORAGE_BYTES, StorageSource::Inferred)),
        })
    }

    /// The bytes a storage buffer at `address` reaches over `size` bytes, from the host's
    /// storage alignment below the address, before any cut at its pool's end.
    fn storage_reach(&self, (address, size, _): (u64, u64, StorageSource)) -> (u64, u64) {
        let prefix = address % self.storage_alignment;
        (address - prefix, size + prefix)
    }

    /// Attends the bytes of the storage buffers NVN stage `nvn` loads through addresses
    /// (`metadata.storage_addresses`), so that each load reads them in command order, and
    /// keeps their ranges for attention set on them later. The ranges are cut at each segment
    /// stride, where the shader's translation moves to the next segment. Loads through an
    /// address take no ordering against reports in flight, as on the console short of the
    /// game's barrier; the waiting updates over their bytes are committed.
    pub(super) fn attend_storage_addresses(
        &mut self,
        nvn: usize,
        metadata: &jinnxd_shader::spirv::ShaderMetadata,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let first_place = metadata.storage_buffers.len();
        for (index, address) in metadata.storage_addresses.iter().enumerate() {
            let binding = self.storage_binding(
                nvn,
                (address.constant_buffer_slot, address.constant_buffer_offset),
                false,
            )?;
            let Some(request) = self.storage_request(nvn, &binding)? else {
                continue;
            };
            let reached = self.storage_reach(request);
            if !self.storage_address_ready(nvn, reached) {
                self.attend_storage_address((nvn, first_place + index), request, context)?;
            }
        }
        Ok(())
    }

    /// Keeps the stride pieces of `reached`, the bytes of a storage buffer NVN stage `nvn`
    /// loads through an address, when none of their units needs attention.
    fn storage_address_ready(&mut self, nvn: usize, reached: (u64, u64)) -> bool {
        let epoch = self.recording_epoch();
        if !stride_pieces(reached).all(|piece| self.pools.segment_range(piece, epoch).is_some()) {
            return false;
        }
        let ranges = &mut self.blocks.stages[nvn].storage_ranges;
        ranges.extend(stride_pieces(reached));
        true
    }

    /// The slow path of `attend_storage_addresses` for the storage buffer at `place` of NVN
    /// stage `nvn`'s storage buffers and addresses: a piece whose units need attention only
    /// for waiting updates and reports in flight passes them after the updates over its bytes
    /// are committed; any other piece, cut at its pool's end, has its units attended. Pieces
    /// past that end, which no pool holds, are not attended.
    #[cold]
    fn attend_storage_address(
        &mut self,
        (nvn, place): (usize, usize),
        request @ (address, size, source): (u64, u64, StorageSource),
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let reached = self.storage_reach(request);
        let epoch = self.recording_epoch();
        let mut held = None;
        for piece in stride_pieces(reached) {
            if self.pools.segment_range(piece, epoch).is_some() {
                self.blocks.stages[nvn].storage_ranges.push(piece);
                continue;
            }
            if self.pools.only_passable(piece) {
                let recorder = self.recorder.as_mut().expect("an active executor");
                self.pools.pass_units(piece, RangeAccess::Read, recorder)?;
                self.blocks.stages[nvn].storage_ranges.push(piece);
                continue;
            }
            let end = match held {
                Some(end) => end,
                None => {
                    let span = self.storage_extent((nvn, place), (address, size), source)?;
                    let end = span.map_or(reached.0, |span| reached.0 + span.size);
                    *held.insert(end)
                }
            };
            let cut = (piece.0, end.saturating_sub(piece.0).min(piece.1));
            if cut.1 == 0 {
                continue;
            }
            self.segment_buffer_range(
                cut,
                Containment::Whole,
                RangeAccess::Read,
                BIND_STORAGE,
                context,
            )?;
            self.blocks.stages[nvn].storage_ranges.push(cut);
        }
        Ok(())
    }

    /// The pool span of the storage binding at `place` of NVN stage `nvn` at `address`, reaching
    /// `size` bytes from `source`, from the host's storage alignment below the address.
    fn storage_extent(
        &mut self,
        (nvn, place): (usize, usize),
        (address, size): (u64, u64),
        source: StorageSource,
    ) -> Result<Option<PoolSpan>, HostDriverError> {
        let generation = self.pools.generation();
        if let Some(kept) = self.storage_extents[nvn].get(place).copied().flatten()
            && (kept.address, kept.size, kept.source, kept.generation)
                == (address, size, source, generation)
        {
            return Ok(kept.span);
        }
        let alignment = self.storage_alignment;
        let span = match source {
            StorageSource::Bound(_) => {
                self.pools
                    .resolve_bound((address, size), alignment, BIND_STORAGE)
            }
            StorageSource::Inferred => {
                self.pools
                    .inferred_storage((address, size), alignment, BIND_STORAGE)
            }
        };
        if span.is_none()
            && let StorageSource::Bound(binding) = source
        {
            self.warn_unheld(nvn, binding, (address, size));
        }
        if let Some(kept) = self.storage_extents[nvn].get_mut(place) {
            *kept = Some(StorageExtent {
                address,
                size,
                source,
                generation,
                span,
            });
        }
        Ok(span)
    }

    /// Records a shader's write through a segment range to `written`: reports and conditions over
    /// its bytes, the pools' GPU-written bytes of each run, a composite span's surfaces, and
    /// whether it overlaps the indirect draw parameters.
    fn segment_storage_written(
        &mut self,
        (written, reported): (PoolSpan, Reported),
        (draw_parameters, buffer_writes, used): (
            Option<StorageRange>,
            &mut Vec<PoolSpan>,
            &mut StorageUse,
        ),
    ) -> Result<(), HostDriverError> {
        self.note_buffer_write(written)?;
        let mut cursor = 0;
        while let Some(run) = self.pools.next_buffer_segment(written, &mut cursor) {
            let recorder = self.recorder.as_mut().expect("an active executor");
            self.pools
                .gpu_written_in_pool(run.id, run.storage(), reported, recorder)?;
        }
        if written.is_composite() {
            buffer_writes.push(written);
        }
        used.parameters_written |= draw_parameters
            .is_some_and(|parameters| self.pools.buffer_spans_overlap(written, parameters.span));
        Ok(())
    }
}

/// The pieces of `(start, size)` cut at each segment stride.
fn stride_pieces((start, size): (u64, u64)) -> impl Iterator<Item = (u64, u64)> {
    let end = start + size;
    std::iter::successors(Some(start), |&at| Some((at | (SEGMENT_STRIDE - 1)) + 1))
        .take_while(move |&at| at < end)
        .map(move |at| (at, end.min((at | (SEGMENT_STRIDE - 1)) + 1) - at))
}
