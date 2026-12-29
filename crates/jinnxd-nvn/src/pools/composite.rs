//! One host buffer for a virtual range that spans separate runs or holes.
use super::{HostPools, PoolSpan, RangeAccess, Reported, resident, windows};
use crate::{unsupported::unsupported, virtual_pools::MAPPING_UNIT};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::{
    driver::{BufferIndex, DriverRange, DriverRecorder, SparseBufferBinding},
    gal::OwnedBuffer,
};
use std::{collections::HashMap, ops::Range};

/// Device views of the executor's virtual mappings. Each view represents one immutable
/// version of a span, so commands already submitted can retain it across a remap.
#[derive(Default)]
pub(super) struct Views {
    views: HashMap<ViewKey, View>,
    zero: Option<DriverRange>,
    discard: Option<DriverRange>,
    scatter: Vec<(DriverRange, DriverRange)>,
    /// The parts of the view being placed, reused so placement neither allocates nor looks
    /// the view up again per part.
    placing: Vec<Part>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ViewKey {
    start: u64,
    end: u64,
    written: bool,
}

struct View {
    range: DriverRange,
    parts: Vec<Part>,
    backing: ViewBacking,
    has_holes: bool,
}

/// How a view reaches the mapped storage.
enum ViewBacking {
    /// A sparse buffer whose ranges alias the mapped runs' imports.
    Sparse,
    /// A device buffer that copies the mapped runs in before each use and out after a write.
    /// It serves the views the alias cannot hold: on devices whose startup probe of an imported
    /// sparse bind fails, and on any device for a view past the alias's maximum size or whose
    /// runs cannot be imported on mapping boundaries.
    Scratch,
}

#[derive(Clone, Copy)]
struct Part {
    start: u64,
    size: u64,
    source: Option<Source>,
}

#[derive(Clone, Copy)]
struct Source {
    storage: u64,
    range: DriverRange,
}

/// The read view key over the mapping units of `span`; none past the address space.
fn shared_key(span: PoolSpan) -> Option<ViewKey> {
    let end = span
        .start
        .checked_add(span.size.max(1))?
        .checked_next_multiple_of(MAPPING_UNIT)?;
    Some(ViewKey {
        start: span.start & !(MAPPING_UNIT - 1),
        end,
        written: false,
    })
}

fn subrange(range: DriverRange, offset: u64, size: u64) -> DriverRange {
    DriverRange {
        offset: range.offset + offset,
        size,
        ..range
    }
}

impl Views {
    pub(super) fn invalidate(
        &mut self,
        changed: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> bool {
        let mut affected = false;
        self.views.retain(|key, view| {
            if key.start < changed.end && changed.start < key.end {
                recorder.release_buffer(view.range.buffer);
                affected = true;
                false
            } else {
                true
            }
        });
        affected
    }

    pub(super) fn retire_source(&mut self, buffer: BufferIndex, recorder: &mut DriverRecorder) {
        self.views.retain(|_, view| {
            let retired = view.parts.iter().any(|part| {
                part.source
                    .is_some_and(|source| source.range.buffer == buffer)
            });
            if retired {
                recorder.release_buffer(view.range.buffer);
            }
            !retired
        });
    }

    pub(super) fn retire_storage(&mut self, ranges: &[Range<u64>], recorder: &mut DriverRecorder) {
        self.views.retain(|_, view| {
            let retired = view.parts.iter().any(|part| {
                part.source.is_some_and(|source| {
                    ranges.iter().any(|range| {
                        source.storage < range.end && range.start < source.storage + part.size
                    })
                })
            });
            if retired {
                recorder.release_buffer(view.range.buffer);
            }
            !retired
        });
    }

    /// The existing view that places `span`: the shared one when it has no holes, else the
    /// one for the access.
    fn view_key(&self, shared: ViewKey, written: bool) -> Option<ViewKey> {
        if self.views.get(&shared).is_some_and(|view| !view.has_holes) {
            return Some(shared);
        }
        let key = ViewKey { written, ..shared };
        self.views.contains_key(&key).then_some(key)
    }

    fn hole(
        &mut self,
        written: bool,
        memory: HoleMemory,
        recorder: &mut DriverRecorder,
    ) -> Result<DriverRange, HostDriverError> {
        let slot = if written {
            &mut self.discard
        } else {
            &mut self.zero
        };
        if let Some(block) = slot {
            return Ok(*block);
        }
        let block = match memory {
            HoleMemory::Native => recorder.native_sparse_hole_buffer(MAPPING_UNIT)?,
            HoleMemory::Imported => recorder.sparse_hole_buffer(MAPPING_UNIT)?,
        };
        recorder.fill_buffer(&block, 0);
        Ok(*slot.insert(block))
    }
}

/// The memory a hole block of a composite view is made of: it matches the memory the
/// view's other bindings alias.
#[derive(Clone, Copy)]
enum HoleMemory {
    /// Native sparse memory, beside resident chunks.
    Native,
    /// Imported memory, beside import windows.
    Imported,
}

impl HostPools {
    /// A contiguous mapping takes the physical path. The first hole or break selects a view,
    /// as does a run that one import cannot hold; `entry` names the request.
    pub(super) fn virtual_span(&self, start: u64, size: u64, entry: &'static str) -> PoolSpan {
        let span = PoolSpan {
            id: None,
            start,
            size,
        };
        let mut cursor = 0;
        let checked = size.max(1);
        match self.next_buffer_segment(span.with_size(checked), &mut cursor) {
            Some(segment) if segment.size == checked => {
                let id = segment.id.expect("a mapped segment");
                let pool = self.pools[id as usize].as_ref().expect("a mapped pool");
                let range = segment.start..segment.start + checked;
                let viewed = shared_key(span).is_some_and(|shared| {
                    self.composite.views.contains_key(&shared)
                        || self.composite.views.contains_key(&ViewKey {
                            written: true,
                            ..shared
                        })
                });
                let direct = if let Some(import) = self.imported_access() {
                    size <= windows::WINDOW_BYTES
                        && (self.windows_find(&range).is_some()
                            || (!viewed
                                && windows::can_import(
                                    &range,
                                    &pool.storage(),
                                    entry,
                                    &self.memory,
                                    import,
                                )))
                } else {
                    let first_chunk = (range.start - pool.storage) / resident::CHUNK_BYTES;
                    let last_chunk = (range.end - 1 - pool.storage) / resident::CHUNK_BYTES;
                    !viewed && size <= resident::CHUNK_BYTES && first_chunk == last_chunk
                };
                if direct {
                    segment.with_size(size)
                } else {
                    span
                }
            }
            _ => span,
        }
    }

    /// Advances from `cursor` to the end of the next mapped run. The cursor is relative to
    /// the virtual span, so the returned run starts at `cursor - run.size` after the call.
    pub(crate) fn next_buffer_segment(&self, span: PoolSpan, cursor: &mut u64) -> Option<PoolSpan> {
        if *cursor >= span.size {
            return None;
        }
        if span.id.is_some() {
            *cursor = span.size;
            return Some(span);
        }
        let start = span.start + *cursor;
        let end = span.start.saturating_add(span.size);
        let unit = start & !(MAPPING_UNIT - 1);
        let units = &self.virtual_addresses;
        let first = units.partition_point(|&(gpu, _)| gpu < unit);
        let &(gpu, backing) = units.get(first)?;
        let mapped_start = start.max(gpu);
        if mapped_start >= end {
            return None;
        }
        let mut mapped_end = gpu + MAPPING_UNIT;
        for &(next_gpu, next) in &units[first + 1..] {
            if mapped_end >= end
                || mapped_end != next_gpu
                || backing.pool != next.pool
                || backing.address + (mapped_end - gpu) != next.address
            {
                break;
            }
            mapped_end += MAPPING_UNIT;
        }
        let mapped_end = mapped_end.min(end);
        *cursor = mapped_end - span.start;
        Some(PoolSpan::physical(
            backing.pool,
            backing.address + (mapped_start - gpu),
            mapped_end - mapped_start,
        ))
    }

    pub(crate) fn buffer_spans_overlap(&self, first: PoolSpan, second: PoolSpan) -> bool {
        let mut first_cursor = 0;
        while let Some(first) = self.next_buffer_segment(first, &mut first_cursor) {
            let mut second_cursor = 0;
            while let Some(second) = self.next_buffer_segment(second, &mut second_cursor) {
                if first.start < second.start + second.size
                    && second.start < first.start + first.size
                {
                    return true;
                }
            }
        }
        false
    }

    #[cold]
    fn create_view(
        &mut self,
        key: ViewKey,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<View, HostDriverError> {
        let size = key.end - key.start;
        let span = PoolSpan {
            id: None,
            start: key.start,
            size,
        };
        let mut parts = Vec::new();
        let mut cursor = 0;
        let mut next = key.start;
        while let Some(segment) = self.next_buffer_segment(span, &mut cursor) {
            let mut start = key.start + cursor - segment.size;
            if next < start {
                parts.push(Part {
                    start: next,
                    size: start - next,
                    source: None,
                });
            }
            let mut storage = segment.start;
            let end = key.start + cursor;
            let id = segment.id.expect("a mapped run");
            while start < end {
                let range = self.place_physical_subspan(
                    id,
                    storage,
                    end - start,
                    entry,
                    recorder,
                    context.gal(),
                )?;
                let size = range.size;
                parts.push(Part {
                    start,
                    size,
                    source: Some(Source { storage, range }),
                });
                start += size;
                storage += size;
            }
            next = end;
        }
        if next < key.end {
            parts.push(Part {
                start: next,
                size: key.end - next,
                source: None,
            });
        }
        let has_holes = parts.iter().any(|part| part.source.is_none());
        let sparse_alignment = if self.is_resident() {
            context.gal().device().sparse_native_alignment()
        } else {
            context.gal().device().sparse_import_alignment()
        };
        if let Some(alignment) = sparse_alignment
            && let Some(range) = self.create_sparse(key, &parts, alignment, recorder, context)?
        {
            return Ok(View {
                range,
                parts,
                backing: ViewBacking::Sparse,
                has_holes,
            });
        }
        let range = recorder.device_transfer_buffer(size);
        Ok(View {
            range,
            parts,
            backing: ViewBacking::Scratch,
            has_holes,
        })
    }

    fn create_sparse(
        &mut self,
        key: ViewKey,
        parts: &[Part],
        alignment: u64,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let mut bindings = Vec::new();
        let rebase = parts.iter().any(|part| {
            part.source.is_some_and(|source| {
                !source.range.offset.is_multiple_of(alignment)
                    || !part.size.is_multiple_of(alignment)
                    || !(part.start - key.start).is_multiple_of(alignment)
            })
        });
        if self.is_resident() && rebase {
            return Ok(None);
        }
        if !rebase {
            for part in parts {
                let offset = part.start - key.start;
                if let Some(source) = part.source {
                    bindings.push(SparseBufferBinding {
                        destination_offset: offset,
                        source: source.range,
                    });
                } else {
                    self.sparse_hole(key, offset..offset + part.size, &mut bindings, recorder)?;
                }
            }
            return Ok(recorder.sparse_buffer(key.end - key.start, bindings)?);
        }
        let mut windows = Vec::new();
        let result = self.bind_rebased(key, &mut bindings, &mut windows, recorder, context);
        for (owner, range) in windows {
            recorder.release_buffer(range.buffer);
            owner.dispose()?;
        }
        result
    }

    /// Builds source imports on mapping boundaries when an ordinary window would shift a
    /// mapped unit's native offset. The sparse alias captures their allocations.
    fn bind_rebased(
        &mut self,
        key: ViewKey,
        bindings: &mut Vec<SparseBufferBinding>,
        windows: &mut Vec<(OwnedBuffer, DriverRange)>,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let span = PoolSpan {
            id: None,
            start: key.start,
            size: key.end - key.start,
        };
        let mut next = 0;
        let mut cursor = 0;
        while let Some(part) = self.next_buffer_segment(span, &mut cursor) {
            let offset = cursor - part.size;
            self.sparse_hole(key, next..offset, bindings, recorder)?;
            let mut at = offset;
            let mut start = part.start;
            while at < cursor {
                let size = (cursor - at).min(windows::WINDOW_BYTES);
                let Some(source) = windows::import_alias_source(
                    start..start + size,
                    &self.memory,
                    recorder,
                    context,
                )?
                else {
                    return Ok(None);
                };
                bindings.push(SparseBufferBinding {
                    destination_offset: at,
                    source: source.1,
                });
                windows.push(source);
                at += size;
                start += size;
            }
            next = cursor;
        }
        self.sparse_hole(key, next..span.size, bindings, recorder)?;
        Ok(recorder.sparse_buffer(span.size, std::mem::take(bindings))?)
    }

    fn sparse_hole(
        &mut self,
        key: ViewKey,
        offsets: Range<u64>,
        bindings: &mut Vec<SparseBufferBinding>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if !offsets.is_empty() {
            let memory = if self.is_resident() {
                HoleMemory::Native
            } else {
                HoleMemory::Imported
            };
            let source = self.composite.hole(key.written, memory, recorder)?;
            bindings.extend(
                offsets
                    .step_by(MAPPING_UNIT as usize)
                    .map(|destination_offset| SparseBufferBinding {
                        destination_offset,
                        source,
                    }),
            );
        }
        Ok(())
    }

    /// Places the view and orders accesses against each mapped physical run. Scratch reads
    /// begin with gathered storage, and scratch writes scatter after the command.
    pub(super) fn place_composite(
        &mut self,
        span: PoolSpan,
        access: RangeAccess,
        write_prefix: u64,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        let written = access.is_written();
        let shared = shared_key(span)
            .ok_or_else(|| unsupported(entry, "a virtual range exceeding the host buffer size"))?;
        let key = match self.composite.view_key(shared, written) {
            Some(key) => key,
            None => self.add_view(ViewKey { written, ..shared }, entry, recorder, context)?,
        };
        let view = &self.composite.views[&key];
        let range = view.range;
        let sparse = matches!(view.backing, ViewBacking::Sparse);
        let mut parts = std::mem::take(&mut self.composite.placing);
        parts.clear();
        parts.extend_from_slice(&view.parts);
        let mut clear_discard = false;
        for part in &parts {
            let start = span.start.max(part.start);
            let end = (span.start + span.size).min(part.start + part.size);
            if start >= end {
                continue;
            }
            let size = end - start;
            if let Some(source) = part.source {
                let part_offset = start - part.start;
                let storage = source.storage + part_offset;
                self.access_storage((storage, size), RangeAccess::Read, recorder)?;
                let skip = (span.start + write_prefix).saturating_sub(start);
                if written && skip < size {
                    self.access_storage(
                        (storage + skip, size - skip),
                        RangeAccess::Written(Reported::Whole),
                        recorder,
                    )?;
                }
                if !sparse {
                    let source = subrange(source.range, part_offset, size);
                    let scratch = subrange(range, start - key.start, size);
                    recorder.copy_buffer(source, &scratch);
                    if written && skip < size {
                        let count = size - skip;
                        self.composite.scatter.push((
                            subrange(scratch, skip, count),
                            subrange(source, skip, count),
                        ));
                    }
                }
            } else if sparse {
                clear_discard |= written;
            } else {
                let hole = subrange(range, part.start - key.start, part.size);
                recorder.fill_buffer(&hole, 0);
            }
        }
        self.composite.placing = parts;
        if clear_discard {
            recorder.fill_buffer(&self.composite.discard.expect("a writable sparse hole"), 0);
            recorder.barrier();
        }
        Ok(subrange(range, span.start - key.start, span.size))
    }

    /// Creates the view for `key` and returns the key it is kept under: the shared one when
    /// it has no holes.
    #[cold]
    fn add_view(
        &mut self,
        key: ViewKey,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<ViewKey, HostDriverError> {
        let view = self.create_view(key, entry, recorder, context)?;
        let key = match view.has_holes {
            true => key,
            false => ViewKey {
                written: false,
                ..key
            },
        };
        self.composite.views.insert(key, view);
        Ok(key)
    }

    /// Whether reads of `span` go through a scratch copy gathered at each placement, which a
    /// binding cannot keep: false for a sparse alias of the mapped storage, which can.
    pub(crate) fn gathers(&self, span: PoolSpan) -> bool {
        shared_key(span)
            .and_then(|shared| self.composite.views.get(&shared))
            .is_some_and(|view| matches!(view.backing, ViewBacking::Scratch))
    }

    pub(crate) fn finish_buffer_writes(&mut self, recorder: &mut DriverRecorder) {
        for (source, destination) in self.composite.scatter.drain(..) {
            recorder.copy_buffer(source, &destination);
        }
    }
}
