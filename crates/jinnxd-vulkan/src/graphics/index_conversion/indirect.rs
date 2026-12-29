use super::{
    BufferRange, ConvertedIndirectIndices, DRAW_COUNT_WINDOW, DescriptorElement, DispatchCommand,
    HelperCommands, INDEX_PARAMETER_BYTES, INDIRECT_PARAMETER_WORDS, IndexConversions,
    IndirectIndexRequest, OutputBuffer,
    cache::{self, Key, Slot},
    dispatch,
};
use crate::{Error, Result, graphics::RenderAccess};
use std::sync::Arc;

impl IndexConversions {
    /// Indirect and count conversions publish their cache entries only after
    /// the conversion records, as direct conversions do. A cached conversion
    /// is returned as it is until a write to its sources invalidates it.
    pub(crate) fn convert_indirect(
        &mut self,
        commands: &mut dyn HelperCommands,
        request: IndirectIndexRequest,
    ) -> Result<ConvertedIndirectIndices> {
        let count = self.validate(
            commands.device(),
            &request.indices,
            request.index_width,
            request.primitive_restart,
        )?;
        let phases = match request.pattern {
            super::IndexPattern::LineLoop
            | super::IndexPattern::TriangleFan
            | super::IndexPattern::TriangleFanFirst
                if request.max_count > 1 =>
            {
                return Err(Error::Unsupported(
                    "indirect multi-draw conversion of line loops or triangle fans",
                ));
            }
            pattern => pattern.shape().stride.min(request.max_count.max(1)),
        };
        let capacity = self
            .capacity(request.pattern, count)?
            .checked_mul(phases)
            .filter(|capacity| {
                u64::from(*capacity) * 4 <= u64::from(self.device.limits().max_storage_buffer_range)
            })
            .ok_or(Error::DeviceLimit(
                "converted indirect index alignment phases",
            ))?;
        self.validate_indirect_request(&request)?;
        if request.max_count == 0 {
            // No draw reads indices. Bind an uninitialized four-byte index
            // buffer without dispatching or changing any cache table.
            let empty = self.output(OutputBuffer::Indices, &request.indices, 4)?;
            return Ok(ConvertedIndirectIndices {
                indices: empty,
                commands: request.commands,
            });
        }
        let mut cached = commands.render_access().map(|access| {
            let layout = cache::IndirectLayout::of(&request);
            let index = Key::Index {
                layout: layout.clone(),
                width: request.index_width,
                commands: Arc::downgrade(&request.commands.buffer),
                offset: request.commands.offset,
                size: request.commands.size,
            };
            let draws = Key::Commands(layout);
            (
                IndirectLookup::new(access, &request, &index, &draws),
                (index, draws),
            )
        });
        let lookup = cached.as_mut().map(|(lookup, _)| lookup);
        // Reuse cached outputs until a write to any input invalidates them.
        if let Some(lookup) = &lookup
            && let (Some(index_slot), Some(command_slot)) =
                (&lookup.index_slot, &lookup.command_slot)
            && (request.count.is_none() || lookup.old_count.is_some())
        {
            return Ok(ConvertedIndirectIndices {
                indices: index_slot.range.clone(),
                commands: BufferRange::new(
                    command_slot.range.buffer.clone(),
                    0,
                    request.commands.size,
                )?,
            });
        }
        let (index_slot, command_slot) = lookup.map_or((None, None), |lookup| {
            (lookup.index_slot.take(), lookup.command_slot.take())
        });
        let (index_slot, command_slot) =
            self.indirect_slots(&request, capacity, index_slot, command_slot)?;
        let prepared = match (cached, commands.render_access()) {
            (Some((lookup, keys)), Some(access)) => {
                Some(lookup.prepare(access, &request, keys, (&index_slot, &command_slot))?)
            }
            _ => None,
        };
        let result = ConvertedIndirectIndices {
            indices: index_slot.range.clone(),
            commands: BufferRange::new(
                command_slot.range.buffer.clone(),
                0,
                request.commands.size,
            )?,
        };
        self.record_indirect(commands, &request, count, &index_slot, &command_slot)?;
        if let Some(prepared) = prepared
            && let Some(access) = commands.render_access()
        {
            prepared.publish(access, &request, (index_slot, command_slot));
        }
        Ok(result)
    }

    fn validate_indirect_request(&self, request: &IndirectIndexRequest) -> Result<()> {
        let device = &self.device;
        if !Arc::ptr_eq(request.commands.buffer.device(), device)
            || request
                .count
                .as_ref()
                .is_some_and(|count| !Arc::ptr_eq(count.buffer.device(), device))
        {
            return Err(Error::Unsupported("indirect index helper device mismatch"));
        }
        request.commands.buffer.require_ready()?;
        request
            .commands
            .buffer
            .range(request.commands.offset, request.commands.size)?;
        let command_bytes = u64::from(request.max_count.saturating_sub(1))
            .checked_mul(u64::from(request.stride))
            .and_then(|size| size.checked_add(if request.max_count == 0 { 0 } else { 20 }))
            .ok_or(Error::Unsupported("indirect index command size overflow"))?;
        if !request.commands.offset.is_multiple_of(4)
            || request.stride < 20
            || !request.stride.is_multiple_of(4)
            || command_bytes > request.commands.size
        {
            return Err(Error::Unsupported("indirect index command admission"));
        }
        if request.commands.size.div_ceil(4) * 4
            > u64::from(device.limits().max_storage_buffer_range)
        {
            return Err(Error::DeviceLimit(
                "indirect command storage descriptor range",
            ));
        }
        if request.max_count > device.limits().max_draw_indirect_count {
            return Err(Error::DeviceLimit("indirect draw count"));
        }
        if let Some(range) = &request.count {
            range.buffer.require_ready()?;
            range.buffer.range(range.offset, range.size)?;
            if !range.offset.is_multiple_of(4) || range.size < 4 {
                return Err(Error::Unsupported("indirect count word admission"));
            }
        }
        Ok(())
    }
    fn indirect_slots(
        &mut self,
        request: &IndirectIndexRequest,
        capacity: u32,
        index_slot: Option<Slot>,
        command_slot: Option<Slot>,
    ) -> Result<(Slot, Slot)> {
        let index_slot = match index_slot {
            Some(slot) => slot,
            None => Slot::new(self.output(
                OutputBuffer::Indices,
                &request.indices,
                (u64::from(capacity) * 4).max(4),
            )?),
        };
        let command_slot = match command_slot {
            Some(slot) => slot,
            None => Slot::new(self.output(
                OutputBuffer::Commands,
                &request.commands,
                request.commands.size.next_multiple_of(4),
            )?),
        };
        Ok((index_slot, command_slot))
    }
    /// The indirect program
    /// rewrites the draws and writes the source range and dispatch size into
    /// the parameter block, then the index program converts that range with
    /// an indirect dispatch. Both bind the guest buffers directly.
    fn record_indirect(
        &self,
        commands: &mut dyn HelperCommands,
        request: &IndirectIndexRequest,
        count: u32,
        index_slot: &Slot,
        command_slot: &Slot,
    ) -> Result<()> {
        let pattern = request.pattern;
        let mut words = [0; INDIRECT_PARAMETER_WORDS];
        let (index_source, index_offset) = self.storage_span(&request.indices)?;
        let (command_source, command_offset) = self.storage_span(&request.commands)?;
        words[..16].copy_from_slice(&pattern.parameters(
            request.index_width,
            index_offset,
            pattern.primitives(count),
        ));
        // The command shader reads the X limit before writing the dispatch.
        // A zero draw count leaves Y zero, so no index shader runs.
        words[16..19].copy_from_slice(&[
            self.device.limits().max_compute_work_group_count[0].min(i32::MAX as u32),
            0,
            1,
        ]);
        let draw_count = match &request.count {
            Some(range) => {
                let alignment = self
                    .device
                    .limits()
                    .min_uniform_buffer_offset_alignment
                    .max(DRAW_COUNT_WINDOW);
                let window = range.offset & !(alignment - 1);
                words[19] = 1;
                if range.offset - window < DRAW_COUNT_WINDOW
                    && window + DRAW_COUNT_WINDOW <= range.buffer.size()
                {
                    words[21] = ((range.offset - window) / 4) as u32;
                    BufferRange::new(range.buffer.clone(), window, DRAW_COUNT_WINDOW)?
                } else {
                    let scratch = commands.parameters(&[0; DRAW_COUNT_WINDOW as usize / 4])?;
                    commands.record(super::RenderCommand::CopyBuffer {
                        source: BufferRange::new(range.buffer.clone(), range.offset, 4)?,
                        destination: BufferRange::new(scratch.buffer.clone(), scratch.offset, 4)?,
                    })?;
                    scratch
                }
            }
            None => commands.parameters(&[0; DRAW_COUNT_WINDOW as usize / 4])?,
        };
        words[20] = request.max_count;
        words[22] = request.stride / 4;
        words[23] = command_offset / 4;
        let parameters = commands.parameters(&words)?;
        if let Some(program) = self.indirect.as_ref() {
            commands.record(dispatch(
                program,
                vec![
                    (0, 0, DescriptorElement::Buffer(draw_count)),
                    (1, 1, command_source),
                    (1, 2, DescriptorElement::Buffer(command_slot.range.clone())),
                    (1, 3, DescriptorElement::Buffer(parameters.clone())),
                ],
                DispatchCommand::Direct { groups: [1, 1, 1] },
            ))?;
        }
        if let Some(program) = self.topology.as_ref() {
            commands.record(dispatch(
                program,
                vec![
                    (
                        0,
                        0,
                        DescriptorElement::Buffer(BufferRange::new(
                            parameters.buffer.clone(),
                            parameters.offset,
                            INDEX_PARAMETER_BYTES,
                        )?),
                    ),
                    (1, 1, index_source),
                    (1, 2, DescriptorElement::Buffer(index_slot.range.clone())),
                ],
                DispatchCommand::Indirect {
                    commands: BufferRange::new(
                        parameters.buffer,
                        parameters.offset + INDEX_PARAMETER_BYTES,
                        12,
                    )?,
                },
            ))?;
        }
        Ok(())
    }
}

/// The cache entries an indirect conversion found for its sources.
struct IndirectLookup {
    old_index: Option<Arc<cache::Entry>>,
    old_command: Option<Arc<cache::Entry>>,
    old_count: Option<Arc<cache::Entry>>,
    index_slot: Option<Slot>,
    command_slot: Option<Slot>,
}
/// The entries of an indirect conversion, published once it records.
struct PreparedIndirect {
    index: Arc<cache::Entry>,
    command: Arc<cache::Entry>,
    count: Option<Arc<cache::Entry>>,
    new_index: bool,
    new_command: bool,
    observations: Vec<cache::PreparedObserver>,
}
impl IndirectLookup {
    fn new(
        access: &mut RenderAccess,
        request: &IndirectIndexRequest,
        index_key: &Key,
        command_key: &Key,
    ) -> Self {
        let find = |access: &RenderAccess, range: &BufferRange, key: &Key| {
            cache::find(access, &range.buffer, range.offset, range.size, key)
        };
        let old_index = find(access, &request.indices, index_key);
        let old_command = find(access, &request.commands, command_key);
        let old_count = request
            .count
            .as_ref()
            .and_then(|range| find(access, range, &Key::Count));
        let index_slot = old_index.as_ref().and_then(|entry| entry.slot(access));
        let command_slot = old_command.as_ref().and_then(|entry| entry.slot(access));
        Self {
            old_index,
            old_command,
            old_count,
            index_slot,
            command_slot,
        }
    }
    /// The entries to publish for the conversion into `slots`: the ones
    /// found while they hold, new ones otherwise.
    fn prepare(
        self,
        access: &mut RenderAccess,
        request: &IndirectIndexRequest,
        (index_key, command_key): (Key, Key),
        (index_slot, command_slot): (&Slot, &Slot),
    ) -> Result<PreparedIndirect> {
        let prepare = |access: &mut RenderAccess, range: &BufferRange, key, slot: Option<Slot>| {
            cache::prepare(access, &range.buffer, range.offset, range.size, key, slot)
        };
        let (new_index, index) = match self.old_index.filter(|entry| entry.present(access)) {
            Some(entry) => (false, entry),
            None => (
                true,
                prepare(
                    access,
                    &request.indices,
                    index_key,
                    Some(index_slot.clone()),
                )?,
            ),
        };
        let (new_command, command) = match self.old_command.filter(|entry| entry.present(access)) {
            Some(entry) => (false, entry),
            None => (
                true,
                prepare(
                    access,
                    &request.commands,
                    command_key,
                    Some(command_slot.clone()),
                )?,
            ),
        };
        let count = match (&request.count, self.old_count) {
            (Some(_), Some(entry)) => Some(entry),
            (Some(range), None) => Some(prepare(access, range, Key::Count, None)?),
            (None, _) => None,
        };
        let mut observations = cache::observers(access, &request.indices, &index)?;
        let command_observers = cache::observers(access, &request.commands, &command)?;
        let count_observers = match (&request.count, &count) {
            (Some(range), Some(entry)) => cache::observers(access, range, entry)?,
            _ => vec![],
        };
        observations
            .try_reserve(command_observers.len() + count_observers.len())
            .map_err(|_| Error::Unsupported("index conversion observer publication allocation"))?;
        observations.extend(command_observers);
        observations.extend(count_observers);
        Ok(PreparedIndirect {
            index,
            command,
            count,
            new_index,
            new_command,
            observations,
        })
    }
}
impl PreparedIndirect {
    /// Publishes the cache entries of a recorded indirect conversion.
    fn publish(
        self,
        access: &mut RenderAccess,
        request: &IndirectIndexRequest,
        (index_slot, command_slot): (Slot, Slot),
    ) {
        self.index.update(access, index_slot);
        self.command.update(access, command_slot);
        if self.new_index {
            request
                .indices
                .buffer
                .converted
                .rw(access)
                .indices
                .publish(self.index.clone());
        }
        if self.new_command {
            request
                .commands
                .buffer
                .converted
                .rw(access)
                .indices
                .publish(self.command.clone());
        }
        if let (Some(range), Some(marker)) = (&request.count, &self.count) {
            // A marker returned by lookup already occupies its table.
            if cache::find(access, &range.buffer, range.offset, range.size, &Key::Count).is_none() {
                range
                    .buffer
                    .converted
                    .rw(access)
                    .indices
                    .publish(marker.clone());
            }
            marker.link(access, &self.command);
        }
        self.command.link(access, &self.index);
        for observer in self.observations {
            observer.publish(access);
        }
    }
}
