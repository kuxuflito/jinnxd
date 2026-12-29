use super::{BufferRange, DescriptorElement, DrawCommand};
use crate::{Error, Result};
use ash::vk;
use std::{ops::Range, sync::Arc};

/// Byte extent containing all emitted Offset decorations and type sizes for
/// one XfbBuffer in a shader entry point, including padding within that extent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TransformFeedbackBufferDeclaration {
    pub(crate) buffer: u32,
    pub(crate) stride: u32,
    pub(crate) data_size: u32,
}

/// Consecutive draws append to these ranges. Without a cursor, a new span
/// starts at byte zero. With one, a capture resumes each buffer whose
/// position the cursor holds, across rendering ends and program changes,
/// and starts the others at zero; within one rendering instance a span that
/// continues the retained one keeps capturing without an end.
/// Zero direct/indexed counts do not bind or advance capture.
/// Dependent capture or consumption must use separate rendering commands.
#[derive(Clone)]
pub(crate) struct TransformFeedbackSpan {
    pub draws: Range<usize>,
    pub buffers: [Option<BufferRange>; 4],
    /// Identifies the binding of `buffers`; a recording acquires them once
    /// for each binding identity.
    pub binding: u64,
    pub cursor: Option<TransformFeedbackCursor>,
}

#[derive(Clone)]
pub(crate) struct TransformFeedbackCursor {
    /// Four counter words, one byte position per buffer.
    pub range: BufferRange,
    /// The buffers whose counter word holds the position an earlier capture
    /// of the session ended at; none starts a new session.
    pub written: u8,
}

impl TransformFeedbackCursor {
    /// Whether a capture resumes from the counters.
    pub(super) fn resumes(&self) -> bool {
        self.written != 0
    }
}

impl TransformFeedbackSpan {
    pub(super) fn resumes(&self, previous: &Self) -> bool {
        let same_range = |a: &BufferRange, b: &BufferRange| {
            Arc::ptr_eq(&a.buffer, &b.buffer) && a.offset == b.offset && a.size == b.size
        };
        self.cursor
            .as_ref()
            .zip(previous.cursor.as_ref())
            .is_some_and(|(next, old)| next.resumes() && same_range(&next.range, &old.range))
            && self
                .buffers
                .iter()
                .zip(&previous.buffers)
                .all(|(a, b)| match (a, b) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_range(a, b),
                    _ => false,
                })
    }

    /// The slots the span's program writes outputs to but the span leaves
    /// unbound: disabled guest buffers, whose captures the console drops.
    /// They capture into the placeholder and name no counter, so their
    /// positions stay.
    fn unbound_declarations(&self, pass: &super::draw::RenderPassRef<'_>) -> u8 {
        let Some(range) = self.recorded_draws(pass) else {
            return 0;
        };
        pass.draws
            .at(range.start)
            .program
            .transform_feedback()
            .into_iter()
            .flatten()
            .filter(|declaration| self.buffers[declaration.buffer as usize].is_none())
            .fold(0, |mask, declaration| mask | 1 << declaration.buffer)
    }

    /// True when an absent binding precedes the last bound one.
    fn has_binding_hole(&self) -> bool {
        self.buffers
            .iter()
            .rposition(Option::is_some)
            .is_some_and(|last| self.buffers[..last].iter().any(Option::is_none))
    }

    /// True when the span may pass counter buffers to a begin or end: a span
    /// with a cursor, or one whose later draw can split rendering.
    pub(super) fn names_counters(&self, pass: &super::draw::RenderPassRef<'_>) -> bool {
        let Some(range) = self.recorded_draws(pass) else {
            return false;
        };
        self.cursor.is_some()
            || pass
                .draws
                .range(range)
                .filter(|draw| !draw.command.skips_recording())
                .nth(1)
                .is_some()
    }

    pub(super) fn recorded_draws(
        &self,
        pass: &super::draw::RenderPassRef<'_>,
    ) -> Option<Range<usize>> {
        if self.draws.start > self.draws.end || self.draws.end > pass.draws.len() {
            return None;
        }
        let mut draws = pass.draws.range(self.draws.clone());
        let first = draws
            .clone()
            .position(|draw| !draw.command.skips_recording())?;
        let last = draws.rposition(|draw| !draw.command.skips_recording())?;
        Some(self.draws.start + first..self.draws.start + last + 1)
    }
}

/// Spans pause and resume through counter buffers whenever a draw inside
/// them splits rendering. Splits also follow from barrier
/// dependencies found only while recording, so any cursorless span that can
/// name counters reserves them.
pub(super) fn needs_transform_feedback_counters(pass: &super::draw::RenderPassRef<'_>) -> bool {
    pass.transform_feedback
        .iter()
        .any(|span| span.cursor.is_none() && span.names_counters(pass))
}

/// Every counter slot up to the last bound buffer must itself be bound, and so
/// must every slot the program writes. A span that can name counters and has
/// an absent binding below its last one, or whose program writes a disabled
/// buffer, needs a placeholder buffer for the gap.
pub(super) fn needs_binding_placeholder(pass: &super::draw::RenderPassRef<'_>) -> bool {
    pass.transform_feedback.iter().any(|span| {
        (span.has_binding_hole() && span.names_counters(pass))
            || span.unbound_declarations(pass) != 0
    })
}

/// Size of the per-pass placeholder bound in transform-feedback gaps. Writes
/// past a bound range are discarded, so the size only needs to be valid.
pub(super) const PLACEHOLDER_BYTES: u64 = 16;

#[derive(Clone, Copy)]
pub(crate) struct FeedbackLimits {
    pub buffers: u32,
    pub buffer_size: u64,
    pub stream_data_size: u32,
    pub buffer_data_size: u32,
    pub stride: u32,
}
impl FeedbackLimits {
    pub(crate) fn validate(
        &self,
        declarations: &[TransformFeedbackBufferDeclaration],
    ) -> Result<()> {
        let mut seen = std::collections::BTreeSet::new();
        let mut total = 0u64;
        for declaration in declarations {
            if declaration.buffer >= self.buffers
                || declaration.buffer >= 4
                || !seen.insert(declaration.buffer)
                || declaration.stride == 0
                || !declaration.stride.is_multiple_of(4)
                || declaration.stride > self.stride
                || declaration.data_size == 0
                || !declaration.data_size.is_multiple_of(4)
                || declaration.data_size > declaration.stride
                || declaration.data_size > self.buffer_data_size
            {
                return Err(Error::Unsupported("transform feedback declaration limits"));
            }
            total += u64::from(declaration.data_size);
        }
        if total > u64::from(self.stream_data_size) {
            return Err(Error::Unsupported("transform feedback stream data limit"));
        }
        Ok(())
    }
}

pub(super) fn validate(
    pass: &super::draw::RenderPassRef<'_>,
    device: &crate::Device,
    graphics: &super::descriptor::DescriptorSetUpdater,
) -> Result<()> {
    if pass.transform_feedback.is_empty() {
        return Ok(());
    }
    let mut targets: Vec<&BufferRange> = vec![];
    let mut previous_end = 0;
    for span in pass.transform_feedback {
        let Some((_, limits)) = &device.feedback else {
            return Err(Error::Unsupported("transform feedback feature"));
        };
        if span.draws.start < previous_end
            || span.draws.start >= span.draws.end
            || span.draws.end > pass.draws.len()
        {
            return Err(Error::Unsupported("transform feedback draw span"));
        }
        previous_end = span.draws.end;
        let Some(recorded) = span.recorded_draws(pass) else {
            continue;
        };
        let program = &pass.draws.at(recorded.start).program;
        if let Some(cursor) = &span.cursor {
            cursor
                .range
                .buffer
                .range(cursor.range.offset, cursor.range.size)?;
            cursor
                .range
                .buffer
                .require_usage(vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT)?;
            if cursor.range.size != 16
                || !cursor.range.offset.is_multiple_of(4)
                || !Arc::ptr_eq(cursor.range.buffer.device(), program.device())
            {
                return Err(Error::Unsupported("transform feedback cursor range/device"));
            }
        }
        program.transform_feedback().ok_or(Error::Unsupported(
            "transform feedback requires an emitted Xfb declaration",
        ))?;
        if !pass
            .draws
            .range(span.draws.clone())
            .filter(|draw| !draw.command.skips_recording())
            .all(|draw| Arc::ptr_eq(draw.program, program))
        {
            return Err(Error::Unsupported(
                "transform feedback span changes program",
            ));
        }
        for (binding, range) in span
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.as_ref().map(|r| (i, r)))
        {
            range.buffer.range(range.offset, range.size)?;
            if binding >= limits.buffers as usize
                || range.size > limits.buffer_size
                || !range.offset.is_multiple_of(4)
                || !range.buffer.feedback_usage
                || !Arc::ptr_eq(range.buffer.device(), program.device())
            {
                return Err(Error::Unsupported(
                    "transform feedback buffer usage/range/device",
                ));
            }
            // Bindings may share bytes with each other or, through a sparse
            // alias, with themselves: guest feedback buffers are independent
            // address ranges, and Vulkan has no valid-usage rule against
            // overlapping transform feedback bindings.
            targets.push(range);
        }
    }
    // A rendering instance cannot contain a general TF memory dependency.
    // Keep its captured writes independent of all other buffer consumers.
    for draw in pass
        .draws
        .iter()
        .filter(|draw| !draw.command.skips_recording())
    {
        let consumer = |buffer: &super::NativeBuffer, offset: u64, size: u64| -> Result<()> {
            buffer.range(offset, size)?;
            if targets.iter().any(|target| {
                target
                    .buffer
                    .overlaps_ranges(target.offset, target.size, buffer, offset, size)
            }) {
                return Err(Error::Unsupported(
                    "transform feedback consumption requires a separate pass",
                ));
            }
            Ok(())
        };
        for binding in draw
            .vertex_buffers
            .iter()
            .filter(|binding| binding.range.size != 0)
        {
            consumer(
                &binding.range.buffer,
                binding.range.offset,
                binding.range.size,
            )?;
        }
        let bindings = draw.descriptors.view(graphics);
        for declaration in &draw.program.info.declaration.descriptors {
            for element in bindings.elements(declaration.set, declaration.binding) {
                match element {
                    DescriptorElement::AbsentBuffer(Some(buffer)) => {
                        consumer(buffer, 0, buffer.size())?
                    }
                    DescriptorElement::Buffer(range) => {
                        consumer(&range.buffer, range.offset, range.size)?
                    }
                    DescriptorElement::TexelBuffer(view) => {
                        consumer(view.buffer(), view.offset(), view.size())?
                    }
                    _ => {}
                }
            }
        }
        match draw.command {
            DrawCommand::Direct { .. } | DrawCommand::MeshTasks { .. } => {}
            DrawCommand::Indexed { indices, .. } => {
                consumer(&indices.buffer, indices.offset, indices.size)?
            }
            DrawCommand::Indirect { commands, .. }
            | DrawCommand::MeshTasksIndirect { commands } => {
                consumer(&commands.buffer, commands.offset, commands.size)?
            }
            DrawCommand::IndexedIndirect {
                indices, commands, ..
            } => {
                consumer(&indices.buffer, indices.offset, indices.size)?;
                consumer(&commands.buffer, commands.offset, commands.size)?;
            }
            DrawCommand::IndirectCount {
                commands, count, ..
            } => {
                consumer(&commands.buffer, commands.offset, commands.size)?;
                consumer(&count.buffer, count.offset, count.size)?;
            }
            DrawCommand::IndexedIndirectCount {
                indices,
                commands,
                count,
                ..
            } => {
                consumer(&indices.buffer, indices.offset, indices.size)?;
                consumer(&commands.buffer, commands.offset, commands.size)?;
                consumer(&count.buffer, count.offset, count.size)?;
            }
        }
    }
    Ok(())
}

pub(super) unsafe fn begin(
    device: &crate::Device,
    command: vk::CommandBuffer,
    pass: &super::draw::RenderPassRef<'_>,
    span: &TransformFeedbackSpan,
    placeholder: Option<&crate::resources::Buffer>,
) {
    let api = &device.feedback.as_ref().unwrap().0;
    unsafe {
        let unbound = span.unbound_declarations(pass);
        if span.names_counters(pass) {
            // The counter count of a pause or resume covers every slot up to the
            // last bound buffer, and each of those slots must be bound. Bind them
            // in one call and fill gaps and disabled buffers with the placeholder.
            let count = span
                .buffers
                .iter()
                .enumerate()
                .rposition(|(i, range)| range.is_some() || unbound & 1 << i != 0)
                .map_or(0, |i| i + 1);
            let mut buffers = [vk::Buffer::null(); 4];
            let mut offsets = [0; 4];
            let mut sizes = [vk::WHOLE_SIZE; 4];
            for (i, range) in span.buffers[..count].iter().enumerate() {
                match (range, placeholder) {
                    (Some(range), _) => {
                        buffers[i] = range.buffer.inner.handle;
                        offsets[i] = range.offset;
                        sizes[i] = range.size;
                    }
                    (None, Some(placeholder)) => buffers[i] = placeholder.handle,
                    (None, None) => unreachable!("transform feedback gap without a placeholder"),
                }
            }
            if count != 0 {
                (api.fp().cmd_bind_transform_feedback_buffers_ext)(
                    command,
                    0,
                    count as u32,
                    buffers.as_ptr(),
                    offsets.as_ptr(),
                    sizes.as_ptr(),
                );
            }
        } else {
            // Spans that never name counter buffers bind each present slot
            // separately, leaving gaps unbound, and the placeholder for
            // disabled buffers.
            for (binding, range) in span.buffers.iter().enumerate() {
                let (buffer, offset, size) = match (range, placeholder) {
                    (Some(range), _) => (range.buffer.inner.handle, range.offset, range.size),
                    (None, Some(placeholder)) if unbound & 1 << binding != 0 => {
                        (placeholder.handle, 0, vk::WHOLE_SIZE)
                    }
                    (None, _) => continue,
                };
                (api.fp().cmd_bind_transform_feedback_buffers_ext)(
                    command,
                    binding as u32,
                    1,
                    &buffer,
                    &offset,
                    &size,
                );
            }
        }
        if let Some(cursor) = span.cursor.as_ref().filter(|cursor| cursor.resumes()) {
            pause_or_resume(
                device,
                command,
                span,
                &cursor.range.buffer.inner,
                cursor.range.offset,
                Counters::Resume(cursor.written),
            );
        } else {
            start(device, command);
        }
    }
}

/// Starts capture at the start of every bound buffer.
unsafe fn start(device: &crate::Device, command: vk::CommandBuffer) {
    unsafe {
        (device
            .feedback
            .as_ref()
            .unwrap()
            .0
            .fp()
            .cmd_begin_transform_feedback_ext)(
            command, 0, 0, std::ptr::null(), std::ptr::null()
        );
    }
}

/// Orders the counter accesses of earlier captures and byte count copies
/// before this pass's captures read or write the same counters.
/// Continuations read the saved positions; every capture end writes them.
/// Outside rendering every span with a cursor gets the barrier; inside
/// continuing rendering only continuations do, and an end there writes the
/// counters with no read since the previous end.
///
/// # Safety
///
/// `command` is recording this pass; continuation spans begin outside
/// rendering.
pub(super) unsafe fn cursor_barriers(
    device: &crate::Device,
    command: vk::CommandBuffer,
    pass: &super::draw::RenderPassRef<'_>,
    continuing: Option<&TransformFeedbackSpan>,
    rendering_active: bool,
) {
    for cursor in pass
        .transform_feedback
        .iter()
        .filter(|span| {
            span.recorded_draws(pass).is_some()
                && (!rendering_active
                    || span
                        .cursor
                        .as_ref()
                        .is_some_and(TransformFeedbackCursor::resumes))
        })
        .filter(|span| continuing.is_none_or(|old| !span.resumes(old)))
        .filter_map(|span| span.cursor.as_ref())
    {
        // SAFETY: Spans pass the filter outside rendering, or are
        // continuations, which begin outside rendering.
        unsafe {
            counter_barrier(device, command, cursor);
        }
    }
}
/// Makes earlier counter writes and copies of `cursor` complete before later
/// counter reads and writes.
///
/// # Safety
///
/// `command` is recording outside rendering.
pub(super) unsafe fn counter_barrier(
    device: &crate::Device,
    command: vk::CommandBuffer,
    cursor: &TransformFeedbackCursor,
) {
    // SAFETY: The caller records outside rendering; the barrier names a range
    // of the retained cursor buffer.
    unsafe {
        device.raw.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT | vk::PipelineStageFlags::DRAW_INDIRECT,
            vk::DependencyFlags::empty(),
            &[],
            &[vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT)
                .dst_access_mask(
                    vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_READ_EXT
                        | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT,
                )
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(cursor.range.buffer.inner.handle)
                .offset(cursor.range.offset)
                .size(cursor.range.size)],
            &[],
        );
    }
}
/// Which counter words a begin or end names.
#[derive(Clone, Copy)]
pub(super) enum Counters {
    /// An end writes every bound buffer's position.
    Pause,
    /// A begin resumes the bound buffers among these and starts the others
    /// at zero.
    Resume(u8),
}

/// Dynamic rendering must end transform feedback before an outside barrier.
/// Four GPU count words preserve each binding's selected write position.
pub(super) unsafe fn pause_or_resume(
    device: &crate::Device,
    command: vk::CommandBuffer,
    span: &TransformFeedbackSpan,
    counters: &crate::resources::Buffer,
    offset: u64,
    named: Counters,
) {
    let mut buffers = [vk::Buffer::null(); 4];
    let offsets = [offset, offset + 4, offset + 8, offset + 12];
    let (resume, slots) = match named {
        Counters::Pause => (false, u8::MAX),
        Counters::Resume(slots) => (true, slots),
    };
    for (i, binding) in span.buffers.iter().enumerate() {
        if binding.is_some() && slots & (1 << i) != 0 {
            buffers[i] = counters.handle;
        }
    }
    let count = span
        .buffers
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |i| i + 1) as u32;
    let api = &device.feedback.as_ref().unwrap().0;
    unsafe {
        if resume {
            (api.fp().cmd_begin_transform_feedback_ext)(
                command,
                0,
                count,
                buffers.as_ptr(),
                offsets.as_ptr(),
            );
        } else {
            (api.fp().cmd_end_transform_feedback_ext)(
                command,
                0,
                count,
                buffers.as_ptr(),
                offsets.as_ptr(),
            );
        }
    }
}
/// Ends capture. A span with a cursor writes its byte positions there, which
/// continuations resume from and byte count reports copy.
pub(super) unsafe fn end(
    device: &crate::Device,
    command: vk::CommandBuffer,
    span: &TransformFeedbackSpan,
) {
    if let Some(cursor) = &span.cursor {
        unsafe {
            pause_or_resume(
                device,
                command,
                span,
                &cursor.range.buffer.inner,
                cursor.range.offset,
                Counters::Pause,
            );
        }
        return;
    }
    unsafe {
        (device
            .feedback
            .as_ref()
            .unwrap()
            .0
            .fp()
            .cmd_end_transform_feedback_ext)(
            command, 0, 0, std::ptr::null(), std::ptr::null()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn declarations_limit_the_full_offset_extent_and_stream_sum() {
        let limits = FeedbackLimits {
            buffers: 4,
            buffer_size: 1024,
            stream_data_size: 24,
            buffer_data_size: 16,
            stride: 32,
        };
        let mut declarations = vec![
            TransformFeedbackBufferDeclaration {
                buffer: 0,
                stride: 32,
                data_size: 16,
            },
            // A scalar at Offset4 has extent8, even though only4 bytes are written.
            TransformFeedbackBufferDeclaration {
                buffer: 2,
                stride: 8,
                data_size: 8,
            },
        ];
        assert!(limits.validate(&declarations).is_ok());
        assert!(
            FeedbackLimits {
                buffer_data_size: 4,
                ..limits
            }
            .validate(&declarations[1..])
            .is_err()
        );
        assert!(
            FeedbackLimits {
                stream_data_size: 20,
                ..limits
            }
            .validate(&declarations)
            .is_err()
        );
        declarations[1].buffer = 0;
        assert!(limits.validate(&declarations).is_err());
    }
}
