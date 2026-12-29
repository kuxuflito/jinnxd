//! Transform feedback, as the console's driver runs it. Each queue has four buffer bindings, a
//! capture switch and a write position per buffer. `BeginTransformFeedback` switches capture on
//! and sets every position to zero; `EndTransformFeedback`, and `PauseTransformFeedback` with a
//! control buffer, switch it off and write the four 32-bit positions to the control buffer from
//! byte 4; `ResumeTransformFeedback` with one loads them from there before switching capture on.
//! A binding keeps the position: a draw captures into the bound range from it. While capture is
//! on, a draw whose program has a transform feedback layout captures through Vulkan's transform
//! feedback (`jinnxd_vulkan::driver::DriverCapture`), whose counter words hold the queue's
//! positions; the driver's recorder tracks which words hold one, and the others count as zero.
use super::{DrawState, QueueDrawState};
use crate::{
    images::{Access, StorageClaim, WrittenBytes},
    pools::{Containment, PoolSpan, RangeAccess, Reported},
    unsupported::unsupported,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_shader::TransformFeedback;
use jinnxd_vulkan::driver::{CAPTURE_BUFFERS, DriverCapture, DriverRange};

/// The control buffer's positions: one 32-bit word per buffer from byte 4.
const POSITIONS_OFFSET: u64 = 4;
const POSITIONS_BYTES: u64 = 4 * CAPTURE_BUFFERS as u64;
/// Vulkan binds transform feedback buffers at multiples of four bytes.
const BUFFER_ALIGNMENT: u64 = 4;

/// A queue's transform feedback state.
#[derive(Default)]
pub(super) struct TransformFeedbackState {
    /// Each binding's address and size.
    buffers: [Option<(u64, u64)>; CAPTURE_BUFFERS],
    /// What lies over the pool bytes of each binding.
    claims: [Option<StorageClaim>; CAPTURE_BUFFERS],
    /// Capture is on.
    enabled: bool,
    /// The queue's counter words, created at its first begin or resume.
    counters: Option<DriverRange>,
}

impl DrawState {
    /// `BindTransformFeedbackBuffer(index, address, size)`: a null address unbinds.
    pub(crate) fn bind_transform_feedback_buffer(
        &mut self,
        entry: &'static str,
        (index, address, size): (u64, u64, u64),
    ) -> Result<(), HostDriverError> {
        let slot = usize::try_from(index)
            .ok()
            .and_then(|index| self.queue.transform_feedback.buffers.get_mut(index))
            .ok_or_else(|| unsupported(entry, format!("transform feedback binding {index}")))?;
        *slot = (address != 0).then_some((address, size));
        Ok(())
    }
    /// `BeginTransformFeedback(control)`.
    pub(crate) fn begin_transform_feedback(&mut self) -> Result<(), HostDriverError> {
        let counters = self.capture_counters()?;
        self.recorder().reset_capture_positions(&counters);
        self.queue.transform_feedback.enabled = true;
        Ok(())
    }
    /// `EndTransformFeedback(control)`, and `PauseTransformFeedback(control)` with a control
    /// buffer: switches capture off and writes the positions to `control`.
    pub(crate) fn end_transform_feedback(
        &mut self,
        entry: &'static str,
        control: u64,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let counters = self.capture_counters()?;
        let store = (control + POSITIONS_OFFSET, POSITIONS_BYTES);
        let span = self.pools.resolve_range(store, 1, entry)?;
        self.save_buffer_storage(span)?;
        let range = self.transfer_range((store, span), Access::Written, entry, context)?;
        self.queue.transform_feedback.enabled = false;
        self.recorder().store_capture_positions(&counters, &range);
        self.buffer_storage_written(span, entry)
    }
    /// `PauseTransformFeedback(0)`: switches capture off and keeps the positions.
    pub(crate) fn pause_transform_feedback(&mut self) {
        self.queue.transform_feedback.enabled = false;
    }
    /// `ResumeTransformFeedback(control)`: loads the positions from `control`, unless null,
    /// and switches capture on.
    pub(crate) fn resume_transform_feedback(
        &mut self,
        entry: &'static str,
        control: u64,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let counters = self.capture_counters()?;
        if control != 0 {
            let load = (control + POSITIONS_OFFSET, POSITIONS_BYTES);
            let span = self.pools.resolve_range(load, 1, entry)?;
            self.save_buffer_storage(span)?;
            self.read_buffer_storage(span);
            let range = self.transfer_range((load, span), Access::Read, entry, context)?;
            self.recorder().load_capture_positions(&range, &counters);
        }
        self.queue.transform_feedback.enabled = true;
        Ok(())
    }
    /// The queue's counter words; the first call creates them, on a device that capture serves.
    fn capture_counters(&mut self) -> Result<DriverRange, HostDriverError> {
        if let Some(counters) = self.queue.transform_feedback.counters {
            return Ok(counters);
        }
        let counters = self.recorder().create_capture_counters()?;
        self.queue.transform_feedback.counters = Some(counters);
        Ok(counters)
    }
    /// Releases the counter words of `queue`, whose state a new queue replaces, after ending
    /// the capture that writes them.
    pub(crate) fn release_queue_capture(&mut self, queue: &QueueDrawState) {
        if let Some(counters) = queue.transform_feedback.counters {
            self.recorder().release_capture_counters(&counters);
        }
    }
    /// What the next draw captures into: none while capture is off or where the bound program
    /// has no transform feedback layout. Each binding the program captures into must be bound,
    /// and so must every binding below the last bound one. The draw finishes `buffer_writes`.
    pub(super) fn draw_capture(
        &mut self,
        buffer_writes: &mut Vec<PoolSpan>,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<DriverCapture>, HostDriverError> {
        if !self.queue.transform_feedback.enabled {
            return Ok(None);
        }
        let layout = match self.bound_capture_layout() {
            Some(Ok(TransformFeedback::Enabled(layout))) => layout,
            Some(Err(fault)) => return Err(unsupported(entry, fault.to_string())),
            Some(Ok(TransformFeedback::Disabled)) | None => return Ok(None),
        };
        let captured = layout
            .iter()
            .enumerate()
            .filter(|(_, buffer)| !buffer.locations().is_empty())
            .fold(0u8, |mask, (binding, _)| mask | 1 << binding);
        let state = &self.queue.transform_feedback;
        let bound = state
            .buffers
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.is_some())
            .fold(0u8, |mask, (binding, _)| mask | 1 << binding);
        if captured & !bound != 0 || bound & (bound + 1) != 0 {
            return Err(unsupported(
                entry,
                format!(
                    "transform feedback into bindings {bound:#06b} by a program capturing into \
                     {captured:#06b}"
                ),
            ));
        }
        let (buffers, counters) = (state.buffers, state.counters);
        let counters = counters.expect("capture switches on with the queue's counters");
        let mut ranges = [None; CAPTURE_BUFFERS];
        for (index, buffer) in buffers.into_iter().enumerate() {
            if let Some(buffer) = buffer {
                let range = self.capture_range((index, buffer), buffer_writes, entry, context)?;
                ranges[index] = Some(range);
            }
        }
        Ok(Some(DriverCapture {
            buffers: ranges,
            counters,
        }))
    }
    /// The range of the buffer bound at `index`, which the draw may write whole, with the texels
    /// under it saved. A composite span, or one under surfaces, joins `buffer_writes`.
    fn capture_range(
        &mut self,
        (index, (address, size)): (usize, (u64, u64)),
        buffer_writes: &mut Vec<PoolSpan>,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        if !address.is_multiple_of(BUFFER_ALIGNMENT) {
            return Err(unsupported(
                entry,
                format!("a transform feedback buffer at {address:#x}"),
            ));
        }
        let span = self.pools.resolve_range((address, size), 1, entry)?;
        if span.is_composite() {
            // Its runs are saved where its units are attended or it is gathered.
            buffer_writes.push(span);
        } else {
            let written = WrittenBytes::Bound(span.start, span.size);
            let claim = &mut self.queue.transform_feedback.claims[index];
            if self.images.shared_storage(written, claim).is_some() {
                self.save_rendered_storage(span.storage())?;
                buffer_writes.push(span);
            }
        }
        if let Some(range) = self.segment_buffer_range(
            (address, size),
            Containment::Whole,
            RangeAccess::Written(Reported::Whole),
            entry,
            context,
        )? {
            return Ok(range);
        }
        if span.is_composite() {
            self.save_buffer_storage(span)?;
        }
        self.place_buffer(span, RangeAccess::Written(Reported::Whole), entry, context)
    }
}
