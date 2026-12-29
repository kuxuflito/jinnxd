//! Transform feedback captures of the driver's draws. A draw whose program declares captured
//! outputs captures into the buffers its `DriverCapture` names while the game enables capture.
//! Consecutive capturing draws of one program into the same buffers share one capture in a
//! rendering instance. A capture ends before any other draw, at the end of its rendering
//! instance and when the executor stops it, and writes the byte position of each buffer it
//! bound to the queue's counter words; a later capture resumes from them. The recorder tracks
//! which counter words hold a position: only captures it recorded write them, so a draw it drops
//! leaves them as they were.
//!
//! Vulkan reads the counters when a capture begins and writes them when it ends, and orders
//! neither against the other inside a rendering instance. A capture that begins after an end
//! wrote them begins in a new instance, behind a barrier from that end.
use super::{DriverRange, Recorder};
use crate::{Result, graphics::ShaderProgram};
use ash::vk;
use std::sync::Arc;

/// The transform feedback buffers a draw captures into.
pub const CAPTURE_BUFFERS: usize = 4;
/// The bytes of one buffer's counter word.
const COUNTER_BYTES: u64 = 4;
/// Every binding's bit.
const ALL_BINDINGS: u8 = (1 << CAPTURE_BUFFERS) - 1;

/// What a capturing draw captures into.
#[derive(Clone, Copy, Debug)]
pub struct DriverCapture {
    /// The buffer of each binding up to the last bound one; every binding below it is bound.
    pub buffers: [Option<DriverRange>; CAPTURE_BUFFERS],
    /// The queue's counters: one 32-bit byte position per binding.
    pub counters: DriverRange,
}
impl DriverCapture {
    /// The bindings up to the last bound one.
    fn bindings(&self) -> usize {
        self.buffers
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |last| last + 1)
    }
}

/// The capture open in the rendering instance.
struct Capture {
    program: Arc<ShaderProgram>,
    capture: DriverCapture,
}

#[derive(Default)]
pub(super) struct Captures {
    open: Option<Capture>,
    /// A capture's end wrote counters that no barrier orders before a later capture's begin.
    counters_written: bool,
    /// Each queue's counters by buffer index, with the bindings whose counter word holds a
    /// position, one bit each; the others count as zero. A queue without an entry has none.
    positions: Vec<(u32, u8)>,
}
impl Captures {
    /// The bindings whose word of `counters` holds a position.
    fn positions(&mut self, counters: &DriverRange) -> &mut u8 {
        let index = counters.buffer.index();
        let at = match self
            .positions
            .iter()
            .position(|&(buffer, _)| buffer == index)
        {
            Some(at) => at,
            None => {
                self.positions.push((index, 0));
                self.positions.len() - 1
            }
        };
        &mut self.positions[at].1
    }
}

/// The counter word of binding `binding`.
fn counter_word(counters: &DriverRange, binding: usize) -> DriverRange {
    DriverRange {
        offset: counters.offset + binding as u64 * COUNTER_BYTES,
        size: COUNTER_BYTES,
        ..*counters
    }
}

impl Recorder {
    /// Ends the open capture unless the draw of `program` continues it with `capture`: into the
    /// same buffers and counters, from the positions the open capture holds.
    pub(super) fn end_other_capture(
        &mut self,
        program: &Arc<ShaderProgram>,
        capture: Option<&DriverCapture>,
    ) -> Result<()> {
        let continues = self.captures.open.as_ref().is_some_and(|open| {
            Arc::ptr_eq(&open.program, program)
                && capture.is_some_and(|capture| {
                    capture.buffers == open.capture.buffers
                        && capture.counters == open.capture.counters
                })
        });
        if continues {
            return Ok(());
        }
        self.end_capture()
    }
    /// Whether a capture begins at the next draw, after an end whose counter writes need a
    /// barrier outside rendering.
    pub(super) fn capture_needs_counter_barrier(&self, capture: Option<&DriverCapture>) -> bool {
        capture.is_some() && self.captures.open.is_none() && self.captures.counters_written
    }
    /// Orders the counter writes of earlier captures before the reads and writes of the
    /// captures that follow, outside rendering.
    pub(super) fn order_counters(&mut self, command: vk::CommandBuffer) {
        if !std::mem::take(&mut self.captures.counters_written) {
            return;
        }
        self.barrier_between(
            command,
            (
                vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT
                    | vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT,
            ),
            (
                vk::PipelineStageFlags::DRAW_INDIRECT
                    | vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_READ_EXT
                    | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT
                    | vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT,
            ),
        );
    }
    /// Begins capturing with `capture` for the draws of `program` that follow, unless the
    /// open capture continues.
    ///
    /// # Errors
    /// Returns `Unsupported` where a buffer lacks the transform feedback usage the capture
    /// needs of it.
    ///
    /// # Safety
    /// The part's rendering instance is open with `program` bound, and no capture that
    /// `capture` does not continue is open.
    pub(super) unsafe fn begin_capture(
        &mut self,
        command: vk::CommandBuffer,
        program: &Arc<ShaderProgram>,
        capture: DriverCapture,
    ) -> Result<()> {
        if self.captures.open.is_some() {
            return Ok(());
        }
        let api = &self
            .device
            .feedback
            .as_ref()
            .expect("captures reach only devices with transform feedback")
            .0;
        let part = self.epoch;
        let bindings = capture.bindings();
        debug_assert!(bindings > 0, "a capturing draw binds a buffer");
        let resumes = *self.captures.positions(&capture.counters);
        let counter = self.buffers.used(capture.counters.buffer.index(), part);
        counter.require_usage(vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT)?;
        let counter = counter.inner.handle;
        let mut buffers = [vk::Buffer::null(); CAPTURE_BUFFERS];
        let mut offsets = [0; CAPTURE_BUFFERS];
        let mut sizes = [0; CAPTURE_BUFFERS];
        let mut counters = [vk::Buffer::null(); CAPTURE_BUFFERS];
        let mut counter_offsets = [0; CAPTURE_BUFFERS];
        for binding in 0..bindings {
            let range = capture.buffers[binding].expect("every binding below the last is bound");
            let buffer = self.buffers.used(range.buffer.index(), part);
            buffer.require_usage(vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT)?;
            buffers[binding] = buffer.inner.handle;
            offsets[binding] = range.offset;
            sizes[binding] = range.size;
            if resumes & 1 << binding != 0 {
                counters[binding] = counter;
            }
            counter_offsets[binding] = counter_word(&capture.counters, binding).offset;
        }
        // SAFETY: The caller's contract; the buffers are the device's own with the usage checked
        // above, and the part keeps them.
        unsafe {
            (api.fp().cmd_bind_transform_feedback_buffers_ext)(
                command,
                0,
                bindings as u32,
                buffers.as_ptr(),
                offsets.as_ptr(),
                sizes.as_ptr(),
            );
            (api.fp().cmd_begin_transform_feedback_ext)(
                command,
                0,
                bindings as u32,
                counters.as_ptr(),
                counter_offsets.as_ptr(),
            );
        }
        self.captures.open = Some(Capture {
            program: program.clone(),
            capture,
        });
        Ok(())
    }
    /// Ends the open capture, writing each bound buffer's position to its counter word, which
    /// then holds a position. A capture is open only inside the rendering instance it began
    /// in.
    pub(super) fn end_capture(&mut self) -> Result<()> {
        let Some(open) = self.captures.open.take() else {
            return Ok(());
        };
        let command = self.command()?;
        let api = &self
            .device
            .feedback
            .as_ref()
            .expect("captures reach only devices with transform feedback")
            .0;
        let capture = open.capture;
        let counter = self
            .buffers
            .used(capture.counters.buffer.index(), self.epoch)
            .inner
            .handle;
        let bindings = capture.bindings();
        let counters = [counter; CAPTURE_BUFFERS];
        let offsets: [u64; CAPTURE_BUFFERS] =
            std::array::from_fn(|binding| counter_word(&capture.counters, binding).offset);
        // SAFETY: The capture began in the rendering instance open in `command`; the part keeps
        // the counters.
        unsafe {
            (api.fp().cmd_end_transform_feedback_ext)(
                command,
                0,
                bindings as u32,
                counters.as_ptr(),
                offsets.as_ptr(),
            );
        }
        self.captures.counters_written = true;
        *self.captures.positions(&capture.counters) |= (1 << bindings) - 1;
        Ok(())
    }
    /// Ends the open capture and sets every position of `counters` to zero, so that the next
    /// captures begin at byte zero.
    pub(super) fn reset_capture_positions(&mut self, counters: &DriverRange) -> Result<()> {
        self.end_capture()?;
        *self.captures.positions(counters) = 0;
        Ok(())
    }
    /// Ends the open capture and writes the positions of `counters` to `store`: the counter
    /// word of each binding that holds one and zero for the others, as a capture that began at
    /// byte zero and wrote nothing leaves them. Every word then holds a position.
    pub(super) fn store_capture_positions(
        &mut self,
        counters: &DriverRange,
        store: &DriverRange,
    ) -> Result<()> {
        self.end_capture()?;
        let positions = std::mem::replace(self.captures.positions(counters), ALL_BINDINGS);
        for binding in 0..CAPTURE_BUFFERS {
            if positions & 1 << binding == 0 {
                self.fill_buffer(&counter_word(counters, binding), 0)?;
            }
        }
        self.copy_buffer(counters, store)
    }
    /// Ends the open capture and loads the positions the next captures resume from out of
    /// `load` into `counters`.
    pub(super) fn load_capture_positions(
        &mut self,
        load: &DriverRange,
        counters: &DriverRange,
    ) -> Result<()> {
        self.end_capture()?;
        *self.captures.positions(counters) = ALL_BINDINGS;
        self.copy_buffer(load, counters)
    }
    /// Ends the open capture and forgets the positions of `counters`, which are released.
    pub(super) fn forget_capture_positions(&mut self, counters: &DriverRange) -> Result<()> {
        self.end_capture()?;
        let index = counters.buffer.index();
        self.captures
            .positions
            .retain(|&(buffer, _)| buffer != index);
        Ok(())
    }
}
