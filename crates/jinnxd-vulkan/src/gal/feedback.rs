use crate::graphics::{self, MemoryAllocationDomain};

/// Native transform feedback: the bound buffers and the capture session.
/// As on the console, each buffer's write position persists from capture to
/// capture: across rendering ends, program changes, new addresses and
/// sizes, and disabled feedback, whose captures write nothing and do not
/// advance it. Only the guest's write pointer load sets it, per buffer, to
/// the loaded byte position.
pub(super) struct FeedbackState {
    enabled: bool,
    span: graphics::TransformFeedbackSpan,
    /// Write pointer loads not yet recorded, per buffer; consecutive loads
    /// record together and a later load of a buffer replaces its earlier.
    loads: [Option<u32>; 4],
}
impl Default for FeedbackState {
    fn default() -> Self {
        Self {
            enabled: false,
            span: graphics::TransformFeedbackSpan {
                draws: 0..1,
                buffers: std::array::from_fn(|_| None),
                binding: 0,
                cursor: None,
            },
            loads: [None; 4],
        }
    }
}
impl FeedbackState {
    pub(super) fn begin(&mut self) {
        self.enabled = true;
    }
    pub(super) fn end(&mut self) {
        self.enabled = false;
    }
    /// Rebinds feedback buffers. The next capture writes them from the
    /// positions the session reached.
    pub(super) fn bind(&mut self, buffers: [Option<graphics::BufferRange>; 4]) {
        self.span.buffers = buffers;
        self.span.binding += 1;
    }
    /// A write pointer load of `buffer` to byte `position`, which the
    /// buffer's next capture resumes from and byte count reports read once
    /// `take_loads` records it.
    pub(super) fn load(
        &mut self,
        allocations: &MemoryAllocationDomain,
        buffer: usize,
        position: u32,
    ) -> crate::Result<()> {
        self.cursor(allocations)?.written |= 1 << buffer;
        self.loads[buffer] = Some(position);
        Ok(())
    }
    /// The counter words and the positions of the loads not yet recorded,
    /// if any.
    pub(super) fn take_loads(&mut self) -> Option<(graphics::BufferRange, [Option<u32>; 4])> {
        if self.loads.iter().all(Option::is_none) {
            return None;
        }
        let range = self.span.cursor.as_ref()?.range.clone();
        Some((range, std::mem::take(&mut self.loads)))
    }
    pub(super) fn prepare(
        &mut self,
        allocations: &MemoryAllocationDomain,
        skipped: bool,
    ) -> crate::Result<()> {
        if self.enabled && !skipped {
            self.cursor(allocations)?;
        }
        Ok(())
    }
    fn cursor(
        &mut self,
        allocations: &MemoryAllocationDomain,
    ) -> crate::Result<&mut graphics::TransformFeedbackCursor> {
        if self.span.cursor.is_none() {
            self.span.cursor = Some(graphics::TransformFeedbackCursor {
                range: graphics::BufferRange::new(allocations.allocate_feedback_counter()?, 0, 16)?,
                written: 0,
            });
        }
        Ok(self.span.cursor.as_mut().unwrap())
    }
    /// The word holding the byte position the captures and loads of `buffer`
    /// reached, bound or not, or `None` when none wrote it.
    pub(super) fn position(&self, buffer: usize) -> crate::Result<Option<graphics::BufferRange>> {
        let Some(cursor) = &self.span.cursor else {
            return Ok(None);
        };
        if buffer >= 4 || cursor.written & (1 << buffer) == 0 {
            return Ok(None);
        }
        graphics::BufferRange::new(
            cursor.range.buffer.clone(),
            cursor.range.offset + 4 * buffer as u64,
            4,
        )
        .map(Some)
    }
    pub(super) fn spans(&self, skipped: bool) -> &[graphics::TransformFeedbackSpan] {
        if self.enabled && !skipped {
            std::slice::from_ref(&self.span)
        } else {
            &[]
        }
    }
    /// Notes that a draw was recorded into the current capture, whose end
    /// writes the counters of its bound buffers.
    pub(super) fn captured(&mut self, skipped: bool) {
        if !self.enabled || skipped {
            return;
        }
        if let Some(cursor) = &mut self.span.cursor {
            for (index, buffer) in self.span.buffers.iter().enumerate() {
                if buffer.is_some() {
                    cursor.written |= 1 << index;
                }
            }
        }
    }
}
