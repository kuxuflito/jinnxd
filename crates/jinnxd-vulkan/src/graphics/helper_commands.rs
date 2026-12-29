//! Command recording and submission interfaces for graphics helper operations.
use super::{
    BufferRange, DescriptorElement, ImageView, MemoryAllocationDomain, NativeSampler,
    RenderCommand, RenderRecorder, RenderSubmission, descriptor::DescriptorSetUpdater,
    render_access::RenderAccess,
};
use crate::{Device, Queue, Result};
use std::sync::Arc;

/// A command buffer a helper records into as it issues each command.
pub(crate) trait HelperCommands {
    fn device(&self) -> &Arc<Device>;
    /// Records `command` into the current command buffer.
    fn record(&mut self, command: RenderCommand) -> Result<()>;
    /// Completes one helper operation after all its draws and dispatches.
    fn finish_helper(&mut self);
    /// Stores `words` in staging owned by the current command buffer: the
    /// helper parameters bound by every command of the operation, or
    /// constant data the operation copies from.
    fn parameters(&mut self, words: &[u32]) -> Result<BufferRange>;
    /// The device's render access, if the command buffer is the render
    /// loop's; helpers cache converted copies only with it.
    fn render_access(&mut self) -> Option<&mut RenderAccess>;
}

/// A binding of a helper dispatch or draw, borrowed from the helper that records it.
#[derive(Clone, Copy)]
pub(crate) enum HelperBinding<'a> {
    Buffer(&'a BufferRange),
    Image {
        view: &'a Arc<ImageView>,
        sampler: Option<&'a Arc<NativeSampler>>,
    },
    Sampler(&'a Arc<NativeSampler>),
}
impl<'a> HelperBinding<'a> {
    /// A view bound without a sampler.
    pub(crate) fn image(view: &'a Arc<ImageView>) -> Self {
        Self::Image {
            view,
            sampler: None,
        }
    }
    /// The binding of `elements`, a helper binding's single element, when its kind is one a
    /// helper binds.
    pub(crate) fn of(elements: &'a [DescriptorElement]) -> Option<Self> {
        match elements.first()? {
            DescriptorElement::Buffer(range) => Some(Self::Buffer(range)),
            DescriptorElement::Image { view, sampler } => Some(Self::Image {
                view,
                sampler: sampler.as_ref(),
            }),
            DescriptorElement::Sampler(sampler) => Some(Self::Sampler(sampler)),
            _ => None,
        }
    }
}

/// Helper commands that may submit the current command buffer.
pub(crate) trait HelperSubmissions: HelperCommands {
    /// Submits the current command buffer; the next command starts another.
    /// Scoped helper operations flush before and after their commands.
    fn flush(&mut self) -> Result<()>;
    /// Records on a scoped helper command buffer after the main flush.
    fn with_helper(
        &mut self,
        record: impl FnOnce(&mut dyn HelperCommands) -> Result<()>,
    ) -> Result<()>;
}

/// A pipeline owned by a presentation effect. Its descriptor updater
/// retains the effect's bindings independently of the shared helper pipeline.
#[derive(Default)]
pub(crate) struct HelperPipeline {
    pub(super) updater: DescriptorSetUpdater,
}

/// Helper commands an effect records on a pipeline of its own.
pub(crate) trait EffectCommands: HelperCommands {
    /// Records `command` on `pipeline` instead of the shared helper pipeline.
    fn record_on(&mut self, command: RenderCommand, pipeline: &mut HelperPipeline) -> Result<()>;
    fn image_creation(&mut self) -> Result<super::ImageCreation<'_>>;
}

/// Helper commands on a queue outside the renderer's recording (background
/// copies, presentation effects, standalone conversions): one recording,
/// submitted at each flush and at [`finish`](Self::finish).
pub(crate) struct QueueRecording<'a> {
    queue: &'a mut Queue,
    staging: &'a Arc<MemoryAllocationDomain>,
    recorder: Option<RenderRecorder>,
    submissions: Vec<RenderSubmission>,
}
impl<'a> QueueRecording<'a> {
    pub(crate) fn new(queue: &'a mut Queue, staging: &'a Arc<MemoryAllocationDomain>) -> Self {
        Self {
            queue,
            staging,
            recorder: None,
            submissions: Vec::new(),
        }
    }
    fn recorder(&mut self) -> Result<&mut RenderRecorder> {
        RenderRecorder::open(&mut self.recorder, self.queue)
    }
    pub(crate) fn image_creation(&mut self) -> Result<super::ImageCreation<'_>> {
        RenderRecorder::open(&mut self.recorder, self.queue)?;
        Ok(self.recorder.as_mut().unwrap().temporary_images(self.queue))
    }
    /// Submits the open recording; the submissions in order.
    pub(crate) fn finish(self) -> Result<Vec<RenderSubmission>> {
        self.finish_before_submit(|_| Ok(()))
    }
    pub(crate) fn finish_before_submit(
        mut self,
        before_submit: impl FnOnce(&mut Queue) -> Result<()>,
    ) -> Result<Vec<RenderSubmission>> {
        if self.recorder.is_some() {
            self.submissions
                .try_reserve(1)
                .map_err(|_| crate::Error::Unsupported("helper submission metadata"))?;
            let mut closed = self.recorder.take().unwrap().close(self.queue);
            before_submit(closed.queue())?;
            self.submissions.push(closed.submit()?);
        } else {
            before_submit(self.queue)?;
        }
        Ok(std::mem::take(&mut self.submissions))
    }
}
impl HelperCommands for QueueRecording<'_> {
    fn device(&self) -> &Arc<Device> {
        self.queue.device()
    }
    fn record(&mut self, command: RenderCommand) -> Result<()> {
        let staging = self.staging;
        self.recorder()?.record_command(&command, staging)
    }
    fn finish_helper(&mut self) {
        if let Some(recorder) = &mut self.recorder {
            recorder.end_helper();
        }
    }
    fn parameters(&mut self, words: &[u32]) -> Result<BufferRange> {
        let staging = self.staging;
        self.recorder()?.parameters(staging, words)
    }
    fn render_access(&mut self) -> Option<&mut RenderAccess> {
        super::render_access(self.recorder.as_mut(), self.queue)
    }
}
impl EffectCommands for QueueRecording<'_> {
    fn image_creation(&mut self) -> Result<super::ImageCreation<'_>> {
        self.image_creation()
    }
    fn record_on(&mut self, command: RenderCommand, pipeline: &mut HelperPipeline) -> Result<()> {
        let staging = self.staging;
        self.recorder()?.record_on(pipeline, &command, staging)
    }
}
impl HelperSubmissions for QueueRecording<'_> {
    fn with_helper(
        &mut self,
        record: impl FnOnce(&mut dyn HelperCommands) -> Result<()>,
    ) -> Result<()> {
        self.flush()?;
        record(self)?;
        self.flush()
    }
    fn flush(&mut self) -> Result<()> {
        if self.recorder.is_some() {
            self.submissions
                .try_reserve(1)
                .map_err(|_| crate::Error::Unsupported("helper submission metadata"))?;
            let recorder = self.recorder.take().unwrap();
            self.submissions.push(recorder.submit(self.queue)?);
        }
        Ok(())
    }
}
impl Drop for QueueRecording<'_> {
    /// A recording left open by an error returns its staging and descriptor
    /// sets to the queue.
    fn drop(&mut self) {
        if let Some(recorder) = self.recorder.take() {
            recorder.abandon(self.queue);
        }
    }
}

impl super::NativeCopyCommands for QueueRecording<'_> {
    fn aliased_blit(
        &mut self,
        source: Arc<super::ImageView>,
        destination: Arc<super::ImageView>,
        regions: super::CopyToRegions,
    ) -> Result<()> {
        RenderRecorder::open(&mut self.recorder, self.queue)?;
        let queue = &mut *self.queue;
        self.recorder.as_mut().unwrap().blit_aliases(
            &source,
            &destination,
            regions,
            |recorder, allocation| recorder.temporary_images(queue).initialize(allocation),
        )
    }
}
