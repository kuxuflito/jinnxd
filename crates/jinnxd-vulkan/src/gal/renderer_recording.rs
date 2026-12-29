use super::*;

/// Disjoint access to main and independent helper recordings while the
/// canonical helper programs remain borrowed from the render loop.
pub(super) struct RenderCommands<'a> {
    queue: &'a mut Queue,
    recorder: &'a mut Option<RenderRecorder>,
    main_queries: &'a mut Option<graphics::MainQueries>,
    staging: &'a Arc<graphics::MemoryAllocationDomain>,
    auto_flush: &'a mut graphics::auto_flush::AutoFlush,
    clock: &'a jinnxd_common::host_time::HostInstant,
    arrays: &'a mut ArrayTable,
    pending: &'a mut VecDeque<super::super::counter::PendingSubmission>,
    sparse: &'a mut graphics::SparseBindings,
    syncs: &'a mut Vec<Arc<super::super::sync::SyncPoint>>,
}
impl<'a> RenderCommands<'a> {
    pub(super) fn finish_flush(&mut self) -> crate::Result<()> {
        Renderer::finish_submission(self.queue, self.arrays, self.pending, self.sparse)
    }
    pub(super) fn retire(&mut self) -> crate::Result<()> {
        Renderer::retire_submissions(self.queue, self.pending, self.sparse)
    }
    pub(super) fn borrow(
        renderer: &'a mut Renderer,
    ) -> (Self, &'a super::super::helpers::ImageHelpers) {
        (
            Self {
                queue: &mut renderer.queue,
                recorder: &mut renderer.recorder,
                main_queries: &mut renderer.main_queries,
                staging: &renderer.allocations.buffers,
                auto_flush: &mut renderer.auto_flush,
                clock: &renderer.clock,
                arrays: &mut renderer.state.arrays,
                pending: &mut renderer.pending,
                sparse: &mut renderer.sparse,
                syncs: &mut renderer.recording_syncs,
            },
            &renderer.helpers,
        )
    }
}
impl graphics::HelperCommands for RenderCommands<'_> {
    fn device(&self) -> &Arc<Device> {
        self.queue.device()
    }
    fn record(&mut self, command: RenderCommand) -> crate::Result<()> {
        let recorder = RenderRecorder::open_main(self.recorder, self.main_queries, self.queue)?;
        recorder.record_command(&command, self.staging)
    }
    fn finish_helper(&mut self) {
        graphics::finish_main_helper(self.recorder.as_mut(), self.queue);
    }
    fn parameters(&mut self, words: &[u32]) -> crate::Result<graphics::BufferRange> {
        RenderRecorder::open_main(self.recorder, self.main_queries, self.queue)?
            .parameters(self.staging, words)
    }
    fn render_access(&mut self) -> Option<&mut graphics::RenderAccess> {
        graphics::render_access(self.recorder.as_mut(), self.queue)
    }
}
impl graphics::HelperSubmissions for RenderCommands<'_> {
    fn flush(&mut self) -> crate::Result<()> {
        self.auto_flush.register_flush(self.clock.elapsed());
        Renderer::submit_recording(
            self.queue,
            self.recorder,
            self.main_queries,
            self.pending,
            self.syncs,
            self.sparse,
        )?;
        self.finish_flush()
    }
    fn with_helper(
        &mut self,
        record: impl FnOnce(&mut dyn graphics::HelperCommands) -> crate::Result<()>,
    ) -> crate::Result<()> {
        self.flush()?;
        let mut helper = graphics::QueueRecording::new(self.queue, self.staging);
        record(&mut helper)?;
        for native in helper.finish()? {
            self.pending
                .push_back(super::super::counter::PendingSubmission::new(native));
        }
        self.retire()
    }
}

impl graphics::NativeCopyCommands for RenderCommands<'_> {
    fn aliased_blit(
        &mut self,
        source: Arc<graphics::ImageView>,
        destination: Arc<graphics::ImageView>,
        regions: graphics::CopyToRegions,
    ) -> crate::Result<()> {
        RenderRecorder::open_main(self.recorder, self.main_queries, self.queue)?.blit_aliases(
            &source,
            &destination,
            regions,
            |recorder, allocation| recorder.initialize_image(allocation),
        )
    }
}
