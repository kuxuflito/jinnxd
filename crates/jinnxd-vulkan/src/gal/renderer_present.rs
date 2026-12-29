use super::*;

struct MainPresentation<'a> {
    recorder: &'a mut Option<RenderRecorder>,
    main_queries: &'a mut Option<graphics::MainQueries>,
    pending: &'a mut VecDeque<super::super::counter::PendingSubmission>,
    syncs: &'a mut Vec<Arc<super::super::sync::SyncPoint>>,
    arrays: &'a mut ArrayTable,
    sparse: &'a mut graphics::SparseBindings,
    auto_flush: &'a mut graphics::auto_flush::AutoFlush,
    clock: &'a jinnxd_common::host_time::HostInstant,
}
impl MainPresentation<'_> {
    fn flush_queries(&mut self, queue: &mut Queue) -> crate::Result<()> {
        self.auto_flush.register_flush(self.clock.elapsed());
        let native = if self
            .main_queries
            .as_ref()
            .expect("main query recording missing")
            .is_recording()
        {
            Some(graphics::MainQueries::flush(self.main_queries, queue)?)
        } else {
            None
        };
        self.finish_queries(queue, native)
    }
    fn finish_queries(
        &mut self,
        queue: &mut Queue,
        native: Option<graphics::RenderSubmission>,
    ) -> crate::Result<()> {
        if let Some(native) = native {
            self.pending
                .push_back(super::super::counter::PendingSubmission::new(native));
        }
        Renderer::retire_submissions(queue, self.pending, self.sparse)?;
        queue.drain_submissions();
        Ok(())
    }
}
impl super::super::PresentationCommands for MainPresentation<'_> {
    fn image_creation<'a>(
        &'a mut self,
        _: impl FnOnce() -> crate::Result<graphics::ImageCreation<'a>>,
    ) -> crate::Result<graphics::ImageCreation<'a>> {
        graphics::MainQueries::image_creation(self.main_queries)
    }
    fn acquired(&mut self, queue: &mut Queue) -> crate::Result<()> {
        self.auto_flush.register_flush(self.clock.elapsed());
        Renderer::submit_recording(
            queue,
            self.recorder,
            self.main_queries,
            self.pending,
            self.syncs,
            self.sparse,
        )?;
        Renderer::finish_submission(queue, self.arrays, self.pending, self.sparse)?;
        queue.drain_submissions();
        Ok(())
    }
    fn effect_capture(&mut self, queue: &mut Queue) -> crate::Result<()> {
        self.flush_queries(queue)
    }
    fn before_submit(&mut self, queue: &mut Queue) -> crate::Result<()> {
        self.auto_flush.register_flush(self.clock.elapsed());
        let native = graphics::MainQueries::flush_for_presentation(self.main_queries, queue)?;
        self.finish_queries(queue, native)
    }
}

impl Renderer {
    pub(super) fn present(
        &mut self,
        presenter: &mut impl WindowPresenter,
        texture: super::super::TextureViewId,
        crop: super::super::ImageCrop,
        swap: Box<dyn FnOnce() + Send>,
    ) -> crate::Result<()> {
        self.shared.frame.entered();
        self.auto_flush
            .present_wait(self.shared.sync.take_wait_duration());
        let texture = self.slabs.views.get(texture).cloned()?;
        let mut main = MainPresentation {
            recorder: &mut self.recorder,
            main_queries: &mut self.main_queries,
            pending: &mut self.pending,
            syncs: &mut self.recording_syncs,
            arrays: &mut self.state.arrays,
            sparse: &mut self.sparse,
            auto_flush: &mut self.auto_flush,
            clock: &self.clock,
        };
        presenter.present(&mut self.queue, &mut main, texture, crop, swap)?;
        Ok(())
    }
}
