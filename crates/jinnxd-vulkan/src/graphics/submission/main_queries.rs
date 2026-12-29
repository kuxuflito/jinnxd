use super::*;

/// Main command-buffer queries remain owned while helpers borrow descriptors.
pub(crate) struct MainQueries(MainQueryState);
#[expect(
    clippy::large_enum_variant,
    reason = "main query ownership stays inline rather than allocating at each submission"
)]
enum MainQueryState {
    Recording(QueryRecording),
    Continuation {
        device: Arc<Device>,
        pool: Arc<crate::resources::CommandPool>,
        queries: super::super::counter::BatchQueries,
        plan: super::super::counter::QueryPlan,
    },
}
impl MainQueries {
    /// Whether this owner retains an unsubmitted native command buffer.
    pub(crate) fn is_recording(&self) -> bool {
        matches!(self.0, MainQueryState::Recording(_))
    }
    /// The use of the unsubmitted native command buffer, if any.
    pub(crate) fn command_use(&self) -> Option<&Arc<crate::resources::CommandBufferUse>> {
        match &self.0 {
            MainQueryState::Recording(native) => Some(native.commands.command_use()),
            MainQueryState::Continuation { .. } => None,
        }
    }
    pub(crate) fn image_creation(owner: &mut Option<Self>) -> Result<ImageCreation<'_>> {
        if matches!(owner, Some(Self(MainQueryState::Continuation { .. }))) {
            let native = Self::take(owner)?;
            *owner = Some(Self(MainQueryState::Recording(native)));
        }
        let Some(Self(MainQueryState::Recording(native))) = owner else {
            panic!("main query recording missing");
        };
        Ok(ImageCreation {
            owner: image_creation::CreationOwner::Main(native),
        })
    }
    pub(super) fn take(owner: &mut Option<Self>) -> Result<QueryRecording> {
        match owner.take().expect("main query recording missing").0 {
            MainQueryState::Recording(native) => Ok(native),
            MainQueryState::Continuation {
                device,
                pool,
                queries,
                plan,
            } => {
                let commands = Commands::rent(pool, 1)?;
                QueryRecording::begin(&device, &commands)?;
                Ok(QueryRecording {
                    commands,
                    preload: None,
                    queries,
                    plan,
                })
            }
        }
    }
    pub(super) fn continue_from(
        queue: &mut Queue,
        previous: &mut super::super::counter::QueryPlan,
    ) -> Result<Self> {
        let mut plan = super::super::counter::QueryPlan::empty(
            queue.queries.clone(),
            queue.query_storage.pop(),
        );
        plan.continue_from(previous)?;
        Ok(Self(MainQueryState::Continuation {
            device: queue.device().clone(),
            pool: queue.command_pool()?,
            queries: super::super::counter::BatchQueries::new(queue),
            plan,
        }))
    }
    pub(crate) fn new(queue: &mut Queue, prediction: impl FnMut() -> usize) -> Result<Self> {
        let mut native = QueryRecording::new(queue)?;
        // Samples passed counts from the start. The primitive and transform
        // feedback counters start on their first reset or report: an open
        // primitive query can hang RADV on RDNA2 NGG geometry, and a stream
        // query costs every capture. Games that never request a counter must
        // not open its queries.
        let commands = [(
            super::super::CounterKind::SamplesPassed,
            super::super::counter::CounterOperation::Start,
            0,
        )];
        native
            .plan
            .append(&mut native.queries, commands, prediction)?;
        // SAFETY: These queries and the fresh main lease belong to this queue;
        // initialization is outside rendering and precedes all guest commands.
        unsafe {
            native.plan.reset(native.commands.buffers[0]);
            for index in 0..commands.len() {
                native
                    .plan
                    .boundary(queue.device(), native.commands.buffers[0], index, None);
            }
        }
        Ok(Self(MainQueryState::Recording(native)))
    }
    pub(crate) fn flush(owner: &mut Option<Self>, queue: &mut Queue) -> Result<RenderSubmission> {
        let native = Self::take(owner)?;
        let mut submission = native.submit(queue)?;
        *owner = Some(Self::continue_from(
            queue,
            &mut submission.pending.as_mut().unwrap()._queries,
        )?);
        Ok(submission)
    }
    /// Presentation can retain an unsubmitted query continuation unless image
    /// creation recorded a preload that its helpers or composition must consume.
    pub(crate) fn flush_for_presentation(
        owner: &mut Option<Self>,
        queue: &mut Queue,
    ) -> Result<Option<RenderSubmission>> {
        let current = &owner.as_ref().expect("main query recording missing").0;
        if !matches!(current, MainQueryState::Recording(native) if native.preload.is_some()) {
            return Ok(None);
        }
        Self::flush(owner, queue).map(Some)
    }
}

pub(super) struct QueryRecording {
    pub(super) commands: Commands,
    pub(super) preload: Option<buffer_upload::UploadCommands>,
    pub(super) queries: super::super::counter::BatchQueries,
    pub(super) plan: super::super::counter::QueryPlan,
}
impl QueryRecording {
    pub(super) fn initialize_image(
        &mut self,
        allocation: super::super::ImageAllocation,
    ) -> Result<Arc<NativeImage>> {
        self.preload(allocation.image().device())?
            .initialize_image(allocation)
    }
    /// The preload command buffer, begun on first use.
    pub(super) fn preload(
        &mut self,
        device: &Arc<Device>,
    ) -> Result<&mut buffer_upload::UploadCommands> {
        if self.preload.is_none() {
            self.preload = Some(buffer_upload::UploadCommands::new(device, &self.commands)?);
        }
        Ok(self.preload.as_mut().unwrap())
    }
    pub(super) fn new(queue: &mut Queue) -> Result<Self> {
        let commands = Commands::new(queue, 1)?;
        Self::begin(queue.device(), &commands)?;
        let storage = queue.query_storage.pop();
        Ok(Self {
            commands,
            preload: None,
            queries: super::super::counter::BatchQueries::new(queue),
            plan: super::super::counter::QueryPlan::empty(queue.queries.clone(), storage),
        })
    }
    fn begin(device: &Device, commands: &Commands) -> Result<()> {
        // SAFETY: The rented native lease is unsubmitted on this device.
        // Begin precedes any query or guest commands.
        unsafe {
            device.raw.begin_command_buffer(
                commands.buffers[0],
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        Ok(())
    }
    fn submit(mut self, queue: &mut Queue) -> Result<RenderSubmission> {
        let device = queue.device();
        let command = self.commands.buffers[0];
        // This independent main lease records no rendering, so no query is open.
        let preload = self
            .preload
            .take()
            .map(|preload| preload.submit(queue))
            .transpose()?;
        let fence = Arc::new(Fence::pooled(queue, FencePurpose::Render)?);
        let mut pending = Pending::new(
            self.plan,
            fence,
            self.commands.into_lease(),
            RenderResults {
                readbacks: Vec::new(),
                query_storage: None,
            },
            Vec::new(),
            Vec::new(),
        );
        pending._preload = preload;
        // Preload completion ownership is installed before native end/submit
        // can fail, including the query-only flush while descriptors are lent.
        // SAFETY: This independent main lease is recording outside rendering;
        // its queries ended before continuation and Pending retains their pages.
        unsafe {
            pending._queries.finish(command);
            device.raw.end_command_buffer(command)?;
        }
        pending.submit(queue, command, &mut self.queries)?;
        Ok(RenderSubmission {
            pending: Some(pending),
        })
    }
}
