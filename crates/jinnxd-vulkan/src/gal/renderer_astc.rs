//! GPU conversions of ASTC textures on the render thread: the planes of
//! consecutive conversions join an open batch that records by stage
//! (`graphics::AstcBatch`), and planes the GPU cannot take convert on the
//! CPU.
use super::*;

impl Renderer {
    /// Records the queued ASTC conversions by stage on the queue
    /// conversions use, and leaves none queued.
    pub(super) fn record_astc_batch(&mut self) -> crate::Result<()> {
        if self.astc_batch.is_empty() {
            return Ok(());
        }
        self.on_queue(queues::QueueUse::ASTC_CONVERSION, |renderer| {
            let recorder = RenderRecorder::open_main(
                &mut renderer.recorder,
                &mut renderer.main_queries,
                &mut renderer.queue,
            )?;
            let staging = &renderer.allocations.buffers;
            renderer
                .astc_batch
                .record(&mut (recorder, staging), staging)
        })
    }
    /// Converts the ASTC blocks of `source` into `view`: the plane joins the
    /// open ASTC batch, which stages the blocks and records the conversion
    /// passes and the copy when it records. An output buffer whose creation
    /// failed is left out. When the scratch cannot grow, conversions stop
    /// for good: this plane and every later one convert on the CPU, and
    /// producers see [`ThreadedRenderer::astc_conversion_ready`] turn false.
    pub(super) fn convert_astc(
        &mut self,
        view: crate::gal::TextureViewId,
        source: &graphics::AstcSource,
        output: Option<graphics::AstcOutput>,
    ) -> crate::Result<()> {
        let view = self
            .slabs
            .views
            .get(view)
            .cloned()
            .map_err(crate::Error::from)?;
        let output = output.and_then(|output| match output.range.native(&self.slabs) {
            Ok(range) => Some((range, output.state)),
            Err(error) => {
                log::warn!(target: "Gpu", "ASTC conversion result not stored: {error}");
                output.state.fail();
                None
            }
        });
        let blocks = source.plane_blocks()?;
        let batched = if graphics::astc_blocks_are_zero(blocks) {
            graphics::AstcBatchBlocks::Zero
        } else {
            graphics::AstcBatchBlocks::Host(source.clone())
        };
        if self.batch_astc(source.plane, batched, output.clone(), view.clone())? {
            return Ok(());
        }
        self.convert_astc_on_cpu(view, blocks, &source.plane, output)
    }
    /// Converts the ASTC blocks of `plane` from the texels of `source` into
    /// `view` in the open ASTC batch, which copies them into the block
    /// scratch when it records. While conversions cannot run, the blocks are
    /// read back once the commands before complete, and convert on the CPU.
    #[cold]
    pub(super) fn convert_astc_from_texture(
        &mut self,
        view: crate::gal::TextureViewId,
        (source, source_offset): (crate::gal::TextureViewId, [u32; 3]),
        plane: &graphics::AstcPlane,
    ) -> crate::Result<()> {
        let view = self
            .slabs
            .views
            .get(view)
            .cloned()
            .map_err(crate::Error::from)?;
        let source = self
            .slabs
            .views
            .get(source)
            .cloned()
            .map_err(crate::Error::from)?;
        let blocks = graphics::AstcBatchBlocks::Texture {
            source: source.clone(),
            offset: source_offset,
        };
        if self.batch_astc(*plane, blocks, None, view.clone())? {
            return Ok(());
        }
        let size = plane.block_bytes();
        let [columns, rows] = plane.blocks();
        self.flush()?;
        let staging = self
            .allocations
            .buffers
            .allocate_staging(size, ash::vk::BufferUsageFlags::TRANSFER_DST)?;
        let mut batch = graphics::RenderBatch::new(self.queue.device().clone());
        batch.commands.push(RenderCommand::CopyImageToBuffer {
            source,
            destination: graphics::BufferRange::new(staging.clone(), 0, size)?,
            source_offset,
            extent: [columns, rows, 1],
            row_length: 0,
            image_height: 0,
        });
        batch.submit(&mut self.queue)?.wait()?;
        let length =
            usize::try_from(size).map_err(|_| crate::Error::Unsupported("ASTC plane size"))?;
        let mut blocks = vec![0; length];
        staging.read_host_mapped(0, &mut blocks)?;
        self.convert_astc_on_cpu(view, &blocks, plane, None)
    }
    /// Adds the conversion of `blocks` into `destination` to the open ASTC
    /// batch, recording the batch first when it has no room. False when the
    /// plane converts on the CPU instead, after the batch recorded: the
    /// programs are not ready, or the scratch could not grow, which stops
    /// GPU conversions for good.
    fn batch_astc(
        &mut self,
        plane: graphics::AstcPlane,
        blocks: graphics::AstcBatchBlocks,
        output: Option<(graphics::BufferRange, graphics::ResultState)>,
        destination: Arc<graphics::ImageView>,
    ) -> crate::Result<bool> {
        let programs = self.astc.clone();
        let Some(pair) = programs.ready() else {
            self.record_astc_batch()?;
            return Ok(false);
        };
        let place = |renderer: &mut Self| {
            renderer.astc_batch.place(
                renderer.queue.device(),
                &renderer.allocations.buffers,
                (&plane, &destination),
                &blocks,
            )
        };
        let mut placement = place(self)?;
        if matches!(placement, graphics::AstcPlacement::Full) {
            self.record_astc_batch()?;
            placement = place(self)?;
        }
        match placement {
            graphics::AstcPlacement::Placed(offsets) => {
                self.astc_batch.push(
                    self.queue.device(),
                    pair,
                    (plane, blocks),
                    offsets,
                    output,
                    destination,
                )?;
                Ok(true)
            }
            graphics::AstcPlacement::Full => {
                Err(crate::Error::Unsupported("ASTC conversion plane size"))
            }
            graphics::AstcPlacement::Unbacked(error) => {
                log::warn!(target: "Gpu", "ASTC conversions run on the CPU from now on: {error}");
                // The conversions go on without the memory, so the refusal ends no game.
                if let crate::Error::MappedMemoryShortfall(shortfall) = error
                    && let Some(limit) = self.queue.device().mapped_memory()
                {
                    limit.forget_refused(shortfall);
                }
                programs.stop();
                self.record_astc_batch()?;
                Ok(false)
            }
        }
    }
    /// Converts the ASTC `blocks` of `plane` on the CPU and uploads them into
    /// `view`, and into the stored result of `output` when given.
    #[cold]
    fn convert_astc_on_cpu(
        &mut self,
        view: Arc<graphics::ImageView>,
        blocks: &[u8],
        plane: &graphics::AstcPlane,
        output: Option<(graphics::BufferRange, graphics::ResultState)>,
    ) -> crate::Result<()> {
        let staging = self.allocations.buffers.clone();
        // Decoding allocates the whole plane; when that fails, only this
        // texture misses its texels, and its stored result holds nothing.
        let converted = match plane.convert_on_cpu(blocks) {
            Ok(converted) => crate::gal::UploadBytes::from(converted),
            Err(error) => {
                log::warn!(target: "Gpu", "ASTC texture not converted: {error}");
                if let Some((_, state)) = output {
                    state.fail();
                }
                return Ok(());
            }
        };
        let (range, state) = output.unzip();
        let staged = match range {
            Some(range) => Some((
                RenderRecorder::open_main(
                    &mut self.recorder,
                    &mut self.main_queries,
                    &mut self.queue,
                )?
                .stage(&staging, &converted)?,
                range,
            )),
            None => None,
        };
        graphics::record_converted_astc(self, plane, converted, staged, view)?;
        if let Some(state) = state {
            state.level_written();
        }
        Ok(())
    }
}
