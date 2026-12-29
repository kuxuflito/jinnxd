use super::*;

/// Texture operations used by a complete tracking action. A producer queues
/// them; the borrowed render-consumer implementation records them directly.
pub trait TextureIo {
    fn device(&self) -> &Arc<Device>;
    fn create_texture_with_view_formats(
        &mut self,
        info: super::super::TextureInfo,
        formats: &[ash::vk::Format],
        mutable: bool,
    ) -> crate::Result<Texture>;
    fn create_texture_view_with_format(
        &mut self,
        texture: Texture,
        info: ViewInfo,
        format: crate::Format,
    ) -> crate::Result<TextureView>;
    fn copy_texture_scaled(
        &mut self,
        source: &TextureView,
        destination: &TextureView,
        source_region: [[i32; 2]; 2],
        destination_region: [[i32; 2]; 2],
        linear: bool,
    ) -> crate::Result<()>;
    fn with_texture_data<R>(
        &mut self,
        view: &TextureView,
        selection: Option<[u32; 2]>,
        action: impl FnOnce(&[u8]) -> R,
    ) -> super::super::Result<R>;
}
impl TextureIo for &ThreadedRenderer {
    fn device(&self) -> &Arc<Device> {
        ThreadedRenderer::device(self)
    }
    fn create_texture_with_view_formats(
        &mut self,
        info: super::super::TextureInfo,
        formats: &[ash::vk::Format],
        mutable: bool,
    ) -> crate::Result<Texture> {
        ThreadedRenderer::create_texture_with_view_formats(self, info, formats, mutable)
    }
    fn create_texture_view_with_format(
        &mut self,
        texture: Texture,
        info: ViewInfo,
        format: crate::Format,
    ) -> crate::Result<TextureView> {
        ThreadedRenderer::create_texture_view_with_format(self, texture, info, format)
    }
    fn copy_texture_scaled(
        &mut self,
        source: &TextureView,
        destination: &TextureView,
        source_region: [[i32; 2]; 2],
        destination_region: [[i32; 2]; 2],
        linear: bool,
    ) -> crate::Result<()> {
        ThreadedRenderer::copy_texture_scaled(
            self,
            source,
            destination,
            source_region,
            destination_region,
            linear,
        )
    }
    fn with_texture_data<R>(
        &mut self,
        view: &TextureView,
        selection: Option<[u32; 2]>,
        action: impl FnOnce(&[u8]) -> R,
    ) -> super::super::Result<R> {
        ThreadedRenderer::with_texture_data(self, view, selection, action)
    }
}

/// A lexical capability supplied only while the render consumer executes an
/// entire tracking action. It cannot publish a command back to that consumer.
/// The textures and views it is handed resolve through their owners' cells,
/// not the render thread's tables: a guest thread's texture enters the table
/// only when its install, queued behind the running action, runs.
pub struct NativeTextureIo<'a>(pub(super) &'a mut Renderer);
impl NativeTextureIo<'_> {
    pub(super) fn allocate(
        &mut self,
        info: graphics::ImageInfo,
        formats: &[ash::vk::Format],
        mutable: bool,
    ) -> crate::Result<Arc<graphics::NativeImage>> {
        let mut allocation = if mutable {
            self.0
                .allocations
                .images
                .allocate_mutable_image_uninitialized(info, formats)?
        } else {
            self.0
                .allocations
                .images
                .allocate_image_uninitialized(info, formats)?
        };
        allocation.bind_mip_tail(&self.0.queue, &mut self.0.sparse.image_binds)?;
        match &mut self.0.recorder {
            Some(recorder) => recorder.initialize_image(allocation),
            None => graphics::MainQueries::image_creation(&mut self.0.main_queries)?
                .initialize(allocation),
        }
    }
    pub(super) fn texture_data(
        &mut self,
        view: Arc<graphics::ImageView>,
        info: &super::super::TextureInfo,
        selection: Option<[u32; 2]>,
    ) -> crate::Result<super::super::FlushData> {
        self.0.flush()?;
        self.0.flush.texture_data(
            &self.0.allocations,
            &mut self.0.queue,
            view,
            info,
            selection,
        )
    }
    pub(in crate::gal) fn shader_blit(
        &mut self,
        operation: graphics::ShaderBlit,
    ) -> crate::Result<()> {
        let (mut commands, helpers) = RenderCommands::borrow(self.0);
        operation.record(&mut commands, |kind| helpers.native(kind))
    }
    pub(super) fn copy_scaled(
        &mut self,
        source: Arc<graphics::ImageView>,
        destination: Arc<graphics::ImageView>,
        regions: graphics::CopyToRegions,
    ) -> crate::Result<()> {
        let (mut commands, helpers) = RenderCommands::borrow(self.0);
        graphics::copy_to(&mut commands, source, destination, regions, |kind| {
            helpers.native(kind)
        })
    }
}

impl TextureIo for NativeTextureIo<'_> {
    fn device(&self) -> &Arc<Device> {
        self.0.queue.device()
    }
    fn create_texture_with_view_formats(
        &mut self,
        info: super::super::TextureInfo,
        formats: &[ash::vk::Format],
        mutable: bool,
    ) -> crate::Result<Texture> {
        let (texture, native) = Texture::new(&self.0.shared, info);
        let created = self
            .allocate(info.image, formats, mutable)
            .map_err(Arc::new);
        let created = super::super::slab::Creation::new(&native).complete(created);
        self.0.slabs.textures.insert(texture.id(), created);
        Ok(texture)
    }
    fn create_texture_view_with_format(
        &mut self,
        texture: Texture,
        info: ViewInfo,
        format: crate::Format,
    ) -> crate::Result<TextureView> {
        let created = texture.created_native().and_then(|native| {
            native
                .view_with_format(info.clone(), format.vulkan())
                .map_err(Arc::new)
        });
        let (view, native) = TextureView::new(&self.0.shared, texture, info, format);
        let created = super::super::slab::Creation::new(&native).complete(created);
        self.0.slabs.views.insert(view.id(), created);
        Ok(view)
    }
    fn copy_texture_scaled(
        &mut self,
        source: &TextureView,
        destination: &TextureView,
        source_region: [[i32; 2]; 2],
        destination_region: [[i32; 2]; 2],
        linear: bool,
    ) -> crate::Result<()> {
        let regions = graphics::CopyToRegions {
            source: source_region,
            destination: destination_region,
            linear,
            formats: [source.format(), destination.format()],
            samples: [
                source.texture_info().samples,
                destination.texture_info().samples,
            ],
        };
        self.copy_scaled(
            source.created_native()?,
            destination.created_native()?,
            regions,
        )
    }
    fn with_texture_data<R>(
        &mut self,
        view: &TextureView,
        selection: Option<[u32; 2]>,
        action: impl FnOnce(&[u8]) -> R,
    ) -> super::super::Result<R> {
        self.texture_data(view.created_native()?, view.texture_info(), selection)
            .map_err(Arc::new)?
            .with(action)
            .map_err(Arc::new)
    }
}
