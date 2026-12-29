use super::{
    BufferHandle, Sampler, Texture, TextureView,
    arrays::ArrayTable,
    background::{BackgroundResources, PersistentFlushBuffer, ReadbackData},
    command::{ColdCommand, Command, IndexBuffer, State},
    pipeline::ThreadedPipeline,
    reply,
    span_pool::Spans,
    stream::{self, Item},
    window::{ThreadedWindow, WindowPresenter},
};
use crate::{
    Device, Queue,
    graphics::{self, NativeBuffer, RenderCommand, RenderRecorder, SamplerInfo, ViewInfo},
};
use jinnxd_common::host_time::HostInstant;
use std::{collections::VecDeque, ops::ControlFlow, sync::Arc};

/// Bounds command execution between polls of the owner's input and window state.
const POLL_COMMAND_LIMIT: usize = 256;

#[derive(Clone)]
pub(crate) struct ProgramCommandSender(Arc<stream::Shared>);
impl ProgramCommandSender {
    pub(crate) fn bind_program(&self, program: &super::Program) {
        program.bind_renderer(&self.0);
    }
    pub(crate) fn create(
        &self,
        request: crate::compute::compiler::ProgramRequest,
    ) -> crate::Result<()> {
        self.0.send_cold(ColdCommand::CreateProgram(request))
    }
}

/// The renderer's buffer and image domains, conversion and image helper programs and queue,
/// which the host graphics driver's recorder and submit threads use too.
pub(crate) struct DriverShared {
    pub(crate) queue: crate::device::QueueTarget,
    pub(crate) buffers: Arc<graphics::MemoryAllocationDomain>,
    pub(crate) images: Arc<graphics::MemoryAllocationDomain>,
    pub(crate) compiler: Arc<crate::compute::ComputeCompiler>,
    pub(crate) astc: Arc<graphics::AstcPrograms>,
    pub(crate) block_linear: Arc<graphics::BlockLinearProgram>,
    pub(crate) helpers: Arc<super::helpers::ImageHelpers>,
}

#[derive(Clone)]
pub struct ThreadedRenderer {
    compiler: Arc<crate::compute::ComputeCompiler>,
    pub(super) shared: Arc<stream::Shared>,
    background: Arc<BackgroundResources>,
    allocations: Arc<super::allocations::Allocations>,
    queue: crate::device::QueueTarget,
    helpers: Arc<super::helpers::ImageHelpers>,
    astc: Arc<graphics::AstcPrograms>,
    /// The host graphics driver's block-linear load program.
    block_linear: Arc<graphics::BlockLinearProgram>,
    pipeline: ThreadedPipeline,
    window: ThreadedWindow,
}
impl ThreadedRenderer {
    /// Creates a renderer sharing the supplied image and buffer allocation domains.
    pub fn with_domains(
        queue: Queue,
        compiler: Arc<crate::compute::ComputeCompiler>,
        images: Arc<graphics::MemoryAllocationDomain>,
        buffers: Arc<graphics::MemoryAllocationDomain>,
    ) -> crate::Result<(super::GalProducer, RenderLoop)> {
        let allocations =
            super::allocations::Allocations::from_domains(queue.device(), images, buffers)?;
        Self::with_allocations(queue, compiler, allocations)
    }
    fn with_allocations(
        mut queue: Queue,
        compiler: Arc<crate::compute::ComputeCompiler>,
        allocations: super::allocations::Allocations,
    ) -> crate::Result<(super::GalProducer, RenderLoop)> {
        if compiler
            .native_device()
            .is_none_or(|device| !Arc::ptr_eq(device, queue.device()))
        {
            return Err(crate::Error::Unsupported("GAL compiler device mismatch"));
        }
        let (shared, consumer) = stream::channel(queue.device().clone());
        let programs = crate::compute::compiler::ProgramQueue::new(
            &compiler,
            ProgramCommandSender(shared.clone()),
        )?;
        let allocations = Arc::new(allocations);
        let background = Arc::new(BackgroundResources::new(allocations.clone()));
        let helpers = Arc::new(super::helpers::image_helpers(
            &compiler,
            &allocations.buffers,
        )?);
        let conversions = super::helpers::conversions(&compiler, &allocations.buffers)?;
        let astc = Arc::new(graphics::AstcPrograms::prepare(&compiler)?);
        let block_linear = Arc::new(graphics::BlockLinearProgram::prepare(&compiler)?);
        let renderer = Self {
            compiler: compiler.clone(),
            pipeline: ThreadedPipeline {
                shared: shared.clone(),
            },
            window: ThreadedWindow {
                shared: shared.clone(),
            },
            queue: queue.target(),
            helpers: helpers.clone(),
            astc: astc.clone(),
            block_linear,
            shared: shared.clone(),
            background,
            allocations: allocations.clone(),
        };
        let mut auto_flush = graphics::auto_flush::AutoFlush::new();
        let main_queries =
            graphics::MainQueries::new(&mut queue, || auto_flush.remaining_queries())?;
        let consumer = RenderLoop {
            consumer,
            handle: renderer.clone(),
            renderer: Renderer {
                shared: shared.clone(),
                queue,
                compiler,
                programs,
                slabs: super::resources::Slabs::default(),
                buffer_textures: Default::default(),
                allocations,
                helpers,
                state: PipelineState::default(),
                counter_events: shared.initial_counter_events.clone(),
                host_counter_access: None,
                conversions,
                astc,
                astc_batch: graphics::AstcBatch::default(),
                defaults: None,
                recorder: None,
                main_queries: Some(main_queries),
                pending: VecDeque::new(),
                sparse: Default::default(),
                flush: PersistentFlushBuffer::default(),
                recording_syncs: Vec::new(),
                auto_flush,
                clock: HostInstant::now(),
                queues: Default::default(),
                copy_run: Vec::with_capacity(graphics::MAX_SHARED_COPIES),
                guest_buffer_access: super::BufferAccess::DEFAULT,
            },
            started: false,
            finished: false,
            failure: None,
        };
        Ok((super::GalProducer::new(renderer), consumer))
    }
    /// The buffer domain of the renderer's buffers and of its queue's staging
    /// ring.
    pub fn buffer_domain(&self) -> &Arc<graphics::MemoryAllocationDomain> {
        &self.allocations.buffers
    }
    /// The image allocation domain shared by renderer textures and presentation effects.
    pub fn image_domain(&self) -> &Arc<graphics::MemoryAllocationDomain> {
        &self.allocations.images
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.shared.device
    }
    pub fn bind_gpu_thread(&self) {
        self.shared.bind_gpu();
    }
    pub fn is_gpu_thread(&self) -> bool {
        self.shared.is_gpu_thread()
    }
    /// Makes the render thread sleep as soon as it runs out of commands, without first spinning
    /// for more: for an owner that sends only presentation and resource work, which arrives far
    /// behind the render thread's last drain.
    pub fn sleep_when_empty(&self) {
        self.shared.stream.sleep_when_empty();
    }
    pub fn pipeline(&self) -> &ThreadedPipeline {
        &self.pipeline
    }
    pub fn window(&self) -> &ThreadedWindow {
        &self.window
    }
    pub fn image_helpers(&self) -> impl Iterator<Item = super::ImageHelper> + '_ {
        self.helpers.kinds().map(|kind| super::ImageHelper {
            kind,
            shared: self.shared.clone(),
        })
    }
    pub fn create_buffer(
        &self,
        size: i32,
        access: super::BufferAccess,
    ) -> crate::Result<BufferHandle> {
        let (buffer, result) = self.shared.buffers.create(&self.shared.ids.buffers);
        self.shared.send_cold(ColdCommand::CreateBuffer {
            buffer,
            size,
            access,
            result,
        })?;
        Ok(buffer)
    }
    /// A buffer retained by a frontend owner until explicit disposal or drop.
    pub fn create_owned_buffer(
        &self,
        size: i32,
        access: super::BufferAccess,
    ) -> crate::Result<super::OwnedBuffer> {
        self.create_buffer(size, access)
            .map(|handle| super::OwnedBuffer::new(handle, size, &self.shared))
    }
    /// The device address of the buffer's first byte, fixed while the
    /// handle lives.
    ///
    /// # Errors
    /// [`crate::Error::MissingDeviceFeature`] when the device has no device
    /// addresses; an error when the buffer has none, as a sparse buffer.
    pub fn buffer_device_address(&self, buffer: &BufferHandle) -> crate::Result<u64> {
        if self.shared.is_gpu_thread() {
            let (result, receive) = reply::channel();
            self.shared.send_cold(ColdCommand::GetBufferDeviceAddress {
                buffer: *buffer,
                result,
            })?;
            receive.wait()
        } else {
            self.shared.buffers.native(*buffer)?.device_address()
        }
    }
    /// Imports `pages` as a storage buffer with a device address, through
    /// the import the device's [`crate::DeviceAddresses`] names, with the
    /// ranges back to back. The buffer keeps the pages' backing until it is
    /// deleted and the submissions
    /// that use it complete.
    ///
    /// # Errors
    /// [`crate::Error::MissingDeviceFeature`] when the device has no device
    /// addresses, [`crate::Error::Udmabuf`] when udmabuf cannot make a
    /// dma-buf of the pages, and a Vulkan error when the driver refuses the
    /// import.
    pub fn import_guest_memory(
        &self,
        pages: crate::GuestMemoryPages,
        uses: crate::GuestMemoryUse,
    ) -> crate::Result<super::ImportedGuestMemory> {
        // At most `GUEST_IMPORT_MAX_BYTES`, which fits.
        let size = pages.size() as i32;
        let (buffer, result) = self.shared.buffers.create(&self.shared.ids.buffers);
        let (address, receive) = reply::channel();
        self.shared.send_cold(ColdCommand::ImportGuestMemory {
            buffer,
            pages,
            uses,
            result,
            address,
        })?;
        let buffer = super::OwnedBuffer::new(buffer, size, &self.shared);
        let device_address = receive.wait()?;
        Ok(super::ImportedGuestMemory {
            buffer,
            device_address,
        })
    }
    /// A buffer of `size` bytes in mapped host memory, and its native buffer.
    pub(crate) fn create_host_buffer(
        &self,
        size: i32,
    ) -> crate::Result<(super::OwnedBuffer, Arc<graphics::NativeBuffer>)> {
        let buffer = self.create_owned_buffer(size, super::BufferAccess::HOST_MEMORY)?;
        let native = self.shared.buffers.native(*buffer)?;
        Ok((buffer, native))
    }
    /// Creates a buffer of `size` bytes in host memory with a device address
    /// and a mapping, cleared to zero.
    pub fn create_mapped_buffer(&self, size: i32) -> crate::Result<super::MappedBuffer> {
        let buffer = self.create_owned_buffer(size, super::BufferAccess::HOST_MEMORY)?;
        let native = self.shared.buffers.native(*buffer)?;
        let device_address = native.inner.device_address()?;
        native.inner.write_at(0, &vec![0; size as usize])?;
        Ok(super::MappedBuffer {
            buffer,
            device_address,
            native,
        })
    }
    pub fn delete_buffer(&self, buffer: BufferHandle) -> crate::Result<()> {
        self.shared.release(buffer)
    }
    pub fn delete_sampler(&self, sampler: Sampler) {
        sampler.delete();
    }
    pub fn create_sparse_buffer(
        &self,
        bindings: Vec<super::SparseBinding>,
    ) -> crate::Result<BufferHandle> {
        let (buffer, result) = self.shared.buffers.create(&self.shared.ids.buffers);
        self.shared.send_cold(ColdCommand::CreateSparseBuffer {
            buffer,
            bindings,
            result,
        })?;
        Ok(buffer)
    }
    pub fn create_buffer_view(
        &self,
        range: super::BufferRange,
        format: ash::vk::Format,
    ) -> crate::Result<super::BufferView> {
        let view = super::BufferView::new(&self.shared);
        self.shared.send(Command::CreateBufferView {
            view: view.id(),
            range,
            format,
        })?;
        Ok(view)
    }
    /// Copies `output.len()` bytes at `offset` into `output`.
    pub fn get_buffer_data(
        &self,
        buffer: &BufferHandle,
        offset: u64,
        output: &mut [u8],
    ) -> super::Result<()> {
        self.buffer_data(buffer, offset, output.len() as u64)?
            .read_into(output)
            .map_err(Arc::new)
    }
    /// Lends `size` bytes at `offset` to `action` for reading in place.
    pub fn with_buffer_data<R>(
        &self,
        buffer: &BufferHandle,
        offset: u64,
        size: u64,
        action: impl FnOnce(jinnxd_memory::copy::SharedBytes<'_>) -> R,
    ) -> super::Result<R> {
        self.buffer_data(buffer, offset, size)?
            .with_bytes(action)
            .map_err(Arc::new)
    }
    fn buffer_data(
        &self,
        buffer: &BufferHandle,
        offset: u64,
        size: u64,
    ) -> super::Result<super::ReadbackData> {
        Ok(if self.shared.is_gpu_thread() {
            let (result, receive) = reply::channel();
            self.shared
                .send_cold(ColdCommand::GetBufferData {
                    buffer: *buffer,
                    offset,
                    size,
                    result,
                })
                .map_err(Arc::new)?;
            receive.wait().map_err(Arc::new)?
        } else {
            self.background
                .buffer_data(
                    &self.queue,
                    self.shared.buffers.native(*buffer)?,
                    offset,
                    size,
                )
                .map_err(Arc::new)?
        })
    }
    /// Reads only the rectangles whose physical storage a guest thread accessed.
    pub fn read_driver_image_regions(
        &self,
        regions: &[crate::driver::ImageRegionRead],
    ) -> crate::Result<Vec<u8>> {
        self.background.image_regions(&self.queue, regions)
    }
    /// Copies `output.len()` bytes from a host-driver buffer at `offset` on the calling thread.
    /// The caller must wait for all driver timeline writes to `buffer` before calling.
    pub fn read_driver_buffer(
        &self,
        buffer: Arc<graphics::NativeBuffer>,
        offset: u64,
        output: &mut [u8],
    ) -> super::Result<()> {
        self.background
            .buffer_data(&self.queue, buffer, offset, output.len() as u64)
            .and_then(|data| data.read_into(output))
            .map_err(Arc::new)
    }
    /// Reads the levels and layers of a host-driver image on the calling thread. The driver
    /// orders its writes through its own timeline before the read enters the device queue.
    pub fn with_driver_image_slices<E>(
        &self,
        view: Arc<crate::graphics::ImageView>,
        info: &super::TextureInfo,
        slice: impl FnMut([u32; 2], &[u8]) -> std::result::Result<(), E>,
    ) -> super::Result<std::result::Result<(), E>> {
        let data = self
            .background
            .texture_data(&self.queue, view, info, None)
            .map_err(Arc::new)?;
        data.with_slices(slice).map_err(Arc::new)
    }
    pub fn with_texture_data<R>(
        &self,
        view: &TextureView,
        selection: Option<[u32; 2]>,
        action: impl FnOnce(&[u8]) -> R,
    ) -> super::Result<R> {
        let data = if self.shared.is_gpu_thread() {
            let (result, receive) = reply::channel();
            self.shared
                .send_cold(ColdCommand::GetTextureData {
                    view: view.id(),
                    info: *view.texture_info(),
                    selection,
                    result,
                })
                .map_err(Arc::new)?;
            receive.wait().map_err(Arc::new)?
        } else {
            self.background
                .texture_data(&self.queue, view.native()?, view.texture_info(), selection)
                .map_err(Arc::new)?
        };
        data.with(action).map_err(Arc::new)
    }
    pub fn create_texture_with_view_formats(
        &self,
        info: super::TextureInfo,
        view_formats: &[ash::vk::Format],
        mutable: bool,
    ) -> crate::Result<Texture> {
        let (texture, native) = Texture::new(&self.shared, info);
        let result = super::slab::Creation::new(&native);
        if self.shared.is_gpu_thread() {
            self.shared.send_cold(ColdCommand::CreateTexture {
                texture: texture.id(),
                info: info.image,
                view_formats: view_formats.to_vec(),
                mutable,
                result,
            })?;
        } else {
            let native = result.complete(
                self.background
                    .create_texture(&self.queue, info.image, view_formats, mutable)
                    .map_err(Arc::new),
            );
            self.shared.send_cold(ColdCommand::InstallTexture {
                texture: texture.id(),
                native,
            })?;
        }
        Ok(texture)
    }
    pub fn create_texture_view(
        &self,
        texture: Texture,
        info: ViewInfo,
    ) -> crate::Result<TextureView> {
        let format = crate::Format::from_vulkan(texture.info().image.format)
            .ok_or(crate::Error::Unsupported("GAL texture storage format"))?;
        self.create_texture_view_with_format(texture, info, format)
    }
    pub fn create_texture_view_with_format(
        &self,
        texture: Texture,
        info: ViewInfo,
        format: crate::Format,
    ) -> crate::Result<TextureView> {
        if !texture.info().image.admits_view(&info) {
            return Err(crate::Error::Unsupported(
                "a texture view outside its texture's subresources",
            ));
        }
        let texture_id = texture.id();
        let (view, native) = TextureView::new(&self.shared, texture, info.clone(), format);
        self.shared.send_cold(ColdCommand::CreateTextureView {
            view: view.id(),
            texture: texture_id,
            info,
            format,
            result: super::slab::Creation::new(&native),
        })?;
        Ok(view)
    }
    /// A renderer texture view of `native`, a view of an image the renderer did not create,
    /// such as a host driver's: the renderer reads it in command order and keeps it while the
    /// returned view lives. The texture describes guest texture `format` with `samples`.
    pub fn install_native_view(
        &self,
        native: &Arc<graphics::ImageView>,
        format: crate::Format,
        samples: u32,
    ) -> crate::Result<TextureView> {
        let image = native.image().clone();
        let info = super::TextureInfo {
            image: image.info(),
            format,
            samples,
        };
        let (texture, texture_cell) = Texture::new(&self.shared, info);
        self.shared.send_cold(ColdCommand::InstallTexture {
            texture: texture.id(),
            native: super::slab::Creation::new(&texture_cell).complete(Ok(image)),
        })?;
        let range = native.subresources();
        let view_info = ViewInfo {
            kind: native.kind,
            aspect: range.aspect_mask,
            mips: range.base_mip_level..range.base_mip_level + range.level_count,
            layers: range.base_array_layer..range.base_array_layer + range.layer_count,
            components: native.component_mapping(),
        };
        let view_format = crate::Format::from_vulkan(native.format()).ok_or(
            crate::Error::Unsupported("a native view format without a renderer format"),
        )?;
        let (view, view_cell) = TextureView::new(&self.shared, texture, view_info, view_format);
        self.shared.send_cold(ColdCommand::InstallTextureView {
            view: view.id(),
            native: super::slab::Creation::new(&view_cell).complete(Ok(native.clone())),
        })?;
        Ok(view)
    }
    /// Completes the full-storage constructor's view on the accessing background
    /// thread. Explicit subview creation retains its queued API above.
    pub fn create_background_texture_full_view(
        &self,
        texture: Texture,
        info: ViewInfo,
        format: crate::Format,
    ) -> crate::Result<TextureView> {
        let created = texture.background_view(&self.shared, info.clone(), format);
        let (view, native) = TextureView::new(&self.shared, texture, info, format);
        self.shared.send_cold(ColdCommand::InstallTextureView {
            view: view.id(),
            native: super::slab::Creation::new(&native).complete(created),
        })?;
        Ok(view)
    }
    /// Publishes the GPU producer's full native copy/resolve/blit selection.
    pub fn copy_texture_scaled(
        &self,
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
        let (source, destination) = (source.id(), destination.id());
        self.shared
            .send_copy(&[regions], |regions| Command::CopyTextureScaled {
                source,
                destination,
                regions,
            })
    }
    /// Copies single-sample flush storage on the caller's background queue;
    /// only a selected shader blit hands execution to the main render owner.
    /// The tracking caller selects both views from its flushable storage.
    pub fn copy_background_flush_texture(
        &self,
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
        let source = source.native().map_err(crate::Error::Shared)?;
        let destination = destination.native().map_err(crate::Error::Shared)?;
        struct BackgroundCopy<'a> {
            renderer: &'a ThreadedRenderer,
        }
        impl graphics::CopyToTarget for BackgroundCopy<'_> {
            fn native(&mut self, command: graphics::NativeCopy) -> crate::Result<()> {
                self.renderer
                    .background
                    .record_texture_copy(&self.renderer.queue, command)
            }
            fn shader(&mut self, operation: graphics::ShaderBlit) -> crate::Result<()> {
                super::shader_request::execute(&self.renderer.shared, operation)
            }
        }
        graphics::copy_flush_to(
            &mut BackgroundCopy { renderer: self },
            source,
            destination,
            regions,
        )
    }
    pub fn set_texture_data(
        &self,
        view: super::ids::TextureViewId,
        bytes: super::UploadBytes,
    ) -> crate::Result<()> {
        self.shared.send_cold(ColdCommand::UploadTexture {
            view,
            bytes,
            region: None,
        })
    }
    pub fn set_texture_data_region(
        &self,
        view: super::ids::TextureViewId,
        bytes: super::UploadBytes,
        offset: [u32; 3],
        extent: [u32; 3],
        row_length: u32,
    ) -> crate::Result<()> {
        self.shared.send_cold(ColdCommand::UploadTexture {
            view,
            bytes,
            region: Some((offset, extent, row_length)),
        })
    }
    /// Whether ASTC textures can convert on the GPU: the conversion programs
    /// compiled and no scratch allocation failed since.
    pub fn astc_conversion_ready(&self) -> bool {
        self.astc.ready().is_some()
    }
    /// Converts the ASTC blocks of `source` into `view` in compute passes on
    /// the render thread. With `output`, of the plane's
    /// [`output_bytes`](graphics::AstcPlane::output_bytes), the converted
    /// bytes also stay in that range for
    /// [`set_texture_data_from_buffer`](Self::set_texture_data_from_buffer).
    /// The caller checks
    /// [`astc_conversion_ready`](Self::astc_conversion_ready) first.
    pub fn convert_astc_texture(
        &self,
        view: super::ids::TextureViewId,
        source: graphics::AstcSource,
        output: Option<graphics::AstcOutput>,
    ) -> crate::Result<()> {
        self.shared.send_cold(ColdCommand::ConvertAstc {
            view,
            source,
            output,
        })
    }
    /// Converts ASTC blocks that a GPU command wrote into `source`, one
    /// block per 16-byte texel from `source_offset`, into `view` in compute
    /// passes on the render thread, without reading them on the host. While
    /// conversions cannot run, the render thread reads the blocks back and
    /// converts them on the CPU.
    pub fn convert_astc_texture_from(
        &self,
        view: super::ids::TextureViewId,
        (source, source_offset): (super::ids::TextureViewId, [u32; 3]),
        plane: graphics::AstcPlane,
    ) -> crate::Result<()> {
        self.shared.send_cold(ColdCommand::ConvertAstcFromTexture {
            view,
            source,
            source_offset,
            plane,
        })
    }
    /// Uploads the whole view from `source`, host data a GPU command wrote
    /// earlier, tightly packed. Like [`set_texture_data`](Self::set_texture_data)
    /// it records before the current commands when the view's image is new
    /// to them. A caller that has not seen the stored result of `source`
    /// written passes `fallback`, whose blocks convert into the view instead
    /// when the result was not written.
    pub fn set_texture_data_from_buffer(
        &self,
        view: super::ids::TextureViewId,
        source: super::BufferRange,
        fallback: Option<graphics::AstcFallback>,
    ) -> crate::Result<()> {
        self.shared.send_cold(ColdCommand::UploadTextureFromBuffer {
            view,
            source,
            fallback,
        })
    }
    pub fn create_sampler(&self, info: SamplerInfo) -> crate::Result<Sampler> {
        let sampler = Sampler::new(&self.shared);
        self.shared.send_cold(ColdCommand::CreateSampler {
            sampler: sampler.id(),
            info,
        })?;
        Ok(sampler)
    }
    /// Creates a resource array of `count` missing elements.
    pub fn create_array(&self, count: u32) -> crate::Result<super::ResourceArray> {
        let array = super::ResourceArray::new(&self.shared);
        self.shared.send(Command::CreateArray {
            array: array.id(),
            count,
        })?;
        Ok(array)
    }
    /// Replaces elements of `array` starting at `first` and marks bindings
    /// that use the array for an update.
    pub fn set_array_elements(
        &self,
        array: &super::ResourceArray,
        first: u32,
        elements: &[super::Binding],
    ) -> crate::Result<()> {
        let array = array.id();
        self.shared
            .send_copy(elements, |elements| Command::ArrayElements {
                array,
                first,
                elements,
            })
    }
    /// The program a draw or dispatch binds, bound to this renderer. Its
    /// native creation may still run; the render thread waits for it.
    pub fn select_program(
        &self,
        ticket: &crate::compute::ProgramCompileTicket,
    ) -> crate::Result<crate::compute::ProgramSelection> {
        fn bind(program: &crate::compute::LinkedProgram, shared: &Arc<stream::Shared>) {
            program.program().bind_renderer(shared);
            if let Some(vertex) = program.vertex_as_compute() {
                bind(vertex, shared);
            }
            if let Some(geometry) = program.geometry_as_compute() {
                bind(geometry, shared);
            }
            if let Some(task) = program.task_as_compute() {
                bind(task, shared);
            }
        }
        let selection = ticket.select();
        if let crate::compute::ProgramSelection::Linked(program) = &selection {
            if !Arc::ptr_eq(program.device(), self.device()) {
                return Err(crate::Error::Unsupported("GAL compiler device mismatch"));
            }
            bind(program, &self.shared);
        }
        Ok(selection)
    }
    /// Runs a complete texture tracking action on the render consumer. Its
    /// borrowed capability executes native operations without self-queuing.
    pub fn texture_io_action<T: Send + 'static>(
        &self,
        action: impl FnOnce(&mut NativeTextureIo<'_>) -> T + Send + 'static,
    ) -> crate::Result<T> {
        let (result, receive) = reply::channel();
        self.shared
            .send_cold(ColdCommand::TextureAction(Box::new(move |io| {
                result.complete(Ok(action(io)));
            })))?;
        receive.wait()
    }
    pub fn flush(&self) -> crate::Result<()> {
        let (result, receive) = reply::channel();
        self.shared.send_cold(ColdCommand::Flush(result))?;
        receive.wait()
    }
    /// What the host graphics driver's recorder thread shares with the renderer.
    pub(crate) fn driver_shared(&self) -> DriverShared {
        DriverShared {
            compiler: self.compiler.clone(),
            queue: self.queue.clone(),
            buffers: self.allocations.buffers.clone(),
            images: self.allocations.images.clone(),
            astc: self.astc.clone(),
            block_linear: self.block_linear.clone(),
            helpers: self.helpers.clone(),
        }
    }
    /// The native buffer behind `buffer`, once created.
    pub(crate) fn native_buffer(
        &self,
        buffer: BufferHandle,
    ) -> crate::Result<Arc<graphics::NativeBuffer>> {
        Ok(self.shared.buffers.native(buffer)?)
    }
    /// Queues cleanup of completed sync points before a GPU loop dispatch.
    pub fn pre_frame(&self) -> crate::Result<()> {
        self.shared.send(Command::PreFrame)
    }
    /// Creates sync point `id` after the commands sent so far; `submission`
    /// is when the recording that holds them is submitted.
    pub fn create_sync(&self, id: u64, submission: super::SyncSubmission) -> crate::Result<()> {
        let point = self.shared.sync.create(id, submission)?;
        self.shared
            .send_cold(ColdCommand::CreateSync { point, submission })
    }
    pub fn wait_sync(&self, id: u64) -> crate::Result<()> {
        self.wait_channel_sync(id, crate::GpuQueues::ALL)
    }
    /// Waits for the work before sync `id` of the channels of the queues
    /// `queues`.
    pub fn wait_channel_sync(&self, id: u64, queues: crate::GpuQueues) -> crate::Result<()> {
        self.shared.sync.wait(id, queues, || self.shared.kick())
    }
    /// The following commands belong to a channel of `queue`.
    pub fn set_channel_queue(&self, queue: crate::GpuQueue) -> crate::Result<()> {
        self.shared.send(Command::ChannelQueue(queue))
    }
    /// The current channel released or reported a semaphore.
    pub fn semaphore_released(&self) -> crate::Result<()> {
        self.shared.send(Command::SemaphoreReleased)
    }
    /// The current channel's ended wait orders its next work after the
    /// other queue's work in `scope`.
    pub fn follow_other_queue(&self, scope: crate::FollowScope) -> crate::Result<()> {
        self.shared.send(Command::FollowOtherQueue(scope))
    }
    /// The current channel's next command reaches memory through device
    /// addresses, which the renderer cannot see: orders it after all the
    /// other queue's work, and that queue's next work after it.
    pub fn order_address_work(&self) -> crate::Result<()> {
        self.shared.send(Command::OrderAddressWork)
    }
    pub fn get_current_sync(&self) -> crate::Result<u64> {
        self.shared.sync.current()
    }
    pub fn counter_context(&self) -> super::CounterContext {
        super::CounterContext::new(&self.shared)
    }
    pub fn bind_counter_events(&self, events: Arc<super::CounterQueueEvents>) -> crate::Result<()> {
        let mut bound = self.shared.bound_counter_events.lock().unwrap();
        assert!(bound.is_none(), "counter events bound twice");
        *bound = Some(events.clone());
        drop(bound);
        self.shared.send_cold(ColdCommand::CounterEvents(events))
    }
    pub fn update_counters(&self) -> crate::Result<()> {
        self.shared.send(Command::UpdateCounters)
    }
    pub fn reset_counter(&self, kind: graphics::CounterKind) -> crate::Result<()> {
        self.shared.send(Command::CounterReset(kind))
    }
    pub fn register_counter_report<V: super::CounterView, E>(
        &self,
        kind: graphics::CounterKind,
        register: impl FnOnce() -> Result<super::CounterEvent<V>, E>,
    ) -> Result<super::PendingCounterReport<'_, V>, E> {
        let event = register()?;
        Ok(super::PendingCounterReport {
            renderer: self,
            kind,
            event: Some(event),
        })
    }
    pub fn begin_host_conditional(&self, access: super::HostCounterAccess) -> crate::Result<()> {
        self.shared
            .send_cold(ColdCommand::BeginHostConditional(access))
    }
    pub fn end_host_conditional(&self) -> crate::Result<()> {
        self.shared.send(Command::EndHostConditional)
    }
    pub fn flush_pending_query(&self) -> crate::Result<()> {
        self.shared.send(Command::FlushPendingQuery)
    }
    pub fn close(&self) {
        self.shared.close();
    }
}

struct PipelineState {
    render: graphics::RenderState,
    topology: super::PrimitiveTopology,
    scalar_alignments: [u32; 16],
    /// The selected bind point, whose program `program` and `bound_program`
    /// hold; the other bind point's are in `inactive_program`.
    bind_point: super::BindPoint,
    program: Option<Arc<super::resources::ProgramShared>>,
    bound_program: Option<Arc<graphics::ShaderProgram>>,
    inactive_program: (
        Option<Arc<super::resources::ProgramShared>>,
        Option<Arc<graphics::ShaderProgram>>,
    ),
    index: Option<IndexBuffer>,
    vertices: graphics::VertexDescriptions,
    attributes: Vec<graphics::VertexAttribute>,
    /// The resource arrays used on this renderer.
    arrays: ArrayTable,
    colors: Vec<graphics::ColorAttachment>,
    /// The allocation of the targets before the current ones, reused by the
    /// next target change.
    spare_colors: Vec<graphics::ColorAttachment>,
    color_slots: usize,
    depth: Option<Arc<graphics::ImageView>>,
    extent: [u32; 2],
    layers: u32,
    /// The first scissor from the last nonempty scissor update.
    clear_scissor: ash::vk::Rect2D,
    written_attachments: usize,
    /// Complete bindings when aliases require re-selection after write mask
    /// or program changes.
    original_colors: Option<(Vec<graphics::ColorAttachment>, usize)>,
    /// Color slots the last bound graphics program has a fragment output
    /// for, one bit per slot. A compute program draws nothing and leaves it.
    fragment_outputs: u32,
    /// The requested front and back polygon modes.
    polygon_modes: [ash::vk::PolygonMode; 2],
    /// Polygon modes with depth bias enabled, and its constant, clamp and slope.
    depth_bias: (super::PolygonModeMask, [f32; 3]),
    feedback: super::feedback::FeedbackState,
}
impl Default for PipelineState {
    fn default() -> Self {
        Self {
            render: graphics::RenderState::new([1, 1], 0),
            topology: ash::vk::PrimitiveTopology::TRIANGLE_LIST.into(),
            scalar_alignments: [1; 16],
            bind_point: super::BindPoint::Graphics,
            program: None,
            bound_program: None,
            inactive_program: (None, None),
            index: None,
            vertices: Default::default(),
            attributes: Vec::new(),
            arrays: Default::default(),
            colors: Vec::new(),
            spare_colors: Vec::new(),
            color_slots: 0,
            depth: None,
            extent: [1, 1],
            layers: 1,
            clear_scissor: clear::INITIAL_CLEAR_SCISSOR,
            written_attachments: 0,
            original_colors: None,
            fragment_outputs: u32::MAX,
            polygon_modes: [ash::vk::PolygonMode::FILL; 2],
            depth_bias: Default::default(),
            feedback: Default::default(),
        }
    }
}
impl PipelineState {
    fn draw_state<'a>(
        &'a self,
        device: &crate::Device,
        program: &graphics::ShaderProgram,
        mut topology: ash::vk::PrimitiveTopology,
    ) -> Option<graphics::RenderStateRef<'a>> {
        if program.tessellation() {
            topology = ash::vk::PrimitiveTopology::PATCH_LIST;
        } else if topology == ash::vk::PrimitiveTopology::PATCH_LIST {
            return None;
        }
        let colors = self.color_slots;
        Some(self.render.borrow().adjusted(
            device,
            graphics::DrawState {
                topology,
                colors,
                depth: self.depth.is_some(),
            },
        ))
    }
    fn color_masks(&mut self, masks: [ash::vk::ColorComponentFlags; 8]) -> usize {
        let render = &mut *self.render;
        if render.blend.len() < masks.len() {
            render.blend.resize_with(masks.len(), Default::default);
        }
        let mut written = 0;
        for (blend, mask) in render.blend.iter_mut().zip(masks) {
            blend.write_mask = mask;
            written += usize::from(!mask.is_empty());
        }
        written
    }
    fn state(&mut self, state: State, spans: Spans<'_>, device: &Device) -> crate::Result<()> {
        let render = &mut *self.render;
        match state {
            State::Viewports(values) => {
                render.viewports.clear();
                render.viewports.extend_from_slice(spans.get(values));
            }
            State::Scissors(values) => {
                let values = spans.get(values);
                if let Some(first) = values.first() {
                    self.clear_scissor = *first;
                }
                render.scissors.clear();
                render.scissors.extend_from_slice(values);
            }
            State::Topology(value) => {
                render.topology = value.native();
                self.topology = value;
                render.update_polygon_mode_and_depth_bias(
                    self.polygon_modes,
                    self.depth_bias,
                    device.enabled_features().fill_mode_non_solid,
                );
            }
            State::Restart(value) => render.restart = value,
            State::Cull(value) => {
                render.cull = value;
                render.update_polygon_mode_and_depth_bias(
                    self.polygon_modes,
                    self.depth_bias,
                    device.enabled_features().fill_mode_non_solid,
                );
            }
            State::FrontFace(value) => render.front_face = value,
            State::Discard(value) => render.discard = value,
            State::Polygon { front, back } => {
                self.polygon_modes = [front, back];
                render.update_polygon_mode_and_depth_bias(
                    self.polygon_modes,
                    self.depth_bias,
                    device.enabled_features().fill_mode_non_solid,
                );
            }
            State::LineWidth(value) => render.line_width = value,
            State::DepthClamp(value) => render.depth_clamp = value,
            State::DepthMode(value) => render.depth_mode = value,
            State::DepthBias { enables, values } => {
                self.depth_bias = (enables, values);
                render.update_polygon_mode_and_depth_bias(
                    self.polygon_modes,
                    self.depth_bias,
                    device.enabled_features().fill_mode_non_solid,
                );
            }
            State::DepthTest {
                enable,
                write,
                compare,
            } => {
                render.depth_test = enable;
                render.depth_write = write;
                render.depth_compare = compare;
            }
            State::Stencil(value) => {
                render.stencil = value.and_then(|span| spans.get(span).first().copied())
            }
            State::Multisample {
                alpha_to_coverage,
                alpha_to_one,
                mask,
                locations,
            } => {
                render.alpha_to_coverage = alpha_to_coverage;
                render.alpha_to_one = alpha_to_one;
                render.sample_mask = mask;
                render.sample_locations = locations;
            }
            State::LogicOp(value) => render.logic_op = value,
            State::Blend { index, value } => {
                if index >= 8 {
                    return Err(crate::Error::Unsupported("GAL color attachment index"));
                }
                if render.blend.len() <= index {
                    render.blend.resize_with(index + 1, Default::default);
                }
                let blend = &mut render.blend[index];
                blend.enable = value.enable;
                blend.equation = value.equation;
                // Advanced blending uses attachment zero's equation.
                if index == 0 {
                    render.advanced_blend = None;
                }
            }
            State::BlendConstants(value) => render.blend_constants = value,
            // Use premultiplied input color and uncorrelated overlap unless
            // the host supports the requested values.
            State::AdvancedBlend(value) => {
                let support = device.capabilities().advanced_blend;
                render.advanced_blend = value.map(|mut advanced| {
                    if !support.is_some_and(|support| support.non_premultiplied_src_color) {
                        advanced.src_premultiplied = true;
                    }
                    if !support.is_some_and(|support| support.correlated_overlap) {
                        advanced.overlap = ash::vk::BlendOverlapEXT::UNCORRELATED;
                    }
                    advanced
                });
            }
            State::PatchControlPoints(value) => render.patch_control_points = value,
        }
        Ok(())
    }
}

pub struct RenderLoop {
    consumer: stream::Consumer,
    renderer: Renderer,
    /// The producer side's handle, from which `retire_producer` mints the
    /// next producer.
    handle: ThreadedRenderer,
    started: bool,
    finished: bool,
    failure: Option<crate::Error>,
}
struct Renderer {
    shared: Arc<stream::Shared>,
    queue: Queue,
    // Queued helper tickets can outlive the producer.
    compiler: Arc<crate::compute::ComputeCompiler>,
    programs: crate::compute::compiler::ProgramQueue,
    slabs: super::resources::Slabs,
    buffer_textures: super::buffer_texture::BufferTextureMap,
    allocations: Arc<super::allocations::Allocations>,
    helpers: Arc<super::helpers::ImageHelpers>,
    state: PipelineState,
    counter_events: Arc<super::CounterQueueEvents>,
    host_counter_access: Option<super::HostCounterAccess>,
    conversions: super::conversion::ConversionState,
    astc: Arc<graphics::AstcPrograms>,
    /// The ASTC conversions received since the last other command, not yet
    /// recorded (`Renderer::record_astc_batch`), and their scratch.
    astc_batch: graphics::AstcBatch,
    defaults: Option<Arc<graphics::DescriptorDefaults>>,
    recorder: Option<RenderRecorder>,
    main_queries: Option<graphics::MainQueries>,
    pending: VecDeque<super::counter::PendingSubmission>,
    sparse: graphics::SparseBindings,
    flush: PersistentFlushBuffer,
    recording_syncs: Vec<Arc<super::sync::SyncPoint>>,
    auto_flush: graphics::auto_flush::AutoFlush,
    clock: HostInstant,
    queues: queues::ChannelQueueState,
    /// The buffer copies received since the last other command, not yet
    /// recorded (`Renderer::record_copy_run`).
    copy_run: Vec<RenderCommand>,
    /// Access added to every buffer the producer's guest creates: device
    /// addresses for a guest whose programs reach memory through them.
    guest_buffer_access: super::BufferAccess,
}
/// The command that runs after the work earlier commands queued
/// (`Renderer::record_queued`).
#[derive(Clone, Copy)]
enum Next<'a> {
    Command(&'a Command),
    Cold(&'a ColdCommand),
}
struct NativeCounterCreation<'a> {
    renderer: &'a mut Renderer,
    kind: graphics::CounterKind,
    draw: u64,
    /// The byte position word a byte count report copies.
    position: Option<graphics::BufferRange>,
}
impl graphics::counter::CounterCreationAction for NativeCounterCreation<'_> {
    type Output = crate::Result<Option<graphics::RenderSubmission>>;

    fn run<const CANCELLED: bool>(self, read: &graphics::CounterRead) -> Self::Output {
        let renderer = self.renderer;
        let recorder = RenderRecorder::open_main(
            &mut renderer.recorder,
            &mut renderer.main_queries,
            &mut renderer.queue,
        )?;
        let remaining = || renderer.auto_flush.remaining_queries();
        let copy = match self.kind {
            graphics::CounterKind::StreamingByteCount { .. } => {
                recorder.report_feedback_count(self.kind, self.position, read, remaining)?
            }
            _ => recorder.report_counter(self.kind, self.draw, read, remaining)?,
        };
        let storage = recorder.prepare_counter_storage()?;
        let flush = copy && renderer.auto_flush.register_query();
        if flush {
            renderer.auto_flush.register_flush(renderer.clock.elapsed());
        }
        // A byte position is not an interval, so no new one starts.
        if !matches!(self.kind, graphics::CounterKind::StreamingByteCount { .. }) {
            recorder.start_counter(self.kind, || renderer.auto_flush.remaining_queries())?;
        }
        let mut submission = if flush {
            Some(
                Renderer::submit_native_recording(
                    &mut renderer.queue,
                    &mut renderer.recorder,
                    &mut renderer.main_queries,
                    &mut renderer.recording_syncs,
                    &mut renderer.sparse,
                )?
                .0,
            )
        } else {
            None
        };
        match &mut submission {
            Some(submission) => submission.publish_counter_storage(read, storage),
            None => renderer
                .recorder
                .as_mut()
                .unwrap()
                .publish_counter_storage(read, storage),
        }
        if CANCELLED {
            read.release_created_consumer();
        }
        Ok(submission)
    }
}
impl RenderLoop {
    /// Runs a bounded batch, yielding after presentation while the renderer stays open.
    /// Returns `false` after a closed stream finishes draining.
    pub fn poll(&mut self, presenter: &mut impl WindowPresenter) -> crate::Result<bool> {
        self.poll_with_limit(presenter, Some(POLL_COMMAND_LIMIT))
    }
    fn poll_with_limit(
        &mut self,
        presenter: &mut impl WindowPresenter,
        mut remaining: Option<usize>,
    ) -> crate::Result<bool> {
        self.consumer.begin_poll();
        if self.finished {
            return Ok(false);
        }
        if !self.started {
            let shared = self.consumer.shared.clone();
            self.renderer
                .queue
                .enable_async_submitter(Arc::new(move || shared.kick()))?;
            self.started = true;
        }
        let mut failure = self.failure.take();
        if failure.is_some() {
            self.consumer.shared.close();
        }
        loop {
            if self.consumer.shared.is_closed() {
                remaining = None;
            }
            let yielded = self.run(&mut failure, presenter, &mut remaining).is_break();
            if self.consumer.finished() {
                self.finished = true;
                self.record_queued_runs(&mut failure);
                let finish = if failure.is_none() {
                    self.renderer.finish()
                } else {
                    self.renderer.drain_pending()
                };
                let presentation = presenter.drain(&mut self.renderer.queue);
                return match failure {
                    Some(error) => Err(error),
                    None => finish.and(presentation).map(|()| false),
                };
            }
            // A closed stream drains fully, including commands after a failure.
            if failure.is_none() && !self.consumer.shared.is_closed() {
                // Completion kicks also consume the budget without commands.
                remaining = remaining.map(|count| count.saturating_sub(1));
                if yielded || remaining == Some(0) {
                    self.record_queued_runs(&mut failure);
                    // A failed recording closed the stream: the loop goes on
                    // to drain it and returns the error from this poll.
                    if failure.is_none() {
                        // Owners may park after every poll, even with commands queued.
                        std::thread::current().unpark();
                        break;
                    }
                }
            }
            if !self.consumer.spin_for_work() {
                self.record_queued_runs(&mut failure);
                self.submit_idle_recording(&mut failure);
                if self.consumer.try_sleep() {
                    break;
                }
            }
        }
        self.failure = failure;
        Ok(true)
    }
    /// Records the buffer copies and ASTC conversions still queued before a
    /// poll returns (`Renderer::record_queued_runs`), so that none outlives
    /// it: the renderer's owner finds nothing queued when it lends the queue
    /// or retires the producer. A failure closes the stream and drops the
    /// open recording as a failed command does; the poll then drains the
    /// stream and returns the error.
    fn record_queued_runs(&mut self, failure: &mut Option<crate::Error>) {
        if failure.is_some() {
            return;
        }
        let recorded = self.renderer.record_queued_runs();
        self.renderer.keep_failure(failure, recorded);
        if failure.is_some() {
            self.renderer.abandon_recording();
        }
    }
    /// Submits the open recording before the render thread sleeps, when a
    /// sync point asks for it (`SyncSubmission::DeferredInOrder`,
    /// `SyncSubmission::DeferredUnlessReports`) and the
    /// recording's queue has no unfinished submission: the host GPU then has
    /// nothing of that queue to run, and nothing else would hand it the
    /// recording until a waiter or a later command does. While the queue is
    /// busy the recording stays open; each completion wakes this thread,
    /// which comes back here. A failure closes the stream as a failed
    /// command does.
    fn submit_idle_recording(&mut self, failure: &mut Option<crate::Error>) {
        if failure.is_some() {
            return;
        }
        let submitted = self.renderer.submit_idle_recording();
        self.renderer.keep_failure(failure, submitted);
        if failure.is_some() {
            self.renderer.abandon_recording();
        }
    }
    /// Executes the queued commands, then retires completed work. The first
    /// failure closes the renderer; later commands are dropped.
    fn run(
        &mut self,
        failure: &mut Option<crate::Error>,
        presenter: &mut impl WindowPresenter,
        remaining: &mut Option<usize>,
    ) -> ControlFlow<()> {
        let renderer = &mut self.renderer;
        renderer.flush_on_request(failure);
        let progress = self.consumer.drain(|item| {
            let presented = matches!(&item, Item::Cold(ColdCommand::Present { .. }));
            if failure.is_none() {
                let result = match item {
                    Item::Command(command, spans) => renderer.execute_on_queue(command, spans),
                    Item::Cold(command) => renderer.execute_cold_on_queue(command, presenter),
                };
                renderer.keep_failure(failure, result);
            }
            renderer.flush_on_request(failure);
            if failure.is_none()
                && let Some(remaining) = remaining
            {
                *remaining -= 1;
                if presented || *remaining == 0 {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        });
        if failure.is_none() {
            let result = renderer
                .programs
                .process()
                .map_err(crate::Error::from)
                .and_then(|()| renderer.retire());
            renderer.keep_failure(failure, result);
        }
        if failure.is_some() {
            renderer.abandon_recording();
        }
        progress
    }
    /// Retires the dropped producer whose GPU thread has exited, keeping the
    /// renderer open, and returns the next producer. Runs the commands the
    /// old producer left, completes their submissions and resets the
    /// per-producer state: sync points, the frame permit, the counter
    /// binding, the pipeline state and how the render thread waits for
    /// commands. Then it frees the memory the producer's work left with the
    /// renderer (`Renderer::release_producer_memory`). The ring, its span
    /// arena and the resource tables continue: resource ids stay unique
    /// across producers.
    /// A frontend calls this between guests; a failed or closed renderer, or
    /// one whose producer or GPU thread is still alive, cannot take another
    /// producer.
    pub fn retire_producer(
        &mut self,
        presenter: &mut impl WindowPresenter,
    ) -> crate::Result<super::GalProducer> {
        let shared = &self.consumer.shared;
        if shared
            .producer_live
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return Err(crate::Error::Unsupported("GAL producer still alive"));
        }
        if shared.stream.has_gpu_thread() {
            return Err(crate::Error::Unsupported("GAL GPU thread still bound"));
        }
        self.finish_commands(presenter)?;
        let shared = &self.consumer.shared;
        shared.sync.reset()?;
        shared.frame.reset();
        shared.stream.spin_when_empty();
        *shared.bound_counter_events.lock().unwrap() = None;
        let renderer = &mut self.renderer;
        // Array descriptor indexes are keyed by resource ids, which outlive
        // the producer.
        let arrays = std::mem::take(&mut renderer.state.arrays);
        renderer.state = PipelineState {
            arrays,
            ..PipelineState::default()
        };
        renderer.counter_events = shared.initial_counter_events.clone();
        if let Some(access) = renderer.host_counter_access.take() {
            access.release();
        }
        renderer.recording_syncs.clear();
        renderer.auto_flush = graphics::auto_flush::AutoFlush::new();
        // `finish` returned to the graphics queue; the next producer's
        // channels start over.
        renderer.queues = Default::default();
        renderer.guest_buffer_access = super::BufferAccess::DEFAULT;
        renderer.release_producer_memory(&self.handle.background)?;
        Ok(super::GalProducer::new(self.handle.clone()))
    }
    /// Runs the commands queued so far and waits until the GPU has completed
    /// them, which ends the resources they deleted, and the work a host driver
    /// submitted beside them. A closed renderer fails.
    pub fn finish_commands(&mut self, presenter: &mut impl WindowPresenter) -> crate::Result<()> {
        if !self.poll_with_limit(presenter, None)? {
            return Err(crate::Error::Unsupported("GAL renderer closed"));
        }
        self.renderer.finish()?;
        self.renderer.queue.wait_idle()
    }
    /// Closes the renderer from the consumer side, as `ThreadedRenderer::close`;
    /// later polls drain it.
    pub fn close(&self) {
        self.consumer.shared.close();
    }
    /// Lends the renderer's queue to presentation outside the command stream,
    /// such as a frontend drawing without a guest frame. Commands recorded
    /// so far are submitted first, so the lent queue orders after them.
    pub fn with_queue<T>(
        &mut self,
        present: impl FnOnce(&mut Queue) -> crate::Result<T>,
    ) -> crate::Result<T> {
        if self.finished {
            return Err(crate::Error::Unsupported("GAL renderer closed"));
        }
        self.renderer.join_queues()?;
        self.renderer.flush()?;
        present(&mut self.renderer.queue)
    }
}
impl Renderer {
    /// Keeps the first failure, which closes the renderer.
    fn keep_failure(&self, failure: &mut Option<crate::Error>, result: crate::Result<()>) {
        if let Err(error) = result {
            // Closing wakes guest readbacks, which can fail before the drained
            // render loop returns this error to the host.
            log::error!(target: "Gpu", "Renderer stopped: {error} ({error:?})");
            *failure = Some(error);
            self.shared.close();
        }
    }
    /// Submits the open recording if a sync point pending on it asks for
    /// submission once the queue is idle, and the active queue, which the
    /// recording is on, is idle.
    fn submit_idle_recording(&mut self) -> crate::Result<()> {
        if !self
            .recording_syncs
            .iter()
            .any(|point| point.submitted_when_idle())
        {
            return Ok(());
        }
        if self.active_queue_idle()? {
            self.flush()?;
        }
        Ok(())
    }
    /// Whether the active queue has no unfinished submission. A queue whose
    /// completions wake nobody counts as idle, since nothing would bring
    /// the render thread back to look again
    /// (`RenderLoop::submit_idle_recording`).
    fn active_queue_idle(&self) -> crate::Result<bool> {
        if !self.queue.wakes_at_completion() {
            return Ok(true);
        }
        let queue = self.queue.active_queue();
        for submission in &self.pending {
            if let Some(fence) = submission.native.fence()
                && fence.timeline().is_none_or(|(of, _)| of == queue)
                && !fence.ready()?
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// Flushes for a guest thread waiting on a sync point.
    fn flush_on_request(&mut self, failure: &mut Option<crate::Error>) {
        if failure.is_none() && self.shared.sync.take_flush_request() {
            let result = self.flush();
            self.keep_failure(failure, result);
        }
    }
    /// Binds the program created at selection. Returns `false` after creation
    /// fails so the caller skips the draw or dispatch.
    fn prepare_program(&mut self) -> super::Result<bool> {
        if self.state.bound_program.is_some() {
            return Ok(true);
        }
        let program = self
            .state
            .program
            .as_ref()
            .ok_or_else(|| Arc::new(crate::Error::Unsupported("GAL program is not bound")))?;
        let Some(native) = program.created_native()? else {
            return Ok(false);
        };
        self.state.bound_program = Some(native.clone());
        Ok(true)
    }
    /// Updates depth/stencil write access after test state or targets change.
    fn pass_depth_stencil(&mut self, targets: bool) {
        let render = &self.state.render;
        let writes = render.depth_test && render.depth_write || render.stencil.is_some();
        match &mut self.recorder {
            Some(recorder) => recorder.pass_depth_stencil(writes, targets),
            None => self.queue.recording.pass_depth_stencil(writes, targets),
        }
    }
    /// Records `command` after the report values a buffer transfer may read.
    fn record(&mut self, command: RenderCommand) -> crate::Result<()> {
        graphics::HelperCommands::record(&mut RenderCommands::borrow(self).0, command)
    }
    /// Records a texture helper draw using the current render targets and
    /// the helper's descriptor table.
    fn record_texture_draw(
        &mut self,
        draw: &graphics::Draw<ash::vk::Viewport>,
    ) -> crate::Result<()> {
        let recorder =
            RenderRecorder::open_main(&mut self.recorder, &mut self.main_queries, &mut self.queue)?;
        let draws = [graphics::DrawRef {
            program: &draw.program,
            state: self.state.render.borrow().for_texture(&draw.state),
            descriptors: graphics::BindingsRef::Table(&draw.descriptors),
            vertex_buffers: graphics::VertexBindingsRef::Bindings(&draw.vertex_buffers),
            attributes: &draw.attributes,
            push_constants: &draw.push_constants,
            command: &draw.command,
        }];
        let pass = graphics::RenderPassRef {
            extent: self.state.extent,
            layers: self.state.layers,
            colors: &self.state.colors,
            color_slots: self.state.color_slots,
            depth_stencil: self
                .state
                .depth
                .as_ref()
                .map(|view| graphics::DepthAttachmentRef {
                    view,
                    clear_depth: None,
                    clear_stencil: None,
                }),
            draws: graphics::DrawsRef::Borrowed(&draws),
            transform_feedback: &[],
        };
        recorder.draw(pass, &self.allocations.buffers)
    }
    fn record_draw(
        &mut self,
        command: &graphics::DrawCommand<graphics::BufferRange>,
        topology: ash::vk::PrimitiveTopology,
        skipped: bool,
    ) -> crate::Result<()> {
        let recorder =
            RenderRecorder::open_main(&mut self.recorder, &mut self.main_queries, &mut self.queue)?;
        let program = self.state.bound_program.as_ref().unwrap();
        let state = self
            .state
            .draw_state(self.queue.device(), program, topology)
            .unwrap();
        let draws = [graphics::DrawRef {
            program,
            state,
            descriptors: graphics::BindingsRef::Renderer,
            vertex_buffers: graphics::VertexBindingsRef::Descriptions(
                self.state.vertices.as_slice(),
            ),
            attributes: &self.state.attributes,
            push_constants: &[],
            command,
        }];
        let pass = graphics::RenderPassRef {
            extent: self.state.extent,
            layers: self.state.layers,
            colors: &self.state.colors,
            color_slots: self.state.color_slots,
            depth_stencil: self
                .state
                .depth
                .as_ref()
                .map(|view| graphics::DepthAttachmentRef {
                    view,
                    clear_depth: None,
                    clear_stencil: None,
                }),
            draws: graphics::DrawsRef::Borrowed(&draws),
            transform_feedback: self.state.feedback.spans(skipped),
        };
        let mut texels = super::buffer_texture::TexelResolver {
            textures: &mut self.buffer_textures,
            slabs: &self.slabs,
        };
        recorder.draw_guest(pass, &self.allocations.buffers, &mut texels)
    }
    /// Submits the open recording, returning it with the queues of the
    /// channels whose work it holds.
    fn submit_native_recording(
        queue: &mut Queue,
        recorder: &mut Option<RenderRecorder>,
        main_queries: &mut Option<graphics::MainQueries>,
        recording_syncs: &mut Vec<Arc<super::sync::SyncPoint>>,
        sparse: &mut graphics::SparseBindings,
    ) -> crate::Result<(graphics::RenderSubmission, crate::GpuQueues)> {
        let queues = queue.take_held_queues();
        let submission = match recorder.take() {
            Some(recorder) => recorder.submit_main(queue, main_queries)?,
            None => graphics::MainQueries::flush(main_queries, queue)?,
        };
        let fence = submission.fence().unwrap();
        sparse.submitted(&fence);
        for point in recording_syncs.drain(..) {
            point.submitted(fence.clone(), queues);
        }
        Ok((submission, queues))
    }
    fn submit_recording(
        queue: &mut Queue,
        recorder: &mut Option<RenderRecorder>,
        main_queries: &mut Option<graphics::MainQueries>,
        pending: &mut VecDeque<super::counter::PendingSubmission>,
        recording_syncs: &mut Vec<Arc<super::sync::SyncPoint>>,
        sparse: &mut graphics::SparseBindings,
    ) -> crate::Result<()> {
        // The main queries record on the graphics queue only.
        if recorder.is_none()
            && (queue.active_queue() == crate::GpuQueue::Compute
                || !main_queries
                    .as_ref()
                    .expect("main query recording missing")
                    .is_recording())
        {
            return Ok(());
        }
        let (native, queues) =
            Self::submit_native_recording(queue, recorder, main_queries, recording_syncs, sparse)?;
        pending.push_back(super::counter::PendingSubmission { native, queues });
        Ok(())
    }
    fn finish_flush(&mut self) -> crate::Result<()> {
        RenderCommands::borrow(self).0.finish_flush()
    }
    fn prepare_draw_flush(&mut self) -> crate::Result<()> {
        if self.auto_flush.should_flush_draw(|| self.clock.elapsed()) {
            self.flush()?;
        }
        Ok(())
    }
    fn flush(&mut self) -> crate::Result<()> {
        graphics::HelperSubmissions::flush(&mut RenderCommands::borrow(self).0)
    }
    fn counter_report(
        &mut self,
        kind: graphics::CounterKind,
        result: super::NativeCounterReport,
    ) -> crate::Result<()> {
        let draw = self.auto_flush.draw_count();
        let position = match kind {
            graphics::CounterKind::StreamingByteCount { buffer } => {
                self.state.feedback.position(usize::from(buffer))?
            }
            _ => None,
        };
        let submission = result.read().create(NativeCounterCreation {
            renderer: self,
            kind,
            draw,
            position,
        })?;
        match submission {
            Some(mut native) => {
                native.retain_counter(result);
                self.pending
                    .push_back(super::counter::PendingSubmission::new(native));
                self.finish_flush()?;
            }
            None => self.recorder.as_mut().unwrap().retain_counter(result),
        }
        self.counter_events.queued(kind.queue()).set();
        Ok(())
    }
    fn finish_submission(
        queue: &mut Queue,
        arrays: &mut ArrayTable,
        pending: &mut VecDeque<super::counter::PendingSubmission>,
        sparse: &mut graphics::SparseBindings,
    ) -> crate::Result<()> {
        let descriptors = queue.recording.descriptors();
        arrays.finish_released(|index| descriptors.dispose_array(index))?;
        Self::retire_submissions(queue, pending, sparse)
    }
    fn dirty_guest_vertex_input(&mut self) {
        // Opening a recording resets its emitted state before it borrows this
        // layout; only an open recorder can retain a matching guest input.
        if let Some(recorder) = &mut self.recorder {
            recorder.dirty_guest_vertex_input();
        }
    }
    fn set_vertex_stride(&mut self, descriptor: usize, stride: u32) {
        if self.state.vertices.set_stride(descriptor, stride) {
            self.dirty_guest_vertex_input();
        }
    }
    fn bind_dirty_vertex_buffers(&mut self) -> crate::Result<()> {
        if graphics::render_access(self.recorder.as_mut(), &mut self.queue)
            .expect("render vertex access")
            .vertices
            .dirty
            == 0
        {
            return Ok(());
        }
        let mut bound = smallvec::SmallVec::<[graphics::VertexBufferState; 17]>::new();
        let result = (|| {
            loop {
                let access = graphics::render_access(self.recorder.as_mut(), &mut self.queue)
                    .expect("render vertex access");
                let dirty = access.vertices.dirty;
                if dirty == 0 {
                    break;
                }
                let index = dirty.trailing_zeros() as usize;
                let Some(state) = &access.vertices.slots[index] else {
                    access.vertices.dirty &= !(1 << index);
                    continue;
                };
                let descriptor = state.descriptor;
                match &state.source {
                    graphics::VertexSource::Logical(source) => {
                        let source = *source;
                        self.bind_logical_vertex_buffer(source, descriptor, &mut bound)?;
                    }
                    graphics::VertexSource::Direct(_) | graphics::VertexSource::Binding { .. } => {
                        self.commit_vertex_bindings_before(&mut bound, index as u32)?;
                        let access =
                            graphics::render_access(self.recorder.as_mut(), &mut self.queue)
                                .expect("render vertex access");
                        let state = access.vertices.slots[index].as_mut().unwrap();
                        let graphics::VertexSource::Direct(source) = &state.source else {
                            unreachable!("pending direct source restored before replay");
                        };
                        let lent = graphics::VertexSource::Binding {
                            buffer: Arc::as_ptr(&source.range.buffer) as usize,
                            offset: source.range.offset,
                            size: source.range.size,
                        };
                        let graphics::VertexSource::Direct(source) =
                            std::mem::replace(&mut state.source, lent)
                        else {
                            unreachable!();
                        };
                        bound.push(graphics::VertexBufferState::new(source));
                    }
                }
                graphics::render_access(self.recorder.as_mut(), &mut self.queue)
                    .expect("render vertex access")
                    .vertices
                    .dirty &= !(1 << index);
            }
            self.commit_vertex_bindings(&mut bound)
        })();
        if result.is_err() {
            self.restore_vertex_bindings(&mut bound);
        }
        result
    }
    fn restore_vertex_bindings(
        &mut self,
        bound: &mut smallvec::SmallVec<[graphics::VertexBufferState; 17]>,
    ) {
        let access = graphics::render_access(self.recorder.as_mut(), &mut self.queue)
            .expect("render vertex access");
        for binding in bound.drain(..).rev() {
            let state = access.vertices.slots[binding.source.binding as usize]
                .as_mut()
                .unwrap();
            if matches!(state.source, graphics::VertexSource::Binding { .. }) {
                state.source = graphics::VertexSource::Direct(binding.source);
            }
        }
    }
    fn commit_vertex_bindings(
        &mut self,
        bound: &mut smallvec::SmallVec<[graphics::VertexBufferState; 17]>,
    ) -> crate::Result<()> {
        if bound.is_empty() {
            return Ok(());
        }
        let result =
            RenderRecorder::open_main(&mut self.recorder, &mut self.main_queries, &mut self.queue)
                .and_then(|recorder| {
                    recorder.bind_guest_vertex_buffers(bound, &self.allocations.buffers)
                });
        self.restore_vertex_bindings(bound);
        result
    }
    fn commit_vertex_bindings_before(
        &mut self,
        bound: &mut smallvec::SmallVec<[graphics::VertexBufferState; 17]>,
        index: u32,
    ) -> crate::Result<()> {
        if bound
            .last()
            .is_some_and(|last| last.source.binding + 1 != index)
        {
            self.commit_vertex_bindings(bound)?;
        }
        Ok(())
    }
    fn bind_logical_vertex_buffer(
        &mut self,
        source: super::VertexBuffer,
        descriptor: usize,
        bound: &mut smallvec::SmallVec<[graphics::VertexBufferState; 17]>,
    ) -> crate::Result<()> {
        let scalar = self
            .state
            .scalar_alignments
            .get(source.binding as usize)
            .copied()
            .unwrap_or(1);
        let aligned = source.aligned_stride(self.queue.device().capabilities(), scalar);
        if aligned.is_none() {
            // Restore the requested stride even when no native bind follows.
            self.set_vertex_stride(descriptor, source.stride);
        }
        let Some(buffer) = self
            .slabs
            .buffers
            .find(source.range.buffer)
            .map_err(crate::Error::from)?
        else {
            return Ok(());
        };
        let offset = source.range.offset as u64;
        if offset >= buffer.size() {
            return Ok(());
        }
        let size = (source.range.size as u64).min(buffer.size() - offset);
        let source = graphics::VertexBinding {
            binding: source.binding,
            range: graphics::BufferRange::vertex(buffer.clone(), offset, size)?,
            stride: source.stride,
            rate: source.rate,
            divisor: self.queue.device().host_vertex_divisor(source.divisor),
        };
        let mut binding = graphics::VertexBufferState::new(source);
        if aligned.is_some() {
            let mut selected = binding.source.clone();
            let mut commands = super::conversion::DrawRecording {
                queue: &mut self.queue,
                recorder: &mut self.recorder,
                main_queries: &mut self.main_queries,
                staging: &self.allocations.buffers,
            };
            let cached = self
                .conversions
                .restride(&mut commands, &mut selected, scalar)?;
            let converted = if cached {
                graphics::ConvertedVertex::cached(&selected.range.buffer)
            } else {
                graphics::ConvertedVertex::UNCACHED
            };
            graphics::render_access(self.recorder.as_mut(), &mut self.queue)
                .expect("render vertex access")
                .vertices
                .slots[binding.source.binding as usize]
                .as_mut()
                .unwrap()
                .converted = converted;
            self.set_vertex_stride(descriptor, selected.stride);
            binding.native = Some(selected);
        }
        if aligned.is_none() {
            let access = graphics::render_access(self.recorder.as_mut(), &mut self.queue)
                .expect("render vertex access");
            let converted = &mut access.vertices.slots[binding.source.binding as usize]
                .as_mut()
                .unwrap()
                .converted;
            if converted.is_uncached() {
                *converted = graphics::ConvertedVertex::NONE;
            }
        }
        self.commit_vertex_bindings_before(bound, binding.source.binding)?;
        bound.push(binding);
        Ok(())
    }
    fn convert_draw(
        &mut self,
        command: graphics::DrawCommand<graphics::BufferRange>,
    ) -> crate::Result<super::conversion::TopologyDraw> {
        self.bind_dirty_vertex_buffers()?;
        let mut commands = super::conversion::DrawRecording {
            queue: &mut self.queue,
            recorder: &mut self.recorder,
            main_queries: &mut self.main_queries,
            staging: &self.allocations.buffers,
        };
        let draw = self.conversions.prepare(
            &mut commands,
            &self.allocations.buffers,
            self.state.topology,
            command,
            self.state.render.restart,
        )?;
        Ok(draw)
    }
    fn retire(&mut self) -> crate::Result<()> {
        RenderCommands::borrow(self).0.retire()
    }
    fn retire_submissions(
        queue: &mut Queue,
        pending: &mut VecDeque<super::counter::PendingSubmission>,
        sparse: &mut graphics::SparseBindings,
    ) -> crate::Result<()> {
        sparse.retire()?;
        while let Some(submission) = pending.front_mut() {
            if !submission.try_complete(queue)? {
                break;
            }
            pending.pop_front();
        }
        Ok(())
    }
    fn finish(&mut self) -> crate::Result<()> {
        let flush = self.join_queues().and_then(|()| self.flush());
        let pending = self.drain_pending();
        flush.and(pending)
    }
    /// Frees what an ended producer's work left with the renderer after `finish`, and last the
    /// device memory that this empties. The renderer's programs and descriptor defaults stay, and
    /// so do the descriptor layouts of programs that are alive.
    fn release_producer_memory(
        &mut self,
        background: &super::background::BackgroundResources,
    ) -> crate::Result<()> {
        let descriptors = self.queue.recording.descriptors();
        self.state
            .arrays
            .finish_released(|index| descriptors.dispose_array(index))?;
        // Presentation submits effects on this queue too, whose sets come from the same cache.
        self.queue.finish_submitted()?;
        background.release();
        self.queue.recording.release_bindings();
        // SAFETY: Only this queue's recordings and the background queues' have set caches. This
        // queue's submissions completed above, and a background queue completes its own before
        // its cache drops.
        unsafe { self.queue.device().release_unused_descriptor_layouts() };
        self.flush = PersistentFlushBuffer::default();
        self.astc_batch.release_scratch();
        self.conversions.release_producer();
        self.allocations.images.release_empty_memory()?;
        self.allocations.buffers.release_empty_memory()
    }
    fn drain_pending(&mut self) -> crate::Result<()> {
        self.queue.drain_submissions();
        let mut result = self.sparse.finish();
        while let Some(submission) = self.pending.pop_front() {
            result = result.and(submission.finish(&mut self.queue));
        }
        result
    }
    /// Runs `command` on the queue it needs. The open recording after it
    /// holds its channel's work, also when the command submitted and
    /// reopened the recording.
    fn execute_on_queue(&mut self, command: &Command, spans: Spans<'_>) -> crate::Result<()> {
        self.record_queued(Next::Command(command))?;
        self.on_queue(command.queue_use(), |renderer| {
            renderer.execute(command, spans)
        })
    }
    /// Records what earlier commands queued, before `next` runs: write
    /// pointer loads unless `next` is another load, buffer copies unless it
    /// is another copy, and ASTC conversions unless it is another
    /// conversion or one of the texture commands an upload sends between
    /// its conversions. Each joins what is queued.
    ///
    /// Those texture commands create or drop texture handles, and at most
    /// record the initialization of a new image: none touches what the
    /// queued conversions read or write, whose views they hold, so the
    /// conversions may record after them.
    fn record_queued(&mut self, next: Next<'_>) -> crate::Result<()> {
        if !matches!(next, Next::Command(Command::LoadTransformFeedback { .. })) {
            self.record_feedback_loads()?;
        }
        if !matches!(next, Next::Command(Command::CopyBuffer { .. })) {
            self.record_copy_run()?;
        }
        let keeps_conversions = matches!(
            next,
            Next::Cold(
                ColdCommand::ConvertAstc { .. }
                    | ColdCommand::ConvertAstcFromTexture { .. }
                    | ColdCommand::CreateTexture { .. }
                    | ColdCommand::InstallTexture { .. }
                    | ColdCommand::CreateTextureView { .. }
                    | ColdCommand::InstallTextureView { .. }
            ) | Next::Command(Command::DeleteTexture(_) | Command::DeleteTextureView(_))
        );
        if !keeps_conversions {
            self.record_astc_batch()?;
        }
        Ok(())
    }
    /// Records the queued buffer copies and ASTC conversions before a poll
    /// returns, so that none outlives it: the renderer's owner finds
    /// nothing queued when it lends the queue or retires the producer.
    fn record_queued_runs(&mut self) -> crate::Result<()> {
        self.record_copy_run()?;
        self.record_astc_batch()
    }
    /// Adds a buffer copy to the copies that record together. Until another
    /// command, a full run or the end of a poll records them, they are as
    /// commands the render thread has not taken from the stream: every
    /// observer of a copy's result reaches it through a later command.
    fn queue_copy(
        &mut self,
        source: super::BufferRange,
        destination: super::BufferRange,
    ) -> crate::Result<()> {
        if self.copy_run.len() == graphics::MAX_SHARED_COPIES {
            self.record_copy_run()?;
        }
        let source = source.native(&self.slabs)?;
        let destination = destination.native(&self.slabs)?;
        self.copy_run.push(RenderCommand::CopyBuffer {
            source,
            destination,
        });
        Ok(())
    }
    /// Records the queued buffer copies, in order, on the queue of the
    /// channel that sent them, and leaves none queued. Those that need no
    /// order among themselves share one pair of barriers.
    fn record_copy_run(&mut self) -> crate::Result<()> {
        if self.copy_run.is_empty() {
            return Ok(());
        }
        let recorded = self.on_queue(queues::QueueUse::BUFFER_COPY, |renderer| {
            RenderRecorder::open_main(
                &mut renderer.recorder,
                &mut renderer.main_queries,
                &mut renderer.queue,
            )?
            .record_command_run(&renderer.copy_run, &renderer.allocations.buffers)
        });
        self.copy_run.clear();
        recorded
    }
    /// Drops the open recording, its sync points, the queued buffer copies and ASTC
    /// conversions after a failure: nothing of them is submitted.
    fn abandon_recording(&mut self) {
        if let Some(recorder) = self.recorder.take() {
            recorder.abandon(&mut self.queue);
        }
        self.recording_syncs.clear();
        self.copy_run.clear();
        self.astc_batch.clear();
    }
    /// Records the write pointer loads queued since the last other command,
    /// on the graphics queue they were sent to: one fill per loaded buffer
    /// between one pair of barriers.
    fn record_feedback_loads(&mut self) -> crate::Result<()> {
        let Some((counters, positions)) = self.state.feedback.take_loads() else {
            return Ok(());
        };
        self.on_queue(queues::QueueUse::Graphics, |renderer| {
            renderer.record(RenderCommand::LoadFeedbackPositions {
                counters,
                positions,
            })
        })
    }
    fn execute(&mut self, command: &Command, spans: Spans<'_>) -> crate::Result<()> {
        let native_error = crate::Error::from;
        match *command {
            Command::Cold => unreachable!("cold commands execute with their payload"),
            Command::ChannelQueue(queue) => self.set_channel_queue(queue),
            Command::SemaphoreReleased => self.semaphore_released(),
            Command::FollowOtherQueue(scope) => self.follow_other_queue(scope)?,
            Command::OrderAddressWork => self.order_address_work(),
            Command::State(state) => {
                let depth_stencil = matches!(state, State::DepthTest { .. } | State::Stencil(_));
                self.state.state(state, spans, self.queue.device())?;
                if depth_stencil {
                    self.pass_depth_stencil(false);
                }
            }
            Command::ColorMasks(masks) => {
                let written = self.state.color_masks(masks);
                if self.state.original_colors.is_some() {
                    self.rebind_aliased_targets()?;
                } else if written != self.state.written_attachments {
                    self.attachment_change()?;
                    self.state.written_attachments = written;
                }
            }
            Command::DeleteProgram(id) => {
                drop(self.slabs.programs.remove(id));
                self.shared.recycle(id);
            }
            Command::BindPoint(point) => self.set_bind_point(point),
            Command::Program(program) => {
                let program = self
                    .slabs
                    .programs
                    .get(program)
                    .map_err(native_error)?
                    .clone();
                if !program.is_created() {
                    if program.is_deferred() {
                        self.shared
                            .stream
                            .pacing
                            .while_consumer_waits(|| self.programs.wait(&program))
                            .map_err(native_error)?;
                    } else {
                        self.programs.wait(&program).map_err(native_error)?;
                    }
                }
                // The wait above leaves the program created or failed.
                let outputs = (self.state.bind_point == super::BindPoint::Graphics)
                    .then(|| targets::fragment_output_slots(&program))
                    .flatten();
                self.state.bound_program = None;
                self.state.program = Some(program);
                if let Some(outputs) = outputs {
                    let previous = self.unwritten_color_slots();
                    self.state.fragment_outputs = outputs;
                    if self.state.original_colors.is_some()
                        && previous != self.unwritten_color_slots()
                    {
                        self.rebind_aliased_targets()?;
                    }
                }
                // Prepare every bound image for the newly selected program.
                descriptor_state(&mut self.recorder, &mut self.queue)
                    .pipeline(self.state.bind_point)
                    .prepare_all_images();
            }
            Command::Targets {
                colors,
                depth,
                extent,
                layers,
            } => {
                let colors_in = spans.get(colors);
                // Converted into the previous targets' spare vector, which
                // the old targets take afterwards.
                let mut colors = std::mem::take(&mut self.state.spare_colors);
                colors.clear();
                colors
                    .try_reserve(colors_in.len())
                    .map_err(|_| crate::Error::Unsupported("GAL target metadata"))?;
                let mut color_slots = 0;
                for target in colors_in {
                    color_slots = color_slots.max(target.slot as usize + 1);
                    colors.push(graphics::ColorAttachment {
                        slot: target.slot,
                        view: self
                            .slabs
                            .views
                            .get(target.view)
                            .cloned()
                            .map_err(native_error)?,
                        clear: None,
                    });
                }
                let depth = depth
                    .map(|view| self.slabs.views.get(view).cloned())
                    .transpose()
                    .map_err(native_error)?;
                self.state.original_colors = None;
                self.filter_unwritten_aliases(&mut colors, &mut color_slots, layers);
                self.bind_targets(colors, color_slots, depth, extent, layers)?;
            }
            Command::IndexBuffer { range, kind } => {
                self.state.index = Some(IndexBuffer {
                    range: range.native(&self.slabs).map_err(native_error)?,
                    kind,
                })
            }
            Command::CreateBufferTexture { texture, format } => {
                self.buffer_textures.create(texture, format)
            }
            Command::DeleteBufferTexture(texture) => {
                descriptor_state(&mut self.recorder, &mut self.queue)
                    .delete_buffer_texture(texture)?;
                self.buffer_textures.delete(texture);
                self.shared.recycle(texture);
            }
            Command::BufferTextureBinding {
                texture,
                binding,
                range,
            } => {
                let generation = self.buffer_textures.set_storage(texture, range)?;
                descriptor_state(&mut self.recorder, &mut self.queue)
                    .pipeline(self.state.bind_point)
                    .set_binding(
                        binding.set,
                        binding.binding,
                        std::iter::once(Ok(graphics::descriptor::DescriptorRef::BufferTexture {
                            texture,
                            generation,
                        })),
                    )?;
            }
            Command::EmptyIndexBuffer { buffer, kind } => {
                self.state.index = buffer
                    .map(|buffer| {
                        Ok(IndexBuffer {
                            range: graphics::BufferRange {
                                buffer: self.slabs.buffers.get(buffer)?.clone(),
                                offset: 0,
                                size: 0,
                            },
                            kind,
                        })
                    })
                    .transpose()
                    .map_err(native_error)?;
            }
            Command::VertexBuffers(vertices) => {
                let mut descriptor_count = 0;
                let mut layout_changed = false;
                let mut bound = smallvec::SmallVec::<[graphics::VertexBufferState; 17]>::new();
                let result = (|| {
                    for &binding in spans.get(vertices).iter().take(17) {
                        let index = binding.binding as usize;
                        if index >= 17 {
                            return Err(crate::Error::Unsupported("GAL vertex binding index"));
                        }
                        let Some(native) = self
                            .slabs
                            .buffers
                            .find(binding.range.buffer)
                            .map_err(native_error)?
                        else {
                            continue;
                        };
                        let offset = binding.range.offset as u64;
                        let size = binding.range.size as u64;
                        native.range(offset, size.max(1))?;
                        let descriptor = descriptor_count;
                        descriptor_count += 1;
                        let divisor = self.queue.device().host_vertex_divisor(binding.divisor);
                        layout_changed |= self.state.vertices.set(
                            descriptor,
                            graphics::VertexBinding {
                                binding: binding.binding,
                                range: (),
                                stride: binding.stride,
                                rate: binding.rate,
                                divisor,
                            },
                        );
                        let vendor = self.queue.device().capabilities().vendor;
                        let direct = self.queue.device().capabilities().vertex_buffer_alignment < 2
                            && binding.stride.is_multiple_of(4);
                        let size = if vendor == crate::Vendor::Amd && binding.stride != 0 {
                            size.next_multiple_of(u64::from(binding.stride))
                                .min(native.size().saturating_sub(offset))
                        } else {
                            size
                        };
                        let access =
                            graphics::render_access(self.recorder.as_mut(), &mut self.queue)
                                .expect("render vertex access");
                        if direct {
                            if access.vertices.slots[index].as_ref().is_none_or(|old| {
                                !old.matches(native, descriptor, offset, size, binding.stride)
                            }) {
                                let source = graphics::VertexBinding {
                                    binding: binding.binding,
                                    range: graphics::BufferRange::vertex(
                                        native.clone(),
                                        offset,
                                        size,
                                    )?,
                                    stride: binding.stride,
                                    rate: binding.rate,
                                    divisor,
                                };
                                access.vertices.slots[index] = Some(graphics::VertexState {
                                    source: graphics::VertexSource::Binding {
                                        buffer: Arc::as_ptr(&source.range.buffer) as usize,
                                        offset: source.range.offset,
                                        size: source.range.size,
                                    },
                                    descriptor,
                                    converted: graphics::ConvertedVertex::NONE,
                                });
                                bound.push(graphics::VertexBufferState::new(source));
                            }
                        } else {
                            // Retain only the source handle. Native/cache ownership is acquired
                            // by the actual dirty bind, never by an inactive logical slot.
                            let mut binding = binding;
                            binding.range.size = size as i32;
                            access.vertices.slots[index] = Some(graphics::VertexState {
                                source: graphics::VertexSource::Logical(binding),
                                descriptor,
                                converted: graphics::ConvertedVertex::NONE,
                            });
                            access.vertices.dirty(index);
                        }
                    }
                    self.commit_vertex_bindings(&mut bound)
                })();
                layout_changed |= self.state.vertices.truncate(descriptor_count);
                if layout_changed {
                    self.dirty_guest_vertex_input();
                }
                if result.is_err() {
                    self.restore_vertex_bindings(&mut bound);
                }
                result?;
            }
            Command::VertexAttributes(attributes) => {
                self.dirty_guest_vertex_input();
                let attributes = spans.get(attributes);
                let mut alignments = [0; 16];
                let mut dirty_bindings = 0u32;
                self.state.attributes.clear();
                self.state
                    .attributes
                    .try_reserve(attributes.len())
                    .map_err(|_| crate::Error::Unsupported("GAL vertex attribute metadata"))?;
                for attribute in attributes {
                    if let Some(alignment) = alignments.get_mut(attribute.binding as usize) {
                        *alignment = (*alignment).max(attribute.format.scalar_size());
                        dirty_bindings |= 1 << attribute.binding;
                    }
                    let format = self
                        .queue
                        .device()
                        .formats()
                        .vertex(attribute.format)
                        .unwrap_or_else(|| {
                            log::error!(target: "Gpu", "Format {:?} is not supported by the host.", attribute.format);
                            attribute.format.vulkan()
                        });
                    self.state.attributes.push(graphics::VertexAttribute {
                        location: attribute.location,
                        binding: attribute.binding,
                        format,
                        offset: attribute.offset,
                    });
                }
                while dirty_bindings != 0 {
                    let binding = dirty_bindings.trailing_zeros() as usize;
                    dirty_bindings &= !(1 << binding);
                    if self.state.scalar_alignments[binding] != alignments[binding] {
                        self.state.scalar_alignments[binding] = alignments[binding];
                        graphics::render_access(self.recorder.as_mut(), &mut self.queue)
                            .expect("render vertex access")
                            .vertices
                            .dirty(binding);
                    }
                }
            }
            Command::BindingUpdates(records) => self.bind_descriptors(spans.get(records))?,
            Command::BindingUpdate {
                set,
                binding,
                element,
            } => self.bind_descriptor(set, binding, &[element])?,
            Command::CreateArray { array, count } => {
                let index = self.state.arrays.create(array);
                descriptor_state(&mut self.recorder, &mut self.queue).create_array(index, count)?;
            }
            Command::DeleteArray(array) => {
                self.state.arrays.release(array)?;
                self.shared.recycle(array);
            }
            Command::ArrayElements {
                array,
                first,
                elements,
            } => self.set_array_elements(array, first, spans.get(elements))?,
            Command::BeginTransformFeedback => self.state.feedback.begin(),
            Command::EndTransformFeedback => self.state.feedback.end(),
            Command::LoadTransformFeedback { buffer, position } => self.state.feedback.load(
                &self.allocations.buffers,
                usize::from(buffer),
                position,
            )?,
            Command::TransformFeedbackBuffers(buffers) => {
                let mut native = std::array::from_fn(|_| None);
                for (native, range) in native.iter_mut().zip(spans.get(buffers)) {
                    *native = range
                        .as_ref()
                        .map(|range| range.native(&self.slabs))
                        .transpose()
                        .map_err(native_error)?;
                    if let Some(range) = native {
                        signal_write(
                            &mut self.recorder,
                            &mut self.queue,
                            &range.buffer,
                            range.offset,
                            range.size,
                        );
                    }
                }
                self.state.feedback.bind(native);
            }
            Command::Draw(command) => {
                if matches!(
                    &command,
                    super::command::Draw::Direct { vertices: 0, .. }
                        | super::command::Draw::Indexed { count: 0, .. }
                        | super::command::Draw::MeshTasks { groups: 0 }
                ) {
                    return Ok(());
                }
                let linked = self.prepare_program().map_err(native_error)?;
                self.prepare_draw_flush()?;
                if !linked {
                    return Ok(());
                }
                self.prepare_defaults()?;
                let native_command = command
                    .native(self.state.index.as_ref(), &self.slabs)
                    .map_err(native_error)?;
                let converted = self.convert_draw(native_command)?;
                let program = self.state.bound_program.as_ref().unwrap();
                if !program.tessellation()
                    && converted.topology == ash::vk::PrimitiveTopology::PATCH_LIST
                {
                    return Ok(());
                }
                let skipped = converted.command.skips_recording();
                self.state
                    .feedback
                    .prepare(&self.allocations.buffers, skipped)?;
                self.record_draw(&converted.command, converted.topology, skipped)?;
                self.state.feedback.captured(skipped);
                if let Some(closing) = converted.closing {
                    let segment = self
                        .recorder
                        .as_mut()
                        .expect("the main draw opened the recording")
                        .reserve_or_create(
                            &self.allocations.buffers,
                            super::conversion::ClosingDraw::SEGMENT_BYTES,
                        )?;
                    let (copies, command) = closing.commands(&segment)?;
                    for (source, destination) in copies {
                        self.record(RenderCommand::CopyBuffer {
                            source,
                            destination,
                        })?;
                    }
                    self.record_draw(&command, converted.topology, skipped)?;
                }
                self.auto_flush.register_draw();
            }
            Command::DrawTexture {
                helper,
                source,
                sampler,
                source_region,
                destination_region,
            } => {
                let source = self
                    .slabs
                    .views
                    .get(source)
                    .cloned()
                    .map_err(native_error)?;
                let sampler = sampler
                    .map(|sampler| self.slabs.samplers.get(sampler).cloned())
                    .transpose()
                    .map_err(native_error)?;
                let (source, sampler) = self.draw_texture_binding(source, sampler)?;
                let helper = self.helpers.owner(helper)?;
                let draw = helper.draw_texture(
                    source,
                    sampler,
                    source_region,
                    destination_region,
                    &self.state.render,
                )?;
                self.prepare_draw_flush()?;
                if let Some(draw) = draw {
                    self.record_texture_draw(&draw)?;
                    self.auto_flush.register_draw();
                }
            }
            Command::UpdateCounters => self.counter_events.update(),
            Command::CounterReset(kind) => {
                let recorder = RenderRecorder::open_main(
                    &mut self.recorder,
                    &mut self.main_queries,
                    &mut self.queue,
                )?;
                recorder.reset_counter(kind, self.auto_flush.draw_count(), || {
                    self.auto_flush.remaining_queries()
                })?;
            }
            Command::EndHostConditional => {
                if let Some(access) = self.host_counter_access.take() {
                    access.release();
                }
            }
            Command::FlushPendingQuery => {
                if self.auto_flush.should_flush_query() {
                    self.flush()?;
                }
            }
            Command::Dispatch(groups) => {
                self.dispatch(graphics::DispatchCommand::Direct { groups })?
            }
            Command::DispatchIndirect(counts) => {
                self.dispatch(graphics::DispatchCommand::Indirect {
                    commands: counts.native(&self.slabs).map_err(native_error)?,
                })?
            }
            Command::CopyBuffer {
                source,
                destination,
            } => self.queue_copy(source, destination)?,
            Command::ClearBuffer { range, value } => self.record(RenderCommand::ClearBuffer {
                range: range.native(&self.slabs).map_err(native_error)?,
                value,
            })?,
            Command::ComputeBarrier => self.record(RenderCommand::ComputeBarrier)?,
            Command::Barrier => {
                self.record(RenderCommand::GuestBarrier(graphics::GuestBarrier::All))?
            }
            Command::TextureBarrier => {
                self.record(RenderCommand::GuestBarrier(graphics::GuestBarrier::Texture))?
            }
            Command::CommandBufferBarrier => self.record(RenderCommand::GuestBarrier(
                graphics::GuestBarrier::CommandBuffer,
            ))?,
            Command::DeleteBuffer(buffer) => {
                self.shared.buffers.remove(buffer);
                if let Some(native) = self.slabs.buffers.remove(buffer) {
                    let access = graphics::render_access(self.recorder.as_mut(), &mut self.queue)
                        .expect("render buffer access");
                    native.dispose_conversions(access);
                    if native.inner.address_taken() {
                        // Commands of either queue may have reached it: the
                        // recording that keeps it also waits for the other
                        // queue's submitted work.
                        self.follow_other_queue_submissions();
                        self.record(RenderCommand::RetainBuffer(native))?;
                    }
                }
                self.shared.recycle(buffer);
            }
            Command::DeleteSampler(sampler) => {
                drop(self.slabs.samplers.remove(sampler));
                self.shared.recycle(sampler);
            }
            Command::CreateBufferView {
                view,
                range,
                format,
            } => {
                let native = self
                    .slabs
                    .buffers
                    .get(range.buffer)
                    .cloned()
                    .and_then(|buffer| {
                        graphics::NativeBufferView::new(
                            buffer,
                            format,
                            u64::from(range.offset as u32),
                            u64::from(range.size as u32),
                        )
                        .map_err(Arc::new)
                    });
                self.slabs.buffer_views.insert(view, native);
            }
            Command::DeleteBufferView(view) => {
                drop(self.slabs.buffer_views.remove(view));
                self.shared.recycle(view);
            }
            Command::SetBufferData {
                buffer,
                offset,
                bytes,
            } => {
                let bytes = spans.get(bytes);
                if bytes.is_empty() {
                    return Ok(());
                }
                let destination = self.slabs.buffers.get(buffer).map_err(native_error)?;
                if offset > destination.size() {
                    return Err(crate::Error::Unsupported("GAL buffer upload offset"));
                }
                let size = (bytes.len() as u64).min(destination.size() - offset);
                if size == 0 {
                    return Ok(());
                }
                let destination = destination.clone();
                let recorder = RenderRecorder::open_main(
                    &mut self.recorder,
                    &mut self.main_queries,
                    &mut self.queue,
                )?;
                let selected = recorder.set_buffer_data(
                    &self.allocations.buffers,
                    &destination,
                    offset,
                    &bytes[..size as usize],
                );
                let mut written = match selected {
                    Ok(None) => return Ok(()),
                    Ok(Some(count)) => count,
                    Err(error) => return Err(error),
                };
                while written < size as usize {
                    let recorder = RenderRecorder::open_main(
                        &mut self.recorder,
                        &mut self.main_queries,
                        &mut self.queue,
                    )?;
                    let progress = recorder.push_buffer_data(
                        &self.allocations.buffers,
                        &destination,
                        offset + written as u64,
                        &bytes[written..size as usize],
                    );
                    match progress {
                        Ok(0) => {
                            self.flush()?;
                            let recorder = RenderRecorder::open_main(
                                &mut self.recorder,
                                &mut self.main_queries,
                                &mut self.queue,
                            )?;
                            recorder.upload_remaining(
                                &self.queue,
                                &self.allocations.buffers,
                                &destination,
                                offset + written as u64,
                                &bytes[written..size as usize],
                            )?;
                            break;
                        }
                        Ok(count) => written += count,
                        Err(error) => return Err(error),
                    }
                }
            }
            Command::ImageHelper { helper, operation } => {
                let helper = self.helpers.owner(helper)?.clone();
                let operation = operation.native(&self.slabs, &self.helpers)?;
                if let Some(buffer) = operation.written_buffer() {
                    signal_write(
                        &mut self.recorder,
                        &mut self.queue,
                        buffer,
                        0,
                        buffer.size(),
                    );
                }
                operation.record(&helper, self)?;
            }
            Command::DeleteTexture(texture) => {
                drop(self.slabs.textures.remove(texture));
                self.shared.recycle(texture);
            }
            Command::DeleteTextureView(view) => {
                drop(self.slabs.views.remove(view));
                self.shared.recycle(view);
            }
            Command::TextureResidency {
                texture,
                change,
                regions,
            } => self.change_residency(texture, change, spans.get(regions))?,
            // Release completed sync points.
            Command::PreFrame => self.shared.sync.cleanup()?,
            Command::Submit => self.flush()?,
            Command::CopyTextureScaled {
                source,
                destination,
                regions,
            } => {
                let regions = spans.get(regions)[0];
                let source = self.slabs.views.get(source).cloned()?;
                let destination = self.slabs.views.get(destination).cloned()?;
                NativeTextureIo(self).copy_scaled(source, destination, regions)?;
            }
            Command::CopyTexture {
                source,
                destination,
            } => self.record(RenderCommand::CopyImage {
                source: self
                    .slabs
                    .views
                    .get(source)
                    .cloned()
                    .map_err(native_error)?,
                destination: self
                    .slabs
                    .views
                    .get(destination)
                    .cloned()
                    .map_err(native_error)?,
            })?,
            Command::CopyTextureRegion {
                source,
                destination,
                source_offset,
                destination_offset,
                extent,
            } => self.record(RenderCommand::CopyImageRegion {
                source: self
                    .slabs
                    .views
                    .get(source)
                    .cloned()
                    .map_err(native_error)?,
                destination: self
                    .slabs
                    .views
                    .get(destination)
                    .cloned()
                    .map_err(native_error)?,
                source_offset,
                destination_offset,
                extent,
            })?,
            Command::CopyBufferToTexture {
                source,
                destination,
                destination_offset,
                extent,
                row_length,
                image_height,
            } => self.record(RenderCommand::CopyBufferToImage {
                source: source.native(&self.slabs).map_err(native_error)?,
                destination: self
                    .slabs
                    .views
                    .get(destination)
                    .cloned()
                    .map_err(native_error)?,
                destination_offset,
                extent,
                row_length,
                image_height,
            })?,
            Command::CopyTextureToBuffer {
                source,
                destination,
                source_offset,
                extent,
                row_length,
                image_height,
            } => self.record(RenderCommand::CopyImageToBuffer {
                source: self
                    .slabs
                    .views
                    .get(source)
                    .cloned()
                    .map_err(native_error)?,
                destination: destination.native(&self.slabs).map_err(native_error)?,
                source_offset,
                extent,
                row_length,
                image_height,
            })?,
            Command::ClearRenderTargetColor {
                index,
                layer,
                layer_count,
                mask,
                color,
            } => self.clear_render_target_color(index, layer, layer_count, mask, color)?,
            Command::ClearRenderTargetDepthStencil(clear) => {
                self.clear_render_target_depth_stencil(clear)?
            }
        }
        Ok(())
    }
    /// Runs `command` on the queue it needs, as `execute_on_queue`.
    fn execute_cold_on_queue(
        &mut self,
        command: ColdCommand,
        presenter: &mut impl WindowPresenter,
    ) -> crate::Result<()> {
        self.record_queued(Next::Cold(&command))?;
        self.on_queue(command.queue_use(), |renderer| {
            renderer.execute_cold(command, presenter)
        })
    }
    fn execute_cold(
        &mut self,
        command: ColdCommand,
        presenter: &mut impl WindowPresenter,
    ) -> crate::Result<()> {
        let native_error = crate::Error::from;
        match command {
            ColdCommand::Spilled { command, spans } => {
                self.execute_on_queue(&command, spans.spans())?
            }
            ColdCommand::CreateProgram(request) => {
                self.programs.create(request).map_err(native_error)?
            }
            ColdCommand::RegisterProgram { id, program } => {
                self.slabs.programs.insert(id, Ok(program))
            }
            ColdCommand::CounterEvents(events) => self.counter_events = events,
            ColdCommand::CounterReport { kind, result } => self.counter_report(kind, result)?,
            ColdCommand::BeginHostConditional(access) => self.begin_host_conditional(access)?,
            ColdCommand::DriverReports {
                epoch,
                ticks_per_second,
                result,
            } => self.create_driver_reports(epoch, ticks_per_second, result)?,
            ColdCommand::CreateBuffer {
                buffer,
                size,
                access,
                result,
            } => self.slabs.buffers.insert(
                buffer,
                result.complete(
                    self.allocations
                        .buffers
                        .allocate_gal_buffer(size as u64, access | self.guest_buffer_access)
                        .map_err(Arc::new),
                ),
            ),
            ColdCommand::CreateSparseBuffer {
                buffer,
                bindings,
                result,
            } => {
                let native = self.sparse_buffer(&bindings).map_err(Arc::new);
                self.slabs.buffers.insert(buffer, result.complete(native));
            }
            ColdCommand::GetBufferData {
                buffer,
                offset,
                size,
                result,
            } => result.complete(self.buffer_data(buffer, offset, size)),
            ColdCommand::AddressGuestBuffers => {
                self.guest_buffer_access = super::BufferAccess::DEVICE_ADDRESS;
            }
            ColdCommand::GetBufferDeviceAddress { buffer, result } => result.complete(
                self.slabs
                    .buffers
                    .get(buffer)
                    .map_err(native_error)
                    .and_then(|native| native.device_address()),
            ),
            ColdCommand::ImportGuestMemory {
                buffer,
                pages,
                uses,
                result,
                address,
            } => {
                let native = NativeBuffer::import_guest(self.queue.device().clone(), pages, uses)
                    .map_err(Arc::new);
                address.complete(match &native {
                    Ok(native) => native.device_address(),
                    Err(error) => Err(crate::Error::Shared(error.clone())),
                });
                self.slabs.buffers.insert(buffer, result.complete(native));
            }
            ColdCommand::GetTextureData {
                view,
                info,
                selection,
                result,
            } => {
                let data = self
                    .slabs
                    .views
                    .get(view)
                    .cloned()
                    .map_err(native_error)
                    .and_then(|view| NativeTextureIo(self).texture_data(view, &info, selection));
                result.complete(data);
            }
            ColdCommand::CreateTexture {
                texture,
                info,
                view_formats,
                mutable,
                result,
            } => {
                let native = NativeTextureIo(self)
                    .allocate(info, &view_formats, mutable)
                    .map_err(Arc::new);
                self.slabs.textures.insert(texture, result.complete(native));
            }
            ColdCommand::InstallTexture { texture, native } => {
                self.slabs.textures.insert(texture, native)
            }
            ColdCommand::CreateTextureView {
                view,
                texture,
                info,
                format,
                result,
            } => {
                let native = self.slabs.textures.get(texture).and_then(|texture| {
                    texture
                        .view_with_format(info, format.vulkan())
                        .map_err(Arc::new)
                });
                self.slabs.views.insert(view, result.complete(native));
            }
            ColdCommand::InstallTextureView { view, native } => {
                self.slabs.views.insert(view, native)
            }
            ColdCommand::CreateSampler { sampler, info } => self.slabs.samplers.insert(
                sampler,
                graphics::NativeSampler::new(self.queue.device().clone(), &info).map_err(Arc::new),
            ),
            ColdCommand::Present {
                texture,
                crop,
                swap,
            } => self.present(presenter, texture, crop, swap)?,
            ColdCommand::CreateSync { point, submission } => self.create_sync(point, submission)?,
            ColdCommand::UploadTexture {
                view,
                bytes,
                region,
            } => self.upload_texture(view, bytes, region)?,
            ColdCommand::ConvertAstc {
                view,
                source,
                output,
            } => self.convert_astc(view, &source, output)?,
            ColdCommand::ConvertAstcFromTexture {
                view,
                source,
                source_offset,
                plane,
            } => self.convert_astc_from_texture(view, (source, source_offset), &plane)?,
            ColdCommand::UploadTextureFromBuffer {
                view,
                source,
                fallback,
            } => match fallback {
                Some(fallback)
                    if fallback.state.progress() != graphics::ResultProgress::Written =>
                {
                    self.convert_astc(view, &fallback.source, None)?
                }
                _ => {
                    let view = self.slabs.views.get(view).cloned().map_err(native_error)?;
                    let source = source.native(&self.slabs).map_err(native_error)?;
                    self.record(RenderCommand::UploadImageFromBuffer { view, source })?
                }
            },
            ColdCommand::ShaderBlit(request) => request.record(&mut NativeTextureIo(self)),
            ColdCommand::TextureAction(action) => action(&mut NativeTextureIo(self)),
            ColdCommand::Flush(result) => result.complete(self.flush()),
        }
        Ok(())
    }
    /// Reserves an eligible counter for subsequent conditional draws; otherwise
    /// allows a pending query to flush.
    fn begin_host_conditional(&mut self, access: super::HostCounterAccess) -> crate::Result<()> {
        if access.eligible() {
            if access.reserve() {
                self.host_counter_access = Some(access);
            }
        } else if self.auto_flush.should_flush_query() {
            self.flush()?;
        }
        Ok(())
    }
    /// Uploads the whole texture view or one selected region.
    fn upload_texture(
        &mut self,
        view: super::TextureViewId,
        bytes: super::UploadBytes,
        region: Option<([u32; 3], [u32; 3], u32)>,
    ) -> crate::Result<()> {
        let view = self
            .slabs
            .views
            .get(view)
            .cloned()
            .map_err(crate::Error::from)?;
        self.record(match region {
            None => RenderCommand::UploadImage { view, bytes },
            Some((offset, extent, row_length)) => RenderCommand::UploadImageRegion {
                view,
                bytes,
                offset,
                extent,
                row_length,
            },
        })
    }
    /// A sparse alias over `bindings`, whose binding submission is queued.
    fn sparse_buffer(
        &mut self,
        bindings: &[super::SparseBinding],
    ) -> crate::Result<Arc<NativeBuffer>> {
        let bindings = bindings
            .iter()
            .map(|binding| {
                Ok(graphics::SparseBinding {
                    buffer: self
                        .slabs
                        .buffers
                        .get(binding.buffer)
                        .cloned()
                        .map_err(crate::Error::from)?,
                    offset: binding.offset,
                    size: binding.size,
                })
            })
            .collect::<crate::Result<Vec<_>>>()?;
        let native = NativeBuffer::sparse_alias(self.queue.device().clone(), &bindings)?;
        native.sparse.as_ref().unwrap().claim()?;
        let mut submission = graphics::sparse::SparseSubmission::new(native.clone());
        submission.enqueue(&mut self.queue)?;
        submission.publish_queue_ordered();
        self.sparse.push_buffer(submission);
        Ok(native)
    }
    /// Reads mapped, cached storage in place and other storage through a
    /// flush copy, as CPU reads of an uncached mapping bypass the CPU cache
    /// load by load. Either read follows every command sent before it. Pending
    /// CPU writes of mapped storage are first uploaded into the buffer. An
    /// in-place read then waits for GPU writes recorded or in flight, such as
    /// an upload recorded while the buffer was in use. The copy needs no CPU
    /// wait: it follows writes of this queue in submission order and writes
    /// of the other queue through the buffer's use tracking.
    fn buffer_data(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        size: u64,
    ) -> crate::Result<ReadbackData> {
        let source = self
            .slabs
            .buffers
            .get(buffer)
            .cloned()
            .map_err(crate::Error::from)?;
        if size == 0 {
            if offset > source.size() {
                return Err(crate::Error::Unsupported("empty GAL buffer read offset"));
            }
            Ok(ReadbackData::Empty)
        } else if source.is_host_mapped() {
            if graphics::render_access(self.recorder.as_mut(), &mut self.queue)
                .is_some_and(|access| source.has_pending_data(access, offset, size))
            {
                RenderRecorder::open_main(
                    &mut self.recorder,
                    &mut self.main_queries,
                    &mut self.queue,
                )?
                .upload_pending_data(
                    &self.allocations.buffers,
                    &source,
                    offset,
                    size,
                )?;
            }
            if source.is_host_cached() {
                source.finish_gpu_writes(offset, size, || self.flush())?;
                Ok(ReadbackData::mapped(source, offset, size))
            } else {
                self.flush_copy(source, offset, size)
            }
        } else {
            self.flush_copy(source, offset, size)
        }
    }
    /// Copies the range into the flush buffer after every command sent before.
    fn flush_copy(
        &mut self,
        source: Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    ) -> crate::Result<ReadbackData> {
        self.flush()?;
        self.flush
            .buffer_data(&self.allocations, &mut self.queue, source, offset, size)
    }
    /// Assigns `point` the fences of the submissions so far; a deferred
    /// submission leaves an open recording to complete it later.
    fn create_sync(
        &mut self,
        point: Arc<super::sync::SyncPoint>,
        submission: super::SyncSubmission,
    ) -> crate::Result<()> {
        use super::SyncSubmission;
        // The submission that an immediate sync makes here stands between
        // the commands before the point and those after it. An ordered sync
        // keeps that order with the barrier of a guest command buffer
        // boundary, whether or not the recording is submitted here.
        if submission == SyncSubmission::DeferredInOrder && self.recorder.is_some() {
            self.record(RenderCommand::GuestBarrier(
                graphics::GuestBarrier::CommandBuffer,
            ))?;
        }
        let immediate = match submission {
            SyncSubmission::Immediate => true,
            SyncSubmission::Deferred => false,
            // The reader of a counter report is the guest's CPU, which
            // nothing here sees: a recording that holds a report the guest
            // asked for is submitted at once, as an immediate sync's. So is
            // a recording whose queue has nothing to run.
            SyncSubmission::DeferredInOrder => {
                self.auto_flush.should_flush_query() || self.active_queue_idle()?
            }
            // A signal held behind counter reports needs only their copies on
            // the host GPU.
            SyncSubmission::DeferredUnlessReports => self.auto_flush.should_flush_query(),
        };
        let pending = if immediate {
            self.flush()?;
            false
        } else {
            self.recorder.is_some()
                || self.queue.active_queue() == crate::GpuQueue::Graphics
                    && self
                        .main_queries
                        .as_ref()
                        .expect("main query recording missing")
                        .is_recording()
        };
        let fences = self
            .pending
            .iter()
            .filter_map(|submission| Some((submission.native.fence()?, submission.queues)))
            .chain(
                self.sparse
                    .buffer_fences()
                    .map(|fence| (fence, crate::GpuQueues::ALL)),
            )
            .collect();
        point.assign(fences, pending.then(|| self.queue.held_queues()));
        if pending {
            self.recording_syncs.push(point);
        }
        Ok(())
    }
    fn dispatch(
        &mut self,
        command: graphics::DispatchCommand<graphics::BufferRange>,
    ) -> crate::Result<()> {
        let native_error = crate::Error::from;
        if !self.prepare_program().map_err(native_error)? {
            return Ok(());
        }
        // The defaults are created with images, on the graphics queue.
        let program = self.state.bound_program.as_ref().unwrap();
        let queue_use = if queues::compute_queue_program(program)
            && (self.defaults.is_some() || program.templates.bindings().is_empty())
        {
            queues::QueueUse::Channel
        } else {
            queues::QueueUse::Graphics
        };
        self.enter_queue(queue_use)?;
        self.prepare_defaults()?;
        let recorder =
            RenderRecorder::open_main(&mut self.recorder, &mut self.main_queries, &mut self.queue)?;
        let state = &mut self.state;
        let mut texels = super::buffer_texture::TexelResolver {
            textures: &mut self.buffer_textures,
            slabs: &self.slabs,
        };
        recorder.dispatch_resolving(
            graphics::DispatchRef {
                program: state.bound_program.as_ref().unwrap(),
                descriptors: graphics::BindingsRef::Renderer,
                push_constants: &[],
                command: &command,
            },
            state.bind_point,
            &self.allocations.buffers,
            Some(&mut texels),
        )
    }
    fn initialize_defaults(&mut self) -> crate::Result<()> {
        if self.defaults.is_none() {
            // Submit prior recording before the initializer uses the same queue.
            self.flush()?;
            let (defaults, initialize) = graphics::DescriptorDefaults::prepare_native(
                &mut self.queue,
                &self.allocations.images,
                &self.allocations.buffers,
            )?;
            self.pending
                .push_back(super::counter::PendingSubmission::new(initialize));
            descriptor_state(&mut self.recorder, &mut self.queue).set_defaults(defaults.clone());
            self.defaults = Some(defaults);
        }
        Ok(())
    }
    fn draw_texture_binding(
        &mut self,
        source: Arc<graphics::ImageView>,
        sampler: Option<Arc<graphics::NativeSampler>>,
    ) -> crate::Result<(Arc<graphics::ImageView>, Arc<graphics::NativeSampler>)> {
        if let Some(sampler) = sampler {
            return Ok((source, sampler));
        }
        self.initialize_defaults()?;
        Ok((source, self.defaults.as_ref().unwrap().sampler().clone()))
    }
    /// The defaults the renderer's binding tables write for missing
    /// references, created for the first program that declares bindings.
    fn prepare_defaults(&mut self) -> crate::Result<()> {
        let program = self.state.bound_program.as_ref().unwrap();
        if !program.templates.bindings().is_empty() {
            self.initialize_defaults()?;
        }
        Ok(())
    }
    /// Selects the binding table and program slot of `point`. Each table
    /// keeps its program and bindings; which updater's sets are bound at the
    /// native compute bind point is settled when a dispatch is recorded. A
    /// launch can write images the 3D table holds, so returning to it
    /// prepares them again for their barriers, as a program change does.
    fn set_bind_point(&mut self, point: super::BindPoint) {
        if self.state.bind_point == point {
            return;
        }
        self.state.bind_point = point;
        let (program, bound) = &mut self.state.inactive_program;
        std::mem::swap(&mut self.state.program, program);
        std::mem::swap(&mut self.state.bound_program, bound);
        if point == super::BindPoint::Graphics {
            descriptor_state(&mut self.recorder, &mut self.queue)
                .graphics()
                .prepare_all_images();
        }
    }
    /// Applies the binding records to the selected pipeline's descriptor state.
    fn bind_descriptors(&mut self, records: &[super::command::BindingRecord]) -> crate::Result<()> {
        use super::command::BindingRecord;
        let mut rest = records;
        while let [
            BindingRecord::Header {
                set,
                binding,
                count,
            },
            tail @ ..,
        ] = rest
        {
            let count = *count as usize;
            let (elements, tail) = tail.split_at(count);
            let elements = elements.iter().map(|record| match record {
                BindingRecord::Element(element) => *element,
                BindingRecord::Header { .. } => unreachable!("binding records hold their count"),
            });
            self.bind_elements(*set, *binding, elements)?;
            rest = tail;
        }
        Ok(())
    }
    fn bind_descriptor(
        &mut self,
        set: u32,
        binding: u32,
        elements: &[super::Binding],
    ) -> crate::Result<()> {
        self.bind_elements(set, binding, elements.iter().copied())
    }
    fn bind_elements(
        &mut self,
        set: u32,
        binding: u32,
        elements: impl ExactSizeIterator<Item = super::Binding> + Clone,
    ) -> crate::Result<()> {
        let array = elements.clone().find_map(|element| match element {
            super::Binding::Array(array) => Some(array),
            _ => None,
        });
        if let Some(array) = array {
            // An array must be the binding's only element.
            if elements.len() != 1 {
                return Err(crate::Error::Unsupported(
                    "GAL resource array among binding elements",
                ));
            }
            let index = self.state.arrays.index(array)?;
            return descriptor_state(&mut self.recorder, &mut self.queue)
                .pipeline(self.state.bind_point)
                .set_array(set, binding, index);
        }
        let slabs = &self.slabs;
        for element in elements.clone() {
            let handle = match element {
                super::Binding::Buffer(range) if range.write => range.buffer,
                super::Binding::EmptyBuffer {
                    buffer,
                    write: true,
                } => buffer,
                _ => continue,
            };
            let buffer = slabs.buffers.get(handle).map_err(crate::Error::from)?;
            signal_write(
                &mut self.recorder,
                &mut self.queue,
                buffer,
                0,
                buffer.size(),
            );
        }
        let updater =
            descriptor_state(&mut self.recorder, &mut self.queue).pipeline(self.state.bind_point);
        // One buffer is checked against the bound reference before an owned
        // reference is built.
        if elements.len() == 1
            && let Some(super::Binding::Buffer(range)) = elements.clone().next()
        {
            let incoming = slabs
                .buffers
                .get(range.buffer)
                .map_err(crate::Error::from)
                .and_then(|buffer| {
                    graphics::descriptor::BufferBindingRef::new(
                        buffer,
                        range.offset as u64,
                        range.size as u64,
                        range.write,
                    )
                });
            return updater.set_buffer_binding(set, binding, incoming);
        }
        updater.set_binding(
            set,
            binding,
            elements.map(|element| element.reference(slabs).map_err(crate::Error::from)),
        )
    }
    /// Replaces array elements and marks bindings that use the array for an update.
    fn set_array_elements(
        &mut self,
        array: super::ids::ResourceArrayId,
        first: u32,
        elements: &[super::Binding],
    ) -> crate::Result<()> {
        let index = self.state.arrays.index(array)?;
        let slabs = &self.slabs;
        descriptor_state(&mut self.recorder, &mut self.queue).set_array_elements(
            index,
            first,
            elements
                .iter()
                .map(|element| element.reference(slabs).map_err(crate::Error::from)),
        )
    }
}

/// Marks a buffer range as written and reselects overlapping vertex bindings.
/// Storage bindings pass the whole buffer; transform feedback passes its range.
fn signal_write(
    recorder: &mut Option<RenderRecorder>,
    queue: &mut Queue,
    buffer: &Arc<NativeBuffer>,
    offset: u64,
    size: u64,
) {
    if let Some(access) = graphics::render_access(recorder.as_mut(), queue) {
        buffer.signal_write(access, offset, size);
    }
    if let Some(recorder) = recorder {
        recorder.reselect_written_vertex_buffers(buffer, offset, size);
    }
}

/// The descriptor updaters of the open recording, or of the queue between
/// recordings.
fn descriptor_state<'a>(
    recorder: &'a mut Option<RenderRecorder>,
    queue: &'a mut Queue,
) -> &'a mut graphics::DescriptorState {
    match recorder {
        Some(recorder) => recorder.descriptors(),
        None => queue.recording.descriptors(),
    }
}

/// Helper operations record into the renderer's current command buffer.
impl graphics::HelperCommands for Renderer {
    fn device(&self) -> &Arc<Device> {
        self.queue.device()
    }
    fn record(&mut self, command: RenderCommand) -> crate::Result<()> {
        Renderer::record(self, command)
    }
    fn finish_helper(&mut self) {
        graphics::HelperCommands::finish_helper(&mut RenderCommands::borrow(self).0);
    }
    fn parameters(&mut self, words: &[u32]) -> crate::Result<graphics::BufferRange> {
        graphics::HelperCommands::parameters(&mut RenderCommands::borrow(self).0, words)
    }
    fn render_access(&mut self) -> Option<&mut graphics::RenderAccess> {
        graphics::render_access(self.recorder.as_mut(), &mut self.queue)
    }
}
impl graphics::HelperSubmissions for Renderer {
    fn with_helper(
        &mut self,
        record: impl FnOnce(&mut dyn graphics::HelperCommands) -> crate::Result<()>,
    ) -> crate::Result<()> {
        graphics::HelperSubmissions::with_helper(&mut RenderCommands::borrow(self).0, record)
    }
    fn flush(&mut self) -> crate::Result<()> {
        Renderer::flush(self)
    }
}
#[path = "renderer_clear.rs"]
mod clear;
#[path = "renderer_present.rs"]
mod present;
#[path = "renderer_targets.rs"]
mod targets;
#[cfg(all(test, feature = "fault-injection"))]
#[path = "renderer_tests.rs"]
mod tests;

#[path = "renderer_texture_io.rs"]
mod texture_io;
pub use texture_io::{NativeTextureIo, TextureIo};

#[path = "renderer_astc.rs"]
mod astc;
#[path = "renderer_queues.rs"]
mod queues;
#[path = "renderer_recording.rs"]
mod recording;
#[path = "renderer_residency.rs"]
mod residency;
use recording::RenderCommands;

#[path = "renderer_driver_queries.rs"]
mod driver_queries;
