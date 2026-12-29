use super::super::{
    BufferMemoryClass, BufferRange, DescriptorDeclaration, MemoryAllocationDomain, NativeBuffer,
    ShaderProgram,
    buffer_uses::Access,
    descriptor::{DescriptorResolver, ElementRef, TemplateElement},
    render_access::RenderAccess,
};
use super::{DescriptorState, NativeResources, RenderRecorder};
use crate::{
    Device, Error, Queue, Result,
    resources::{CommandLease, Commands, Fence, FencePurpose, complete_before_drop},
};
use ash::vk;
use std::sync::Arc;

const MAX_INLINE_BYTES: usize = 65536;
const MAX_MIRRORABLE_STORAGE: u64 = 8192;
pub(super) const MAX_MIRRORABLE_INDEX: u64 = 131072;
#[derive(Clone, Copy, PartialEq, Eq)]
enum UploadMode {
    Current,
    Nonwaiting,
    Standalone,
}
/// A preload command buffer recorded beside the main one.
pub(super) struct UploadCommands {
    /// Dropped before `commands`, so the resources are released with the
    /// lease rather than at the slot's next release.
    retained: NativeResources,
    pub(super) commands: Commands,
}
/// A submitted preload command buffer, kept until its fence.
pub(super) struct SubmittedUpload {
    _lease: CommandLease,
    pub(super) fence: Arc<Fence>,
}
impl UploadCommands {
    pub(super) fn upload_parts(&mut self) -> (&Commands, &mut NativeResources) {
        (&self.commands, &mut self.retained)
    }
    pub(super) fn new(device: &Arc<Device>, main: &Commands) -> Result<Self> {
        let commands = main.companion()?;
        Self::begin(device, commands)
    }
    pub(super) fn standalone(queue: &Queue) -> Result<Self> {
        Self::begin(queue.device(), Commands::new(queue, 1)?)
    }
    fn begin(device: &Arc<Device>, commands: Commands) -> Result<Self> {
        // SAFETY: This lease is fresh on the same device. Initialization has
        // no host source; uploads fill coherent staging before queue submission,
        // whose host-write domain operation supplies visibility.
        unsafe {
            device.raw.begin_command_buffer(
                commands.buffers[0],
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        Ok(Self {
            retained: NativeResources::new(device.clone(), commands.use_token()),
            commands,
        })
    }
    pub(super) fn initialize_image(
        &mut self,
        allocation: super::super::ImageAllocation,
    ) -> Result<Arc<super::super::NativeImage>> {
        let image = allocation.into_image()?;
        self.retained.image(&image)?;
        // SAFETY: This unpublished image is memory-bound and has no native use.
        // Its sole allocation value is consumed; this lease retains it before
        // recording the constructor's initial layout transition.
        unsafe {
            image.record_initial_transition(
                self.commands.buffers[0],
                self.commands.command_use().queue(),
            );
        }
        Ok(image)
    }
    pub(super) fn upload_image(
        &mut self,
        view: &Arc<super::super::ImageView>,
        source: &BufferRange,
    ) -> Result<()> {
        let region =
            super::super::transfer::buffer_to_image(source, view, [0; 3], view.extent(), 0, 0)?;
        self.retained.view(view)?;
        self.retained
            .used_range(&source.buffer, source.offset, source.size, Access::Read)?;
        let command = self.commands.buffers[0];
        let queue = self.commands.command_use().queue();
        let device = view.image.device();
        // SAFETY: Creation establishes GENERAL on this same lease first.
        // The validated transfer and both native owners remain held to completion.
        unsafe {
            super::super::hazards::image_transfer(
                device,
                command,
                queue,
                view,
                view.range,
                true,
                super::super::hazards::TransferBarrier::Before,
            );
            device.raw.cmd_copy_buffer_to_image(
                command,
                source.buffer.inner.handle,
                view.image.handle,
                vk::ImageLayout::GENERAL,
                &[region],
            );
            super::super::hazards::image_transfer(
                device,
                command,
                queue,
                view,
                view.range,
                true,
                super::super::hazards::TransferBarrier::After,
            );
        }
        Ok(())
    }
    pub(super) fn submit(self, queue: &Queue) -> Result<SubmittedUpload> {
        let (retained, lease, fence) = self.submit_parts(queue)?;
        // The pool may retire this generation while its parent still holds
        // the lease. Attach dependencies so slot retirement clears their
        // ownership bits before a later generation records its own uses.
        drop(retained);
        Ok(SubmittedUpload {
            _lease: lease,
            fence,
        })
    }
    pub(super) fn submit_to_pool(self, queue: &Queue) -> Result<()> {
        let (retained, lease, _fence) = self.submit_parts(queue)?;
        drop(retained);
        // SAFETY: submit_parts installs the accepted submission fence before
        // returning. Dropping retention attaches every dependency to that same
        // lease's release hook. The pool waits submitted fences on teardown.
        unsafe {
            lease.return_submitted();
        }
        Ok(())
    }
    fn submit_parts(self, queue: &Queue) -> Result<(NativeResources, CommandLease, Arc<Fence>)> {
        let fence = Arc::new(Fence::pooled(queue, FencePurpose::Upload)?);
        // SAFETY: The companion records transfers only, with no render or
        // query scope, and retains their resources; end precedes submit.
        unsafe {
            queue
                .device()
                .raw
                .end_command_buffer(self.commands.buffers[0])?;
        }
        self.commands.command_use().wait_at_submission()?;
        // Its own lease and fence keep a successful submission independent of
        // the main command buffer's.
        queue.submit_buffer(
            self.commands.buffers[0],
            fence.clone(),
            self.commands.other_queue_value(),
        )?;
        self.commands.submitted(fence.clone());
        Ok((self.retained, self.commands.into_lease(), fence))
    }
}
impl Drop for SubmittedUpload {
    fn drop(&mut self) {
        complete_before_drop(|| {
            if self.fence.failed_before_submit() {
                Ok(())
            } else {
                self.fence.wait()
            }
        });
    }
}

/// Borrows the single recorder while it records.
/// It owns neither native state nor a second staging arena.
pub(super) struct UploadContext<'a> {
    device: &'a Arc<Device>,
    main: &'a Commands,
    preload: &'a mut Option<UploadCommands>,
    pub(super) retained: &'a mut NativeResources,
    staging: Option<&'a Arc<MemoryAllocationDomain>>,
    buffer_staging: &'a mut super::super::buffer_staging::BufferStaging,
    /// Buffers with mirrors on this recording.
    mirrors: &'a mut Vec<Arc<NativeBuffer>>,
    scope: &'a mut super::RenderingScope,
    invalidated: &'a mut Vec<BufferRange>,
    /// The render loop's access to render-thread buffer state; other
    /// queues' recordings record without it.
    render: Option<&'a mut RenderAccess>,
}
impl RenderRecorder {
    pub(super) fn with_buffer_access<T>(
        &mut self,
        staging: Option<&Arc<MemoryAllocationDomain>>,
        operation: impl FnOnce(&mut DescriptorState, &mut UploadContext<'_>) -> Result<T>,
    ) -> Result<T> {
        let mut invalidated = Vec::new();
        let mut upload = UploadContext {
            device: &self.device,
            main: &self.native.commands,
            preload: &mut self.native.preload,
            retained: &mut self.resources,
            staging,
            buffer_staging: &mut self.buffer_staging,
            mirrors: &mut self.mirrors,
            scope: &mut self.scope,
            invalidated: &mut invalidated,
            render: self.render.access(),
        };
        let result = operation(&mut self.descriptors, &mut upload);
        for range in invalidated {
            self.rebind_buffer(&range.buffer, range.offset, range.size);
        }
        result
    }
    /// A mapped range that no unreleased command
    /// buffer uses is written by the CPU; any other write is ordered on the GPU
    /// through a mirror, an inline update or staging, without a CPU wait.
    pub(crate) fn set_buffer_data(
        &mut self,
        staging: &Arc<MemoryAllocationDomain>,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        bytes: &[u8],
    ) -> Result<Option<usize>> {
        buffer.range(offset, bytes.len() as u64)?;
        buffer.require_ready()?;
        let size = bytes.len() as u64;
        if buffer.is_host_mapped() && !buffer.uses.in_use(offset, size) {
            buffer.set_host_data(offset, bytes)?;
            self.rebind_vertex_buffers(buffer, offset, size);
            let removed = match self.render.access() {
                Some(access) => {
                    let removed = buffer.pending.remove(access, offset, size)?;
                    buffer.signal_write(access, offset, size);
                    removed
                }
                None => false,
            };
            if removed {
                self.rebind_buffer(buffer, offset, size);
            }
            return Ok(None);
        }
        // A write to a range this recording already used becomes pending data
        // that readers see through a staging mirror. The in-place update would
        // end rendering and wait for all earlier GPU work before and after the
        // write. Sparse buffers keep the in-place update.
        let allow_mirror = buffer.sparse.is_none()
            && matches!(
                buffer.memory_class(),
                Some(BufferMemoryClass::HostMappedNoCache | BufferMemoryClass::HostMapped)
            );
        if allow_mirror
            && let Some(access) = self.render.access()
            && !buffer.uses.write_in_use(offset, size)
        {
            buffer.pending.set(access, offset, bytes)?;
            let vertex = self.rebind_vertex_buffers(buffer, offset, size);
            self.rebind_descriptors(buffer, offset, size);
            if vertex {
                self.with_buffer_access(Some(staging), |_, upload| {
                    upload.ordinary(buffer, offset, size)
                })?;
            }
            return Ok(None);
        }
        let mut removed = Ok(false);
        let mut access = self.render.access();
        buffer.visit_write_targets(offset, size, &mut |target, start, bytes| {
            if let Some(access) = access.as_deref_mut()
                && let Ok(changed) = &mut removed
            {
                match target.pending.remove(access, start, bytes) {
                    Ok(removed) => *changed |= removed,
                    Err(error) => removed = Err(error),
                }
            }
        });
        if removed? {
            self.rebind_buffer(buffer, offset, size);
        }
        self.with_buffer_access(Some(staging), |_, upload| {
            upload.upload(buffer, offset, bytes, UploadMode::Current)
        })
        .map(Some)
    }
    /// Uploads the pending data over the range into the buffer, ordered like
    /// any other GPU write to it.
    pub(crate) fn upload_pending_data(
        &mut self,
        staging: &Arc<MemoryAllocationDomain>,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        self.with_buffer_access(Some(staging), |_, upload| {
            upload.ordinary(buffer, offset, size)
        })
    }
    pub(crate) fn push_buffer_data(
        &mut self,
        staging: &Arc<MemoryAllocationDomain>,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        bytes: &[u8],
    ) -> Result<usize> {
        self.with_buffer_access(Some(staging), |_, upload| {
            upload.upload(buffer, offset, bytes, UploadMode::Current)
        })
    }
    pub(crate) fn upload_remaining(
        &mut self,
        queue: &Queue,
        staging: &Arc<MemoryAllocationDomain>,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        bytes: &[u8],
    ) -> Result<()> {
        let mut written = 0;
        while written < bytes.len() {
            let count = self.with_buffer_access(Some(staging), |_, upload| {
                upload.upload(
                    buffer,
                    offset + written as u64,
                    &bytes[written..],
                    UploadMode::Standalone,
                )
            })?;
            if count == 0 {
                self.submit_upload(queue)?;
            } else {
                written += count;
            }
        }
        self.submit_upload(queue)
    }
    fn submit_upload(&mut self, queue: &Queue) -> Result<()> {
        let mut completed = 0;
        for upload in &self.submitted_uploads {
            let fence = &upload.fence;
            if !fence.failed_before_submit() && !fence.ready()? {
                break;
            }
            completed += 1;
        }
        self.submitted_uploads.drain(..completed);
        self.submitted_uploads
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("submitted upload metadata"))?;
        let Some(upload) = self.native.preload.take() else {
            return Ok(());
        };
        let upload = upload.submit(queue)?;
        self.submitted_uploads.push(upload);
        Ok(())
    }
    pub(crate) fn access_buffer(
        &mut self,
        staging: &Arc<MemoryAllocationDomain>,
        range: &BufferRange,
    ) -> Result<()> {
        self.with_buffer_access(Some(staging), |_, upload| {
            upload.ordinary(&range.buffer, range.offset, range.size)
        })
    }
    fn rebind_buffer(&mut self, buffer: &Arc<NativeBuffer>, offset: u64, size: u64) {
        self.rebind_descriptors(buffer, offset, size);
        self.rebind_vertex_buffers(buffer, offset, size);
    }
    fn rebind_descriptors(&mut self, buffer: &NativeBuffer, offset: u64, size: u64) {
        self.descriptors
            .graphics
            .rebind_buffer(buffer, offset, size);
        self.descriptors.compute.rebind_buffer(buffer, offset, size);
        self.descriptors.helper.rebind_buffer(buffer, offset, size);
    }
    /// Updates the descriptor sets of a draw or dispatch of `program` with
    /// `bindings` and appends them to the prepared sets. The graphics or
    /// compute updater of `pipeline` takes the references bound to its table;
    /// an operation with bindings of its own sets them all and updates every
    /// set.
    pub(super) fn prepare_descriptors(
        &mut self,
        program: &Arc<ShaderProgram>,
        bindings: super::super::BindingsRef<'_>,
        pipeline: DescriptorPipeline,
        staging: Option<&Arc<MemoryAllocationDomain>>,
    ) -> Result<()> {
        self.prepare_descriptors_resolving(program, bindings, pipeline, staging, None)
    }
    pub(super) fn prepare_descriptors_resolving(
        &mut self,
        program: &Arc<ShaderProgram>,
        bindings: super::super::BindingsRef<'_>,
        pipeline: DescriptorPipeline,
        staging: Option<&Arc<MemoryAllocationDomain>>,
        texels: Option<&mut crate::gal::buffer_texture::TexelResolver<'_>>,
    ) -> Result<()> {
        self.with_buffer_access(staging, |descriptors, upload| {
            let commands = upload.main;
            let super::DescriptorState {
                graphics,
                compute,
                helper,
                ..
            } = descriptors;
            let (updater, others) = match pipeline {
                DescriptorPipeline::Graphics => (graphics, [compute, helper]),
                DescriptorPipeline::Compute => (compute, [graphics, helper]),
                DescriptorPipeline::Helper => (helper, [graphics, compute]),
            };
            if let super::super::BindingsRef::Table(table) = bindings {
                updater.set_table(table)?;
                updater.signal_all();
            }
            updater.update(
                program,
                commands,
                &mut descriptors.sets,
                &mut DescriptorUpload {
                    upload,
                    texels,
                    others,
                },
                &mut descriptors.prepared,
            )
        })
    }
}
/// The pipeline whose updater prepares a draw's or dispatch's descriptor
/// sets.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DescriptorPipeline {
    Graphics,
    Compute,
    Helper,
}
impl UploadContext<'_> {
    fn end_rendering(&mut self) {
        let command = self.main.buffers[0];
        // SAFETY: The caller records main. Queries and rendering
        // belong to this same command buffer and end before transfer commands.
        unsafe {
            self.scope
                .end(self.device, command, self.render.as_deref_mut());
        }
    }
    pub(super) fn ordinary(
        &mut self,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        let mut result = Ok(());
        buffer.visit_write_targets(offset, size, &mut |target, start, bytes| {
            if result.is_ok() {
                result = self.flush_pending(target, start, bytes);
            }
        });
        result
    }
    /// Drops mirrors over the range and uploads pending data before the command reads it.
    fn flush_pending(&mut self, buffer: &Arc<NativeBuffer>, offset: u64, size: u64) -> Result<()> {
        let Some(access) = self.render.take() else {
            return Ok(());
        };
        let result = self.flush_pending_with(access, buffer, offset, size);
        self.render = Some(access);
        result
    }
    /// `flush_pending` with the access moved out of the context: the
    /// uploads read pending bytes it lends, and each is signalled after its
    /// copy.
    fn flush_pending_with(
        &mut self,
        access: &mut RenderAccess,
        buffer: &Arc<NativeBuffer>,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        let Some(pending) = buffer.pending.get(access) else {
            return Ok(());
        };
        let range = offset..offset + size;
        let invalidated = pending.invalidate(&range);
        if invalidated {
            self.invalidated
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("mirror rebind metadata"))?;
            self.invalidated.push(BufferRange::new(
                buffer.clone(),
                offset,
                size.min(buffer.size() - offset),
            )?);
        }
        let mut index = 0;
        while let Some((start, copied)) = buffer.pending.get(access).and_then(|pending| {
            pending
                .uploads(&range)
                .nth(index)
                .map(|(start, bytes)| (start, bytes.len() as u64))
        }) {
            // Ending a shader scope needs the resource capability. Do it
            // before borrowing pending bytes through that same capability.
            if !self.uses_preload(buffer, start, copied, UploadMode::Nonwaiting) {
                // SAFETY: This context owns the main recording and access is
                // its unique render capability, temporarily lent by flush_pending.
                unsafe {
                    self.scope
                        .end(self.device, self.main.buffers[0], Some(access));
                }
            }
            let (_, bytes) = buffer
                .pending
                .get(access)
                .and_then(|pending| pending.uploads(&range).nth(index))
                .expect("ending rendering preserves pending buffer data");
            self.upload(buffer, start, bytes, UploadMode::Nonwaiting)?;
            buffer.signal_write(access, start, copied);
            index += 1;
        }
        if let Some(pending) = buffer.pending.get(access) {
            pending.remove(&range)?;
        }
        Ok(())
    }
    /// A range with pending data is read through a
    /// staging mirror of it when one can be made, else the data is flushed.
    pub(super) fn mirrorable(&mut self, range: &BufferRange) -> Result<BufferRange> {
        let Some(pending) = self
            .render
            .as_deref_mut()
            .and_then(|access| range.buffer.pending.get(access))
        else {
            if range.buffer.sparse.is_some() {
                self.ordinary(&range.buffer, range.offset, range.size)?;
            }
            return Ok(range.clone());
        };
        let source = range.offset..range.offset + range.size;
        if !pending.overlaps(&source) {
            return Ok(range.clone());
        }
        let command = self.main.command_use();
        if let Some(cached) = pending.cached(command, &source) {
            self.retained.range(&cached)?;
            return Ok(cached);
        }
        // A mirror cannot exist over an in-flight write.
        let mirror = if range.buffer.uses.write_in_use(range.offset, range.size) {
            None
        } else if let Some(staging) = self.staging {
            self.buffer_staging
                .reserve_with(staging, command, range.size, |out| {
                    pending.fill(&range.buffer, &source, out)
                })?
        } else {
            None
        };
        let Some(mirror) = mirror else {
            self.ordinary(&range.buffer, range.offset, range.size)?;
            return Ok(range.clone());
        };
        if pending.mirrorless(command) {
            self.mirrors
                .try_reserve(1)
                .map_err(|_| Error::Unsupported("buffer mirror metadata"))?;
            self.mirrors.push(range.buffer.clone());
        }
        pending.cache(command, source, mirror.clone())?;
        self.retained.range(&mirror)?;
        Ok(mirror)
    }
    fn uses_preload(
        &self,
        destination: &NativeBuffer,
        offset: u64,
        size: u64,
        mode: UploadMode,
    ) -> bool {
        mode == UploadMode::Standalone
            || self.scope.is_active()
                && !destination.rented_range(self.main.command_use(), offset, size)
    }
    fn upload(
        &mut self,
        destination: &Arc<NativeBuffer>,
        offset: u64,
        bytes: &[u8],
        mode: UploadMode,
    ) -> Result<usize> {
        let size = bytes.len() as u64;
        destination.require_usage(vk::BufferUsageFlags::TRANSFER_DST)?;
        destination.require_ready()?;
        destination.range(offset, size)?;
        let preload = self.uses_preload(destination, offset, size, mode);
        if preload && self.preload.is_none() {
            *self.preload = Some(UploadCommands::new(self.device, self.main)?);
        }
        if !preload {
            self.end_rendering();
        }
        let (commands, retained) = if preload {
            let preload = self.preload.as_mut().unwrap();
            (&preload.commands, &mut preload.retained)
        } else {
            (self.main, &mut *self.retained)
        };
        let command = commands.buffers[0];
        let inline = bytes.len() <= MAX_INLINE_BYTES
            && offset.is_multiple_of(4)
            && bytes.len().is_multiple_of(4);
        let sources = if inline {
            [None, None]
        } else {
            let staging = self
                .staging
                .ok_or(Error::Unsupported("buffer upload allocation domain"))?;
            if mode == UploadMode::Nonwaiting {
                match self
                    .buffer_staging
                    .try_push(staging, commands.command_use(), bytes)?
                {
                    Some(sources) => sources,
                    None => [
                        Some(BufferRange::new(staging.upload(bytes)?, 0, size)?),
                        None,
                    ],
                }
            } else {
                let Some(source) =
                    self.buffer_staging
                        .push(staging, commands.command_use(), bytes)?
                else {
                    if self.buffer_staging.wait_free(staging)? {
                        return self.upload(destination, offset, bytes, mode);
                    }
                    return Ok(0);
                };
                [Some(source), None]
            }
        };
        let copied = if inline {
            size
        } else {
            sources.iter().flatten().map(|source| source.size).sum()
        };
        for source in sources.iter().flatten() {
            retained.range(source)?;
        }
        retained.buffer_range(destination, offset, copied)?;
        let mut recorded = Ok(());
        destination.visit_write_targets(offset, copied, &mut |target, start, bytes| {
            if recorded.is_ok() {
                recorded = target
                    .uses
                    .record_write(commands.command_use(), start, bytes);
            }
        });
        recorded?;
        let range = BufferRange::new(destination.clone(), offset, copied)?;
        record_upload(self.device, command, &range, bytes, &sources);
        if let Some(access) = self.render.as_deref_mut() {
            destination.signal_write(access, offset, copied);
        }
        self.scope.emitted.rebind_buffer(
            destination,
            offset,
            copied,
            self.render
                .as_deref_mut()
                .map(|access| &mut access.vertices),
        );
        Ok(copied as usize)
    }
}

struct DescriptorUpload<'a, 'b, 'c> {
    upload: &'a mut UploadContext<'b>,
    texels: Option<&'a mut crate::gal::buffer_texture::TexelResolver<'c>>,
    /// The updaters other than the preparing one, which bind the same
    /// buffers.
    others: [&'a mut super::super::descriptor::DescriptorSetUpdater; 2],
}
impl DescriptorResolver for DescriptorUpload<'_, '_, '_> {
    fn rebind_buffers(&mut self, updater: &mut super::super::descriptor::DescriptorSetUpdater) {
        for range in self.upload.invalidated.drain(..) {
            updater.rebind_buffer(&range.buffer, range.offset, range.size);
            for other in &mut self.others {
                other.rebind_buffer(&range.buffer, range.offset, range.size);
            }
            self.upload.scope.emitted.rebind_buffer(
                &range.buffer,
                range.offset,
                range.size,
                self.upload
                    .render
                    .as_deref_mut()
                    .map(|access| &mut access.vertices),
            );
        }
    }
    fn buffer_texture(
        &mut self,
        declaration: &DescriptorDeclaration,
        texture: crate::gal::BufferTextureId,
        access: Access,
    ) -> Result<TemplateElement> {
        let view = self
            .texels
            .as_deref_mut()
            .ok_or(Error::Unsupported(
                "logical buffer texture outside renderer",
            ))?
            .resolve(texture)?;
        self.upload.resolve(
            declaration,
            view.map_or(ElementRef::NullTexelBuffer, ElementRef::TexelBuffer),
            access,
        )
    }
    fn retain_program(&mut self, program: &Arc<ShaderProgram>) -> Result<()> {
        self.upload.retain_program(program)
    }
    fn retain_array(
        &mut self,
        declaration: &DescriptorDeclaration,
        array: &Arc<super::super::descriptor::RetainedArray>,
        access: Access,
    ) -> Result<()> {
        self.upload.retain_array(declaration, array, access)
    }
    fn resolve(
        &mut self,
        declaration: &DescriptorDeclaration,
        element: ElementRef<'_>,
        access: Access,
    ) -> Result<TemplateElement> {
        self.upload.resolve(declaration, element, access)
    }
}
impl DescriptorResolver for UploadContext<'_> {
    fn retain_program(&mut self, program: &Arc<ShaderProgram>) -> Result<()> {
        self.retained.program(program)
    }
    fn retain_array(
        &mut self,
        _declaration: &DescriptorDeclaration,
        array: &Arc<super::super::descriptor::RetainedArray>,
        access: Access,
    ) -> Result<()> {
        self.retained.array(array, access)
    }
    /// Uniform and small storage buffers the shader
    /// does not write read a mirror of pending data, other buffers flush it;
    /// the command buffer retains each resource and records its use, a write
    /// use for `Access::Write`.
    fn resolve(
        &mut self,
        declaration: &DescriptorDeclaration,
        element: ElementRef<'_>,
        access: Access,
    ) -> Result<TemplateElement> {
        match element {
            ElementRef::Buffer(range) => {
                let mirrorable = declaration.kind == vk::DescriptorType::UNIFORM_BUFFER
                    || access == Access::Read && range.size <= MAX_MIRRORABLE_STORAGE;
                let range = if mirrorable {
                    self.mirrorable(range)?
                } else {
                    self.ordinary(&range.buffer, range.offset, range.size)?;
                    range.clone()
                };
                self.retained
                    .used_range(&range.buffer, range.offset, range.size, access)?;
                return Ok(TemplateElement::buffer(&range));
            }
            ElementRef::AbsentBuffer(Some(buffer)) => {
                self.ordinary(buffer, 0, buffer.size())?;
                self.retained.used_range(buffer, 0, buffer.size(), access)?;
            }
            ElementRef::TexelBuffer(view) => {
                self.ordinary(view.buffer(), view.offset(), view.size())?;
                self.retained
                    .used_range(view.buffer(), view.offset(), view.size(), access)?;
                self.retained.buffer_view(view)?;
            }
            ElementRef::Image { view, sampler } => {
                self.retained.guest_view(view, access)?;
                if let Some(sampler) = sampler {
                    self.retained.sampler(sampler)?;
                }
            }
            ElementRef::Sampler(sampler) => self.retained.sampler(sampler)?,
            ElementRef::AbsentBuffer(None) | ElementRef::NullTexelBuffer => {}
        }
        Ok(TemplateElement::of(element))
    }
}

fn record_upload(
    device: &Device,
    command: vk::CommandBuffer,
    range: &BufferRange,
    bytes: &[u8],
    sources: &[Option<BufferRange>; 2],
) {
    // SAFETY: Both ranges are validated and retained with this actual lease.
    // Rendering is absent here.
    unsafe {
        super::super::hazards::buffer_transfer(
            device,
            command,
            range,
            true,
            super::super::hazards::TransferBarrier::Before,
        );
        if sources[0].is_none() {
            device
                .raw
                .cmd_update_buffer(command, range.buffer.inner.handle, range.offset, bytes);
        } else {
            let mut destination_offset = range.offset;
            for source in sources.iter().flatten() {
                super::super::hazards::buffer_transfer(
                    device,
                    command,
                    source,
                    false,
                    super::super::hazards::TransferBarrier::Before,
                );
                device.raw.cmd_copy_buffer(
                    command,
                    source.buffer.inner.handle,
                    range.buffer.inner.handle,
                    &[vk::BufferCopy::default()
                        .src_offset(source.offset)
                        .dst_offset(destination_offset)
                        .size(source.size)],
                );
                destination_offset += source.size;
            }
        }
        super::super::hazards::buffer_transfer(
            device,
            command,
            range,
            true,
            super::super::hazards::TransferBarrier::After,
        );
    }
}

#[cfg(all(test, feature = "fault-injection"))]
mod tests {
    use super::super::super::{
        BufferRange, MemoryAllocationDomain, MemoryPoolClass, NativeBuffer, RenderBatch,
        RenderCommand,
    };
    use super::RenderRecorder;
    use super::UploadCommands;
    use crate::resources::Commands;
    use crate::{Device, Instance, fault::SubmissionGate, resources::FencePurpose};
    use std::{sync::Arc, time::Duration};

    /// A copy out of a source buffer, held in flight by a submission gate
    /// that a watchdog releases after ten seconds. Fields drop in order, the
    /// instance last.
    struct InFlightRead {
        reading: Option<crate::graphics::RenderSubmission>,
        before: Arc<NativeBuffer>,
        watchdog: Option<(std::sync::mpsc::Sender<()>, std::thread::JoinHandle<bool>)>,
        staging: Arc<MemoryAllocationDomain>,
        queue: crate::Queue,
        _instance: Arc<Instance>,
    }

    impl InFlightRead {
        fn new(
            source: &Arc<NativeBuffer>,
            (instance, device, mut queue, staging): Headless,
        ) -> Self {
            let before = staging.upload(&[0; 16]).unwrap();
            let gate = SubmissionGate::new(device.clone(), Arc::default()).unwrap();
            gate.arm();
            let mut reader = RenderBatch::new(device.clone());
            reader.commands.push(copy(source, &before));
            let reading = reader.submit(&mut queue).unwrap();
            let (release, timeout) = std::sync::mpsc::channel::<()>();
            let watchdog = std::thread::spawn(move || {
                let waited = timeout.recv_timeout(Duration::from_secs(10)).is_err();
                gate.release();
                waited
            });
            Self {
                reading: Some(reading),
                before,
                watchdog: Some((release, watchdog)),
                staging,
                queue,
                _instance: instance,
            }
        }

        /// Waits for the read and returns what it copied.
        fn wait(&mut self) -> Vec<u8> {
            self.reading.take().unwrap().wait().unwrap();
            self.before.inner.read().unwrap()
        }

        /// Releases the read; false when the watchdog had to release it first.
        fn release(&mut self) -> bool {
            let (release, watchdog) = self.watchdog.take().unwrap();
            release.send(()).unwrap();
            !watchdog.join().unwrap()
        }
    }

    fn copy(source: &Arc<NativeBuffer>, destination: &Arc<NativeBuffer>) -> RenderCommand {
        RenderCommand::CopyBuffer {
            source: BufferRange::new(source.clone(), 0, 16).unwrap(),
            destination: BufferRange::new(destination.clone(), 0, 16).unwrap(),
        }
    }

    type Headless = (
        Arc<Instance>,
        Arc<Device>,
        crate::Queue,
        Arc<MemoryAllocationDomain>,
    );

    fn headless() -> Headless {
        let instance = Instance::new(&[], true).unwrap();
        let (device, queue) = Device::headless(&instance).unwrap();
        let staging = Arc::new(MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            Default::default(),
        ));
        (instance, device, queue, staging)
    }

    /// A recording whose submission fails returns its staging ring to the
    /// queue: the next recording reserves from the same ring.
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn preload_dependencies_retire_before_a_late_parent_lease() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = crate::Device::headless(&instance).unwrap();
        let images = MemoryAllocationDomain::new(
            device.clone(),
            super::super::super::MemoryPoolClass::OptimalImage,
            Default::default(),
        );
        let mut upload = UploadCommands::standalone(&queue).unwrap();
        let first = upload.commands.buffers[0];
        let image = upload
            .initialize_image(
                images
                    .allocate_image_uninitialized(
                        super::super::super::ImageInfo::color([1, 1]),
                        &[],
                    )
                    .unwrap(),
            )
            .unwrap();
        let weak = Arc::downgrade(&image);
        let parent = upload.submit(&queue).unwrap();
        drop(image);
        assert!(weak.upgrade().is_some());
        // Exhaust the other fifteen native slots. Reclaim waits for this
        // initialization, releases its dependencies, then rents a new generation
        // even though the parent still owns its old submitted lease.
        let occupied: Vec<_> = (0..15).map(|_| Commands::new(&queue, 1).unwrap()).collect();
        let reused = Commands::new(&queue, 1).unwrap();
        assert_eq!(reused.buffers[0], first);
        assert!(
            weak.upgrade().is_none(),
            "completed slot still retains the prior generation's image"
        );
        drop(parent);
        assert!(
            Commands::new(&queue, 1).is_err(),
            "late parent released the new recording generation"
        );
        drop((reused, occupied, images, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn a_failed_submission_keeps_the_queue_staging_ring() {
        let (instance, device, mut queue, _) = headless();
        let log = instance.validation_log();
        let staging = Arc::new(MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            Default::default(),
        ));
        let mut recorder = RenderRecorder::new(&mut queue, FencePurpose::Render).unwrap();
        let first = recorder.reserve_or_create(&staging, 16).unwrap();
        crate::fault::fail_once(crate::fault::FaultPoint::Submit);
        assert!(recorder.submit(&mut queue).is_err());
        let mut recorder = RenderRecorder::new(&mut queue, FencePurpose::Render).unwrap();
        let second = recorder.reserve_or_create(&staging, 16).unwrap();
        assert!(Arc::ptr_eq(&first.buffer, &second.buffer));
        recorder.submit(&mut queue).unwrap().wait().unwrap();
        drop((first, second, staging, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn startup_failure_and_unwind_return_the_unique_recording_owner() {
        let (instance, device, mut queue, staging) = headless();
        let log = instance.validation_log();
        let images = MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::OptimalImage,
            Default::default(),
        );
        crate::fault::fail_once(crate::fault::FaultPoint::ImageCreate);
        assert!(
            images
                .upload_rgba_for_startup(&staging, &mut queue, [1, 1], &[0; 4])
                .is_err()
        );
        let mut recorder = RenderRecorder::new(&mut queue, FencePurpose::Render).unwrap();
        assert!(
            recorder.render.access().is_some(),
            "startup error lost main ownership"
        );
        recorder.abandon(&mut queue);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            RenderRecorder::record_and_submit(
                &mut queue,
                FencePurpose::Render,
                |_| -> crate::Result<()> {
                    panic!("abort a reached temporary recording");
                },
            )
        }));
        assert!(unwind.is_err());
        let mut recorder = RenderRecorder::new(&mut queue, FencePurpose::Render).unwrap();
        assert!(
            recorder.render.access().is_some(),
            "unwind lost main ownership"
        );
        recorder.abandon(&mut queue);
        images
            .upload_rgba_for_startup(&staging, &mut queue, [1, 1], &[255; 4])
            .unwrap();
        drop((images, staging, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn failed_main_releases_image_dependencies_before_slot_reuse() {
        let (instance, device, mut queue, staging) = headless();
        let log = instance.validation_log();
        let images = MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::OptimalImage,
            Default::default(),
        );
        let image = images
            .upload_rgba_for_startup(&staging, &mut queue, [1, 1], &[0; 4])
            .unwrap();
        let weak = Arc::downgrade(&image);
        let command = RenderCommand::ClearColor {
            view: image.full_view().unwrap(),
            color: ash::vk::ClearColorValue { float32: [1.0; 4] },
        };
        let mut recorder = RenderRecorder::new(&mut queue, FencePurpose::Render).unwrap();
        recorder.record_command(&command, &staging).unwrap();
        drop((command, image));
        crate::fault::fail_once(crate::fault::FaultPoint::Submit);
        assert!(recorder.submit(&mut queue).is_err());
        assert!(
            weak.upgrade().is_none(),
            "failed slot retained hooks after release"
        );
        let mut recorder = RenderRecorder::new(&mut queue, FencePurpose::Render).unwrap();
        assert!(recorder.render.access().is_some());
        recorder.abandon(&mut queue);
        drop((images, staging, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    /// A write to a range that a submitted, incomplete command buffer reads
    /// becomes pending data without a CPU wait: that read keeps the old bytes
    /// and later commands read the new ones. An idle range is written
    /// directly.
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn writes_to_ranges_in_flight_are_ordered_on_the_gpu() {
        let headless = headless();
        let log = headless.0.validation_log();
        let source = headless.3.upload(&[1; 16]).unwrap();
        let mut read = InFlightRead::new(&source, headless);
        let after = read.staging.upload(&[0; 16]).unwrap();
        // SAFETY: The test records only buffers of this queue's device.
        let mut recorder = RenderRecorder::new(&mut read.queue, FencePurpose::Render).unwrap();
        let selected = recorder.set_buffer_data(&read.staging, &source, 0, &[2; 16]);
        assert!(read.release(), "the write waited for the reader");
        assert_eq!(selected.unwrap(), None);
        recorder
            .record_command(&copy(&source, &after), &read.staging)
            .unwrap();
        recorder.submit(&mut read.queue).unwrap().wait().unwrap();
        assert_eq!(read.wait(), [1; 16]);
        assert_eq!(after.inner.read().unwrap(), [2; 16]);

        let mut recorder = RenderRecorder::new(&mut read.queue, FencePurpose::Render).unwrap();
        let selected = recorder.set_buffer_data(&read.staging, &source, 0, &[3; 16]);
        assert_eq!(selected.unwrap(), None);
        assert_eq!(source.inner.read().unwrap(), [3; 16]);
        recorder.submit(&mut read.queue).unwrap().wait().unwrap();
        drop((source, after, read));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    /// The write flag of a storage binding records
    /// a write use when the binding is resolved: a CPU write to the range
    /// later in the same command buffer cannot become pending data and is
    /// staged, while a binding that only reads leaves the pending path open.
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn written_storage_keeps_later_writes_out_of_pending_data() {
        use super::super::super::{
            BindingsRef, DescriptorDeclaration, DescriptorElement, DispatchCommand, DispatchRef,
            ShaderLayout, ShaderProgram, StageSource, descriptor::DescriptorRef,
        };
        use ash::vk;
        let (instance, device, mut queue, staging) = headless();
        let log = instance.validation_log();
        let words: Vec<u32> = include_bytes!("../../../tests/shaders/specialization.comp.spv")
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        // SAFETY: The maintained shader accesses set 0 binding 0, a storage
        // buffer of at least eight bytes.
        let source =
            unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words.into()) }.unwrap();
        let program = ShaderProgram::new(
            device.clone(),
            vec![source],
            ShaderLayout {
                descriptors: vec![DescriptorDeclaration {
                    set: 0,
                    binding: 0,
                    kind: vk::DescriptorType::STORAGE_BUFFER,
                    count: 1,
                    stages: vk::ShaderStageFlags::COMPUTE,
                    min_size: 8,
                }],
                push_constants: vec![],
            },
        )
        .unwrap();
        // SAFETY: The test records only buffers of this queue's device.
        let command = DispatchCommand::Direct { groups: [1, 1, 1] };
        let mut staged = Vec::new();
        for written in [true, false] {
            let buffer = staging
                .allocate_gal_buffer(16, crate::gal::BufferAccess::STREAM)
                .unwrap();
            let element =
                DescriptorElement::Buffer(BufferRange::new(buffer.clone(), 0, 16).unwrap());
            let reference = if written {
                DescriptorRef::Written(element)
            } else {
                DescriptorRef::Element(element)
            };
            let mut recorder = RenderRecorder::new(&mut queue, FencePurpose::Render).unwrap();
            recorder
                .descriptors()
                .graphics()
                .set_binding(0, 0, std::iter::once(Ok(reference)))
                .unwrap();
            let dispatch = DispatchRef {
                program: &program,
                descriptors: BindingsRef::Renderer,
                push_constants: &[],
                command: &command,
            };
            recorder
                .dispatch_resolving(dispatch, crate::gal::BindPoint::Graphics, &staging, None)
                .unwrap();
            staged.push(
                recorder
                    .set_buffer_data(&staging, &buffer, 0, &[2; 16])
                    .unwrap()
                    .is_some(),
            );
            recorder.submit(&mut queue).unwrap().wait().unwrap();
        }
        assert_eq!(staged, [true, false]);
        drop((program, staging, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    /// A stream buffer keeps a write to a range in flight as pending data on
    /// every vendor: the buffer's memory is not written,
    /// and a later reader in the next command buffer sees the new bytes.
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn stream_buffer_writes_in_flight_become_pending_data() {
        let headless = headless();
        let log = headless.0.validation_log();
        let source = headless
            .3
            .allocate_gal_buffer(16, crate::gal::BufferAccess::STREAM)
            .unwrap();
        source.inner.write(&[1; 16]).unwrap();
        let mut read = InFlightRead::new(&source, headless);
        let after = read.staging.upload(&[0; 16]).unwrap();
        // SAFETY: The test records only buffers of this queue's device.
        let mut recorder = RenderRecorder::new(&mut read.queue, FencePurpose::Render).unwrap();
        let selected = recorder.set_buffer_data(&read.staging, &source, 0, &[2; 16]);
        assert!(read.release(), "the write waited for the reader");
        assert_eq!(selected.unwrap(), None);
        assert_eq!(source.inner.read().unwrap(), [1; 16]);
        recorder
            .record_command(&copy(&source, &after), &read.staging)
            .unwrap();
        recorder.submit(&mut read.queue).unwrap().wait().unwrap();
        assert_eq!(read.wait(), [1; 16]);
        assert_eq!(after.inner.read().unwrap(), [2; 16]);
        drop((source, after, read));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
