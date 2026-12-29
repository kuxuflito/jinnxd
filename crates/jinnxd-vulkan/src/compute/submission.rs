use super::{ComputeShader, buffer::Allocation, consumer::DispatchData};
use crate::{
    Device, Queue, Result,
    resources::{CommandLease, Commands, Fence, FencePurpose, complete_before_drop},
};
use ash::vk;
use std::sync::Arc;

/// Owns every object referenced by one queue submit. Errors from a fence query
/// cannot release these owners; Drop waits unless completion was proven.
pub(crate) struct Submission {
    device: Arc<Device>,
    commands: Option<CommandLease>,
    descriptor_sets: Option<crate::descriptor_pool::DescriptorSets>,
    // Shared with threads that wait for completion without the request lock.
    fence: Option<Arc<Fence>>,
    _shader: Option<Arc<ComputeShader>>,
    data: Option<DispatchData>,
    pub(super) staging: Vec<Allocation>,
    results: Option<crate::graphics::RenderResults>,
    submitted: bool,
    pub completed: bool,
    #[cfg(feature = "fault-injection")]
    _gate: Option<Arc<crate::fault::SubmissionGate>>,
}
impl Submission {
    #[cfg(feature = "fault-injection")]
    pub(super) fn shader_weak(&self) -> Option<std::sync::Weak<ComputeShader>> {
        self._shader.as_ref().map(Arc::downgrade)
    }
    pub(super) fn capture(
        device: Arc<Device>,
        shader: Option<Arc<ComputeShader>>,
        data: Option<DispatchData>,
        staging: Vec<Allocation>,
    ) -> Self {
        Self {
            device: device.clone(),
            commands: None,
            descriptor_sets: None,
            fence: None,
            _shader: shader,
            data,
            staging,
            results: None,
            submitted: false,
            completed: false,
            #[cfg(feature = "fault-injection")]
            _gate: None,
        }
    }
    pub(crate) fn device(&self) -> &Arc<Device> {
        &self.device
    }
    pub(crate) fn prepare_results(&mut self) -> Result<()> {
        #[cfg(feature = "fault-injection")]
        crate::fault::check(crate::fault::FaultPoint::ComputeOutputPreparation)?;
        let mut readbacks = Vec::new();
        if let Some(data) = &self.data {
            readbacks
                .try_reserve_exact(data.readbacks.len())
                .map_err(|_| crate::Error::Unsupported("compute output allocation"))?;
            for range in &data.readbacks {
                let size = usize::try_from(range.size)
                    .map_err(|_| crate::Error::Unsupported("compute output address space"))?;
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(size)
                    .map_err(|_| crate::Error::Unsupported("compute output allocation"))?;
                bytes.resize(size, 0);
                readbacks.push(bytes);
            }
        }
        self.results = Some(crate::graphics::RenderResults {
            readbacks,
            query_storage: None,
        });
        Ok(())
    }
    pub(crate) fn submitted(&self) -> bool {
        self.submitted
    }
    pub(crate) fn enqueue(&mut self, queue: &mut Queue) -> Result<()> {
        if self.submitted || !Arc::ptr_eq(&self.device, queue.device()) {
            return Err(crate::Error::Unsupported(
                "invalid prepared compute enqueue",
            ));
        }
        self.clear_recording();
        let commands = Commands::new(queue, 1)?;
        #[cfg(feature = "fault-injection")]
        crate::fault::compute_submission_created(0);
        let recorded = self.record(&commands, queue);
        self.commands = Some(commands.into_lease());
        recorded
    }
    fn record(&mut self, commands: &Commands, queue: &mut Queue) -> Result<()> {
        let device = self.device.clone();
        let owner = self;
        let command = commands.buffers[0];
        unsafe {
            owner.fence = Some(Arc::new(Fence::pooled(queue, FencePurpose::Compute)?));
            #[cfg(feature = "fault-injection")]
            crate::fault::compute_submission_created(2);
            device.raw.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            #[cfg(feature = "fault-injection")]
            crate::fault::check(crate::fault::FaultPoint::ComputeRecord)?;
            if let (Some(shader), Some(data)) = (&owner._shader, &owner.data) {
                let (native, layout, descriptor_layouts) = shader.handles();
                if !data.bindings.is_empty() {
                    let declarations = shader.layout().bindings();
                    owner.descriptor_sets =
                        Some(shader.descriptors.allocate(&device, descriptor_layouts)?);
                    #[cfg(feature = "fault-injection")]
                    {
                        crate::fault::compute_submission_created(1);
                        crate::fault::check(crate::fault::FaultPoint::ComputeDescriptor)?;
                    }
                    let sets = owner.descriptor_sets.as_ref().unwrap();
                    let buffers: Vec<_> = data
                        .bindings
                        .iter()
                        .map(|b| {
                            vk::DescriptorBufferInfo::default()
                                .buffer(b.buffer.allocation.buffer.handle)
                                .offset(b.offset)
                                .range(b.size)
                        })
                        .collect();
                    let writes: Vec<_> = data
                        .bindings
                        .iter()
                        .zip(&buffers)
                        .zip(declarations)
                        .map(|((b, info), declaration)| {
                            vk::WriteDescriptorSet::default()
                                .dst_set(sets[b.set as usize])
                                .dst_binding(b.binding)
                                .descriptor_type(declaration.kind.descriptor_type())
                                .buffer_info(std::slice::from_ref(info))
                        })
                        .collect();
                    device.raw.update_descriptor_sets(&writes, &[]);
                    device.raw.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::COMPUTE,
                        layout,
                        0,
                        sets,
                        &[],
                    );
                }
                // All compute allocations are exclusive to this consumer and queue.
                // Cover host initialization, preceding shader writes, and earlier
                // snapshot reads before another shader may overwrite a buffer.
                memory_barrier(
                    &device.raw,
                    command,
                    vk::PipelineStageFlags::HOST
                        | vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::HOST_WRITE
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::UNIFORM_READ
                        | vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                );
                device.shaders.cmd_bind_shaders(
                    command,
                    &[vk::ShaderStageFlags::COMPUTE],
                    &[native],
                );
                if !data.groups.contains(&0) {
                    device.raw.cmd_dispatch(
                        command,
                        data.groups[0],
                        data.groups[1],
                        data.groups[2],
                    );
                }
                device.unbind_compute_shader(command);
                if !data.readbacks.is_empty() {
                    record_readbacks(&device, command, data, &owner.staging);
                }
            }
            device.raw.end_command_buffer(command)?;
            let buffers = [command];
            let info = vk::SubmitInfo::default().command_buffers(&buffers);
            let fence = owner.fence.as_ref().unwrap().handle;
            #[cfg(feature = "fault-injection")]
            {
                crate::fault::check(crate::fault::FaultPoint::ComputeSubmit)?;
                owner._gate = crate::fault::submit(queue, &info, fence)?;
            }
            #[cfg(not(feature = "fault-injection"))]
            device.raw.queue_submit(*queue.lock(), &[info], fence)?;
            commands.submitted(owner.fence.as_ref().unwrap().clone());
            owner.submitted = true;
        }
        Ok(())
    }
    pub(crate) fn try_complete(&mut self) -> Result<Option<crate::graphics::RenderResults>> {
        if !self.ready()? {
            return Ok(None);
        }
        self.completed = true;
        #[cfg(feature = "fault-injection")]
        crate::fault::check(crate::fault::FaultPoint::ComputeReadback)?;
        let results = self.results.as_mut().unwrap();
        for (staging, bytes) in self.staging.iter().zip(&mut results.readbacks) {
            staging.buffer.read_into(bytes)?;
        }
        let results = self.results.take().unwrap();
        self.clear_recording();
        Ok(Some(results))
    }
    fn clear_recording(&mut self) {
        #[cfg(feature = "fault-injection")]
        for (kind, exists) in [
            (0, self.commands.is_some()),
            (1, self.descriptor_sets.is_some()),
            (2, self.fence.is_some()),
        ] {
            if exists {
                crate::fault::compute_submission_destroyed(kind);
            }
        }
        self.commands = None;
        self.descriptor_sets = None;
        self.fence = None;
        #[cfg(feature = "fault-injection")]
        {
            self._gate = None;
        }
    }
    pub(crate) fn fence(&self) -> Option<Arc<Fence>> {
        self.fence.clone()
    }
    pub fn ready(&self) -> Result<bool> {
        #[cfg(feature = "fault-injection")]
        crate::fault::check(crate::fault::FaultPoint::ComputePoll)?;
        let Some(fence) = &self.fence else {
            return Ok(self.completed);
        };
        unsafe { self.device.raw.get_fence_status(fence.handle) }.map_err(Into::into)
    }
    pub fn wait(&self) -> Result<()> {
        let Some(fence) = &self.fence else {
            return Ok(());
        };
        unsafe {
            self.device
                .raw
                .wait_for_fences(&[fence.handle], true, u64::MAX)
        }
        .map_err(Into::into)
    }
}
impl Drop for Submission {
    fn drop(&mut self) {
        if self.submitted && !self.completed {
            complete_before_drop(|| self.wait());
        }
        self.clear_recording();
    }
}
unsafe fn memory_barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    src: vk::PipelineStageFlags,
    dst: vk::PipelineStageFlags,
    read: vk::AccessFlags,
    write: vk::AccessFlags,
) {
    unsafe {
        device.cmd_pipeline_barrier(
            command,
            src,
            dst,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(read)
                .dst_access_mask(write)],
            &[],
            &[],
        );
    }
}

/// Copies the dispatch's readback ranges into their staging after its shader
/// writes, visible to the host at completion.
///
/// # Safety
/// `command` is recording outside rendering through its lease, and the
/// submission retains `data`'s buffers and `staging` through completion.
unsafe fn record_readbacks(
    device: &Device,
    command: vk::CommandBuffer,
    data: &DispatchData,
    staging: &[Allocation],
) {
    // SAFETY: The caller's contract covers every recorded command.
    unsafe {
        memory_barrier(
            &device.raw,
            command,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        for (range, staging) in data.readbacks.iter().zip(staging) {
            device.raw.cmd_copy_buffer(
                command,
                range.buffer.allocation.buffer.handle,
                staging.buffer.handle,
                &[vk::BufferCopy::default()
                    .src_offset(range.offset)
                    .size(range.size)],
            );
        }
        memory_barrier(
            &device.raw,
            command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::HOST_READ,
        );
    }
}
