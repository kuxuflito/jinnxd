use super::{BufferRange, PushConstants, ShaderProgram, descriptor::PreparedDescriptors};
use crate::{Device, Error, Result};
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy)]
pub enum DispatchCommand<B> {
    Direct {
        groups: [u32; 3],
    },
    /// Twelve-byte VkDispatchIndirectCommand. Generated group counts must respect
    /// the device's max_compute_work_group_count and the shader access contract.
    Indirect {
        commands: B,
    },
}
pub(crate) struct Dispatch {
    pub program: Arc<ShaderProgram>,
    pub descriptors: super::DescriptorBindings,
    pub push_constants: Vec<PushConstants>,
    pub command: DispatchCommand<BufferRange>,
}
pub(crate) struct DispatchRef<'a> {
    pub program: &'a Arc<ShaderProgram>,
    pub descriptors: super::BindingsRef<'a>,
    pub push_constants: &'a [PushConstants],
    pub command: &'a DispatchCommand<BufferRange>,
}
impl Dispatch {
    pub(crate) fn borrow(&self) -> DispatchRef<'_> {
        DispatchRef {
            program: &self.program,
            descriptors: super::BindingsRef::Table(&self.descriptors),
            push_constants: &self.push_constants,
            command: &self.command,
        }
    }
}
/// Records `dispatch` with the sets `descriptors` prepared for it alone.
pub(super) fn record_dispatch(
    device: &Arc<Device>,
    command: vk::CommandBuffer,
    dispatch: &DispatchRef<'_>,
    descriptors: &PreparedDescriptors,
    barriers: &mut super::hazards::BarrierState,
    owner: &mut super::RenderAccess,
) -> Result<()> {
    if !dispatch.program.compute() || !Arc::ptr_eq(dispatch.program.device(), device) {
        return Err(Error::Message(
            "dispatch requires a compute shader on this device".into(),
        ));
    }
    match &dispatch.command {
        DispatchCommand::Direct { groups } => {
            if groups
                .iter()
                .zip(device.limits().max_compute_work_group_count)
                .any(|(n, max)| *n > max)
            {
                return Err(Error::Message(
                    "compute dispatch exceeds group limits".into(),
                ));
            }
        }
        DispatchCommand::Indirect { commands } => {
            commands.buffer.range(commands.offset, commands.size)?;
            commands
                .buffer
                .require_usage(vk::BufferUsageFlags::INDIRECT_BUFFER)?;
            if commands.offset % 4 != 0 || commands.size < 12 {
                return Err(Error::Message(
                    "compute indirect command alignment/range".into(),
                ));
            }
        }
    }
    dispatch
        .program
        .validate_push_constants(dispatch.push_constants)?;
    barriers.program(dispatch.program, false, false);
    barriers.bindings(descriptors.images(0), owner);
    // SAFETY: The recorder validates and captures all native resources against
    // this command buffer before entry. Preparation validates immutable sets,
    // push ranges and dispatch arguments before native emission.
    unsafe {
        barriers.emit(device, command);
        dispatch.program.bind(command);
        descriptors.bind(0, command, vk::PipelineBindPoint::COMPUTE, dispatch.program);
        for p in dispatch.push_constants {
            device.raw.cmd_push_constants(
                command,
                dispatch.program.layout,
                p.stages,
                p.offset,
                &p.bytes,
            );
        }
        match &dispatch.command {
            DispatchCommand::Direct { groups } => device
                .raw
                .cmd_dispatch(command, groups[0], groups[1], groups[2]),
            DispatchCommand::Indirect { commands } => device.raw.cmd_dispatch_indirect(
                command,
                commands.buffer.inner.handle,
                commands.offset,
            ),
        }
        device.unbind_compute_shader(command);
    }
    Ok(())
}
