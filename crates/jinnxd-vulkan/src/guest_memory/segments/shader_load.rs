//! The segment probe's program: one invocation loads words through device addresses in a
//! segment and stores them through the segment, as address programs access pool memory.
use crate::{Device, Result};
use ash::vk;
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv::{self, StorageClass},
};

/// The bytes of the program's push constant: the device address of the segment.
const PUSH_BYTES: u32 = size_of::<u64>() as u32;

/// A compute pipeline that loads the 32-bit word at each `loads` offset of the segment and
/// stores it at the matching `stores` offset, both from the segment address it is given.
pub(super) struct LoadProgram<'device> {
    device: &'device Device,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl<'device> LoadProgram<'device> {
    pub(super) fn new(device: &'device Device, loads: &[(u64, u64)]) -> Result<Self> {
        let words = module(loads);
        let mut program = Self {
            device,
            module: vk::ShaderModule::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        // SAFETY: The words are a complete compute module that uses device addresses, which
        // the device enables wherever it has address segments. Every handle created here is
        // destroyed once, in `drop`, after the probe's fence wait.
        unsafe {
            program.module = device
                .raw
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(PUSH_BYTES)];
            program.layout = device.raw.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(program.module)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(program.layout)];
            program.pipeline = device
                .raw
                .create_compute_pipelines(vk::PipelineCache::null(), &info, None)
                .map_err(|(_, error)| error)?[0];
        }
        Ok(program)
    }

    /// Records the program's one invocation against the segment at `segment_address`.
    ///
    /// # Safety
    /// `command` is recording on this device, and every address the program accesses lies in
    /// a segment that outlives the command's execution.
    pub(super) unsafe fn record(&self, command: vk::CommandBuffer, segment_address: u64) {
        // SAFETY: The caller's contract; the pipeline and its layout are live.
        unsafe {
            self.device.raw.cmd_bind_pipeline(
                command,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline,
            );
            self.device.raw.cmd_push_constants(
                command,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &segment_address.to_le_bytes(),
            );
            self.device.raw.cmd_dispatch(command, 1, 1, 1);
        }
    }
}

impl Drop for LoadProgram<'_> {
    fn drop(&mut self) {
        // SAFETY: The probe waited for every submission that used the handles; destroying a
        // null handle is a no-op.
        unsafe {
            self.device.raw.destroy_pipeline(self.pipeline, None);
            self.device.raw.destroy_pipeline_layout(self.layout, None);
            self.device.raw.destroy_shader_module(self.module, None);
        }
    }
}

/// The program's SPIR-V: a push constant holds the segment address, and each pair of `loads`
/// copies the word at its first offset to its second.
fn module(loads: &[(u64, u64)]) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::Int64);
    b.capability(spirv::Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(
        spirv::AddressingModel::PhysicalStorageBuffer64,
        spirv::MemoryModel::GLSL450,
    );
    let void = b.type_void();
    let function_type = b.type_function(void, []);
    let uint = b.type_int(32, 0);
    let address_type = b.type_int(64, 0);
    let block = b.type_struct([address_type]);
    b.decorate(block, spirv::Decoration::Block, []);
    b.member_decorate(
        block,
        0,
        spirv::Decoration::Offset,
        [Operand::LiteralBit32(0)],
    );
    let block_pointer = b.type_pointer(None, StorageClass::PushConstant, block);
    let address_pointer = b.type_pointer(None, StorageClass::PushConstant, address_type);
    let word_pointer = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, uint);
    let push = b.variable(block_pointer, None, StorageClass::PushConstant, None);
    let zero = b.constant_bit32(uint, 0);
    let offsets: Vec<_> = loads
        .iter()
        .map(|&(load, store)| [load, store].map(|offset| b.constant_bit64(address_type, offset)))
        .collect();
    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, function_type)
        .unwrap();
    b.begin_block(None).unwrap();
    let base = b.access_chain(address_pointer, None, push, [zero]).unwrap();
    let base = b.load(address_type, None, base, None, []).unwrap();
    let aligned = || {
        (
            Some(spirv::MemoryAccess::ALIGNED),
            [Operand::LiteralBit32(4)],
        )
    };
    for [load, store] in offsets {
        let pointers = [load, store].map(|offset| {
            let address = b.i_add(address_type, None, base, offset).unwrap();
            b.convert_u_to_ptr(word_pointer, None, address).unwrap()
        });
        let (access, alignment) = aligned();
        let word = b.load(uint, None, pointers[0], access, alignment).unwrap();
        let (access, alignment) = aligned();
        b.store(pointers[1], word, access, alignment).unwrap();
    }
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
    b.module().assemble()
}
