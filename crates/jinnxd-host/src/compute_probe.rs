//! Fixed host SSBO diagnostic, independent of guest shader/resource support.
use jinnxd_vulkan::{Device, Error, Result, SubmissionService, compute::*};
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv as spv,
};
use std::sync::Arc;

/// Generates the two bounded, repository-owned diagnostic kernels.
pub fn source(add: bool) -> HostComputeSource {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spv::Capability::Shader);
    b.memory_model(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolean = b.type_bool();
    let uint = b.type_int(32, 0);
    let vector = b.type_vector(uint, 3);
    let array = b.type_runtime_array(uint);
    b.decorate(
        array,
        spv::Decoration::ArrayStride,
        [Operand::LiteralBit32(4)],
    );
    let block = b.type_struct([array]);
    b.decorate(block, spv::Decoration::Block, []);
    b.member_decorate(
        block,
        0,
        spv::Decoration::Offset,
        [Operand::LiteralBit32(0)],
    );
    let input_ptr = b.type_pointer(None, spv::StorageClass::Input, vector);
    let block_ptr = b.type_pointer(None, spv::StorageClass::StorageBuffer, block);
    let element_ptr = b.type_pointer(None, spv::StorageClass::StorageBuffer, uint);
    let global = b.variable(input_ptr, None, spv::StorageClass::Input, None);
    b.decorate(
        global,
        spv::Decoration::BuiltIn,
        [Operand::BuiltIn(spv::BuiltIn::GlobalInvocationId)],
    );
    let buffer = b.variable(block_ptr, None, spv::StorageClass::StorageBuffer, None);
    b.decorate(
        buffer,
        spv::Decoration::DescriptorSet,
        [Operand::LiteralBit32(0)],
    );
    b.decorate(buffer, spv::Decoration::Binding, [Operand::LiteralBit32(0)]);
    let zero = b.constant_bit32(uint, 0);
    let three = b.constant_bit32(uint, 3);
    let increment = b.constant_bit32(uint, if add { 11 } else { 7 });
    let signature = b.type_function(void, []);
    let main = b
        .begin_function(void, None, spv::FunctionControl::NONE, signature)
        .unwrap();
    b.entry_point(spv::ExecutionModel::GLCompute, main, "main", [global]);
    b.execution_mode(main, spv::ExecutionMode::LocalSize, [1, 1, 1]);
    b.begin_block(None).unwrap();
    let xyz = b.load(vector, None, global, None, []).unwrap();
    let x = b.composite_extract(uint, None, xyz, [0]).unwrap();
    let y = b.composite_extract(uint, None, xyz, [1]).unwrap();
    let z = b.composite_extract(uint, None, xyz, [2]).unwrap();
    let yz = b.bitwise_or(uint, None, y, z).unwrap();
    let first_row = b.i_equal(boolean, None, yz, zero).unwrap();
    let length = b.array_length(uint, None, buffer, 0).unwrap();
    let inside = b.u_less_than(boolean, None, x, length).unwrap();
    let enabled = b.logical_and(boolean, None, inside, first_row).unwrap();
    let write = b.id();
    let done = b.id();
    b.selection_merge(done, spv::SelectionControl::NONE)
        .unwrap();
    b.branch_conditional(enabled, write, done, []).unwrap();
    b.begin_block(Some(write)).unwrap();
    let element = b
        .access_chain(element_ptr, None, buffer, [zero, x])
        .unwrap();
    let base = if add {
        b.load(uint, None, element, None, []).unwrap()
    } else {
        b.i_mul(uint, None, x, three).unwrap()
    };
    let value = b.i_add(uint, None, base, increment).unwrap();
    b.store(element, value, None, []).unwrap();
    b.branch(done).unwrap();
    b.begin_block(Some(done)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    let layout = ComputeLayout::new(vec![BufferDeclaration {
        min_size: 1,
        set: 0,
        kind: BufferKind::Storage,
        binding: 0,
        access: if add {
            BufferAccess::ReadWrite
        } else {
            BufferAccess::Write
        },
    }])
    .unwrap();
    // SAFETY: logical addressing, Shader capability only, one declared storage array.
    // ArrayLength guards every access against the bound range for any dispatch;
    // y=z=0 prevents duplicate writers when group counts have multiple rows.
    // The fixed local size and entry point match the generated module.
    unsafe { HostComputeSource::new(b.module().assemble().into_boxed_slice(), [1; 3], layout) }
        .unwrap()
}

pub(crate) struct Probe {
    consumer: ComputeConsumer,
    accepted: Vec<OperationId>,
    completed: usize,
}
impl Probe {
    #[expect(
        clippy::print_stdout,
        reason = "the probe reports its events as JSON lines on stdout"
    )]
    pub(crate) fn new(device: Arc<Device>) -> Result<Self> {
        let mut consumer = ComputeConsumer::new(device, CompileLimits::default())?;
        consumer.enable_diagnostics();
        let buffer = consumer.create_buffer(&[0; 256])?;
        let mut operations = Vec::new();
        for add in [false, true] {
            operations.push(ComputeOp::Dispatch(Dispatch::new(
                source(add),
                [64, 1, 1],
                vec![BufferBinding {
                    set: 0,
                    binding: 0,
                    buffer: buffer.clone(),
                    offset: 0,
                    size: 256,
                }],
                vec![ReadbackRange {
                    buffer: buffer.clone(),
                    offset: 0,
                    size: 256,
                }],
            )?));
        }
        operations.push(ComputeOp::CompletionPoint);
        let mut accepted = Vec::new();
        for op in operations {
            let id = consumer.try_push(op).map_err(|rejected| {
                Error::Message(format!("compute admission: {:?}", rejected.reason))
            })?;
            println!(
                "{{\"event\":\"accepted\",\"operation\":{}}}",
                accepted.len()
            );
            accepted.push(id);
        }
        Ok(Self {
            consumer,
            accepted,
            completed: 0,
        })
    }
    pub(crate) fn pending(&self) -> bool {
        self.completed < 3
    }
    pub(crate) fn marker_pending(&self) -> bool {
        self.accepted
            .get(2)
            .is_some_and(|id| matches!(self.consumer.status(*id), Some(OperationStatus::Pending)))
    }
    pub(crate) fn service(
        &mut self,
        service: &SubmissionService,
        mut complete: impl FnMut(usize, Vec<u32>),
    ) -> Result<ComputeProgress> {
        let progress = self.consumer.poll_ordered(service)?;
        while let Some(result) = self.consumer.take_completed() {
            if self.accepted.get(self.completed) != Some(&result.id)
                || !matches!(result.status, OperationStatus::Complete)
            {
                return Err(Error::Message(format!("compute completion: {:?}", result)));
            }
            let values: Vec<u32> = result
                .readbacks
                .iter()
                .flat_map(|bytes| {
                    bytes
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                })
                .collect();
            let expected: Vec<u32> = match self.completed {
                0 => (0..64).map(|i| 3 * i + 7).collect(),
                1 => (0..64).map(|i| 3 * i + 18).collect(),
                _ => Vec::new(),
            };
            if values != expected {
                return Err(Error::Message("compute SSBO mismatch".into()));
            }
            println!(
                "{{\"event\":\"complete\",\"operation\":{},\"values\":{:?}}}",
                self.completed, values
            );
            complete(self.completed, values);
            self.completed += 1;
        }
        Ok(progress)
    }
    pub(crate) fn shutdown(&mut self, service: &SubmissionService) -> Result<()> {
        self.consumer.close();
        self.consumer.shutdown_ordered(service)
    }
}
