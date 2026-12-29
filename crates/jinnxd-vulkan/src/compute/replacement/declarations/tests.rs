use super::{AddressRoot, Declarations, Mismatch};
use crate::capabilities::{CooperativeMatrices, MatrixConfiguration};
use ash::vk;
use rspirv::{
    binary::Assemble,
    dr::Builder,
    dr::Operand,
    spirv::{
        AddressingModel, Capability, CooperativeMatrixUse, Decoration, ExecutionMode,
        ExecutionModel, FunctionControl, MemoryAccess, MemoryModel, StorageClass,
    },
};
use std::collections::BTreeSet;

/// A compute module as glslc writes it for SPIR-V 1.6: its local size of 64 is an
/// `OpExecutionModeId`, and it multiplies 16 by 16 half-precision matrices of subgroup scope.
fn matrix_module() -> Vec<u32> {
    let mut builder = Builder::new();
    builder.set_version(1, 6);
    for capability in [
        Capability::Shader,
        Capability::Float16,
        Capability::VulkanMemoryModel,
        Capability::CooperativeMatrixKHR,
    ] {
        builder.capability(capability);
    }
    builder.extension("SPV_KHR_cooperative_matrix");
    builder.memory_model(AddressingModel::Logical, MemoryModel::Vulkan);
    let void = builder.type_void();
    let function_type = builder.type_function(void, []);
    let uint = builder.type_int(32, 0);
    let half = builder.type_float(16, None);
    let float = builder.type_float(32, None);
    let subgroup = vk::ScopeKHR::SUBGROUP.as_raw().cast_unsigned();
    let [one, sixteen, sixty_four, subgroup] =
        [1, 16, 64, subgroup].map(|value| builder.constant_bit32(uint, value));
    let mut matrix = |component, role: CooperativeMatrixUse| {
        let role = builder.constant_bit32(uint, role as u32);
        builder.type_cooperative_matrix_khr(component, subgroup, sixteen, sixteen, role)
    };
    let a = matrix(half, CooperativeMatrixUse::MatrixAKHR);
    let b = matrix(half, CooperativeMatrixUse::MatrixBKHR);
    let accumulator = matrix(float, CooperativeMatrixUse::MatrixAccumulatorKHR);
    let main = builder
        .begin_function(void, None, FunctionControl::NONE, function_type)
        .unwrap();
    builder.begin_block(None).unwrap();
    let [x, y, z] = [a, b, accumulator].map(|ty| builder.undef(ty, None));
    builder
        .cooperative_matrix_mul_add_khr(accumulator, None, x, y, z, None)
        .unwrap();
    builder.ret().unwrap();
    builder.end_function().unwrap();
    builder.entry_point(ExecutionModel::GLCompute, main, "main", []);
    builder.execution_mode_id(main, ExecutionMode::LocalSizeId, [sixty_four, one, one]);
    builder.module().assemble()
}

#[test]
fn a_local_size_in_an_execution_mode_id_is_read() {
    let declarations = Declarations::read(&matrix_module()).unwrap();
    assert_eq!(declarations.local_size, Some([64, 1, 1]));
}

#[test]
fn matrices_with_a_scope_id_fit_their_configuration() {
    let declarations = Declarations::read(&matrix_module()).unwrap();
    let configuration = MatrixConfiguration {
        m: 16,
        n: 16,
        k: 16,
        a: vk::ComponentTypeKHR::FLOAT16,
        b: vk::ComponentTypeKHR::FLOAT16,
        c: vk::ComponentTypeKHR::FLOAT32,
        result: vk::ComponentTypeKHR::FLOAT32,
        saturating_accumulation: false,
        scope: vk::ScopeKHR::SUBGROUP,
    };
    let device = CooperativeMatrices {
        stages: vk::ShaderStageFlags::COMPUTE,
        configurations: vec![configuration],
    };
    declarations.matrices.check(Some(&device)).unwrap();
    // A device without cooperative matrices refuses the module, so its matrices were read.
    assert!(declarations.matrices.check(None).is_err());
}

/// A store [`address_store_module`] adds through an address the checks cannot trace.
enum UntracedStore {
    /// Through an address loaded from a buffer, which is data.
    ThroughData,
    /// Through the first buffer's address rebuilt as the second's plus their distance.
    Rebuilt,
}

/// A compute module that stores through the address in pushed word 10 (word 2 of the fragment
/// stage's block) and, through a function variable, through the address in word 9 of the
/// fragment stage's block, and makes the `untraced` store.
fn address_store_module(untraced: Option<UntracedStore>) -> Vec<u32> {
    let mut builder = Builder::new();
    for capability in [
        Capability::Shader,
        Capability::Int64,
        Capability::PhysicalStorageBufferAddresses,
    ] {
        builder.capability(capability);
    }
    builder.memory_model(
        AddressingModel::PhysicalStorageBuffer64,
        MemoryModel::GLSL450,
    );
    let void = builder.type_void();
    let function_type = builder.type_function(void, []);
    let uint = builder.type_int(32, 0);
    let ulong = builder.type_int(64, 0);
    let [zero, one, five, six, seven, nine, ten, twenty_four] =
        [0, 1, 5, 6, 7, 9, 10, 24].map(|value| builder.constant_bit32(uint, value));
    let sixteen = builder.constant_bit64(ulong, 16);
    let [stages, words] = [five, twenty_four].map(|length| builder.type_array(ulong, length));
    let runtime = builder.type_runtime_array(ulong);
    for array in [stages, words, runtime] {
        builder.decorate(array, Decoration::ArrayStride, [Operand::LiteralBit32(8)]);
    }
    let pushed = builder.type_struct([ulong, stages, uint, uint, uint, uint, words]);
    let block = builder.type_struct([runtime]);
    for (ty, offsets) in [(pushed, &[0, 8, 48, 52, 56, 60, 64][..]), (block, &[0][..])] {
        builder.decorate(ty, Decoration::Block, []);
        for (member, &offset) in offsets.iter().enumerate() {
            let offset = [Operand::LiteralBit32(offset)];
            builder.member_decorate(ty, member as u32, Decoration::Offset, offset);
        }
    }
    let pushed_pointer = builder.type_pointer(None, StorageClass::PushConstant, pushed);
    let pushed_word = builder.type_pointer(None, StorageClass::PushConstant, ulong);
    let device = StorageClass::PhysicalStorageBuffer;
    let block_pointer = builder.type_pointer(None, device, block);
    let device_word = builder.type_pointer(None, device, ulong);
    let device_uint = builder.type_pointer(None, device, uint);
    let local_word = builder.type_pointer(None, StorageClass::Function, ulong);
    let pushed = builder.variable(pushed_pointer, None, StorageClass::PushConstant, None);
    let main = builder
        .begin_function(void, None, FunctionControl::NONE, function_type)
        .unwrap();
    builder.begin_block(None).unwrap();
    let local = builder.variable(local_word, None, StorageClass::Function, None);
    let aligned = |bytes| [Operand::LiteralBit32(bytes)];
    let pushed_load = |builder: &mut Builder, indices: [u32; 2]| {
        let word = builder
            .access_chain(pushed_word, None, pushed, indices)
            .unwrap();
        builder.load(ulong, None, word, None, []).unwrap()
    };
    let device_load = |builder: &mut Builder, pointer| {
        let access = Some(MemoryAccess::ALIGNED);
        builder
            .load(ulong, None, pointer, access, aligned(8))
            .unwrap()
    };
    let store = |builder: &mut Builder, address| {
        let pointer = builder
            .convert_u_to_ptr(device_uint, None, address)
            .unwrap();
        let access = Some(MemoryAccess::ALIGNED);
        builder.store(pointer, seven, access, aligned(4)).unwrap();
    };
    let buffer = pushed_load(&mut builder, [six, ten]);
    let moved = builder.i_add(ulong, None, buffer, sixteen).unwrap();
    store(&mut builder, moved);
    let stage_block = pushed_load(&mut builder, [one, one]);
    let stage_block = builder
        .convert_u_to_ptr(block_pointer, None, stage_block)
        .unwrap();
    let word = builder
        .access_chain(device_word, None, stage_block, [zero, nine])
        .unwrap();
    let block_address = device_load(&mut builder, word);
    builder.store(local, block_address, None, []).unwrap();
    let held = builder.load(ulong, None, local, None, []).unwrap();
    store(&mut builder, held);
    let address = match untraced {
        Some(UntracedStore::ThroughData) => {
            let pointer = builder.convert_u_to_ptr(device_word, None, buffer).unwrap();
            Some(device_load(&mut builder, pointer))
        }
        Some(UntracedStore::Rebuilt) => {
            let distance = builder.i_sub(ulong, None, buffer, held).unwrap();
            Some(builder.i_add(ulong, None, held, distance).unwrap())
        }
        None => None,
    };
    if let Some(address) = address {
        store(&mut builder, address);
    }
    builder.ret().unwrap();
    builder.end_function().unwrap();
    builder.entry_point(ExecutionModel::GLCompute, main, "main", [pushed]);
    builder.execution_mode(main, ExecutionMode::LocalSize, [1, 1, 1]);
    builder.module().assemble()
}

#[test]
fn address_stores_are_traced_to_their_block_words() {
    let declarations = Declarations::read(&address_store_module(None)).unwrap();
    let stage_word = |index| AddressRoot::BlockWord { stage: 1, index };
    assert_eq!(
        declarations.writes.addresses,
        BTreeSet::from([stage_word(2), stage_word(9)])
    );
    for untraced in [UntracedStore::ThroughData, UntracedStore::Rebuilt] {
        assert!(matches!(
            Declarations::read(&address_store_module(Some(untraced))),
            Err(Mismatch::UntracedWrite)
        ));
    }
}
