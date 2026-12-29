//! The SPIR-V capabilities and extensions a module may declare beyond its translation's: those
//! whose Vulkan features and properties the device enables, per the Vulkan specification's SPIR-V
//! environment. Translations declare what they use; a hand-written module can use more of the
//! device, such as cooperative matrices.
use crate::Device;
use ash::vk;
use rspirv::spirv::{Capability, ExecutionModel};

/// The pipeline stage of entry points of `model`.
pub(super) fn stage(model: ExecutionModel) -> vk::ShaderStageFlags {
    match model {
        ExecutionModel::Vertex => vk::ShaderStageFlags::VERTEX,
        ExecutionModel::TessellationControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        ExecutionModel::TessellationEvaluation => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        ExecutionModel::Geometry => vk::ShaderStageFlags::GEOMETRY,
        ExecutionModel::Fragment => vk::ShaderStageFlags::FRAGMENT,
        ExecutionModel::GLCompute => vk::ShaderStageFlags::COMPUTE,
        ExecutionModel::TaskEXT => vk::ShaderStageFlags::TASK_EXT,
        ExecutionModel::MeshEXT => vk::ShaderStageFlags::MESH_EXT,
        _ => vk::ShaderStageFlags::empty(),
    }
}

/// The workgroup memory limits of a stage, in bytes.
pub(super) struct WorkgroupLimits {
    /// For the workgroup variables.
    pub(super) shared: u32,
    /// For the workgroup variables and the task payload together.
    pub(super) shared_and_payload: u32,
}

/// The workgroup memory `device` lets a module of `model` declare.
pub(super) fn workgroup_limits(device: &Device, model: ExecutionModel) -> WorkgroupLimits {
    let mesh = device.capabilities().mesh_shaders;
    let (shared, shared_and_payload) = match (model, mesh) {
        (ExecutionModel::GLCompute, _) => {
            let shared = device.limits().max_compute_shared_memory_size;
            (shared, shared)
        }
        (ExecutionModel::TaskEXT, Some(mesh)) => {
            (mesh.task_shared_bytes, mesh.task_payload_and_shared_bytes)
        }
        (ExecutionModel::MeshEXT, Some(mesh)) => (
            mesh.limits.mesh_shared_bytes,
            mesh.limits.mesh_payload_and_shared_bytes,
        ),
        _ => (0, 0),
    };
    WorkgroupLimits {
        shared,
        shared_and_payload,
    }
}

/// Whether `device` enables `capability` for modules of `stage`.
pub(super) fn enables_capability(
    device: &Device,
    capability: Capability,
    stage: vk::ShaderStageFlags,
) -> bool {
    let features = device.enabled_features();
    let subgroups = &device.capabilities().subgroups;
    let subgroup =
        |operation| subgroups.stages.contains(stage) && subgroups.operations.contains(operation);
    match capability {
        Capability::Float16 => features.shader_float16,
        Capability::Float64 => features.shader_float64,
        Capability::Int8 => features.shader_int8,
        Capability::Int16 => features.shader_int16,
        Capability::Int64 => features.shader_int64,
        Capability::StorageBuffer8BitAccess => features.storage_buffer8_bit_access,
        Capability::UniformAndStorageBuffer8BitAccess => {
            features.uniform_and_storage_buffer8_bit_access
        }
        Capability::ImageGatherExtended => features.shader_image_gather_extended,
        Capability::StorageImageMultisample => features.shader_storage_image_multisample,
        Capability::StorageImageReadWithoutFormat => {
            features.shader_storage_image_read_without_format
        }
        Capability::StorageImageWriteWithoutFormat => {
            features.shader_storage_image_write_without_format
        }
        Capability::SampleRateShading => features.sample_rate_shading,
        Capability::ClipDistance => features.shader_clip_distance,
        Capability::CullDistance => features.shader_cull_distance,
        Capability::DrawParameters => features.shader_draw_parameters,
        Capability::DemoteToHelperInvocation => features.shader_demote_to_helper_invocation,
        Capability::VulkanMemoryModel => features.vulkan_memory_model,
        Capability::VulkanMemoryModelDeviceScope => features.vulkan_memory_model_device_scope,
        Capability::GroupNonUniform => subgroup(vk::SubgroupFeatureFlags::BASIC),
        Capability::GroupNonUniformVote => subgroup(vk::SubgroupFeatureFlags::VOTE),
        Capability::GroupNonUniformArithmetic => subgroup(vk::SubgroupFeatureFlags::ARITHMETIC),
        Capability::GroupNonUniformBallot => subgroup(vk::SubgroupFeatureFlags::BALLOT),
        Capability::GroupNonUniformShuffle => subgroup(vk::SubgroupFeatureFlags::SHUFFLE),
        Capability::GroupNonUniformShuffleRelative => {
            subgroup(vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE)
        }
        Capability::GroupNonUniformClustered => subgroup(vk::SubgroupFeatureFlags::CLUSTERED),
        Capability::GroupNonUniformQuad => subgroup(vk::SubgroupFeatureFlags::QUAD),
        Capability::ComputeDerivativeGroupLinearKHR => {
            stage == vk::ShaderStageFlags::COMPUTE && features.compute_derivative_group_linear
        }
        Capability::CooperativeMatrixKHR => device
            .cooperative_matrices()
            .is_some_and(|matrices| matrices.stages.contains(stage)),
        _ => false,
    }
}

/// Whether `device` enables the SPIR-V extension `extension`.
pub(super) fn enables_extension(device: &Device, extension: &str) -> bool {
    let features = device.enabled_features();
    match extension {
        "SPV_KHR_storage_buffer_storage_class" => true,
        "SPV_KHR_8bit_storage" => features.storage_buffer8_bit_access,
        "SPV_KHR_shader_draw_parameters" => features.shader_draw_parameters,
        "SPV_KHR_vulkan_memory_model" => features.vulkan_memory_model,
        "SPV_KHR_terminate_invocation" => features.shader_terminate_invocation,
        "SPV_EXT_demote_to_helper_invocation" => features.shader_demote_to_helper_invocation,
        "SPV_KHR_compute_shader_derivatives" => features.compute_derivative_group_linear,
        "SPV_KHR_cooperative_matrix" => device.cooperative_matrices().is_some(),
        _ => false,
    }
}
