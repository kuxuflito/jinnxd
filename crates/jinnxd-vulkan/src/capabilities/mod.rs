//! Device requirements, enabled features and the capabilities reported to the
//! GPU layer and shader translator.
//!
//! Selection reads each physical device into a [`Probe`] and derives a
//! [`Selection`] from it without further Vulkan calls, so tests can inject
//! feature, property and format sets directly. Every graphics consumer draws
//! with shader objects and dynamic rendering, so a device needs Vulkan 1.3,
//! `shaderObject` and `dynamicRendering`; otherwise it is rejected with every
//! missing item. There is no pipeline backend to fall back to.
//!
//! Under `VK_EXT_shader_object`, dynamic-state commands accept either their
//! own feature or `shaderObject`. Selection enables the extended and vertex
//! input dynamic-state features when present without requiring them. Only
//! state whose values need a feature
//! is gated: logic operations (`logicOp`), depth clamp (`depthClamp`), depth
//! clip range (`depthClipControl`), depth clip enable (`depthClipEnable`),
//! Bresenham lines (`bresenhamLines`) and sample locations. Native draw features
//! used by the renderer are enabled when supported.
mod device_addresses;
mod features;
mod probe;
mod swapchain_maintenance;
#[cfg(test)]
mod tests;
mod vendor;

pub use device_addresses::{DeviceAddressFeature, DeviceAddresses};
pub use features::Features;
pub(crate) use probe::{
    CooperativeMatrices, DescriptorBufferProperties, MAX_DESCRIPTOR_BYTES, MatrixConfiguration,
    Probe, TexelBufferAlignment, TexelOffsetAlignment, imports_buffers,
};
#[cfg(test)]
pub(crate) use probe::{Properties, QueueFamily};
pub(crate) use swapchain_maintenance::SwapchainMaintenance;
pub use vendor::Vendor;

use crate::format::Format;
use ash::vk;
use jinnxd_shader::{HostCapabilities, MeshLimits, NanCoordinates};
use std::ffi::CStr;

/// Host operating-system facts that select driver workarounds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Platform {
    pub windows: bool,
}

impl Platform {
    pub const HOST: Self = Self {
        windows: cfg!(windows),
    };
}

/// Extensions every device must provide for shader-object drawing.
const REQUIRED_EXTENSIONS: [&CStr; 1] = [c"VK_EXT_shader_object"];

/// The extension presentation needs. A form of [`SwapchainMaintenance`] is
/// enabled besides it when the device offers one.
const PRESENTATION_EXTENSION: &CStr = c"VK_KHR_swapchain";

/// Features every graphics consumer uses.
const REQUIRED_FEATURES: [&str; 2] = ["shader_object", "dynamic_rendering"];

/// Extensions enabled whenever the device offers them.
const OPTIONAL_EXTENSIONS: [&CStr; 37] = [
    c"VK_EXT_conditional_rendering",
    c"VK_EXT_calibrated_timestamps",
    c"VK_KHR_dynamic_rendering",
    c"VK_EXT_extended_dynamic_state",
    c"VK_EXT_extended_dynamic_state2",
    c"VK_EXT_extended_dynamic_state3",
    c"VK_EXT_vertex_input_dynamic_state",
    c"VK_EXT_sample_locations",
    c"VK_EXT_transform_feedback",
    c"VK_EXT_mesh_shader",
    c"VK_KHR_draw_indirect_count",
    c"VK_KHR_push_descriptor",
    c"VK_EXT_blend_operation_advanced",
    c"VK_EXT_custom_border_color",
    c"VK_EXT_image_view_min_lod",
    c"VK_EXT_depth_bias_control",
    c"VK_EXT_vertex_attribute_divisor",
    // Enabling descriptor indexing avoids a RADV issue with disposed buffer bindings.
    c"VK_EXT_descriptor_indexing",
    c"VK_EXT_fragment_shader_interlock",
    c"VK_EXT_index_type_uint8",
    c"VK_EXT_primitive_topology_list_restart",
    c"VK_EXT_robustness2",
    c"VK_EXT_shader_stencil_export",
    c"VK_KHR_shader_float16_int8",
    c"VK_EXT_shader_subgroup_ballot",
    c"VK_NV_geometry_shader_passthrough",
    c"VK_NV_viewport_array2",
    c"VK_EXT_depth_clip_control",
    c"VK_EXT_primitives_generated_query",
    // The specification requires enabling the portability subset when present.
    c"VK_KHR_portability_subset",
    c"VK_EXT_4444_formats",
    c"VK_KHR_8bit_storage",
    c"VK_KHR_maintenance2",
    c"VK_EXT_attachment_feedback_loop_layout",
    c"VK_EXT_attachment_feedback_loop_dynamic_state",
    c"VK_AMD_buffer_marker",
    c"VK_EXT_memory_budget",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryType {
    /// Every memory heap is device-local.
    Unified,
    Dedicated,
    /// Dedicated memory whose host-visible device-local memory is slow to read.
    DedicatedSlowStorage,
}

/// Hardware families that need specific workarounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Quirks {
    pub amd_gcn: bool,
    pub amd_rdna3: bool,
    pub amd_windows: bool,
    pub intel_arc: bool,
    pub intel_windows: bool,
    pub intel_linux: bool,
    pub nvidia_pre_turing: bool,
    pub qualcomm_proprietary: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvancedBlend {
    pub correlated_overlap: bool,
    pub non_premultiplied_src_color: bool,
    pub non_premultiplied_dst_color: bool,
}

/// Portability-subset restrictions; every operation is supported on full
/// Vulkan implementations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Portability {
    pub triangle_fans: bool,
    pub point_polygons: bool,
    pub image_view_2d_on_3d: bool,
    pub sampler_lod_bias: bool,
}

/// What the selected device supports beyond the shader-object baseline.
///
/// Behavior that is fixed for this backend, such as BGRA formats, separate
/// samplers or the absence of native quads, is not reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub vendor: Vendor,
    pub quirks: Quirks,
    pub memory: MemoryType,
    /// Total size of the device-local heaps.
    pub device_memory: u64,

    /// Advanced blend equations, set per draw with
    /// `vkCmdSetColorBlendAdvancedEXT`, which shader objects always provide.
    pub advanced_blend: Option<AdvancedBlend>,
    pub conditional_rendering: bool,
    pub custom_border_color: bool,
    /// Image views that keep sampling off their first levels (`VK_EXT_image_view_min_lod`),
    /// which let a loaded texture's large levels convert over later frames.
    pub(crate) image_view_min_lod: bool,
    pub depth_bias_control: bool,
    pub depth_bias_exact: bool,
    /// Draws clip to the guest's -1..1 depth range when they set it with
    /// `vkCmdSetDepthClipNegativeOneToOneEXT`, as checked by a draw when the
    /// device is created; without it, shaders convert depth.
    pub depth_clip_control: bool,
    /// Draws with a count from a buffer (`drawIndirectCount`). The GPU layer
    /// uses this value to select its multi-draw-indirect-count macro path.
    pub draw_indirect_count: bool,
    pub(crate) fill_mode_non_solid: bool,
    pub logic_op: bool,
    pub depth_clamp: bool,
    pub index_type_uint8: bool,
    pub multi_viewport: bool,
    pub null_descriptors: bool,
    /// `None` without `VK_KHR_push_descriptor`.
    pub max_push_descriptors: Option<u32>,
    pub precise_occlusion_queries: bool,
    /// Primitives generated queries, including while rasterization is
    /// discarded, which the guest's primitive counter needs.
    pub(crate) primitives_generated_queries: bool,
    pub primitive_restart_list: bool,
    pub primitive_restart_patch_list: bool,
    pub transform_feedback: bool,
    pub transform_feedback_queries: bool,
    pub vertex_attribute_divisor: bool,
    /// Square attachment texel size for a console shading-rate image, when supported.
    pub shading_rate_tile: Option<u32>,
    pub attachment_feedback_loop: bool,
    pub dynamic_attachment_feedback_loop: bool,
    /// Task and mesh shaders, which Switch 2 mesh draws need; `None` without
    /// them.
    pub(crate) mesh_shaders: Option<MeshShaders>,
    pub portability: Portability,
    pub vertex_buffer_alignment: u32,
    /// Color, depth and stencil sample counts supported together.
    pub sample_counts: vk::SampleCountFlags,
    pub sub_texel_precision_bits: u32,
    pub min_resource_alignment: u64,

    /// Explicit depth clipping independent of depth clamp.
    pub depth_clip_enable: bool,
    /// Bresenham line rasterization, set as dynamic state.
    pub bresenham_lines: bool,
    /// Sample counts that accept programmable sample locations.
    pub sample_locations: Option<vk::SampleCountFlags>,

    pub astc: bool,
    pub bc123: bool,
    pub bc45: bool,
    pub bc67: bool,
    pub etc2: bool,
    pub five_bit_formats: bool,
    pub r4g4b4a4: bool,
    pub scaled_vertex_formats: bool,
    pub sparse_buffer: bool,
    /// Sparse buffers with device addresses whose unbound pages read zero and drop writes: the
    /// segments of the host driver's GPU address space.
    pub address_segments: bool,
    /// 2D images whose memory binds tile by tile, with unbound tiles reading
    /// zero and the standard tile shapes.
    pub sparse_resident_images: bool,
    pub cubemap_view: bool,

    pub fragment_shader_interlock: bool,
    pub geometry_shaders: bool,
    pub geometry_shader_passthrough: bool,
    pub tessellation_shaders: bool,
    pub image_load_formatted: bool,
    pub layer_vertex_tessellation: bool,
    pub viewport_index_vertex_tessellation: bool,
    pub viewport_mask: bool,
    pub quad_control: bool,
    pub quad_divergent_implicit_lod: bool,
    nan_coordinates: NanCoordinates,
    unorm_output_rounding: bool,
    dont_inline_address_translations: bool,
    /// [`HostCapabilities::linear_compute_lanes`].
    linear_compute_lanes: bool,
    /// [`HostCapabilities::words_from_stage_blocks`].
    words_from_stage_blocks: bool,
    /// [`HostCapabilities::ballots_include_inactive_lanes`].
    ballots_include_inactive_lanes: bool,
    pub shader_float64: bool,
    pub shader_int8: bool,
    pub shader_non_uniform_indexing: bool,
    pub shader_stencil_export: bool,
    pub storage_image_multisample: bool,
    pub texture_gather_offsets: bool,
    pub texture_gather_offset_range: [i32; 2],
    pub vertex_store_and_atomics: bool,
    pub subgroups: SubgroupSupport,
    /// Shaders can convert single to half precision exactly, see
    /// [`HostCapabilities::exact_half_conversion`].
    pub(crate) exact_half_conversion: bool,
    /// [`HostCapabilities::shared_rounding_mode`].
    shared_rounding_mode: bool,
    /// [`HostCapabilities::float32_denorm_flush`].
    float32_denorm_flush: bool,
    /// [`HostCapabilities::float32_denorm_preserve`].
    float32_denorm_preserve: bool,
    /// [`HostCapabilities::float32_signed_zero_inf_nan_preserve`].
    float32_signed_zero_inf_nan_preserve: bool,
    /// [`HostCapabilities::mixed_dot_product`].
    mixed_dot_product: bool,
    pub gather_bias_precision: u32,
    pub max_compute_shared_memory: u32,
    pub max_anisotropy: u32,
    pub storage_buffer_offset_alignment: u64,
    pub texel_buffer_offset_alignment: u64,
    /// Shader access to buffers and imported guest memory through device
    /// addresses.
    pub device_addresses: DeviceAddresses,
    /// Whether the guest memory import also takes vertex, index, uniform and
    /// indirect usage, which a host driver's memory pools need.
    pub guest_memory_bindings: bool,
    /// Extended 3D blit geometry and size-compatible depth/color copies (`VK_KHR_maintenance8`).
    pub(crate) maintenance8: bool,
    /// Per-heap device memory usage and budget queries (`VK_EXT_memory_budget`).
    pub(crate) memory_budget: bool,
    /// `VK_EXT_descriptor_buffer` sizes and limits when supported and enabled.
    pub(crate) descriptor_buffer: Option<DescriptorBufferProperties>,
}

impl Capabilities {
    /// The one-dimensional workgroup limits for draws starting at the mesh and task stages.
    pub fn mesh_draw_limits(&self) -> [u32; 2] {
        self.mesh_shaders.map_or([0; 2], |mesh| {
            [mesh.limits.mesh_workgroups, mesh.task_draw_groups]
        })
    }

    /// The shader stages the translator emits guest programs for on this device.
    fn translated_stages(&self) -> vk::ShaderStageFlags {
        let mut stages = vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::TESSELLATION_CONTROL
            | vk::ShaderStageFlags::TESSELLATION_EVALUATION
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::COMPUTE;
        if self.geometry_shaders {
            stages |= vk::ShaderStageFlags::GEOMETRY;
        }
        if self.mesh_shaders.is_some() {
            stages |= vk::ShaderStageFlags::TASK_EXT | vk::ShaderStageFlags::MESH_EXT;
        }
        stages
    }
    /// The host values the shader translator queries.
    pub fn shader_host(&self) -> HostCapabilities {
        HostCapabilities {
            gather_bias_precision: self.gather_bias_precision,
            reduced_precision: false,
            front_facing_bug: self.quirks.intel_windows,
            vector_indexing_bug: self.quirks.qualcomm_proprietary,
            storage_buffer_offset_alignment: self.storage_buffer_offset_alignment as u32,
            subgroup_size: self.subgroups.size,
            compute_warp_subgroups: self.subgroups.compute_warp_subgroups,
            exact_half_conversion: self.exact_half_conversion,
            shared_rounding_mode: self.shared_rounding_mode,
            float32_denorm_flush: self.float32_denorm_flush,
            float32_denorm_preserve: self.float32_denorm_preserve,
            float32_signed_zero_inf_nan_preserve: self.float32_signed_zero_inf_nan_preserve,
            subgroup_uniform_address: self.subgroups.size > 0
                && self.subgroups.operations.contains(
                    vk::SubgroupFeatureFlags::BASIC
                        | vk::SubgroupFeatureFlags::VOTE
                        | vk::SubgroupFeatureFlags::BALLOT,
                )
                && self.subgroups.stages.contains(self.translated_stages()),
            // A cluster of `WARP_SIZE` invocations must fit in the subgroup.
            subgroup_clustered: self.subgroups.size >= jinnxd_shader::WARP_SIZE
                && self
                    .subgroups
                    .operations
                    .contains(vk::SubgroupFeatureFlags::CLUSTERED)
                && self.subgroups.stages.contains(self.translated_stages()),
            mixed_dot_product: self.mixed_dot_product,
            max_compute_shared_memory: self.max_compute_shared_memory,
            bgra_formats: true,
            fragment_shader_interlock: self.fragment_shader_interlock,
            fragment_shader_ordering_intel: false,
            geometry_shaders: self.geometry_shaders,
            geometry_shader_passthrough: self.geometry_shader_passthrough,
            image_load_formatted: self.image_load_formatted,
            layer_vertex_tessellation: self.layer_vertex_tessellation,
            non_constant_texture_offset: false,
            scaled_vertex_formats: self.scaled_vertex_formats,
            separate_samplers: true,
            shader_ballot: false,
            quad_control: self.quad_control,
            quad_divergent_implicit_lod: self.quad_divergent_implicit_lod,
            nan_coordinates: self.nan_coordinates,
            unorm_output_rounding: self.unorm_output_rounding,
            dont_inline_address_translations: self.dont_inline_address_translations,
            linear_compute_lanes: self.linear_compute_lanes,
            ballots_include_inactive_lanes: self.ballots_include_inactive_lanes,
            words_from_stage_blocks: self.words_from_stage_blocks,
            shader_float64: self.shader_float64,
            shader_non_uniform_indexing: self.shader_non_uniform_indexing,
            snorm_buffer_texture_formats: true,
            texture_gather_offsets: self.texture_gather_offsets,
            texture_gather_offset_range: self.texture_gather_offset_range,
            texture_shadow_lod: false,
            transform_feedback: self.transform_feedback,
            viewport_index_vertex_tessellation: self.viewport_index_vertex_tessellation,
            viewport_mask: self.viewport_mask,
            depth_clip_control: self.depth_clip_control,
            vertex_store_and_atomics: self.vertex_store_and_atomics,
            device_addresses: self.device_addresses.supported(),
            mesh: self.mesh_shaders.map(|mesh| mesh.limits),
            fragment_shading_rate: self.shading_rate_tile.is_some(),
        }
    }

    /// Shader host capabilities for the host driver, where pool buffers live in
    /// device-addressable memory even without guest-memory imports.
    pub fn host_driver_shader_host(&self, device_addresses: bool) -> HostCapabilities {
        HostCapabilities {
            device_addresses,
            ..self.shader_host()
        }
    }
}

/// The task and mesh shader limits of a device that has them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeshShaders {
    /// The limits a task or mesh program is translated against.
    pub limits: MeshLimits,
    /// The workgroup limit when the first shader invoked by the draw is a task shader.
    task_draw_groups: u32,
    /// The workgroup memory a task shader may declare.
    pub task_shared_bytes: u32,
    /// The workgroup memory and payload a task shader may declare together.
    pub task_payload_and_shared_bytes: u32,
}

impl MeshShaders {
    fn new(properties: &probe::MeshShaderProperties) -> Self {
        Self {
            limits: MeshLimits {
                output_vertices: properties.max_mesh_output_vertices,
                output_primitives: properties.max_mesh_output_primitives,
                task_payload_bytes: properties
                    .max_task_payload_size
                    .min(properties.max_task_payload_and_shared_memory_size),
                mesh_shared_bytes: properties.max_mesh_shared_memory_size,
                mesh_payload_and_shared_bytes: properties.max_mesh_payload_and_shared_memory_size,
                mesh_workgroups: properties
                    .max_mesh_work_group_count_x
                    .min(properties.max_mesh_work_group_total_count),
                output_memory_bytes: properties.max_mesh_output_memory_size,
                vertex_granularity: properties.mesh_output_per_vertex_granularity,
                primitive_granularity: properties.mesh_output_per_primitive_granularity,
                output_components: properties.max_mesh_output_components,
            },
            task_draw_groups: properties
                .max_task_work_group_count_x
                .min(properties.max_task_work_group_total_count),
            task_shared_bytes: properties.max_task_shared_memory_size,
            task_payload_and_shared_bytes: properties.max_task_payload_and_shared_memory_size,
        }
    }
}

/// How closely GPU emulation reproduces the console's output where doing so
/// costs host GPU time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuAccuracy {
    /// Reproduce the console's output.
    #[default]
    Accurate,
    /// Accept host rounding of UNORM color outputs, which differs from the
    /// console's by one level for some values.
    Fast,
}

/// Which shading rates the host driver renders with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShadingRate {
    /// The rates the game selects, through a rate attachment where the device
    /// has one.
    #[default]
    Game,
    /// One fragment shader invocation per pixel everywhere: the device's rate
    /// attachment stays unused, as on a device without one.
    Full,
}

/// The user's choices for device selection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceSettings {
    /// The identifier of the device to prefer, where it is compatible.
    pub preferred_gpu: Option<String>,
    pub gpu_accuracy: GpuAccuracy,
    pub shading_rate: ShadingRate,
}

/// Descriptive device information for logs and the user interface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareInfo {
    pub vendor: String,
    pub model: String,
    pub driver: String,
    pub driver_version: String,
}

/// An accepted device: its capabilities and the creation parameters.
#[derive(Debug)]
pub(crate) struct Selection {
    pub capabilities: Capabilities,
    pub hardware: HardwareInfo,
    pub enabled: Features,
    pub extensions: Vec<&'static CStr>,
    /// The cooperative matrices the device enables, when it offers them.
    pub cooperative_matrices: Option<CooperativeMatrices>,
    /// The form of swapchain maintenance a presentation device enables, when
    /// it offers one.
    pub swapchain_maintenance: Option<SwapchainMaintenance>,
    pub family: u32,
    /// A compute-only queue family for the work of the guest's side channels,
    /// when the device has one and supports the timeline semaphores that order
    /// it with the graphics queue.
    pub compute_family: Option<u32>,
    /// Dedicated `(family, queue_index)` for `vkQueuePresentKHR` so blocking WSI
    /// presentation does not hold the graphics queue submission lock.
    pub present_queue: Option<(u32, u32)>,
}

/// Camel-case Vulkan member name for diagnostics.
fn vulkan_name(field: &str) -> String {
    let mut name = String::with_capacity(field.len());
    let mut upper = false;
    for c in field.chars() {
        if c == '_' {
            upper = true;
        } else if upper {
            name.extend(c.to_uppercase());
            upper = false;
        } else {
            name.push(c);
        }
    }
    name
}

const COMPRESSED_FEATURES: vk::FormatFeatureFlags = vk::FormatFeatureFlags::from_raw(
    vk::FormatFeatureFlags::SAMPLED_IMAGE.as_raw()
        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR.as_raw()
        | vk::FormatFeatureFlags::BLIT_SRC.as_raw()
        | vk::FormatFeatureFlags::TRANSFER_SRC.as_raw()
        | vk::FormatFeatureFlags::TRANSFER_DST.as_raw(),
);

/// The NaN sample coordinates the device reads as zero, as the console does:
/// measured on RADV and on ANV with Arc, taken from the console for NVIDIA
/// drivers, and unknown elsewhere.
fn nan_coordinates(probe: &Probe, quirks: &Quirks) -> NanCoordinates {
    match probe.driver.as_ref().map(|(driver, _)| *driver) {
        Some(vk::DriverId::MESA_RADV) => NanCoordinates::ExceptCube,
        Some(vk::DriverId::INTEL_OPEN_SOURCE_MESA) if quirks.intel_arc => NanCoordinates::Zero,
        Some(vk::DriverId::NVIDIA_PROPRIETARY | vk::DriverId::MESA_NVK) => NanCoordinates::Zero,
        _ => NanCoordinates::Unknown,
    }
}

/// Whether the address translations are declared `DontInline`: NVIDIA's proprietary shader
/// compiler (driver 610.88) fails with an access violation on modules where a read or write
/// translation is inlined, with or without the subgroup-uniform path, and compiles them where
/// the translations are declared `DontInline`.
fn dont_inline_address_translations(probe: &Probe) -> bool {
    matches!(
        probe.driver.as_ref().map(|(driver, _)| *driver),
        Some(vk::DriverId::NVIDIA_PROPRIETARY)
    )
}

/// [`HostCapabilities::words_from_stage_blocks`]: on RADV. Its shader compiler can load up to 28
/// bytes past the last push constant a stage reads: `load_push_constant` rounds a load up to a
/// power of two after a cache line check that takes the load's size in words for bytes (Mesa
/// 26.3.2 and Mesa main on 2026-12-26). The bytes after the pushed ones can be an unmapped page,
/// which loses the device. Of the pushed block's other members a stage, or two stages the driver
/// merges, reads at most eight 32-bit words. RADV passes that many in registers and loads none of
/// them where the registers beside the descriptor sets hold them, as they do for the four sets of
/// the block form, and where merged stages are linked, as the stages of a program are.
fn words_from_stage_blocks(probe: &Probe) -> bool {
    matches!(
        probe.driver.as_ref().map(|(driver, _)| *driver),
        Some(vk::DriverId::MESA_RADV)
    )
}

/// The device extension of [`HostCapabilities::linear_compute_lanes`].
const COMPUTE_SHADER_DERIVATIVES: &CStr = c"VK_KHR_compute_shader_derivatives";

/// Whether the driver is ANV and has the linear derivative groups of
/// [`HostCapabilities::linear_compute_lanes`].
fn linear_compute_lanes(probe: &Probe) -> bool {
    matches!(
        probe.driver.as_ref().map(|(driver, _)| *driver),
        Some(vk::DriverId::INTEL_OPEN_SOURCE_MESA)
    ) && probe
        .extensions
        .iter()
        .any(|extension| extension.as_c_str() == COMPUTE_SHADER_DERIVATIVES)
        && probe.features.compute_derivative_group_linear
}

/// Whether [`HostCapabilities::ballots_include_inactive_lanes`] applies to the driver:
/// ANV's compiler for Xe2 and Xe3 evaluates a condition that all active lanes share without the
/// lane mask and takes the result as the ballot. Every ANV device counts as one, because the
/// changed conditions give the same results where ballots are right.
fn ballots_include_inactive_lanes(probe: &Probe) -> bool {
    matches!(
        probe.driver.as_ref().map(|(driver, _)| *driver),
        Some(vk::DriverId::INTEL_OPEN_SOURCE_MESA)
    )
}

/// Whether UNORM color outputs need the console's rounding: RADV and ANV round
/// to nearest and differ from the console by one level for some values; NVIDIA
/// drivers are taken to round as the console, whose render output is NVIDIA's;
/// other drivers are unmeasured.
fn unorm_output_rounding(probe: &Probe, accuracy: GpuAccuracy) -> bool {
    let console_rounding = matches!(
        probe.driver.as_ref().map(|(driver, _)| *driver),
        Some(vk::DriverId::NVIDIA_PROPRIETARY | vk::DriverId::MESA_NVK)
    );
    accuracy == GpuAccuracy::Accurate && !console_rounding
}

/// The device extension of the mixed-precision dot product of
/// [`HostCapabilities::mixed_dot_product`].
const MIXED_FLOAT_DOT_PRODUCT: &CStr = c"VK_VALVE_shader_mixed_float_dot_product";

/// Whether the device has the dot product of half-precision pairs with a
/// single-precision accumulator of
/// [`HostCapabilities::mixed_dot_product`], on a driver whose arithmetic for
/// it was checked. The extension leaves the precision of the instruction's
/// steps to the implementation, which may round a product or the pair's sum
/// below single precision; RADV computes both products exactly and adds in
/// single precision, other drivers are not checked.
fn mixed_float_dot_product(probe: &Probe) -> bool {
    probe
        .driver
        .as_ref()
        .is_some_and(|(driver, _)| *driver == vk::DriverId::MESA_RADV)
        && probe
            .extensions
            .iter()
            .any(|e| e.as_c_str() == MIXED_FLOAT_DOT_PRODUCT)
        && probe
            .features
            .shader_mixed_float_dot_product_float16_acc_float32
}

/// Whether the driver is one sparse residency is enabled on. Three of its
/// steps rely on driver behaviour outside the Vulkan contract: zeros a buffer
/// writes into tile memory read as zero through the image, binding or
/// unbinding a tile that submissions in flight may sample gives them zero, and
/// a bind of n blocks takes n block sizes of memory in row order. They were
/// checked on RADV and on ANV over the xe kernel driver. ANV over i915, which
/// binds through TR-TT tables, is enabled without that check; other drivers
/// are unchecked and keep dense images.
fn sparse_residency_driver(probe: &Probe) -> bool {
    probe.driver.as_ref().is_some_and(|(driver, _)| {
        matches!(
            *driver,
            vk::DriverId::MESA_RADV | vk::DriverId::INTEL_OPEN_SOURCE_MESA
        )
    })
}

/// Selects a dedicated `(family, queue_index)` for `vkQueuePresentKHR` that does not share a
/// native `VkQueue` handle with the graphics queue or the side-channel compute queue.
fn present_queue(
    probe: &Probe,
    graphics_family: u32,
    compute_family: Option<u32>,
) -> Option<(u32, u32)> {
    if probe.queue_families[graphics_family as usize].count >= 2 {
        return Some((graphics_family, 1));
    }
    if let Some(cf) = compute_family {
        let f = &probe.queue_families[cf as usize];
        if f.present && f.count >= 2 {
            return Some((cf, 1));
        }
    }
    probe
        .queue_families
        .iter()
        .enumerate()
        .find_map(|(index, f)| {
            let index = u32::try_from(index).ok()?;
            (index != graphics_family && Some(index) != compute_family && f.present && f.count > 0)
                .then_some((index, 0))
        })
}

/// The first compute-only queue family, when timeline semaphores can order
/// its submissions with the graphics queue's and the driver's setting runs
/// side channels on it. Without one the device keeps a single queue with
/// exclusive images.
fn compute_family(probe: &Probe, setting: crate::channel_queues::QueueSetting) -> Option<u32> {
    let driver = probe.driver.as_ref().map(|(driver, _)| *driver);
    if !probe.features.timeline_semaphore
        || !crate::channel_queues::use_compute_queue(driver, setting)
    {
        return None;
    }
    let family = probe.queue_families.iter().position(|family| {
        family.count > 0
            && family.flags.contains(vk::QueueFlags::COMPUTE)
            && !family.flags.contains(vk::QueueFlags::GRAPHICS)
    })?;
    Some(u32::try_from(family).expect("Vulkan counts queue families in u32"))
}

/// Whether every compute workgroup the guest can launch may be created with
/// full subgroups of 32 invocations, the guest warp's width.
fn compute_warp_subgroups(probe: &Probe) -> bool {
    use jinnxd_shader::WARP_SIZE;
    let control = &probe.properties.subgroup_size_control;
    probe.features.subgroup_size_control
        && probe.features.compute_full_subgroups
        && control
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        && (control.min_subgroup_size..=control.max_subgroup_size).contains(&WARP_SIZE)
        && u64::from(control.max_compute_workgroup_subgroups) * u64::from(WARP_SIZE)
            >= u64::from(probe.limits.max_compute_work_group_invocations)
}

/// The stages that can be created with the device's reported subgroup size
/// required. A compute, task or mesh stage qualifies only when its largest
/// workgroup fits in `maxComputeWorkgroupSubgroups` subgroups of that size.
fn required_size_stages(probe: &Probe) -> vk::ShaderStageFlags {
    let control = &probe.properties.subgroup_size_control;
    let size = probe.properties.subgroup_size;
    if !probe.features.subgroup_size_control
        || !(control.min_subgroup_size..=control.max_subgroup_size).contains(&size)
    {
        return vk::ShaderStageFlags::empty();
    }
    let mesh = &probe.properties.mesh_shader;
    let workgroup_invocations = [
        (
            vk::ShaderStageFlags::COMPUTE,
            probe.limits.max_compute_work_group_invocations,
        ),
        (
            vk::ShaderStageFlags::TASK_EXT,
            mesh.max_task_work_group_invocations,
        ),
        (
            vk::ShaderStageFlags::MESH_EXT,
            mesh.max_mesh_work_group_invocations,
        ),
    ];
    let largest_workgroup = u64::from(control.max_compute_workgroup_subgroups) * u64::from(size);
    workgroup_invocations
        .into_iter()
        .filter(|&(_, invocations)| u64::from(invocations) > largest_workgroup)
        .fold(
            control.required_subgroup_size_stages,
            |stages, (stage, _)| stages & !stage,
        )
}

/// The subgroups guest stages may run with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubgroupSupport {
    /// The subgroup size the device reports.
    pub size: u32,
    pub stages: vk::ShaderStageFlags,
    pub operations: vk::SubgroupFeatureFlags,
    /// Compute stages can be created with full 32-invocation subgroups.
    pub(crate) compute_warp_subgroups: bool,
    /// Stages that can be created with `size` required.
    pub(crate) required_size_stages: vk::ShaderStageFlags,
}
impl SubgroupSupport {
    /// The subgroup size a guest stage translated for `requirement` is
    /// created with, or `None` when the driver chooses it. A warp-width stage
    /// is a compute stage the device creates with full warp-sized subgroups;
    /// any other stage is translated for `size` and requires it where the
    /// device allows that for the stage.
    pub(crate) fn required_size(
        &self,
        stage: vk::ShaderStageFlags,
        requirement: &jinnxd_shader::spirv::SubgroupRequirements,
    ) -> Option<RequiredSubgroupSize> {
        if requirement.warp_width {
            return Some(RequiredSubgroupSize {
                size: requirement.size,
                full_subgroups: true,
            });
        }
        (requirement.size == self.size && self.required_size_stages.contains(stage)).then_some(
            RequiredSubgroupSize {
                size: requirement.size,
                full_subgroups: false,
            },
        )
    }
}

/// The subgroup size a stage is created with instead of the size the driver
/// chooses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RequiredSubgroupSize {
    pub size: u32,
    /// Every subgroup is created full; the local size's first dimension is a
    /// multiple of `size`.
    pub(crate) full_subgroups: bool,
}

/// Accepts or rejects a device. A rejection lists every missing requirement.
///
/// `surface_forms` selects a device that presents: it lists the forms of
/// swapchain maintenance whose surface extension the instance enabled. `None`
/// selects a device that does not present.
pub(crate) fn select(
    probe: &Probe,
    platform: Platform,
    surface_forms: Option<&[SwapchainMaintenance]>,
    channel_queues: crate::channel_queues::QueueSetting,
    settings: &DeviceSettings,
) -> Result<Selection, Vec<String>> {
    let presentation = surface_forms.is_some();
    let has = |name: &CStr| probe.extensions.iter().any(|e| e.as_c_str() == name);
    let mut missing = probe.errors.clone();
    if probe.api_version < vk::API_VERSION_1_3 {
        missing.push("Vulkan 1.3".to_owned());
    }
    let mut required: Vec<&CStr> = REQUIRED_EXTENSIONS.to_vec();
    if presentation {
        required.push(PRESENTATION_EXTENSION);
    }
    for extension in &required {
        if !has(extension) {
            missing.push(extension.to_string_lossy().into_owned());
        }
    }
    let swapchain_maintenance = surface_forms
        .and_then(|forms| SwapchainMaintenance::choose(has, forms))
        .filter(|_| probe.features.swapchain_maintenance1);
    let mut features = REQUIRED_FEATURES.to_vec();
    if crate::fault_hooks::timeline_semaphore() {
        features.push("timeline_semaphore");
    }
    for (name, supported) in probe.features.iter() {
        let provided = Features::provided(name, has);
        if features.contains(&name) && provided && !supported {
            missing.push(format!("{} feature", vulkan_name(name)));
        }
    }
    let family = probe.queue_families.iter().position(|f| {
        f.count > 0
            && f.flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            && (f.present || !presentation)
    });
    if family.is_none() {
        missing.push(if presentation {
            "graphics/compute/present queue".to_owned()
        } else {
            "graphics/compute queue".to_owned()
        });
    }
    if !missing.is_empty() {
        return Err(missing);
    }
    let family = family.unwrap();
    let s = &probe.features;
    let p = &probe.properties;
    let limits = &probe.limits;
    let vendor = Vendor::from_id(probe.vendor_id);
    let sparse_queue = probe.queue_families[family]
        .flags
        .contains(vk::QueueFlags::SPARSE_BINDING);
    let compute_family = compute_family(probe, channel_queues);
    let present_queue = if presentation && !crate::fault_hooks::single_queue() {
        present_queue(probe, family as u32, compute_family)
    } else {
        None
    };

    let quad_control = has(c"VK_KHR_shader_quad_control")
        && has(c"VK_KHR_shader_maximal_reconvergence")
        && s.shader_quad_control
        && s.shader_maximal_reconvergence;
    let bresenham_lines = has(c"VK_EXT_line_rasterization") && s.bresenham_lines;
    let sample_locations = has(c"VK_EXT_sample_locations");
    let depth_clip_enable = has(c"VK_EXT_depth_clip_enable") && s.depth_clip_enable;
    // An attachment is declared a feedback loop in the general layout, which every image keeps.
    let unified_image_layouts = has(c"VK_KHR_unified_image_layouts")
        && s.unified_image_layouts
        && has(c"VK_EXT_attachment_feedback_loop_layout")
        && s.attachment_feedback_loop_layout;
    let custom_border_color = has(c"VK_EXT_custom_border_color")
        && s.custom_border_colors
        && s.custom_border_color_without_format;
    let depth_bias_control = has(c"VK_EXT_depth_bias_control")
        && s.depth_bias_control
        && s.least_representable_value_force_unorm_representation;
    let transform_feedback = has(c"VK_EXT_transform_feedback") && s.transform_feedback;
    let compute_warp_subgroups = compute_warp_subgroups(probe);
    let device_addresses = DeviceAddresses::new(probe, s);
    let controls = &p.float_controls;
    // The exact half conversions declare round-to-nearest-even and denormal
    // preservation for 16- and 64-bit floats. Under
    // SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY the 16- and 64-bit modes
    // must match, which declaring both satisfies. Under NONE every width must
    // match: the rounding mode is then declared for 32-bit floats too, while
    // the 32-bit denormal mode follows the stage's instructions, so denormal
    // independence NONE leaves the conversions unavailable.
    let independent = |independence| independence != vk::ShaderFloatControlsIndependence::NONE;
    let no_rounding_mode_independence = !independent(controls.rounding_mode_independence);
    let exact_half_conversion = s.shader_float16
        && independent(controls.denorm_behavior_independence)
        && (!no_rounding_mode_independence || controls.rounding_mode_rte_float32)
        && controls.rounding_mode_rte_float16
        && controls.denorm_preserve_float16
        && controls.rounding_mode_rte_float64
        && controls.denorm_preserve_float64;
    let float32_denorm_flush =
        controls.denorm_flush_to_zero_float32 && independent(controls.denorm_behavior_independence);
    let float32_denorm_preserve =
        controls.denorm_preserve_float32 && independent(controls.denorm_behavior_independence);
    let float32_signed_zero_inf_nan_preserve = controls.signed_zero_inf_nan_preserve_float32;
    // The dot product's sums are rounded to half precision by conversion,
    // so it needs the exact half conversions, under which translation
    // declares its 16-bit type.
    let mixed_dot_product = exact_half_conversion && mixed_float_dot_product(probe);

    let name = probe.name.as_str();
    let quirks = Quirks {
        amd_gcn: vendor == Vendor::Amd && vendor::amd_gcn(name),
        amd_rdna3: vendor == Vendor::Amd
            && (vendor::amd_rdna3(name) || matches!(probe.device_id, 0x15BF | 0x15C8)),
        amd_windows: vendor == Vendor::Amd && platform.windows,
        intel_arc: vendor == Vendor::Intel
            && name
                .get(..16)
                .is_some_and(|p| p.eq_ignore_ascii_case("Intel(R) Arc(TM)")),
        intel_windows: vendor == Vendor::Intel && platform.windows,
        intel_linux: vendor == Vendor::Intel && !platform.windows,
        nvidia_pre_turing: vendor == Vendor::Nvidia
            && match vendor::nvidia_model(name) {
                Some(model) => model < 2000,
                None => name.contains("TITAN") && !name.contains("RTX"),
            },
        qualcomm_proprietary: probe
            .driver
            .as_ref()
            .is_some_and(|d| d.0 == vk::DriverId::QUALCOMM_PROPRIETARY),
    };
    let shared = probe
        .heaps
        .iter()
        .all(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
    let portability = has(c"VK_KHR_portability_subset");
    let formats = &probe.formats;
    let compressed = |list: &[Format]| formats.optimal(COMPRESSED_FEATURES, list);
    use Format::*;
    let capabilities = Capabilities {
        vendor,
        quirks,
        memory: if shared {
            MemoryType::Unified
        } else if vendor == Vendor::Nvidia {
            MemoryType::DedicatedSlowStorage
        } else {
            MemoryType::Dedicated
        },
        device_memory: probe
            .heaps
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .sum(),
        advanced_blend: has(c"VK_EXT_blend_operation_advanced").then_some(p.advanced_blend),
        conditional_rendering: has(c"VK_EXT_conditional_rendering"),
        custom_border_color,
        image_view_min_lod: has(c"VK_EXT_image_view_min_lod") && s.min_lod,
        depth_bias_control,
        depth_bias_exact: depth_bias_control && s.depth_bias_exact,
        depth_clip_control: has(c"VK_EXT_depth_clip_control") && s.depth_clip_control,
        draw_indirect_count: s.draw_indirect_count,
        fill_mode_non_solid: s.fill_mode_non_solid,
        logic_op: s.logic_op,
        depth_clamp: s.depth_clamp,
        index_type_uint8: has(c"VK_EXT_index_type_uint8") && s.index_type_uint8,
        multi_viewport: s.multi_viewport,
        null_descriptors: s.null_descriptor,
        max_push_descriptors: has(c"VK_KHR_push_descriptor").then_some(p.max_push_descriptors),
        precise_occlusion_queries: s.occlusion_query_precise,
        primitives_generated_queries: has(c"VK_EXT_primitives_generated_query")
            && s.primitives_generated_query
            && s.primitives_generated_query_with_rasterizer_discard,
        primitive_restart_list: s.primitive_topology_list_restart,
        primitive_restart_patch_list: s.primitive_topology_patch_list_restart,
        transform_feedback,
        transform_feedback_queries: transform_feedback && p.transform_feedback_queries,
        vertex_attribute_divisor: has(c"VK_EXT_vertex_attribute_divisor")
            && p.vertex_divisor_revision >= 3
            && s.vertex_attribute_instance_rate_divisor,
        shading_rate_tile: p.shading_rate_tile.filter(|_| {
            settings.shading_rate == ShadingRate::Game
                && s.attachment_fragment_shading_rate
                && probe.formats.optimal(
                    vk::FormatFeatureFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR
                        | vk::FormatFeatureFlags::TRANSFER_DST,
                    &[crate::Format::R8Uint],
                )
        }),
        attachment_feedback_loop: has(c"VK_EXT_attachment_feedback_loop_layout")
            && s.attachment_feedback_loop_layout,
        dynamic_attachment_feedback_loop: has(c"VK_EXT_attachment_feedback_loop_dynamic_state")
            && s.attachment_feedback_loop_dynamic_state,
        mesh_shaders: (has(c"VK_EXT_mesh_shader") && s.task_shader && s.mesh_shader)
            .then(|| MeshShaders::new(&p.mesh_shader)),
        portability: Portability {
            triangle_fans: !portability || s.triangle_fans,
            point_polygons: !portability || s.point_polygons,
            image_view_2d_on_3d: !portability || s.image_view2_d_on3_d_image,
            sampler_lod_bias: !portability || s.sampler_mip_lod_bias,
        },
        vertex_buffer_alignment: if portability {
            p.min_vertex_input_binding_stride_alignment
        } else {
            1
        },
        sample_counts: limits.framebuffer_color_sample_counts
            & limits.framebuffer_depth_sample_counts
            & limits.framebuffer_stencil_sample_counts,
        sub_texel_precision_bits: limits.sub_texel_precision_bits,
        min_resource_alignment: limits
            .min_storage_buffer_offset_alignment
            .max(limits.min_uniform_buffer_offset_alignment)
            .max(limits.min_texel_buffer_offset_alignment),
        depth_clip_enable,
        bresenham_lines,
        sample_locations: sample_locations.then_some(p.sample_location_sample_counts),
        astc: s.texture_compression_astc_ldr
            && compressed(&[
                Astc4x4Unorm,
                Astc5x4Unorm,
                Astc5x5Unorm,
                Astc6x5Unorm,
                Astc6x6Unorm,
                Astc8x5Unorm,
                Astc8x6Unorm,
                Astc8x8Unorm,
                Astc10x5Unorm,
                Astc10x6Unorm,
                Astc10x8Unorm,
                Astc10x10Unorm,
                Astc12x10Unorm,
                Astc12x12Unorm,
                Astc4x4Srgb,
                Astc5x4Srgb,
                Astc5x5Srgb,
                Astc6x5Srgb,
                Astc6x6Srgb,
                Astc8x5Srgb,
                Astc8x6Srgb,
                Astc8x8Srgb,
                Astc10x5Srgb,
                Astc10x6Srgb,
                Astc10x8Srgb,
                Astc10x10Srgb,
                Astc12x10Srgb,
                Astc12x12Srgb,
            ]),
        bc123: compressed(&[
            Bc1RgbaSrgb,
            Bc1RgbaUnorm,
            Bc2Srgb,
            Bc2Unorm,
            Bc3Srgb,
            Bc3Unorm,
        ]),
        bc45: compressed(&[Bc4Snorm, Bc4Unorm, Bc5Snorm, Bc5Unorm]),
        bc67: compressed(&[Bc6HSfloat, Bc6HUfloat, Bc7Srgb, Bc7Unorm]),
        etc2: compressed(&[
            Etc2RgbaSrgb,
            Etc2RgbaUnorm,
            Etc2RgbPtaSrgb,
            Etc2RgbPtaUnorm,
            Etc2RgbSrgb,
            Etc2RgbUnorm,
        ]),
        five_bit_formats: compressed(&[
            R5G6B5Unorm,
            R5G5B5A1Unorm,
            R5G5B5X1Unorm,
            B5G6R5Unorm,
            B5G5R5A1Unorm,
            A1B5G5R5Unorm,
        ]),
        r4g4b4a4: compressed(&[R4G4B4A4Unorm]),
        scaled_vertex_formats: formats.scaled_vertex_formats(),
        // Sparse buffers are created aliased. Each bind signals the main
        // queue's timeline semaphore, which later submissions wait for.
        sparse_buffer: s.sparse_binding
            && s.sparse_residency_aliased
            && s.timeline_semaphore
            && sparse_queue,
        address_segments: s.sparse_binding
            && s.sparse_residency_aliased
            && s.sparse_residency_buffer
            && s.buffer_device_address
            && s.timeline_semaphore
            && probe.sparse.residency_non_resident_strict != 0
            && sparse_queue,
        sparse_resident_images: s.sparse_binding
            && s.sparse_residency_image2_d
            && s.timeline_semaphore
            && probe.sparse.residency_non_resident_strict != 0
            && probe.sparse.residency_standard2_d_block_shape != 0
            && sparse_queue
            && sparse_residency_driver(probe),
        cubemap_view: !quirks.amd_gcn,
        fragment_shader_interlock: has(c"VK_EXT_fragment_shader_interlock")
            && s.fragment_shader_pixel_interlock,
        geometry_shaders: s.geometry_shader,
        geometry_shader_passthrough: has(c"VK_NV_geometry_shader_passthrough"),
        tessellation_shaders: s.tessellation_shader,
        image_load_formatted: s.shader_storage_image_read_without_format,
        layer_vertex_tessellation: s.shader_output_layer,
        viewport_index_vertex_tessellation: s.shader_output_viewport_index,
        viewport_mask: has(c"VK_NV_viewport_array2"),
        quad_control,
        quad_divergent_implicit_lod: p.quad_divergent_implicit_lod,
        nan_coordinates: nan_coordinates(probe, &quirks),
        unorm_output_rounding: unorm_output_rounding(probe, settings.gpu_accuracy),
        dont_inline_address_translations: dont_inline_address_translations(probe),
        linear_compute_lanes: linear_compute_lanes(probe),
        ballots_include_inactive_lanes: ballots_include_inactive_lanes(probe),
        words_from_stage_blocks: words_from_stage_blocks(probe),
        shader_float64: s.shader_float64,
        shader_int8: has(c"VK_KHR_shader_float16_int8") && s.shader_int8,
        shader_non_uniform_indexing: s.shader_sampled_image_array_non_uniform_indexing
            && s.shader_storage_image_array_non_uniform_indexing,
        shader_stencil_export: has(c"VK_EXT_shader_stencil_export"),
        storage_image_multisample: s.shader_storage_image_multisample,
        texture_gather_offsets: s.shader_image_gather_extended,
        texture_gather_offset_range: [
            limits.min_texel_gather_offset,
            limits.max_texel_gather_offset.min(i32::MAX as u32) as i32,
        ],
        vertex_store_and_atomics: s.vertex_pipeline_stores_and_atomics,
        subgroups: SubgroupSupport {
            size: p.subgroup_size,
            stages: p.subgroup_stages,
            operations: p.subgroup_operations,
            compute_warp_subgroups,
            required_size_stages: required_size_stages(probe),
        },
        exact_half_conversion,
        shared_rounding_mode: exact_half_conversion && no_rounding_mode_independence,
        float32_denorm_flush,
        float32_denorm_preserve,
        float32_signed_zero_inf_nan_preserve,
        mixed_dot_product,
        gather_bias_precision: gather_bias_precision(
            vendor,
            platform,
            limits.sub_texel_precision_bits,
        ),
        max_compute_shared_memory: limits.max_compute_shared_memory_size,
        max_anisotropy: limits.max_sampler_anisotropy as u32,
        storage_buffer_offset_alignment: limits.min_storage_buffer_offset_alignment,
        texel_buffer_offset_alignment: limits.min_texel_buffer_offset_alignment,
        device_addresses,
        guest_memory_bindings: match device_addresses {
            DeviceAddresses::Supported {
                import: crate::GuestMemoryImport::DmaBuf,
            } => probe.properties.guest_memory_imports.dma_buf_bindings,
            DeviceAddresses::Supported {
                import: crate::GuestMemoryImport::HostPointer { .. },
            } => probe.properties.guest_memory_imports.host_pointer_bindings,
            DeviceAddresses::Missing(_) => false,
        },
        maintenance8: s.maintenance8,
        memory_budget: has(c"VK_EXT_memory_budget"),
        descriptor_buffer: (has(c"VK_EXT_descriptor_buffer")
            && s.descriptor_buffer
            && s.buffer_device_address
            && s.shader_int64
            && s.null_descriptor
            && p.descriptor_buffer.admits_recorder())
        .then_some(p.descriptor_buffer),
    };
    let c = &capabilities;
    // Translations use neither; mods' modules can. Enabling them makes their use valid; RADV and
    // ANV compile a module that does not use them the same either way.
    let cooperative_matrices = (has(ash::khr::cooperative_matrix::NAME)
        && s.cooperative_matrix
        && !probe.cooperative_matrices.configurations.is_empty())
    .then(|| probe.cooperative_matrices.clone());

    let enabled = Features {
        robust_buffer_access: vendor == Vendor::Nvidia,
        depth_bias_clamp: s.depth_bias_clamp,
        depth_clamp: s.depth_clamp,
        depth_bounds: s.depth_bounds,
        dual_src_blend: s.dual_src_blend,
        // Guest point and line polygon modes.
        fill_mode_non_solid: s.fill_mode_non_solid,
        fragment_stores_and_atomics: s.fragment_stores_and_atomics,
        geometry_shader: s.geometry_shader,
        image_cube_array: s.image_cube_array,
        independent_blend: s.independent_blend,
        logic_op: s.logic_op,
        occlusion_query_precise: s.occlusion_query_precise,
        multi_viewport: s.multi_viewport,
        // No query records pipeline statistics.
        pipeline_statistics_query: false,
        sampler_anisotropy: s.sampler_anisotropy,
        shader_clip_distance: s.shader_clip_distance,
        shader_float64: s.shader_float64,
        shader_image_gather_extended: s.shader_image_gather_extended,
        shader_tessellation_and_geometry_point_size: s.shader_tessellation_and_geometry_point_size,
        shader_storage_image_multisample: s.shader_storage_image_multisample,
        shader_storage_image_read_without_format: s.shader_storage_image_read_without_format,
        shader_storage_image_write_without_format: s.shader_storage_image_write_without_format,
        tessellation_shader: s.tessellation_shader,
        vertex_pipeline_stores_and_atomics: s.vertex_pipeline_stores_and_atomics,
        sample_rate_shading: s.sample_rate_shading,
        texture_compression_astc_ldr: c.astc,
        sparse_binding: c.sparse_buffer || c.sparse_resident_images,
        sparse_residency_aliased: c.sparse_buffer,
        sparse_residency_buffer: c.address_segments,
        sparse_residency_image2_d: c.sparse_resident_images,
        shader_draw_parameters: s.shader_draw_parameters,
        descriptor_indexing: s.descriptor_indexing,
        draw_indirect_count: s.draw_indirect_count,
        uniform_buffer_standard_layout: s.uniform_buffer_standard_layout,
        uniform_and_storage_buffer8_bit_access: s.uniform_and_storage_buffer8_bit_access,
        storage_buffer8_bit_access: s.storage_buffer8_bit_access,
        shader_sampled_image_array_non_uniform_indexing: s
            .shader_sampled_image_array_non_uniform_indexing,
        shader_storage_image_array_non_uniform_indexing: s
            .shader_storage_image_array_non_uniform_indexing,
        shader_uniform_texel_buffer_array_non_uniform_indexing: s
            .shader_uniform_texel_buffer_array_non_uniform_indexing,
        shader_storage_texel_buffer_array_non_uniform_indexing: s
            .shader_storage_texel_buffer_array_non_uniform_indexing,
        shader_output_layer: c.layer_vertex_tessellation,
        shader_output_viewport_index: c.viewport_index_vertex_tessellation,
        shader_int8: c.shader_int8,
        shader_float16: c.exact_half_conversion,
        // Sparse binds, the compute queue and the host driver's submissions signal timelines.
        timeline_semaphore: s.timeline_semaphore,
        dynamic_rendering: true,
        shader_object: true,
        subgroup_size_control: c.subgroups.compute_warp_subgroups
            || !c.subgroups.required_size_stages.is_empty(),
        compute_full_subgroups: c.subgroups.compute_warp_subgroups,
        maintenance4: s.maintenance4,
        synchronization2: s.synchronization2,
        // Shader objects need none of these; they are enabled when present.
        extended_dynamic_state: s.extended_dynamic_state,
        extended_dynamic_state2: s.extended_dynamic_state2,
        extended_dynamic_state2_logic_op: s.extended_dynamic_state2_logic_op,
        extended_dynamic_state2_patch_control_points: s
            .extended_dynamic_state2_patch_control_points,
        extended_dynamic_state3_polygon_mode: s.extended_dynamic_state3_polygon_mode,
        extended_dynamic_state3_depth_clamp_enable: s.extended_dynamic_state3_depth_clamp_enable,
        extended_dynamic_state3_rasterization_samples: s
            .extended_dynamic_state3_rasterization_samples,
        extended_dynamic_state3_sample_mask: s.extended_dynamic_state3_sample_mask,
        extended_dynamic_state3_alpha_to_coverage_enable: s
            .extended_dynamic_state3_alpha_to_coverage_enable,
        extended_dynamic_state3_alpha_to_one_enable: s.extended_dynamic_state3_alpha_to_one_enable,
        extended_dynamic_state3_logic_op_enable: s.extended_dynamic_state3_logic_op_enable,
        extended_dynamic_state3_color_blend_enable: s.extended_dynamic_state3_color_blend_enable,
        extended_dynamic_state3_color_blend_equation: s
            .extended_dynamic_state3_color_blend_equation,
        extended_dynamic_state3_color_write_mask: s.extended_dynamic_state3_color_write_mask,
        extended_dynamic_state3_depth_clip_negative_one_to_one: s
            .extended_dynamic_state3_depth_clip_negative_one_to_one,
        extended_dynamic_state3_tessellation_domain_origin: s
            .extended_dynamic_state3_tessellation_domain_origin,
        extended_dynamic_state3_depth_clip_enable: s.extended_dynamic_state3_depth_clip_enable,
        extended_dynamic_state3_sample_locations_enable: s
            .extended_dynamic_state3_sample_locations_enable,
        extended_dynamic_state3_line_rasterization_mode: s
            .extended_dynamic_state3_line_rasterization_mode,
        vertex_input_dynamic_state: s.vertex_input_dynamic_state,
        provoking_vertex_last: s.provoking_vertex_last && has(c"VK_EXT_provoking_vertex"),
        transform_feedback,
        conditional_rendering: s.conditional_rendering,
        task_shader: c.mesh_shaders.is_some(),
        mesh_shader: c.mesh_shaders.is_some(),
        primitive_topology_list_restart: s.primitive_topology_list_restart,
        primitive_topology_patch_list_restart: s.primitive_topology_patch_list_restart,
        null_descriptor: s.null_descriptor,
        custom_border_colors: custom_border_color,
        custom_border_color_without_format: custom_border_color,
        min_lod: c.image_view_min_lod,
        format_a4r4g4b4: s.format_a4r4g4b4,
        format_a4b4g4r4: s.format_a4b4g4r4,
        depth_clip_control: c.depth_clip_control,
        primitives_generated_query: c.primitives_generated_queries,
        primitives_generated_query_with_rasterizer_discard: c.primitives_generated_queries,
        vertex_attribute_instance_rate_divisor: c.vertex_attribute_divisor,
        depth_bias_control,
        least_representable_value_force_unorm_representation: depth_bias_control,
        depth_bias_exact: c.depth_bias_exact,
        fragment_shading_rate_enums: c.shading_rate_tile.is_some() && s.fragment_shading_rate_enums,
        supersample_fragment_shading_rates: c.shading_rate_tile.is_some()
            && s.fragment_shading_rate_enums
            && s.supersample_fragment_shading_rates,
        no_invocation_fragment_shading_rates: c.shading_rate_tile.is_some()
            && s.fragment_shading_rate_enums
            && s.no_invocation_fragment_shading_rates,
        pipeline_fragment_shading_rate: c.shading_rate_tile.is_some()
            && s.pipeline_fragment_shading_rate,
        attachment_fragment_shading_rate: c.shading_rate_tile.is_some(),
        attachment_feedback_loop_layout: c.attachment_feedback_loop,
        attachment_feedback_loop_dynamic_state: c.dynamic_attachment_feedback_loop,
        depth_clip_enable,
        bresenham_lines,
        advanced_blend_coherent_operations: c.advanced_blend.is_some()
            && s.advanced_blend_coherent_operations,
        shader_quad_control: quad_control,
        shader_maximal_reconvergence: quad_control,
        shader_mixed_float_dot_product_float16_acc_float32: mixed_dot_product,
        compute_derivative_group_linear: c.linear_compute_lanes,
        maintenance5: s.maintenance5,
        maintenance8: s.maintenance8,
        unified_image_layouts,
        index_type_uint8: c.index_type_uint8,
        fragment_shader_pixel_interlock: c.fragment_shader_interlock,
        triangle_fans: false,
        point_polygons: false,
        image_view2_d_on3_d_image: false,
        sampler_mip_lod_bias: false,
        swapchain_maintenance1: swapchain_maintenance.is_some(),
        // Native draws and samplers use these features.
        alpha_to_one: s.alpha_to_one,
        wide_lines: s.wide_lines,
        multi_draw_indirect: s.multi_draw_indirect,
        draw_indirect_first_instance: s.draw_indirect_first_instance,
        shader_cull_distance: s.shader_cull_distance,
        shader_int16: s.shader_int16,
        shader_int64: s.shader_int64,
        sampler_mirror_clamp_to_edge: s.sampler_mirror_clamp_to_edge,
        sampler_filter_minmax: s.sampler_filter_minmax,
        // Global memory and host-driver pool buffers use device addresses whenever supported.
        buffer_device_address: s.buffer_device_address && s.shader_int64,
        // Vulkan 1.3 requires these; mods' modules can end invocations with them.
        shader_terminate_invocation: s.shader_terminate_invocation,
        shader_demote_to_helper_invocation: s.shader_demote_to_helper_invocation,
        vulkan_memory_model: s.vulkan_memory_model,
        vulkan_memory_model_device_scope: s.vulkan_memory_model_device_scope,
        cooperative_matrix: cooperative_matrices.is_some(),
        // Persistent sampled image, storage image, texel buffer and sampler arrays are written in
        // place.
        descriptor_binding_sampled_image_update_after_bind: s
            .descriptor_binding_sampled_image_update_after_bind,
        descriptor_binding_storage_image_update_after_bind: s
            .descriptor_binding_storage_image_update_after_bind,
        descriptor_binding_uniform_texel_buffer_update_after_bind: s
            .descriptor_binding_uniform_texel_buffer_update_after_bind,
        descriptor_binding_storage_texel_buffer_update_after_bind: s
            .descriptor_binding_storage_texel_buffer_update_after_bind,
        descriptor_binding_update_unused_while_pending: s
            .descriptor_binding_update_unused_while_pending,
        descriptor_binding_partially_bound: s.descriptor_binding_partially_bound,
        // Pool heaps hold their pool's length of the elements their layout declares.
        descriptor_binding_variable_descriptor_count: s
            .descriptor_binding_variable_descriptor_count,
        descriptor_buffer: c.descriptor_buffer.is_some(),
    };

    let mut extensions: Vec<&'static CStr> =
        OPTIONAL_EXTENSIONS.into_iter().filter(|e| has(e)).collect();
    // With Vulkan 1.2 feature structures, these extension names require
    // their promoted feature to be enabled (device-create VUIDs 02831/02833).
    extensions.retain(|extension| {
        (*extension != c"VK_KHR_draw_indirect_count" || enabled.draw_indirect_count)
            && (*extension != c"VK_EXT_descriptor_indexing" || enabled.descriptor_indexing)
    });
    extensions.extend(required);
    extensions.extend(swapchain_maintenance.map(SwapchainMaintenance::device_extension));
    if enabled.fragment_shading_rate_enums {
        extensions.push(c"VK_NV_fragment_shading_rate_enums");
    }
    if c.shading_rate_tile.is_some() {
        extensions.push(c"VK_KHR_fragment_shading_rate");
    }
    if enabled.descriptor_buffer {
        extensions.push(c"VK_EXT_descriptor_buffer");
    }
    if enabled.provoking_vertex_last {
        extensions.push(c"VK_EXT_provoking_vertex");
    }
    if bresenham_lines {
        extensions.push(c"VK_EXT_line_rasterization");
    }
    if quad_control {
        extensions.extend([
            c"VK_KHR_shader_maximal_reconvergence",
            c"VK_KHR_shader_quad_control",
        ]);
    }
    if depth_clip_enable {
        extensions.push(c"VK_EXT_depth_clip_enable");
    }
    if mixed_dot_product {
        extensions.push(MIXED_FLOAT_DOT_PRODUCT);
    }
    if c.linear_compute_lanes {
        extensions.push(COMPUTE_SHADER_DERIVATIVES);
    }
    if s.maintenance5 {
        extensions.push(c"VK_KHR_maintenance5");
    }
    if s.maintenance8 {
        extensions.push(c"VK_KHR_maintenance8");
    }
    if unified_image_layouts {
        extensions.push(c"VK_KHR_unified_image_layouts");
    }
    if cooperative_matrices.is_some() {
        extensions.push(ash::khr::cooperative_matrix::NAME);
    }
    if let DeviceAddresses::Supported { import } = device_addresses {
        extensions.extend(import.extensions());
    }
    extensions.sort();
    extensions.dedup();

    Ok(Selection {
        capabilities,
        hardware: probe.hardware(platform),
        enabled,
        extensions,
        cooperative_matrices,
        swapchain_maintenance,
        family: family as u32,
        compute_family,
        present_queue,
    })
}

/// Sub-texel precision for gather coordinate bias on Intel and on AMD Windows;
/// other vendor/platform combinations use zero.
fn gather_bias_precision(vendor: Vendor, platform: Platform, sub_texel_precision_bits: u32) -> u32 {
    if vendor == Vendor::Intel || (vendor == Vendor::Amd && platform.windows) {
        sub_texel_precision_bits
    } else {
        0
    }
}

/// Uses a compatible preference, else ranks compatible devices by Vulkan type.
/// Enumeration order breaks ties; CPU devices are the last fallback.
pub(crate) fn choose<T, E>(
    candidates: &[(String, vk::PhysicalDeviceType, Result<T, E>)],
    preferred: Option<&str>,
) -> Option<usize> {
    preferred
        .and_then(|id| {
            candidates
                .iter()
                .position(|(i, _, result)| result.is_ok() && id == i)
        })
        .or_else(|| {
            candidates
                .iter()
                .enumerate()
                .filter(|(_, (_, _, result))| result.is_ok())
                .min_by_key(|(index, (_, device_type, _))| {
                    let rank = match *device_type {
                        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                        vk::PhysicalDeviceType::CPU => 4,
                        _ => 3,
                    };
                    (rank, *index)
                })
                .map(|(index, _)| index)
        })
}
