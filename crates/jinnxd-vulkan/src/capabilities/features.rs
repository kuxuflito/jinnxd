//! Device features queried during selection and enabled at device creation.
//!
//! Field names are the Vulkan member names in snake case. A feature structure
//! is queried and chained only when the device version or one of its
//! extensions provides it.
use super::{COMPUTE_SHADER_DERIVATIVES, SwapchainMaintenance};
use ash::vk;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;

/// The feature structures: ash's, and those of extensions newer than its
/// headers.
mod structures {
    pub(super) use super::PhysicalDeviceMaintenance8FeaturesKHR;
    pub(super) use super::PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE;
    pub(super) use super::PhysicalDeviceUnifiedImageLayoutsFeaturesKHR;
    pub(super) use ash::vk::*;
}

/// `VkStructureType` of
/// `VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE`.
const MIXED_FLOAT_DOT_PRODUCT_FEATURES: vk::StructureType =
    vk::StructureType::from_raw(1_000_673_000);

/// `VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE`
/// (`VK_VALVE_shader_mixed_float_dot_product`), which ash's headers predate.
#[repr(C)]
struct PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE<'a> {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    shader_mixed_float_dot_product_float16_acc_float32: vk::Bool32,
    // The remaining members, which jinnxd neither queries nor enables.
    _float16_acc_float16: vk::Bool32,
    _bfloat16_acc: vk::Bool32,
    _float8_acc_float32: vk::Bool32,
    _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE<'_> {
    fn default() -> Self {
        Self {
            s_type: MIXED_FLOAT_DOT_PRODUCT_FEATURES,
            p_next: std::ptr::null_mut(),
            shader_mixed_float_dot_product_float16_acc_float32: vk::FALSE,
            _float16_acc_float16: vk::FALSE,
            _bfloat16_acc: vk::FALSE,
            _float8_acc_float32: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

// SAFETY: The structure has the layout and structure type of
// `VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE`, which the
// Vulkan registry lets extend both `VkPhysicalDeviceFeatures2` and
// `VkDeviceCreateInfo`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2
    for PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE<'_>
{
}
// SAFETY: As above.
unsafe impl vk::ExtendsDeviceCreateInfo
    for PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE<'_>
{
}

/// `VkStructureType` of `VkPhysicalDeviceMaintenance8FeaturesKHR`, extension 575.
const MAINTENANCE_8_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_574_000);

/// `VkPhysicalDeviceMaintenance8FeaturesKHR` (`VK_KHR_maintenance8`), which ash's headers
/// predate.
#[repr(C)]
struct PhysicalDeviceMaintenance8FeaturesKHR<'a> {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    maintenance8: vk::Bool32,
    _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceMaintenance8FeaturesKHR<'_> {
    fn default() -> Self {
        Self {
            s_type: MAINTENANCE_8_FEATURES,
            p_next: std::ptr::null_mut(),
            maintenance8: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

// SAFETY: The structure has the layout and structure type of
// `VkPhysicalDeviceMaintenance8FeaturesKHR`, which the Vulkan registry lets extend both
// `VkPhysicalDeviceFeatures2` and `VkDeviceCreateInfo`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceMaintenance8FeaturesKHR<'_> {}
// SAFETY: As above.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceMaintenance8FeaturesKHR<'_> {}

/// `VkStructureType` of `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR`, extension 528.
const UNIFIED_IMAGE_LAYOUTS_FEATURES: vk::StructureType =
    vk::StructureType::from_raw(1_000_527_000);

/// `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR` (`VK_KHR_unified_image_layouts`), which
/// ash's headers predate.
#[repr(C)]
struct PhysicalDeviceUnifiedImageLayoutsFeaturesKHR<'a> {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    unified_image_layouts: vk::Bool32,
    unified_image_layouts_video: vk::Bool32,
    _marker: PhantomData<&'a ()>,
}

impl Default for PhysicalDeviceUnifiedImageLayoutsFeaturesKHR<'_> {
    fn default() -> Self {
        Self {
            s_type: UNIFIED_IMAGE_LAYOUTS_FEATURES,
            p_next: std::ptr::null_mut(),
            unified_image_layouts: vk::FALSE,
            unified_image_layouts_video: vk::FALSE,
            _marker: PhantomData,
        }
    }
}

// SAFETY: The structure has the layout and structure type of
// `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR`, which the Vulkan registry lets extend both
// `VkPhysicalDeviceFeatures2` and `VkDeviceCreateInfo`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2
    for PhysicalDeviceUnifiedImageLayoutsFeaturesKHR<'_>
{
}
// SAFETY: As above.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceUnifiedImageLayoutsFeaturesKHR<'_> {}

macro_rules! features {
    (
        core { $($core:ident),* $(,)? }
        $($group:ident: $extension:expr => { $($field:ident),* $(,)? })*
    ) => {
        /// Supported or enabled device features.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct Features {
            $(pub $core: bool,)*
            $($(pub $field: bool,)*)*
        }

        #[expect(non_snake_case, reason = "macro fields use Vulkan feature structure identifiers to select their matching types")]
        #[derive(Default)]
        struct Chain<'a> {
            $($group: structures::$group<'a>,)*
        }

        impl Features {
            /// Every feature as `(name, value)`, for diagnostics and reference tests.
            pub fn iter(&self) -> impl Iterator<Item = (&'static str, bool)> {
                [
                    $((stringify!($core), self.$core),)*
                    $($((stringify!($field), self.$field),)*)*
                ]
                .into_iter()
            }

            /// Sets the feature called `name`; returns whether it exists.
            #[cfg(test)]
            pub(crate) fn set(&mut self, name: &str, value: bool) -> bool {
                $(if name == stringify!($core) {
                    self.$core = value;
                    return true;
                })*
                $($(if name == stringify!($field) {
                    self.$field = value;
                    return true;
                })*)*
                false
            }

            /// Whether the feature called `name` is core or one of the
            /// extensions that provide it is `available`.
            pub(crate) fn provided(name: &str, available: impl Fn(&CStr) -> bool) -> bool {
                $($(if name == stringify!($field) {
                    return any_available($extension, available);
                })*)*
                true
            }

            /// # Safety
            /// `physical` must belong to `instance`. `available` reports the
            /// extensions the device supports.
            pub(crate) unsafe fn query(
                instance: &ash::Instance,
                physical: vk::PhysicalDevice,
                available: impl Fn(&CStr) -> bool,
            ) -> Self {
                let mut chain = Chain::default();
                let mut query = vk::PhysicalDeviceFeatures2::default();
                $(if any_available($extension, &available) {
                    query = query.push_next(&mut chain.$group);
                })*
                unsafe { instance.get_physical_device_features2(physical, &mut query) };
                let core = query.features;
                Self {
                    $($core: core.$core != 0,)*
                    $($($field: chain.$group.$field != 0,)*)*
                }
            }

            /// Core features enabled on the logical device, for native admission.
            pub fn core(&self) -> vk::PhysicalDeviceFeatures {
                vk::PhysicalDeviceFeatures {
                    $($core: self.$core.into(),)*
                    ..Default::default()
                }
            }

            /// Creates the device with these features enabled. Each feature
            /// structure is chained only when an extension providing it is in
            /// `extensions`.
            ///
            /// # Safety
            /// `physical` must belong to `instance` and support every enabled
            /// feature and extension; `queues` must be valid for `physical`.
            pub(crate) unsafe fn create_device(
                &self,
                instance: &ash::Instance,
                physical: vk::PhysicalDevice,
                queues: &[vk::DeviceQueueCreateInfo<'_>],
                extensions: &[&CStr],
            ) -> ash::prelude::VkResult<ash::Device> {
                let core = self.core();
                let mut chain = Chain::default();
                $($(chain.$group.$field = self.$field.into();)*)*
                let names: Vec<_> = extensions.iter().map(|e| e.as_ptr()).collect();
                let mut info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(queues)
                    .enabled_extension_names(&names)
                    .enabled_features(&core);
                $(if any_available($extension, |e| extensions.contains(&e)) {
                    info = info.push_next(&mut chain.$group);
                })*
                unsafe { instance.create_device(physical, &info, None) }
            }
        }
    };
}

/// The extensions of a core feature structure. A structure that extensions
/// provide lists each extension that provides it.
const CORE: &[&CStr] = &[];

/// Whether a structure provided by `extensions` is core or has one of them
/// `available`.
fn any_available(extensions: &[&CStr], available: impl Fn(&CStr) -> bool) -> bool {
    extensions.is_empty() || extensions.iter().any(|extension| available(extension))
}

features! {
    core {
        robust_buffer_access, depth_bias_clamp, depth_clamp, depth_bounds, dual_src_blend,
        fill_mode_non_solid, fragment_stores_and_atomics, geometry_shader, image_cube_array,
        independent_blend, logic_op,
        occlusion_query_precise, multi_viewport, pipeline_statistics_query, sampler_anisotropy,
        shader_clip_distance, shader_float64, shader_image_gather_extended,
        shader_tessellation_and_geometry_point_size,
        shader_storage_image_multisample, shader_storage_image_read_without_format,
        shader_storage_image_write_without_format, tessellation_shader,
        vertex_pipeline_stores_and_atomics, sample_rate_shading, texture_compression_astc_ldr,
        sparse_binding, sparse_residency_buffer, sparse_residency_aliased,
        sparse_residency_image2_d,
        alpha_to_one, wide_lines, multi_draw_indirect, draw_indirect_first_instance,
        shader_cull_distance, shader_int16, shader_int64,
    }
    PhysicalDeviceVulkan11Features: CORE => { shader_draw_parameters }
    PhysicalDeviceVulkan12Features: CORE => {
        descriptor_indexing, draw_indirect_count, uniform_buffer_standard_layout,
        uniform_and_storage_buffer8_bit_access, storage_buffer8_bit_access,
        shader_sampled_image_array_non_uniform_indexing,
        shader_storage_image_array_non_uniform_indexing, shader_output_layer,
        shader_uniform_texel_buffer_array_non_uniform_indexing,
        shader_storage_texel_buffer_array_non_uniform_indexing,
        shader_output_viewport_index, shader_int8, shader_float16, timeline_semaphore, sampler_mirror_clamp_to_edge,
        sampler_filter_minmax, buffer_device_address, vulkan_memory_model,
        vulkan_memory_model_device_scope,
        descriptor_binding_sampled_image_update_after_bind,
        descriptor_binding_storage_image_update_after_bind,
        descriptor_binding_uniform_texel_buffer_update_after_bind,
        descriptor_binding_storage_texel_buffer_update_after_bind,
        descriptor_binding_update_unused_while_pending, descriptor_binding_partially_bound,
        descriptor_binding_variable_descriptor_count,
    }
    PhysicalDeviceDynamicRenderingFeatures: CORE => { dynamic_rendering }
    PhysicalDeviceSubgroupSizeControlFeatures: CORE => {
        subgroup_size_control, compute_full_subgroups,
    }
    PhysicalDeviceMaintenance4Features: CORE => { maintenance4 }
    PhysicalDeviceShaderTerminateInvocationFeatures: CORE => { shader_terminate_invocation }
    PhysicalDeviceShaderDemoteToHelperInvocationFeatures: CORE => {
        shader_demote_to_helper_invocation,
    }
    PhysicalDeviceSynchronization2Features: CORE => { synchronization2 }
    PhysicalDeviceFragmentShadingRateEnumsFeaturesNV: &[c"VK_NV_fragment_shading_rate_enums"] => { fragment_shading_rate_enums, supersample_fragment_shading_rates, no_invocation_fragment_shading_rates }
    PhysicalDeviceFragmentShadingRateFeaturesKHR: &[c"VK_KHR_fragment_shading_rate"] => {
        pipeline_fragment_shading_rate, attachment_fragment_shading_rate,
    }
    PhysicalDeviceShaderObjectFeaturesEXT: &[c"VK_EXT_shader_object"] => { shader_object }
    PhysicalDeviceExtendedDynamicStateFeaturesEXT: &[c"VK_EXT_extended_dynamic_state"] => {
        extended_dynamic_state,
    }
    PhysicalDeviceExtendedDynamicState2FeaturesEXT: &[c"VK_EXT_extended_dynamic_state2"] => {
        extended_dynamic_state2, extended_dynamic_state2_logic_op,
        extended_dynamic_state2_patch_control_points,
    }
    PhysicalDeviceExtendedDynamicState3FeaturesEXT: &[c"VK_EXT_extended_dynamic_state3"] => {
        extended_dynamic_state3_polygon_mode, extended_dynamic_state3_depth_clamp_enable,
        extended_dynamic_state3_rasterization_samples, extended_dynamic_state3_sample_mask,
        extended_dynamic_state3_alpha_to_coverage_enable,
        extended_dynamic_state3_alpha_to_one_enable, extended_dynamic_state3_logic_op_enable,
        extended_dynamic_state3_color_blend_enable, extended_dynamic_state3_color_blend_equation,
        extended_dynamic_state3_color_write_mask,
        extended_dynamic_state3_depth_clip_negative_one_to_one,
        extended_dynamic_state3_tessellation_domain_origin,
        extended_dynamic_state3_depth_clip_enable, extended_dynamic_state3_sample_locations_enable,
        extended_dynamic_state3_line_rasterization_mode,
    }
    PhysicalDeviceVertexInputDynamicStateFeaturesEXT: &[c"VK_EXT_vertex_input_dynamic_state"] => {
        vertex_input_dynamic_state,
    }
    PhysicalDeviceProvokingVertexFeaturesEXT: &[c"VK_EXT_provoking_vertex"] => { provoking_vertex_last }
    PhysicalDeviceConditionalRenderingFeaturesEXT: &[c"VK_EXT_conditional_rendering"] => {
        conditional_rendering,
    }
    PhysicalDeviceTransformFeedbackFeaturesEXT: &[c"VK_EXT_transform_feedback"] => {
        transform_feedback,
    }
    PhysicalDeviceMeshShaderFeaturesEXT: &[c"VK_EXT_mesh_shader"] => { task_shader, mesh_shader }
    PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT:
        &[c"VK_EXT_primitive_topology_list_restart"] => {
        primitive_topology_list_restart, primitive_topology_patch_list_restart,
    }
    PhysicalDeviceRobustness2FeaturesEXT: &[c"VK_EXT_robustness2"] => { null_descriptor }
    PhysicalDeviceCustomBorderColorFeaturesEXT: &[c"VK_EXT_custom_border_color"] => {
        custom_border_colors, custom_border_color_without_format,
    }
    PhysicalDeviceImageViewMinLodFeaturesEXT: &[c"VK_EXT_image_view_min_lod"] => { min_lod }
    PhysicalDevice4444FormatsFeaturesEXT: &[c"VK_EXT_4444_formats"] => {
        format_a4r4g4b4, format_a4b4g4r4,
    }
    PhysicalDevicePrimitivesGeneratedQueryFeaturesEXT:
        &[c"VK_EXT_primitives_generated_query"] => {
        primitives_generated_query, primitives_generated_query_with_rasterizer_discard,
    }
    PhysicalDeviceDepthClipControlFeaturesEXT: &[c"VK_EXT_depth_clip_control"] => {
        depth_clip_control,
    }
    PhysicalDeviceVertexAttributeDivisorFeaturesEXT: &[c"VK_EXT_vertex_attribute_divisor"] => {
        vertex_attribute_instance_rate_divisor,
    }
    PhysicalDeviceDepthBiasControlFeaturesEXT: &[c"VK_EXT_depth_bias_control"] => {
        depth_bias_control, least_representable_value_force_unorm_representation,
        depth_bias_exact,
    }
    PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT:
        &[c"VK_EXT_attachment_feedback_loop_layout"] => { attachment_feedback_loop_layout }
    PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT:
        &[c"VK_EXT_attachment_feedback_loop_dynamic_state"] => {
        attachment_feedback_loop_dynamic_state,
    }
    PhysicalDeviceDepthClipEnableFeaturesEXT: &[c"VK_EXT_depth_clip_enable"] => {
        depth_clip_enable,
    }
    PhysicalDeviceLineRasterizationFeaturesEXT: &[c"VK_EXT_line_rasterization"] => {
        bresenham_lines,
    }
    PhysicalDeviceBlendOperationAdvancedFeaturesEXT: &[c"VK_EXT_blend_operation_advanced"] => {
        advanced_blend_coherent_operations,
    }
    PhysicalDeviceShaderQuadControlFeaturesKHR: &[c"VK_KHR_shader_quad_control"] => {
        shader_quad_control,
    }
    PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR:
        &[c"VK_KHR_shader_maximal_reconvergence"] => { shader_maximal_reconvergence }
    PhysicalDeviceIndexTypeUint8FeaturesEXT: &[c"VK_EXT_index_type_uint8"] => {
        index_type_uint8,
    }
    PhysicalDeviceFragmentShaderInterlockFeaturesEXT: &[c"VK_EXT_fragment_shader_interlock"] => {
        fragment_shader_pixel_interlock,
    }
    PhysicalDevicePortabilitySubsetFeaturesKHR: &[c"VK_KHR_portability_subset"] => {
        triangle_fans, point_polygons, image_view2_d_on3_d_image, sampler_mip_lod_bias,
    }
    PhysicalDeviceSwapchainMaintenance1FeaturesEXT: &SwapchainMaintenance::DEVICE_EXTENSIONS => {
        swapchain_maintenance1,
    }
    PhysicalDeviceMaintenance5FeaturesKHR: &[c"VK_KHR_maintenance5"] => { maintenance5 }
    PhysicalDeviceMaintenance8FeaturesKHR: &[c"VK_KHR_maintenance8"] => { maintenance8 }
    PhysicalDeviceUnifiedImageLayoutsFeaturesKHR: &[c"VK_KHR_unified_image_layouts"] => {
        unified_image_layouts,
    }
    PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE:
        &[c"VK_VALVE_shader_mixed_float_dot_product"] => {
        shader_mixed_float_dot_product_float16_acc_float32,
    }
    // ash's headers have this structure under its earlier NV name only; layout and type are equal.
    PhysicalDeviceComputeShaderDerivativesFeaturesNV: &[COMPUTE_SHADER_DERIVATIVES] => {
        compute_derivative_group_linear,
    }
    PhysicalDeviceCooperativeMatrixFeaturesKHR: &[c"VK_KHR_cooperative_matrix"] => {
        cooperative_matrix,
    }
    PhysicalDeviceDescriptorBufferFeaturesEXT: &[c"VK_EXT_descriptor_buffer"] => {
        descriptor_buffer,
    }
}
