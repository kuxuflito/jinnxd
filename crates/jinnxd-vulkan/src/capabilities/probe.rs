//! Physical-device state read once during selection.
use super::{AdvancedBlend, Features, HardwareInfo, Platform, vendor};
use crate::{format::FormatSupport, pci::PciAddress};
use ash::vk;
use std::ffi::{CStr, CString};

#[derive(Clone, Copy, Debug)]
pub(crate) struct QueueFamily {
    pub flags: vk::QueueFlags,
    pub count: u32,
    /// Whether the family can present to the selection surface.
    pub present: bool,
}

/// Extension properties the derivation reads; zero when the extension is absent.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Properties {
    pub subgroup_size: u32,
    pub subgroup_stages: vk::ShaderStageFlags,
    pub subgroup_operations: vk::SubgroupFeatureFlags,
    pub subgroup_size_control: SubgroupSizeControl,
    pub float_controls: FloatControls,
    pub max_custom_border_color_samplers: u32,
    pub vertex_divisor_revision: u32,
    pub quad_divergent_implicit_lod: bool,
    pub advanced_blend: AdvancedBlend,
    pub transform_feedback_queries: bool,
    pub max_push_descriptors: u32,
    pub min_vertex_input_binding_stride_alignment: u32,
    pub sample_location_sample_counts: vk::SampleCountFlags,
    pub shading_rate_tile: Option<u32>,
    pub mesh_shader: MeshShaderProperties,
    pub guest_memory_imports: GuestMemoryImports,
    pub descriptor_buffer: DescriptorBufferProperties,
    pub(crate) texel_buffer_alignment: TexelBufferAlignment,
}

/// The offset alignment of texel buffer views (Vulkan 1.3 `texelBufferAlignment`), for uniform
/// and storage texel buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TexelBufferAlignment {
    pub(crate) uniform: TexelOffsetAlignment,
    pub(crate) storage: TexelOffsetAlignment,
}
/// The offset alignment of one kind of texel buffer view: `bytes`, or with `single_texel`, the
/// smaller of `bytes` and one texel's size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TexelOffsetAlignment {
    pub(crate) bytes: u64,
    pub(crate) single_texel: bool,
}

/// The largest descriptor the recorder writes, in bytes: its descriptor writes go through stack
/// buffers of this size.
pub(crate) const MAX_DESCRIPTOR_BYTES: usize = 128;
/// Descriptor buffers the recorder binds at once: a descriptor ring chunk or a pool heap's buffer
/// for each set of a program, and the buffers of the other bind point.
const RECORDER_DESCRIPTOR_BUFFERS: u32 = 16;
/// The descriptor kinds the recorder writes into descriptor buffers.
const RECORDER_DESCRIPTOR_KINDS: [vk::DescriptorType; 8] = [
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::SAMPLER,
    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
];

/// `VK_EXT_descriptor_buffer` sizes and binding limits queried during device selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DescriptorBufferProperties {
    pub offset_alignment: u64,
    pub max_bindings: u32,
    pub max_resource_bindings: u32,
    pub max_sampler_bindings: u32,
    pub combined_image_sampler_single_array: bool,
    pub uniform_buffer_size: usize,
    pub storage_buffer_size: usize,
    pub sampled_image_size: usize,
    pub storage_image_size: usize,
    pub sampler_size: usize,
    pub combined_image_sampler_size: usize,
    pub uniform_texel_buffer_size: usize,
    pub storage_texel_buffer_size: usize,
    pub robust_uniform_buffer_size: usize,
    pub robust_storage_buffer_size: usize,
    pub robust_uniform_texel_buffer_size: usize,
    pub robust_storage_texel_buffer_size: usize,
}
impl DescriptorBufferProperties {
    /// Byte size of one descriptor of `kind`, choosing the robust variant when `robust` is set.
    pub(crate) fn descriptor_size(&self, kind: vk::DescriptorType, robust: bool) -> Option<usize> {
        let size = match kind {
            vk::DescriptorType::UNIFORM_BUFFER => {
                if robust {
                    self.robust_uniform_buffer_size
                } else {
                    self.uniform_buffer_size
                }
            }
            vk::DescriptorType::STORAGE_BUFFER => {
                if robust {
                    self.robust_storage_buffer_size
                } else {
                    self.storage_buffer_size
                }
            }
            vk::DescriptorType::SAMPLED_IMAGE => self.sampled_image_size,
            vk::DescriptorType::STORAGE_IMAGE => self.storage_image_size,
            vk::DescriptorType::SAMPLER => self.sampler_size,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => self.combined_image_sampler_size,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                if robust {
                    self.robust_uniform_texel_buffer_size
                } else {
                    self.uniform_texel_buffer_size
                }
            }
            vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                if robust {
                    self.robust_storage_texel_buffer_size
                } else {
                    self.storage_texel_buffer_size
                }
            }
            _ => return None,
        };
        (size != 0).then_some(size)
    }

    /// Whether the recorder's descriptor writes and binds fit these limits, with and without
    /// robust buffer access, which device selection may still change.
    pub(crate) fn admits_recorder(&self) -> bool {
        self.offset_alignment.is_power_of_two()
            && self.max_bindings >= RECORDER_DESCRIPTOR_BUFFERS
            && self.max_resource_bindings >= RECORDER_DESCRIPTOR_BUFFERS
            && self.max_sampler_bindings >= RECORDER_DESCRIPTOR_BUFFERS
            && self.combined_image_sampler_single_array
            && [false, true].into_iter().all(|robust| {
                RECORDER_DESCRIPTOR_KINDS
                    .into_iter()
                    .all(|kind| self.descriptor_size(kind, robust).is_some())
                    && self.max_descriptor_size(robust) <= MAX_DESCRIPTOR_BYTES
            })
    }

    fn max_descriptor_size(&self, robust: bool) -> usize {
        RECORDER_DESCRIPTOR_KINDS
            .into_iter()
            .filter_map(|kind| self.descriptor_size(kind, robust))
            .max()
            .unwrap_or(0)
    }
}

/// The ways the device can import guest memory as a device-address buffer.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GuestMemoryImports {
    /// Buffers import dma-bufs (`VK_EXT_external_memory_dma_buf` with
    /// `VK_KHR_external_memory_fd`).
    pub dma_buf: bool,
    /// Buffers import host pointers (`VK_EXT_external_memory_host`), with
    /// this `minImportedHostPointerAlignment`.
    pub host_pointer_alignment: Option<u64>,
    /// Whether imports of each kind also take vertex, index, uniform and
    /// indirect usage (`GuestMemoryUse::Bindings`).
    pub(crate) dma_buf_bindings: bool,
    pub(crate) host_pointer_bindings: bool,
}

/// Whether buffers of `usage` can import memory of `handle_type`.
///
/// # Safety
/// `physical` must belong to `instance`, a Vulkan 1.1 or later device.
pub(crate) unsafe fn imports_buffers(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    handle_type: vk::ExternalMemoryHandleTypeFlags,
    usage: vk::BufferUsageFlags,
) -> bool {
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(usage)
        .handle_type(handle_type);
    let mut properties = vk::ExternalBufferProperties::default();
    // SAFETY: The caller's contract.
    unsafe {
        instance.get_physical_device_external_buffer_properties(physical, &info, &mut properties)
    };
    properties
        .external_memory_properties
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
}

/// The subgroup sizes a stage's creation may require, from
/// `VkPhysicalDeviceSubgroupSizeControlProperties`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SubgroupSizeControl {
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
}

/// The execution modes for 16-, 32- and 64-bit floats a shader may declare,
/// from `VkPhysicalDeviceFloatControlsProperties`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FloatControls {
    pub denorm_behavior_independence: vk::ShaderFloatControlsIndependence,
    pub rounding_mode_independence: vk::ShaderFloatControlsIndependence,
    pub rounding_mode_rte_float16: bool,
    pub denorm_preserve_float16: bool,
    pub(super) denorm_flush_to_zero_float32: bool,
    pub(super) denorm_preserve_float32: bool,
    pub(super) signed_zero_inf_nan_preserve_float32: bool,
    pub(super) rounding_mode_rte_float32: bool,
    pub rounding_mode_rte_float64: bool,
    pub denorm_preserve_float64: bool,
}

/// The `VkPhysicalDeviceMeshShaderPropertiesEXT` limits translation and
/// mesh draws must fit.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MeshShaderProperties {
    pub max_task_work_group_count_x: u32,
    pub max_task_work_group_total_count: u32,
    pub(crate) max_task_work_group_invocations: u32,
    pub max_task_payload_size: u32,
    pub max_task_shared_memory_size: u32,
    pub max_task_payload_and_shared_memory_size: u32,
    pub max_mesh_work_group_count_x: u32,
    pub max_mesh_work_group_total_count: u32,
    pub(crate) max_mesh_work_group_invocations: u32,
    pub max_mesh_shared_memory_size: u32,
    pub max_mesh_payload_and_shared_memory_size: u32,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_mesh_output_memory_size: u32,
    pub mesh_output_per_vertex_granularity: u32,
    pub mesh_output_per_primitive_granularity: u32,
    pub max_mesh_output_components: u32,
}

/// The cooperative matrices of `VK_KHR_cooperative_matrix` the device offers: the stages that
/// can use them and the configurations it lists, empty without the extension.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CooperativeMatrices {
    /// `cooperativeMatrixSupportedStages`.
    pub stages: vk::ShaderStageFlags,
    pub configurations: Vec<MatrixConfiguration>,
}

/// One configuration of `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`: a multiply-add of an
/// `m` by `k` matrix A and a `k` by `n` matrix B, added to an `m` by `n` matrix C.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MatrixConfiguration {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: vk::ComponentTypeKHR,
    pub b: vk::ComponentTypeKHR,
    pub c: vk::ComponentTypeKHR,
    pub result: vk::ComponentTypeKHR,
    pub saturating_accumulation: bool,
    pub scope: vk::ScopeKHR,
}

impl From<&vk::CooperativeMatrixPropertiesKHR<'_>> for MatrixConfiguration {
    fn from(properties: &vk::CooperativeMatrixPropertiesKHR<'_>) -> Self {
        Self {
            m: properties.m_size,
            n: properties.n_size,
            k: properties.k_size,
            a: properties.a_type,
            b: properties.b_type,
            c: properties.c_type,
            result: properties.result_type,
            saturating_accumulation: properties.saturating_accumulation != vk::FALSE,
            scope: properties.scope,
        }
    }
}

/// The cooperative matrix configurations `physical` lists, none where the query fails, which
/// `errors` then names.
///
/// # Safety
/// `physical` must belong to `instance` and offer `VK_KHR_cooperative_matrix`.
unsafe fn matrix_configurations(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    errors: &mut Vec<String>,
) -> Vec<MatrixConfiguration> {
    let loader = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    // SAFETY: the caller guarantees that `physical` belongs to `instance` and has the extension.
    match unsafe { loader.get_physical_device_cooperative_matrix_properties(physical) } {
        Ok(list) => list.iter().map(MatrixConfiguration::from).collect(),
        Err(e) => {
            errors.push(format!("cooperative matrix query failed: {e:?}"));
            Vec::new()
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Probe {
    pub name: String,
    pub device_type: vk::PhysicalDeviceType,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub driver_version: u32,
    /// Driver id and description from `VK_KHR_driver_properties`.
    pub driver: Option<(vk::DriverId, String)>,
    pub(super) device_uuid: [u8; vk::UUID_SIZE],
    pub driver_uuid: [u8; vk::UUID_SIZE],
    pub extensions: Vec<CString>,
    pub features: Features,
    pub limits: vk::PhysicalDeviceLimits,
    pub sparse: vk::PhysicalDeviceSparseProperties,
    pub properties: Properties,
    pub cooperative_matrices: CooperativeMatrices,
    pub heaps: Vec<vk::MemoryHeap>,
    /// The major and minor number of the device's DRM render node, or else its primary node
    /// (`VK_EXT_physical_device_drm`).
    pub drm_node: Option<(i64, i64)>,
    pub(crate) pci_address: Option<PciAddress>,
    pub queue_families: Vec<QueueFamily>,
    pub formats: FormatSupport,
    /// Queries that failed for this device; any failure rejects it.
    pub errors: Vec<String>,
}

impl Probe {
    /// Device identity for preference matching: `0x<vendor>_0x<device>`.
    pub fn id(&self) -> String {
        format!("0x{:X}_0x{:X}", self.vendor_id, self.device_id)
    }

    /// Identifies a physical device and the installed driver build exposing it.
    pub(crate) fn preparation_id(&self) -> String {
        let driver = self.driver.as_ref().map_or(0, |(id, _)| id.as_raw());
        format!(
            "{}-{driver:x}-{:032x}-{:032x}",
            self.id(),
            u128::from_be_bytes(self.device_uuid),
            u128::from_be_bytes(self.driver_uuid),
        )
    }

    pub(crate) fn hardware(&self, platform: Platform) -> HardwareInfo {
        let vendor = vendor::vendor_name(self.vendor_id);
        let driver = self
            .driver
            .as_ref()
            .map_or_else(|| vendor.clone(), |(id, _)| vendor::driver_name(*id));
        let driver_version = platform
            .windows
            .then(|| vendor::intel_windows_driver_version(&self.driver_uuid))
            .flatten()
            .or_else(|| {
                self.driver
                    .as_ref()
                    .map(|(_, info)| info.clone())
                    .filter(|info| !info.trim().is_empty())
            })
            .unwrap_or_else(|| {
                vendor::driver_version(self.vendor_id, self.driver_version, platform.windows)
            });
        HardwareInfo {
            vendor,
            model: self.name.clone(),
            driver,
            driver_version,
        }
    }

    /// # Safety
    /// `physical` must belong to `instance`. `present` must answer for a valid
    /// surface of the same instance.
    pub unsafe fn read(
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        mut present: impl FnMut(u32) -> ash::prelude::VkResult<bool>,
    ) -> Self {
        let mut errors = Vec::new();
        let core = unsafe { instance.get_physical_device_properties(physical) };
        let mut vertex_divisor_revision = 0;
        let extensions: Vec<CString> =
            match unsafe { instance.enumerate_device_extension_properties(physical) } {
                Ok(list) => {
                    vertex_divisor_revision = list
                        .iter()
                        .find(|e| {
                            e.extension_name_as_c_str().unwrap_or_default()
                                == c"VK_EXT_vertex_attribute_divisor"
                        })
                        .map_or(0, |e| e.spec_version);
                    list.iter()
                        .map(|e| e.extension_name_as_c_str().unwrap_or_default().to_owned())
                        .collect()
                }
                Err(e) => {
                    errors.push(format!("extension query failed: {e:?}"));
                    Vec::new()
                }
            };
        let has = |name: &CStr| extensions.iter().any(|e| e.as_c_str() == name);
        // Vulkan 1.1-1.3 structures are only valid on devices of that version;
        // older devices are rejected by version alone.
        let modern = core.api_version >= vk::API_VERSION_1_3;
        let features = if modern {
            unsafe {
                Features::query(instance, physical, |extension| {
                    has(extension)
                        && (extension != c"VK_EXT_vertex_attribute_divisor"
                            || vertex_divisor_revision >= 3)
                })
            }
        } else {
            Features::default()
        };

        let mut vulkan11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut vulkan12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut vulkan13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut blend = vk::PhysicalDeviceBlendOperationAdvancedPropertiesEXT::default();
        let mut feedback = vk::PhysicalDeviceTransformFeedbackPropertiesEXT::default();
        let mut push = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
        let mut portability = vk::PhysicalDevicePortabilitySubsetPropertiesKHR::default();
        let mut border = vk::PhysicalDeviceCustomBorderColorPropertiesEXT::default();
        let mut locations = vk::PhysicalDeviceSampleLocationsPropertiesEXT::default();
        let mut rate = vk::PhysicalDeviceFragmentShadingRatePropertiesKHR::default();
        let mut mesh = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut host_memory = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut descriptor_buffer = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut cooperative_matrix = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
        let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
        let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut query = vk::PhysicalDeviceProperties2::default();
        if modern {
            query = query
                .push_next(&mut vulkan11)
                .push_next(&mut vulkan12)
                .push_next(&mut vulkan13);
        }
        if has(c"VK_EXT_blend_operation_advanced") {
            query = query.push_next(&mut blend);
        }
        if has(c"VK_EXT_transform_feedback") {
            query = query.push_next(&mut feedback);
        }
        if has(c"VK_KHR_push_descriptor") {
            query = query.push_next(&mut push);
        }
        if has(c"VK_KHR_portability_subset") {
            query = query.push_next(&mut portability);
        }
        if has(c"VK_EXT_sample_locations") {
            query = query.push_next(&mut locations);
        }
        if has(c"VK_EXT_custom_border_color") {
            query = query.push_next(&mut border);
        }
        if features.attachment_fragment_shading_rate {
            query = query.push_next(&mut rate);
        }
        if has(c"VK_EXT_mesh_shader") {
            query = query.push_next(&mut mesh);
        }
        if has(c"VK_EXT_descriptor_buffer") {
            query = query.push_next(&mut descriptor_buffer);
        }
        let has_pci = has(ash::ext::pci_bus_info::NAME);
        if has_pci {
            query = query.push_next(&mut pci);
        }
        if has(ash::ext::physical_device_drm::NAME) {
            query = query.push_next(&mut drm);
        }
        let cooperative_matrices = modern && has(ash::khr::cooperative_matrix::NAME);
        if cooperative_matrices {
            query = query.push_next(&mut cooperative_matrix);
        }
        let imports_with = |handle_type, usage: crate::GuestMemoryUse| {
            // SAFETY: `physical` belongs to `instance` and is a Vulkan 1.3
            // device (`modern`).
            modern && unsafe { imports_buffers(instance, physical, handle_type, usage.usage()) }
        };
        let imports = |handle_type| imports_with(handle_type, crate::GuestMemoryUse::Addresses);
        let host_pointer = has(c"VK_EXT_external_memory_host")
            && imports(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let host_pointer_bindings = host_pointer
            && imports_with(
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                crate::GuestMemoryUse::Bindings,
            );
        if host_pointer {
            query = query.push_next(&mut host_memory);
        }
        let dma_buf = has(c"VK_KHR_external_memory_fd")
            && has(c"VK_EXT_external_memory_dma_buf")
            && imports(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let dma_buf_bindings = dma_buf
            && imports_with(
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                crate::GuestMemoryUse::Bindings,
            );
        if modern {
            unsafe { instance.get_physical_device_properties2(physical, &mut query) };
        }
        let configurations = if cooperative_matrices {
            // SAFETY: `physical` belongs to `instance` and has the extension.
            unsafe { matrix_configurations(entry, instance, physical, &mut errors) }
        } else {
            Vec::new()
        };

        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let mut queue_families = Vec::new();
        for (i, family) in unsafe { instance.get_physical_device_queue_family_properties(physical) }
            .iter()
            .enumerate()
        {
            queue_families.push(QueueFamily {
                flags: family.queue_flags,
                count: family.queue_count,
                present: present(i as u32).unwrap_or_else(|e| {
                    errors.push(format!("surface support query failed: {e:?}"));
                    false
                }),
            });
        }
        let formats = FormatSupport::new(|format| unsafe {
            instance.get_physical_device_format_properties(physical, format)
        });
        Self {
            name: core
                .device_name_as_c_str()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            device_type: core.device_type,
            vendor_id: core.vendor_id,
            device_id: core.device_id,
            api_version: core.api_version,
            driver_version: core.driver_version,
            driver: modern.then(|| {
                (
                    vulkan12.driver_id,
                    vulkan12
                        .driver_info_as_c_str()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                )
            }),
            device_uuid: vulkan11.device_uuid,
            driver_uuid: vulkan11.driver_uuid,
            features,
            limits: core.limits,
            sparse: core.sparse_properties,
            properties: Properties {
                subgroup_size: vulkan11.subgroup_size,
                subgroup_stages: vulkan11.subgroup_supported_stages,
                subgroup_operations: vulkan11.subgroup_supported_operations,
                subgroup_size_control: SubgroupSizeControl {
                    min_subgroup_size: vulkan13.min_subgroup_size,
                    max_subgroup_size: vulkan13.max_subgroup_size,
                    max_compute_workgroup_subgroups: vulkan13.max_compute_workgroup_subgroups,
                    required_subgroup_size_stages: vulkan13.required_subgroup_size_stages,
                },
                float_controls: FloatControls {
                    denorm_behavior_independence: vulkan12.denorm_behavior_independence,
                    rounding_mode_independence: vulkan12.rounding_mode_independence,
                    rounding_mode_rte_float16: vulkan12.shader_rounding_mode_rte_float16 != 0,
                    denorm_preserve_float16: vulkan12.shader_denorm_preserve_float16 != 0,
                    denorm_flush_to_zero_float32: vulkan12.shader_denorm_flush_to_zero_float32 != 0,
                    denorm_preserve_float32: vulkan12.shader_denorm_preserve_float32 != 0,
                    signed_zero_inf_nan_preserve_float32: vulkan12
                        .shader_signed_zero_inf_nan_preserve_float32
                        != 0,
                    rounding_mode_rte_float32: vulkan12.shader_rounding_mode_rte_float32 != 0,
                    rounding_mode_rte_float64: vulkan12.shader_rounding_mode_rte_float64 != 0,
                    denorm_preserve_float64: vulkan12.shader_denorm_preserve_float64 != 0,
                },
                max_custom_border_color_samplers: border.max_custom_border_color_samplers,
                vertex_divisor_revision,
                quad_divergent_implicit_lod: vulkan12.quad_divergent_implicit_lod != 0,
                advanced_blend: AdvancedBlend {
                    correlated_overlap: blend.advanced_blend_correlated_overlap != 0,
                    non_premultiplied_src_color: blend.advanced_blend_non_premultiplied_src_color
                        != 0,
                    non_premultiplied_dst_color: blend.advanced_blend_non_premultiplied_dst_color
                        != 0,
                },
                transform_feedback_queries: feedback.transform_feedback_queries != 0,
                max_push_descriptors: push.max_push_descriptors,
                min_vertex_input_binding_stride_alignment: portability
                    .min_vertex_input_binding_stride_alignment,
                sample_location_sample_counts: locations.sample_location_sample_counts,
                shading_rate_tile: {
                    // Ampere assigns one index to a 16 by 16 pixel tile. Repeat an index
                    // across smaller square tiles when the device requires them.
                    let max = rate.max_fragment_shading_rate_attachment_texel_size;
                    let min = rate.min_fragment_shading_rate_attachment_texel_size;
                    let tile = max.width.min(max.height).min(16);
                    (tile != 0 && tile >= min.width.max(min.height)).then_some(tile)
                },
                mesh_shader: MeshShaderProperties {
                    max_task_work_group_count_x: mesh.max_task_work_group_count[0],
                    max_task_work_group_total_count: mesh.max_task_work_group_total_count,
                    max_task_work_group_invocations: mesh.max_task_work_group_invocations,
                    max_task_payload_size: mesh.max_task_payload_size,
                    max_task_shared_memory_size: mesh.max_task_shared_memory_size,
                    max_task_payload_and_shared_memory_size: mesh
                        .max_task_payload_and_shared_memory_size,
                    max_mesh_work_group_count_x: mesh.max_mesh_work_group_count[0],
                    max_mesh_work_group_total_count: mesh.max_mesh_work_group_total_count,
                    max_mesh_work_group_invocations: mesh.max_mesh_work_group_invocations,
                    max_mesh_shared_memory_size: mesh.max_mesh_shared_memory_size,
                    max_mesh_payload_and_shared_memory_size: mesh
                        .max_mesh_payload_and_shared_memory_size,
                    max_mesh_output_vertices: mesh.max_mesh_output_vertices,
                    max_mesh_output_primitives: mesh.max_mesh_output_primitives,
                    max_mesh_output_memory_size: mesh.max_mesh_output_memory_size,
                    mesh_output_per_vertex_granularity: mesh.mesh_output_per_vertex_granularity,
                    mesh_output_per_primitive_granularity: mesh
                        .mesh_output_per_primitive_granularity,
                    max_mesh_output_components: mesh.max_mesh_output_components,
                },
                guest_memory_imports: GuestMemoryImports {
                    dma_buf,
                    host_pointer_alignment: host_pointer
                        .then_some(host_memory.min_imported_host_pointer_alignment),
                    dma_buf_bindings,
                    host_pointer_bindings,
                },
                texel_buffer_alignment: TexelBufferAlignment {
                    uniform: TexelOffsetAlignment {
                        bytes: vulkan13.uniform_texel_buffer_offset_alignment_bytes,
                        single_texel: vulkan13.uniform_texel_buffer_offset_single_texel_alignment
                            != 0,
                    },
                    storage: TexelOffsetAlignment {
                        bytes: vulkan13.storage_texel_buffer_offset_alignment_bytes,
                        single_texel: vulkan13.storage_texel_buffer_offset_single_texel_alignment
                            != 0,
                    },
                },
                descriptor_buffer: DescriptorBufferProperties {
                    offset_alignment: descriptor_buffer.descriptor_buffer_offset_alignment,
                    max_bindings: descriptor_buffer.max_descriptor_buffer_bindings,
                    max_resource_bindings: descriptor_buffer
                        .max_resource_descriptor_buffer_bindings,
                    max_sampler_bindings: descriptor_buffer.max_sampler_descriptor_buffer_bindings,
                    combined_image_sampler_single_array: descriptor_buffer
                        .combined_image_sampler_descriptor_single_array
                        != 0,
                    uniform_buffer_size: descriptor_buffer.uniform_buffer_descriptor_size,
                    storage_buffer_size: descriptor_buffer.storage_buffer_descriptor_size,
                    sampled_image_size: descriptor_buffer.sampled_image_descriptor_size,
                    storage_image_size: descriptor_buffer.storage_image_descriptor_size,
                    sampler_size: descriptor_buffer.sampler_descriptor_size,
                    combined_image_sampler_size: descriptor_buffer
                        .combined_image_sampler_descriptor_size,
                    uniform_texel_buffer_size: descriptor_buffer
                        .uniform_texel_buffer_descriptor_size,
                    storage_texel_buffer_size: descriptor_buffer
                        .storage_texel_buffer_descriptor_size,
                    robust_uniform_buffer_size: descriptor_buffer
                        .robust_uniform_buffer_descriptor_size,
                    robust_storage_buffer_size: descriptor_buffer
                        .robust_storage_buffer_descriptor_size,
                    robust_uniform_texel_buffer_size: descriptor_buffer
                        .robust_uniform_texel_buffer_descriptor_size,
                    robust_storage_texel_buffer_size: descriptor_buffer
                        .robust_storage_texel_buffer_descriptor_size,
                },
            },
            cooperative_matrices: CooperativeMatrices {
                stages: cooperative_matrix.cooperative_matrix_supported_stages,
                configurations,
            },
            heaps: memory.memory_heaps_as_slice().to_vec(),
            drm_node: match (drm.has_render, drm.has_primary) {
                (vk::TRUE, _) => Some((drm.render_major, drm.render_minor)),
                (_, vk::TRUE) => Some((drm.primary_major, drm.primary_minor)),
                _ => None,
            },
            pci_address: has_pci.then_some(PciAddress {
                domain: pci.pci_domain,
                bus: pci.pci_bus,
                device: pci.pci_device,
                function: pci.pci_function,
            }),
            queue_families,
            formats,
            extensions,
            errors,
        }
    }
}
