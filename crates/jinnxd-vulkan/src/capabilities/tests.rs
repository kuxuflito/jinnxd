//! Capability derivation checked against device-selection recordings.
//!
//! Device descriptions and results were recorded from a reference implementation.
//! Each test rebuilds the description as a [`Probe`] and compares selection
//! with the recorded result, adjusting expectations for feature admission.
use super::*;
use crate::channel_queues::QueueSetting;
use crate::format::FormatSupport;
use serde_json::Value;
use std::collections::BTreeSet;
use std::ffi::CString;

/// The static tables followed by every case. The file stores the first case
/// in full and the others as changes to it.
fn recording() -> Vec<Value> {
    let text = match std::env::var("VULKAN_DEVICE_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => {
            include_str!("../../../../tests/fixtures/vulkan-device-reference.jsonl").to_owned()
        }
    };
    let mut lines = text
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap());
    let tables = lines.next().unwrap();
    let full = lines.next().unwrap();
    let mut recording = vec![tables, full.clone()];
    recording.extend(lines.map(|line| apply(&full, &line["delta"])));
    recording
}

/// Applies a recorded change; string lists are sets.
fn apply(base: &Value, change: &Value) -> Value {
    if let Some(value) = change.get("$set") {
        return value.clone();
    }
    if let Some(add) = change.get("$add") {
        let mut set: BTreeSet<String> = base
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        for removed in change["$remove"].as_array().unwrap() {
            set.remove(removed.as_str().unwrap());
        }
        set.extend(
            add.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_owned()),
        );
        return Value::Array(set.into_iter().map(Value::String).collect());
    }
    let mut out = base.as_object().cloned().unwrap_or_default();
    for removed in change
        .get("$removed")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        out.remove(removed.as_str().unwrap());
    }
    for (key, item) in change.as_object().unwrap() {
        if key != "$removed" {
            let next = apply(base.get(key).unwrap_or(&Value::Null), item);
            out.insert(key.clone(), next);
        }
    }
    Value::Object(out)
}

/// Converts a binding member name such as `ImageView2DOn3DImage` to the Vulkan
/// snake-case field name `image_view2_d_on3_d_image`.
fn snake(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut out = String::new();
    for (i, c) in chars.iter().enumerate() {
        if c.is_ascii_uppercase() && i > 0 {
            let previous = chars[i - 1];
            let next_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if previous.is_ascii_lowercase()
                || previous.is_ascii_digit()
                || (previous.is_ascii_uppercase() && next_lower)
            {
                out.push('_');
            }
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

fn number(v: &Value, key: &str) -> u64 {
    v[key].as_u64().unwrap_or_else(|| panic!("{key}"))
}

fn flag(v: &Value, key: &str) -> bool {
    v[key].as_bool().unwrap_or_else(|| panic!("{key}"))
}

fn probe(input: &Value) -> Probe {
    let p = &input["properties"];
    let extensions: Vec<CString> = input["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| CString::new(e.as_str().unwrap()).unwrap())
        .collect();
    let has = |name: &CStr| extensions.iter().any(|e| e.as_c_str() == name);
    let mut features = Features::default();
    for name in input["features"].as_array().unwrap() {
        let field = snake(name.as_str().unwrap());
        // A feature structure is only queried when one of its extensions is present.
        let provided = Features::provided(&field, has);
        assert!(features.set(&field, provided), "unknown feature {field}");
    }
    // Vulkan 1.2 makes timeline semaphores mandatory.
    features.timeline_semaphore = true;
    let limits = vk::PhysicalDeviceLimits {
        min_storage_buffer_offset_alignment: number(p, "MinStorageBufferOffsetAlignment"),
        min_uniform_buffer_offset_alignment: number(p, "MinUniformBufferOffsetAlignment"),
        min_texel_buffer_offset_alignment: number(p, "MinTexelBufferOffsetAlignment"),
        framebuffer_color_sample_counts: vk::SampleCountFlags::from_raw(number(
            p,
            "FramebufferColorSampleCounts",
        ) as u32),
        framebuffer_depth_sample_counts: vk::SampleCountFlags::from_raw(number(
            p,
            "FramebufferDepthSampleCounts",
        ) as u32),
        framebuffer_stencil_sample_counts: vk::SampleCountFlags::from_raw(number(
            p,
            "FramebufferStencilSampleCounts",
        ) as u32),
        sub_texel_precision_bits: number(p, "SubTexelPrecisionBits") as u32,
        max_bound_descriptor_sets: number(p, "MaxBoundDescriptorSets") as u32,
        max_compute_shared_memory_size: number(p, "MaxComputeSharedMemorySize") as u32,
        max_sampler_anisotropy: p["MaxSamplerAnisotropy"].as_f64().unwrap() as f32,
        ..Default::default()
    };
    let formats = &input["formats"];
    let support = |entry: &Value| vk::FormatProperties {
        linear_tiling_features: vk::FormatFeatureFlags::empty(),
        optimal_tiling_features: vk::FormatFeatureFlags::from_raw(entry[0].as_u64().unwrap() as u32),
        buffer_features: vk::FormatFeatureFlags::from_raw(entry[1].as_u64().unwrap() as u32),
    };
    let formats = FormatSupport::new(|format| {
        support(
            formats["overrides"]
                .get(format.as_raw().to_string())
                .unwrap_or(&formats["default"]),
        )
    });
    Probe {
        name: p["DeviceName"].as_str().unwrap().to_owned(),
        device_type: vk::PhysicalDeviceType::OTHER,
        vendor_id: number(p, "VendorID") as u32,
        device_id: number(p, "DeviceID") as u32,
        api_version: number(p, "ApiVersion") as u32,
        driver_version: number(p, "DriverVersion") as u32,
        driver: has(c"VK_KHR_driver_properties").then(|| {
            (
                vk::DriverId::from_raw(number(p, "DriverID") as i32),
                p["DriverInfo"].as_str().unwrap().to_owned(),
            )
        }),
        device_uuid: [0; vk::UUID_SIZE],
        driver_uuid: [0; vk::UUID_SIZE],
        features,
        limits,
        sparse: vk::PhysicalDeviceSparseProperties::default(),
        properties: Properties {
            subgroup_size: number(p, "SubgroupSize") as u32,
            subgroup_stages: vk::ShaderStageFlags::empty(),
            subgroup_operations: vk::SubgroupFeatureFlags::empty(),
            subgroup_size_control: Default::default(),
            float_controls: Default::default(),
            max_custom_border_color_samplers: 4096,
            vertex_divisor_revision: 3,
            quad_divergent_implicit_lod: flag(p, "QuadDivergentImplicitLod"),
            advanced_blend: AdvancedBlend {
                correlated_overlap: flag(p, "AdvancedBlendCorrelatedOverlap"),
                non_premultiplied_src_color: flag(p, "AdvancedBlendNonPremultipliedSrcColor"),
                non_premultiplied_dst_color: flag(p, "AdvancedBlendNonPremultipliedDstColor"),
            },
            transform_feedback_queries: flag(p, "TransformFeedbackQueries"),
            max_push_descriptors: number(p, "MaxPushDescriptors") as u32,
            min_vertex_input_binding_stride_alignment: number(
                p,
                "MinVertexInputBindingStrideAlignment",
            ) as u32,
            sample_location_sample_counts: vk::SampleCountFlags::from_raw(number(
                p,
                "SampleLocationSampleCounts",
            ) as u32),
            shading_rate_tile: None,
            mesh_shader: Default::default(),
            guest_memory_imports: Default::default(),
            descriptor_buffer: Default::default(),
            texel_buffer_alignment: Default::default(),
        },
        cooperative_matrices: Default::default(),
        heaps: input["heaps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| vk::MemoryHeap {
                size: h[0].as_u64().unwrap(),
                flags: vk::MemoryHeapFlags::from_raw(h[1].as_u64().unwrap() as u32),
            })
            .collect(),
        drm_node: None,
        pci_address: None,
        queue_families: vec![QueueFamily {
            flags: vk::QueueFlags::from_raw(number(input, "queue_flags") as u32),
            count: 1,
            present: true,
        }],
        formats,
        extensions,
        errors: Vec::new(),
    }
}

const LINUX: Platform = Platform { windows: false };

fn format_named(name: &str) -> Format {
    *Format::ALL
        .iter()
        .find(|f| format!("{f:?}") == name)
        .unwrap_or_else(|| panic!("format {name}"))
}

/// Recorded enabled features that selection admits only when supported.
const RECORDED_UNCHECKED_FEATURES: [&str; 2] =
    ["index_type_uint8", "fragment_shader_pixel_interlock"];
/// Recorded enabled features that jinnxd has no use for and does not enable.
const RECORDED_UNUSED_FEATURES: [&str; 1] = ["pipeline_statistics_query"];

/// Missing features and extensions that reject selection. Other dynamic-state
/// features can be omitted under `shaderObject` (see the module docs).
const REQUIRED_INPUTS: [&str; 3] = [
    "without-ShaderObject",
    "without-DynamicRendering",
    "without-VK_EXT_shader_object",
];

#[test]
fn selection_matches_recorded_device_derivation() {
    let recording = recording();
    let cases = &recording[1..];
    for case in cases {
        let input = &case["input"];
        let id = input["id"].as_str().unwrap();
        let probe = probe(input);
        let selection = select(
            &probe,
            LINUX,
            None,
            QueueSetting::Default,
            &DeviceSettings::default(),
        );
        let recorded_shader_objects = flag(&case["renderer"], "UseShaderObjects");
        let selection = match selection {
            Err(missing) => {
                assert!(REQUIRED_INPUTS.contains(&id), "{id}: rejected {missing:?}");
                assert!(!recorded_shader_objects, "{id}");
                let removed = id.strip_prefix("without-").unwrap();
                let expected = if removed.starts_with("VK_") {
                    removed.to_owned()
                } else {
                    format!("{} feature", vulkan_name(&snake(removed)))
                };
                assert_eq!(missing, [expected], "{id}");
                continue;
            }
            Ok(selection) => selection,
        };
        if recorded_shader_objects {
            compare_creation(id, case, &probe, &selection);
        } else {
            // Without recorded shader-object creation, check directly that
            // selection leaves the removed item disabled.
            assert!(selection.enabled.shader_object, "{id}");
            let removed = id.strip_prefix("without-").unwrap();
            if removed.starts_with("VK_") {
                assert!(
                    selection
                        .extensions
                        .iter()
                        .all(|e| e.to_str().unwrap() != removed),
                    "{id}"
                );
            } else {
                let field = snake(removed);
                assert!(
                    selection.enabled.iter().any(|(n, on)| n == field && !on),
                    "{id}"
                );
            }
        }
        compare_capabilities(id, case, &probe, &selection.capabilities);
        let info = &case["hardware_info"];
        assert_eq!(
            selection.hardware,
            HardwareInfo {
                vendor: info["GpuVendor"].as_str().unwrap().to_owned(),
                model: info["GpuModel"].as_str().unwrap().to_owned(),
                driver: info["GpuDriver"].as_str().unwrap().to_owned(),
                driver_version: info["GpuDriverVersion"].as_str().unwrap().to_owned(),
            },
            "{id}"
        );
        if case.get("texture_formats").is_some() {
            compare_formats(id, case, &probe.formats);
        }
    }
}

/// Dynamic-state features admitted independently of other optional features.
fn is_dynamic_state_feature(name: &str) -> bool {
    name.starts_with("extended_dynamic_state")
        || matches!(
            name,
            "vertex_input_dynamic_state" | "depth_clip_enable" | "bresenham_lines"
        )
}
const DYNAMIC_STATE_EXTENSIONS: [&str; 8] = [
    "VK_KHR_dynamic_rendering",
    "VK_EXT_extended_dynamic_state2",
    "VK_EXT_extended_dynamic_state3",
    "VK_EXT_provoking_vertex",
    "VK_EXT_vertex_input_dynamic_state",
    "VK_EXT_depth_clip_enable",
    "VK_EXT_line_rasterization",
    "VK_EXT_sample_locations",
];

fn compare_creation(id: &str, case: &Value, probe: &Probe, selection: &Selection) {
    let created = &case["created"];
    let c = &selection.capabilities;
    let has = |name: &str| probe.extensions.iter().any(|e| e.to_str().unwrap() == name);
    // Headless selection has no swapchain. Selection enables guest memory
    // import extensions only with device addresses, and the recorded
    // devices report no bufferDeviceAddress feature.
    let mut recorded: BTreeSet<_> = created["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e.as_str().unwrap())
        .filter(|e| {
            !["VK_KHR_swapchain", "VK_EXT_external_memory_host"].contains(e)
                && !DYNAMIC_STATE_EXTENSIONS.contains(e)
        })
        .collect();
    for (name, enabled) in [
        ("VK_KHR_dynamic_rendering", has("VK_KHR_dynamic_rendering")),
        (
            "VK_EXT_calibrated_timestamps",
            has("VK_EXT_calibrated_timestamps"),
        ),
        (
            "VK_EXT_extended_dynamic_state2",
            has("VK_EXT_extended_dynamic_state2"),
        ),
        (
            "VK_EXT_extended_dynamic_state3",
            has("VK_EXT_extended_dynamic_state3"),
        ),
        (
            "VK_EXT_vertex_input_dynamic_state",
            has("VK_EXT_vertex_input_dynamic_state"),
        ),
        (
            "VK_EXT_provoking_vertex",
            selection.enabled.provoking_vertex_last,
        ),
        ("VK_EXT_depth_clip_enable", c.depth_clip_enable),
        ("VK_EXT_line_rasterization", c.bresenham_lines),
        ("VK_EXT_sample_locations", c.sample_locations.is_some()),
        ("VK_EXT_memory_budget", has("VK_EXT_memory_budget")),
        (
            "VK_EXT_descriptor_buffer",
            selection.enabled.descriptor_buffer,
        ),
    ] {
        if enabled {
            recorded.insert(name);
        }
    }
    // Omit recorded extension names when their required Vulkan 1.2
    // features are disabled.
    if !selection.enabled.draw_indirect_count {
        recorded.remove("VK_KHR_draw_indirect_count");
    }
    if !selection.enabled.descriptor_indexing {
        recorded.remove("VK_EXT_descriptor_indexing");
    }
    let rust: BTreeSet<_> = selection
        .extensions
        .iter()
        .map(|e| e.to_str().unwrap())
        .collect();
    assert_eq!(rust, recorded, "{id}: enabled extensions");

    let supported: BTreeSet<_> = probe.features.iter().filter(|f| f.1).map(|f| f.0).collect();
    let mut expected = BTreeSet::new();
    for name in created["features"].as_array().unwrap() {
        let field = snake(name.as_str().unwrap());
        if is_dynamic_state_feature(&field) || RECORDED_UNUSED_FEATURES.contains(&field.as_str()) {
            continue;
        }
        if supported.contains(field.as_str()) {
            expected.insert(field);
        } else {
            assert!(
                RECORDED_UNCHECKED_FEATURES.contains(&field.as_str()),
                "{id}: {field}"
            );
        }
    }
    for (name, _) in probe.features.iter().filter(|f| f.1) {
        let enabled = match name {
            "depth_clip_enable" => c.depth_clip_enable,
            "bresenham_lines" => c.bresenham_lines,
            _ => true,
        };
        if is_dynamic_state_feature(name) && enabled {
            expected.insert(name.to_owned());
        }
    }
    // These reported capabilities require enabled features.
    for (field, reported) in [
        ("texture_compression_astc_ldr", c.astc),
        ("sparse_binding", c.sparse_buffer),
        ("sparse_residency_aliased", c.sparse_buffer),
        ("sparse_residency_buffer", c.address_segments),
        ("sparse_residency_image2_d", c.sparse_resident_images),
        ("shader_output_layer", c.layer_vertex_tessellation),
        (
            "shader_output_viewport_index",
            c.viewport_index_vertex_tessellation,
        ),
        ("shader_int8", c.shader_int8),
        ("depth_bounds", probe.features.depth_bounds),
        (
            "provoking_vertex_last",
            selection.enabled.provoking_vertex_last,
        ),
        // Sparse binds, the compute queue and the host driver's submissions
        // signal timelines: enabled wherever supported.
        (
            "timeline_semaphore",
            probe
                .features
                .iter()
                .any(|f| f.0 == "timeline_semaphore" && f.1),
        ),
        (
            "buffer_device_address",
            probe.features.buffer_device_address && probe.features.shader_int64,
        ),
        ("synchronization2", probe.features.synchronization2),
    ] {
        if reported {
            expected.insert(field.to_owned());
        }
    }
    let rust: BTreeSet<_> = selection
        .enabled
        .iter()
        .filter(|f| f.1)
        .map(|f| f.0.to_owned())
        .collect();
    assert_eq!(rust, expected, "{id}: enabled features");
    assert_eq!(number(created, "queue_count"), 1, "{id}");
    assert_eq!(
        c.logic_op,
        created["features"]
            .as_array()
            .unwrap()
            .contains(&"LogicOp".into()),
        "{id}"
    );
    assert_eq!(
        c.depth_clamp,
        created["features"]
            .as_array()
            .unwrap()
            .contains(&"DepthClamp".into()),
        "{id}"
    );
}

fn compare_capabilities(id: &str, case: &Value, probe: &Probe, c: &Capabilities) {
    let hw = &case["hardware"];
    let gal = &case["capabilities"];
    let r = &case["renderer"];
    let flags = &case["feature_flags"];
    let s = &probe.features;
    let b = |v: &Value, key: &str| flag(v, key);
    let checks: Vec<(&str, bool, bool)> = vec![
        // An advertised extension also needs its enabled feature.
        (
            "SupportsIndexTypeUint8",
            c.index_type_uint8,
            b(hw, "SupportsIndexTypeUint8") && s.index_type_uint8,
        ),
        (
            "SupportsFragmentShaderInterlock",
            c.fragment_shader_interlock,
            b(hw, "SupportsFragmentShaderInterlock") && s.fragment_shader_pixel_interlock,
        ),
        (
            "SupportsTransformFeedback",
            c.transform_feedback,
            b(hw, "SupportsTransformFeedback") && s.transform_feedback,
        ),
        (
            "SupportsTransformFeedbackQueries",
            c.transform_feedback_queries,
            b(hw, "SupportsTransformFeedbackQueries") && s.transform_feedback,
        ),
        (
            "SupportsCustomBorderColor",
            c.custom_border_color,
            b(hw, "SupportsCustomBorderColor"),
        ),
        (
            "SupportsBlendEquationAdvanced",
            c.advanced_blend.is_some(),
            b(hw, "SupportsBlendEquationAdvanced"),
        ),
        (
            "SupportsBlendEquationAdvancedCorrelatedOverlap",
            c.advanced_blend.is_some_and(|a| a.correlated_overlap),
            b(hw, "SupportsBlendEquationAdvancedCorrelatedOverlap"),
        ),
        (
            "SupportsBlendEquationAdvancedNonPreMultipliedSrcColor",
            c.advanced_blend
                .is_some_and(|a| a.non_premultiplied_src_color),
            b(hw, "SupportsBlendEquationAdvancedNonPreMultipliedSrcColor"),
        ),
        (
            "SupportsBlendEquationAdvancedNonPreMultipliedDstColor",
            c.advanced_blend
                .is_some_and(|a| a.non_premultiplied_dst_color),
            b(hw, "SupportsBlendEquationAdvancedNonPreMultipliedDstColor"),
        ),
        // Count draws require the enabled core feature.
        (
            "SupportsIndirectParameters",
            c.draw_indirect_count,
            s.draw_indirect_count,
        ),
        (
            "SupportsGeometryShaderPassthrough",
            c.geometry_shader_passthrough,
            b(hw, "SupportsGeometryShaderPassthrough"),
        ),
        (
            "SupportsShaderFloat64",
            c.shader_float64,
            b(hw, "SupportsShaderFloat64"),
        ),
        (
            "SupportsShaderInt8",
            c.shader_int8,
            b(hw, "SupportsShaderInt8"),
        ),
        (
            "SupportsShaderStencilExport",
            c.shader_stencil_export,
            b(hw, "SupportsShaderStencilExport"),
        ),
        (
            "SupportsShaderStorageImageMultisample",
            c.storage_image_multisample,
            b(hw, "SupportsShaderStorageImageMultisample"),
        ),
        (
            "SupportsConditionalRendering",
            c.conditional_rendering,
            b(hw, "SupportsConditionalRendering"),
        ),
        (
            "SupportsMultiView",
            c.multi_viewport,
            b(hw, "SupportsMultiView"),
        ),
        (
            "SupportsNullDescriptors",
            c.null_descriptors,
            b(hw, "SupportsNullDescriptors"),
        ),
        (
            "SupportsPushDescriptors",
            c.max_push_descriptors.is_some(),
            b(hw, "SupportsPushDescriptors"),
        ),
        (
            "SupportsPrimitiveTopologyListRestart",
            c.primitive_restart_list,
            b(hw, "SupportsPrimitiveTopologyListRestart"),
        ),
        (
            "SupportsPrimitiveTopologyPatchListRestart",
            c.primitive_restart_patch_list,
            b(hw, "SupportsPrimitiveTopologyPatchListRestart"),
        ),
        (
            "SupportsPreciseOcclusionQueries",
            c.precise_occlusion_queries,
            b(hw, "SupportsPreciseOcclusionQueries"),
        ),
        (
            "SupportsGeometryShader",
            c.geometry_shaders,
            b(hw, "SupportsGeometryShader"),
        ),
        (
            "SupportsTessellationShader",
            c.tessellation_shaders,
            b(hw, "SupportsTessellationShader"),
        ),
        (
            "SupportsViewportArray2",
            c.viewport_mask,
            b(hw, "SupportsViewportArray2"),
        ),
        (
            "SupportsDepthClipControl",
            c.depth_clip_control,
            b(hw, "SupportsDepthClipControl"),
        ),
        (
            "SupportsAttachmentFeedbackLoop",
            c.attachment_feedback_loop,
            b(hw, "SupportsAttachmentFeedbackLoop"),
        ),
        (
            "SupportsDynamicAttachmentFeedbackLoop",
            c.dynamic_attachment_feedback_loop,
            b(hw, "SupportsDynamicAttachmentFeedbackLoop"),
        ),
        ("IsAmdWindows", c.quirks.amd_windows, b(r, "IsAmdWindows")),
        (
            "IsIntelWindows",
            c.quirks.intel_windows,
            b(r, "IsIntelWindows"),
        ),
        ("IsIntelLinux", c.quirks.intel_linux, b(r, "IsIntelLinux")),
        ("IsAmdGcn", c.quirks.amd_gcn, b(r, "IsAmdGcn")),
        ("IsAmdRdna3", c.quirks.amd_rdna3, b(r, "IsAmdRdna3")),
        (
            "IsNvidiaPreTuring",
            c.quirks.nvidia_pre_turing,
            b(r, "IsNvidiaPreTuring"),
        ),
        ("IsIntelArc", c.quirks.intel_arc, b(r, "IsIntelArc")),
        (
            "IsQualcommProprietary",
            c.quirks.qualcomm_proprietary,
            b(r, "IsQualcommProprietary"),
        ),
        (
            "SupportsQuadDivergentImplicitLod",
            c.quad_divergent_implicit_lod,
            b(r, "SupportsQuadDivergentImplicitLod"),
        ),
        (
            "SupportsVertexAttributeDivisor",
            c.vertex_attribute_divisor,
            b(r, "SupportsVertexAttributeDivisor"),
        ),
        (
            "SupportsFillModeNonSolid",
            c.fill_mode_non_solid,
            b(r, "SupportsFillModeNonSolid"),
        ),
        (
            "DepthBiasControl",
            c.depth_bias_control,
            b(r, "DepthBiasControl"),
        ),
        ("DepthBiasExact", c.depth_bias_exact, b(r, "DepthBiasExact")),
        (
            "DeviceQuadControl",
            c.quad_control,
            b(flags, "DeviceQuadControl"),
        ),
        (
            "SupportsAstcCompression",
            c.astc,
            b(gal, "SupportsAstcCompression"),
        ),
        (
            "SupportsBc123Compression",
            c.bc123,
            b(gal, "SupportsBc123Compression"),
        ),
        (
            "SupportsBc45Compression",
            c.bc45,
            b(gal, "SupportsBc45Compression"),
        ),
        (
            "SupportsBc67Compression",
            c.bc67,
            b(gal, "SupportsBc67Compression"),
        ),
        (
            "SupportsEtc2Compression",
            c.etc2,
            b(gal, "SupportsEtc2Compression"),
        ),
        (
            "Supports5BitComponentFormat",
            c.five_bit_formats,
            b(gal, "Supports5BitComponentFormat"),
        ),
        (
            "SupportsR4G4B4A4Format",
            c.r4g4b4a4,
            b(gal, "SupportsR4G4B4A4Format"),
        ),
        (
            "SupportsScaledVertexFormats",
            c.scaled_vertex_formats,
            b(gal, "SupportsScaledVertexFormats"),
        ),
        (
            "SupportsSparseBuffer",
            c.sparse_buffer,
            // Sparse buffers are aliased, which needs sparseResidencyAliased.
            b(gal, "SupportsSparseBuffer") && s.sparse_residency_aliased,
        ),
        (
            "SupportsCubemapView",
            c.cubemap_view,
            b(gal, "SupportsCubemapView"),
        ),
        (
            "SupportsImageLoadFormatted",
            c.image_load_formatted,
            b(gal, "SupportsImageLoadFormatted"),
        ),
        (
            "SupportsLayerVertexTessellation",
            c.layer_vertex_tessellation,
            b(gal, "SupportsLayerVertexTessellation"),
        ),
        (
            "SupportsViewportIndexVertexTessellation",
            c.viewport_index_vertex_tessellation,
            b(gal, "SupportsViewportIndexVertexTessellation"),
        ),
        (
            "SupportsShaderNonUniformIndexing",
            c.shader_non_uniform_indexing,
            b(gal, "SupportsShaderNonUniformIndexing"),
        ),
        (
            "SupportsTextureGatherOffsets",
            c.texture_gather_offsets,
            b(gal, "SupportsTextureGatherOffsets"),
        ),
        (
            "SupportsVertexStoreAndAtomics",
            c.vertex_store_and_atomics,
            b(gal, "SupportsVertexStoreAndAtomics"),
        ),
    ];
    for (name, rust, recorded) in checks {
        assert_eq!(rust, recorded, "{id}: {name}");
    }
    // Selection gates dynamic state on the features its values need.
    // Compare recorded state where shader objects and the matching bit exist.
    let has = |name: &CStr| probe.extensions.iter().any(|e| e.as_c_str() == name);
    let shader_objects = b(r, "UseShaderObjects");
    if has(c"VK_KHR_draw_indirect_count") && s.draw_indirect_count {
        assert_eq!(
            c.draw_indirect_count,
            b(hw, "SupportsIndirectParameters"),
            "{id}"
        );
    }
    for (name, rust, rule, recorded, bit) in [
        (
            "SampleLocations",
            c.sample_locations.is_some(),
            has(c"VK_EXT_sample_locations"),
            b(r, "SampleLocations"),
            s.extended_dynamic_state3_sample_locations_enable || !shader_objects,
        ),
        (
            "DeviceDynamicDepthClipEnable",
            c.depth_clip_enable,
            has(c"VK_EXT_depth_clip_enable") && s.depth_clip_enable,
            b(flags, "DeviceDynamicDepthClipEnable"),
            s.extended_dynamic_state3_depth_clip_enable && shader_objects,
        ),
        (
            "DeviceBresenhamLines",
            c.bresenham_lines,
            has(c"VK_EXT_line_rasterization") && s.bresenham_lines,
            b(flags, "DeviceBresenhamLines"),
            s.extended_dynamic_state3_line_rasterization_mode || !shader_objects,
        ),
    ] {
        assert_eq!(rust, rule, "{id}: {name}");
        if bit {
            assert_eq!(rust, recorded, "{id}: {name}");
        }
    }
    if b(r, "SampleLocations") {
        assert_eq!(
            c.sample_locations.map(|s| u64::from(s.as_raw())),
            Some(number(r, "_sampleLocationSampleCounts")),
            "{id}"
        );
    }
    let numbers: Vec<(&str, u64, u64)> = vec![
        (
            "MaxPushDescriptors",
            c.max_push_descriptors.unwrap_or(0).into(),
            number(hw, "MaxPushDescriptors"),
        ),
        (
            "SubgroupSize",
            c.subgroups.size.into(),
            number(hw, "SubgroupSize"),
        ),
        (
            "SupportedSampleCounts",
            c.sample_counts.as_raw().into(),
            number(hw, "SupportedSampleCounts"),
        ),
        (
            "VertexBufferAlignment",
            c.vertex_buffer_alignment.into(),
            number(hw, "VertexBufferAlignment"),
        ),
        (
            "SubTexelPrecisionBits",
            c.sub_texel_precision_bits.into(),
            number(hw, "SubTexelPrecisionBits"),
        ),
        (
            "MinResourceAlignment",
            c.min_resource_alignment,
            number(hw, "MinResourceAlignment"),
        ),
        (
            "MaximumComputeSharedMemorySize",
            c.max_compute_shared_memory.into(),
            number(gal, "MaximumComputeSharedMemorySize"),
        ),
        (
            "MaximumSupportedAnisotropy",
            c.max_anisotropy.into(),
            number(gal, "MaximumSupportedAnisotropy"),
        ),
        (
            "ShaderSubgroupSize",
            c.subgroups.size.into(),
            number(gal, "ShaderSubgroupSize"),
        ),
        (
            "StorageBufferOffsetAlignment",
            c.storage_buffer_offset_alignment,
            number(gal, "StorageBufferOffsetAlignment"),
        ),
        (
            "TextureBufferOffsetAlignment",
            c.texel_buffer_offset_alignment,
            number(gal, "TextureBufferOffsetAlignment"),
        ),
        (
            "GatherBiasPrecision",
            c.gather_bias_precision.into(),
            number(gal, "GatherBiasPrecision"),
        ),
        (
            "MaximumGpuMemory",
            c.device_memory,
            number(gal, "MaximumGpuMemory"),
        ),
    ];
    for (name, rust, recorded) in numbers {
        assert_eq!(rust, recorded, "{id}: {name}");
    }
    let portability = number(hw, "PortabilitySubset");
    assert_eq!(
        c.portability,
        Portability {
            triangle_fans: portability & 1 == 0,
            point_polygons: portability & 2 == 0,
            image_view_2d_on_3d: portability & 4 == 0,
            sampler_lod_bias: portability & 8 == 0,
        },
        "{id}"
    );
    let memory = match gal["MemoryType"].as_str().unwrap() {
        "UnifiedMemory" => MemoryType::Unified,
        "DedicatedMemory" => MemoryType::Dedicated,
        "DedicatedMemorySlowStorage" => MemoryType::DedicatedSlowStorage,
        other => panic!("{other}"),
    };
    assert_eq!(c.memory, memory, "{id}");
    assert_eq!(
        format!("{:?}", c.vendor).to_lowercase(),
        r["Vendor"].as_str().unwrap().to_lowercase(),
        "{id}"
    );

    let host = c.shader_host();
    let host_checks: Vec<(&str, bool, bool)> = vec![
        (
            "ReduceShaderPrecision",
            host.reduced_precision,
            b(gal, "ReduceShaderPrecision"),
        ),
        (
            "HasFrontFacingBug",
            host.front_facing_bug,
            b(gal, "HasFrontFacingBug"),
        ),
        (
            "HasVectorIndexingBug",
            host.vector_indexing_bug,
            b(gal, "HasVectorIndexingBug"),
        ),
        (
            "SupportsBgraFormat",
            host.bgra_formats,
            b(gal, "SupportsBgraFormat"),
        ),
        (
            "SupportsFragmentShaderInterlock",
            host.fragment_shader_interlock,
            c.fragment_shader_interlock,
        ),
        (
            "SupportsFragmentShaderOrderingIntel",
            host.fragment_shader_ordering_intel,
            b(gal, "SupportsFragmentShaderOrderingIntel"),
        ),
        (
            "SupportsGeometryShader",
            host.geometry_shaders,
            b(gal, "SupportsGeometryShader"),
        ),
        (
            "SupportsGeometryShaderPassthrough",
            host.geometry_shader_passthrough,
            b(gal, "SupportsGeometryShaderPassthrough"),
        ),
        (
            "SupportsImageLoadFormatted",
            host.image_load_formatted,
            b(gal, "SupportsImageLoadFormatted"),
        ),
        (
            "SupportsLayerVertexTessellation",
            host.layer_vertex_tessellation,
            b(gal, "SupportsLayerVertexTessellation"),
        ),
        (
            "SupportsNonConstantTextureOffset",
            host.non_constant_texture_offset,
            b(gal, "SupportsNonConstantTextureOffset"),
        ),
        (
            "SupportsScaledVertexFormats",
            host.scaled_vertex_formats,
            b(gal, "SupportsScaledVertexFormats"),
        ),
        (
            "SupportsSeparateSampler",
            host.separate_samplers,
            b(gal, "SupportsSeparateSampler"),
        ),
        (
            "SupportsShaderBallot",
            host.shader_ballot,
            b(gal, "SupportsShaderBallot"),
        ),
        (
            "SupportsQuadControl",
            host.quad_control,
            b(gal, "SupportsQuadControl"),
        ),
        (
            "SupportsQuadDivergentImplicitLod",
            host.quad_divergent_implicit_lod,
            b(gal, "SupportsQuadDivergentImplicitLod"),
        ),
        (
            "SupportsShaderFloat64",
            host.shader_float64,
            b(gal, "SupportsShaderFloat64"),
        ),
        (
            "SupportsShaderNonUniformIndexing",
            host.shader_non_uniform_indexing,
            b(gal, "SupportsShaderNonUniformIndexing"),
        ),
        (
            "SupportsSnormBufferTextureFormat",
            host.snorm_buffer_texture_formats,
            b(gal, "SupportsSnormBufferTextureFormat"),
        ),
        (
            "SupportsTextureGatherOffsets",
            host.texture_gather_offsets,
            b(gal, "SupportsTextureGatherOffsets"),
        ),
        (
            "SupportsTextureShadowLod",
            host.texture_shadow_lod,
            b(gal, "SupportsTextureShadowLod"),
        ),
        (
            "SupportsTransformFeedback",
            host.transform_feedback,
            b(gal, "SupportsTransformFeedback") && s.transform_feedback,
        ),
        (
            "SupportsViewportIndexVertexTessellation",
            host.viewport_index_vertex_tessellation,
            b(gal, "SupportsViewportIndexVertexTessellation"),
        ),
        (
            "SupportsViewportMask",
            host.viewport_mask,
            b(gal, "SupportsViewportMask"),
        ),
        (
            "SupportsDepthClipControl",
            host.depth_clip_control,
            b(gal, "SupportsDepthClipControl"),
        ),
        (
            "SupportsVertexStoreAndAtomics",
            host.vertex_store_and_atomics,
            b(gal, "SupportsVertexStoreAndAtomics"),
        ),
    ];
    for (name, rust, recorded) in host_checks {
        assert_eq!(rust, recorded, "{id}: host {name}");
    }
    // Interlock requires its enabled feature as well as its extension.
    assert_eq!(
        b(gal, "SupportsFragmentShaderInterlock") && s.fragment_shader_pixel_interlock,
        host.fragment_shader_interlock,
        "{id}"
    );
    assert_eq!(
        u64::from(host.gather_bias_precision),
        number(gal, "GatherBiasPrecision"),
        "{id}"
    );
    assert_eq!(
        u64::from(host.subgroup_size),
        number(gal, "ShaderSubgroupSize"),
        "{id}"
    );
    assert_eq!(
        u64::from(host.storage_buffer_offset_alignment),
        number(gal, "StorageBufferOffsetAlignment"),
        "{id}"
    );
}

fn compare_formats(id: &str, case: &Value, formats: &FormatSupport) {
    let texture = case["texture_formats"].as_object().unwrap();
    let vertex = case["vertex_formats"].as_object().unwrap();
    assert_eq!(texture.len(), Format::ALL.len(), "{id}");
    for (name, recorded) in texture {
        let format = format_named(name);
        for (storage, recorded) in [(false, &recorded[0]), (true, &recorded[1])] {
            let recorded = vk::Format::from_raw(recorded.as_i64().unwrap() as i32);
            match formats.texture(format, storage) {
                Some(rust) => assert_eq!(rust, recorded, "{id}: {name} storage {storage}"),
                // Unsupported selections retain only the format-table mapping here.
                None => assert_eq!(format.vulkan(), recorded, "{id}: {name} storage {storage}"),
            }
        }
    }
    for (name, recorded) in vertex {
        let format = format_named(name);
        let recorded = vk::Format::from_raw(recorded.as_i64().unwrap() as i32);
        match formats.vertex(format) {
            Some(rust) => assert_eq!(rust, recorded, "{id}: vertex {name}"),
            None => assert_eq!(format.vulkan(), recorded, "{id}: vertex {name}"),
        }
    }
}

#[test]
fn format_table_matches_recording() {
    let recording = recording();
    let table = recording[0]["formats"].as_array().unwrap();
    let names: Vec<_> = Format::ALL.iter().map(|f| format!("{f:?}")).collect();
    let recorded: Vec<_> = table.iter().map(|f| f["name"].as_str().unwrap()).collect();
    assert_eq!(names, recorded);
    for (format, entry) in Format::ALL.iter().zip(table) {
        assert_eq!(
            format.vulkan().as_raw(),
            entry["vulkan"].as_i64().unwrap() as i32,
            "{format:?}"
        );
    }
}

#[test]
fn vendor_driver_and_name_rules_match_recording() {
    let recording = recording();
    let s = &recording[0];
    for (id, names) in s["vendors"].as_object().unwrap() {
        let id: u32 = id.parse().unwrap();
        assert_eq!(
            format!("{:?}", Vendor::from_id(id)).to_lowercase(),
            names[0].as_str().unwrap().to_lowercase(),
            "{id:#x}"
        );
        assert_eq!(
            vendor::vendor_name(id),
            names[1].as_str().unwrap(),
            "{id:#x}"
        );
    }
    // The recording supplies explicit driver names for IDs 1 through 26.
    for (id, name) in s["drivers"].as_object().unwrap() {
        let id: i32 = id.parse().unwrap();
        if (1..=26).contains(&id) {
            assert_eq!(
                vendor::driver_name(vk::DriverId::from_raw(id)),
                name.as_str().unwrap(),
                "{id}"
            );
        }
    }
    for entry in s["driver_versions"].as_array().unwrap() {
        let (vendor, raw) = (
            entry[0].as_u64().unwrap() as u32,
            entry[1].as_u64().unwrap() as u32,
        );
        assert_eq!(
            vendor::driver_version(vendor, raw, false),
            entry[2].as_str().unwrap()
        );
    }
    for entry in s["gather_bias_precision"].as_array().unwrap() {
        let vendor = match entry[0].as_str().unwrap() {
            "Amd" => Vendor::Amd,
            "Intel" => Vendor::Intel,
            "Nvidia" => Vendor::Nvidia,
            "Qualcomm" => Vendor::Qualcomm,
            _ => Vendor::Unknown,
        };
        let platform = Platform {
            windows: entry[1].as_bool().unwrap(),
        };
        assert_eq!(
            gather_bias_precision(vendor, platform, 8),
            entry[2].as_u64().unwrap() as u32,
            "{entry}"
        );
    }
    for (name, expected) in s["names"].as_object().unwrap() {
        assert_eq!(vendor::amd_gcn(name), flag(expected, "gcn"), "{name:?} gcn");
        assert_eq!(
            vendor::amd_rdna3(name),
            flag(expected, "rdna3"),
            "{name:?} rdna3"
        );
        let model = expected["nvidia_number"]
            .as_str()
            .map(|n| n.parse().unwrap());
        assert_eq!(vendor::nvidia_model(name), model, "{name:?} nvidia");
        let mut uuid = [0u8; vk::UUID_SIZE];
        if name.len() <= uuid.len() {
            uuid[..name.len()].copy_from_slice(name.as_bytes());
            assert_eq!(
                vendor::intel_windows_driver_version(&uuid).is_some(),
                flag(expected, "intel_windows_driver"),
                "{name:?} driver"
            );
        }
    }
}

#[test]
fn selected_core_robustness_is_nvidia_only() {
    for vendor_id in [0x10de, 0x1002, 0x8086, 0xffff] {
        let mut device = case("full");
        device.vendor_id = vendor_id;
        device.features.robust_buffer_access = true;
        for platform in [LINUX, Platform { windows: true }] {
            let selection = select(
                &device,
                platform,
                None,
                QueueSetting::Default,
                &DeviceSettings::default(),
            )
            .unwrap();
            let expected = vendor_id == 0x10de;
            assert_eq!(selection.enabled.robust_buffer_access, expected);
            assert_eq!(selection.enabled.core().robust_buffer_access != 0, expected);
        }
    }
}

fn full() -> Probe {
    probe(&recording()[1]["input"])
}

#[test]
fn presentation_uses_maintenance_only_when_offered() {
    let mut device = full();
    device.queue_families[0].present = false;
    let missing = select(
        &device,
        LINUX,
        Some(&SwapchainMaintenance::FORMS),
        QueueSetting::Default,
        &DeviceSettings::default(),
    )
    .unwrap_err();
    assert_eq!(missing, ["graphics/compute/present queue"]);

    let khr = c"VK_KHR_swapchain_maintenance1";
    let ext = c"VK_EXT_swapchain_maintenance1";
    let without_maintenance = |device: &Probe, surface_forms: &[SwapchainMaintenance]| {
        let selection = select(
            device,
            LINUX,
            Some(surface_forms),
            QueueSetting::Default,
            &DeviceSettings::default(),
        )
        .unwrap();
        assert!(!selection.enabled.swapchain_maintenance1);
        assert_eq!(selection.swapchain_maintenance, None);
        assert!(selection.extensions.contains(&PRESENTATION_EXTENSION));
        assert!(!selection.extensions.contains(&khr));
        assert!(!selection.extensions.contains(&ext));
    };
    let mut device = full();
    without_maintenance(&device, &SwapchainMaintenance::FORMS);
    // An offered form without its feature is not enabled.
    device.extensions.push(khr.to_owned());
    device.features.swapchain_maintenance1 = false;
    without_maintenance(&device, &SwapchainMaintenance::FORMS);
    device.features.swapchain_maintenance1 = true;
    // A form whose surface extension the instance lacks is not enabled.
    use SwapchainMaintenance::{Ext, Khr};
    without_maintenance(&device, &[Ext]);
    device.extensions.pop();
    // A device that offers both forms uses the KHR form and enables only it,
    // unless the instance enabled only the EXT surface extension.
    for (offered, surface_forms, form) in [
        (&[khr][..], &[Khr, Ext][..], Khr),
        (&[khr, ext], &[Khr, Ext], Khr),
        (&[ext], &[Khr, Ext], Ext),
        (&[khr, ext], &[Ext], Ext),
    ] {
        let mut device = device.clone();
        device
            .extensions
            .extend(offered.iter().map(|&e| e.to_owned()));
        let selection = select(
            &device,
            LINUX,
            Some(surface_forms),
            QueueSetting::Default,
            &DeviceSettings::default(),
        )
        .unwrap();
        assert!(selection.enabled.swapchain_maintenance1);
        assert_eq!(selection.swapchain_maintenance, Some(form));
        let enabled: Vec<_> = [khr, ext]
            .into_iter()
            .filter(|e| selection.extensions.contains(e))
            .collect();
        assert_eq!(enabled, [form.device_extension()]);
    }
}

#[test]
fn rejection_lists_every_missing_requirement() {
    let mut device = full();
    device
        .errors
        .push("surface support query failed: ERROR_SURFACE_LOST_KHR".into());
    device.api_version = vk::make_api_version(0, 1, 2, 0);
    device
        .extensions
        .retain(|e| e.as_c_str() != c"VK_EXT_shader_object");
    device.features.dynamic_rendering = false;
    // Dynamic-state features are optional under shader objects.
    device.features.extended_dynamic_state3_color_write_mask = false;
    device.features.vertex_input_dynamic_state = false;
    device.queue_families[0].flags = vk::QueueFlags::GRAPHICS;
    assert_eq!(
        select(
            &device,
            LINUX,
            None,
            QueueSetting::Default,
            &DeviceSettings::default()
        )
        .unwrap_err(),
        [
            "surface support query failed: ERROR_SURFACE_LOST_KHR",
            "Vulkan 1.3",
            "VK_EXT_shader_object",
            "dynamicRendering feature",
            "graphics/compute queue",
        ]
    );
}

#[test]
fn queue_family_needs_graphics_compute_and_queues() {
    let mut device = full();
    device.queue_families = vec![
        QueueFamily {
            flags: vk::QueueFlags::COMPUTE,
            count: 1,
            present: true,
        },
        QueueFamily {
            flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
            count: 0,
            present: true,
        },
        QueueFamily {
            flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
            count: 1,
            present: false,
        },
        QueueFamily {
            flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
            count: 1,
            present: true,
        },
    ];
    assert_eq!(
        select(
            &device,
            LINUX,
            None,
            QueueSetting::Default,
            &DeviceSettings::default()
        )
        .unwrap()
        .family,
        2
    );
    assert_eq!(
        select(
            &device,
            LINUX,
            Some(&SwapchainMaintenance::FORMS),
            QueueSetting::Default,
            &DeviceSettings::default()
        )
        .unwrap()
        .family,
        3
    );
}

/// Side channels get a compute queue from a compute-only family with a
/// queue: by default only on RADV, and on any driver when forced; forced off,
/// none.
#[test]
fn compute_family_follows_the_driver_and_setting() {
    let mut device = full();
    device.features.timeline_semaphore = true;
    device.queue_families = vec![
        QueueFamily {
            flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
            count: 1,
            present: true,
        },
        QueueFamily {
            flags: vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
            count: 0,
            present: false,
        },
        QueueFamily {
            flags: vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
            count: 4,
            present: false,
        },
    ];
    let family = |device: &Probe, driver, setting| {
        let mut device = device.clone();
        device.driver = Some((driver, String::new()));
        select(&device, LINUX, None, setting, &DeviceSettings::default()).unwrap()
    };
    let radv = family(&device, vk::DriverId::MESA_RADV, QueueSetting::Default);
    assert_eq!(radv.compute_family, Some(2));
    let off = family(&device, vk::DriverId::MESA_RADV, QueueSetting::Off);
    assert_eq!(off.compute_family, None);
    for driver in [
        vk::DriverId::INTEL_OPEN_SOURCE_MESA,
        vk::DriverId::NVIDIA_PROPRIETARY,
    ] {
        assert_eq!(
            family(&device, driver, QueueSetting::Default).compute_family,
            None
        );
        assert_eq!(
            family(&device, driver, QueueSetting::On).compute_family,
            Some(2)
        );
    }
    device.queue_families.truncate(2);
    assert_eq!(
        family(&device, vk::DriverId::MESA_RADV, QueueSetting::On).compute_family,
        None
    );
}

fn case(id: &str) -> Probe {
    let recording = recording();
    let case = recording[1..]
        .iter()
        .find(|c| c["input"]["id"] == id)
        .unwrap_or_else(|| panic!("{id}"));
    probe(&case["input"])
}

/// The recording covers Linux. Check Windows-specific quirks, gather bias
/// and Intel driver-version decoding directly.
#[test]
fn windows_workarounds_follow_the_platform() {
    const WINDOWS: Platform = Platform { windows: true };
    for id in [
        "full",
        "nvidia-pascal",
        "intel-arc",
        "intel-igpu",
        "amd-gcn",
        "qualcomm",
        "profile-radv-navi22",
        "profile-lavapipe",
    ] {
        let device = case(id);
        let linux = select(
            &device,
            LINUX,
            None,
            QueueSetting::Default,
            &DeviceSettings::default(),
        )
        .unwrap();
        let windows = select(
            &device,
            WINDOWS,
            None,
            QueueSetting::Default,
            &DeviceSettings::default(),
        )
        .unwrap();
        let (l, w) = (linux.capabilities, windows.capabilities);
        let vendor = l.vendor;
        assert_eq!(w.quirks.amd_windows, vendor == Vendor::Amd, "{id}");
        assert_eq!(w.quirks.intel_windows, vendor == Vendor::Intel, "{id}");
        assert!(
            !w.quirks.intel_linux && !l.quirks.amd_windows && !l.quirks.intel_windows,
            "{id}"
        );
        assert_eq!(l.quirks.intel_linux, vendor == Vendor::Intel, "{id}");
        let bias = if matches!(vendor, Vendor::Intel | Vendor::Amd) {
            l.sub_texel_precision_bits
        } else {
            0
        };
        assert_eq!(w.gather_bias_precision, bias, "{id}");
        assert_eq!(
            w.shader_host().front_facing_bug,
            vendor == Vendor::Intel,
            "{id}"
        );
        // Everything else is platform-independent.
        let mut same = w;
        same.quirks = l.quirks;
        same.gather_bias_precision = l.gather_bias_precision;
        assert_eq!(same, l, "{id}");
        assert_eq!(windows.enabled, linux.enabled, "{id}");
        assert_eq!(windows.extensions, linux.extensions, "{id}");
        if vendor != Vendor::Intel {
            assert_eq!(windows.hardware, linux.hardware, "{id}");
        }
    }

    let mut intel = case("intel-arc");
    intel.driver = Some((vk::DriverId::INTEL_PROPRIETARY_WINDOWS, "unused".into()));
    intel.driver_uuid[..13].copy_from_slice(b"31.0.101.6559");
    intel.driver_version = (101 << 14) | 6559;
    // The Windows driver reports its build in the driver UUID.
    assert_eq!(
        select(
            &intel,
            WINDOWS,
            None,
            QueueSetting::Default,
            &DeviceSettings::default()
        )
        .unwrap()
        .hardware
        .driver_version,
        "31.0.101.6559"
    );
    assert_eq!(
        select(
            &intel,
            LINUX,
            None,
            QueueSetting::Default,
            &DeviceSettings::default()
        )
        .unwrap()
        .hardware
        .driver_version,
        "unused"
    );
    intel.driver = None;
    intel.driver_uuid = [0; vk::UUID_SIZE];
    assert_eq!(
        select(
            &intel,
            WINDOWS,
            None,
            QueueSetting::Default,
            &DeviceSettings::default()
        )
        .unwrap()
        .hardware
        .driver_version,
        "101.6559"
    );
    assert_eq!(
        select(
            &intel,
            LINUX,
            None,
            QueueSetting::Default,
            &DeviceSettings::default()
        )
        .unwrap()
        .hardware
        .driver_version,
        "0.405.2463"
    );
}

#[test]
fn preferred_device_is_used_only_when_compatible() {
    let discrete = vk::PhysicalDeviceType::DISCRETE_GPU;
    let integrated = vk::PhysicalDeviceType::INTEGRATED_GPU;
    let candidates: Vec<(_, _, Result<(), ()>)> = vec![
        ("0x10DE_0x1".into(), discrete, Err(())),
        ("0x1002_0x2".into(), discrete, Ok(())),
        ("0x8086_0x3".into(), integrated, Ok(())),
    ];
    assert_eq!(choose(&candidates, Some("0x8086_0x3")), Some(2));
    assert_eq!(choose(&candidates, Some("0x10DE_0x1")), Some(1));
    assert_eq!(choose(&candidates, Some("missing")), Some(1));
    assert_eq!(choose(&candidates, None), Some(1));
    assert_eq!(choose(&candidates[..1], None), None);
    assert_eq!(full().id(), "0x1002_0x73DF");
}

#[test]
fn automatic_selection_prefers_compatible_discrete_gpu() {
    let discrete = vk::PhysicalDeviceType::DISCRETE_GPU;
    let integrated = vk::PhysicalDeviceType::INTEGRATED_GPU;
    let mut candidates: Vec<(_, _, Result<(), ()>)> = vec![
        ("integrated".into(), integrated, Ok(())),
        ("discrete".into(), discrete, Ok(())),
    ];
    assert_eq!(choose(&candidates, None), Some(1));
    candidates.reverse();
    assert_eq!(choose(&candidates, None), Some(0));
    candidates[0].2 = Err(());
    assert_eq!(choose(&candidates, None), Some(1));
}

#[test]
fn native_features_are_enabled_only_when_reported() {
    let fields = [
        "alpha_to_one",
        "wide_lines",
        "multi_draw_indirect",
        "draw_indirect_first_instance",
        "shader_cull_distance",
        "shader_int16",
        "shader_int64",
        "sampler_mirror_clamp_to_edge",
        "sampler_filter_minmax",
    ];
    for field in fields {
        let mut p = full();
        for supported in [false, true] {
            assert!(p.features.set(field, supported));
            let selected = select(
                &p,
                LINUX,
                None,
                QueueSetting::Default,
                &DeviceSettings::default(),
            )
            .unwrap();
            assert_eq!(
                selected
                    .enabled
                    .iter()
                    .find(|(name, _)| *name == field)
                    .unwrap()
                    .1,
                supported,
                "{field}"
            );
            assert!(
                selected.enabled.iter().all(|(name, enabled)| !enabled
                    || p.features
                        .iter()
                        .any(|(n, supported)| n == name && supported)),
                "enabled unsupported feature for {field}"
            );
        }
    }
}

#[test]
fn storage_msaa_support_tracks_enabled_optional_feature() {
    let mut p = full();
    for supported in [false, true] {
        p.features.shader_storage_image_multisample = supported;
        let selected = select(
            &p,
            LINUX,
            None,
            QueueSetting::Default,
            &DeviceSettings::default(),
        )
        .unwrap();
        assert_eq!(selected.capabilities.storage_image_multisample, supported);
        assert_eq!(selected.enabled.shader_storage_image_multisample, supported);
        assert_eq!(
            selected.enabled.core().shader_storage_image_multisample != 0,
            supported
        );
    }
}

#[test]
fn promoted_extensions_require_enabled_core_features() {
    for (extension, field) in [
        (c"VK_KHR_draw_indirect_count", "draw_indirect_count"),
        (c"VK_EXT_descriptor_indexing", "descriptor_indexing"),
    ] {
        let mut p = full();
        assert!(p.extensions.iter().any(|e| e.as_c_str() == extension));
        for supported in [false, true] {
            assert!(p.features.set(field, supported));
            let selected = select(
                &p,
                LINUX,
                None,
                QueueSetting::Default,
                &DeviceSettings::default(),
            )
            .unwrap();
            assert_eq!(selected.extensions.contains(&extension), supported);
            assert_eq!(
                selected
                    .enabled
                    .iter()
                    .find(|(name, _)| *name == field)
                    .unwrap()
                    .1,
                supported
            );
        }
    }
}

#[test]
fn captured_gather_offset_range_follows_selected_device_limits() {
    let mut device = full();
    device.limits.min_texel_gather_offset = -16;
    device.limits.max_texel_gather_offset = 15;
    let selected = select(
        &device,
        LINUX,
        None,
        QueueSetting::Default,
        &DeviceSettings::default(),
    )
    .unwrap();
    assert_eq!(
        selected
            .capabilities
            .shader_host()
            .texture_gather_offset_range,
        [-16, 15]
    );
    device.limits.min_texel_gather_offset = -32;
    device.limits.max_texel_gather_offset = 31;
    let changed = select(
        &device,
        LINUX,
        None,
        QueueSetting::Default,
        &DeviceSettings::default(),
    )
    .unwrap();
    assert_ne!(
        selected.capabilities.shader_host(),
        changed.capabilities.shader_host()
    );
    assert_eq!(
        changed
            .capabilities
            .shader_host()
            .texture_gather_offset_range,
        [-32, 31]
    );
}

#[test]
fn required_subgroup_size_stages_follow_declared_control() {
    let mut device = full();
    device.features.subgroup_size_control = true;
    device.features.compute_full_subgroups = false;
    device.properties.subgroup_size = 32;
    device.properties.subgroup_size_control = probe::SubgroupSizeControl {
        min_subgroup_size: 16,
        max_subgroup_size: 32,
        max_compute_workgroup_subgroups: 32,
        required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::TASK_EXT
            | vk::ShaderStageFlags::MESH_EXT,
    };
    device.limits.max_compute_work_group_invocations = 1024;
    device
        .properties
        .mesh_shader
        .max_task_work_group_invocations = 1024;
    // A mesh workgroup larger than 32 subgroups of 32 cannot require the size.
    device
        .properties
        .mesh_shader
        .max_mesh_work_group_invocations = 2048;
    let selected = |device: &Probe| {
        select(
            device,
            LINUX,
            None,
            QueueSetting::Default,
            &DeviceSettings::default(),
        )
        .unwrap()
    };
    let control = selected(&device);
    assert_eq!(
        control.capabilities.subgroups.required_size_stages,
        vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::TASK_EXT
    );
    assert!(control.enabled.subgroup_size_control);
    assert!(!control.enabled.compute_full_subgroups);

    device.properties.subgroup_size_control.max_subgroup_size = 16;
    let out_of_range = selected(&device);
    assert!(
        out_of_range
            .capabilities
            .subgroups
            .required_size_stages
            .is_empty()
    );
    assert!(!out_of_range.enabled.subgroup_size_control);
}
