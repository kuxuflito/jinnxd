//! Switch 2 DLSS entries (`nvnDlss*` and `nvnCommandBufferEvaluateDlss`).
//!
//! The builder, network and parameter entries keep the guest's structures and sizes. An
//! evaluation upscales with AMD FSR 3.1.6, the host's implementation of DLSS, when the guest
//! gives depth and motion vectors and the device can run it, and with a scaled copy otherwise.
use super::{
    commands,
    draw::DrawState,
    entries::{Driver, Entry},
    executor::{Executor, Work},
    fields::{Field, u8_at, u32_at, u64_at},
    guest::{self, Result},
    images::Access,
    objects,
    record::{self, ARGUMENTS, Command, FLOATS, Recorded, Run},
    texture::{self, RECORD_SIZE, VIEW_SIZE, View},
    unsupported::unsupported,
};
use jinnxd_cpu::guest::HostCall;
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::{
    driver::{DriverRecorder, Fsr3Config, Fsr3Images, Fsr3Parameters, rect_corners},
    graphics::ImageView,
};
use std::sync::Arc;

const EVALUATE_ENTRY: &str = "nvnCommandBufferEvaluateDlss";

/// `NVNdlssNetworkBuilder` layout, matching Switch 2 SDK `nvnDlssNetworkBuilderSetDefaults`
/// (`0x08..0xc0`, keeping `device` at `+0x00`).
const BUILDER_DEVICE: Field = u64_at(0x00);
const BUILDER_TEXTURE_POOL: Field = u64_at(0x08);
const BUILDER_MEMORY: Field = u64_at(0x10);
const BUILDER_MEMORY_SIZE: Field = u64_at(0x18);
const BUILDER_FLAGS: Field = u32_at(0x20);
const BUILDER_METHOD: Field = u32_at(0x24);
const BUILDER_PRESET: Field = u32_at(0x28);
const BUILDER_OUTPUT_WIDTH: Field = u32_at(0x2c);
const BUILDER_OUTPUT_HEIGHT: Field = u32_at(0x30);
const BUILDER_MAX_EVAL_ENTRIES: Field = u32_at(0x34);
const BUILDER_TEXTURE_IDS_OFFSET: u32 = 0x38;
/// Thirty-two 32-bit texture pool IDs (`0x80` bytes).
const BUILDER_TEXTURE_IDS_LEN: u32 = 32 * size_of::<u32>() as u32;
pub(crate) const BUILDER_END: u32 = BUILDER_TEXTURE_IDS_OFFSET + BUILDER_TEXTURE_IDS_LEN;

/// `NVNdlssParameters` layout, matching Switch 2 SDK `nvnDlssParametersSetDefaults` (`0x00..0xc0`).
const PARAMS_INPUT_COLOR: Field = u64_at(0x00);
const PARAMS_INPUT_COLOR_VIEW: Field = u64_at(0x08);
const PARAMS_OUTPUT_COLOR: Field = u64_at(0x10);
const PARAMS_OUTPUT_COLOR_VIEW: Field = u64_at(0x18);
const PARAMS_MOTION_VECTORS: Field = u64_at(0x20);
const PARAMS_MOTION_VECTORS_VIEW: Field = u64_at(0x28);
const PARAMS_DEPTH: Field = u64_at(0x30);
const PARAMS_DEPTH_VIEW: Field = u64_at(0x38);
const PARAMS_BIAS_MASK: Field = u64_at(0x40);
const PARAMS_BIAS_MASK_VIEW: Field = u64_at(0x48);
const PARAMS_JITTER_X: Field = u32_at(0x50);
const PARAMS_JITTER_Y: Field = u32_at(0x54);
const PARAMS_MOTION_VECTOR_SCALE_X: Field = u32_at(0x58);
const PARAMS_MOTION_VECTOR_SCALE_Y: Field = u32_at(0x5c);
const PARAMS_PRE_EXPOSURE: Field = u32_at(0x60);
const PARAMS_EXPOSURE: Field = u64_at(0x68);
const PARAMS_EXPOSURE_VIEW: Field = u64_at(0x70);
const PARAMS_HISTORY_RESET: Field = u8_at(0x78);
const PARAMS_EVALUATION_INDEX: Field = u32_at(0x7c);
const PARAMS_INPUT_SUBRECT_W: Field = u32_at(0x80);
const PARAMS_INPUT_SUBRECT_H: Field = u32_at(0x84);
const PARAMS_INPUT_COLOR_BASE_X: Field = u32_at(0x88);
const PARAMS_INPUT_COLOR_BASE_Y: Field = u32_at(0x8c);
const PARAMS_DEPTH_BASE_X: Field = u32_at(0x90);
const PARAMS_DEPTH_BASE_Y: Field = u32_at(0x94);
const PARAMS_MOTION_VECTOR_BASE_X: Field = u32_at(0x98);
const PARAMS_MOTION_VECTOR_BASE_Y: Field = u32_at(0x9c);
const PARAMS_BIAS_BASE_X: Field = u32_at(0xa0);
const PARAMS_BIAS_BASE_Y: Field = u32_at(0xa4);
const PARAMS_OUTPUT_BASE_X: Field = u32_at(0xa8);
const PARAMS_OUTPUT_BASE_Y: Field = u32_at(0xac);
const PARAMS_OVERLAY_DEBUG_LAYER: Field = u32_at(0xb0);
const PARAMS_OVERLAY_FULL_SCREEN: Field = u32_at(0xb4);
const PARAMS_OVERLAY_SHOW_NANS: Field = u32_at(0xb8);
const PARAMS_OVERLAY_JITTER_DEBUG: Field = u32_at(0xbc);
pub(crate) const PARAMS_END: u32 = 0xc0;

/// Page-aligned storage size reported per evaluation entry when no CUDA scratch memory is needed.
const STORAGE_PER_EVAL_ENTRY: u64 = 0x1_0000;

/// `NVNdlssMethod` values from Switch 2 DLSS middleware (`DLSS_GetOptimalSettingsHelper`).
const METHOD_ULTRA_PERFORMANCE: u32 = 1;
const METHOD_DLAA: u32 = 2;

/// Optimal, min, and max render scale factors for each `NVNdlssMethod`.
const SUPER_RES_SCALE: (f32, f32, f32) = (0.58, 0.50, 1.00);
const ULTRA_PERF_SCALE: (f32, f32, f32) = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
const DLAA_SCALE: (f32, f32, f32) = (1.00, 0.99, 1.00);

const ONE_F32_BITS: u64 = 1.0_f32.to_bits() as u64;
const UNSET_OVERLAY: u64 = u32::MAX as u64;

/// `NVNdlssNetworkFlags` bits, which match `NVSDK_NGX_DLSS_Feature_Flags`, as Switch 2
/// `subsdk0` (`SDK_DLSS-22_2_0-Release`, `0x35f20..0x35fa4`) reads them.
const FLAG_IS_HDR: u32 = 0x01;
const FLAG_MOTION_VECTORS_LOW_RES: u32 = 0x02;
const FLAG_MOTION_VECTORS_JITTERED: u32 = 0x04;
const FLAG_DEPTH_INVERTED: u32 = 0x08;
const FLAG_DO_SHARPENING: u32 = 0x20;
const FLAG_AUTO_EXPOSURE: u32 = 0x40;

const META_FLAG_HISTORY_RESET: u32 = 1 << 0;
const META_FLAG_RESIZE_RESET: u32 = 1 << 1;

const EVAL_META_WORDS: usize = 23;
const EVAL_META_BYTES: usize = EVAL_META_WORDS * size_of::<u32>();
const EVAL_SIDE_BYTES: usize = RECORD_SIZE + VIEW_SIZE;
const EVAL_TEXTURE_SLOTS: usize = 6;
const EVALUATE_PAYLOAD_BYTES: usize = EVAL_META_BYTES + EVAL_TEXTURE_SLOTS * EVAL_SIDE_BYTES;

/// Host state for an initialized `NVNdlssNetwork`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Network {
    /// The host's number for this initialization of the network, under which its FSR
    /// history is kept.
    instance: u32,
    flags: u32,
    output_width: u32,
    output_height: u32,
    max_output_width: u32,
    max_output_height: u32,
    reset_pending: bool,
}

/// The plain data of a recorded evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
struct EvalMeta {
    network_instance: u32,
    network_flags: u32,
    evaluation_index: u32,
    history_reset: bool,
    resize_reset: bool,
    input_base: [u32; 2],
    input_size: [u32; 2],
    output_base: [u32; 2],
    output_size: [u32; 2],
    depth_base: [u32; 2],
    motion_vector_base: [u32; 2],
    bias_base: [u32; 2],
    jitter: [f32; 2],
    motion_vector_scale: [f32; 2],
    pre_exposure: f32,
}

impl EvalMeta {
    fn write_bytes(&self, out: &mut Vec<u8>) -> Result {
        record::reserve(out, EVAL_META_BYTES)?;
        let meta_flags = (u32::from(self.history_reset) * META_FLAG_HISTORY_RESET)
            | (u32::from(self.resize_reset) * META_FLAG_RESIZE_RESET);
        let words: [u32; EVAL_META_WORDS] = [
            self.network_instance,
            self.network_flags,
            self.evaluation_index,
            meta_flags,
            self.input_base[0],
            self.input_base[1],
            self.input_size[0],
            self.input_size[1],
            self.output_base[0],
            self.output_base[1],
            self.output_size[0],
            self.output_size[1],
            self.depth_base[0],
            self.depth_base[1],
            self.motion_vector_base[0],
            self.motion_vector_base[1],
            self.bias_base[0],
            self.bias_base[1],
            self.jitter[0].to_bits(),
            self.jitter[1].to_bits(),
            self.motion_vector_scale[0].to_bits(),
            self.motion_vector_scale[1].to_bits(),
            self.pre_exposure.to_bits(),
        ];
        for word in words {
            out.extend_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }

    fn read_bytes(bytes: &[u8; EVAL_META_BYTES]) -> Self {
        let word =
            |index: usize| u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
        let pair = |index: usize| [word(index), word(index + 1)];
        let float_pair = |index: usize| pair(index).map(f32::from_bits);
        let meta_flags = word(3);
        Self {
            network_instance: word(0),
            network_flags: word(1),
            evaluation_index: word(2),
            history_reset: (meta_flags & META_FLAG_HISTORY_RESET) != 0,
            resize_reset: (meta_flags & META_FLAG_RESIZE_RESET) != 0,
            input_base: pair(4),
            input_size: pair(6),
            output_base: pair(8),
            output_size: pair(10),
            depth_base: pair(12),
            motion_vector_base: pair(14),
            bias_base: pair(16),
            jitter: float_pair(18),
            motion_vector_scale: float_pair(20),
            pre_exposure: f32::from_bits(word(22)),
        }
    }
}

fn fsr3_config(flags: u32) -> Fsr3Config {
    Fsr3Config {
        hdr: (flags & FLAG_IS_HDR) != 0,
        depth_inverted: (flags & FLAG_DEPTH_INVERTED) != 0,
        low_res_motion_vectors: (flags & FLAG_MOTION_VECTORS_LOW_RES) != 0,
        jittered_motion_vectors: (flags & FLAG_MOTION_VECTORS_JITTERED) != 0,
        auto_exposure: (flags & FLAG_AUTO_EXPOSURE) != 0,
        enable_sharpening: (flags & FLAG_DO_SHARPENING) != 0,
    }
}

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    // NVNdlssNetworkBuilder
    (
        "nvnDlssNetworkBuilderSetDefaults",
        Entry::defaults(
            BUILDER_TEXTURE_POOL.offset..BUILDER_END,
            &[(BUILDER_MAX_EVAL_ENTRIES, 1)],
        ),
    ),
    (
        "nvnDlssNetworkBuilderSetDevice",
        Entry::set(&[BUILDER_DEVICE]),
    ),
    ("nvnDlssNetworkBuilderGetDevice", Entry::get(BUILDER_DEVICE)),
    (
        "nvnDlssNetworkBuilderSetFlags",
        Entry::set(&[BUILDER_FLAGS]),
    ),
    ("nvnDlssNetworkBuilderGetFlags", Entry::get(BUILDER_FLAGS)),
    (
        "nvnDlssNetworkBuilderSetMethod",
        Entry::set(&[BUILDER_METHOD]),
    ),
    ("nvnDlssNetworkBuilderGetMethod", Entry::get(BUILDER_METHOD)),
    (
        "nvnDlssNetworkBuilderSetPreset",
        Entry::set(&[BUILDER_PRESET]),
    ),
    ("nvnDlssNetworkBuilderGetPreset", Entry::get(BUILDER_PRESET)),
    (
        "nvnDlssNetworkBuilderSetOutputResolution",
        Entry::set(&[BUILDER_OUTPUT_WIDTH, BUILDER_OUTPUT_HEIGHT]),
    ),
    (
        "nvnDlssNetworkBuilderGetOutputResolution",
        Entry::get_through(&[BUILDER_OUTPUT_WIDTH, BUILDER_OUTPUT_HEIGHT]),
    ),
    (
        "nvnDlssNetworkBuilderSetMaxEvaluationEntries",
        Entry::set(&[BUILDER_MAX_EVAL_ENTRIES]),
    ),
    (
        "nvnDlssNetworkBuilderGetMaxEvaluationEntries",
        Entry::get(BUILDER_MAX_EVAL_ENTRIES),
    ),
    (
        "nvnDlssNetworkBuilderSetStorage",
        Entry::set(&[BUILDER_MEMORY, BUILDER_MEMORY_SIZE]),
    ),
    ("nvnDlssNetworkBuilderGetMemory", Entry::get(BUILDER_MEMORY)),
    (
        "nvnDlssNetworkBuilderGetMemorySize",
        Entry::get(BUILDER_MEMORY_SIZE),
    ),
    (
        "nvnDlssNetworkBuilderSetTextureIDs",
        Entry::Call(builder_set_texture_ids),
    ),
    (
        "nvnDlssNetworkBuilderGetTexturePool",
        Entry::get(BUILDER_TEXTURE_POOL),
    ),
    (
        "nvnDlssNetworkBuilderGetTextureIDs",
        Entry::get_into(BUILDER_TEXTURE_IDS_OFFSET, BUILDER_TEXTURE_IDS_LEN),
    ),
    (
        "nvnDlssNetworkBuilderGetOptimalSettings",
        Entry::Call(builder_get_optimal_settings),
    ),
    (
        "nvnDlssNetworkBuilderGetStorageSize",
        Entry::Call(builder_get_storage_size),
    ),
    // NVNdlssNetwork
    ("nvnDlssNetworkInitialize", Entry::Call(network_initialize)),
    ("nvnDlssNetworkResize", Entry::Call(network_resize)),
    ("nvnDlssNetworkFinalize", Entry::Call(network_finalize)),
    // NVNdlssParameters
    (
        "nvnDlssParametersSetDefaults",
        Entry::defaults(
            0..PARAMS_END,
            &[
                (PARAMS_MOTION_VECTOR_SCALE_X, ONE_F32_BITS),
                (PARAMS_MOTION_VECTOR_SCALE_Y, ONE_F32_BITS),
                (PARAMS_PRE_EXPOSURE, ONE_F32_BITS),
                (PARAMS_OVERLAY_DEBUG_LAYER, UNSET_OVERLAY),
                (PARAMS_OVERLAY_FULL_SCREEN, UNSET_OVERLAY),
                (PARAMS_OVERLAY_SHOW_NANS, UNSET_OVERLAY),
                (PARAMS_OVERLAY_JITTER_DEBUG, UNSET_OVERLAY),
            ],
        ),
    ),
    (
        "nvnDlssParametersSetInputColor",
        Entry::set(&[PARAMS_INPUT_COLOR, PARAMS_INPUT_COLOR_VIEW]),
    ),
    (
        "nvnDlssParametersSetOutputColor",
        Entry::set(&[PARAMS_OUTPUT_COLOR, PARAMS_OUTPUT_COLOR_VIEW]),
    ),
    (
        "nvnDlssParametersSetMotionVectors",
        Entry::set(&[PARAMS_MOTION_VECTORS, PARAMS_MOTION_VECTORS_VIEW]),
    ),
    (
        "nvnDlssParametersSetDepth",
        Entry::set(&[PARAMS_DEPTH, PARAMS_DEPTH_VIEW]),
    ),
    (
        "nvnDlssParametersSetBiasCurrentColorMask",
        Entry::set(&[PARAMS_BIAS_MASK, PARAMS_BIAS_MASK_VIEW]),
    ),
    (
        "nvnDlssParametersSetExposureTexture",
        Entry::set(&[PARAMS_EXPOSURE, PARAMS_EXPOSURE_VIEW]),
    ),
    (
        "nvnDlssParametersSetJitterOffset",
        Entry::set_floats(&[PARAMS_JITTER_X, PARAMS_JITTER_Y]),
    ),
    (
        "nvnDlssParametersGetJitterOffset",
        Entry::get_through(&[PARAMS_JITTER_X, PARAMS_JITTER_Y]),
    ),
    (
        "nvnDlssParametersSetMotionVectorScale",
        Entry::set_floats(&[PARAMS_MOTION_VECTOR_SCALE_X, PARAMS_MOTION_VECTOR_SCALE_Y]),
    ),
    (
        "nvnDlssParametersGetMotionVectorScale",
        Entry::get_through(&[PARAMS_MOTION_VECTOR_SCALE_X, PARAMS_MOTION_VECTOR_SCALE_Y]),
    ),
    (
        "nvnDlssParametersSetPreExposure",
        Entry::set_floats(&[PARAMS_PRE_EXPOSURE]),
    ),
    (
        "nvnDlssParametersGetPreExposure",
        Entry::get_float(PARAMS_PRE_EXPOSURE),
    ),
    (
        "nvnDlssParametersSetHistoryReset",
        Entry::set(&[PARAMS_HISTORY_RESET]),
    ),
    (
        "nvnDlssParametersGetHistoryReset",
        Entry::get(PARAMS_HISTORY_RESET),
    ),
    (
        "nvnDlssParametersSetEvaluationIndex",
        Entry::set(&[PARAMS_EVALUATION_INDEX]),
    ),
    (
        "nvnDlssParametersGetEvaluationIndex",
        Entry::get(PARAMS_EVALUATION_INDEX),
    ),
    (
        "nvnDlssParametersSetInputSubrectangleSize",
        Entry::set(&[PARAMS_INPUT_SUBRECT_W, PARAMS_INPUT_SUBRECT_H]),
    ),
    (
        "nvnDlssParametersGetInputSubrectangleSize",
        Entry::get_through(&[PARAMS_INPUT_SUBRECT_W, PARAMS_INPUT_SUBRECT_H]),
    ),
    (
        "nvnDlssParametersSetInputColorSubrectangleBase",
        Entry::set(&[PARAMS_INPUT_COLOR_BASE_X, PARAMS_INPUT_COLOR_BASE_Y]),
    ),
    (
        "nvnDlssParametersGetInputColorSubrectangleBase",
        Entry::get_through(&[PARAMS_INPUT_COLOR_BASE_X, PARAMS_INPUT_COLOR_BASE_Y]),
    ),
    (
        "nvnDlssParametersSetDepthSubrectangleBase",
        Entry::set(&[PARAMS_DEPTH_BASE_X, PARAMS_DEPTH_BASE_Y]),
    ),
    (
        "nvnDlssParametersGetDepthSubrectangleBase",
        Entry::get_through(&[PARAMS_DEPTH_BASE_X, PARAMS_DEPTH_BASE_Y]),
    ),
    (
        "nvnDlssParametersSetMotionVectorSubrectangleBase",
        Entry::set(&[PARAMS_MOTION_VECTOR_BASE_X, PARAMS_MOTION_VECTOR_BASE_Y]),
    ),
    (
        "nvnDlssParametersGetMotionVectorSubrectangleBase",
        Entry::get_through(&[PARAMS_MOTION_VECTOR_BASE_X, PARAMS_MOTION_VECTOR_BASE_Y]),
    ),
    (
        "nvnDlssParametersSetBiasCurrentColorSubrectangleBase",
        Entry::set(&[PARAMS_BIAS_BASE_X, PARAMS_BIAS_BASE_Y]),
    ),
    (
        "nvnDlssParametersGetBiasCurrentColorSubrectangleBase",
        Entry::get_through(&[PARAMS_BIAS_BASE_X, PARAMS_BIAS_BASE_Y]),
    ),
    (
        "nvnDlssParametersSetOutputSubrectangleBase",
        Entry::set(&[PARAMS_OUTPUT_BASE_X, PARAMS_OUTPUT_BASE_Y]),
    ),
    (
        "nvnDlssParametersGetOutputSubrectangleBase",
        Entry::get_through(&[PARAMS_OUTPUT_BASE_X, PARAMS_OUTPUT_BASE_Y]),
    ),
    (
        "nvnDlssParametersSetOverlayDebugLayer",
        Entry::set(&[PARAMS_OVERLAY_DEBUG_LAYER]),
    ),
    (
        "nvnDlssParametersSetOverlayFullScreen",
        Entry::set(&[PARAMS_OVERLAY_FULL_SCREEN]),
    ),
    (
        "nvnDlssParametersSetOverlayShowNans",
        Entry::set(&[PARAMS_OVERLAY_SHOW_NANS]),
    ),
    (
        "nvnDlssParametersSetOverlayJitterDebug",
        Entry::set(&[PARAMS_OVERLAY_JITTER_DEBUG]),
    ),
    // Command buffer evaluation
    (
        EVALUATE_ENTRY,
        Entry::Record(
            &Recorded::by(record_evaluate_dlss, Run::Execute(execute_evaluate_dlss)).taking(0, 0),
        ),
    ),
];

/// `nvnDlssNetworkBuilderSetTextureIDs(builder, texturePool, textureIDs)`.
fn builder_set_texture_ids(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [builder, pool, ids_ptr] = guest::arguments(call);
    guest::write_u64(call, builder + u64::from(BUILDER_TEXTURE_POOL.offset), pool)?;
    let mut ids = [0u8; BUILDER_TEXTURE_IDS_LEN as usize];
    if ids_ptr != 0 {
        guest::read(call, ids_ptr, &mut ids)?;
    }
    guest::write(call, builder + u64::from(BUILDER_TEXTURE_IDS_OFFSET), &ids)
}

/// `nvnDlssNetworkBuilderGetOptimalSettings(builder, renderW, renderH, minW, minH, maxW, maxH)`.
fn builder_get_optimal_settings(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [builder, out_w, out_h, min_w, min_h, max_w, max_h] = guest::arguments(call);
    let width = guest::read_u32(call, builder + u64::from(BUILDER_OUTPUT_WIDTH.offset))?;
    let height = guest::read_u32(call, builder + u64::from(BUILDER_OUTPUT_HEIGHT.offset))?;
    let method = guest::read_u32(call, builder + u64::from(BUILDER_METHOD.offset))?;
    let (scale, min_scale, max_scale) = optimal_scales(method);
    let scaled = |extent: u32, factor: f32| -> u32 {
        if extent == 0 {
            0
        } else {
            ((extent as f32 * factor).round() as u32).max(1)
        }
    };
    for (target, value) in [
        (out_w, scaled(width, scale)),
        (out_h, scaled(height, scale)),
        (min_w, scaled(width, min_scale)),
        (min_h, scaled(height, min_scale)),
        (max_w, scaled(width, max_scale)),
        (max_h, scaled(height, max_scale)),
    ] {
        if target != 0 {
            guest::write_u32(call, target, value)?;
        }
    }
    Ok(())
}

fn optimal_scales(method: u32) -> (f32, f32, f32) {
    match method {
        METHOD_ULTRA_PERFORMANCE => ULTRA_PERF_SCALE,
        METHOD_DLAA => DLAA_SCALE,
        _ => SUPER_RES_SCALE,
    }
}

/// `nvnDlssNetworkBuilderGetStorageSize(builder) -> size_t`.
fn builder_get_storage_size(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let builder = guest::argument(call, 0);
    let entries = guest::read_u32(call, builder + u64::from(BUILDER_MAX_EVAL_ENTRIES.offset))?;
    let size = u64::from(entries.max(1)).saturating_mul(STORAGE_PER_EVAL_ENTRY);
    guest::set_result(call, size);
    Ok(())
}

/// `nvnDlssNetworkInitialize(network, builder) -> NVNboolean`.
fn network_initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [network, builder] = guest::arguments(call);
    let flags = guest::read_u32(call, builder + u64::from(BUILDER_FLAGS.offset))?;
    let output_width = guest::read_u32(call, builder + u64::from(BUILDER_OUTPUT_WIDTH.offset))?;
    let output_height = guest::read_u32(call, builder + u64::from(BUILDER_OUTPUT_HEIGHT.offset))?;
    let id = {
        let mut objects = driver.objects();
        objects.last_dlss_network_instance =
            objects.last_dlss_network_instance.wrapping_add(1).max(1);
        let instance = objects.last_dlss_network_instance;
        objects.dlss_networks.insert(Network {
            instance,
            flags,
            output_width,
            output_height,
            max_output_width: output_width,
            max_output_height: output_height,
            reset_pending: false,
        })
    };
    if let Err(error) = objects::store_id(call, network, id) {
        driver.objects().dlss_networks.remove(id);
        return Err(error);
    }
    guest::set_result(call, 1);
    Ok(())
}

/// `nvnDlssNetworkResize(network, width, height) -> NVNboolean`.
fn network_resize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [network, width, height] = guest::arguments(call);
    let width = width as i32;
    let height = height as i32;
    let id = objects::load_id(call, network, "DLSS network")?;
    let mut objects = driver.objects();
    let state = objects::entry(&mut objects.dlss_networks, id, "DLSS network")?;
    if width < 0
        || height < 0
        || (width as u32) > state.max_output_width
        || (height as u32) > state.max_output_height
    {
        guest::set_result(call, 0);
        return Ok(());
    }
    state.output_width = width as u32;
    state.output_height = height as u32;
    state.reset_pending = true;
    guest::set_result(call, 1);
    Ok(())
}

/// `nvnDlssNetworkFinalize(network)`.
fn network_finalize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let network = guest::argument(call, 0);
    let removed = if let Some(id) = objects::decode_id(guest::read_u32(call, network)?) {
        driver.objects().dlss_networks.remove(id)
    } else {
        None
    };
    if let Some(removed) = removed {
        driver
            .submit(&mut claim, Work::DropDlssNetwork(removed.instance))
            .map_err(|error| call.fail(error))?;
    }
    objects::clear_id(call, network)
}

/// Records `nvnCommandBufferEvaluateDlss(cmdBuf, network, params)`: the network's state, the
/// parameters' scalars and subrectangles, and the records and views of the six textures.
fn record_evaluate_dlss(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [cmd_buf, network, params] = guest::arguments(call);
    let (network_instance, network_flags, output_size, resize_reset) = if network != 0 {
        let id = objects::load_id(call, network, "DLSS network")?;
        let mut objects = driver.objects();
        let state = objects::entry(&mut objects.dlss_networks, id, "DLSS network")?;
        let resize_reset = std::mem::take(&mut state.reset_pending);
        (
            state.instance,
            state.flags,
            [state.output_width, state.output_height],
            resize_reset,
        )
    } else {
        (0, 0, [0, 0], false)
    };
    let snapshot = if params != 0 {
        let field = |call: &HostCall<'_>, field: Field| {
            guest::read_u32(call, params + u64::from(field.offset))
        };
        let pair = |call: &HostCall<'_>, x: Field, y: Field| -> Result<[u32; 2]> {
            Ok([field(call, x)?, field(call, y)?])
        };
        let texture = |call: &HostCall<'_>, texture: Field, view: Field| -> Result<(u64, u64)> {
            Ok((
                guest::read_u64(call, params + u64::from(texture.offset))?,
                guest::read_u64(call, params + u64::from(view.offset))?,
            ))
        };
        let textures = [
            texture(call, PARAMS_INPUT_COLOR, PARAMS_INPUT_COLOR_VIEW)?,
            texture(call, PARAMS_OUTPUT_COLOR, PARAMS_OUTPUT_COLOR_VIEW)?,
            texture(call, PARAMS_MOTION_VECTORS, PARAMS_MOTION_VECTORS_VIEW)?,
            texture(call, PARAMS_DEPTH, PARAMS_DEPTH_VIEW)?,
            texture(call, PARAMS_BIAS_MASK, PARAMS_BIAS_MASK_VIEW)?,
            texture(call, PARAMS_EXPOSURE, PARAMS_EXPOSURE_VIEW)?,
        ];
        let mut history_reset = [0u8; 1];
        guest::read(
            call,
            params + u64::from(PARAMS_HISTORY_RESET.offset),
            &mut history_reset,
        )?;
        let meta = EvalMeta {
            network_instance,
            network_flags,
            evaluation_index: field(call, PARAMS_EVALUATION_INDEX)?,
            history_reset: history_reset[0] != 0,
            resize_reset,
            input_base: pair(call, PARAMS_INPUT_COLOR_BASE_X, PARAMS_INPUT_COLOR_BASE_Y)?,
            input_size: pair(call, PARAMS_INPUT_SUBRECT_W, PARAMS_INPUT_SUBRECT_H)?,
            output_base: pair(call, PARAMS_OUTPUT_BASE_X, PARAMS_OUTPUT_BASE_Y)?,
            output_size,
            depth_base: pair(call, PARAMS_DEPTH_BASE_X, PARAMS_DEPTH_BASE_Y)?,
            motion_vector_base: pair(
                call,
                PARAMS_MOTION_VECTOR_BASE_X,
                PARAMS_MOTION_VECTOR_BASE_Y,
            )?,
            bias_base: pair(call, PARAMS_BIAS_BASE_X, PARAMS_BIAS_BASE_Y)?,
            jitter: pair(call, PARAMS_JITTER_X, PARAMS_JITTER_Y)?.map(f32::from_bits),
            motion_vector_scale: pair(
                call,
                PARAMS_MOTION_VECTOR_SCALE_X,
                PARAMS_MOTION_VECTOR_SCALE_Y,
            )?
            .map(f32::from_bits),
            pre_exposure: f32::from_bits(field(call, PARAMS_PRE_EXPOSURE)?),
        };
        Some((meta, textures))
    } else {
        None
    };
    let out = commands::append(
        call,
        driver,
        cmd_buf,
        call.data() as u16,
        [0u64; ARGUMENTS],
        [0.0; FLOATS],
        |call, buffer| {
            let Some((meta, textures)) = snapshot else {
                return Ok(());
            };
            let data = &mut buffer.storage.data;
            meta.write_bytes(data)?;
            for (texture, view) in textures {
                record::texture_record(call, driver, texture, data)?;
                record::copy(call, view, VIEW_SIZE, data)?;
            }
            Ok(())
        },
    )?;
    commands::call_back(call, cmd_buf, out);
    Ok(())
}

/// The slots of the textures in a recorded evaluation, after its plain data.
const SIDE_INPUT: usize = 0;
const SIDE_OUTPUT: usize = 1;
const SIDE_MOTION_VECTORS: usize = 2;
const SIDE_DEPTH: usize = 3;
const SIDE_BIAS: usize = 4;
const SIDE_EXPOSURE: usize = 5;

fn execute_evaluate_dlss(
    executor: &mut Executor,
    _: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> std::result::Result<(), HostDriverError> {
    let Some(data) = data.first_chunk::<EVALUATE_PAYLOAD_BYTES>() else {
        return Err(unsupported(EVALUATE_ENTRY, "null DLSS parameters"));
    };
    let (meta, sides) = data.split_first_chunk::<EVAL_META_BYTES>().unwrap();
    let meta = EvalMeta::read_bytes(meta);
    let side = |slot: usize| read_side(&sides[slot * EVAL_SIDE_BYTES..][..EVAL_SIDE_BYTES]);
    let (input_texture, input_view, input_bounds) =
        side(SIDE_INPUT)?.ok_or_else(|| unsupported(EVALUATE_ENTRY, "a null input color"))?;
    let (output_texture, output_view, output_bounds) =
        side(SIDE_OUTPUT)?.ok_or_else(|| unsupported(EVALUATE_ENTRY, "a null output color"))?;
    let input_rect = clamp_rect(meta.input_base, meta.input_size, input_bounds)?;
    let output_rect = clamp_rect(meta.output_base, meta.output_size, output_bounds)?;

    let input =
        executor
            .draws
            .image_view(&input_texture, &input_view, Access::Read, EVALUATE_ENTRY)?;
    executor.draws.admit_resolve(&input, output_texture.image)?;
    // Before the output's write is registered: the first load of a guide can wait for the GPU,
    // which ends the epoch the write belongs to.
    let guides = resolve_guides(
        &mut executor.draws,
        &meta,
        [
            side(SIDE_MOTION_VECTORS)?,
            side(SIDE_DEPTH)?,
            side(SIDE_BIAS)?,
            side(SIDE_EXPOSURE)?,
        ],
    )?;
    let output = executor.draws.image_region_view(
        &output_texture,
        &output_view,
        Access::Written,
        (Some(output_rect), None),
        EVALUATE_ENTRY,
    )?;
    if Arc::ptr_eq(input.image(), output.image())
        && input.subresources().base_mip_level == output.subresources().base_mip_level
        && input.subresources().base_array_layer == output.subresources().base_array_layer
        && input_rect == output_rect
    {
        return Ok(());
    }

    if meta.resize_reset {
        executor
            .draws
            .recorder()
            .reset_fsr3_network(meta.network_instance);
    }
    let upscaled = guides.is_some_and(|guides| {
        evaluate_fsr3(
            executor.draws.recorder(),
            &meta,
            (&input, &output),
            (input_rect, output_rect),
            guides,
        )
    });
    if !upscaled {
        executor.draws.copy_filtered(
            &input,
            &output,
            (corners(input_rect)?, corners(output_rect)?),
        )?;
    }

    executor
        .draws
        .discard_unmapped_copy(output_texture.image, &output, (output_rect, None))?;
    executor.refresh_widened()
}

/// A recorded texture with its view and the extent of the view's level.
type TextureSide = Option<(texture::Texture, View, [u32; 2])>;

/// The views FSR reads besides the input color.
struct Guides {
    motion_vectors: Arc<ImageView>,
    depth: Arc<ImageView>,
    reactive: Option<Arc<ImageView>>,
    exposure: Option<Arc<ImageView>>,
}

/// Resolves the textures FSR reads besides the input color; none when the guest gave no depth
/// or motion vectors, or their subrectangles start outside them.
fn resolve_guides(
    draws: &mut DrawState,
    meta: &EvalMeta,
    [motion_vectors, depth, bias, exposure]: [TextureSide; 4],
) -> std::result::Result<Option<Guides>, HostDriverError> {
    let inside = |base: [u32; 2], bounds: [u32; 2]| base[0] < bounds[0] && base[1] < bounds[1];
    let (Some(motion_vectors), Some(depth)) = (motion_vectors, depth) else {
        return Ok(None);
    };
    if !inside(meta.depth_base, depth.2) || !inside(meta.motion_vector_base, motion_vectors.2) {
        return Ok(None);
    }
    let mut resolve = |(texture, view, _): (texture::Texture, View, [u32; 2])| {
        draws.image_view(&texture, &view, Access::Read, EVALUATE_ENTRY)
    };
    Ok(Some(Guides {
        depth: resolve(depth)?,
        motion_vectors: resolve(motion_vectors)?,
        reactive: bias
            .filter(|&(_, _, bounds)| inside(meta.bias_base, bounds))
            .map(&mut resolve)
            .transpose()?,
        exposure: exposure.map(resolve).transpose()?,
    }))
}

/// Records the evaluation as FSR; `false` when the device cannot run FSR on these images.
fn evaluate_fsr3(
    recorder: &mut DriverRecorder,
    meta: &EvalMeta,
    (input, output): (&Arc<ImageView>, &Arc<ImageView>),
    (render_rect, output_rect): ([u32; 4], [u32; 4]),
    guides: Guides,
) -> bool {
    let images = Fsr3Images {
        color: input.clone(),
        depth: guides.depth,
        motion_vectors: guides.motion_vectors,
        output: output.clone(),
        exposure: guides.exposure,
        reactive: guides.reactive,
    };
    let parameters = Fsr3Parameters {
        network_instance: meta.network_instance,
        evaluation_index: meta.evaluation_index,
        config: fsr3_config(meta.network_flags),
        render_rect,
        depth_base: meta.depth_base,
        motion_vector_base: meta.motion_vector_base,
        reactive_base: meta.bias_base,
        output_rect,
        jitter_offset: meta.jitter,
        motion_vector_scale: meta.motion_vector_scale,
        pre_exposure: meta.pre_exposure,
        reset: meta.history_reset || meta.resize_reset,
    };
    recorder.evaluate_fsr3(images, parameters)
}

fn read_side(data: &[u8]) -> std::result::Result<TextureSide, HostDriverError> {
    let Some(texture) = texture::read_record(data[..RECORD_SIZE].try_into().unwrap()) else {
        return Ok(None);
    };
    let view = View::from_bytes(
        data[RECORD_SIZE..RECORD_SIZE + VIEW_SIZE]
            .try_into()
            .unwrap(),
    );
    let (view, bounds) = view
        .single_level(&texture)
        .ok_or_else(|| unsupported(EVALUATE_ENTRY, "a mip outside its texture"))?;
    Ok(Some((texture, view, bounds)))
}

/// The subrectangle at `base` of `size` within `bounds`, clipped to them; a zero size takes
/// the rest of the texture.
fn clamp_rect(
    base: [u32; 2],
    size: [u32; 2],
    bounds: [u32; 2],
) -> std::result::Result<[u32; 4], HostDriverError> {
    if base[0] >= bounds[0] || base[1] >= bounds[1] {
        return Err(unsupported(
            EVALUATE_ENTRY,
            "a DLSS subrectangle outside its texture",
        ));
    }
    let [width, height] = [0, 1].map(|axis| {
        let available = bounds[axis] - base[axis];
        if size[axis] == 0 {
            available
        } else {
            size[axis].min(available)
        }
    });
    Ok([base[0], base[1], width, height])
}

fn corners(rect: [u32; 4]) -> std::result::Result<[[i32; 2]; 2], HostDriverError> {
    rect_corners(rect).ok_or_else(|| {
        unsupported(
            EVALUATE_ENTRY,
            "a DLSS subrectangle past the coordinate range",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_meta_round_trips_all_fields() {
        let meta = EvalMeta {
            network_instance: 7,
            network_flags: FLAG_IS_HDR
                | FLAG_MOTION_VECTORS_LOW_RES
                | FLAG_DEPTH_INVERTED
                | FLAG_AUTO_EXPOSURE,
            evaluation_index: 2,
            history_reset: true,
            resize_reset: true,
            input_base: [16, 8],
            input_size: [1114, 626],
            output_base: [32, 24],
            output_size: [1920, 1080],
            depth_base: [4, 6],
            motion_vector_base: [10, 12],
            bias_base: [2, 3],
            jitter: [-0.25, 0.375],
            motion_vector_scale: [-1114.0, -626.0],
            pre_exposure: 1.5,
        };
        let mut bytes = Vec::new();
        meta.write_bytes(&mut bytes).unwrap();
        assert_eq!(
            EvalMeta::read_bytes(bytes.as_slice().try_into().unwrap()),
            meta
        );
    }
}
