//! The parameters the host driver translates guest programs with on a device, which preparing
//! shaders for a game the host driver runs translates with too.
use super::resources::HARDWARE_SLOTS;
use jinnxd_gpu::HostDriverTranslation;
use jinnxd_shader::{AddressTranslation, TaskStage, blocks::BufferForm};
use jinnxd_vulkan::Device;

/// The banks a constant load whose bank is chosen at run time selects among: all of them. An
/// unbound bank's block word names the zero buffer, so the translation is the same whichever
/// banks a draw binds.
const SELECTABLE_BANKS: u32 = (1 << HARDWARE_SLOTS) - 1;

/// The Task stage setting `requested` as `device` applies it: a task program runs as a compute
/// program only where the device draws its mesh workgroups from the records the program
/// stores, which takes indirect draw counts, multiple indirect draws and shader draw parameters.
fn applied_task_stage(device: &Device, requested: TaskStage) -> TaskStage {
    let draws_from_records = device.capabilities().draw_indirect_count
        && device.features().multi_draw_indirect != 0
        && device.enabled_features().shader_draw_parameters;
    match requested {
        TaskStage::Compute if draws_from_records => TaskStage::Compute,
        TaskStage::Compute | TaskStage::Native => TaskStage::Native,
    }
}

/// How the driver translates programs on `device` with handle buffer slot `handle_slot` and the
/// Task stage setting `task_stage`, and the Texture filtering level `requested` as `device`
/// applies it: none without sampler anisotropy or where the device's sampler limit cannot hold
/// each sampler twice (`jinnxd_shader::blocks::PoolHeaps::with_forced_anisotropy`), otherwise
/// limited to the device's maximum.
pub(super) fn translation(
    device: &Device,
    handle_slot: u16,
    requested: Option<f32>,
    task_stage: TaskStage,
) -> (HostDriverTranslation, Option<f32>) {
    let forced = requested
        .filter(|_| device.features().sampler_anisotropy != 0)
        .and_then(|level| {
            let heaps = device.pool_heaps().with_forced_anisotropy()?;
            Some((level.min(device.limits().max_sampler_anisotropy), heaps))
        });
    let (applied, heaps) = match forced {
        Some((level, heaps)) => (Some(level), heaps),
        None => (None, device.pool_heaps()),
    };
    let translation = HostDriverTranslation {
        host: device
            .capabilities()
            .host_driver_shader_host(device.has_host_driver_device_addresses()),
        bindings: device.binding_policy(),
        handle_slot: handle_slot as u8,
        buffers: BufferForm::Blocks(heaps),
        address_translation: if device.address_segments() {
            AddressTranslation::Segments
        } else {
            AddressTranslation::Tables
        },
        task_stage: applied_task_stage(device, task_stage),
        selectable_banks: SELECTABLE_BANKS,
        unaligned_storage_buffers: device.capabilities().storage_buffer_offset_alignment > 4,
    };
    (translation, applied)
}

/// How the host driver translates programs on `device` with the Texture filtering level
/// `anisotropy` (`None` keeps each sampler's own level) and the Task stage setting
/// `task_stage`, for preparing shaders ahead of play. Every driver family reads bound texture
/// handles from the same handle buffer.
pub fn prepared_translation(
    device: &Device,
    anisotropy: Option<f32>,
    task_stage: TaskStage,
) -> HostDriverTranslation {
    translation(
        device,
        crate::release::family::HANDLE_BUFFER.slot,
        anisotropy,
        task_stage,
    )
    .0
}
