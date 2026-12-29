//! The device: its builder, device information, handles, timestamps and the device-wide modes.
//! The builder layout is the host's (`fields`) and the handle encoding is the family's
//! (`release::family`); the timestamp rate is a console fact (`release::console`).
use super::executor::{DeviceModes, Work};
use super::{
    entries::{Driver, Entry},
    fields::u32_at,
    guest::{self, Result},
    objects,
    release::family::{SeparateSamplerEncoding, TextureEncoding},
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};

/// What the host keeps for a device.
pub(crate) struct Device {
    pub(crate) flags: u32,
    has_address_space_reservation: bool,
    pub(crate) window_origin_mode: u32,
    pub(crate) depth_mode: u32,
}

const BUILDER_FLAGS: u32 = 0;
pub(crate) const BUILDER_END: u32 = 4;
const SKIP_ADDRESS_SPACE_RESERVATION: u32 = 1 << 31;
const HAS_ADDRESS_SPACE_RESERVATION: u32 = 154;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnDeviceBuilderSetDefaults",
        Entry::defaults(BUILDER_FLAGS..BUILDER_END, &[]),
    ),
    (
        "nvnDeviceBuilderSetFlags",
        Entry::set(&[u32_at(BUILDER_FLAGS)]),
    ),
    (
        "nvnDeviceBuilderGetFlags",
        Entry::get(u32_at(BUILDER_FLAGS)),
    ),
    ("nvnDeviceInitialize", Entry::Call(initialize)),
    ("nvnDeviceFinalize", Entry::Call(finalize)),
    // Read in 11.4.3: checkpoint setters return success without changing the device.
    ("nvnDeviceSetAutomaticCheckpointsEnable", Entry::constant(1)),
    (
        "nvnDeviceSetAutomaticCheckpointsSamplingInterval",
        Entry::constant(1),
    ),
    (
        "nvnDeviceSetAutomaticCheckpointsByDebugGroup",
        Entry::constant(1),
    ),
    ("nvnDeviceSetAutomaticCheckpointsMask", Entry::NOTHING),
    ("nvnDeviceSetCheckpointCallStacksEnable", Entry::constant(1)),
    (
        "nvnDeviceSetCheckpointMaxCallStacksDepth",
        Entry::constant(1),
    ),
    ("nvnDeviceSetDebugLabel", Entry::NOTHING),
    ("nvnDeviceGetFlags", Entry::Call(flags)),
    ("nvnDeviceGetInteger", Entry::Call(get_integer)),
    (
        "nvnDeviceGetCurrentTimestampInNanoseconds",
        Entry::Call(current_timestamp),
    ),
    (
        "nvnDeviceGetTimestampInNanoseconds",
        Entry::Call(timestamp_in_nanoseconds),
    ),
    ("nvnDeviceSetIntermediateShaderCache", Entry::NOTHING),
    ("nvnDeviceGetTextureHandle", Entry::Call(texture_handle)),
    (
        "nvnDeviceGetTexelFetchHandle",
        Entry::Call(separate_texture_handle),
    ),
    ("nvnDeviceGetImageHandle", Entry::Call(image_handle)),
    (
        "nvnDeviceGetUniformBufferHandle",
        Entry::Call(uniform_buffer_handle),
    ),
    (
        "nvnDeviceGetSeparateTextureHandle",
        Entry::Call(separate_texture_handle),
    ),
    (
        "nvnDeviceGetSeparateSamplerHandle",
        Entry::Call(separate_sampler_handle),
    ),
    // Fast-clear registration is a compression hint. Host clears need no registered values.
    ("nvnDeviceRegisterFastClearColor", Entry::constant(1)),
    ("nvnDeviceRegisterFastClearColori", Entry::constant(1)),
    ("nvnDeviceRegisterFastClearColorui", Entry::constant(1)),
    ("nvnDeviceRegisterFastClearDepth", Entry::constant(1)),
    ("nvnDeviceInstallDebugCallback", Entry::NOTHING),
    ("nvnDeviceGenerateDebugDomainId", Entry::constant(1)),
    (
        "nvnDeviceSetWindowOriginMode",
        Entry::Call(set_window_origin_mode),
    ),
    (
        "nvnDeviceGetWindowOriginMode",
        Entry::Call(window_origin_mode),
    ),
    ("nvnDeviceSetDepthMode", Entry::Call(set_depth_mode)),
    ("nvnDeviceGetDepthMode", Entry::Call(depth_mode)),
    ("nvnDeviceApplyDeferredFinalizes", Entry::NOTHING),
    ("nvnDeviceIsExternalDebuggerAttached", Entry::constant(0)),
];

/// `nvnDeviceInitialize(device, builder)`.
fn initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [device, builder] = guest::arguments(call);
    let flags = guest::read_u32(call, builder + u64::from(BUILDER_FLAGS))?;
    let mut objects = driver.objects();
    // All live devices share the address space reserved when the first device opens.
    let has_address_space_reservation = match objects.devices.iter().next() {
        Some(device) => device.has_address_space_reservation,
        None => flags & SKIP_ADDRESS_SPACE_RESERVATION == 0,
    };
    let id = objects.devices.insert(Device {
        flags,
        has_address_space_reservation,
        window_origin_mode: 0,
        depth_mode: 0,
    });
    if let Err(error) = objects::store_id(call, device, id) {
        objects.devices.remove(id);
        return Err(error);
    }
    drop(objects);
    guest::set_result(call, 1);
    Ok(())
}
pub(crate) fn builder_device_flags(
    call: &HostCall<'_>,
    driver: &Driver,
    device_field: u64,
) -> Result<u32> {
    let device = guest::read_u64(call, device_field)?;
    let id = objects::load_id(call, device, "device")?;
    Ok(objects::found(driver.objects().devices.get(id), "device")?.flags)
}

fn finalize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let device = guest::argument(call, 0);
    let id = objects::load_id(call, device, "device")?;
    let mut objects = driver.objects();
    objects::clear_id(call, device)?;
    objects.devices.remove(id);
    Ok(())
}

/// `nvnDeviceGetInteger(device, item, value)`, answered as the release's driver answers it.
fn get_integer(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [device, item, value] = guest::arguments(call);
    let item = item as u32;
    let release = driver.release();
    let answer = if item == HAS_ADDRESS_SPACE_RESERVATION
        && release.family.control.isa() == jinnxd_shader::ShaderIsa::Ampere
    {
        let id = objects::load_id(call, device, "device")?;
        let objects = driver.objects();
        u32::from(objects::found(objects.devices.get(id), "device")?.has_address_space_reservation)
    } else {
        release
            .query_device_information(item)
            .map_err(|error| call.fail(error))?
    };
    guest::write_u32(call, value, answer)
}

fn current_timestamp(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let nanoseconds = driver.epoch().elapsed().as_nanos() as u64;
    guest::set_result(call, nanoseconds);
    Ok(())
}
/// `nvnDeviceGetTimestampInNanoseconds(device, counter)`: a timestamp report's tick count in
/// nanoseconds, converted at the console's timestamp rate.
fn timestamp_in_nanoseconds(call: &mut HostCall<'_>) -> Result {
    let clock = Driver::enter(call).release().family.timestamp;
    let counter = guest::argument(call, 1);
    let ticks = guest::read_u64(call, counter + 8)?;
    guest::set_result(call, clock.nanoseconds(ticks));
    Ok(())
}

/// `nvnDeviceGetTextureHandle(device, texture, sampler)`.
fn texture_handle(call: &mut HostCall<'_>) -> Result {
    let release = Driver::enter(call).release();
    let [_, texture, sampler] = guest::arguments(call);
    if texture as u32 == 0 && release.build.zero_texture_id_handle {
        guest::set_result(call, 0);
        return Ok(());
    }
    let encoding = release.family.encoding;
    let handle = match encoding.texture {
        TextureEncoding::Tagged => {
            let packed = texture as u32 | (sampler as u32) << encoding.sampler_id_shift;
            i64::from(packed as i32) | (1 << 32)
        }
        TextureEncoding::Wide => {
            i64::from(texture as i32) | (i64::from(sampler as i32) << encoding.sampler_id_shift)
        }
    };
    guest::set_result(call, handle as u64);
    Ok(())
}
/// `nvnDeviceGetSeparateTextureHandle(device, texture)` and the texel fetch handle, which the
/// driver computes the same way.
fn separate_texture_handle(call: &mut HostCall<'_>) -> Result {
    let encoding = Driver::enter(call).release().family.encoding;
    let texture = guest::argument(call, 1) as i32;
    let value = i64::from(texture);
    let handle = match encoding.texture {
        TextureEncoding::Tagged => value | (1 << 32),
        TextureEncoding::Wide => value,
    };
    guest::set_result(call, handle as u64);
    Ok(())
}
/// The shader reads the address and size in 16-byte units from the low 45 and high 19 bits.
fn uniform_buffer_handle(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [_, address, size] = guest::arguments(call);
    let handle = (size.div_ceil(16) << 45) | (address >> 4);
    guest::set_result(call, handle);
    Ok(())
}
fn image_handle(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let image = guest::argument(call, 1) as i32;
    guest::set_result(call, i64::from(image) as u64);
    Ok(())
}
fn separate_sampler_handle(call: &mut HostCall<'_>) -> Result {
    let encoding = Driver::enter(call).release().family.encoding;
    let sampler = guest::argument(call, 1) as u32;
    let handle = match encoding.separate_sampler {
        SeparateSamplerEncoding::SignExtendThenShift => {
            i64::from(sampler as i32) << encoding.sampler_id_shift
        }
        SeparateSamplerEncoding::ShiftThenSignExtend => {
            i64::from((sampler << encoding.sampler_id_shift) as i32)
        }
    };
    guest::set_result(call, handle as u64);
    Ok(())
}

fn with_device<R>(call: &mut HostCall<'_>, access: impl FnOnce(&mut Device) -> R) -> Result<R> {
    let driver = Driver::enter(call);
    let device = guest::argument(call, 0);
    let id = objects::load_id(call, device, "device")?;
    let mut objects = driver.objects();
    Ok(access(objects::entry(&mut objects.devices, id, "device")?))
}
fn flags(call: &mut HostCall<'_>) -> Result {
    let flags = with_device(call, |device| device.flags)?;
    guest::set_result(call, u64::from(flags));
    Ok(())
}
fn set_window_origin_mode(call: &mut HostCall<'_>) -> Result {
    let mode = guest::argument(call, 1) as u32;
    set_modes(call, |device| device.window_origin_mode = mode)
}
/// Changes the device's modes and queues them for the executor, so that they apply to the work
/// submitted after the change and not to work already queued. The host renders with one depth
/// mode and origin, so devices whose modes disagree fault.
fn set_modes(call: &mut HostCall<'_>, change: impl FnOnce(&mut Device)) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let device = guest::argument(call, 0);
    let id = objects::load_id(call, device, "device")?;
    let mut objects = driver.objects();
    let device = objects::entry(&mut objects.devices, id, "device")?;
    change(device);
    let modes = DeviceModes {
        depth: device.depth_mode,
        origin: device.window_origin_mode,
    };
    if objects
        .devices
        .iter()
        .any(|other| other.depth_mode != modes.depth || other.window_origin_mode != modes.origin)
    {
        log::error!(target: "Nvn", "devices with different depth modes or window origins");
        return Err(HostCallFailed);
    }
    drop(objects);
    driver
        .submit(&mut claim, Work::DeviceModes(modes))
        .map_err(|error| call.fail(error))?;
    Ok(())
}
fn window_origin_mode(call: &mut HostCall<'_>) -> Result {
    let mode = with_device(call, |device| device.window_origin_mode)?;
    guest::set_result(call, u64::from(mode));
    Ok(())
}
fn set_depth_mode(call: &mut HostCall<'_>) -> Result {
    let mode = guest::argument(call, 1) as u32;
    set_modes(call, |device| device.depth_mode = mode)
}
fn depth_mode(call: &mut HostCall<'_>) -> Result {
    let mode = with_device(call, |device| device.depth_mode)?;
    guest::set_result(call, u64::from(mode));
    Ok(())
}
