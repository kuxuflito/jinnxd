//! Admission of sparse buffer aliases of guest memory imports.
use crate::{
    Device, Error, GuestMemoryPages, GuestMemoryUse, Result,
    resources::{Buffer, Commands, Fence, FencePurpose, complete_before_drop},
};
use ash::vk;
use jinnxd_memory::GuestBacking;
use std::sync::Arc;

/// The mapping unit of an NVN virtual pool.
const VIRTUAL_UNIT_BYTES: u64 = 64 * 1024;
const PROBE_ALIAS_BYTES: u64 = 2 * VIRTUAL_UNIT_BYTES;
/// The second virtual unit starts inside its import, exercising a nonzero bind offset.
const PROBE_SECOND_OFFSET: u64 = VIRTUAL_UNIT_BYTES;

pub(crate) const SPARSE_ALIAS_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    GuestMemoryUse::Bindings.usage().as_raw()
        & !vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

pub(crate) fn imported_sparse_alias_usage(device: &Device) -> vk::BufferUsageFlags {
    let usage = SPARSE_ALIAS_USAGE | device.capture_usage;
    if device.supports_descriptor_buffer() || device.has_host_driver_device_addresses() {
        usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
    } else {
        usage
    }
}

/// The usage of a sparse alias of device memory.
pub(crate) fn native_sparse_alias_usage(device: &Device) -> vk::BufferUsageFlags {
    let usage = SPARSE_ALIAS_USAGE | device.capture_usage;
    if device.has_host_driver_device_addresses() {
        usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
    } else {
        usage
    }
}

pub(crate) struct ImportedSparseBuffers {
    pub(crate) handle_type: vk::ExternalMemoryHandleTypeFlags,
    pub(crate) alignment: u64,
    pub(crate) memory_types: u32,
    pub(crate) max_size: u64,
}

impl ImportedSparseBuffers {
    /// Checks the selected import's capabilities and verifies alias reads and writes before
    /// the queue is published.
    pub(crate) fn probe(device: &Arc<Device>, queue: vk::Queue) -> Result<Option<Self>> {
        if !device.capabilities().sparse_buffer || !device.capabilities().guest_memory_bindings {
            return Ok(None);
        }
        match Self::bind_probe(device, queue) {
            Err(error) if error.is_device_lost() => Err(error),
            Err(error) => {
                log::info!(
                    target: "Gpu",
                    "Split guest buffer ranges are copied: the sparse import probe failed: {error}"
                );
                Ok(None)
            }
            result => result,
        }
    }

    fn bind_probe(device: &Arc<Device>, queue: vk::Queue) -> Result<Option<Self>> {
        let import = device.capabilities().device_addresses.import()?;
        let Some(import_api) = &device.guest_import else {
            return Ok(None);
        };
        let handle_type = import_api.handle_type();
        let usage = imported_sparse_alias_usage(device);
        let max_size =
            importable_sparse_size(device, Buffer::SPARSE_ALIAS_FLAGS, usage, handle_type);
        if max_size < PROBE_ALIAS_BYTES {
            return Ok(None);
        }

        let alias = Buffer::sparse_with_external_memory(
            device.clone(),
            PROBE_ALIAS_BYTES,
            usage,
            handle_type,
        )?;
        // SAFETY: The alias belongs to this device and remains live through the probe.
        let requirements = unsafe { device.raw.get_buffer_memory_requirements(alias.handle) };
        if requirements.size != PROBE_ALIAS_BYTES
            || !VIRTUAL_UNIT_BYTES.is_multiple_of(requirements.alignment)
        {
            return Ok(None);
        }
        let first_end = VIRTUAL_UNIT_BYTES.max(import.alignment());
        let second_size =
            (PROBE_SECOND_OFFSET + VIRTUAL_UNIT_BYTES).next_multiple_of(import.alignment());
        let end = first_end + second_size;
        let backing = GuestBacking::new(end as usize)
            .map_err(|_| Error::Unsupported("guest memory backing for a sparse buffer probe"))?;
        let import_range = |range| {
            let pages = GuestMemoryPages::new(&backing, vec![range], import)?;
            Buffer::import_guest(device.clone(), pages, GuestMemoryUse::Bindings)
        };
        let first = import_range(0..first_end)?;
        let second = import_range(first_end..end)?;
        let bindable = |source: &Buffer| {
            !source.is_dedicated() && requirements.memory_type_bits & (1 << source.memory_type) != 0
        };
        if !bindable(&first) || !bindable(&second) {
            return Ok(None);
        }
        let binds = [
            vk::SparseMemoryBind::default()
                .size(VIRTUAL_UNIT_BYTES)
                .memory(first.memory),
            vk::SparseMemoryBind::default()
                .resource_offset(VIRTUAL_UNIT_BYTES)
                .size(VIRTUAL_UNIT_BYTES)
                .memory(second.memory)
                .memory_offset(PROBE_SECOND_OFFSET),
        ];
        let buffers = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(alias.handle)
            .binds(&binds)];
        let info = vk::BindSparseInfo::default().buffer_binds(&buffers);
        let fence = Fence::new(device.clone(), false, FencePurpose::Render)?;
        // SAFETY: The queue has sparse binding and has no other users yet. Both nondedicated
        // imports admit the aligned binds and live through the fence wait.
        unsafe { device.raw.queue_bind_sparse(queue, &[info], fence.handle)? };
        wait_for_probe(&fence)?;
        if !check_alias_bytes(device, queue, &alias, &first, &backing, &fence)? {
            return Ok(None);
        }
        Ok(Some(Self {
            handle_type,
            alignment: requirements.alignment,
            memory_types: requirements.memory_type_bits,
            max_size,
        }))
    }
}

/// The largest sparse buffer of `flags` and `usage` that imports of `handle_type` can back
/// without a dedicated allocation, the lesser of `maxBufferSize` and `sparseAddressSpaceSize`;
/// zero when they cannot back one.
pub(super) fn importable_sparse_size(
    device: &Device,
    flags: vk::BufferCreateFlags,
    usage: vk::BufferUsageFlags,
    handle_type: vk::ExternalMemoryHandleTypeFlags,
) -> u64 {
    let external = vk::PhysicalDeviceExternalBufferInfo::default()
        .flags(flags)
        .usage(usage)
        .handle_type(handle_type);
    let mut properties = vk::ExternalBufferProperties::default();
    // SAFETY: The physical device belongs to the live instance, and the structures describe
    // the device's selected external import.
    unsafe {
        device
            .instance
            .raw
            .get_physical_device_external_buffer_properties(
                device.physical,
                &external,
                &mut properties,
            );
    }
    let external_memory = properties
        .external_memory_properties
        .external_memory_features;
    if !external_memory.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        || external_memory.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)
    {
        return 0;
    }
    sparse_buffer_limit(device)
}

/// The largest sparse buffer the device creates: the lesser of `maxBufferSize` and
/// `sparseAddressSpaceSize`.
pub(super) fn sparse_buffer_limit(device: &Device) -> u64 {
    let mut limits = vk::PhysicalDeviceVulkan13Properties::default();
    let mut device_properties = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
    // SAFETY: The physical device belongs to the live instance, and the structure describes its
    // Vulkan 1.3 properties.
    unsafe {
        device
            .instance
            .raw
            .get_physical_device_properties2(device.physical, &mut device_properties);
    }
    limits
        .max_buffer_size
        .min(device.limits().sparse_address_space_size)
}

fn check_alias_bytes(
    device: &Arc<Device>,
    queue: vk::Queue,
    alias: &Buffer,
    first: &Buffer,
    backing: &GuestBacking,
    fence: &Fence,
) -> Result<bool> {
    const READ_WORD: u32 = 0x5a31_8e47;
    const WRITE_WORD: u32 = 0xc742_1db8;
    const WORD_BYTES: usize = size_of::<u32>();

    backing
        .write(first.size + PROBE_SECOND_OFFSET, &READ_WORD.to_le_bytes())
        .map_err(|_| Error::Unsupported("initializing the sparse import probe"))?;
    backing
        .write(0, &[0; 2 * WORD_BYTES])
        .map_err(|_| Error::Unsupported("clearing the sparse import probe output"))?;
    let commands = Commands::light(device)?;
    let command = commands.buffers[0];
    let copy = vk::BufferCopy::default()
        .src_offset(VIRTUAL_UNIT_BYTES)
        .dst_offset(WORD_BYTES as u64)
        .size(WORD_BYTES as u64);
    fence.reset()?;
    // SAFETY: The unpublished queue and the command lease are exclusive to the probe.
    // The sparse bind completed. The copy reads the second unit and writes the second word
    // of the first unit through the ordinary import. The fill writes the first word through
    // the alias. These physical ranges are disjoint and all owners survive the fence wait.
    unsafe {
        device.raw.begin_command_buffer(
            command,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        device
            .raw
            .cmd_copy_buffer(command, alias.handle, first.handle, &[copy]);
        device
            .raw
            .cmd_fill_buffer(command, alias.handle, 0, WORD_BYTES as u64, WRITE_WORD);
        crate::graphics::memory_barrier(device, command);
        device.raw.end_command_buffer(command)?;
        let buffers = [command];
        device.raw.queue_submit(
            queue,
            &[vk::SubmitInfo::default().command_buffers(&buffers)],
            fence.handle,
        )?;
    }
    wait_for_probe(fence)?;
    let mut bytes = [0; 2 * WORD_BYTES];
    backing
        .read(0, &mut bytes)
        .map_err(|_| Error::Unsupported("reading the sparse import probe output"))?;
    let (written, copied) = bytes.split_at(WORD_BYTES);
    Ok(written == WRITE_WORD.to_le_bytes() && copied == READ_WORD.to_le_bytes())
}

pub(crate) fn wait_for_probe(fence: &Fence) -> Result<()> {
    if let Err(error) = fence.wait_native() {
        if error != vk::Result::ERROR_DEVICE_LOST {
            complete_before_drop(|| fence.wait_native().map_err(Into::into));
        }
        return Err(error.into());
    }
    Ok(())
}
