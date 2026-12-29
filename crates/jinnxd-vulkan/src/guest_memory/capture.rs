//! The transform feedback usage of the host driver's guest memory buffers, which transform
//! feedback captures into.
use super::{
    GuestMemoryUse,
    segments::AddressSegmentSupport,
    sparse_buffers::{
        ImportedSparseBuffers, importable_sparse_size, imported_sparse_alias_usage,
        native_sparse_alias_usage,
    },
};
use crate::{Device, device::NativeSparseBuffers, resources::Buffer};
use ash::vk;
use jinnxd_shader::device_address::SEGMENT_BYTES;

const CAPTURE: vk::BufferUsageFlags = vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
/// The size of the imports and sparse aliases whose requirements are compared.
const COMPARED_BYTES: u64 = 64 * 1024;

/// The transform feedback usage the host driver's guest memory buffers take: imports for
/// bindings, address segments and sparse aliases. They take it only where the device enables
/// transform feedback and admits each kind it makes with the usage as its probe admitted it
/// without, so the probes' outcomes do not depend on it. Otherwise they take none, and capture
/// fails where the game begins it. Logs the outcome.
pub(crate) fn capture_usage(
    device: &Device,
    imported: Option<&ImportedSparseBuffers>,
    native: Option<&NativeSparseBuffers>,
    segments: Option<&AddressSegmentSupport>,
) -> vk::BufferUsageFlags {
    match refusal(device, imported, native, segments) {
        None => {
            log::info!(target: "Gpu", "Transform feedback captures into guest memory");
            CAPTURE
        }
        Some(reason) => {
            log::info!(
                target: "Gpu",
                "Transform feedback captures nothing into guest memory: {reason}"
            );
            vk::BufferUsageFlags::empty()
        }
    }
}

/// The kind of guest memory buffer that refuses the transform feedback usage, if any.
fn refusal(
    device: &Device,
    imported: Option<&ImportedSparseBuffers>,
    native: Option<&NativeSparseBuffers>,
    segments: Option<&AddressSegmentSupport>,
) -> Option<&'static str> {
    if device.feedback.is_none() {
        return Some("the device does not enable transform feedback");
    }
    let keeps_requirements = |flags, usage, handle_type, size| {
        let requirements =
            |usage| Buffer::import_requirements(device, (flags, usage), handle_type, size);
        let (plain, capturing) = (requirements(usage), requirements(usage | CAPTURE));
        plain.size == capturing.size
            && plain.alignment == capturing.alignment
            && plain.memory_type_bits == capturing.memory_type_bits
    };
    if let Some(import) = &device.guest_import
        && device.capabilities().guest_memory_bindings
    {
        let (handle_type, usage) = (import.handle_type(), GuestMemoryUse::Bindings.usage());
        // SAFETY: The device's physical device belongs to its instance, a Vulkan 1.3 device.
        let imports = unsafe {
            crate::capabilities::imports_buffers(
                &device.instance.raw,
                device.physical,
                handle_type,
                usage | CAPTURE,
            )
        };
        if !imports
            || !keeps_requirements(
                vk::BufferCreateFlags::empty(),
                usage,
                handle_type,
                COMPARED_BYTES,
            )
        {
            return Some("imports of guest memory for bindings refuse it");
        }
    }
    if let Some(imported) = imported {
        let usage = imported_sparse_alias_usage(device);
        let flags = Buffer::SPARSE_ALIAS_FLAGS;
        if importable_sparse_size(device, flags, usage | CAPTURE, imported.handle_type)
            < imported.max_size
            || !keeps_requirements(flags, usage, imported.handle_type, COMPARED_BYTES)
        {
            return Some("sparse aliases of guest memory imports refuse it");
        }
    }
    if native.is_some()
        && !keeps_requirements(
            Buffer::SPARSE_ALIAS_FLAGS,
            native_sparse_alias_usage(device),
            vk::ExternalMemoryHandleTypeFlags::empty(),
            COMPARED_BYTES,
        )
    {
        return Some("sparse aliases of device memory refuse it");
    }
    if let Some(segments) = segments {
        let handle_type = segments.imports.unwrap_or_default();
        let (flags, usage) = (Buffer::SEGMENT_FLAGS, Buffer::SEGMENT_USAGE);
        if segments.imports.is_some_and(|handle_type| {
            importable_sparse_size(device, flags, usage | CAPTURE, handle_type) < SEGMENT_BYTES
        }) || !keeps_requirements(flags, usage, handle_type, SEGMENT_BYTES)
        {
            return Some("address segments refuse it");
        }
    }
    None
}
