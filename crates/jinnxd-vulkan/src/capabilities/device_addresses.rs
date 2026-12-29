//! Whether shaders can reach buffers and imported guest memory through device
//! addresses.
use super::{Features, Probe};
use crate::{GUEST_IMPORT_MAX_BYTES, GuestMemoryImport};
use std::ffi::CStr;

/// Whether the device supports global memory through device addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceAddresses {
    /// Buffers have device addresses, and guest memory imports through
    /// `import`.
    Supported { import: GuestMemoryImport },
    /// The first requirement the device lacks.
    Missing(DeviceAddressFeature),
}

/// A device requirement of global memory through device addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceAddressFeature {
    BufferDeviceAddress,
    ShaderInt64,
    /// A way to import guest memory.
    GuestMemoryImport,
}

impl std::fmt::Display for DeviceAddressFeature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BufferDeviceAddress => f.write_str("the bufferDeviceAddress feature"),
            Self::ShaderInt64 => f.write_str("the shaderInt64 feature"),
            Self::GuestMemoryImport => write!(
                f,
                "VK_EXT_external_memory_dma_buf with VK_KHR_external_memory_fd (Linux), or \
                 VK_EXT_external_memory_host with a minImportedHostPointerAlignment that \
                 divides {} MiB",
                GUEST_IMPORT_MAX_BYTES >> 20
            ),
        }
    }
}

impl DeviceAddresses {
    /// On Linux a dma-buf import comes first: amdgpu imports host pointers
    /// of anonymous memory only, and guest DRAM is a memfd.
    pub(super) fn new(probe: &Probe, features: &Features) -> Self {
        let imports = &probe.properties.guest_memory_imports;
        let host_pointer = imports.host_pointer_alignment.filter(|alignment| {
            alignment.is_power_of_two() && GUEST_IMPORT_MAX_BYTES.is_multiple_of(*alignment)
        });
        let import = if cfg!(target_os = "linux") && imports.dma_buf {
            Some(GuestMemoryImport::DmaBuf)
        } else {
            host_pointer.map(|alignment| GuestMemoryImport::HostPointer { alignment })
        };
        match import {
            _ if !features.buffer_device_address => {
                Self::Missing(DeviceAddressFeature::BufferDeviceAddress)
            }
            _ if !features.shader_int64 => Self::Missing(DeviceAddressFeature::ShaderInt64),
            Some(import) => Self::Supported { import },
            None => Self::Missing(DeviceAddressFeature::GuestMemoryImport),
        }
    }

    /// The error of a failed guest translation. An Ampere access that no
    /// storage buffer binds needs device addresses; on a device without
    /// them the error names the requirement it lacks.
    #[cold]
    pub fn translation_error(self, error: jinnxd_shader::spirv::ShaderError) -> crate::Error {
        use jinnxd_shader::{GlobalMemoryError, spirv::ShaderError};
        match (&error, self) {
            (
                ShaderError::Global(
                    GlobalMemoryError::UnresolvedAddress { .. }
                    | GlobalMemoryError::StorageBufferLimit,
                ),
                Self::Missing(feature),
            ) => crate::Error::MissingDeviceFeature(feature),
            _ => crate::Error::GuestShader(error),
        }
    }

    pub(crate) fn supported(self) -> bool {
        matches!(self, Self::Supported { .. })
    }

    /// The guest memory import, or the missing requirement as an error.
    pub fn import(self) -> crate::Result<GuestMemoryImport> {
        match self {
            Self::Supported { import } => Ok(import),
            Self::Missing(feature) => Err(crate::Error::MissingDeviceFeature(feature)),
        }
    }
}

impl GuestMemoryImport {
    /// The device extensions the import needs.
    pub(super) fn extensions(self) -> &'static [&'static CStr] {
        match self {
            Self::DmaBuf => &[
                c"VK_KHR_external_memory_fd",
                c"VK_EXT_external_memory_dma_buf",
            ],
            Self::HostPointer { .. } => &[c"VK_EXT_external_memory_host"],
        }
    }
}
