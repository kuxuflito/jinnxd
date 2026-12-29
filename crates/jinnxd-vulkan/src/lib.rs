//! Shared Vulkan resources and presentation, independent of window events.
mod allocation_policy;
mod async_submit;
mod surface;
#[derive(Debug)]
pub enum Error {
    Unsupported(&'static str),
    Vulkan(ash::vk::Result),
    Message(String),
    /// The requested device and driver build are absent from the loader.
    HeadlessDeviceMissing(String),
    /// More than one device and driver build report the requested identifier.
    HeadlessDeviceAmbiguous(String),
    InvalidComputeLimits,
    InvalidComputeInput(&'static str),
    GuestShader(jinnxd_shader::spirv::ShaderError),
    CompilePanicked,
    Worker(std::io::Error),
    /// Guest frame telemetry failed to record a presentation.
    FrameEvents(std::io::Error),
    /// The work needs more than a device limit admits, such as a storage
    /// descriptor larger than maxStorageBufferRange. Callers may skip it.
    DeviceLimit(&'static str),
    /// A shader needs `used` of the device limit `limit`, more than the
    /// `supported` the device has; `shader` identifies its module.
    ShaderLimit {
        limit: &'static str,
        shader: u64,
        used: u32,
        supported: u32,
    },
    GalResourceRendererMismatch,
    /// The driver requires the resource to have its own allocation, so it
    /// cannot be placed in a pool block.
    DedicatedAllocationRequired,
    /// Texture data did not decode or encode on the CPU.
    Texture(jinnxd_texture::LayoutError),
    /// The work needs device addresses and the device lacks this
    /// requirement of them.
    MissingDeviceFeature(DeviceAddressFeature),
    /// `/dev/udmabuf` could not be opened, or refused to make a dma-buf of
    /// guest memory.
    Udmabuf(std::io::Error),
    /// Guest memory pages could not be prepared for an import: marked as
    /// imported, committed, or composed into one view for a host pointer.
    GuestPages(jinnxd_memory::GuestMemoryError),
    /// Allocating or importing memory would pass the kernel driver's limit on the processor's
    /// memory the GPU maps.
    MappedMemoryShortfall(MappedMemoryShortfall),
    Shared(std::sync::Arc<Error>),
    /// The game is stopping, so the host driver submits nothing more.
    Stopped,
    /// A game session failed: the failure names its thread, stage and
    /// cause.
    Session(Box<dyn std::error::Error + Send + Sync>),
}
impl Error {
    fn is_device_lost(&self) -> bool {
        match self {
            Self::Vulkan(error) => *error == ash::vk::Result::ERROR_DEVICE_LOST,
            Self::Shared(error) => error.is_device_lost(),
            _ => false,
        }
    }
}
pub type Result<T> = std::result::Result<T, Error>;
impl From<ash::vk::Result> for Error {
    fn from(e: ash::vk::Result) -> Self {
        Self::Vulkan(e)
    }
}
impl From<std::sync::Arc<Error>> for Error {
    fn from(error: std::sync::Arc<Error>) -> Self {
        std::sync::Arc::try_unwrap(error).unwrap_or_else(Self::Shared)
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(s) => write!(f, "unsupported Vulkan capability: {s}"),
            Self::Vulkan(e) => write!(f, "Vulkan: {e:?}"),
            Self::Message(s) => f.write_str(s),
            Self::HeadlessDeviceMissing(id) => write!(f, "Vulkan device {id} is unavailable"),
            Self::HeadlessDeviceAmbiguous(id) => {
                write!(f, "Multiple Vulkan devices report the identifier {id}")
            }
            Self::InvalidComputeLimits => f.write_str("invalid compute limits"),
            Self::InvalidComputeInput(s) => write!(f, "invalid compute input: {s}"),
            Self::GuestShader(e) => write!(f, "{e}"),
            Self::CompilePanicked => f.write_str("compute compiler panicked"),
            Self::Stopped => f.write_str("the game is stopping"),
            Self::Worker(e) => write!(f, "compute worker startup: {e}"),
            Self::FrameEvents(error) => write!(f, "frame events: {error}"),
            Self::DeviceLimit(s) => write!(f, "exceeds a device limit: {s}"),
            Self::ShaderLimit {
                limit,
                shader,
                used,
                supported,
            } => write!(
                f,
                "shader {shader:016x} needs {used} of {limit}; the device supports {supported}"
            ),
            Self::GalResourceRendererMismatch => {
                f.write_str("GAL resource belongs to another renderer")
            }
            Self::DedicatedAllocationRequired => {
                f.write_str("the resource requires a dedicated allocation")
            }
            Self::Texture(error) => write!(f, "texture conversion: {error}"),
            Self::MissingDeviceFeature(feature) => {
                write!(f, "device addresses need {feature}, which the device lacks")
            }
            Self::Udmabuf(error) => write!(f, "dma-buf of guest memory from /dev/udmabuf: {error}"),
            Self::GuestPages(error) => write!(f, "guest memory pages for an import: {error}"),
            Self::MappedMemoryShortfall(shortfall) => shortfall.fmt(f),
            Self::Shared(error) => error.fmt(f),
            Self::Session(failure) => failure.fmt(f),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Shared(error) => Some(error.as_ref()),
            Self::FrameEvents(error) => Some(error),
            Self::Udmabuf(error) => Some(error),
            Self::GuestPages(error) => Some(error),
            Self::Texture(error) => Some(error),
            // Its message is the failure's own, so its source comes next.
            Self::Session(failure) => failure.source(),
            _ => None,
        }
    }
}
mod channel_queues;
pub use channel_queues::{FollowScope, GpuQueue, GpuQueues};
mod depth_clip_range;
mod device;
mod device_memory;
mod mapped_memory;
pub use device::{Device, HeadlessDevice, Instance, Queue, SurfaceRef, ValidationLog};
pub use device_memory::DeviceMemoryStats;
pub use mapped_memory::{MappedMemoryShortfall, carried_shortfall};
mod allocation_domain;
mod buffer_memory;
mod guest_memory;
pub use guest_memory::{
    GUEST_IMPORT_MAX_BYTES, GUEST_IMPORT_MAX_RANGES, GuestMemoryImport, GuestMemoryPages,
    GuestMemoryUse,
};
mod composition;
mod descriptor_pool;
mod memory_pool;
mod resources;
pub use composition::{
    Aspect, Frame, GamePicture, Overlay, OverlayContext, OverlayPrepareContext, OverlayResources,
    OverlayRetained, game_rows,
};
mod presentation;
pub use presentation::{
    AntiAliasing, Capture, GameCapture, PresentOutcome, PresentationEffectStatus,
    PresentationSettings, Presenter, ScalingFilter,
};
mod submission_service;
pub(crate) use submission_service::ReadbackRequest;
pub use submission_service::SubmissionService;
#[cfg(feature = "fault-injection")]
pub mod fault;
mod fault_hooks;

pub mod compute;
pub mod driver;

pub mod gal;
pub mod graphics;

pub mod intro;
pub mod mist;
mod overlay_pass;
mod overlay_stack;
pub use overlay_stack::OverlayStack;
pub mod ui;

mod capabilities;
pub use capabilities::{
    Capabilities, DeviceAddressFeature, DeviceAddresses, DeviceSettings, Features, GpuAccuracy,
    HardwareInfo, MemoryType, Quirks, ShadingRate, SubgroupSupport, Vendor,
};
mod format;
pub use format::{Format, FormatNumericClass, FormatSupport};

mod pci;
pub use pci::PciAddress;
mod renderdoc;
pub use renderdoc::{RenderDocCapture, RenderDocStatus};

mod allocation_profile;
pub use allocation_profile::{AllocationProfile, TitleMemory};
pub(crate) use allocation_profile::{
    AllocationProfileKey, AllocationProfileRegistration, AllocationProfileUsage, HeldMemory,
};

mod shader_statistics;
pub use shader_statistics::compiled_shader_objects;
mod shader_waits;
pub use shader_waits::{ShaderWait, longest_shader_wait};

#[cfg(test)]
mod command_trace;
#[cfg(test)]
#[path = "../tests/common/image_creation.rs"]
mod image_fixture;
#[cfg(test)]
mod test_devices;

#[cfg(test)]
extern crate self as jinnxd_vulkan;
