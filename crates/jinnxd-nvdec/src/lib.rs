//! The data side of NVDEC: guest surfaces in device memory, the surface cache
//! shared by the decoders, and the codec selector. The guest VP9 structures
//! live in `jinnxd_vp9::guest`, the H.264 and VP8 picture setups in
//! `jinnxd-codec`.
//!
//! The device (registers, decoder contexts, Host1x) is not here; it reaches
//! guest memory through [`DeviceMemory`].

mod cache;
mod error;
mod image;
mod layout;
mod memory;
mod surface;
mod types;

pub use cache::{DecoderId, SurfaceCache, SurfaceId, SurfaceRequest};
pub use error::NvdecError;
pub use image::{
    SurfaceWriteScratch, read_surface, write_surface_fields_with_scratch,
    write_surface_with_scratch,
};
pub use memory::{AcquiredWriter, DeviceMemory, OutputSpan, WritableRegion, device_address};
pub use surface::{FrameField, NvdecSurface, PlanarSurface, PlanarSurfaceMut};
pub use types::ApplicationId;

#[cfg(test)]
mod reference;
