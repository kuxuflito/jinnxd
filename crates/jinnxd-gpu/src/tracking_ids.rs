//! The memory tracking ids of the GPU's handles. A resource that writes
//! guest memory exempts the handles of its own id, so each kind of handle
//! has an id of its own.

/// Handles on guest memory that no GPU resource writes: parked channel
/// values and captured shader code.
pub(crate) const UNOWNED_RESOURCE: i32 = 0;
/// Buffer regions.
pub(crate) const BUFFER_RESOURCE: i32 = 1;
/// Texture regions.
pub(crate) const TEXTURE_RESOURCE: i32 = 2;
/// Texture and sampler descriptor pools.
pub(crate) const POOL_RESOURCE: i32 = 3;
/// Host driver pool chunks, which keep their own copy of pool bytes in device memory. Texels
/// stored into guest memory signal them so the chunks upload the stored bytes.
pub(crate) use jinnxd_memory::HOST_DRIVER_BUFFER_RESOURCE;
/// Write watches, whose id the memory crate owns because writers outside
/// the GPU signal them too.
pub(crate) use jinnxd_memory::WATCH_RESOURCE;
