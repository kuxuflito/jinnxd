//! Compare host layouts with readable extents of the game's driver entries. A builder's
//! extent is what `SetDefaults` writes, an object's what `Initialize` writes up to its first
//! call or computed jump. Missing entries are skipped. An unread extent uses its recorded
//! build value when one exists.
use super::{
    ReleaseError,
    family::{BuildFacts, Family},
};
use crate::{
    device,
    device_information::{Calls, Extent, written_extent},
    dlss, event,
    lookup::Lookup,
    memory,
    module::ModuleImage,
    objects, program, queue, sampler, state, sync, texture, window,
};

/// The entry, how far it runs and the host's layout end.
const LAYOUTS: &[(&str, Calls, u64)] = &[
    (
        "nvnProgramBuilderSetDefaults",
        Calls::Follow,
        program::BUILDER_END as u64,
    ),
    (
        "nvnDeviceBuilderSetDefaults",
        Calls::Follow,
        device::BUILDER_END as u64,
    ),
    (
        "nvnBufferBuilderSetDefaults",
        Calls::Follow,
        memory::BUFFER_BUILDER_END as u64,
    ),
    (
        "nvnWindowBuilderSetDefaults",
        Calls::Follow,
        window::BUILDER_END as u64,
    ),
    (
        "nvnEventBuilderSetDefaults",
        Calls::Follow,
        event::BUILDER_END as u64,
    ),
    (
        "nvnSamplerBuilderSetDefaults",
        Calls::Follow,
        sampler::BUILDER_END as u64,
    ),
    (
        "nvnTextureBuilderSetDefaults",
        Calls::Follow,
        texture::BUILDER_END as u64,
    ),
    (
        "nvnTextureViewSetDefaults",
        Calls::Follow,
        texture::VIEW_SIZE as u64,
    ),
    (
        "nvnBlendStateSetDefaults",
        Calls::Follow,
        state::blend::SIZE as u64,
    ),
    (
        "nvnChannelMaskStateSetDefaults",
        Calls::Follow,
        state::channel_mask::SIZE as u64,
    ),
    (
        "nvnColorStateSetDefaults",
        Calls::Follow,
        state::color::SIZE as u64,
    ),
    (
        "nvnDepthStencilStateSetDefaults",
        Calls::Follow,
        state::depth_stencil::SIZE as u64,
    ),
    (
        "nvnMultisampleStateSetDefaults",
        Calls::Follow,
        state::multisample::SIZE as u64,
    ),
    (
        "nvnPolygonStateSetDefaults",
        Calls::Follow,
        state::polygon::SIZE as u64,
    ),
    (
        "nvnVertexAttribStateSetDefaults",
        Calls::Follow,
        state::vertex_attribute::SIZE as u64,
    ),
    (
        "nvnVertexStreamStateSetDefaults",
        Calls::Follow,
        state::vertex_stream::SIZE as u64,
    ),
    (
        "nvnBufferInitialize",
        Calls::Stop,
        memory::BUFFER_END as u64,
    ),
    (
        "nvnCommandBufferInitialize",
        Calls::Stop,
        objects::ID_END as u64,
    ),
    (
        "nvnSamplerInitialize",
        Calls::Stop,
        sampler::SAMPLER_END as u64,
    ),
    (
        "nvnSamplerPoolInitialize",
        Calls::Stop,
        objects::ID_END as u64,
    ),
    (
        "nvnTexturePoolInitialize",
        Calls::Stop,
        objects::ID_END as u64,
    ),
    ("nvnSyncInitialize", Calls::Stop, sync::OBJECT_END as u64),
    ("nvnWindowInitialize", Calls::Stop, objects::ID_END as u64),
    ("nvnEventInitialize", Calls::Stop, event::OBJECT_END as u64),
    (
        "nvnDlssNetworkBuilderSetDefaults",
        Calls::Follow,
        dlss::BUILDER_END as u64,
    ),
    (
        "nvnDlssParametersSetDefaults",
        Calls::Follow,
        dlss::PARAMS_END as u64,
    ),
    (
        "nvnDlssNetworkInitialize",
        Calls::Stop,
        objects::ID_END as u64,
    ),
];
const TEXTURE_INITIALIZE: &str = "nvnTextureInitialize";

/// Window layout ends for 20.5.15 through 21.4.4. Full initialization clears 0x218 bytes.
pub(super) const WINDOW_EXTENTS_20_5_15: &[(&str, u64)] = &[
    ("nvnWindowBuilderSetDefaults", 0x60),
    ("nvnWindowInitialize", 0x218),
];

/// Window layout ends, with Initialize measured up to its first call. Its full
/// initialization clears 0x228 bytes.
pub(super) const WINDOW_EXTENTS_22_2_8: &[(&str, u64)] = &[
    ("nvnWindowBuilderSetDefaults", 0x70),
    ("nvnWindowInitialize", 0x78),
];

/// Refuses a host layout that exceeds a readable driver extent; unread entries are not checked.
pub(super) fn check(
    image: &ModuleImage,
    lookup: &Lookup,
    marker: &str,
    family: &Family,
    build: &BuildFacts,
    sdk: super::build::SdkFacts,
) -> Result<(), ReleaseError> {
    let storage = build.texture_storage;
    let texture_end = texture::CONTENTS_END
        .max(storage.class_offset + storage.class_bytes())
        .max(storage.size_offset + size_of::<u64>() as u64);
    let texture = (TEXTURE_INITIALIZE, Calls::Stop, texture_end);
    let memory_pool = (
        "nvnMemoryPoolBuilderSetDefaults",
        Calls::Follow,
        u64::from(build.memory_pool_builder_end),
    );
    let queue = (
        "nvnQueueBuilderSetDefaults",
        Calls::Follow,
        u64::from(queue::builder_end(sdk)),
    );
    let pool = (
        "nvnMemoryPoolInitialize",
        Calls::Stop,
        u64::from(memory::pool_end(family)),
    );
    for &(entry, calls, host) in LAYOUTS
        .iter()
        .chain([&memory_pool, &texture, &queue, &pool])
    {
        let Some(procedure) = lookup.procedure(entry) else {
            continue;
        };
        let mut extent = written_extent(image, procedure, calls);
        if let Extent::Unread { .. } = extent
            && let Some(&(_, recorded)) = build
                .object_extents
                .iter()
                .find(|&&(name, _)| name == entry)
        {
            extent = Extent::Read(recorded);
        }
        match extent {
            Extent::Read(driver) if host > driver => {
                return Err(ReleaseError::LayoutPastExtent {
                    marker: marker.to_owned(),
                    entry,
                    host,
                    driver,
                });
            }
            Extent::Read(_) => {}
            Extent::Unread { offset, word } => {
                log::info!(target: "Nvn",
                    "NVN release {marker}: extent of {entry} unread at {offset:#x} ({word:#010x}); not checked",
                );
            }
        }
    }
    Ok(())
}
