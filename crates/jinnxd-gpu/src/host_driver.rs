//! The hook through which a host graphics driver (`jinnxd-nvn`) drives the renderer: its
//! executor runs on the back, which owns the renderer's one producer, in the order of the
//! front's records, and before each display frame is presented. Its textures are host images it
//! owns (`GuestImage`), and the display asks it for the frames it queued. The driver keeps its
//! own queue of submissions; the GPU runtime only tells the back when to drain it.
use crate::{TextureCache, TextureInfo, support_buffer::SupportBufferUpdater};
use jinnxd_common::host_time::HostInstant;
use jinnxd_vulkan::{
    Format,
    gal::{GalProducer, TextureView},
};
use std::sync::Arc;

pub type HostDriverError = Box<dyn std::error::Error + Send + Sync>;

/// A host-driver executor failure, retaining its cause through GPU and session reporting.
#[derive(Debug)]
pub struct HostDriverFailure {
    pub(crate) cause: HostDriverError,
}
impl std::fmt::Display for HostDriverFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self.cause.as_ref(), formatter)
    }
}
impl std::error::Error for HostDriverFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.cause.as_ref())
    }
}
/// A guest thread's failure in a host-driver call, retained as the source of the session's
/// error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostDriverCallFailed {
    /// Why the call could not complete.
    pub cause: String,
}
impl std::fmt::Display for HostDriverCallFailed {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.cause)
    }
}
impl std::error::Error for HostDriverCallFailed {}
/// What the host driver gave as the cause of `error`, the executor's failure or a guest thread's
/// failed call, found in its source chain; none for a failure of anything else.
pub fn host_driver_cause<'a>(
    error: &'a (dyn std::error::Error + 'static),
) -> Option<&'a dyn std::fmt::Display> {
    std::iter::successors(Some(error), |error| error.source()).find_map(|error| {
        let failure = error.downcast_ref::<HostDriverFailure>();
        failure
            .map(|failure| failure as &dyn std::fmt::Display)
            .or_else(|| {
                let call = error.downcast_ref::<HostDriverCallFailed>();
                call.map(|call| call as &dyn std::fmt::Display)
            })
    })
}
/// An entry rejected an operation, retained as an executor failure's typed cause.
#[derive(Debug)]
pub struct HostDriverUnsupported {
    /// The entry whose operation could not execute.
    pub entry: std::borrow::Cow<'static, str>,
    /// The operation or argument the entry could not implement.
    pub what: String,
}
impl std::fmt::Display for HostDriverUnsupported {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{}: the host driver does not support {}",
            self.entry, self.what
        )
    }
}
impl std::error::Error for HostDriverUnsupported {}

/// An installed executor and the memory of its process.
pub(crate) type InstalledDriver = (
    Box<dyn HostDriverExecutor>,
    jinnxd_kernel::RetainedProcessMemory,
);

/// The host driver's half that runs on the back.
pub trait HostDriverExecutor: Send {
    /// Runs every submission the driver has queued. Returns when to run it again if no work
    /// arrives before then, for work it holds back; none when it holds none.
    fn run(
        &mut self,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<HostInstant>, HostDriverError>;
    /// Whether the presenting queue has recorded this frame's position into the renderer stream.
    fn frame_ready(&self, value: u64) -> bool;
    /// A view as `surface` of the driver's image whose storage starts at process address
    /// `address`, which the display presents in place of the texture cache's texture; none for
    /// storage the driver keeps no image of.
    fn frame(
        &mut self,
        address: u64,
        surface: &TextureInfo,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<TextureView>, HostDriverError>;
}

/// What the back lends the executor while it runs.
pub struct HostDriverContext<'a> {
    pub(crate) gal: &'a mut GalProducer,
    /// The process's texture cache, which the emulated GPU's display frames also look up.
    pub(crate) textures: &'a mut TextureCache,
    /// The shared compiler, which translates and builds the driver's programs.
    pub(crate) compiler: &'a Arc<jinnxd_vulkan::compute::ComputeCompiler>,
    /// The process's shader disk cache; none disables persistence so guest programs do not reach
    /// the compiler's default cache of renderer programs.
    pub(crate) shader_cache: Option<jinnxd_vulkan::compute::ShaderCacheHandle>,
    /// The programs preparing shaders stored for the host driver, which a program the compiler
    /// does not hold takes before it is translated.
    pub(crate) prewarmer: Option<&'a Arc<crate::shader_prewarm::Prewarmer>>,
    /// Inline translations waiting for native creation to finish before saving to disk.
    pub(crate) shader_saves: &'a mut crate::physical_memory::ProgramSaveQueue,
    /// The 3D support data the translated programs read, which the emulated GPU's draws also
    /// write.
    pub(crate) support: &'a mut SupportBufferUpdater,
    /// The support data of compute dispatches, which emulated compute launches also write.
    pub(crate) compute_support: &'a mut SupportBufferUpdater,
}
impl HostDriverContext<'_> {
    pub fn gal(&mut self) -> &mut GalProducer {
        self.gal
    }
    /// The support data of the bound color targets: each target's format, whose channel order
    /// and normalized bits the fragment stage converts its outputs for, and whether it blends.
    pub fn set_color_targets(&mut self, targets: [(Option<Format>, bool); 8]) {
        let host_bgra = self.gal.device().capabilities().shader_host().bgra_formats;
        for (slot, (format, blend)) in targets.into_iter().enumerate() {
            if !host_bgra {
                let bgra = format.is_some_and(crate::support_buffer::is_bgr);
                self.support.set_render_target_is_bgra(slot, bgra);
            }
            self.support.set_render_target_unorm_bits(slot, format);
            self.support.set_render_target_blend_enable(slot, blend);
        }
    }
    /// The window offset that fragment coordinates count from.
    pub fn set_window_offset(&mut self, offset: [i32; 2]) {
        self.support.set_window_offset(offset);
    }
    /// The guest instance ID of the next draw's first instance.
    pub fn set_first_instance_id(&mut self, id: u32) {
        self.support.set_first_instance_id(id);
    }
    /// The parameter word offset and flags of the shader support layout.
    pub fn set_indirect_draw_parameter_offset(&mut self, word: u32) {
        self.support.set_indirect_draw_parameter_offset(word);
    }
    /// The samples alpha to coverage covers.
    pub fn set_alpha_to_coverage_samples(&mut self, samples: u32) {
        self.support.set_alpha_to_coverage_samples(samples);
    }
    /// The device addresses of the GPU table directory, copy table directory and fault status
    /// block, shared by draws and dispatches.
    pub fn set_device_tables(&mut self, addresses: [u64; 3]) {
        self.support.set_device_tables(addresses);
        self.compute_support.set_device_tables(addresses);
    }
    /// The device addresses of the segment table and the segment summary that address accesses
    /// in the segment form read, shared by draws and dispatches. They take the places of the
    /// table form's directories.
    pub fn set_address_segments(&mut self, table: u64, summary: u64) {
        self.set_device_tables([table, summary, 0]);
        self.set_device_direct_directory(0);
    }
    /// The device address of the direct physical-leaf read directory, shared by draws and
    /// dispatches.
    pub fn set_device_direct_directory(&mut self, address: u64) {
        self.support.set_device_direct_directory(address);
        self.compute_support.set_device_direct_directory(address);
    }
    /// The draw support data and whether it changed since the last call. Programs read it at
    /// `jinnxd_shader::spirv::SUPPORT_BUFFER_BINDING`.
    pub fn support_data(&mut self) -> (&[u8], bool) {
        self.support.take_bytes()
    }
    /// The compute support data and whether it changed since the last call.
    pub fn compute_support_data(&mut self) -> (&[u8], bool) {
        self.compute_support.take_bytes()
    }
}
