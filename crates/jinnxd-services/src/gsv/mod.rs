//! The Switch 2 graphics supervisor (gsv): the user session that
//! `ISelfController` command 2000 returns, and the sessions opened through it.
//!
//! Every gsv session speaks TIPC only; CMIF requests to them are rejected.

/// A stand-in's log line, in the gsv log class.
macro_rules! stub {
    ($($rest:tt)+) => {
        $crate::stub!(class "ServiceGsv", $($rest)+)
    };
}
mod camera;
mod chat;
mod decode_ahead;
mod decode_worker;
mod display;
mod gpu;
mod image;
mod kuser;
mod native;
mod pool;
mod protocol;
mod removals;
mod syncpoint;
mod syncpoint_memory;
#[cfg(test)]
mod tests;
mod video;

use crate::{application::wire, display::DisplayManager, nv::NvDriver, nv::NvService};
use display::DisplaySession;
use gpu::GpuSession;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::RetainedProcessMemory;
use protocol::{
    AttachSyncpointMemory, BindNativeGpuMemory, BindNativeMemory, BootWithRemoteMemory,
    CalculateDecoderImagePool, CalculateInterModuleImageRequirements, CalculateNativeImageSize,
    Command315, CreateNativeImage, CreateNativeMemory, DoubleWord, Flag,
    InitializeDecoderImagePool, MapNativeImage, Request, UnmapNativeImage, Word,
};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use syncpoint::SyncpointSession;
use syncpoint_memory::SyncpointMemory;
use video::{DecoderCreator, EncoderCreator};

/// The owners gsv sessions serve requests with.
pub struct GraphicsSystem {
    nv: Arc<NvDriver>,
    /// The display the display sessions present to.
    display: Arc<DisplayManager>,
    /// The service process's handle to the application's supervisor session,
    /// created by the first `GetGraphicsSupervisor`.
    supervisor: Mutex<Option<u32>>,
    /// The native objects of each process a supervisor session serves, from
    /// `SetCurrentProcessHandle` until the session ends; the host NVN driver
    /// finds native image backings here. A lock rather than an owned table,
    /// because NVN entries read it from the guest's threads.
    native_by_process: Mutex<BTreeMap<u64, Arc<native::NativeObjects>>>,
}

impl GraphicsSystem {
    pub fn new(nv: Arc<NvDriver>, display: Arc<DisplayManager>) -> Arc<Self> {
        Arc::new(Self {
            nv,
            display,
            supervisor: Mutex::default(),
            native_by_process: Mutex::default(),
        })
    }

    /// Registers `native` as the native object table for `process_id`.
    fn register_native(&self, process_id: u64, native: Arc<native::NativeObjects>) {
        self.native_by_process
            .lock()
            .unwrap()
            .insert(process_id, native);
    }

    /// Removes `process_id`'s registration if it is still `native`.
    fn unregister_native(&self, process_id: u64, native: &Arc<native::NativeObjects>) {
        let mut registered = self.native_by_process.lock().unwrap();
        if registered
            .get(&process_id)
            .is_some_and(|current| Arc::ptr_eq(current, native))
        {
            registered.remove(&process_id);
        }
    }

    /// The guest memory `(address, page_aligned_size)` backing native image
    /// `image_id` in `process_id` (from `CreateNativeImage` or
    /// `InitializeDecoderImagePool`).
    pub fn native_image_backing(&self, process_id: u64, image_id: u32) -> Option<(u64, u64)> {
        let native = self
            .native_by_process
            .lock()
            .unwrap()
            .get(&process_id)?
            .clone();
        native.image_backing(image_id)
    }

    /// The handle of the application's one supervisor session, which every
    /// `GetGraphicsSupervisor` copies. The handle stays in the service
    /// process's table, so the session lasts as long as the application.
    pub(crate) fn supervisor_handle(
        self: &Arc<Self>,
        c: &mut RequestContext<'_>,
    ) -> Result<u32, ServiceFault> {
        let mut supervisor = self.supervisor.lock().unwrap();
        if let Some(handle) = *supervisor {
            return Ok(handle);
        }
        let handle = c.export_session(Arc::new(GraphicsSupervisor::new(self.clone())))?;
        *supervisor = Some(handle);
        Ok(handle)
    }
}

/// The gsv user session.
///
/// Boot, the context creation commands and the frame management boot are
/// stand-ins: they validate the request and keep nothing, because no later
/// command reads their state.
/// `SetCurrentProcessHandle` registers the process the driver sessions serve.
struct GraphicsSupervisor {
    system: Arc<GraphicsSystem>,
    /// Shared with the display sessions, which present from the process's
    /// memory.
    process: Arc<Mutex<Option<Process>>>,
    /// Shared with the display sessions, which present native images, and
    /// the video decoder sessions, which write pool images.
    native: Arc<native::NativeObjects>,
    /// The memory `AttachSyncpointMemory` attached, until the session closes.
    syncpoint_memory: Mutex<Option<SyncpointMemory>>,
}

/// The process registered with `SetCurrentProcessHandle`.
#[derive(Clone)]
struct Process {
    id: u64,
    memory: RetainedProcessMemory,
}

impl GraphicsSupervisor {
    fn new(system: Arc<GraphicsSystem>) -> Self {
        Self {
            system,
            process: Arc::default(),
            native: Arc::default(),
            syncpoint_memory: Mutex::default(),
        }
    }

    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Failure> {
        match c.command_id {
            4 => {
                let request: BootWithRemoteMemory = protocol::decode(c)?;
                let host = crate::receiving_host(c.host)?;
                host.close_handle(copied_handle(c)?)?;
                stub!(
                    "BootWithRemoteMemory",
                    "appletResourceUserId" = request.applet_resource_user_id,
                    "version" = format!("{:#x}", request.version),
                    "remoteMemoryUsage" = format!("{:#x}", request.remote_memory_usage),
                );
            }
            11 => {
                let handle = copied_handle(c)?;
                let host = crate::receiving_host(c.host)?;
                let process = host.process_from_handle(handle);
                host.close_handle(handle)?;
                let process = process.ok_or(GsvError::InvalidProcessHandle)?;
                self.system.register_native(process.id, self.native.clone());
                *self.process.lock().unwrap() = Some(Process {
                    id: process.id,
                    memory: process.resources.memory.clone(),
                });
            }
            101 => stub!("CreateContext"),
            // nn::gsv's boot sends 126 and reads one word; when it is 1 it
            // also sends 120. The meaning of both is undocumented; the
            // reference implementations answer 0.
            126 => {
                stub!("Command126");
                return Ok(wire::data(0u32.to_le_bytes()));
            }
            // `CreateNativeMemory`: the new memory's id.
            111 => {
                let request: CreateNativeMemory = protocol::decode(c)?;
                let id = self.native.create_memory(request.size)?;
                return Ok(wire::data(id.to_le_bytes()));
            }
            114 => {
                let request: BindNativeMemory = protocol::decode(c)?;
                self.native.bind_memory(
                    request.memory,
                    request.address,
                    request.size,
                    request.offset,
                )?;
            }
            // `BindNativeGpuMemory`: backs the whole memory with part of a
            // worker GPU memory.
            423 => {
                let request: BindNativeGpuMemory = protocol::decode(c)?;
                self.native
                    .bind_memory(request.memory, request.address, request.size, 0)?;
            }
            // `DestroyNativeMemory {u32 id}`.
            112 => {
                let Word(id) = protocol::decode(c)?;
                self.native.destroy_memory(id)?;
            }
            // `CreateNativeImage`: the new image's id.
            429 => {
                let request: CreateNativeImage = protocol::decode(c)?;
                let id = self
                    .native
                    .create_image(&request.preference, request.memory)?;
                return Ok(wire::data(id.to_le_bytes()));
            }
            // `QueryNativeImage {u32 image}` and `MapNativeImage`: the image's
            // GPU address (none for 428), offset in its memory and
            // descriptor, and flags.
            428 => {
                let Word(image) = protocol::decode(c)?;
                let descriptor = self.queried_image_descriptor(image)?;
                return Ok(Self::native_image_reply(0, descriptor));
            }
            426 => {
                let request: MapNativeImage = protocol::decode(c)?;
                let address = self.identity_mapped_image(&request)?;
                let surface = self.native.image_surface(request.image)?;
                let descriptor = surface.preference.descriptor()?;
                return Ok(Self::native_image_reply(address, descriptor));
            }
            // 426 maps nothing, so 427 only checks the image.
            427 => {
                let request: UnmapNativeImage = protocol::decode(c)?;
                self.native.image_surface(request.image)?;
            }
            // `DestroyNativeImage {u32 image}`.
            430 => {
                let Word(image) = protocol::decode(c)?;
                self.native.destroy_image(image)?;
            }
            // Nothing reads command 315's values.
            315 => {
                let request: Command315 = protocol::decode(c)?;
                stub!(
                    "Command315",
                    "image" = request.image,
                    "value" = request.value
                );
            }
            // `BootNativeMemoryManagement {u64 modes}`: the reply grants the
            // requested memory block modes, which nn::gs keeps.
            115 => {
                let DoubleWord(modes) = protocol::decode(c)?;
                return Ok(wire::data(modes.to_le_bytes()));
            }
            201 => stub!("CreateSyncptContext"),
            // `InitializeSyncptContext`: the syncpoint session.
            202 => {
                return Ok(wire::object(Arc::new(SyncpointSession::new(
                    self.system.nv.clone(),
                ))));
            }
            // `AttachSyncpointMemory`: the memory through which nn::syncpt
            // reads syncpoint values instead of asking the syncpoint session.
            // The supervisor session outlives an application that restarts
            // through a program switch, so a later attachment replaces the
            // earlier one.
            204 => {
                let mut attached = self.syncpoint_memory.lock().unwrap();
                if let Some(earlier) = attached.take() {
                    earlier.detach()?;
                }
                let (memory, reply) = SyncpointMemory::attach(c, self.system.nv.clone())?;
                *attached = Some(memory);
                return Ok(reply);
            }
            301 => stub!("CreateDisplayContext"),
            // `InitializeDisplayContext {u64 version}`: the display session.
            305 => {
                let DoubleWord(version) = protocol::decode(c)?;
                stub!(
                    "InitializeDisplayContext",
                    "version" = format!("{version:#x}")
                );
                return Ok(wire::object(Arc::new(DisplaySession::new(
                    &self.system.display,
                    self.native.clone(),
                    self.process.clone(),
                ))));
            }
            401 => stub!("CreateGpuContext"),
            402 => stub!("InitializeGpuContext"),
            // `CreateGpuSessionWithRemoteMemory {u64 version}`.
            497 => {
                let DoubleWord(version) = protocol::decode(c)?;
                stub!("CreateGpuSessionWithRemoteMemory", "version" = version);
                let process = self.process.lock().unwrap().clone();
                let process = process.ok_or(GsvError::NoProcess)?;
                return Ok(wire::object(Arc::new(GpuSession::new(
                    self.system.nv.clone(),
                    process,
                ))));
            }
            // `AttachGpuAddressSpace {u32 id}`: a server address space id
            // from GPU session command 33.
            434 => {
                let Word(id) = protocol::decode(c)?;
                stub!("AttachGpuAddressSpace", "id" = id);
            }
            // `CalculateNativeImageSize`: the bytes of `count` images.
            435 => {
                let request: CalculateNativeImageSize = protocol::decode(c)?;
                let size = request
                    .preference
                    .size()?
                    .checked_mul(u64::from(request.count))
                    .ok_or(GsvError::ImageTooLarge)?;
                return Ok(wire::data(size.to_le_bytes()));
            }
            1101 | 1102 => stub!("BootGraphicsFrameManagement", "command" = c.command_id),
            // `nn::camera::sdk::CreateCameraContext` sends 601 and then 602
            // `{u64 1}`, which returns the camera context; 603 destroys it.
            // jinnxd's camera context keeps nothing, so 601 and 603 do
            // nothing.
            601 | 603 => stub!("CameraContext", "command" = c.command_id),
            602 => {
                let DoubleWord(version) = protocol::decode(c)?;
                stub!("OpenCameraContext", "version" = version);
                let wake = crate::receiving_host(c.host)?.scheduler_wake();
                return Ok(wire::object(Arc::new(camera::CameraContext::new(&wake))));
            }
            // `nn::chat::gsv::Initialize` sends 1201 and then 1202, which
            // returns GameChat's graphics session.
            1201 | 1203 => stub!("ChatContext", "command" = c.command_id),
            1202 => return Ok(wire::object(Arc::new(chat::ChatSession::default()))),
            // `nn::gsv::shim::CalculateRequirements`: `{u64 size, u64
            // alignment}` of `count` inter-module images. nn::gsv raises the
            // alignment to at least a page; the reference implementations
            // report a page for these images.
            1510 => {
                let request: CalculateInterModuleImageRequirements = protocol::decode(c)?;
                let size = request
                    .preference
                    .size()?
                    .checked_mul(u64::from(request.count))
                    .ok_or(GsvError::ImageTooLarge)?;
                let mut reply = Vec::with_capacity(16);
                reply.extend(size.to_le_bytes());
                reply.extend(INTER_MODULE_IMAGE_ALIGNMENT.to_le_bytes());
                return Ok(wire::data(reply));
            }
            // `nn::gsv::shim::detail::InitializeInterModuleImageContext`
            // sends 1501 and then 1502, neither with arguments or output.
            1501 | 1502 => stub!("InterModuleImageContext", "command" = c.command_id),
            901..=903 | 905 | 906 | 911 | 912 | 961 | 991 | 1001..=1003 => return self.video(c),
            // `CreateNvDrv2UserSessionWithRemoteMemory`: an NV driver session
            // for the registered process, with nothing to initialize.
            1402 => {
                let process = self.process.lock().unwrap();
                let process = process.as_ref().ok_or(GsvError::NoProcess)?;
                return Ok(wire::object(NvService::for_process(
                    self.system.nv.clone(),
                    process.id,
                    process.memory.clone(),
                )));
            }
            _ => unreachable!(),
        }
        Ok(ServiceReply::default())
    }

    /// The video context and decoder image pool commands.
    fn video(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Failure> {
        match c.command_id {
            // The video decoder and encoder contexts keep nothing; 902, 905
            // and 906 return the decoder creator session, 1002 the encoder's.
            901 | 903 | 1001 | 1003 => stub!("VideoContext", "command" = c.command_id),
            902 => return Ok(self.decoder_creator()),
            // `CreateVideoDecoderCreatorUnlimited {u8 1}`, sent when
            // unlimited-resolution decoding is enabled, and
            // `CreateVideoDecoderCreatorWithVersion {u8, u64}` of newer SDKs.
            905 | 906 => {
                let Flag(flag) = protocol::decode(c)?;
                stub!(
                    "CreateVideoDecoderCreator",
                    "command" = c.command_id,
                    "flag" = flag
                );
                return Ok(self.decoder_creator());
            }
            1002 => return Ok(wire::object(Arc::new(EncoderCreator))),
            // `CalculateDecoderImagePoolBuffer`: `{u64 size, u64 alignment}`
            // of the pool memory.
            991 => {
                let request: CalculateDecoderImagePool = protocol::decode(c)?;
                let size = request
                    .preference
                    .layout()?
                    .pool_size(request.count)
                    .ok_or(GsvError::ImageTooLarge)?;
                let mut reply = [0; 16];
                reply[..8].copy_from_slice(&size.to_le_bytes());
                reply[8..].copy_from_slice(&pool::IMAGE_ALIGNMENT.to_le_bytes());
                return Ok(wire::data(reply));
            }
            // `InitializeDecoderImagePool`: the first image's handle; the
            // others follow it.
            911 => {
                let request: InitializeDecoderImagePool = protocol::decode(c)?;
                let process = self.process.lock().unwrap().clone();
                let process = process.ok_or(GsvError::NoProcess)?;
                let base = self.native.create_pool(
                    &request.preference,
                    request.count,
                    request.memory,
                    &process.memory,
                )?;
                return Ok(wire::data(base.to_le_bytes()));
            }
            // `FinalizeDecoderImagePool {u32 first image}`.
            912 => {
                let Word(base) = protocol::decode(c)?;
                self.native.finalize_pool(base)?;
            }
            // `GetCpuUserImageDescriptor {u32 image}`.
            961 => {
                let Word(image) = protocol::decode(c)?;
                let descriptor = self.native.pool_image(image)?.descriptor()?;
                return Ok(wire::data(descriptor));
            }
            _ => unreachable!(),
        }
        Ok(ServiceReply::default())
    }

    fn decoder_creator(&self) -> ServiceReply {
        wire::object(Arc::new(DecoderCreator {
            nv: self.system.nv.clone(),
            native: self.native.clone(),
        }))
    }
}

impl GraphicsSupervisor {
    /// The reply of 426 and 428: `{u64 GPU address, u64 offset in the
    /// memory, descriptor, u32 flags}`. Images start at their memory's first
    /// byte and carry no flags.
    fn native_image_reply(
        gpu_address: u64,
        descriptor: [u8; pool::DESCRIPTOR_SIZE],
    ) -> ServiceReply {
        let mut reply = Vec::with_capacity(20 + descriptor.len());
        reply.extend(gpu_address.to_le_bytes());
        reply.extend(0u64.to_le_bytes());
        reply.extend(descriptor);
        reply.extend(0u32.to_le_bytes());
        wire::data(reply)
    }

    /// The descriptor 428 reports for `image`: a `CreateNativeImage` image's
    /// own, or a block-linear decoder pool image's.
    fn queried_image_descriptor(
        &self,
        image: u32,
    ) -> Result<[u8; pool::DESCRIPTOR_SIZE], GsvError> {
        match self.native.image_surface(image) {
            Ok(surface) => surface.preference.descriptor(),
            Err(GsvError::InvalidNativeImage(_)) => {
                self.native.pool_image(image)?.layout.gpu_descriptor(image)
            }
            Err(error) => Err(error),
        }
    }

    /// The GPU address of the image `request` maps. The server address
    /// space must already map the image's pages at their own addresses,
    /// the arrangement nn::gpu makes; 426 creates no mapping.
    fn identity_mapped_image(&self, request: &MapNativeImage) -> Result<u64, Failure> {
        let surface = self.native.image_surface(request.image)?;
        let size = surface.preference.size()?;
        let owner = self
            .process
            .lock()
            .unwrap()
            .as_ref()
            .ok_or(GsvError::NoProcess)?
            .id;
        let space = self.system.nv.server_space(owner, request.space)?;
        let not_mapped = || GsvError::ImageNotIdentityMapped {
            image: request.image,
            space: request.space,
        };
        let ranges = space
            .lock()
            .unwrap()
            .physical_ranges(surface.address, size)
            .map_err(|_| not_mapped())?;
        // Unmapped runs have no CPU address, which never matches.
        let mut next = surface.address;
        let identity = ranges.iter().all(|range| {
            let here = range.address == next;
            next += range.size;
            here
        });
        if !identity {
            return Err(not_mapped().into());
        }
        Ok(surface.address)
    }
}

/// The request's one copied handle.
fn copied_handle(c: &RequestContext<'_>) -> Result<u32, GsvError> {
    c.message
        .copy_handles()
        .next()
        .ok_or(GsvError::MissingHandle)
}

/// A gsv request the session cannot serve.
#[derive(Debug)]
enum GsvError {
    /// The request carries no copied handle.
    MissingHandle,
    /// `SetCurrentProcessHandle`'s handle names no process.
    InvalidProcessHandle,
    /// A driver or GPU session was requested before `SetCurrentProcessHandle`.
    NoProcess,
    /// A display native event slot at or above the slot count.
    InvalidNativeEvent(u32),
    /// The request carries no event handle.
    MissingEventHandle,
    /// An event id outside the range of a session's events.
    InvalidEventId(u32),
    /// A display layer's event ids registered while as many layers as the
    /// session's ids allow have theirs.
    TooManyLayerEvents(u64),
    /// A request shorter than its command's layout.
    TruncatedRequest(u32),
    /// The event handle command 32 passes names no readable event.
    NotReadableEvent(u32),
    /// A GPU session created an object for every id.
    IdsExhausted,
    /// GPU memory bounds that are reversed or not page-aligned.
    InvalidGpuMemory { address: u64, last: u64 },
    /// An image preference of a kind or block height jinnxd cannot lay out.
    UnsupportedImagePreference { kind: u32, block_rows_log2: u32 },
    /// A native memory id the supervisor did not create.
    InvalidNativeMemory(u32),
    /// A native memory binding outside the memory, not page-aligned or of
    /// a memory already bound.
    InvalidNativeMemoryBinding { id: u32, size: u64, offset: u64 },
    /// An image in a native memory that is unbound or too small for it.
    ImageOutsideMemory(u32),
    /// Image sizes past the 64-bit range.
    ImageTooLarge,
    /// An image preference pixel format jinnxd does not know.
    UnsupportedImageFormat(u32),
    /// An image pitch, in GOBs, that does not hold the image's width in
    /// whole pixels.
    InvalidImagePitch(u32),
    /// An image preference whose storage the texture layout rejects.
    ImageLayout(jinnxd_texture::LayoutError),
    /// A `CreateNativeImage` count other than one.
    UnsupportedImageCount(u32),
    /// A native image id the supervisor did not create.
    InvalidNativeImage(u32),
    /// An image whose size the 32-bit size of its descriptor cannot hold.
    DescriptorImageTooLarge(u64),
    /// A 426 for an image that the server address space does not map at
    /// the image's own address.
    ImageNotIdentityMapped { image: u32, space: u32 },
    /// A presentation crop that shows nothing of its image.
    EmptyPresentCrop { crop: [u32; 4] },
    /// A presented buffer slot past the layer's slots, or one already
    /// presented and not yet released.
    BusyBufferSlot(u32),
    /// A GPU memory handle the worker did not create.
    InvalidGpuMemoryHandle(u32),
    /// A mapping that reaches past the end of its GPU memory.
    MappingOutsideMemory { handle: u32, offset: u64, size: u64 },
    /// A mapping outside a server address space's user partition.
    MappingOutsidePartition { address: u64, last: u64 },
    /// GPU memory over application pages that SVC 0x80 did not make
    /// GPU-sharable.
    NotGpuSharable { address: u64, size: u64 },
    /// A mapping over pages the worker already maps.
    MappingOverlaps { address: u64, last: u64 },
    /// A kind change over pages the worker does not map.
    NotMapped { address: u64, last: u64 },
    /// A range that is not a region of the worker, or a sparse map request
    /// outside the worker's sparse regions.
    InvalidSparseRegion { address: u64, last: u64 },
    /// Sparse map requests of an unknown size, or buffers that do not hold
    /// whole requests and their replies.
    InvalidSparseMapRequests { request_size: u64, bytes: u64 },
    /// A sparse map request for read-only pages; the GPU page table has no
    /// read-only pages.
    ReadOnlySparseMapping { address: u64 },
    /// A decoder image preference of a kind jinnxd cannot lay out.
    UnsupportedDecodePreference(u32),
    /// A native memory that a decoder image pool still holds.
    NativeMemoryInUse(u32),
    /// A decoder image pool first image that names no pool.
    InvalidImagePool(u32),
    /// An image handle that names no decoder pool image.
    InvalidPoolImage(u32),
    /// A GPU descriptor (428) asked of a pitch-linear decoder pool image.
    PitchLinearPoolImage(u32),
    /// A CPU descriptor (961) asked of a block-linear decoder pool image.
    BlockLinearPoolImage(u32),
    /// No syncpoint is free for a decoder session.
    Syncpoint(jinnxd_gpu::SyncpointError),
    /// A decoder configured for a codec other than H.264, VP8, VP9 or AV1.
    UnsupportedCodec(String),
    /// H.264 configuration data that does not start with an Annex-B start
    /// code.
    H264ConfigurationNotAnnexB,
    /// A second `Configure` of a decoder session.
    AlreadyConfigured,
    /// FFmpeg or its decoder for the configured codec is unavailable.
    Codec(jinnxd_codec::CodecError),
    /// A compressed frame larger than the host's address space.
    InputTooLarge,
    /// An image bound to the decoder session twice.
    ImageAlreadyBound(u32),
    /// An image the decoder session has not bound.
    ImageNotBound(u32),
    /// An image released while it already waits for a picture.
    ImageAlreadyQueued(u32),
    /// A release fence that is not a syncpoint fence, by counter id.
    UnsupportedSyncHandle(u32),
    /// A syncpoint memory protocol version other than 1.
    SyncpointMemoryVersion(u32),
    /// A syncpoint memory handle that is no transfer memory of the size and
    /// client permission nn::syncpt creates.
    InvalidSyncpointMemory(u32),
}

impl std::fmt::Display for GsvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingHandle => f.write_str("gsv request has no copied handle"),
            Self::InvalidProcessHandle => f.write_str("gsv process handle names no process"),
            Self::NoProcess => {
                f.write_str("gsv driver session requested before SetCurrentProcessHandle")
            }
            Self::InvalidNativeEvent(slot) => {
                write!(f, "display native event slot {slot} is out of range")
            }
            Self::MissingEventHandle => f.write_str("gsv request has no event handle"),
            Self::InvalidEventId(id) => write!(f, "gsv session event id {id} is out of range"),
            Self::TooManyLayerEvents(layer) => write!(
                f,
                "display layer {layer:#x} registers event ids, but as many layers as the session's ids allow already have theirs"
            ),
            Self::TruncatedRequest(command) => {
                write!(
                    f,
                    "gsv command {command} request is shorter than its layout"
                )
            }
            Self::NotReadableEvent(handle) => {
                write!(f, "handle {handle:#x} is not a readable event")
            }
            Self::IdsExhausted => f.write_str("GPU session has no object id left"),
            Self::UnsupportedImagePreference {
                kind,
                block_rows_log2,
            } => write!(
                f,
                "image preference kind {kind} with 2^{block_rows_log2}-row blocks is not supported"
            ),
            Self::ImageTooLarge => f.write_str("image size exceeds 64 bits"),
            Self::UnsupportedImageFormat(format) => {
                write!(f, "image pixel format {format} is not supported")
            }
            Self::InvalidImagePitch(pitch) => {
                write!(f, "image pitch of {pitch} GOBs does not hold the image")
            }
            Self::ImageLayout(error) => write!(f, "image layout: {error}"),
            Self::UnsupportedImageCount(count) => {
                write!(f, "creating {count} native images at once is not supported")
            }
            Self::InvalidNativeImage(id) => write!(f, "native image {id} does not exist"),
            Self::EmptyPresentCrop { crop } => {
                write!(f, "presentation crop {crop:?} shows nothing of its image")
            }
            Self::DescriptorImageTooLarge(size) => {
                write!(f, "image size {size:#x} does not fit an image descriptor")
            }
            Self::ImageNotIdentityMapped { image, space } => write!(
                f,
                "server address space {space} does not map native image {image} at its own address"
            ),
            Self::BusyBufferSlot(slot) => {
                write!(
                    f,
                    "display buffer slot {slot} is out of range or still presented"
                )
            }
            Self::ImageOutsideMemory(id) => {
                write!(
                    f,
                    "native memory {id} is unbound or too small for the image"
                )
            }
            Self::InvalidNativeMemory(id) => write!(f, "native memory {id} does not exist"),
            Self::InvalidNativeMemoryBinding { id, size, offset } => write!(
                f,
                "native memory {id} cannot be bound with {size:#x} bytes at offset {offset:#x}"
            ),
            Self::InvalidGpuMemoryHandle(handle) => {
                write!(f, "GPU memory handle {handle} is not valid")
            }
            Self::MappingOutsideMemory {
                handle,
                offset,
                size,
            } => write!(
                f,
                "mapping {size:#x} bytes at offset {offset:#x} exceeds GPU memory {handle}"
            ),
            Self::MappingOutsidePartition { address, last } => write!(
                f,
                "mapping {address:#x}..={last:#x} is outside the user partition"
            ),
            Self::NotGpuSharable { address, size } => {
                write!(f, "{size:#x} bytes at {address:#x} are not GPU-sharable")
            }
            Self::InvalidGpuMemory { address, last } => {
                write!(f, "GPU memory {address:#x}..={last:#x} is not a page range")
            }
            Self::MappingOverlaps { address, last } => {
                write!(f, "mapping {address:#x}..={last:#x} overlaps a mapping")
            }
            Self::NotMapped { address, last } => {
                write!(f, "GPU range {address:#x}..={last:#x} is not mapped")
            }
            Self::InvalidSparseRegion { address, last } => write!(
                f,
                "GPU range {address:#x}..={last:#x} is not a worker region or in a sparse one"
            ),
            Self::InvalidSparseMapRequests {
                request_size,
                bytes,
            } => write!(
                f,
                "{bytes:#x} bytes are not sparse map requests of {request_size} bytes"
            ),
            Self::ReadOnlySparseMapping { address } => write!(
                f,
                "read-only sparse mapping at {address:#x} is not supported"
            ),
            Self::UnsupportedDecodePreference(kind) => {
                write!(
                    f,
                    "decoder image preference kind {kind:#x} is not supported"
                )
            }
            Self::NativeMemoryInUse(id) => {
                write!(f, "native memory {id} holds a decoder image pool")
            }
            Self::InvalidImagePool(base) => {
                write!(f, "no decoder image pool starts at image {base}")
            }
            Self::InvalidPoolImage(image) => write!(f, "image {image} is in no decoder image pool"),
            Self::PitchLinearPoolImage(image) => {
                write!(
                    f,
                    "decoder pool image {image} is pitch-linear and has no GPU descriptor"
                )
            }
            Self::BlockLinearPoolImage(image) => {
                write!(
                    f,
                    "decoder pool image {image} is block-linear and has no CPU descriptor"
                )
            }
            Self::Syncpoint(error) => write!(f, "video decoder {error}"),
            Self::UnsupportedCodec(name) => {
                write!(f, "video decoder codec {name:?} is not supported")
            }
            Self::H264ConfigurationNotAnnexB => {
                f.write_str("H.264 decoder configuration data is not in Annex-B form")
            }
            Self::AlreadyConfigured => f.write_str("video decoder is already configured"),
            Self::Codec(error) => write!(f, "video decoder: {error}"),
            Self::InputTooLarge => f.write_str("video decoder input exceeds the address space"),
            Self::ImageAlreadyBound(image) => {
                write!(f, "image {image} is already bound to the video decoder")
            }
            Self::ImageNotBound(image) => {
                write!(f, "image {image} is not bound to the video decoder")
            }
            Self::ImageAlreadyQueued(image) => {
                write!(f, "image {image} already waits for a decoded picture")
            }
            Self::UnsupportedSyncHandle(counter) => {
                write!(f, "release fence counter {counter:#x} is not a syncpoint")
            }
            Self::SyncpointMemoryVersion(version) => {
                write!(f, "syncpoint memory version {version} is not supported")
            }
            Self::InvalidSyncpointMemory(handle) => write!(
                f,
                "syncpoint memory handle {handle:#x} is not a transfer memory of the expected \
                 size and permission"
            ),
        }
    }
}

impl std::error::Error for GsvError {}

impl From<GsvError> for ServiceFault {
    fn from(error: GsvError) -> Self {
        Self::Native(Box::new(error))
    }
}

/// The alignment 1510 reports for inter-module images: a page.
const INTER_MODULE_IMAGE_ALIGNMENT: u64 = 0x1000;

/// The result of every request a gsv session refuses in normal play, a
/// stand-in: no console result is known for these refusals. It is the
/// result nn::codec itself returns for an invalid codec instance parameter,
/// 2111-1002.
const REFUSED: u32 = 0x7d46f;

impl GsvError {
    /// Whether a game can reach the error in normal play, so the session
    /// replies with a result instead of faulting the server: a codec, image
    /// kind or FFmpeg the host does not support, and misuse of the decoder's
    /// queues.
    fn is_refusal(&self) -> bool {
        matches!(
            self,
            Self::UnsupportedDecodePreference(_)
                | Self::UnsupportedCodec(_)
                | Self::H264ConfigurationNotAnnexB
                | Self::Codec(_)
                | Self::AlreadyConfigured
                | Self::ImageAlreadyBound(_)
                | Self::ImageNotBound(_)
                | Self::ImageAlreadyQueued(_)
                | Self::UnsupportedSyncHandle(_)
        )
    }
}

/// Why a gsv request failed: refused with a result to the guest, or a fault
/// of the host or the protocol, which stops the server.
enum Failure {
    Refused(GsvError),
    Fault(ServiceFault),
}

impl From<ServiceFault> for Failure {
    fn from(fault: ServiceFault) -> Self {
        Self::Fault(fault)
    }
}

impl From<GsvError> for Failure {
    fn from(error: GsvError) -> Self {
        if error.is_refusal() {
            Self::Refused(error)
        } else {
            Self::Fault(error.into())
        }
    }
}

/// The reply to a request handled with refusals.
fn reply(result: Result<ServiceReply, Failure>) -> ServiceReply {
    match result {
        Ok(reply) => reply,
        Err(Failure::Refused(error)) => {
            log::warn!(target: "ServiceGsv", "gsv request refused: {error}");
            ServiceReply::error(REFUSED)
        }
        Err(Failure::Fault(fault)) => crate::fault_reply(fault),
    }
}

/// A TIPC command whose request layout is unknown, so the session reads
/// nothing of it.
fn tipc_unchecked(protocol: Protocol) -> Option<CommandSpec> {
    (protocol == Protocol::Tipc).then(CommandSpec::default)
}

/// A TIPC command of `input_size` bytes with `copy_handles` copied handles.
fn tipc(protocol: Protocol, input_size: usize, copy_handles: usize) -> Option<CommandSpec> {
    (protocol == Protocol::Tipc).then(|| CommandSpec {
        input_size: Some(input_size),
        copy_handles,
        ..CommandSpec::default()
    })
}

impl Service for GraphicsSupervisor {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        match id {
            4 => tipc(protocol, BootWithRemoteMemory::SIZE, 1),
            11 => tipc(protocol, 0, 1),
            204 => tipc(protocol, AttachSyncpointMemory::SIZE, 2),
            101 | 126 | 201 | 202 | 301 | 401 | 402 | 1101 | 1102 | 1402 => tipc(protocol, 0, 0),
            1501 | 1502 => tipc(protocol, 0, 0),
            1510 => tipc(protocol, CalculateInterModuleImageRequirements::SIZE, 0),
            901 | 902 | 903 | 1001 | 1002 | 1003 => tipc(protocol, 0, 0),
            601 | 1202 => tipc(protocol, 0, 0),
            602 => tipc(protocol, DoubleWord::SIZE, 0),
            603 | 1201 | 1203 => tipc_unchecked(protocol),
            905 | 906 => tipc(protocol, Flag::SIZE, 0),
            991 => tipc(protocol, CalculateDecoderImagePool::SIZE, 0),
            911 => tipc(protocol, InitializeDecoderImagePool::SIZE, 0),
            112 | 912 | 961 => tipc(protocol, Word::SIZE, 0),
            115 | 305 | 497 => tipc(protocol, DoubleWord::SIZE, 0),
            434 => tipc(protocol, Word::SIZE, 0),
            435 => tipc(protocol, CalculateNativeImageSize::SIZE, 0),
            111 => tipc(protocol, CreateNativeMemory::SIZE, 0),
            114 => tipc(protocol, BindNativeMemory::SIZE, 0),
            423 => tipc(protocol, BindNativeGpuMemory::SIZE, 0),
            315 => tipc(protocol, Command315::SIZE, 0),
            429 => tipc(protocol, CreateNativeImage::SIZE, 0),
            428 | 430 => tipc(protocol, Word::SIZE, 0),
            426 => tipc(protocol, MapNativeImage::SIZE, 0),
            427 => tipc(protocol, UnmapNativeImage::SIZE, 0),
            _ => None,
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        reply(self.handle(c))
    }
    fn close(&self) -> Result<(), ServiceFault> {
        if let Some(process) = self.process.lock().unwrap().as_ref() {
            self.system.unregister_native(process.id, &self.native);
        }
        match self.syncpoint_memory.lock().unwrap().take() {
            Some(memory) => memory.detach(),
            None => Ok(()),
        }
    }
}
