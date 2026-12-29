//! The request layouts of the gsv sessions, by session and command.
//!
//! Each request decodes once into a typed record, and its size is the input
//! size the session's command table admits. Offsets are bytes into the
//! request's raw data. No SDK revision is known to change a layout, so none is
//! versioned. Fields that nothing reads are named in the layout's comment and
//! not decoded.
use super::{GsvError, image::ImagePreference, pool::DecodePreference};
use jinnxd_ipc::RequestContext;

/// A request's fixed layout.
pub(super) trait Request: Sized {
    /// Bytes of the request's raw data.
    const SIZE: usize;
    fn decode(fields: Fields<'_>) -> Result<Self, GsvError>;
}

/// The raw data of a request, at least `SIZE` bytes long. Every offset a
/// layout reads lies inside its `SIZE`.
#[derive(Clone, Copy)]
pub(super) struct Fields<'a>(&'a [u8]);

impl Fields<'_> {
    pub(super) fn bytes<const N: usize>(self, offset: usize) -> [u8; N] {
        std::array::from_fn(|index| self.0[offset + index])
    }
    pub(super) fn u32(self, offset: usize) -> u32 {
        u32::from_le_bytes(self.bytes(offset))
    }
    pub(super) fn u64(self, offset: usize) -> u64 {
        u64::from_le_bytes(self.bytes(offset))
    }
}

/// The request of `c`, whose input size the command table sets to `R::SIZE`.
pub(super) fn decode<R: Request>(c: &RequestContext<'_>) -> Result<R, GsvError> {
    let data = c
        .data
        .get(..R::SIZE)
        .ok_or(GsvError::TruncatedRequest(c.command_id))?;
    R::decode(Fields(data))
}

/// A request of one u32.
pub(super) struct Word(pub(super) u32);
impl Request for Word {
    const SIZE: usize = 4;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self(f.u32(0)))
    }
}

/// A request of one u64.
pub(super) struct DoubleWord(pub(super) u64);
impl Request for DoubleWord {
    const SIZE: usize = 8;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self(f.u64(0)))
    }
}

// The supervisor session.

/// `BootWithRemoteMemory` (4): `{u64 applet resource user id, u64 version,
/// u64 zero[3], u64 remote memory usage}`.
pub(super) struct BootWithRemoteMemory {
    pub(super) applet_resource_user_id: u64,
    pub(super) version: u64,
    pub(super) remote_memory_usage: u64,
}
impl Request for BootWithRemoteMemory {
    const SIZE: usize = 48;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            applet_resource_user_id: f.u64(0),
            version: f.u64(8),
            remote_memory_usage: f.u64(40),
        })
    }
}

/// `AttachSyncpointMemory` (204): `{u32 version, u32 syncpoint count, u64
/// writable memory size, u64 read-only memory size}`, with the writable and
/// then the read-only transfer memory as copied handles. The sizes are read
/// from the transfer memories.
pub(super) struct AttachSyncpointMemory {
    pub(super) version: u32,
    pub(super) count: u32,
}
impl Request for AttachSyncpointMemory {
    const SIZE: usize = 24;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            version: f.u32(0),
            count: f.u32(4),
        })
    }
}

/// `CreateNativeMemory` (111): `{u8 mode, u8 padding[3], u64 size}`.
pub(super) struct CreateNativeMemory {
    pub(super) size: u64,
}
impl Request for CreateNativeMemory {
    const SIZE: usize = 12;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self { size: f.u64(4) })
    }
}

/// `BindNativeMemory` (114): `{u32 memory, u64 address, u64 size, u64 mode,
/// u64 offset}`, backing the memory from `offset` with application memory.
pub(super) struct BindNativeMemory {
    pub(super) memory: u32,
    pub(super) address: u64,
    pub(super) size: u64,
    pub(super) offset: u64,
}
impl Request for BindNativeMemory {
    const SIZE: usize = 36;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            memory: f.u32(0),
            address: f.u64(4),
            size: f.u64(0xc),
            offset: f.u64(0x1c),
        })
    }
}

/// `BindNativeGpuMemory` (423): `{u32 memory, u64 address, u64 size, u32 GPU
/// memory handle, u64 offset in the GPU memory, u8 reserved[16]}`. The
/// address already locates the GPU memory's part, so the handle and offset
/// are not decoded.
pub(super) struct BindNativeGpuMemory {
    pub(super) memory: u32,
    pub(super) address: u64,
    pub(super) size: u64,
}
impl Request for BindNativeGpuMemory {
    const SIZE: usize = 48;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            memory: f.u32(0),
            address: f.u64(4),
            size: f.u64(0xc),
        })
    }
}

/// `CreateNativeImage` (429): `{preference, u32 count, u32 memory}`.
/// nn::gpu always asks for one image; another count fails, since where
/// further images of one request lie is not known.
pub(super) struct CreateNativeImage {
    pub(super) preference: ImagePreference,
    pub(super) memory: u32,
}
impl Request for CreateNativeImage {
    const SIZE: usize = ImagePreference::SIZE + 8;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        let count = f.u32(ImagePreference::SIZE);
        if count != 1 {
            return Err(GsvError::UnsupportedImageCount(count));
        }
        Ok(Self {
            preference: ImagePreference::decode(f)?,
            memory: f.u32(ImagePreference::SIZE + 4),
        })
    }
}

/// `CalculateNativeImageSize` (435): `{preference, u32 count}`.
pub(super) struct CalculateNativeImageSize {
    pub(super) preference: ImagePreference,
    pub(super) count: u32,
}
impl Request for CalculateNativeImageSize {
    const SIZE: usize = ImagePreference::SIZE + 4;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            preference: ImagePreference::decode(f)?,
            count: f.u32(ImagePreference::SIZE),
        })
    }
}

/// `CalculateInterModuleImageRequirements` (1510): `{inter-module
/// preference, u32 count}`.
pub(super) struct CalculateInterModuleImageRequirements {
    pub(super) preference: ImagePreference,
    pub(super) count: u32,
}
impl Request for CalculateInterModuleImageRequirements {
    const SIZE: usize = ImagePreference::SIZE + 4;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            preference: ImagePreference::decode_inter_module(f)?,
            count: f.u32(ImagePreference::SIZE),
        })
    }
}

/// `MapNativeImage` (426): `{u32 image, u32, u32 server address space, u8
/// permission}`. The second word and the permission are not decoded.
pub(super) struct MapNativeImage {
    pub(super) image: u32,
    pub(super) space: u32,
}
impl Request for MapNativeImage {
    const SIZE: usize = 13;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            image: f.u32(0),
            space: f.u32(8),
        })
    }
}

/// `UnmapNativeImage` (427): `{u32 image, u32 server address space, u64
/// address, u64 last address}`, undoing a 426. Only the image is decoded.
pub(super) struct UnmapNativeImage {
    pub(super) image: u32,
}
impl Request for UnmapNativeImage {
    const SIZE: usize = 24;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self { image: f.u32(0) })
    }
}

/// Supervisor command 315: `{u32 image, u32 value}`, sent by nn::vi2 after
/// creating a native image; the meaning is undocumented.
pub(super) struct Command315 {
    pub(super) image: u32,
    pub(super) value: u32,
}
impl Request for Command315 {
    const SIZE: usize = 8;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            image: f.u32(0),
            value: f.u32(4),
        })
    }
}

/// `CalculateDecoderImagePoolBuffer` (991): `{preference, u32 count}`.
pub(super) struct CalculateDecoderImagePool {
    pub(super) preference: DecodePreference,
    pub(super) count: u32,
}
impl Request for CalculateDecoderImagePool {
    const SIZE: usize = DecodePreference::SIZE + 4;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            preference: DecodePreference::decode(f)?,
            count: f.u32(DecodePreference::SIZE),
        })
    }
}

/// `InitializeDecoderImagePool` (911): `{preference, u32 count, u32 native
/// memory}`.
pub(super) struct InitializeDecoderImagePool {
    pub(super) preference: DecodePreference,
    pub(super) count: u32,
    pub(super) memory: u32,
}
impl Request for InitializeDecoderImagePool {
    const SIZE: usize = DecodePreference::SIZE + 8;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            preference: DecodePreference::decode(f)?,
            count: f.u32(DecodePreference::SIZE),
            memory: f.u32(DecodePreference::SIZE + 4),
        })
    }
}

/// `CreateVideoDecoderCreatorUnlimited` (905): `{u8 1}`. Command 906,
/// `CreateVideoDecoderCreatorWithVersion`, starts with the same u8; its u64
/// library version follows and is not decoded.
pub(super) struct Flag(pub(super) u8);
impl Request for Flag {
    const SIZE: usize = 1;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        let [flag] = f.bytes(0);
        Ok(Self(flag))
    }
}

// The syncpoint session.

/// `RequestSlotEvent` (201): `{u32 slot, u32 counter, u64 value, u8 value
/// mode}`, asking for the slot's event once the counter reaches the value.
pub(super) struct RequestSlotEvent {
    pub(super) slot: u32,
    pub(super) counter: u32,
    pub(super) value: u64,
}
impl Request for RequestSlotEvent {
    const SIZE: usize = 20;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            slot: f.u32(0),
            counter: f.u32(4),
            value: f.u64(8),
        })
    }
}

// The video decoder session.

/// A `NativeSyncHandle`: `{u32 counter id, u8 value mode, u8 padding[3], u64
/// value}`, the layout of an nn::syncpt `SyncPointHandle`. A counter id is
/// the bitwise NOT of a syncpoint id; all zeros is the empty handle, which
/// is always signalled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct NativeSyncHandle {
    pub(super) counter: u32,
    pub(super) mode: u8,
    pub(super) value: u64,
}
impl NativeSyncHandle {
    pub(super) const SIZE: usize = 16;

    /// A handle that signals when `syncpoint` reaches `threshold`.
    pub(super) fn syncpoint(syncpoint: u32, threshold: u32) -> Self {
        Self {
            counter: !syncpoint,
            mode: 0,
            value: u64::from(threshold),
        }
    }

    pub(super) fn encode(self) -> [u8; Self::SIZE] {
        let mut bytes = [0; Self::SIZE];
        bytes[..4].copy_from_slice(&self.counter.to_le_bytes());
        bytes[4] = self.mode;
        bytes[8..].copy_from_slice(&self.value.to_le_bytes());
        bytes
    }

    fn decode(f: Fields<'_>, offset: usize) -> Self {
        let [mode] = f.bytes(offset + 4);
        Self {
            counter: f.u32(offset),
            mode,
            value: f.u64(offset + 8),
        }
    }
}

/// `InitializeWithTransferMemory` (200) and `InitializeWithRemoteMemory`
/// (210): `{u64 work memory size, u32 1, u32 input format, u32 output
/// format}` with one copied handle, a transfer memory or the application
/// process. Commands 201 and 202 extend the layout by a u32 and by a u32 and
/// a u64, which are not decoded.
pub(super) struct InitializeDecoder {
    pub(super) work_size: u64,
    pub(super) input_format: u32,
    pub(super) output_format: u32,
}
impl InitializeDecoder {
    /// Bytes of the 201 and 202 requests.
    pub(super) const WITH_FLAG_SIZE: usize = Self::SIZE + 4;
    pub(super) const WITH_FLAG_AND_VALUE_SIZE: usize = Self::SIZE + 12;
}
impl Request for InitializeDecoder {
    const SIZE: usize = 20;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            work_size: f.u64(0),
            input_format: f.u32(0xc),
            output_format: f.u32(0x10),
        })
    }
}

/// `Configure` (101): `{u32 width, u32 height, u32, u32, u32 zero[4]}` with
/// the codec's media type in one send buffer. The two middle words are
/// undocumented and not decoded.
pub(super) struct Configure {
    pub(super) width: u32,
    pub(super) height: u32,
}
impl Request for Configure {
    const SIZE: usize = 32;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            width: f.u32(0),
            height: f.u32(4),
        })
    }
}

/// `Submit` (109): `{u64 presentation time in microseconds, u8 end of
/// stream}` with the compressed frame in one send buffer. Command 400 adds a
/// second send buffer of frame information, which is not read.
pub(super) struct Submit {
    pub(super) presentation_us: u64,
    pub(super) end_of_stream: bool,
}
impl Request for Submit {
    const SIZE: usize = 9;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        let [end_of_stream] = f.bytes(8);
        Ok(Self {
            presentation_us: f.u64(0),
            end_of_stream: end_of_stream != 0,
        })
    }
}

/// `BindFrame` (311): `{u32 image, u32 0, u64 0}`.
pub(super) struct BindFrame {
    pub(super) image: u32,
}
impl Request for BindFrame {
    const SIZE: usize = 16;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self { image: f.u32(0) })
    }
}

/// `UnbindFrame` (212): `{u32 image, u32 zero[7]}`.
pub(super) struct UnbindFrame {
    pub(super) image: u32,
}
impl Request for UnbindFrame {
    const SIZE: usize = 32;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self { image: f.u32(0) })
    }
}

/// `ReleaseFrame` (314): `{u32 image, u32 0, NativeSyncHandle release, u64
/// 0}`; the decoder writes the image again once `release` signals.
pub(super) struct ReleaseFrame {
    pub(super) image: u32,
    pub(super) release: NativeSyncHandle,
}
impl Request for ReleaseFrame {
    const SIZE: usize = 32;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            image: f.u32(0),
            release: NativeSyncHandle::decode(f, 8),
        })
    }
}

// The display session.

/// The native event bindings, 261 to 272: `{u8 display name[8], u32 slot}`.
/// The odd commands bind a native event slot to a source: 261 to vsync, and
/// 263 (refresh rate), 265 (HDR status), 267 (HDR paper white), 269 (buffer
/// maximum resolution) and 271 (mode capability) to changes of that status.
/// The even command after each unbinds the slot from that source.
pub(super) struct NativeEventBinding {
    pub(super) slot: u32,
}
impl Request for NativeEventBinding {
    const SIZE: usize = 12;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self { slot: f.u32(8) })
    }
}

/// The next-present flag that says the crop is set.
const PRESENT_CROP_SET: u32 = 1 << 1;
/// The vsyncs a presentation may stay on the display for. Mario Kart World
/// asks for 1 and 2; the range is the behaviour references'.
const PRESENT_SWAP_INTERVALS: std::ops::RangeInclusive<u32> = 1..=4;

/// `PresentClientBuffer` (229) of the display session: `{u64 client token, u8
/// slot, u32 image at 0xc, then the layer's 64-byte next-present state from
/// 0x10: u16 crop left, u16 crop top, u16 crop right, u16 crop bottom (both
/// inclusive), u64 flags, ..., u32 swap interval << 16 | refresh rate at
/// 0x28, ...; u32 NOT fence syncpoint at 0x50, u32, u32 fence value at
/// 0x58}`. Flag bit 1 says the crop is set; nn::vi2's `SetLayerNextCrop`
/// sets it with the rectangle and clears both for an empty one. The token,
/// refresh rate and other flags are not decoded.
pub(super) struct PresentClientBuffer {
    pub(super) slot: u32,
    pub(super) image: u32,
    /// The shown rectangle: left, top, right and bottom, right and bottom
    /// exclusive.
    pub(super) crop: Option<[u32; 4]>,
    /// The vsyncs the image stays on the display for: the requested count,
    /// or the nearest of `PRESENT_SWAP_INTERVALS` to it. A zero passed on
    /// would unbound the compositor clock.
    pub(super) swap_interval: u32,
    /// The syncpoint whose value signals that the image is drawn.
    pub(super) fence_syncpoint: u32,
    pub(super) fence_value: u32,
}
impl Request for PresentClientBuffer {
    const SIZE: usize = 0x5c;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        let (origin, end) = (f.u32(0x10), f.u32(0x14));
        Ok(Self {
            slot: f.u32(8) & 0xff,
            image: f.u32(0xc),
            crop: (f.u32(0x18) & PRESENT_CROP_SET != 0).then(|| {
                [
                    origin & 0xffff,
                    origin >> 16,
                    (end & 0xffff) + 1,
                    (end >> 16) + 1,
                ]
            }),
            swap_interval: (f.u32(0x28) >> 16).clamp(
                *PRESENT_SWAP_INTERVALS.start(),
                *PRESENT_SWAP_INTERVALS.end(),
            ),
            fence_syncpoint: !f.u32(0x50),
            fence_value: f.u32(0x58),
        })
    }
}

/// `CancelClientBuffer` (228) of the display session: `{u64 client token, u8
/// slot, the layer's 64-byte next-present state at 0xc}`, returning a slot
/// without presenting it. Only the slot is decoded.
pub(super) struct CancelClientBuffer {
    pub(super) slot: u32,
}
impl Request for CancelClientBuffer {
    const SIZE: usize = 0x4c;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            slot: f.u32(8) & 0xff,
        })
    }
}

/// The display session's command 201: `{u64 layer, u32 event id, u32 event
/// id}`, the ids the client chose for two events of the layer. The client's
/// library waits for the second when the layer has no buffer slot to fill.
pub(super) struct BindLayerEvents {
    pub(super) layer: u64,
    pub(super) first_id: u32,
    pub(super) available_id: u32,
}
impl Request for BindLayerEvents {
    const SIZE: usize = 16;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            layer: f.u64(0),
            first_id: f.u32(8),
            available_id: f.u32(12),
        })
    }
}

/// Display commands that reply with a result only, with their request sizes.
/// Nothing is decoded: 101 takes a display name and the event id the client
/// chose for the display's events, which nothing fires, since jinnxd's
/// display does not change. The others' meanings are undocumented: 111
/// takes two display names and a layer id, 251 a layer id and a display
/// name, 51 a u32, 301 a display name, a u64 and a u32, and 351 a layer id
/// and a u64.
pub(super) const DISPLAY_RESULT_ONLY: &[(u32, usize)] = &[
    (51, 4),
    (101, 12),
    (111, 24),
    (251, 16),
    (301, 24),
    (351, 16),
];

// The GPU session.

/// `CreateGraphicsDevice` (41): `{u64 name, u64 flags, u64 debug label}`.
pub(super) struct CreateGraphicsDevice {
    pub(super) name: u64,
    pub(super) flags: u64,
}
impl Request for CreateGraphicsDevice {
    const SIZE: usize = 24;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            name: f.u64(0),
            flags: f.u64(8),
        })
    }
}

// The kernel-user worker session.

/// `CreateGpuMemory` (101): `{u64 first, u64 last, u8 kind, u8 device, u8
/// padding[6]}`, an inclusive page range of application memory.
pub(super) struct CreateGpuMemory {
    pub(super) first: u64,
    pub(super) last: u64,
}
impl Request for CreateGpuMemory {
    const SIZE: usize = 24;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            first: f.u64(0),
            last: f.u64(8),
        })
    }
}

/// `DestroyGpuMemory` (102): `{u32 memory, u32 job event id}`.
pub(super) struct DestroyGpuMemory {
    pub(super) memory: u32,
    pub(super) job: u32,
}
impl Request for DestroyGpuMemory {
    const SIZE: usize = 8;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            memory: f.u32(0),
            job: f.u32(4),
        })
    }
}

/// `NormalMapGpuMemory4K` (211): `{u32 space, u64 first, u64 last, u32
/// memory, u64 offset, ...}` with the page kind at 0x28 and the job's event id
/// at 0x3c. The GPU bounds are inclusive; the other fields are undocumented.
pub(super) struct NormalMapGpuMemory4K {
    pub(super) space: u32,
    pub(super) first: u64,
    pub(super) last: u64,
    pub(super) memory: u32,
    pub(super) offset: u64,
    pub(super) kind: u8,
    pub(super) job: u32,
}
impl Request for NormalMapGpuMemory4K {
    const SIZE: usize = 64;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        let [kind] = f.bytes(0x28);
        Ok(Self {
            space: f.u32(0),
            first: f.u64(4),
            last: f.u64(0xc),
            memory: f.u32(0x14),
            offset: f.u64(0x18),
            kind,
            job: f.u32(0x3c),
        })
    }
}

/// `NormalModifyMemoryKind4K` (212): `{u32 space, u64 first, u64 last, u32
/// wanted kind, u32 fallback kind, u32 sync flag, u32 job event id}`, behind
/// NvRm's mapping modify. The GPU bounds are inclusive; the kinds are the
/// low bytes of their words. The fallback kind and the flag are not decoded.
pub(super) struct NormalModifyMemoryKind4K {
    pub(super) space: u32,
    pub(super) first: u64,
    pub(super) last: u64,
    pub(super) kind: u8,
    pub(super) job: u32,
}
impl Request for NormalModifyMemoryKind4K {
    const SIZE: usize = 0x24;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        let [kind] = f.bytes(0x14);
        Ok(Self {
            space: f.u32(0),
            first: f.u64(4),
            last: f.u64(0xc),
            kind,
            job: f.u32(0x20),
        })
    }
}

/// A worker request over an inclusive GPU range of a server address space
/// with a job event id at `JOB`: `NormalUnmapGpuMemory4K` (213) and
/// `DestroySparseRegion` (215) as `{u32 space, u64 first, u64 last, u32,
/// u32 job}`, and `CreateSparseRegion` (214) as `{u32 space, u64 first, u64
/// last, u32 flags, u32[3], u32 job}`. The undocumented words are not decoded.
pub(super) struct SpaceRange<const SIZE: usize, const JOB: usize> {
    pub(super) space: u32,
    pub(super) first: u64,
    pub(super) last: u64,
    /// The word after the bounds: the region flags of 214.
    pub(super) flags: u32,
    pub(super) job: u32,
}
impl<const SIZE: usize, const JOB: usize> Request for SpaceRange<SIZE, JOB> {
    const SIZE: usize = SIZE;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            space: f.u32(0),
            first: f.u64(4),
            last: f.u64(0xc),
            flags: f.u32(0x14),
            job: f.u32(JOB),
        })
    }
}
/// `NormalUnmapGpuMemory4K` (213).
pub(super) type NormalUnmapGpuMemory4K = SpaceRange<0x1c, 0x18>;
/// `CreateSparseRegion` (214).
pub(super) type CreateSparseRegion = SpaceRange<0x28, 0x24>;
/// `DestroySparseRegion` (215).
pub(super) type DestroySparseRegion = SpaceRange<0x1c, 0x18>;

/// `ExecuteSparseMapRequests` (216): `{u64 1, u32 space, u64 request size,
/// u32 sync flag, u32 job event id}`, with the requests in the send buffer
/// and a byte per request, the kind applied, written to the receive buffer.
/// The leading word and the flag are not decoded.
pub(super) struct ExecuteSparseMapRequests {
    pub(super) space: u32,
    pub(super) request_size: u64,
    pub(super) job: u32,
}
impl Request for ExecuteSparseMapRequests {
    const SIZE: usize = 0x1c;
    fn decode(f: Fields<'_>) -> Result<Self, GsvError> {
        Ok(Self {
            space: f.u32(8),
            request_size: f.u64(0xc),
            job: f.u32(0x18),
        })
    }
}

/// One request of `ExecuteSparseMapRequests`, filled from NvRm's remap
/// operation: `{u64 GPU address, u64 size, u8 no write, u8 cacheable, u8, u8
/// wanted kind, u8 fallback kind, u8, u16, u32 GPU memory handle, u32, u64
/// offset in the memory}`. Handle 0 unmaps the range.
pub(super) struct SparseMapRequest {
    pub(super) gpu: u64,
    pub(super) size: u64,
    pub(super) no_write: bool,
    pub(super) kind: u8,
    pub(super) memory: u32,
    pub(super) offset: u64,
}
impl SparseMapRequest {
    pub(super) const SIZE: usize = 40;
    /// The requests of `bytes`, a whole number of requests long.
    pub(super) fn decode_all(bytes: &[u8]) -> impl Iterator<Item = Self> + '_ {
        bytes
            .chunks_exact(Self::SIZE)
            .map(|request| Self::decode(Fields(request)))
    }
    fn decode(f: Fields<'_>) -> Self {
        let [no_write] = f.bytes(0x10);
        let [kind] = f.bytes(0x13);
        Self {
            gpu: f.u64(0),
            size: f.u64(8),
            no_write: no_write != 0,
            kind,
            memory: f.u32(0x18),
            offset: f.u64(0x20),
        }
    }
}
