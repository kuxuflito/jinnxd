//! A buffer queue producer on the host, for a host graphics driver (`jinnxd-nvn`) that replaces
//! the game's NVN driver and so its window system client. It makes the producer transactions
//! that client makes, through the same queue, so composition, pacing and vsync are unchanged.
use super::{
    DisplayManager, LayerState,
    parcel::{Reader, Writer, word},
    queue::{BufferQueue, DEQUEUE_BUFFER, QUEUE_BUFFER},
};
use crate::nv::NvDriver;
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::ReadableEvent;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// Producer transaction codes, beside the queue's `DEQUEUE_BUFFER` and `QUEUE_BUFFER`.
const REQUEST_BUFFER: u32 = 1;
const CONNECT: u32 = 10;
const DISCONNECT: u32 = 11;
const SET_PREALLOCATED_BUFFER: u32 = 14;
/// `NATIVE_WINDOW_API_EGL`, the API the console's window system connects as.
const API_EGL: u32 = 1;
/// `WOULD_BLOCK`, the status of a dequeue that finds no free slot.
const WOULD_BLOCK: i32 = -11;
const BAD_VALUE: i32 = -22;
/// The flattened GraphicBuffer: its header, then three NVIDIA surface records.
const GRAPHIC_BUFFER_SIZE: usize = 0x16c;
const GRAPHIC_BUFFER_INTS: u32 = 0x144 / 4;
const SURFACE: usize = 0x28 + 0x34;
/// `HAL_PIXEL_FORMAT_RGBA_8888`, the format of every surface the host driver queues.
const PIXEL_FORMAT_RGBA8: u32 = 1;
/// The usage the console's window system allocates its textures with.
const USAGE: u32 = 0xb00;
/// `NvColorFormat` A8B8G8R8, the color format of the surfaces.
pub const COLOR_FORMAT_A8B8G8R8: u64 = 0x1_0053_2120;
/// The GraphicBuffer header's fields: width, height, stride, pixel format, usage, the count of
/// native handle ints and the first surface's nvmap handle.
const BUFFER_WIDTH: usize = 4;
const BUFFER_HEIGHT: usize = 8;
const BUFFER_STRIDE: usize = 12;
const BUFFER_FORMAT: usize = 16;
const BUFFER_USAGE: usize = 20;
const BUFFER_INTS: usize = 36;
const BUFFER_HANDLE: usize = 0x2c;
/// The first surface record's color format, nvmap handle and block height.
const SURFACE_COLOR_FORMAT: usize = SURFACE + 8;
const SURFACE_HANDLE: usize = SURFACE + 0x18;
const SURFACE_BLOCK_HEIGHT: usize = SURFACE + 0x24;
/// The QueueBufferInput's fields: timestamp, auto timestamp, crop, transform, swap interval and the
/// syncpoint id of its fence's first entry (the fence count before it stays zero); its size.
const INPUT_TIMESTAMP: usize = 0;
const INPUT_AUTO_TIMESTAMP: usize = 8;
const INPUT_CROP: usize = 12;
const INPUT_TRANSFORM: usize = 32;
const INPUT_SWAP_INTERVAL: usize = 44;
const INPUT_FIRST_FENCE_ID: usize = 52;
const INPUT_SIZE: usize = 0x54;

/// Producer failures: the queue's status for the transaction, or a malformed reply.
#[derive(Debug)]
pub enum HostWindowError {
    Status {
        code: u32,
        status: i32,
    },
    Fault {
        code: u32,
        source: ServiceFault,
    },
    /// No nvmap handle could be created for the surface at this address.
    Handle(u64),
}
impl std::fmt::Display for HostWindowError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Status { code, status } => write!(
                formatter,
                "buffer queue transaction {code} failed with status {status}"
            ),
            Self::Fault { code, source } => {
                write!(formatter, "buffer queue transaction {code}: {source:?}")
            }
            Self::Handle(address) => {
                write!(formatter, "no nvmap handle for a surface at {address:#x}")
            }
        }
    }
}
impl std::error::Error for HostWindowError {}

/// Block-linear window texture storage at a process address.
#[derive(Clone, Copy, Debug)]
pub struct HostSurface {
    pub address: u64,
    pub size: u32,
    pub width: u32,
    pub height: u32,
    /// The block height in GOBs, as a logarithm.
    pub block_height_log2: u32,
}

/// What a dequeue found: a slot, or none free until the queue's free event signals.
pub enum Dequeued {
    Slot(usize),
    WouldBlock,
}

/// The host producer of one process's layer and the nvmap handles of its slots' surfaces.
/// Dropping it releases the handles. It disconnects from the queue only through `disconnect`,
/// from the game's call that ends the window: a disconnect signals the queue's events, which
/// cannot be signalled once the process's kernel has ended.
pub struct HostWindow {
    queue: Arc<BufferQueue>,
    nv: Arc<NvDriver>,
    handles: Vec<u32>,
    connected: AtomicBool,
}
impl DisplayManager {
    /// The producer of the layer that process `owner` opened; none before it opens one. A
    /// process with several open layers gets the one opened last.
    pub fn host_window(&self, owner: u64) -> Option<HostWindow> {
        let layers = self.layers.lock().unwrap();
        let queue = layers
            .entries
            .values()
            .rev()
            .find(|layer| layer.state != LayerState::Closed && layer.queue.owner() == owner)?
            .queue
            .clone();
        Some(HostWindow {
            queue,
            nv: self.nv.clone(),
            handles: Vec::new(),
            connected: AtomicBool::new(false),
        })
    }
}
impl HostWindow {
    /// Makes one producer transaction and returns its reply, failing on a non-zero status.
    fn transact(
        &self,
        code: u32,
        request: impl FnOnce(&mut Writer),
    ) -> Result<Vec<u8>, HostWindowError> {
        let fault = |source| HostWindowError::Fault { code, source };
        let mut writer = Writer::default();
        request(&mut writer);
        let parcel = writer.finish();
        let mut reader = Reader::new(&parcel).map_err(fault)?;
        let mut reply = Writer::default();
        self.queue
            .transact(code, &mut reader, &mut reply, false)
            .map_err(fault)?;
        Ok(reply.finish())
    }
    /// The status, the last word of a reply's payload.
    fn status(code: u32, reply: &[u8]) -> Result<i32, HostWindowError> {
        let fault = |source| HostWindowError::Fault { code, source };
        let size = word(reply, 0).map_err(fault)? as usize;
        let offset = word(reply, 4).map_err(fault)? as usize;
        let last = (offset + size)
            .checked_sub(4)
            .filter(|&last| last >= offset);
        let last = last.ok_or_else(|| fault(super::parcel::fault("reply has no status")))?;
        Ok(word(reply, last).map_err(fault)? as i32)
    }
    fn check(&self, code: u32, reply: &[u8]) -> Result<(), HostWindowError> {
        match Self::status(code, reply)? {
            0 => Ok(()),
            status => Err(HostWindowError::Status { code, status }),
        }
    }
    pub fn connect(&mut self) -> Result<(), HostWindowError> {
        let reply = self.transact(CONNECT, |writer| {
            writer.boolean(false);
            writer.u32(API_EGL);
            writer.boolean(false);
        })?;
        self.check(CONNECT, &reply)?;
        self.connected.store(true, Ordering::Release);
        Ok(())
    }
    /// Disconnects from the queue, once.
    pub fn disconnect(&self) -> Result<(), HostWindowError> {
        if !self.connected.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let reply = self.transact(DISCONNECT, |writer| writer.u32(API_EGL))?;
        self.check(DISCONNECT, &reply)
    }
    /// Gives slot `slot` the surface as its buffer, as the console's window system gives each
    /// window texture.
    pub fn preallocate(
        &mut self,
        slot: usize,
        surface: &HostSurface,
    ) -> Result<(), HostWindowError> {
        let handle = self
            .nv
            .create_allocated_map(surface.address, surface.size)
            .ok_or(HostWindowError::Handle(surface.address))?;
        self.handles.push(handle);
        let mut buffer = [0u8; GRAPHIC_BUFFER_SIZE];
        let mut put = |offset: usize, value: u32| {
            buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        put(BUFFER_WIDTH, surface.width);
        put(BUFFER_HEIGHT, surface.height);
        put(BUFFER_STRIDE, surface.width);
        put(BUFFER_FORMAT, PIXEL_FORMAT_RGBA8);
        put(BUFFER_USAGE, USAGE);
        put(BUFFER_INTS, GRAPHIC_BUFFER_INTS);
        put(BUFFER_HANDLE, handle);
        put(SURFACE_HANDLE, handle);
        put(SURFACE_BLOCK_HEIGHT, surface.block_height_log2);
        buffer[SURFACE_COLOR_FORMAT..SURFACE_COLOR_FORMAT + 8]
            .copy_from_slice(&COLOR_FORMAT_A8B8G8R8.to_le_bytes());
        let reply = self.transact(SET_PREALLOCATED_BUFFER, |writer| {
            writer.i32(slot as i32);
            writer.strong(Some(&buffer));
        })?;
        self.check(SET_PREALLOCATED_BUFFER, &reply)
    }
    /// Dequeues a free slot without waiting; the request marks the slot's buffer as known, as
    /// the console's window system requests each slot.
    pub fn dequeue(&self, width: u32, height: u32) -> Result<Dequeued, HostWindowError> {
        let reply = self.transact(DEQUEUE_BUFFER, |writer| {
            writer.boolean(true);
            writer.u32(width);
            writer.u32(height);
            writer.u32(PIXEL_FORMAT_RGBA8);
            writer.u32(USAGE);
        })?;
        let slot = match Self::status(DEQUEUE_BUFFER, &reply)? {
            WOULD_BLOCK => return Ok(Dequeued::WouldBlock),
            // Bit 0 of a successful status asks the producer to request the buffer again.
            status if status >= 0 => {
                let fault = |source| HostWindowError::Fault {
                    code: DEQUEUE_BUFFER,
                    source,
                };
                Reader::new(&reply).map_err(fault)?.i32().map_err(fault)?
            }
            status => {
                return Err(HostWindowError::Status {
                    code: DEQUEUE_BUFFER,
                    status,
                });
            }
        };
        let request = self.transact(REQUEST_BUFFER, |writer| writer.i32(slot))?;
        self.check(REQUEST_BUFFER, &request)?;
        Ok(Dequeued::Slot(slot as usize))
    }
    /// Queues a slot with its host-driver queue fence. The display defers capture until the
    /// executor has recorded that fence into the renderer stream.
    pub fn queue(
        &self,
        slot: usize,
        crop: [i32; 4],
        transform: u32,
        swap_interval: i32,
        timestamp: i64,
        host_driver_fence: u64,
    ) -> Result<(), HostWindowError> {
        let mut input = [0u8; INPUT_SIZE];
        let mut put = |offset: usize, value: &[u8]| {
            input[offset..offset + value.len()].copy_from_slice(value);
        };
        put(INPUT_TIMESTAMP, &timestamp.to_le_bytes());
        put(INPUT_AUTO_TIMESTAMP, &1u32.to_le_bytes());
        for (index, value) in crop.into_iter().enumerate() {
            put(INPUT_CROP + index * 4, &value.to_le_bytes());
        }
        put(INPUT_TRANSFORM, &transform.to_le_bytes());
        put(INPUT_SWAP_INTERVAL, &swap_interval.to_le_bytes());
        // No fences, and an invalid syncpoint in the unused first entry.
        put(INPUT_FIRST_FENCE_ID, &u32::MAX.to_le_bytes());
        if !self.queue.set_host_driver_fence(slot, host_driver_fence) {
            return Err(HostWindowError::Status {
                code: QUEUE_BUFFER,
                status: BAD_VALUE,
            });
        }
        let reply = self.transact(QUEUE_BUFFER, |writer| {
            writer.i32(slot as i32);
            writer.flattened(&input);
        })?;
        self.check(QUEUE_BUFFER, &reply)
    }
    /// Signals when a slot becomes free.
    pub fn free_event(&self) -> &ReadableEvent {
        self.queue.free_event()
    }
}
impl Drop for HostWindow {
    fn drop(&mut self) {
        for handle in self.handles.drain(..) {
            self.nv.release_map(handle);
        }
    }
}
