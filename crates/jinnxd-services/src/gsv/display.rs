//! The display session (gsv command 305), over the vi display.
//!
//! Displays are named by an 8-byte name, "default" for the one display.
//! jinnxd has that one display, so the session ignores the names.
use super::{
    GsvError, Process,
    native::NativeObjects,
    protocol::{
        self, BindLayerEvents, CancelClientBuffer, DISPLAY_RESULT_ONLY, DoubleWord,
        NativeEventBinding, PresentClientBuffer, Request, Word,
    },
    tipc,
};
use crate::{
    application::wire,
    display::{BufferSlots, DisplayManager, EventIds, NativePresentation, VsyncEvents},
};
use jinnxd_gpu::{DisplayCrop, DisplayFrameInfo, GobArrangement, MAX_SYNCPOINTS};
use jinnxd_ipc::{
    BufferArgument, BufferTransport, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceReply,
};
use jinnxd_kernel::{WritableEvent, event_pair};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

/// Native event slots; nn::vi2 requires command 3's count below 8.
const NATIVE_EVENTS: usize = 8;

/// Counts nn::vi2 reads at initialization. Command 1's is the session's
/// event id count, which the library passes to command 11. The library
/// takes at most 0x3ff and sizes its id set as that count plus 32, in whole
/// words of 32 ids: for this count, the ids the fired set has a bit for.
/// Command 3's is undocumented and must be below 8; command 5 reports 7
/// timestamp recorders.
const COMMAND_1_COUNT: u32 = EventIds::COUNT - 1;
const COMMAND_3_COUNT: u32 = 1;
const TIMESTAMP_RECORDERS: u32 = 7;

/// `QueryDisplayHdrStatus` (command 104) wire output format. The GSV wire enum
/// is 1-based (`1` = SDR, `2` = HDR10); `nn::vi2::QueryDisplayHdrStatus` maps
/// wire `1` -> `nn::vi::HdrOutputFormat::Sdr (0)` and wire `2` -> `Hdr10 (1)`,
/// and rejects `0` with VI error `0x1472`. jinnxd presents SDR only, so it
/// reports wire value `1`. The peak luminance matches the behaviour references.
const SDR_OUTPUT_FORMAT: u64 = 1;
const SDR_PEAK_LUMINANCE: u16 = 400;
/// The display's refresh rate; nn::vi accepts 60 and 120.
const REFRESH_RATE: u32 = 60;
/// [`REFRESH_RATE`] as command 354's rate bits: bit 0 is 60 Hz and bit 1 is
/// 120 Hz. nn::vi reads bit 63 as a flag the behaviour references leave
/// clear, and fails when neither rate bit is set.
const REFRESH_RATE_BITS: u64 = match REFRESH_RATE {
    60 => 1,
    120 => 2,
    _ => panic!("nn::vi accepts only 60 and 120 Hz"),
};
/// The HDR paper white, BT.2408's reference white in nits.
const HDR_PAPER_WHITE: u16 = 203;
/// `QueryDisplayBufferMaxResolution`'s modes: 2 is 1920x1080, the handheld
/// panel, and 4 is 2560x1440. The values are the behaviour references'.
const HANDHELD_BUFFER_MODE: u64 = 2;
const DOCKED_BUFFER_MODE: u64 = 4;

pub(super) struct DisplaySession {
    /// The handles of the native events, by slot. A native event is created
    /// by 31 or 32 and signals at every vsync from then on. The handles stay
    /// in the service process's table and the guest gets copies.
    native: Mutex<[Option<u32>; NATIVE_EVENTS]>,
    /// The writable halves of the native events, by slot, which the display
    /// signals.
    vsync: Arc<VsyncEvents>,
    /// The writable halves of native events taken off vsync, by slot: bound
    /// to a display status or unbound. jinnxd's display status never
    /// changes, so nothing signals them after a status binding.
    quiet: Mutex<[Option<WritableEvent>; NATIVE_EVENTS]>,
    /// The handle of the session's event (11), which signals when an event
    /// id fires.
    command_11: Mutex<Option<u32>>,
    /// The event ids that fired and the event that tells the client so.
    events: Arc<EventIds>,
    /// The display: presentations go to it, and its docked mode selects the
    /// buffer mode.
    display: Arc<DisplayManager>,
    /// The supervisor's native images, which presentations show.
    images: Arc<NativeObjects>,
    /// The process registered with the supervisor, whose memory holds the
    /// images.
    process: Arc<Mutex<Option<Process>>>,
    /// The buffer slots presentations hold. The session keeps one set for
    /// every layer: the display queues every layer's presentations as one,
    /// and Mario Kart World presents to one layer.
    slots: Arc<BufferSlots>,
    /// Presentations so far, numbering the display frames.
    presented: Mutex<u64>,
    /// Whether the per-frame command 301 stub has been logged for this session.
    logged_command_301: AtomicBool,
}

impl Drop for DisplaySession {
    fn drop(&mut self) {
        self.display.unbind_native_session(&self.slots);
    }
}

impl DisplaySession {
    pub(super) fn new(
        display: &Arc<DisplayManager>,
        images: Arc<NativeObjects>,
        process: Arc<Mutex<Option<Process>>>,
    ) -> Self {
        let vsync = Arc::new(VsyncEvents(Mutex::new(vec![None; NATIVE_EVENTS])));
        display.add_vsync_events(&vsync);
        let events = Arc::<EventIds>::default();
        Self {
            native: Mutex::default(),
            vsync,
            quiet: Mutex::default(),
            command_11: Mutex::default(),
            slots: Arc::new(BufferSlots::new(events.clone())),
            events,
            display: display.clone(),
            images,
            process,
            presented: Mutex::default(),
            logged_command_301: AtomicBool::new(false),
        }
    }

    /// Queues the image of `request` for display in its buffer slot.
    fn present(&self, request: &PresentClientBuffer) -> Result<(), ServiceFault> {
        let surface = self.images.image_surface(request.image)?;
        let process = self.process.lock().unwrap().clone();
        let process = process.ok_or(GsvError::NoProcess)?;
        let claim = self
            .slots
            .claim(request.slot)
            .ok_or(GsvError::BusyBufferSlot(request.slot))?;
        let image = surface.preference;
        let crop = request
            .crop
            .unwrap_or([0, 0, image.width(), image.height()]);
        let [left, top, right, bottom] = self
            .display
            .native_crop(crop, image.width(), image.height())
            .ok_or(GsvError::EmptyPresentCrop { crop })?;
        let frame_number = {
            let mut presented = self.presented.lock().unwrap();
            *presented += 1;
            *presented
        };
        let info = DisplayFrameInfo {
            process_id: process.id,
            cpu_address: surface.address,
            width: image.pitch_pixels(),
            height: image.height(),
            stride: 0,
            is_linear: false,
            gob_blocks_y: image.gob_blocks_y(),
            gob: GobArrangement::Turing,
            format: image.format(),
            crop: DisplayCrop {
                left: left as i32,
                top: top as i32,
                right: right as i32,
                bottom: bottom as i32,
                ..DisplayCrop::default()
            },
            swap_interval: request.swap_interval as i32,
            timestamp: 0,
            frame_number,
            host_driver_fence: None,
        };
        let fence = (request.fence_syncpoint < MAX_SYNCPOINTS as u32)
            .then_some((request.fence_syncpoint, request.fence_value));
        self.display
            .present_native(NativePresentation {
                info,
                memory: process.memory,
                fence,
                claim,
            })
            .map_err(ServiceFault::Native)
    }

    /// The reply of 228 and 229: the slots the client may fill, then 16
    /// bytes the client's library keeps for the slot and hands back when the
    /// slot is filled again. What they hold is not known; they are zero.
    fn slot_reply(&self) -> ServiceReply {
        let mut reply = [0; 24];
        reply[..8].copy_from_slice(&self.slots.available().to_le_bytes());
        wire::data(reply)
    }

    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let id = c.command_id;
        Ok(match id {
            1 => wire::data(COMMAND_1_COUNT.to_le_bytes()),
            3 => wire::data(COMMAND_3_COUNT.to_le_bytes()),
            5 => wire::data(TIMESTAMP_RECORDERS.to_le_bytes()),
            // The session's event, the same for every call. It signals when
            // an event id fires; the request is the id count of command 1.
            11 => {
                let Word(_count) = protocol::decode(c)?;
                wire::copy_handle(self.command_11_event(c)?)
            }
            // The ids that fired, into the 128-byte buffer the client
            // passes. That the read empties the set is an assumption about
            // an undocumented command: the client's library adds each read
            // to its own record of fired ids, so an id left set would fire
            // again at every read.
            21 => {
                let fired = self.events.take();
                let buffer = c.buffers[0];
                let size = fired.len().min(buffer.size as usize);
                c.host
                    .write(buffer.address, &fired[..size])
                    .map_err(ServiceFault::Host)?;
                ServiceReply::default()
            }
            // The event ids of a layer. The client's library waits for the
            // second when it has no slot to fill; what the first reports is
            // not known, and nothing fires it.
            201 => {
                let request: BindLayerEvents = protocol::decode(c)?;
                for id in [request.first_id, request.available_id] {
                    if id >= EventIds::COUNT {
                        return Err(GsvError::InvalidEventId(id).into());
                    }
                }
                self.slots
                    .bind_available_id(request.layer, request.available_id)
                    .map_err(|_| GsvError::TooManyLayerEvents(request.layer))?;
                if let Some(process) = self.process.lock().unwrap().as_ref() {
                    self.display
                        .bind_native_layer(process.id, request.layer, &self.slots);
                }
                ServiceReply::default()
            }
            // Ends 201's registration for a layer.
            202 => {
                let DoubleWord(layer) = protocol::decode(c)?;
                self.slots.unbind_available_id(layer);
                if let Some(process) = self.process.lock().unwrap().as_ref() {
                    self.display
                        .unbind_native_layer(process.id, layer, &self.slots);
                }
                ServiceReply::default()
            }
            // The native event in a slot; 32 also passes a readable event of
            // the caller's, which nothing signals and is closed.
            31 | 32 => {
                let Word(slot) = protocol::decode(c)?;
                let slot = native_slot(slot)?;
                if id == 32 {
                    close_caller_event(c)?;
                }
                wire::copy_handle(self.native_event(c, slot)?)
            }
            // The layer's buffer slots the client may fill.
            212 => {
                let DoubleWord(layer) = protocol::decode(c)?;
                wire::data(self.slots.query(layer).to_le_bytes())
            }
            // `PresentClientBuffer`: queues the image; the reply is
            // `slot_reply`'s.
            229 => {
                let request: PresentClientBuffer = protocol::decode(c)?;
                self.present(&request)?;
                self.slot_reply()
            }
            // `CancelClientBuffer`: a slot the client filled nothing in. No
            // presentation holds it, so nothing changes; the reply is 229's.
            228 => {
                let request: CancelClientBuffer = protocol::decode(c)?;
                if !self.slots.is_free(request.slot) {
                    return Err(GsvError::BusyBufferSlot(request.slot).into());
                }
                self.slot_reply()
            }
            // `BindDisplayVsyncEvent`: the slot's event signals at every
            // vsync, as it does from its creation until a binding or an
            // unbinding takes it off.
            261 => {
                let request: NativeEventBinding = protocol::decode(c)?;
                let slot = self.created_slot(request.slot)?;
                if let Some(write) = self.quiet.lock().unwrap()[slot].take() {
                    self.vsync.0.lock().unwrap()[slot] = Some(write);
                }
                ServiceReply::default()
            }
            // `QueryDisplayRefreshRate {u64 display name}`: `{u32 rate, u32}`.
            103 => {
                let DoubleWord(_display) = protocol::decode(c)?;
                let mut reply = [0; 8];
                reply[..4].copy_from_slice(&REFRESH_RATE.to_le_bytes());
                wire::data(reply)
            }
            // `{u64 display name}`: `{u64 rate bits}`, the display's current
            // refresh rate.
            354 => {
                let DoubleWord(_display) = protocol::decode(c)?;
                wire::data(REFRESH_RATE_BITS.to_le_bytes())
            }
            // `QueryDisplayVrrSupported {u64 display name}`: three u64s;
            // bit 63 of the first says variable refresh is supported, and
            // the others describe its range. jinnxd presents at a fixed
            // rate, so all are zero.
            107 => {
                let DoubleWord(_display) = protocol::decode(c)?;
                wire::data([0; 24])
            }
            // `QueryDisplayHdrPaperWhite {u64 display name}`: `{u16 nits}`,
            // padded to a word.
            105 => {
                let DoubleWord(_display) = protocol::decode(c)?;
                let mut reply = [0; 4];
                reply[..2].copy_from_slice(&HDR_PAPER_WHITE.to_le_bytes());
                wire::data(reply)
            }
            // `QueryDisplayBufferMaxResolution {u64 display name}`: `{u64
            // mode}`.
            106 => {
                let DoubleWord(_display) = protocol::decode(c)?;
                let mode = if self.display.docked() {
                    DOCKED_BUFFER_MODE
                } else {
                    HANDHELD_BUFFER_MODE
                };
                wire::data(mode.to_le_bytes())
            }
            // `QueryDisplayHdrStatus {u64 display name}`: `{u64 output
            // format, u16 peak luminance}`, padded to whole words.
            104 => {
                let DoubleWord(_display) = protocol::decode(c)?;
                let mut reply = [0; 12];
                reply[..8].copy_from_slice(&SDR_OUTPUT_FORMAT.to_le_bytes());
                reply[8..10].copy_from_slice(&SDR_PEAK_LUMINANCE.to_le_bytes());
                wire::data(reply)
            }
            // The status bindings: the slot's event signals when that
            // display status changes, which it never does here. It signals
            // once so the client reads the current status, and stops
            // signalling at vsync.
            263 | 265 | 267 | 269 | 271 => {
                let request: NativeEventBinding = protocol::decode(c)?;
                let slot = self.created_slot(request.slot)?;
                self.take_off_vsync(slot);
                if let Some(write) = &self.quiet.lock().unwrap()[slot] {
                    write.signal();
                }
                ServiceReply::default()
            }
            // The unbindings, from vsync (262) or a display status: the
            // slot's event stops signalling, whichever source it had.
            262 | 264 | 266 | 268 | 270 | 272 => {
                let request: NativeEventBinding = protocol::decode(c)?;
                let slot = self.created_slot(request.slot)?;
                self.take_off_vsync(slot);
                ServiceReply::default()
            }
            // Called every frame; log the unimplemented stub once per session.
            301 => {
                if !self.logged_command_301.load(Ordering::Relaxed)
                    && !self.logged_command_301.swap(true, Ordering::Relaxed)
                {
                    stub!(
                        "DisplaySession",
                        "command" = id,
                        "request" = format!("{:02x?}", c.data)
                    );
                }
                ServiceReply::default()
            }
            _ => {
                stub!(
                    "DisplaySession",
                    "command" = id,
                    "request" = format!("{:02x?}", c.data)
                );
                ServiceReply::default()
            }
        })
    }

    /// The handle of the native event in `slot`, created on first use.
    fn native_event(&self, c: &RequestContext<'_>, slot: usize) -> Result<u32, ServiceFault> {
        let mut native = self.native.lock().unwrap();
        if let Some(handle) = native[slot] {
            return Ok(handle);
        }
        let host = crate::receiving_host(c.host)?;
        let (read, write) = event_pair(&host.scheduler_wake());
        let handle = host
            .export_readable_event(&read)
            .map_err(|error| ServiceFault::Host(error.result_code()))?;
        self.vsync.0.lock().unwrap()[slot] = Some(write);
        native[slot] = Some(handle);
        Ok(handle)
    }

    /// The native event slot `slot`, which 31 or 32 created.
    fn created_slot(&self, slot: u32) -> Result<usize, GsvError> {
        let index = native_slot(slot)?;
        if self.native.lock().unwrap()[index].is_none() {
            return Err(GsvError::InvalidNativeEvent(slot));
        }
        Ok(index)
    }

    /// Moves `slot`'s event off vsync, if it is there. The lock order is
    /// quiet, then vsync, as in 261.
    fn take_off_vsync(&self, slot: usize) {
        let mut quiet = self.quiet.lock().unwrap();
        if let Some(write) = self.vsync.0.lock().unwrap()[slot].take() {
            quiet[slot] = Some(write);
        }
    }

    /// The handle of the session's event, created on first use.
    fn command_11_event(&self, c: &RequestContext<'_>) -> Result<u32, ServiceFault> {
        let mut event = self.command_11.lock().unwrap();
        if let Some(handle) = *event {
            return Ok(handle);
        }
        let host = crate::receiving_host(c.host)?;
        let (read, write) = event_pair(&host.scheduler_wake());
        let handle = host
            .export_readable_event(&read)
            .map_err(|error| ServiceFault::Host(error.result_code()))?;
        self.events.attach(write);
        *event = Some(handle);
        Ok(handle)
    }
}

/// Closes the readable event command 32 passes.
fn close_caller_event(c: &RequestContext<'_>) -> Result<(), ServiceFault> {
    let handle = c
        .message
        .copy_handles()
        .next()
        .ok_or(GsvError::MissingEventHandle)?;
    let host = crate::receiving_host(c.host)?;
    if host.readable_event_from_handle(handle).is_none() {
        return Err(GsvError::NotReadableEvent(handle).into());
    }
    host.close_handle(handle)
}

fn native_slot(slot: u32) -> Result<usize, GsvError> {
    if slot as usize >= NATIVE_EVENTS {
        return Err(GsvError::InvalidNativeEvent(slot));
    }
    Ok(slot as usize)
}

impl Service for DisplaySession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        match id {
            1 | 3 | 5 => tipc(protocol, 0, 0),
            11 | 31 => tipc(protocol, Word::SIZE, 0),
            21 => tipc(protocol, 0, 0).map(|spec| CommandSpec {
                buffers: vec![BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias { mode: 0 },
                }],
                ..spec
            }),
            201 => tipc(protocol, BindLayerEvents::SIZE, 0),
            103..=107 | 202 | 212 | 354 => tipc(protocol, DoubleWord::SIZE, 0),
            229 => tipc(protocol, PresentClientBuffer::SIZE, 0),
            228 => tipc(protocol, CancelClientBuffer::SIZE, 0),
            32 => tipc(protocol, Word::SIZE, 1),
            261..=272 => tipc(protocol, NativeEventBinding::SIZE, 0),
            _ => DISPLAY_RESULT_ONLY
                .iter()
                .find(|(command, _)| *command == id)
                .and_then(|&(_, size)| tipc(protocol, size, 0)),
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
