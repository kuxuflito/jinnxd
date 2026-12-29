//! `audsmx:u` (`nn::audio::sysmix::IUserSessionManager`): the Switch 2 sound
//! mixer, which creates the streams that `auddmg:u` attaches to outputs.
//!
//! The SDK converts its session to a domain, so the user session and the
//! stream sessions are domain objects.
use super::{
    contracts::{IN, spec},
    devmgr::DEVICE_ID,
    stream::{Stream, StreamError, StreamFormat, StreamRuntime, is_page_range},
    wire,
};
use jinnxd_audio::result::{DEVICE_NOT_FOUND, NOT_FOUND, OPERATION_FAILED, UNSUPPORTED_OPERATION};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::RetainedProcessMemory;
use std::sync::Arc;

/// A stream buffer that is not a page range, or too small for its ring: the
/// result the SDK's own ring set-up returns for a buffer off whole pages.
const INVALID_BUFFER: u32 = 153 | (1605 << 9);
/// An argument the server rejects: a gain outside its range, or a stream id
/// buffer that does not hold whole u32s.
const INVALID_ARGUMENT: u32 = 153 | (900 << 9);
/// The creation flags' ring mode (bits 0 to 2): 4, the client writes frames.
const CLIENT_WRITES: u32 = 4;
const RING_MODE_MASK: u32 = 7;

/// The `audsmx:u` root. Command 0 takes the PID, the client's process handle,
/// a u32 (1) and a reserved u64, and opens a user session over that
/// process's memory.
pub(crate) struct SoundMixer {
    streams: Arc<StreamRuntime>,
}

impl SoundMixer {
    pub(crate) fn new(streams: Arc<StreamRuntime>) -> Self {
        Self { streams }
    }

    fn open(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let handle = c
            .message
            .copy_handles()
            .next()
            .ok_or_else(|| wire::native("sound mixer request has no process handle"))?;
        let host = crate::receiving_host(c.host)?;
        let process = host.process_from_handle(handle);
        host.close_handle(handle)?;
        let process =
            process.ok_or_else(|| wire::native("sound mixer process handle names no process"))?;
        Ok(ServiceReply {
            objects: vec![Some(Arc::new(MixerSession {
                streams: self.streams.clone(),
                memory: process.resources.memory.clone(),
            }))],
            ..ServiceReply::default()
        })
    }
}

impl Service for SoundMixer {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(|| spec(0x10, true, 1, 1, &[]))
    }

    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.open(c).unwrap_or_else(crate::fault_reply)
    }
}

/// `nn::audio::sysmix::IUserSession`. The 19.3.3 SDK sends only command 1.
/// Commands 2 and 3 take a type-5 buffer of u32 stream ids and start or stop
/// each stream, as the device manager's 700 and 800 do.
struct MixerSession {
    streams: Arc<StreamRuntime>,
    memory: RetainedProcessMemory,
}

/// Command 1, `CreateStream`.
const CREATE_STREAM: u32 = 1;
const ENGAGE_STREAMS: u32 = 2;
const DISENGAGE_STREAMS: u32 = 3;

impl MixerSession {
    /// `CreateStream {u32 device id, u32 creation flags, u64 applet resource
    /// user id, u64 buffer, u64 size}` with the stream's name: the stream id
    /// and its session.
    fn create(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let device = u32::from_le_bytes(wire::input(c, 0)?);
        let flags = u32::from_le_bytes(wire::input(c, 4)?);
        let buffer = u64::from_le_bytes(wire::input(c, 0x10)?);
        let size = u64::from_le_bytes(wire::input(c, 0x18)?);
        if device != DEVICE_ID {
            return Ok(ServiceReply::error(DEVICE_NOT_FOUND));
        }
        if flags & RING_MODE_MASK != CLIENT_WRITES {
            return Ok(ServiceReply::error(UNSUPPORTED_OPERATION));
        }
        if !is_page_range(buffer, size) {
            return Ok(ServiceReply::error(INVALID_BUFFER));
        }
        let stream = self.streams.create(
            crate::receiving_host(c.host)?,
            self.memory.clone(),
            buffer,
            size,
        )?;
        Ok(ServiceReply {
            data: stream.id().to_le_bytes().to_vec(),
            objects: vec![Some(Arc::new(StreamSession {
                streams: self.streams.clone(),
                stream,
            }))],
            ..ServiceReply::default()
        })
    }

    /// Starts (`ENGAGE_STREAMS`) or stops (`DISENGAGE_STREAMS`) each stream
    /// the buffer names, in order, and stops at the first failure.
    fn set_engagement(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let change = if c.command_id == ENGAGE_STREAMS {
            StreamRuntime::attach
        } else {
            StreamRuntime::detach
        };
        let range = wire::buffer(c, 0);
        if !range.size.is_multiple_of(4) {
            return Ok(ServiceReply::error(INVALID_ARGUMENT));
        }
        for offset in (0..range.size).step_by(4) {
            let mut id = [0; 4];
            c.host
                .read(range.address + offset, &mut id)
                .map_err(ServiceFault::Host)?;
            let id = u32::from_le_bytes(id);
            let changed = change(&self.streams, id);
            if changed.is_err() {
                return Ok(result(changed));
            }
        }
        Ok(ServiceReply::default())
    }
}

impl Service for MixerSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        Some(match id {
            CREATE_STREAM => spec(0x20, true, 0, 1, &[IN]),
            ENGAGE_STREAMS | DISENGAGE_STREAMS => spec(0, false, 0, 0, &[IN]),
            _ => return None,
        })
    }

    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        if c.command_id == CREATE_STREAM {
            self.create(c)
        } else {
            self.set_engagement(c)
        }
        .unwrap_or_else(crate::fault_reply)
    }
}

/// `nn::audio::sysmix::IExternalStreamSession`. Commands 9 to 11 (clock,
/// prime and purge) are not served.
struct StreamSession {
    streams: Arc<StreamRuntime>,
    stream: Arc<Stream>,
}

const OPEN_STREAM: u32 = 0;
const CLOSE_STREAM: u32 = 1;
const GET_STREAM_STATE: u32 = 2;
const GET_STREAM_GAIN: u32 = 3;
const SET_STREAM_GAIN: u32 = 4;
const ACQUIRE_STATE_EVENT: u32 = 5;
const RELEASE_STATE_EVENT: u32 = 6;
const ACQUIRE_DATA_EVENT: u32 = 7;
const RELEASE_DATA_EVENT: u32 = 8;
const RENAME_STREAM: u32 = 12;

impl StreamSession {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        match c.command_id {
            // `OpenStream {StreamFormat, s32 frames, s32 prefill, u32 options}`.
            OPEN_STREAM => {
                let format = wire::input::<{ StreamFormat::WIRE_SIZE }>(c, 0)?;
                let frames = i32::from_le_bytes(wire::input(c, 0xc)?);
                let prefill = i32::from_le_bytes(wire::input(c, 0x10)?);
                let options = u32::from_le_bytes(wire::input(c, 0x14)?);
                let Some(format) = StreamFormat::supported(&format) else {
                    return Ok(ServiceReply::error(UNSUPPORTED_OPERATION));
                };
                Ok(result(self.stream.open(format, frames, prefill, options)))
            }
            CLOSE_STREAM => {
                self.stream.close();
                Ok(ServiceReply::default())
            }
            GET_STREAM_STATE => Ok(ServiceReply {
                data: (self.stream.status() as u32).to_le_bytes().to_vec(),
                ..ServiceReply::default()
            }),
            GET_STREAM_GAIN => Ok(ServiceReply {
                data: self.stream.gain().to_le_bytes().to_vec(),
                ..ServiceReply::default()
            }),
            // `SetStreamGain {f32 gain, u32 reserved, s64 ramp in nanoseconds}`.
            SET_STREAM_GAIN => {
                let gain = f32::from_le_bytes(wire::input(c, 0)?);
                let ramp = i64::from_le_bytes(wire::input(c, 8)?);
                Ok(result(self.stream.set_gain(gain, ramp)))
            }
            // `AcquireStreamDataEvent {u32 mode, s32 threshold}`: the event.
            ACQUIRE_DATA_EVENT => {
                let mode = u32::from_le_bytes(wire::input(c, 0)?);
                let threshold = i32::from_le_bytes(wire::input(c, 4)?);
                Ok(match self.stream.acquire_data_event(mode, threshold) {
                    Ok(handle) => ServiceReply {
                        copy_handles: vec![handle],
                        ..ServiceReply::default()
                    },
                    Err(error) => result(Err(error)),
                })
            }
            RELEASE_DATA_EVENT => {
                self.stream.release_data_event();
                Ok(ServiceReply::default())
            }
            // The event the stream signals when its state changes.
            ACQUIRE_STATE_EVENT => Ok(match self.stream.state_event() {
                Some(handle) => ServiceReply {
                    copy_handles: vec![handle],
                    ..ServiceReply::default()
                },
                None => result(Err(StreamError::InvalidState)),
            }),
            // The state event stays with the stream, and the name is not
            // kept, so neither command changes anything.
            RELEASE_STATE_EVENT | RENAME_STREAM => Ok(ServiceReply::default()),
            id => unreachable!("sound mixer stream command {id} has no specification"),
        }
    }
}

fn result(result: Result<(), StreamError>) -> ServiceReply {
    match result {
        Ok(()) => ServiceReply::default(),
        Err(StreamError::Unsupported) => ServiceReply::error(UNSUPPORTED_OPERATION),
        Err(StreamError::InvalidBuffer) => ServiceReply::error(INVALID_BUFFER),
        Err(StreamError::InvalidGain) => ServiceReply::error(INVALID_ARGUMENT),
        Err(StreamError::NotFound) => ServiceReply::error(NOT_FOUND),
        Err(StreamError::InvalidState) => ServiceReply::error(OPERATION_FAILED),
    }
}

impl Service for StreamSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        Some(match id {
            OPEN_STREAM => spec(0x18, false, 0, 0, &[]),
            CLOSE_STREAM | RELEASE_DATA_EVENT | GET_STREAM_STATE | GET_STREAM_GAIN
            | ACQUIRE_STATE_EVENT => spec(0, false, 0, 0, &[]),
            // Neither reads its request; the references accept any layout.
            // 6 takes no data and 12 a name buffer.
            RELEASE_STATE_EVENT | RENAME_STREAM => CommandSpec::default(),
            SET_STREAM_GAIN => spec(0x10, false, 0, 0, &[]),
            ACQUIRE_DATA_EVENT => spec(8, false, 0, 0, &[]),
            _ => return None,
        })
    }

    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }

    /// The domain closes its objects when the guest closes one or the
    /// session ends; a server stop shuts the stream runtime down instead.
    fn close(&self) -> Result<(), ServiceFault> {
        self.streams.destroy(&self.stream);
        Ok(())
    }
}
