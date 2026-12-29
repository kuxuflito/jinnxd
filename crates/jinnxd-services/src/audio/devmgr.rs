//! `auddmg:u` (`nn::audio::devmgr::IUserSessionManager`): the Switch 2
//! virtual output devices and the attachment of sound mixer streams to them.
//!
//! jinnxd has one virtual output device. Its streams play on host outputs
//! opened per stream; capture devices and the mix topology commands are not
//! served.
use super::{
    contracts::{IN, OUT, spec},
    event::AudioEvent,
    stream::{OUTPUT_LATENCY_NS, SAMPLE_RATE, StreamError, StreamFormat, StreamRuntime},
    wire,
};
use jinnxd_audio::result::{DEVICE_NOT_FOUND, NOT_FOUND, OPERATION_FAILED};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::service_host::HostedServer;
use std::sync::Arc;

/// The one virtual output device's name.
const DEVICE_NAME: &[u8] = b"VirtualAudioOut";
/// The device id the sound mixer's `CreateStream` receives.
pub(super) const DEVICE_ID: u32 = 1;
/// `DeviceFunctionality` 1: output.
const OUTPUT: u32 = 1;
/// Name buffers in replies are 0x100 bytes.
const NAME_SIZE: usize = 0x100;
/// `GetVirtualDeviceProfile`'s reply size.
const PROFILE_SIZE: usize = 0x228;

const LIST_DEVICE_NAMES: u32 = 0;
const DEFAULT_DEVICE_NAME: u32 = 100;
const IS_FORMAT_SUPPORTED: u32 = 300;
const DEVICE_PROFILE: u32 = 401;
const ACQUIRE_DEVICE_STATE_EVENT: u32 = 500;
const ATTACH_STREAM: u32 = 700;
const DETACH_STREAM: u32 = 800;

/// The `auddmg:u` root. Command 0 takes the PID, a u32 (1), the applet
/// resource user id and a reserved u64, and opens a user session.
pub(crate) struct DeviceManager {
    streams: Arc<StreamRuntime>,
    channels: u32,
    state_event: Arc<AudioEvent>,
}

impl DeviceManager {
    /// The device reports `channels`, the host layout's channel count.
    pub(crate) fn new(host: &HostedServer, streams: Arc<StreamRuntime>, channels: u32) -> Self {
        let state_event = AudioEvent::new(&host.scheduler_wake());
        Self {
            streams,
            channels,
            state_event,
        }
    }
}

impl Service for DeviceManager {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(|| spec(0x18, true, 0, 1, &[]))
    }

    fn dispatch(&self, _c: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            objects: vec![Some(Arc::new(DeviceSession {
                streams: self.streams.clone(),
                channels: self.channels,
                state_event: self.state_event.clone(),
            }))],
            ..ServiceReply::default()
        }
    }
}

/// `nn::audio::devmgr::IUserSession`.
struct DeviceSession {
    streams: Arc<StreamRuntime>,
    channels: u32,
    /// The output device's state event. The one device never changes state,
    /// so nothing signals it.
    state_event: Arc<AudioEvent>,
}

impl DeviceSession {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        match c.command_id {
            // `ListVirtualDeviceNames {u8, u32 functionality}`: the count.
            LIST_DEVICE_NAMES => {
                let functionality = u32::from_le_bytes(wire::input(c, 4)?);
                let out = wire::buffer(c, 0);
                let count = u32::from(functionality == OUTPUT && out.size >= NAME_SIZE as u64);
                if count != 0 {
                    write_name(c, out.address)?;
                }
                Ok(wire::data(count.to_le_bytes()))
            }
            DEFAULT_DEVICE_NAME => {
                if u32::from_le_bytes(wire::input(c, 0)?) != OUTPUT {
                    return Ok(ServiceReply::error(DEVICE_NOT_FOUND));
                }
                let out = wire::buffer(c, 0);
                if out.size < NAME_SIZE as u64 {
                    return Err(wire::native("device name buffer is too small"));
                }
                write_name(c, out.address)?;
                Ok(ServiceReply::default())
            }
            // `{StreamFormat, u32 functionality}` and the device name.
            IS_FORMAT_SUPPORTED => {
                if !self.names_output(c, 0, 12)? {
                    return Ok(ServiceReply::error(DEVICE_NOT_FOUND));
                }
                let format = wire::input::<{ StreamFormat::WIRE_SIZE }>(c, 0)?;
                Ok(match StreamFormat::supported(&format) {
                    Some(_) => ServiceReply::default(),
                    None => ServiceReply::error(OPERATION_FAILED),
                })
            }
            DEVICE_PROFILE => {
                if !self.names_output(c, 1, 0)? {
                    return Ok(ServiceReply::error(DEVICE_NOT_FOUND));
                }
                let out = wire::buffer(c, 0);
                if out.size < PROFILE_SIZE as u64 {
                    return Err(wire::native("device profile buffer is too small"));
                }
                c.host
                    .write(out.address, &self.profile())
                    .map_err(ServiceFault::Host)?;
                Ok(ServiceReply::default())
            }
            // 16 bytes and the device name: the device's state event.
            ACQUIRE_DEVICE_STATE_EVENT => Ok(ServiceReply {
                copy_handles: vec![self.state_event.attach(crate::receiving_host(c.host)?)?],
                ..ServiceReply::default()
            }),
            // `{u32 stream id, u32 functionality}` and the device name.
            ATTACH_STREAM => {
                if !self.names_output(c, 0, 4)? {
                    return Ok(ServiceReply::error(DEVICE_NOT_FOUND));
                }
                let id = u32::from_le_bytes(wire::input(c, 0)?);
                Ok(stream_reply(self.streams.attach(id)))
            }
            DETACH_STREAM => {
                let id = u32::from_le_bytes(wire::input(c, 0)?);
                Ok(stream_reply(self.streams.detach(id)))
            }
            id => unreachable!("auddmg:u session command {id} has no specification"),
        }
    }

    /// Whether the request names the output device: the functionality at
    /// `offset` and the name in input buffer `buffer`, which carries the
    /// name's bytes without a terminator.
    fn names_output(
        &self,
        c: &mut RequestContext<'_>,
        buffer: usize,
        offset: usize,
    ) -> Result<bool, ServiceFault> {
        if u32::from_le_bytes(wire::input(c, offset)?) != OUTPUT {
            return Ok(false);
        }
        let range = wire::buffer(c, buffer);
        if range.size != DEVICE_NAME.len() as u64 {
            return Ok(false);
        }
        let mut name = [0; DEVICE_NAME.len()];
        c.host
            .read(range.address, &mut name)
            .map_err(ServiceFault::Host)?;
        Ok(name == DEVICE_NAME)
    }

    /// The device profile: the name, the channel count at 0x108, the sample
    /// rate at 0x10c, the output latency in nanoseconds at 0x218 and the
    /// device id at 0x220.
    fn profile(&self) -> [u8; PROFILE_SIZE] {
        let mut profile = [0; PROFILE_SIZE];
        profile[..DEVICE_NAME.len()].copy_from_slice(DEVICE_NAME);
        profile[0x108..0x10c].copy_from_slice(&self.channels.to_le_bytes());
        profile[0x10c..0x110].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
        profile[0x218..0x220].copy_from_slice(&OUTPUT_LATENCY_NS.to_le_bytes());
        profile[0x220..0x224].copy_from_slice(&DEVICE_ID.to_le_bytes());
        profile
    }
}

fn write_name(c: &mut RequestContext<'_>, address: u64) -> Result<(), ServiceFault> {
    let mut name = [0; NAME_SIZE];
    name[..DEVICE_NAME.len()].copy_from_slice(DEVICE_NAME);
    c.host.write(address, &name).map_err(ServiceFault::Host)
}

fn stream_reply(result: Result<(), StreamError>) -> ServiceReply {
    match result {
        Ok(()) => ServiceReply::default(),
        Err(StreamError::NotFound) => ServiceReply::error(NOT_FOUND),
        Err(_) => ServiceReply::error(OPERATION_FAILED),
    }
}

impl Service for DeviceSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        Some(match id {
            LIST_DEVICE_NAMES => spec(8, false, 0, 0, &[OUT]),
            DEFAULT_DEVICE_NAME => spec(4, false, 0, 0, &[OUT]),
            IS_FORMAT_SUPPORTED => spec(0x10, false, 0, 0, &[IN]),
            DEVICE_PROFILE => spec(4, false, 0, 0, &[OUT, IN]),
            ACQUIRE_DEVICE_STATE_EVENT => spec(0x10, false, 0, 0, &[IN]),
            ATTACH_STREAM => spec(8, false, 0, 0, &[IN]),
            DETACH_STREAM => spec(4, false, 0, 0, &[]),
            _ => return None,
        })
    }

    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
