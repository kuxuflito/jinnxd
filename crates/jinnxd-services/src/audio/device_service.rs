//! Virtual device names and volumes shared by applet resource ID.
use super::{event::AudioEvent, wire};
use jinnxd_audio::{
    renderer::{DeviceChannels, RendererPlatform},
    result::NOT_IMPLEMENTED,
};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::service_host::HostedServer;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};
const NAMES: [&str; 5] = [
    "AudioStereoJackOutput",
    "AudioBuiltInSpeakerOutput",
    "AudioTvOutput",
    "AudioUsbDeviceOutput",
    "AudioExternalOutput",
];
pub struct AudioDeviceRegistry {
    channels: u32,
    platform: RendererPlatform,
    volumes: Mutex<HashMap<u64, Arc<Mutex<[f32; 5]>>>>,
}
impl AudioDeviceRegistry {
    /// `layout` is the host layout the renderer runtime was created with;
    /// `platform` selects the commands the Switch 2 audio server adds.
    pub fn new(layout: DeviceChannels, platform: RendererPlatform) -> Arc<Self> {
        Arc::new(Self {
            channels: layout.count(),
            platform,
            volumes: Mutex::new(HashMap::new()),
        })
    }
    /// A device session for an applet, with its events in `host`, the server
    /// that received the request.
    pub fn service(
        &self,
        host: &HostedServer,
        applet_id: u64,
        revision: u32,
    ) -> Result<Arc<AudioDeviceService>, ServiceFault> {
        let volumes = self
            .volumes
            .lock()
            .unwrap()
            .entry(applet_id)
            .or_insert_with(|| Arc::new(Mutex::new([0.0; 5])))
            .clone();
        let events = [
            AudioEvent::new(&host.scheduler_wake()),
            AudioEvent::new(&host.scheduler_wake()),
            AudioEvent::new(&host.scheduler_wake()),
        ];
        for event in &events {
            event.attach(host)?;
        }
        let switch2 = match self.platform {
            RendererPlatform::Switch => None,
            RendererPlatform::Switch2 => {
                let notification = AudioEvent::new(&host.scheduler_wake());
                notification.attach(host)?;
                Some(Switch2Device {
                    notification,
                    auto_tune: Mutex::new(false),
                })
            }
        };
        Ok(Arc::new(AudioDeviceService {
            volumes,
            channels: self.channels,
            usb: revision.wrapping_sub(u32::from_le_bytes(*b"REV0")) as i32 >> 24 >= 4,
            events,
            switch2,
        }))
    }
}
pub struct AudioDeviceService {
    volumes: Arc<Mutex<[f32; 5]>>,
    channels: u32,
    usb: bool,
    events: [Arc<AudioEvent>; 3],
    /// Commands 15 to 20, which the Switch 2 server serves and the Switch
    /// server leaves unimplemented.
    switch2: Option<Switch2Device>,
}
/// The device-set notifications and the volume auto-tune switch of a
/// Switch 2 device session.
struct Switch2Device {
    /// Signals when the input or output device set changes, which the
    /// virtual devices never do.
    notification: Arc<AudioEvent>,
    /// `SetAudioDeviceOutputVolumeAutoTuneEnabled`'s flag; the host volume
    /// is not tuned.
    auto_tune: Mutex<bool>,
}
impl AudioDeviceService {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        match c.command_id {
            0 | 6 | 14 => {
                let range = wire::buffer(c, 0);
                let mut count = 0u32;
                for (index, name) in NAMES
                    .into_iter()
                    .enumerate()
                    .filter(|(index, _)| self.usb || *index != 3)
                {
                    if u64::from(count) >= range.size / 256 {
                        break;
                    }
                    let name = if c.command_id == 14 && matches!(index, 0 | 3 | 4) {
                        "AudioExternalOutput"
                    } else {
                        name
                    };
                    let mut bytes = [0; 256];
                    bytes[..name.len()].copy_from_slice(name.as_bytes());
                    c.host
                        .write(range.address.wrapping_add(u64::from(count) * 256), &bytes)
                        .map_err(ServiceFault::Host)?;
                    count += 1;
                }
                Ok(wire::data(count.to_le_bytes()))
            }
            1 | 2 | 7 | 8 => {
                let range = wire::buffer(c, 0);
                let mut bytes = [0; 256];
                if range.size >= 256 {
                    c.host
                        .read(range.address, &mut bytes)
                        .map_err(ServiceFault::Host)?;
                }
                let name = &bytes[..bytes.iter().position(|byte| *byte == 0).unwrap_or(256)];
                let index = NAMES
                    .iter()
                    .position(|candidate| candidate.as_bytes() == name);
                let mut volumes = self.volumes.lock().unwrap();
                if matches!(c.command_id, 1 | 7) {
                    let volume = f32::from_le_bytes(wire::input(c, 0)?);
                    if let Some(index) = index {
                        volumes[if index == 3 && !self.usb { 0 } else { index }] = volume;
                    }
                    Ok(ServiceReply::default())
                } else {
                    Ok(wire::data(
                        index
                            .filter(|index| self.usb || *index != 3)
                            .map_or(0.0, |index| volumes[index])
                            .to_le_bytes(),
                    ))
                }
            }
            3 | 10 | 13 => {
                let name = "AudioTvOutput";
                let range = wire::buffer(c, 0);
                if range.size >= 256 {
                    let mut bytes = [0; 256];
                    bytes[..name.len()].copy_from_slice(name.as_bytes());
                    c.host
                        .write(range.address, &bytes)
                        .map_err(ServiceFault::Host)?;
                }
                Ok(ServiceReply::default())
            }
            4 | 11 | 12 => {
                let index = match c.command_id {
                    4 => 0,
                    11 => 1,
                    _ => 2,
                };
                Ok(ServiceReply {
                    copy_handles: vec![self.events[index].handle().unwrap_or(0)],
                    ..ServiceReply::default()
                })
            }
            5 => Ok(wire::data(self.channels.to_le_bytes())),
            15..=20 => match &self.switch2 {
                Some(device) => device.handle(c),
                None => Ok(ServiceReply::error(NOT_IMPLEMENTED)),
            },
            _ => unreachable!(),
        }
    }
}
impl Switch2Device {
    fn handle(&self, c: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            // `Acquire{Input,Output}DeviceNotification {u64}`: one event for
            // both sets.
            15 | 17 => ServiceReply {
                copy_handles: vec![
                    self.notification
                        .handle()
                        .ok_or_else(|| wire::native("device notification is not attached"))?,
                ],
                ..ServiceReply::default()
            },
            // `Release{Input,Output}DeviceNotification {u64}`.
            16 | 18 => ServiceReply::default(),
            // `SetAudioDeviceOutputVolumeAutoTuneEnabled {bool}`.
            19 => {
                let [enabled] = wire::input(c, 0)?;
                *self.auto_tune.lock().unwrap() = enabled != 0;
                ServiceReply::default()
            }
            // `IsAudioDeviceOutputVolumeAutoTuneEnabled`: a bool.
            20 => wire::data([u8::from(*self.auto_tune.lock().unwrap())]),
            id => unreachable!("Switch 2 device command {id} is not in 15 to 20"),
        })
    }
}
impl Service for AudioDeviceService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol == Protocol::Cmif {
            super::contracts::device(id)
        } else {
            None
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    fn close(&self) -> Result<(), ServiceFault> {
        for event in &self.events {
            event.close();
        }
        if let Some(device) = &self.switch2 {
            device.notification.close();
        }
        Ok(())
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.close()
    }
}
