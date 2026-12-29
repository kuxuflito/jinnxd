//! The smaller proxy children: window, audio and display controllers, home menu
//! functions and the process winding controller.
use super::{
    AmEnvironment, cached_handle, copy_handle, log_bool, result, stub,
    types::APPLET_PROCESS_LAUNCH_REASON_SIZE,
};
use crate::application::wire;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{ReadableEvent, WritableEvent, event_pair};
use std::sync::{Arc, Mutex};

fn cmif(protocol: Protocol, supported: bool) -> Option<CommandSpec> {
    (protocol == Protocol::Cmif && supported).then(CommandSpec::default)
}

/// `IWindowController`.
pub(super) struct WindowController {
    env: Arc<AmEnvironment>,
    pid: u64,
}

impl WindowController {
    pub(super) fn new(env: Arc<AmEnvironment>, pid: u64) -> Self {
        Self { env, pid }
    }
}

impl Service for WindowController {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        cmif(protocol, matches!(id, 1 | 10))
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match c.command_id {
            1 => match self.env.state.add_resource_user_id(self.pid) {
                Ok(id) => {
                    let id = i64::from(id);
                    stub!("GetAppletResourceUserId", "appletResourceUserId" = id);
                    wire::data(id.to_le_bytes())
                }
                Err(error) => crate::fault_reply(ServiceFault::Native(Box::new(error))),
            },
            10 => {
                stub!("AcquireForegroundRights");
                ServiceReply::default()
            }
            _ => unreachable!(),
        }
    }
}

/// `IAudioController`: reads the volumes, discards them and reports 1.0.
pub(super) struct AudioController;

impl AudioController {
    fn handle(c: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 => {
                wire::input::<8>(c, 0)?;
                stub!("SetExpectedMasterVolume");
                ServiceReply::default()
            }
            1 | 2 => {
                let reply = wire::data(1f32.to_le_bytes());
                if c.command_id == 1 {
                    stub!("GetMainAppletExpectedMasterVolume");
                } else {
                    stub!("GetLibraryAppletExpectedMasterVolume");
                }
                reply
            }
            3 => {
                // The u64 is read directly after the f32, at offset 4 rather than
                // the aligned offset 8. Both values are dropped, so only the
                // minimum request size depends on it.
                wire::input::<12>(c, 0)?;
                stub!("ChangeMainAppletMasterVolume");
                ServiceReply::default()
            }
            4 => {
                wire::input::<4>(c, 0)?;
                stub!("SetTransparentVolumeRate");
                ServiceReply::default()
            }
            _ => unreachable!(),
        })
    }
}

impl Service for AudioController {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        cmif(protocol, id <= 4)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        Self::handle(c).unwrap_or_else(crate::fault_reply)
    }
}

/// The Switch 2 graphics-scale controller (application proxy command 60).
///
/// A stand-in: the interface's real name and state are not documented.
/// nn::oe's `GetCurrentGraphicsScale` reads command 10 and accepts a scale of
/// 10, 20 or 30; this reports 10 with the two following reply words zero. The
/// scale never changes, so command 1050, which enables change notifications
/// with a bool, has nothing to notify.
pub(super) struct GraphicsScaleController;

/// The first graphics scale nn::oe accepts.
const GRAPHICS_SCALE: u32 = 10;

impl GraphicsScaleController {
    fn handle(c: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            10 => {
                let mut reply = [0; 12];
                reply[..4].copy_from_slice(&GRAPHICS_SCALE.to_le_bytes());
                stub!("GetCurrentGraphicsScale");
                wire::data(reply)
            }
            1050 => {
                wire::input::<1>(c, 0)?;
                stub!("SetGraphicsScaleChangedNotificationEnabled");
                ServiceReply::default()
            }
            _ => unreachable!(),
        })
    }
}

impl Service for GraphicsScaleController {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        cmif(protocol, matches!(id, 10 | 1050))
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        Self::handle(c).unwrap_or_else(crate::fault_reply)
    }
}

/// `IDisplayController`: capture buffer acquisition over the boot capture
/// transfer memory. Nothing is ever captured into it.
#[derive(Default)]
pub(super) struct DisplayController {
    acquired: Mutex<Acquired>,
}

#[derive(Default)]
struct Acquired {
    last_application: bool,
    caller_applet: bool,
}

impl DisplayController {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut acquired = self.acquired.lock().unwrap();
        let acquired = &mut *acquired;
        Ok(match c.command_id {
            8 => {
                // The s32 is read directly after the b8, at offset 1 rather than
                // the aligned offset 4. Both values are only logged, so only the
                // minimum request size depends on it.
                let input = wire::input::<5>(c, 0)?;
                let unknown2 = i32::from_le_bytes(input[1..5].try_into().unwrap());
                stub!(
                    "TakeScreenShotOfOwnLayer",
                    "unknown1" = log_bool(input[0] != 0),
                    "unknown2" = unknown2,
                );
                ServiceReply::default()
            }
            11 | 15 => {
                let flag = if c.command_id == 11 {
                    &mut acquired.last_application
                } else {
                    &mut acquired.caller_applet
                };
                if !*flag {
                    return Ok(ServiceReply::error(result::BUFFER_NOT_ACQUIRED));
                }
                *flag = false;
                ServiceReply::default()
            }
            16 | 18 => {
                let flag = if c.command_id == 16 {
                    &mut acquired.last_application
                } else {
                    &mut acquired.caller_applet
                };
                if *flag {
                    return Ok(ServiceReply::error(result::BUFFER_ALREADY_ACQUIRED));
                }
                // Each acquisition exports a new handle, which the service never
                // closes.
                let host = crate::receiving_host(c.host)?;
                let handle = host
                    .export_transfer_memory(host.boot_memory().capture.clone())
                    .map_err(|_| wire::native("service process handle table is full"))?;
                *flag = true;
                let mut reply = copy_handle(handle);
                reply.data.push(1);
                reply
            }
            _ => unreachable!(),
        })
    }
}

impl Service for DisplayController {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        cmif(protocol, matches!(id, 8 | 11 | 15 | 16 | 18))
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}

/// `IHomeMenuFunctions`. The general channel event is never signalled.
pub(super) struct HomeMenuFunctions {
    channel: (ReadableEvent, WritableEvent),
    channel_handle: Mutex<u32>,
}

impl HomeMenuFunctions {
    pub(super) fn new(wake: &jinnxd_kernel::SchedulerWake) -> Self {
        Self {
            channel: event_pair(wake),
            channel_handle: Mutex::new(0),
        }
    }
}

impl Service for HomeMenuFunctions {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        cmif(protocol, matches!(id, 10 | 21))
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match c.command_id {
            10 => {
                stub!("RequestToGetForeground");
                ServiceReply::default()
            }
            21 => {
                let mut handle = self.channel_handle.lock().unwrap();
                match cached_handle(c, &mut handle, &self.channel.0) {
                    Ok(handle) => {
                        stub!("GetPopFromGeneralChannelEvent");
                        copy_handle(handle)
                    }
                    Err(fault) => crate::fault_reply(fault),
                }
            }
            _ => unreachable!(),
        }
    }
}

/// `IProcessWindingController`: the launch reason flag is always 0.
pub(super) struct ProcessWindingController;

impl Service for ProcessWindingController {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        cmif(protocol, id == 0)
    }
    fn dispatch(&self, _c: &mut RequestContext<'_>) -> ServiceReply {
        wire::data([0; APPLET_PROCESS_LAUNCH_REASON_SIZE])
    }
}
