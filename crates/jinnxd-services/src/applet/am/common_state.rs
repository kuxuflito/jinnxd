//! `ICommonStateGetter`: messages, focus, operation and performance modes,
//! VR mode, the default display resolution and the Switch 2 camera claim.
use super::{AmEnvironment, cached_handle, copy_handle, result, stub, types::OperationMode};
use crate::{applet::seams, application::wire};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{ReadableEvent, event_pair};
use std::sync::{Arc, Mutex};

/// `nn::settings::RegionCode::China`.
const REGION_CHINA: u32 = 4;
/// `PlatformRegion::Global` and `PlatformRegion::China`.
const PLATFORM_GLOBAL: u8 = 1;
const PLATFORM_CHINA: u8 = 2;

pub(super) struct CommonStateGetter {
    env: Arc<AmEnvironment>,
    /// Never signalled.
    sleep_lock: ReadableEvent,
    fields: Mutex<Fields>,
}

#[derive(Default)]
struct Fields {
    vr_mode: bool,
    message_handle: u32,
    resolution_handle: u32,
    sleep_lock_handle: u32,
}

impl CommonStateGetter {
    pub(super) fn new(env: Arc<AmEnvironment>) -> Self {
        Self {
            env: env.clone(),
            sleep_lock: event_pair(&env.state.wake).0,
            fields: Mutex::default(),
        }
    }

    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let env = &self.env;
        let mut fields = self.fields.lock().unwrap();
        Ok(match c.command_id {
            0 => {
                let handle =
                    cached_handle(c, &mut fields.message_handle, env.state.message_event())?;
                copy_handle(handle)
            }
            1 => match env.state.receive() {
                Some(message) => wire::data((message as i32).to_le_bytes()),
                None => ServiceReply::error(result::NO_MESSAGES),
            },
            5 => {
                let mode = if env.settings.read().unwrap().docked {
                    OperationMode::Docked
                } else {
                    OperationMode::Handheld
                };
                wire::data([mode as u8])
            }
            6 => wire::data((env.performance.lock().unwrap().mode as u32).to_le_bytes()),
            8 => {
                // Unknown value.
                let reply = wire::data([0]);
                stub!("GetBootMode");
                reply
            }
            9 => wire::data([env.state.focus()]),
            10 => {
                stub!("RequestToAcquireSleepLock");
                ServiceReply::default()
            }
            13 => {
                let handle = cached_handle(c, &mut fields.sleep_lock_handle, &self.sleep_lock)?;
                stub!("GetAcquiredSleepLockEvent");
                copy_handle(handle)
            }
            50 => wire::data([u8::from(fields.vr_mode)]),
            51 => {
                let enabled = wire::input::<1>(c, 0)?[0] != 0;
                self.update_vr_mode(&mut fields, enabled)?;
                ServiceReply::default()
            }
            52 => {
                // The flag is read and dropped: there is no backlight to turn off.
                wire::input::<1>(c, 0)?;
                stub!("SetLcdBacklighOffEnabled");
                ServiceReply::default()
            }
            53 | 54 => {
                self.update_vr_mode(&mut fields, c.command_id == 53)?;
                ServiceReply::default()
            }
            60 => {
                // The default display's resolution for the current operation mode.
                let (width, height) = if env.settings.read().unwrap().docked {
                    (1920u32, 1080u32)
                } else {
                    (1280, 720)
                };
                let mut data = width.to_le_bytes().to_vec();
                data.extend(height.to_le_bytes());
                wire::data(data)
            }
            61 => {
                let handle = cached_handle(
                    c,
                    &mut fields.resolution_handle,
                    env.state.resolution_change_event(),
                )?;
                copy_handle(handle)
            }
            62 => {
                let reply = wire::data(0i32.to_le_bytes());
                stub!("GetHdcpAuthenticationState");
                reply
            }
            // `SetCpuBoostMode`: 0 is normal. The Switch SDK sends 1 for
            // FastLoad; the Switch 2 SDK sends 2 for it and rejects 1.
            66 => {
                let mode = u32::from_le_bytes(wire::input(c, 0)?);
                let fast_load = match env.target {
                    jinnxd_content::GuestTarget::Nx1 => 1,
                    jinnxd_content::GuestTarget::Nx2 => 2,
                };
                if mode != 0 && mode != fast_load {
                    return Ok(ServiceReply::error(result::INVALID_PARAMETERS));
                }
                env.performance.lock().unwrap().cpu_boost = mode;
                ServiceReply::default()
            }
            91 => {
                let state = env.performance.lock().unwrap();
                wire::data(state.configuration(state.mode).to_le_bytes())
            }
            300 => {
                let region = env.settings.read().unwrap().region;
                wire::data([if region == REGION_CHINA {
                    PLATFORM_CHINA
                } else {
                    PLATFORM_GLOBAL
                }])
            }
            // `BeginUsingCameraResource` and `EndUsingCameraResource`: the
            // game's camera library claims the camera and returns it. Neither
            // carries data. The `nn::applet` functions that send them abort
            // the game on a failure, in Star Fox's SDK module (build
            // 41d4de4a3b78214a). The game is the camera's only user in
            // jinnxd, so both succeed.
            650 | 651 => ServiceReply::default(),
            // Accepted without effect.
            900 => ServiceReply::default(),
            _ => unreachable!(),
        })
    }

    /// Only a change reaches `lbl`. The field changes first, so a failed `lbl`
    /// call still records the new mode.
    fn update_vr_mode(&self, fields: &mut Fields, enabled: bool) -> Result<(), ServiceFault> {
        if fields.vr_mode == enabled {
            return Ok(());
        }
        fields.vr_mode = enabled;
        seams::require(
            &self.env.seams.backlight,
            "lbl VR mode (Horizon lbl service)",
        )?
        .set_vr_mode(enabled)
    }
}

impl Service for CommonStateGetter {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        let nx2 = self.env.target == jinnxd_content::GuestTarget::Nx2;
        (protocol == Protocol::Cmif
            && (matches!(
                id,
                0 | 1 | 5 | 6 | 8 | 9 | 10 | 13 | 50..=54 | 60..=62 | 66 | 91 | 300 | 900
            ) || (nx2 && matches!(id, 650 | 651))))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
