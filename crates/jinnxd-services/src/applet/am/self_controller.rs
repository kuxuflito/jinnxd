//! `ISelfController`: exit, fatal-section bookkeeping, notification flags,
//! managed display layers, idle and sleep state and screenshots.
//!
//! The operation and performance mode notification flags go to the applet
//! state. Several other flags (screenshot permission, restart message,
//! out-of-focus suspending, request-to-display, album notifications,
//! screenshot orientation, record volume mute) are read, most of them logged,
//! and not stored: nothing acts on them.
use super::{
    AmEnvironment, cached_handle, copy_handle, log_bool, result, stub,
    types::{ALBUM_REPORT_OPTION_MAX, WIRELESS_PRIORITY_MODE_MAX},
};
use crate::{applet::seams, application::wire};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{ReadableEvent, WritableEvent, event_pair};
use std::sync::{Arc, Mutex};

const DISPLAY_LAYERS: &str = "managed display layers (VI)";

pub(super) struct SelfController {
    env: Arc<AmEnvironment>,
    pid: u64,
    launchable: (ReadableEvent, WritableEvent),
    fields: Mutex<Fields>,
}

#[derive(Default)]
struct Fields {
    launchable_handle: u32,
    /// Created by the first `GetAccumulatedSuspendedTickChangedEvent`.
    suspended_tick: Option<(ReadableEvent, WritableEvent)>,
    suspended_tick_handle: u32,
    fatal_sections: i32,
    auto_sleep_disabled: bool,
    idle_time_detection_extension: u32,
}

impl SelfController {
    pub(super) fn new(env: Arc<AmEnvironment>, pid: u64) -> Self {
        Self {
            env: env.clone(),
            pid,
            launchable: event_pair(&env.state.wake),
            fields: Mutex::default(),
        }
    }

    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut fields = self.fields.lock().unwrap();
        let flag = |c: &RequestContext<'_>| Ok::<_, ServiceFault>(wire::input::<1>(c, 0)?[0] != 0);
        let word = |c: &RequestContext<'_>| wire::input::<4>(c, 0);
        Ok(match c.command_id {
            // The reply succeeds and the runtime terminates the process, which
            // sleeps until it does.
            0 => {
                seams::require(&self.env.seams.application_exit, "application exit")?
                    .exit(self.pid)?;
                ServiceReply::default()
            }
            1 => {
                stub!("LockExit");
                ServiceReply::default()
            }
            2 => {
                stub!("UnlockExit");
                ServiceReply::default()
            }
            3 => {
                fields.fatal_sections = fields.fatal_sections.wrapping_add(1);
                ServiceReply::default()
            }
            4 => {
                if fields.fatal_sections == 0 {
                    return Ok(ServiceReply::error(result::UNBALANCED_FATAL_SECTION));
                }
                fields.fatal_sections = fields.fatal_sections.wrapping_sub(1);
                ServiceReply::default()
            }
            9 => {
                self.launchable.1.signal();
                let handle = cached_handle(c, &mut fields.launchable_handle, &self.launchable.0)?;
                stub!("GetLibraryAppletLaunchableEvent");
                copy_handle(handle)
            }
            10 => {
                let value = flag(c)?;
                stub!(
                    "SetScreenShotPermission",
                    "screenShotPermission" = log_bool(value)
                );
                ServiceReply::default()
            }
            11 => {
                self.env.state.set_operation_mode_notifications(flag(c)?);
                ServiceReply::default()
            }
            12 => {
                self.env.state.set_performance_mode_notifications(flag(c)?);
                ServiceReply::default()
            }
            13 => {
                // Notify, background and suspend flags. The notify flag decides
                // whether the application gets FocusStateChanged; the other two
                // are ignored, since jinnxd never suspends the application.
                let flags = wire::input::<3>(c, 0)?;
                self.env.state.set_focus_notifications(flags[0] != 0);
                stub!(
                    "SetFocusHandlingMode",
                    "ignoredBackground" = log_bool(flags[1] != 0),
                    "ignoredSuspend" = log_bool(flags[2] != 0),
                );
                ServiceReply::default()
            }
            14 => {
                let value = flag(c)?;
                stub!(
                    "SetRestartMessageEnabled",
                    "restartMessageEnabled" = log_bool(value)
                );
                ServiceReply::default()
            }
            16 => {
                let value = flag(c)?;
                stub!(
                    "SetOutOfFocusSuspendingEnabled",
                    "outOfFocusSuspendingEnabled" = log_bool(value)
                );
                ServiceReply::default()
            }
            19 => {
                let value = u32::from_le_bytes(word(c)?);
                stub!(
                    "SetScreenShotImageOrientation",
                    "screenShotImageOrientation" = value
                );
                ServiceReply::default()
            }
            40 => {
                let layers = seams::require(&self.env.seams.display_layers, DISPLAY_LAYERS)?;
                let layer = layers.create_layer(self.pid)?;
                layers.set_render_layer(layer)?;
                wire::data(layer.to_le_bytes())
            }
            // The system module fails when system buffer sharing is disabled.
            41 => ServiceReply::error(result::NOT_IMPLEMENTED),
            44 => {
                let layers = seams::require(&self.env.seams.display_layers, DISPLAY_LAYERS)?;
                let display = layers.create_layer(self.pid)?;
                let recording = layers.create_layer(self.pid)?;
                layers.set_render_layer(display)?;
                let mut data = display.to_le_bytes().to_vec();
                data.extend(recording.to_le_bytes());
                wire::data(data)
            }
            50 => {
                let value = flag(c)?;
                stub!(
                    "SetHandlesRequestToDisplay",
                    "handlesRequestToDisplay" = log_bool(value)
                );
                ServiceReply::default()
            }
            62 => {
                let value = u32::from_le_bytes(word(c)?);
                fields.idle_time_detection_extension = value;
                stub!(
                    "SetIdleTimeDetectionExtension",
                    "idleTimeDetectionExtension" = value
                );
                ServiceReply::default()
            }
            63 => {
                let value = fields.idle_time_detection_extension;
                stub!(
                    "GetIdleTimeDetectionExtension",
                    "_idleTimeDetectionExtension" = value
                );
                wire::data(value.to_le_bytes())
            }
            65 => {
                // Logged only: nothing tracks user activity.
                stub!("ReportUserIsActive");
                ServiceReply::default()
            }
            67 => {
                // An ambient light sensor is always reported.
                stub!("IsIlluminanceAvailable");
                wire::data([1])
            }
            68 => {
                fields.auto_sleep_disabled = flag(c)?;
                ServiceReply::default()
            }
            69 => wire::data([u8::from(fields.auto_sleep_disabled)]),
            71 => {
                // OverLimit, then 10000 lux of ambient light.
                let mut data = 1i32.to_le_bytes().to_vec();
                data.extend(10000f32.to_le_bytes());
                stub!("GetCurrentIlluminanceEx");
                wire::data(data)
            }
            80 => {
                let mode = i32::from_le_bytes(word(c)?);
                if mode > WIRELESS_PRIORITY_MODE_MAX {
                    return Ok(ServiceReply::error(result::INVALID_PARAMETERS));
                }
                stub!(
                    "SetWirelessPriorityMode",
                    "wirelessPriorityMode" = wireless_priority_name(mode)
                );
                ServiceReply::default()
            }
            // Suspension is not emulated; the accumulated tick stays 0.
            90 => wire::data(0u64.to_le_bytes()),
            91 => {
                if fields.suspended_tick_handle == 0 {
                    let event = event_pair(&self.env.state.wake);
                    event.1.signal();
                    let event = fields.suspended_tick.insert(event).0.clone();
                    cached_handle(c, &mut fields.suspended_tick_handle, &event)?;
                }
                copy_handle(fields.suspended_tick_handle)
            }
            100 => {
                flag(c)?;
                ServiceReply::default()
            }
            120 => {
                let option = i32::from_le_bytes(word(c)?);
                if option > ALBUM_REPORT_OPTION_MAX {
                    return Ok(ServiceReply::error(result::INVALID_PARAMETERS));
                }
                seams::require(&self.env.seams.capture, "screenshot capture")?.take_screenshot()?;
                ServiceReply::default()
            }
            130 => {
                let value = flag(c)?;
                stub!(
                    "SetRecordVolumeMuted",
                    "recordVolumeMuted" = log_bool(value)
                );
                ServiceReply::default()
            }
            // `GetGraphicsSupervisor` returns the application's gsv user
            // session as a raw TIPC session handle, also through a domain.
            // nn::am reads it as a copied handle.
            2000 => {
                let system = self
                    .env
                    .graphics
                    .as_ref()
                    .ok_or_else(|| super::unavailable("graphics supervisor"))?;
                wire::copy_handle(system.supervisor_handle(c)?)
            }
            // Switch 2 applications send a boolean with command 2400 and read
            // no output; its meaning is undocumented, and the flag is logged.
            2400 => {
                let value = flag(c)?;
                stub!("Unknown2400", "value" = log_bool(value));
                ServiceReply::default()
            }
            _ => unreachable!(),
        })
    }
}

/// The wireless priority mode for the log: its name when defined, else the number.
fn wireless_priority_name(mode: i32) -> String {
    match mode {
        0 => "Default".into(),
        1 => "OptimizedForWlan".into(),
        2 => "Unknown2".into(),
        other => other.to_string(),
    }
}

impl Service for SelfController {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif
            && (matches!(
                id,
                0..=4
                    | 9..=14
                    | 16
                    | 19
                    | 40
                    | 41
                    | 44
                    | 50
                    | 62
                    | 63
                    | 65
                    | 67..=69
                    | 71
                    | 80
                    | 90
                    | 91
                    | 100
                    | 120
                    | 130
                    | 2400
            ) || (id == 2000 && self.env.graphics.is_some())))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
