use super::{UserId, wire};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::ReadableEvent;
use std::sync::Arc;
use std::{collections::HashMap, sync::Mutex};
#[derive(Default)]
pub struct CloudSaveService {
    state: Mutex<Option<HashMap<UserId, bool>>>,
}
impl Service for CloudSaveService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0 | 13 | 14)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut state = self.state.lock().unwrap();
        if c.command_id == 0 {
            *state = Some(HashMap::new());
            crate::stub!(class "ServiceOlsc", "Initialize");
            return ServiceReply::default();
        }
        let enabled = if c.command_id == 14 {
            match wire::input::<8>(c, 0) {
                Ok(bytes) => u64::from_le_bytes(bytes) != 0,
                Err(e) => return crate::fault_reply(e),
            }
        } else {
            false
        };
        let offset = if c.command_id == 14 { 8 } else { 0 };
        let uid = match wire::input::<16>(c, offset) {
            Ok(bytes) => UserId::from_bytes(bytes),
            Err(e) => return crate::fault_reply(e),
        };
        let Some(settings) = state.as_mut() else {
            return ServiceReply::error(0xcab3);
        };
        if uid.is_null() {
            return ServiceReply::error(0xc8b3);
        }
        if c.command_id == 13 {
            let reply = wire::data([if settings.get(&uid) == Some(&true) {
                1
            } else {
                2
            }]);
            crate::stub!(class "ServiceOlsc", "GetSaveDataBackupSetting", "userId" = uid);
            reply
        } else {
            settings.insert(uid, enabled);
            crate::stub!(
                class "ServiceOlsc",
                "SetSaveDataBackupSettingEnabled",
                "userId" = uid,
                "saveDataBackupSettingEnabled" = crate::log_bool(enabled),
            );
            ServiceReply::default()
        }
    }
}
#[derive(Default)]
pub struct NotificationApplicationService;
impl Service for NotificationApplicationService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 520 | 1000)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        if c.command_id == 520 {
            return wire::data(0i32.to_le_bytes());
        }
        let result = (|| {
            let pid = wire::descriptor_pid(c)?;
            wire::input::<8>(c, 0)?;
            crate::stub!(class "ServiceNotification", "Intialize", "pid" = pid);
            Ok(ServiceReply::default())
        })();
        result.unwrap_or_else(crate::fault_reply)
    }
}
#[derive(Default)]
pub struct NotificationSystemService;
impl Service for NotificationSystemService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 1000 | 1040)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let (event, _) = match crate::receiving_event_pair(c.host) {
            Ok(pair) => pair,
            Err(fault) => return crate::fault_reply(fault),
        };
        wire::object(Arc::new(NotificationEventAccessor {
            event,
            handle: Mutex::new(0),
        }))
    }
}
#[derive(Default)]
pub struct TelemetryService;
impl Service for TelemetryService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 1).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}

impl TelemetryService {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if c.command_id == 0 {
            wire::input::<8>(c, 0)?;
            let pid = wire::descriptor_pid(c)?;
            crate::stub!(class "ServiceMnpp", "Initialize", "pid" = pid);
            return Ok(ServiceReply::default());
        }
        let range = wire::send_alias(c, 0)?;
        let user = UserId::from_bytes(wire::input(c, 0)?);
        if user.is_null() {
            return Ok(ServiceReply::error(0xc8ef));
        }
        if range.size > 64 {
            crate::stub!(class "ServiceMnpp", "SendRawTelemetryData", "userId" = user);
            return Ok(ServiceReply::error(0xcaef));
        }
        // Probe one byte at a time so bytes after the NUL need not be mapped.
        let mut title_id = Vec::new();
        for offset in 0..range.size {
            let mut byte = [0];
            c.host
                .read(range.address.wrapping_add(offset), &mut byte)
                .map_err(ServiceFault::Host)?;
            if byte[0] == 0 {
                break;
            }
            title_id.push(byte[0]);
        }
        crate::stub!(
            class "ServiceMnpp",
            "SendRawTelemetryData",
            "userId" = user,
            "titleId" = crate::text::ascii(&title_id),
        );
        Ok(ServiceReply::default())
    }
}
struct NotificationEventAccessor {
    event: ReadableEvent,
    handle: Mutex<u32>,
}
impl Service for NotificationEventAccessor {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let result = (|| {
            let mut handle = self.handle.lock().unwrap();
            if *handle == 0 {
                *handle = crate::receiving_host(c.host)?
                    .export_readable_event(&self.event)
                    .map_err(|_| wire::native("service handle table is full"))?;
            }
            Ok(ServiceReply {
                copy_handles: vec![*handle],
                ..ServiceReply::default()
            })
        })();
        result.unwrap_or_else(crate::fault_reply)
    }
}
