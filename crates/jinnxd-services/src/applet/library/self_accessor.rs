//! `ILibraryAppletSelfAccessor` for a program running as a library applet.
//! Only the standalone Mii editor is supported.
use super::super::stub;
use super::{
    super::{
        result,
        storage::{StorageData, StorageService},
    },
    AppletId,
};
use crate::application::wire;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

const MII_EDIT_PROGRAM: u64 = 0x0100000000001009;
const QLAUNCH_PROGRAM: u64 = 0x0100000000001000;
/// Library applet mode 0: all foreground.
const ALL_FOREGROUND: u32 = 0;

pub struct LibraryAppletSelfAccessor {
    applet: AppletId,
    mode: u32,
    /// One queue for both directions: `PushOutData` appends to the input
    /// `PopInData` pops from.
    data: Mutex<VecDeque<StorageData>>,
}
impl LibraryAppletSelfAccessor {
    /// `program_id` belongs to the process that opened the library applet proxy.
    pub fn new(program_id: u64) -> Result<Self, ServiceFault> {
        if program_id != MII_EDIT_PROGRAM {
            return Err(wire::native(format!(
                "program {program_id:#018x} has no library applet self accessor"
            )));
        }
        let mut input = vec![0; 0x100];
        // The Mii editor's input starts with the fixed value 3.
        input[0] = 3;
        Ok(Self {
            applet: AppletId::MII_EDIT,
            mode: ALL_FOREGROUND,
            data: Mutex::new(VecDeque::from([Arc::new(Mutex::new(input))])),
        })
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 => {
                let data = self
                    .data
                    .lock()
                    .unwrap()
                    .pop_front()
                    .ok_or_else(|| wire::native("library applet input queue is empty"))?;
                if data.lock().unwrap().is_empty() {
                    return Ok(ServiceReply::error(result::NOT_AVAILABLE));
                }
                wire::object(Arc::new(StorageService::shared(data, false)))
            }
            1 => {
                let Some(storage) = wire::input_object::<StorageService>(c, 0)
                    .filter(|storage| !storage.data().lock().unwrap().is_empty())
                else {
                    return Ok(ServiceReply::error(result::NULL_OBJECT));
                };
                self.data.lock().unwrap().push_back(storage.data().clone());
                ServiceReply::default()
            }
            10 => {
                stub!(class "Service", "ExitProcessAndReturn");
                ServiceReply::default()
            }
            11 => {
                let mut info = [0; 8];
                info[..4].copy_from_slice(&self.applet.0.to_le_bytes());
                info[4..].copy_from_slice(&self.mode.to_le_bytes());
                wire::data(info)
            }
            14 => {
                let mut info = [0; 16];
                info[..4].copy_from_slice(&AppletId::QLAUNCH.0.to_le_bytes());
                info[8..].copy_from_slice(&QLAUNCH_PROGRAM.to_le_bytes());
                wire::data(info)
            }
            _ => unreachable!("command table admits only self-accessor commands"),
        })
    }
}
impl Service for LibraryAppletSelfAccessor {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 1 | 10 | 11 | 14))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
