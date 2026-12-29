//! Stubbed final-output recorder with receiving-process event ownership.
use super::{event::AudioEvent, wire};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::service_host::HostedServer;
use std::sync::{Arc, Mutex, Weak};
pub struct RecorderManager;
struct Recorder {
    host: Weak<HostedServer>,
    process: Mutex<Option<u32>>,
    event: Arc<AudioEvent>,
}
impl Service for RecorderManager {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0)
            .then(|| super::contracts::spec(16, false, 1, 1, &[]))
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let result = (|| {
            let rate = u32::from_le_bytes(wire::input(c, 0)?);
            let process = c
                .message
                .copy_handles()
                .next()
                .ok_or_else(|| wire::native("recorder process handle missing"))?;
            let host = crate::receiving_host(c.host)?;
            let event = AudioEvent::new(&host.scheduler_wake());
            event.attach(host)?;
            Ok(ServiceReply {
                data: [rate, 2, 0, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect(),
                objects: vec![Some(Arc::new(Recorder {
                    host: host.downgrade(),
                    process: Mutex::new(Some(process)),
                    event,
                }))],
                ..ServiceReply::default()
            })
        })();
        result.unwrap_or_else(crate::fault_reply)
    }
}
impl Service for Recorder {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol == Protocol::Cmif {
            super::contracts::recorder(id)
        } else {
            None
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        log_recorder_stub(c);
        match c.command_id {
            0 => wire::data([0; 4]),
            1 | 2 | 3 | 8 | 11 => ServiceReply::default(),
            4 => ServiceReply {
                copy_handles: vec![self.event.handle().unwrap_or(0)],
                ..ServiceReply::default()
            },
            5 | 9 => wire::data([0; 16]),
            6 | 10 => wire::data([0]),
            7 => wire::data([0; 8]),
            _ => unreachable!(),
        }
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.event.close();
        if let Some(process) = self.process.lock().unwrap().take()
            && let Some(host) = self.host.upgrade()
        {
            drop(host.close_handle(process));
        }
        Ok(())
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.close()
    }
}
/// Ordinary and automatic-buffer recorder commands share these stub logs.
fn log_recorder_stub(c: &RequestContext<'_>) {
    let pointer = || u64::from_le_bytes(crate::data_at(c.data, 0));
    match c.command_id {
        0 => crate::stub!(class "ServiceAudio", "GetFinalOutputRecorderState"),
        1 => crate::stub!(class "ServiceAudio", "Start"),
        2 => crate::stub!(class "ServiceAudio", "Stop"),
        3 | 8 => crate::stub!(
            class "ServiceAudio",
            "AppendFinalOutputRecorderBuffer",
            "bufferClientPtr" = pointer(),
        ),
        4 => crate::stub!(class "ServiceAudio", "RegisterBufferEvent"),
        5 | 9 => crate::stub!(class "ServiceAudio", "GetReleasedFinalOutputRecorderBuffers"),
        6 => crate::stub!(
            class "ServiceAudio",
            "ContainsFinalOutputRecorderBuffer",
            "bufferPointer" = pointer(),
        ),
        7 => crate::stub!(
            class "ServiceAudio",
            "GetFinalOutputRecorderBufferEndTime",
            "bufferPointer" = pointer(),
        ),
        10 => crate::stub!(class "ServiceAudio", "FlushFinalOutputRecorderBuffers"),
        11 => crate::stub!(
            class "ServiceAudio",
            "AttachWorkBuffer",
            "parameter" = "FinalOutputRecorderParameterInternal",
        ),
        _ => {}
    }
}
impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
