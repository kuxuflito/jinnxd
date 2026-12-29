use super::*;
use crate::application::wire;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};

pub(super) struct HidSystem(pub Arc<HidState>);
impl Service for HidSystem {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 303 | 306 | 307 | 314)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let run = || -> Result<Vec<u8>, ServiceFault> {
            match c.command_id {
                303 => {
                    let policy = wire::input_u64(c, 0)?;
                    crate::stub!(
                        class "ServiceHid",
                        "ApplyNpadSystemCommonPolicy",
                        "commonPolicy" = policy
                    );
                    Ok(Vec::new())
                }
                307 => Ok(
                    (self.0.state.lock().unwrap().supported_styles as i32 as i64 as u64)
                        .to_le_bytes()
                        .to_vec(),
                ),
                306 | 314 => {
                    let offset = if c.command_id == 306 { 4 } else { 0 };
                    let id = wire::input(c, offset).map(u32::from_le_bytes)?;
                    let player = match id {
                        0..=7 => id,
                        32 => 8,
                        16 => 9,
                        _ => return Err(wire::native("invalid footer player")),
                    };
                    let mut footer = [0];
                    self.0
                        .shared_memory
                        .pages()
                        .read(0x9a00 + u64::from(player) * 0x5000 + 0x41ac, &mut footer)
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    Ok(if c.command_id == 306 {
                        vec![footer[0], 0]
                    } else {
                        footer.to_vec()
                    })
                }
                _ => unreachable!(),
            }
        };
        match run() {
            Ok(bytes) => wire::data(bytes),
            Err(fault) => crate::fault_reply(fault),
        }
    }
}
pub(super) struct HidBus;
impl Service for HidBus {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 1).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let input = match wire::input::<24>(c, 0) {
            Ok(input) => input,
            Err(fault) => return crate::fault_reply(fault),
        };
        let field = |offset: usize| i64::from_le_bytes(crate::data_at(&input, offset));
        let npad_id = u32::from_le_bytes(crate::data_at(&input, 0));
        crate::stub!(
            class "ServiceHid",
            "GetBusHandle",
            "npadIdType" = npad_id_name(npad_id),
            "busType" = match field(8) {
                0 => "LeftJoyRail".to_owned(),
                1 => "RightJoyRail".to_owned(),
                2 => "InternalBus".to_owned(),
                other => other.to_string(),
            },
            "appletResourceUserId" = field(16)
        );
        // No bus device is attached: bool, seven padding bytes and a zero bus handle.
        wire::data([0; 16])
    }
}
pub(super) struct Infrared {
    pub memory: Arc<SharedMemory>,
    pub handle: Mutex<u32>,
}
impl Service for Infrared {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && ir_input(id).is_some()).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let run = (|| -> Result<(), ServiceFault> {
            let size = ir_input(c.command_id).unwrap();
            if c.data.len() < size {
                return Err(wire::native("short IR command input"));
            }
            match c.command_id {
                304 => {
                    let mut handle = self.handle.lock().unwrap();
                    if *handle == 0 {
                        *handle = crate::receiving_host(c.host)?
                            .export_shared_memory(self.memory.clone())
                            .map_err(|_| wire::native("handle allocation failed"))?;
                    }
                    reply.copy_handles.push(*handle);
                }
                309 => {
                    let size = c
                        .message
                        .buffers(jinnxd_ipc::BufferKind::Receive)
                        .next()
                        .ok_or_else(|| wire::native("IR receive buffer missing"))?
                        .size;
                    if size == 0 {
                        reply.result = (207 << 9) | 205;
                        return Ok(());
                    }
                    reply.data.extend_from_slice(&[0; 16]);
                }
                311 => {
                    let id = wire::input(c, 0).map(u32::from_le_bytes)?;
                    if id as i32 > 7 && id != 16 && id != 32 {
                        reply.result = (709 << 9) | 205;
                        return Ok(());
                    }
                    let player = match id {
                        0..=7 => id,
                        32 => 8,
                        16 => 9,
                        _ => return Err(wire::native("invalid IR player")),
                    };
                    reply.data.extend_from_slice(&player.to_le_bytes());
                }
                // Camera validation has no effect here; the processor and
                // configuration methods are stubs.
                _ => {}
            }
            log_ir_stub(c);
            Ok(())
        })();
        if let Err(fault) = run {
            reply.fault = Some(fault);
        }
        reply
    }
}
fn ir_input(id: u32) -> Option<usize> {
    Some(match id {
        302 | 303 => 8,
        304 => 0,
        305 | 309 | 318 => 12,
        306 => 44,
        307 => 52,
        308 => 36,
        310 => 20,
        311 => 4,
        314 | 319 => 16,
        _ => return None,
    })
}
/// Logs IR sensor stubs with sequential request arguments: camera handle,
/// then the applet resource user ID.
/// Arguments are read infallibly, so logging never changes the result.
fn log_ir_stub(c: &RequestContext<'_>) {
    let u64_at = |offset: usize| u64::from_le_bytes(crate::data_at(c.data, offset));
    let i64_at = |offset: usize| i64::from_le_bytes(crate::data_at(c.data, offset));
    let u32_at = |offset: usize| u32::from_le_bytes(crate::data_at(c.data, offset));
    let i32_at = |offset: usize| i32::from_le_bytes(crate::data_at(c.data, offset));
    let i16_at = |offset: usize| i16::from_le_bytes(crate::data_at(c.data, offset));
    let byte_at = |offset: usize| crate::data_at::<1>(c.data, offset)[0];
    let id = c.command_id;
    match id {
        302 | 303 => crate::stub!(
            class "ServiceIrs",
            if id == 302 { "ActivateIrsensor" } else { "DeactivateIrsensor" },
            "appletResourceUserId" = u64_at(0)
        ),
        305 | 309 => crate::stub!(
            class "ServiceIrs",
            if id == 305 { "StopImageProcessor" } else { "GetImageTransferProcessorState" },
            "appletResourceUserId" = u64_at(4),
            "PlayerNumber" = byte_at(0),
            "DeviceType" = byte_at(1)
        ),
        306..=308 => crate::stub!(
            class "ServiceIrs",
            match id {
                306 => "RunMomentProcessor",
                307 => "RunClusteringProcessor",
                _ => "RunImageTransferProcessor",
            },
            "appletResourceUserId" = u64_at(4),
            "PlayerNumber" = byte_at(0),
            "DeviceType" = byte_at(1),
            "ExposureTime" = i64_at(12)
        ),
        310 => crate::stub!(
            class "ServiceIrs",
            "RunTeraPluginProcessor",
            "appletResourceUserId" = u64_at(4),
            "PlayerNumber" = byte_at(0),
            "DeviceType" = byte_at(1),
            "RequiredMcuVersion" = u32_at(12)
        ),
        314 => crate::stub!(
            class "ServiceIrs",
            "CheckFirmwareVersion",
            "appletResourceUserId" = i64_at(8),
            "irCameraHandle" = i32_at(0),
            "packedMcuVersionMajor" = i16_at(4),
            "packedMcuVersionMinor" = i16_at(6)
        ),
        318 => crate::stub!(
            class "ServiceIrs",
            "StopImageProcessorAsync",
            "appletResourceUserId" = i64_at(4),
            "irCameraHandle" = i32_at(0)
        ),
        319 => crate::stub!(
            class "ServiceIrs",
            "ActivateIrsensorWithFunctionLevel",
            "appletResourceUserId" = i64_at(0),
            "packedFunctionLevel" = i64_at(8)
        ),
        _ => {}
    }
}
