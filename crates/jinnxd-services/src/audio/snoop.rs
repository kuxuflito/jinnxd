//! Firmware-selected audio snoop stubs.
use super::wire;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::Mutex;
pub struct AudioSnoopManager {
    firmware_major: u32,
    parameter: Mutex<Option<[u8; 256]>>,
}
impl AudioSnoopManager {
    pub fn new(firmware_major: u32) -> Self {
        Self {
            firmware_major,
            parameter: Mutex::new(None),
        }
    }
}
impl Service for AudioSnoopManager {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        let supported = if self.firmware_major < 17 {
            matches!(id, 0 | 1 | 6)
        } else if self.firmware_major < 20 {
            id == 0
        } else {
            id <= 3
        };
        supported.then(|| {
            super::contracts::spec(
                0,
                false,
                0,
                0,
                &if self.firmware_major >= 20 && matches!(id, 1..=3) {
                    vec![super::contracts::Buffer {
                        input: id == 2,
                        auto: false,
                    }]
                } else {
                    vec![]
                },
            )
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let result = (|| -> Result<ServiceReply, ServiceFault> {
            if self.firmware_major < 17 {
                return Ok(if c.command_id == 6 {
                    wire::data([0; 4])
                } else {
                    ServiceReply::default()
                });
            }
            match c.command_id {
                0 => Ok(wire::data([0; 4])),
                1 => {
                    let range = wire::buffer(c, 0);
                    let zeros = [0; 4096];
                    let mut offset = 0;
                    while offset < range.size {
                        let count = (range.size - offset).min(4096) as usize;
                        c.host
                            .write(range.address.wrapping_add(offset), &zeros[..count])
                            .map_err(ServiceFault::Host)?;
                        offset += count as u64;
                    }
                    Ok(ServiceReply::default())
                }
                2 => {
                    let mut parameter = self.parameter.lock().unwrap();
                    *parameter = None;
                    *parameter = Some([0; 256]);
                    let range = wire::buffer(c, 0);
                    if range.size > 256 {
                        return Err(wire::native("DSP statistics parameter exceeds 256 bytes"));
                    }
                    c.host
                        .read(
                            range.address,
                            &mut parameter.as_mut().unwrap()[..range.size as usize],
                        )
                        .map_err(ServiceFault::Host)?;
                    Ok(ServiceReply::default())
                }
                3 => {
                    let parameter = self.parameter.lock().unwrap();
                    let parameter = parameter
                        .as_ref()
                        .ok_or_else(|| wire::native("DSP statistics parameter is null"))?;
                    let range = wire::buffer(c, 0);
                    if range.size < 256 {
                        return Err(wire::native("DSP statistics output is too short"));
                    }
                    c.host
                        .write(range.address, parameter)
                        .map_err(ServiceFault::Host)?;
                    Ok(ServiceReply::default())
                }
                _ => unreachable!(),
            }
        })();
        result.unwrap_or_else(crate::fault_reply)
    }
}
