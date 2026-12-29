//! `IStorage` and `IStorageAccessor`: byte buffers exchanged with applets.
//!
//! Pushing a storage into an applet queue shares its buffer: guest writes
//! through a retained accessor remain visible until the applet reads the data.
use super::result;
use crate::application::wire;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::{Arc, Mutex};

pub type StorageData = Arc<Mutex<Vec<u8>>>;

pub struct StorageService {
    data: StorageData,
    read_only: bool,
}
impl StorageService {
    pub fn new(data: Vec<u8>, read_only: bool) -> Self {
        Self::shared(Arc::new(Mutex::new(data)), read_only)
    }
    pub fn shared(data: StorageData, read_only: bool) -> Self {
        Self { data, read_only }
    }
    pub fn data(&self) -> &StorageData {
        &self.data
    }
    pub fn read_only(&self) -> bool {
        self.read_only
    }
}
impl Service for StorageService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        wire::object(Arc::new(StorageAccessor {
            data: self.data.clone(),
            read_only: self.read_only,
        }))
    }
}

struct StorageAccessor {
    data: StorageData,
    read_only: bool,
}
impl StorageAccessor {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 => wire::data((self.data.lock().unwrap().len() as i64).to_le_bytes()),
            10 => {
                if self.read_only {
                    return Ok(ServiceReply::error(result::OBJECT_INVALID));
                }
                let position = wire::input_u64(c, 0)?;
                let length = self.data.lock().unwrap().len() as u64;
                if position > length {
                    return Ok(ServiceReply::error(result::OUT_OF_BOUNDS));
                }
                let buffer = c.input_buffer(0);
                let size = buffer.size.min(length - position) as usize;
                if size > 0 {
                    let mut bytes = vec![0; size];
                    c.host
                        .read(buffer.address, &mut bytes)
                        .map_err(ServiceFault::Host)?;
                    let position = position as usize;
                    self.data.lock().unwrap()[position..position + size].copy_from_slice(&bytes);
                }
                ServiceReply::default()
            }
            11 => {
                let position = wire::input_u64(c, 0)?;
                let bytes = {
                    let data = self.data.lock().unwrap();
                    if position > data.len() as u64 {
                        return Ok(ServiceReply::error(result::OUT_OF_BOUNDS));
                    }
                    let size = c.output_buffer(0).size.min(data.len() as u64 - position);
                    let position = position as usize;
                    data[position..position + size as usize].to_vec()
                };
                c.host
                    .write(c.output_buffer(0).address, &bytes)
                    .map_err(ServiceFault::Host)?;
                ServiceReply::default()
            }
            _ => unreachable!("command table admits only 0, 10 and 11"),
        })
    }
}
impl Service for StorageAccessor {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 10 | 11)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}

/// The preselected-user launch parameter (0x88 bytes): magic, account-selected
/// flag and user ID.
pub fn launch_params(user: crate::application::UserId) -> Vec<u8> {
    let mut data = vec![0; 0x88];
    data[..4].copy_from_slice(&0xc79497cau32.to_le_bytes());
    // The account-selected flag is one byte followed by padding, written as a
    // u32 1.
    data[4..8].copy_from_slice(&1u32.to_le_bytes());
    data[8..24].copy_from_slice(&user.to_bytes());
    data
}

#[cfg(test)]
mod tests {
    use crate::application::UserId;

    #[test]
    fn launch_params_hold_magic_selection_flag_and_user() {
        let data = super::launch_params(UserId([0x1122, 0x3344]));
        assert_eq!(data.len(), 0x88);
        assert_eq!(&data[..8], &[0xca, 0x97, 0x94, 0xc7, 1, 0, 0, 0]);
        assert_eq!(&data[8..24], &UserId([0x1122, 0x3344]).to_bytes());
        assert!(data[24..].iter().all(|byte| *byte == 0));
    }
}
