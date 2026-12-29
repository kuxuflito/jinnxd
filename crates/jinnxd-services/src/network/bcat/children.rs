use super::*;
use jinnxd_filesystem::{File, OpenMode};
use jinnxd_ipc::{BufferArgument, BufferTransport};
use storage::Parent;

struct OpenFile {
    file: Arc<dyn File>,
    _mount: Arc<Mounted>,
    digest: [u8; 16],
}
struct FileOwner {
    parent: Arc<Parent>,
    open: Option<OpenFile>,
}
pub(super) struct FileService {
    owner: Mutex<Option<FileOwner>>,
}
impl FileService {
    pub fn new(parent: Arc<Parent>) -> Self {
        Self {
            owner: Mutex::new(Some(FileOwner { parent, open: None })),
        }
    }
    fn invoke(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Error> {
        if c.command_id == 1 {
            let mut bytes_read = 0i64;
            let result = with_output(c, |region| {
                let owner = self.owner.lock().unwrap();
                let owner = owner
                    .as_ref()
                    .ok_or_else(|| native("BCAT file service is disposed"))?;
                let open = owner.open.as_ref().ok_or_else(|| error(7))?;
                let offset = i64::from_le_bytes(c.data[..8].try_into().unwrap());
                if region.size() == 0 {
                    return Ok(ServiceReply::default());
                }
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(region.size())
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                bytes.resize(region.size(), 0);
                region.read(0, &mut bytes)?;
                let result = open.file.read(offset, &mut bytes);
                // Buffered reads can mutate a prefix before returning or throwing a failure.
                region.write(0, &bytes)?;
                bytes_read = result? as i64;
                Ok(ServiceReply::default())
            });
            // Read initializes the byte count even when storage is not open.
            let mut reply = match result {
                Ok(reply) => reply,
                Err(Error::Filesystem(FsError::Horizon(code))) => ServiceReply::error(code),
                Err(error) => return Err(error),
            };
            reply.data = bytes_read.to_le_bytes().to_vec();
            return Ok(reply);
        }
        let mut owner = self.owner.lock().unwrap();
        let owner = owner
            .as_mut()
            .ok_or_else(|| native("BCAT file service is disposed"))?;
        let names = if c.command_id == 0 {
            Some((
                metadata::name(&c.data[..32], true)?,
                metadata::name(&c.data[32..64], false)?,
            ))
        } else {
            None
        };
        if let Some((directory, name)) = names {
            if owner.open.is_some() {
                return Err(error(6));
            }
            let entries = metadata::read(
                &owner.parent.owner,
                owner.parent.application,
                Some(directory),
                true,
            )?;
            let entry = entries
                .iter()
                .find(|entry| {
                    metadata::terminated(&entry[..32]).eq_ignore_ascii_case(name.as_bytes())
                })
                .ok_or_else(|| error(2))?;
            let mount = owner.parent.owner.mount(owner.parent.application)?;
            let file = mount.filesystem.open_file(
                &format!("/directories/{directory}/files/{name}"),
                OpenMode::READ,
            )?;
            owner.open = Some(OpenFile {
                file,
                _mount: mount,
                digest: entry[48..64].try_into().unwrap(),
            });
            return Ok(ServiceReply::default());
        }
        let open = owner.open.as_ref().ok_or_else(|| error(7))?;
        Ok(ServiceReply {
            data: if c.command_id == 2 {
                (open.file.size()? as i64).to_le_bytes().to_vec()
            } else {
                open.digest.to_vec()
            },
            ..ServiceReply::default()
        })
    }
}
impl Service for FileService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p != Protocol::Cmif {
            return None;
        }
        Some(match id {
            0 => CommandSpec {
                input_size: Some(64),
                ..CommandSpec::default()
            },
            1 => CommandSpec {
                input_size: Some(8),
                buffers: vec![BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias { mode: 0 },
                }],
                ..CommandSpec::default()
            },
            2 | 3 => CommandSpec {
                input_size: Some(0),
                ..CommandSpec::default()
            },
            _ => return None,
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        publish(self.invoke(c))
    }
    fn close(&self) -> Result<(), ServiceFault> {
        if let Some(owner) = self.owner.lock().unwrap().take() {
            drop(owner.open);
            owner.parent.release_child(0);
        }
        Ok(())
    }
}
impl Drop for FileService {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
struct DirectoryOwner {
    parent: Arc<Parent>,
    open: Option<(String, usize)>,
}
pub(super) struct DirectoryService {
    owner: Mutex<Option<DirectoryOwner>>,
}
impl DirectoryService {
    pub fn new(parent: Arc<Parent>) -> Self {
        Self {
            owner: Mutex::new(Some(DirectoryOwner { parent, open: None })),
        }
    }
    fn invoke(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Error> {
        if c.command_id == 1 {
            return with_output(c, |region| {
                let owner = self.owner.lock().unwrap();
                let owner = owner
                    .as_ref()
                    .ok_or_else(|| native("BCAT directory service is disposed"))?;
                let (name, _) = owner.open.as_ref().ok_or_else(|| error(7))?;
                let entries = metadata::read(
                    &owner.parent.owner,
                    owner.parent.application,
                    Some(name),
                    true,
                )?;
                let count = entries.len().min(region.size() / 56);
                for (index, entry) in entries.iter().take(count).enumerate() {
                    let mut bytes = [0; 56];
                    bytes[..32].copy_from_slice(&entry[..32]);
                    bytes[32..40].copy_from_slice(&entry[40..48]);
                    bytes[40..].copy_from_slice(&entry[48..64]);
                    region.write(index * 56, &bytes)?;
                }
                Ok(ServiceReply {
                    data: (count as i32).to_le_bytes().to_vec(),
                    ..ServiceReply::default()
                })
            });
        }
        let mut owner = self.owner.lock().unwrap();
        let owner = owner
            .as_mut()
            .ok_or_else(|| native("BCAT directory service is disposed"))?;
        let name = if c.command_id == 0 {
            Some(metadata::name(&c.data[..32], true)?)
        } else {
            None
        };
        if let Some(name) = name {
            if owner.open.is_some() {
                return Err(error(6));
            }
            let count = metadata::read(
                &owner.parent.owner,
                owner.parent.application,
                Some(name),
                false,
            )?
            .len();
            owner.open = Some((name.to_owned(), count));
            return Ok(ServiceReply::default());
        }
        let (_, count) = owner.open.as_ref().ok_or_else(|| error(7))?;
        Ok(ServiceReply {
            data: (*count as i32).to_le_bytes().to_vec(),
            ..ServiceReply::default()
        })
    }
}
impl Service for DirectoryService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p != Protocol::Cmif {
            return None;
        }
        Some(match id {
            0 => CommandSpec {
                input_size: Some(32),
                ..CommandSpec::default()
            },
            1 => CommandSpec {
                input_size: Some(0),
                buffers: vec![BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias { mode: 0 },
                }],
                ..CommandSpec::default()
            },
            2 => CommandSpec {
                input_size: Some(0),
                ..CommandSpec::default()
            },
            _ => return None,
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        publish(self.invoke(c))
    }
    fn close(&self) -> Result<(), ServiceFault> {
        if let Some(owner) = self.owner.lock().unwrap().take() {
            owner.parent.release_child(1);
        }
        Ok(())
    }
}
impl Drop for DirectoryService {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
#[path = "children_tests.rs"]
mod tests;
