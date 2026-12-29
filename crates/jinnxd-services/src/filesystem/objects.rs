use super::wire::*;
use jinnxd_filesystem::{
    Directory, DirectoryMode, EntryType, File, FileSystem, FsError, OpenMode, ReadBuffer,
};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::{Arc, Mutex};

// Sf paths are normalized before reaching raw archive owners. Returned
// filesystem validation errors remain distinct from guest-memory faults.
macro_rules! sf_path {
    ($owner:expr, $path:expr, $id:expr) => {{
        let path = $path;
        match $owner.normalize_path(&path) {
            Ok(path) => path,
            Err(error) => {
                let mut reply = fs_error(error);
                reply.data = empty_filesystem_data($id);
                return Ok(reply);
            }
        }
    }};
}
pub(super) fn normalize_sf_path(bytes: &[u8]) -> jinnxd_filesystem::Result<String> {
    let path = std::str::from_utf8(bytes).map_err(|_| FsError::fs(6005))?;
    if !path.starts_with('/') {
        return Err(FsError::INVALID_PATH);
    }
    if path.bytes().any(|byte| b"\\:*?<>|".contains(&byte)) {
        return Err(FsError::fs(6004));
    }
    jinnxd_filesystem::normalize(path)
}
fn empty_filesystem_data(id: u32) -> Vec<u8> {
    match id {
        7 => vec![0; 4],
        11 | 12 => vec![0; 8],
        14 => [0i64, 0, 0, 1]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect(),
        16 => vec![0; 192],
        _ => Vec::new(),
    }
}

pub struct FileSystemService {
    filesystem: Mutex<Option<Arc<dyn FileSystem>>>,
    save_paths: bool,
}
impl FileSystemService {
    pub fn new(filesystem: Arc<dyn FileSystem>) -> Self {
        Self {
            filesystem: Mutex::new(Some(filesystem)),
            save_paths: false,
        }
    }
    pub fn new_save(filesystem: Arc<dyn FileSystem>) -> Self {
        let mut service = Self::new(filesystem);
        service.save_paths = true;
        service
    }
    fn normalize_path(&self, bytes: &[u8]) -> jinnxd_filesystem::Result<String> {
        if !self.save_paths {
            return normalize_sf_path(bytes);
        }
        // Save mounts allow backslash and invalid characters in the Sf adapter.
        // Their concrete local backend applies its own path policy.
        let path = std::str::from_utf8(bytes).map_err(|_| FsError::fs(6005))?;
        if !path.starts_with('/') {
            return Err(FsError::INVALID_PATH);
        }
        let mut path = path.as_bytes().to_vec();
        let mut i = 1;
        while i + 1 < path.len() {
            if b"/\\".contains(&path[i - 1])
                && path[i..i + 2] == *b".."
                && (i + 2 == path.len() || b"/\\".contains(&path[i + 2]))
            {
                path[i - 1] = b'/';
                if i + 2 < path.len() {
                    path[i + 2] = b'/';
                }
                i += 2;
            }
            i += 1;
        }
        let path = std::str::from_utf8(&path).unwrap();
        let mut parts = Vec::new();
        for part in path.split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    if parts.pop().is_none() {
                        return Err(FsError::fs(6006));
                    }
                }
                _ => parts.push(part),
            }
        }
        Ok(format!("/{}", parts.join("/")))
    }
    pub fn filesystem(&self) -> Result<Arc<dyn FileSystem>, ServiceFault> {
        self.filesystem
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| native("closed filesystem object"))
    }
    fn handle(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mode = if matches!(context.command_id, 8 | 9) {
            Some(u32_at(context, 0)?)
        } else {
            None
        };
        let raw_path = if matches!(context.command_id, 0..=9 | 11..=14) {
            Some(path(context, 0)?)
        } else {
            None
        };
        let new_path = if matches!(context.command_id, 5 | 6) {
            Some(path(context, 1)?)
        } else {
            None
        };
        let create_size = if context.command_id == 0 {
            u32_at(context, 0)?;
            Some(u64_at(context, 8)? as i64)
        } else {
            None
        };
        let filesystem = self.filesystem()?;
        let result = match context.command_id {
            0 => {
                let name = raw_path.as_deref().unwrap();
                let size = create_size.unwrap();
                if size < 0 {
                    return Ok(fs_error(FsError::fs(6062)));
                }
                let name = sf_path!(self, name, context.command_id);
                filesystem.create_file(&name, size)
            }
            1 => filesystem.delete_file(&sf_path!(
                self,
                raw_path.as_deref().unwrap(),
                context.command_id
            )),
            2 => {
                let name = sf_path!(self, raw_path.as_deref().unwrap(), context.command_id);
                if name == "/" {
                    Err(FsError::fs(2))
                } else {
                    filesystem.create_directory(&name)
                }
            }
            3 | 4 => {
                let name = sf_path!(self, raw_path.as_deref().unwrap(), context.command_id);
                if name == "/" {
                    Err(FsError::fs(6031))
                } else {
                    filesystem.delete_directory(&name, context.command_id == 4)
                }
            }
            5 | 6 => {
                let old = raw_path.as_deref().unwrap();
                let new = new_path.as_deref().unwrap();
                let old = sf_path!(self, old, context.command_id);
                let new = sf_path!(self, new, context.command_id);
                let descendant = |parent: &str, child: &str| {
                    parent != child
                        && (parent == "/"
                            || child
                                .strip_prefix(parent)
                                .is_some_and(|rest| rest.starts_with('/')))
                };
                if context.command_id == 6 && (descendant(&old, &new) || descendant(&new, &old)) {
                    Err(FsError::fs(6032))
                } else {
                    filesystem.rename(&old, &new, context.command_id == 6)
                }
            }
            7 => {
                return Ok(data_result(
                    filesystem
                        .entry_type(&sf_path!(
                            self,
                            raw_path.as_deref().unwrap(),
                            context.command_id
                        ))
                        .map(|kind| {
                            match kind {
                                EntryType::Directory => 0u32,
                                EntryType::File => 1,
                            }
                            .to_le_bytes()
                            .to_vec()
                        }),
                    vec![0; 4],
                ));
            }
            8 => {
                let mode = mode.unwrap();
                let name = sf_path!(self, raw_path.as_deref().unwrap(), context.command_id);
                return Ok(
                    match retry_integrity(|| filesystem.open_file(&name, OpenMode(mode))) {
                        Ok(file) => ServiceReply {
                            objects: vec![Some(Arc::new(FileService::new(file, filesystem)))],
                            ..ServiceReply::default()
                        },
                        Err(error) => fs_error(error),
                    },
                );
            }
            9 => {
                let mode = mode.unwrap();
                let name = sf_path!(self, raw_path.as_deref().unwrap(), context.command_id);
                return Ok(
                    match retry_integrity(|| filesystem.open_directory(&name, DirectoryMode(mode)))
                    {
                        Ok(mut directory) => {
                            directory.retain(filesystem);
                            ServiceReply {
                                objects: vec![Some(Arc::new(DirectoryService::new(directory)))],
                                ..ServiceReply::default()
                            }
                        }
                        Err(error) => fs_error(error),
                    },
                );
            }
            10 => {
                let result = filesystem.commit();
                // Path already in use (2002-0007).
                if matches!(&result, Err(FsError::Horizon(code)) if *code == (7 << 9) | 2) {
                    log::warn!(
                        target: "ServiceFs",
                        "Commit: The file system is already in use by another process."
                    );
                }
                result
            }
            11 | 12 => {
                let name = sf_path!(self, raw_path.as_deref().unwrap(), context.command_id);
                let result = if context.command_id == 11 {
                    filesystem.free_space(&name)
                } else {
                    filesystem.total_space(&name)
                };
                return Ok(data_result(
                    result.map(|size| size.to_le_bytes().to_vec()),
                    vec![0; 8],
                ));
            }
            13 => filesystem.clean_directory(&sf_path!(
                self,
                raw_path.as_deref().unwrap(),
                context.command_id
            )),
            14 => {
                let result = filesystem
                    .timestamp(&sf_path!(
                        self,
                        raw_path.as_deref().unwrap(),
                        context.command_id
                    ))
                    .map(|time| {
                        [time.created, time.modified, time.accessed, 1]
                            .into_iter()
                            .flat_map(i64::to_le_bytes)
                            .collect()
                    });
                let mut empty = vec![0; 32];
                empty[24..].copy_from_slice(&1i64.to_le_bytes());
                return Ok(data_result(result, empty));
            }
            16 => {
                return Ok(data_result(
                    filesystem
                        .attributes()
                        .map(|attributes| attributes.encode().to_vec()),
                    vec![0; 192],
                ));
            }
            _ => unreachable!(),
        };
        Ok(match result {
            Ok(()) => ServiceReply::default(),
            Err(error) => fs_error(error),
        })
    }
}
impl Service for FileSystemService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id <= 16 && id != 15).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.filesystem.lock().unwrap().take();
        Ok(())
    }
}

struct FileOwner {
    file: Arc<dyn File>,
    _filesystem: Option<Arc<dyn FileSystem>>,
}
pub struct FileService {
    owner: Mutex<Option<FileOwner>>,
}
impl FileService {
    pub(super) fn empty() -> Self {
        Self {
            owner: Mutex::new(None),
        }
    }
    pub fn new(file: Arc<dyn File>, filesystem: Arc<dyn FileSystem>) -> Self {
        Self {
            owner: Mutex::new(Some(FileOwner {
                file,
                _filesystem: Some(filesystem),
            })),
        }
    }
    pub(super) fn standalone(file: Arc<dyn File>) -> Self {
        Self {
            owner: Mutex::new(Some(FileOwner {
                file,
                _filesystem: None,
            })),
        }
    }
    fn handle(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if context.command_id > 1 {
            let size = if context.command_id == 3 {
                Some(u64_at(context, 0)? as i64)
            } else {
                None
            };
            let owner = self.owner.lock().unwrap();
            let file = &owner
                .as_ref()
                .ok_or_else(|| native("closed file object"))?
                .file;
            return Ok(match context.command_id {
                2 => match file.flush() {
                    Ok(()) => ServiceReply::default(),
                    Err(error) => fs_error(error),
                },
                3 => {
                    let size = size.unwrap();
                    match if size < 0 {
                        Err(FsError::fs(6062))
                    } else {
                        file.set_size(size)
                    } {
                        Ok(()) => ServiceReply::default(),
                        Err(error) => fs_error(error),
                    }
                }
                4 => data_result(
                    retry_integrity(|| file.size()).map(|size| size.to_le_bytes().to_vec()),
                    vec![0; 8],
                ),
                _ => unreachable!(),
            });
        }
        let range = if context.command_id == 0 {
            output(context)?
        } else {
            input(context)?
        };
        let option = u32_at(context, 0)?;
        let offset = u64_at(context, 8)? as i64;
        let size = u64_at(context, 16)? as i64;
        if context.command_id == 0 {
            let mut output = ReadOutput::acquire(context, range)?;
            let result = (|| {
                let owner = self.owner.lock().unwrap();
                let file = &owner
                    .as_ref()
                    .ok_or_else(|| native("closed file object"))?
                    .file;
                let error = if offset < 0 {
                    Some(FsError::fs(6061))
                } else if size < 0 || (size as i32) > output.size() as i32 {
                    Some(FsError::fs(6062))
                } else {
                    None
                };
                let result = if let Some(error) = error {
                    Err(error)
                } else {
                    let size = usize::try_from(size as i32)
                        .map_err(|_| native("invalid file span size"))?;
                    let mut destination = ReadBuffer::new(&mut output);
                    retry_integrity(|| file.read_into(offset, destination.slice(..size)))
                };
                let (mut reply, count) = match result {
                    Ok(count) => (ServiceReply::default(), count),
                    Err(error) => (fs_error(error), 0),
                };
                reply.data = (count as i64).to_le_bytes().to_vec();
                Ok(reply)
            })();
            output.commit()?;
            return result;
        }
        let bytes = memory(context, range)?;
        let owner = self.owner.lock().unwrap();
        let file = &owner
            .as_ref()
            .ok_or_else(|| native("closed file object"))?
            .file;
        if offset < 0 {
            return Ok(fs_error(FsError::fs(6061)));
        }
        if size < 0 || (size as i32) > bytes.len() as i32 {
            return Ok(fs_error(FsError::fs(6062)));
        }
        let size = usize::try_from(size as i32).map_err(|_| native("invalid file span size"))?;
        Ok(match file.write(offset, &bytes[..size], option & 1 != 0) {
            Ok(()) => ServiceReply::default(),
            Err(error) => fs_error(error),
        })
    }
}
impl Service for FileService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id <= 4).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.owner.lock().unwrap().take();
        Ok(())
    }
}

fn data_result(result: jinnxd_filesystem::Result<Vec<u8>>, empty: Vec<u8>) -> ServiceReply {
    match result {
        Ok(data) => ServiceReply {
            data,
            ..ServiceReply::default()
        },
        Err(error) => {
            let mut reply = fs_error(error);
            reply.data = empty;
            reply
        }
    }
}

pub struct DirectoryService {
    directory: Mutex<Option<Directory>>,
}
impl DirectoryService {
    pub fn new(directory: Directory) -> Self {
        Self {
            directory: Mutex::new(Some(directory)),
        }
    }
    fn handle(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if context.command_id == 1 {
            let owner = self.directory.lock().unwrap();
            let directory = owner
                .as_ref()
                .ok_or_else(|| native("closed directory object"))?;
            return Ok(data_result(
                directory
                    .count()
                    .map(|count| (count as i64).to_le_bytes().to_vec()),
                vec![0; 8],
            ));
        }
        let range = output(context)?;
        let size = range.size as i32;
        if size < 0 {
            return Err(native("filesystem buffer exceeds host span"));
        }
        let mut region = crate::receiving_host(context.host)?
            .acquire_writable_region(range.address, size as usize)?;
        let result = (|| {
            let mut owner = self.directory.lock().unwrap();
            let directory = owner
                .as_mut()
                .ok_or_else(|| native("closed directory object"))?;
            let terminate = directory.terminate_name_at_limit();
            let capacity = region.size() / 0x310;
            let mut count = 0;
            let mut fault = None;
            let result = retry_integrity(|| {
                count = 0;
                directory.read_with(capacity, |entry| {
                    let mut wire = [0; 0x310];
                    let publish = (|| {
                        region.read(count * 0x310, &mut wire)?;
                        let max = if terminate { 0x300 } else { 0x2ff };
                        let length = entry.name.len().min(max);
                        wire[..length].copy_from_slice(&entry.name[..length]);
                        wire[length] = 0;
                        if terminate {
                            wire[0x300] = 0;
                        }
                        if let Some(attributes) = entry.attributes {
                            wire[0x301] = attributes;
                        }
                        wire[0x304] = u8::from(entry.kind == EntryType::File);
                        wire[0x308..0x310].copy_from_slice(&entry.size.to_le_bytes());
                        region.write(count * 0x310, &wire)
                    })();
                    match publish {
                        Ok(()) => {
                            count += 1;
                            true
                        }
                        Err(error) => {
                            fault = Some(error);
                            false
                        }
                    }
                })
            });
            if let Some(fault) = fault {
                return Err(fault);
            }
            Ok(data_result(
                result.map(|count| (count as i64).to_le_bytes().to_vec()),
                vec![0; 8],
            ))
        })();
        // HLE using-disposal writes staged prefixes back on both results and faults.
        region.commit()?;
        result
    }
}
impl Service for DirectoryService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id <= 1).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.directory.lock().unwrap().take();
        Ok(())
    }
}
