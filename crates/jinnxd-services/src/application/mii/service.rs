use super::{
    MiiDatabase,
    data::{CharInfo, CoreData, StoreData},
    database::{SessionMetadata, error},
};
use jinnxd_filesystem::FsError;
use jinnxd_ipc::*;
use std::sync::{Arc, Mutex};

pub struct MiiStaticService {
    database: Arc<MiiDatabase>,
    system: bool,
    test_mode: bool,
}
impl MiiStaticService {
    pub fn new(database: Arc<MiiDatabase>, system: bool) -> Self {
        Self {
            database,
            system,
            test_mode: false,
        }
    }
    pub fn with_test_mode(mut self, enabled: bool) -> Self {
        self.test_mode = enabled;
        self
    }
}
impl Service for MiiStaticService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let key = match context.u32(0) {
            Ok(k) => k,
            Err(_) => return fault("truncated special Mii key"),
        };
        ServiceReply {
            objects: vec![Some(Arc::new(DatabaseService {
                database: self.database.clone(),
                metadata: Mutex::new(self.database.session(key)),
                system: self.system,
                test_mode: self.test_mode,
            }))],
            ..ServiceReply::default()
        }
    }
}
fn fault(message: &'static str) -> ServiceReply {
    ServiceReply {
        fault: Some(ServiceFault::Native(Box::new(std::io::Error::other(
            message,
        )))),
        ..ServiceReply::default()
    }
}
fn response(result: u32, data: impl Into<Vec<u8>>) -> ServiceReply {
    ServiceReply {
        result,
        data: data.into(),
        ..ServiceReply::default()
    }
}
fn fs_response(result: Result<u32, FsError>) -> ServiceReply {
    match result {
        Ok(r) => ServiceReply::error(r),
        Err(FsError::Horizon(r)) => ServiceReply::error(r),
        Err(e) => ServiceReply {
            fault: Some(ServiceFault::Native(Box::new(e))),
            ..ServiceReply::default()
        },
    }
}
fn read_array<const N: usize>(context: &RequestContext<'_>, offset: usize) -> Option<[u8; N]> {
    context.data.get(offset..offset + N)?.try_into().ok()
}
fn read_u32(context: &RequestContext<'_>, offset: usize) -> Option<u32> {
    context.u32(offset).ok()
}
struct DatabaseService {
    database: Arc<MiiDatabase>,
    metadata: Mutex<SessionMetadata>,
    system: bool,
    test_mode: bool,
}
impl DatabaseService {
    fn enumerate(
        &self,
        context: &mut RequestContext<'_>,
        metadata: &SessionMetadata,
        flags: u32,
    ) -> ServiceReply {
        let id = context.command_id;
        // Restricted store-data enumeration faults before acquiring the output buffer.
        if matches!(id, 8 | 9) && !self.system {
            return fault("negative Mii output span length");
        }
        let Some(buffer) = context.message.buffers(BufferKind::Receive).next() else {
            return fault("missing Mii receive buffer");
        };
        let size = match id {
            3 => 0x5c,
            4 => 0x58,
            8 => 0x48,
            9 => 0x44,
            _ => unreachable!(),
        };
        let capacity = buffer.size / size as u64;
        let database_count = self.database.count(metadata, flags & 1) as usize;
        let default_count = if flags & 2 != 0 { 6 } else { 0 };
        let requested = database_count + default_count;
        let count = (requested as u64).min(capacity) as usize;
        let mut output = Vec::with_capacity(count * size);
        for index in 0..count {
            let (store, source) = if index < database_count {
                (self.database.get(metadata, index), 0u32)
            } else {
                let core = CoreData::default_mii(index - database_count);
                let info = match self.database.build_core(core.clone()) {
                    Ok(i) => i,
                    Err(_) => return fault("Mii create ID generation failed"),
                };
                (StoreData::new(core, info.0[..16].try_into().unwrap()), 1)
            };
            if matches!(id, 3 | 4) {
                output.extend_from_slice(&store.char_info().0)
            } else {
                output.extend_from_slice(&store.0)
            }
            if matches!(id, 3 | 8) {
                output.extend_from_slice(&source.to_le_bytes())
            }
        }
        if let Err(result) = context.host.write(buffer.address, &output) {
            return ServiceReply {
                fault: Some(ServiceFault::Host(result)),
                ..ServiceReply::default()
            };
        }
        response(
            if count < requested { error(2) } else { 0 },
            (count as i32).to_le_bytes(),
        )
    }
    fn update_latest(
        &self,
        context: &RequestContext<'_>,
        metadata: &SessionMetadata,
    ) -> ServiceReply {
        let store = context.command_id == 10;
        let size = if store { 68 } else { 88 };
        let Some(bytes) = context.data.get(..size) else {
            return fault("truncated old Mii data");
        };
        let Some(flags) = read_u32(context, size) else {
            return fault("truncated Mii source flags");
        };
        let zero = vec![0; size];
        if store && !self.system {
            return response(error(203), zero);
        }
        if flags & 1 == 0 {
            return response(error(4), zero);
        }
        let (valid, id, kind) = if store {
            let old = StoreData(bytes.try_into().unwrap());
            (old.is_valid(), old.id(), old.core().0[3] >> 7)
        } else {
            let old = CharInfo(bytes.try_into().unwrap());
            (old.is_valid(), old.0[..16].try_into().unwrap(), old.0[43])
        };
        if metadata.version >= 1 && !valid {
            return response(error(if store { 109 } else { 100 }), zero);
        }
        let index = self.database.find(id, metadata.special());
        if index < 0 {
            return response(error(4), zero);
        }
        let latest = self.database.get(metadata, index as usize);
        if u8::from(latest.is_special()) != kind {
            return response(error(4), zero);
        }
        if store {
            let old = StoreData(bytes.try_into().unwrap());
            response(
                if old.same_fields(&latest) {
                    error(3)
                } else {
                    0
                },
                latest.0,
            )
        } else {
            let old = CharInfo(bytes.try_into().unwrap());
            let latest = latest.char_info();
            response(
                if old.same_fields(&latest) {
                    error(3)
                } else {
                    0
                },
                latest.0,
            )
        }
    }
}
impl Service for DatabaseService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id <= 26).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut metadata = self.metadata.lock().unwrap();
        match context.command_id {
            0 | 2 | 3 | 4 | 8 | 9 => {
                let Some(flags) = read_u32(context, 0) else {
                    return fault("truncated Mii source flags");
                };
                match context.command_id {
                    0 => response(
                        0,
                        [u8::from(self.database.is_updated(&mut metadata, flags))],
                    ),
                    2 => response(0, self.database.count(&metadata, flags).to_le_bytes()),
                    _ => self.enumerate(context, &metadata, flags),
                }
            }
            1 => response(0, [u8::from(self.database.full())]),
            5 | 10 => self.update_latest(context, &metadata),
            6 => {
                let (Some(age), Some(gender), Some(race)) = (
                    read_u32(context, 0),
                    read_u32(context, 4),
                    read_u32(context, 8),
                ) else {
                    return fault("truncated random Mii parameters");
                };
                let gender = gender as u8;
                if age > 3 || gender > 2 || race > 3 {
                    return response(error(1), [0; 88]);
                }
                let core = match self.database.rng.lock().unwrap().build(age, gender, race) {
                    Ok(core) => core,
                    Err(message) => return fault(message),
                };
                match self.database.build_core(core) {
                    Ok(info) => response(0, info.0),
                    Err(_) => fault("Mii create ID generation failed"),
                }
            }
            7 => {
                let Some(index) = read_u32(context, 0) else {
                    return fault("truncated default Mii index");
                };
                if index >= 6 {
                    return response(error(1), [0; 88]);
                }
                match self
                    .database
                    .build_core(CoreData::default_mii(index as usize))
                {
                    Ok(info) => response(0, info.0),
                    Err(_) => fault("Mii create ID generation failed"),
                }
            }
            11 => {
                let Some(id) = read_array(context, 0) else {
                    return fault("truncated Mii create ID");
                };
                let Some(&special) = context.data.get(16) else {
                    return fault("truncated special Mii flag");
                };
                if !self.system {
                    return response(error(203), (-1i32).to_le_bytes());
                }
                response(0, self.database.find(id, special != 0).to_le_bytes())
            }
            12 => {
                let Some(id) = read_array(context, 0) else {
                    return fault("truncated Mii create ID");
                };
                let Some(index) = read_u32(context, 16) else {
                    return fault("truncated Mii move index");
                };
                if !self.system {
                    return ServiceReply::error(error(203));
                }
                fs_response(self.database.move_entry(&mut metadata, id, index as i32))
            }
            13 => {
                let Some(data) = read_array(context, 0) else {
                    return fault("truncated Mii store data");
                };
                if !self.system {
                    return ServiceReply::error(error(203));
                }
                fs_response(self.database.add(&mut metadata, StoreData(data)))
            }
            14 => {
                let Some(id) = read_array(context, 0) else {
                    return fault("truncated Mii create ID");
                };
                if !self.system {
                    return ServiceReply::error(error(203));
                }
                fs_response(self.database.delete(&mut metadata, id))
            }
            15..=19 => {
                if matches!(context.command_id, 18 | 19) {
                    let buffer = if context.command_id == 18 {
                        context.message.buffers(BufferKind::Send).next()
                    } else {
                        context.message.buffers(BufferKind::Receive).next()
                    };
                    let Some(buffer) = buffer else {
                        return fault("missing Mii import or export buffer");
                    };
                    if context.command_id == 18 {
                        let mut bytes = vec![0; buffer.size as usize];
                        if let Err(result) = context.host.read(buffer.address, &mut bytes) {
                            return ServiceReply {
                                fault: Some(ServiceFault::Host(result)),
                                ..ServiceReply::default()
                            };
                        }
                    }
                    if !self.test_mode {
                        if context.command_id == 19
                            && let Err(result) = context
                                .host
                                .write(buffer.address, &vec![0; buffer.size as usize])
                        {
                            return ServiceReply {
                                fault: Some(ServiceFault::Host(result)),
                                ..ServiceReply::default()
                            };
                        }
                        return ServiceReply::error(error(204));
                    }
                    return fault("Mii database import/export is not implemented");
                }
                if !self.test_mode {
                    return ServiceReply::error(error(204));
                }
                match context.command_id {
                    15 => fs_response(self.database.destroy(&mut metadata)),
                    16 => fs_response(self.database.delete_file()),
                    17 => fs_response(self.database.format(&mut metadata).map(|()| 0)),
                    _ => unreachable!(),
                }
            }
            20 => {
                if !self.system {
                    return response(error(203), [0]);
                }
                match self.database.is_broken_clear() {
                    Ok(broken) => response(0, [u8::from(broken)]),
                    Err(error) => fs_response(Err(error)),
                }
            }
            21 => {
                let Some(info) = read_array(context, 0) else {
                    return fault("truncated Mii character info");
                };
                let info = CharInfo(info);
                if !info.is_valid() {
                    return response(error(100), (-1i32).to_le_bytes());
                }
                let index = self
                    .database
                    .find(info.0[..16].try_into().unwrap(), metadata.special());
                response(if index < 0 { error(4) } else { 0 }, index.to_le_bytes())
            }
            22 => {
                let Some(version) = read_u32(context, 0) else {
                    return fault("truncated Mii interface version");
                };
                metadata.version = version;
                ServiceReply::default()
            }
            23 => {
                if context.data.len() < 0x60 {
                    return fault("truncated Ver3 Mii store data");
                }
                fault("Mii Ver3 conversion is not implemented")
            }
            24 => {
                let Some(core) = read_array(context, 0) else {
                    return fault("truncated Mii core data");
                };
                let core = CoreData(core);
                if !core.is_valid() {
                    return response(error(108), [0; 88]);
                }
                match self.database.build_core(core) {
                    Ok(info) => response(0, info.0),
                    Err(_) => fault("Mii create ID generation failed"),
                }
            }
            25 => {
                let Some(info) = read_array(context, 0) else {
                    return fault("truncated Mii character info");
                };
                let info = CharInfo(info);
                if !info.is_valid() {
                    return response(error(100), [0; 48]);
                }
                let mut core = info.to_core_data();
                core.repair_nickname();
                response(0, core.0)
            }
            26 => {
                let Some(info) = read_array(context, 0) else {
                    return fault("truncated Mii character info");
                };
                match self.database.append(&mut metadata, CharInfo(info)) {
                    Ok(result) => ServiceReply::error(result),
                    Err(error) => ServiceReply {
                        fault: Some(ServiceFault::Native(error)),
                        ..ServiceReply::default()
                    },
                }
            }
            _ => unreachable!(),
        }
    }
}

pub struct MiiImageService {
    state: Mutex<(u32, bool)>,
}
impl Default for MiiImageService {
    fn default() -> Self {
        Self::new()
    }
}
impl MiiImageService {
    pub fn new() -> Self {
        Self {
            state: Mutex::new((0, false)),
        }
    }
}
impl Service for MiiImageService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 11)).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut state = self.state.lock().unwrap();
        match context.command_id {
            0 => {
                if context.data.is_empty() {
                    return fault("truncated image initialization flag");
                }
                *state = (0, false);
                let reply = response(0, [u8::from(state.1)]);
                crate::stub!(
                    class "ServiceMii",
                    "Initialize",
                    "useHardcodedData" = crate::log_bool(crate::data_at::<1>(context.data, 0)[0] != 0),
                );
                reply
            }
            11 => {
                let reply = response(0, state.0.to_le_bytes());
                crate::stub!(class "ServiceMii", "GetCount");
                reply
            }
            _ => unreachable!(),
        }
    }
}
