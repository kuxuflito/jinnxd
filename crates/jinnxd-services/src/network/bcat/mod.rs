//! BCAT delivery-cache storage and completion stubs.
use jinnxd_filesystem::{FileSystem, FsError, SaveAttribute, SaveRepository};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

mod children;
mod metadata;
mod progress;
mod storage;
use storage::StorageService;
const PROGRAM_ID: u64 = 0x010000000000000c;
fn code(description: u32) -> u32 {
    122 | (description << 9)
}
fn error(description: u32) -> Error {
    FsError::Horizon(code(description)).into()
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}
enum Error {
    Filesystem(FsError),
    Host(ServiceFault),
}
impl From<FsError> for Error {
    fn from(error: FsError) -> Self {
        Self::Filesystem(error)
    }
}
impl From<ServiceFault> for Error {
    fn from(error: ServiceFault) -> Self {
        Self::Host(error)
    }
}
fn publish(result: Result<ServiceReply, Error>) -> ServiceReply {
    match result {
        Ok(reply) => reply,
        Err(Error::Filesystem(FsError::Horizon(code))) => ServiceReply::error(code),
        Err(Error::Filesystem(error)) => ServiceReply {
            fault: Some(ServiceFault::Native(Box::new(error))),
            ..ServiceReply::default()
        },
        Err(Error::Host(error)) => ServiceReply {
            fault: Some(error),
            ..ServiceReply::default()
        },
    }
}
struct MountLease(Arc<AtomicUsize>);
impl MountLease {
    fn acquire(count: Arc<AtomicUsize>) -> Result<Self, Error> {
        count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                (used < 10).then_some(used + 1)
            })
            .map_err(|_| FsError::fs(6709))?;
        Ok(Self(count))
    }
}
impl Drop for MountLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}
struct Mounted {
    filesystem: Arc<dyn FileSystem>,
    _lease: MountLease,
}
#[derive(Default)]
struct Mount {
    application_id: u64,
    filesystem: Option<Arc<Mounted>>,
}
/// Shares the loader-published application ID across sessions, independently
/// of the requesting process ID.
pub struct BcatServices {
    repository: Arc<SaveRepository>,
    application_id: Arc<AtomicU64>,
    mounts: Mutex<[Mount; 4]>,
    native_mounts: Arc<AtomicUsize>,
}
impl BcatServices {
    pub fn new(repository: Arc<SaveRepository>, application_id: Arc<AtomicU64>) -> Self {
        Self {
            repository,
            application_id,
            mounts: Mutex::new(std::array::from_fn(|_| Mount::default())),
            native_mounts: Arc::new(AtomicUsize::new(0)),
        }
    }
    pub(crate) fn creator(self: &Arc<Self>, others: bool) -> Arc<dyn Service> {
        Arc::new(Creator {
            owner: Mutex::new(Some(self.clone())),
            others,
        })
    }
    fn open(self: &Arc<Self>, application_id: u64) -> Result<Arc<StorageService>, Error> {
        let mut mounts = self.mounts.lock().unwrap();
        // Search application IDs before the zero-ID unused sentinel.
        let index = mounts
            .iter()
            .position(|entry| entry.application_id == application_id)
            .or_else(|| mounts.iter().position(|entry| entry.application_id == 0))
            .ok_or_else(|| error(205))?;
        if mounts[index].filesystem.is_some() {
            return Err(error(3));
        }
        let lease = MountLease::acquire(self.native_mounts.clone())?;
        self.repository.initialize_service_index(1)?;
        let attribute = SaveAttribute::new(
            if application_id == 0 {
                PROGRAM_ID
            } else {
                application_id
            },
            [0, 0],
            0,
            2,
            0,
            0,
        );
        let filesystem = match self.repository.open_filesystem(1, &attribute, false) {
            Ok(filesystem) => filesystem,
            Err(FsError::TARGET_NOT_FOUND) => return Err(error(10)),
            Err(error) => return Err(error.into()),
        };
        let id = self
            .repository
            .list(1)?
            .into_iter()
            .find(|(key, _)| *key == attribute)
            .ok_or_else(|| native("opened BCAT save lost its index entry"))?
            .1
            .save_id();
        let extra = self.repository.read_extra_data(1, id, 2)?;
        // BCAT has access to system saves owned by its fixed program ID,
        // with no grant for another extra-data owner.
        if extra.owner_id() != PROGRAM_ID {
            return Err(FsError::fs(6400).into());
        }
        mounts[index] = Mount {
            application_id,
            filesystem: Some(Arc::new(Mounted {
                filesystem,
                _lease: lease,
            })),
        };
        Ok(Arc::new(StorageService::new(self.clone(), application_id)))
    }
    fn mount(&self, application_id: u64) -> Result<Arc<Mounted>, Error> {
        let mounts = self.mounts.lock().unwrap();
        let index = mounts
            .iter()
            .position(|entry| entry.application_id == application_id)
            .unwrap_or(1);
        mounts[index]
            .filesystem
            .clone()
            .ok_or_else(|| FsError::fs(6905).into())
    }
    fn release(&self, application_id: u64) {
        let mut mounts = self.mounts.lock().unwrap();
        let index = mounts
            .iter()
            .position(|entry| entry.application_id == application_id)
            .unwrap_or(1);
        mounts[index] = Mount::default();
    }
}
struct Creator {
    owner: Mutex<Option<Arc<BcatServices>>>,
    others: bool,
}
impl Creator {
    fn invoke(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, Error> {
        match context.command_id {
            1 | 2 => {
                let application = if context.command_id == 2 {
                    Some(u64::from_le_bytes(context.data[..8].try_into().unwrap()))
                } else {
                    None
                };
                let owner = self
                    .owner
                    .lock()
                    .unwrap()
                    .clone()
                    .ok_or_else(|| native("BCAT creator is disposed"))?;
                if application.is_some() && !self.others {
                    return Err(error(90));
                }
                let application =
                    application.unwrap_or_else(|| owner.application_id.load(Ordering::Acquire));
                Ok(ServiceReply {
                    objects: vec![Some(owner.open(application)?)],
                    ..ServiceReply::default()
                })
            }
            0 => Ok(ServiceReply {
                objects: vec![Some(Arc::new(progress::BcatService))],
                ..ServiceReply::default()
            }),
            _ => unreachable!(),
        }
    }
}
impl Service for Creator {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        Some(match id {
            0 | 1 => CommandSpec {
                input_size: Some(0),
                send_pid: true,
                output_objects: 1,
                ..CommandSpec::default()
            },
            2 => CommandSpec {
                input_size: Some(8),
                output_objects: 1,
                ..CommandSpec::default()
            },
            _ => return None,
        })
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        publish(self.invoke(context))
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.owner.lock().unwrap().take();
        Ok(())
    }
}

fn with_output(
    c: &RequestContext<'_>,
    invoke: impl FnOnce(
        &mut jinnxd_kernel::service_host::ReceivingWritableRegion,
    ) -> Result<ServiceReply, Error>,
) -> Result<ServiceReply, Error> {
    let range = c.buffers[0];
    let size = i32::try_from(range.size).map_err(|error| ServiceFault::Native(Box::new(error)))?;
    let mut region =
        crate::receiving_host(c.host)?.acquire_writable_region(range.address, size as usize)?;
    let result = invoke(&mut region);
    // Generated SDK using declarations dispose acquired output on every return.
    region.commit()?;
    result
}
