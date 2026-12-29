use super::*;
use jinnxd_ipc::{BufferArgument, BufferTransport};

pub(super) struct Parent {
    pub owner: Arc<BcatServices>,
    pub application: u64,
    counts: Mutex<[usize; 2]>,
}
impl Parent {
    pub fn release_child(&self, index: usize) {
        self.counts.lock().unwrap()[index] -= 1;
    }
}
pub(super) struct StorageService {
    parent: Mutex<Option<Arc<Parent>>>,
}
impl StorageService {
    pub fn new(owner: Arc<BcatServices>, application: u64) -> Self {
        Self {
            parent: Mutex::new(Some(Arc::new(Parent {
                owner,
                application,
                counts: Mutex::new([0; 2]),
            }))),
        }
    }
    fn invoke(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Error> {
        if c.command_id == 10 {
            return with_output(c, |region| {
                let parent = self
                    .parent
                    .lock()
                    .unwrap()
                    .clone()
                    .ok_or_else(|| native("BCAT storage is disposed"))?;
                let _counts = parent.counts.lock().unwrap();
                let entries = metadata::read(&parent.owner, parent.application, None, true)?;
                let count = entries.len().min(region.size() / 32);
                for (index, entry) in entries.iter().take(count).enumerate() {
                    let name = &entry[..32];
                    let length = metadata::terminated(name).len();
                    region.write(index * 32, &name[..(length + usize::from(length < 32))])?;
                }
                Ok(ServiceReply {
                    data: (count as i32).to_le_bytes().to_vec(),
                    ..ServiceReply::default()
                })
            });
        }
        let parent = self
            .parent
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| native("BCAT storage is disposed"))?;
        let index = c.command_id as usize;
        let mut counts = parent.counts.lock().unwrap();
        if counts[index] >= 8 {
            return Err(error(9));
        }
        let child: Arc<dyn Service> = if index == 0 {
            Arc::new(children::FileService::new(parent.clone()))
        } else {
            Arc::new(children::DirectoryService::new(parent.clone()))
        };
        counts[index] += 1;
        Ok(ServiceReply {
            objects: vec![Some(child)],
            ..ServiceReply::default()
        })
    }
}
impl Service for StorageService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        Some(match id {
            0 | 1 => CommandSpec {
                input_size: Some(0),
                output_objects: 1,
                ..CommandSpec::default()
            },
            10 => CommandSpec {
                input_size: Some(0),
                buffers: vec![BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias { mode: 0 },
                }],
                ..CommandSpec::default()
            },
            _ => return None,
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        publish(self.invoke(c))
    }
    fn close(&self) -> Result<(), ServiceFault> {
        if let Some(parent) = self.parent.lock().unwrap().take() {
            parent.owner.release(parent.application);
        }
        Ok(())
    }
}
impl Drop for StorageService {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
