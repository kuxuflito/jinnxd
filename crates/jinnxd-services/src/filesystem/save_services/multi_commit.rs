use super::super::wire::finish;
use super::*;
use jinnxd_filesystem::MultiCommitManager;
use jinnxd_ipc::{CommandSpec, Protocol, Service};

impl SaveServices {
    pub(super) fn open_multi_commit(&self) -> Result<ServiceReply, ServiceFault> {
        let _base = self.enter()?;
        Ok(ServiceReply {
            objects: vec![Some(Arc::new(MultiCommitService {
                manager: Mutex::new(Some(MultiCommitManager::default())),
                repository: self.repository.clone(),
            }))],
            ..ServiceReply::default()
        })
    }
}

struct MultiCommitService {
    manager: Mutex<Option<MultiCommitManager>>,
    repository: Arc<SaveRepository>,
}
impl MultiCommitService {
    fn handle(&self, context: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        // Resolve the filesystem object before checking the manager limit.
        let filesystem = if context.command_id == 1 {
            let object = context
                .objects
                .first()
                .and_then(Option::as_ref)
                .ok_or_else(|| native("missing multi-commit filesystem object"))?;
            Some(
                (object.as_ref() as &dyn std::any::Any)
                    .downcast_ref::<FileSystemService>()
                    .ok_or_else(|| native("invalid multi-commit filesystem object"))?,
            )
        } else {
            None
        };
        let mut owner = self.manager.lock().unwrap();
        let manager = owner
            .as_mut()
            .ok_or_else(|| native("disposed multi-commit manager"))?;
        let result = if let Some(filesystem) = filesystem {
            if manager.is_full() {
                Err(FsError::COMMIT_LIMIT)
            } else {
                manager.add(filesystem.filesystem()?)
            }
        } else {
            self.repository
                .commit_multi(manager, || self.open_context())
        };
        Ok(match result {
            Ok(()) => ServiceReply::default(),
            Err(error) => fs_error(error),
        })
    }

    fn open_context(&self) -> jinnxd_filesystem::Result<Arc<dyn FileSystem>> {
        let key = SaveAttribute::new(0, [0, 0], 0x8000000000000001, 0, 0, 0);
        self.repository.initialize_service_index(0)?;
        match self.repository.open_filesystem(0, &key, false) {
            Ok(_) => {}
            Err(FsError::TARGET_NOT_FOUND) => {
                let mut extra = ExtraData::default();
                extra.set_data_size(0xc000);
                extra.set_journal_size(0xc000);
                self.repository.create(0, key, extra)?;
            }
            Err(error) => return Err(error),
        }
        // Drop the context-check open before commit opens the
        // context again. Its System root does not use the session debug path.
        self.repository.open_filesystem(0, &key, false)
    }
}
impl Service for MultiCommitService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 1 | 2)).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.manager.lock().unwrap().take();
        Ok(())
    }
}
