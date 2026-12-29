use crate::*;
static MULTI_COMMIT_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Commits members in registration order. Directory provisional commits do not
/// retain a snapshot; late failures can leave only some members committed.
#[derive(Default)]
pub struct MultiCommitManager {
    members: Vec<Arc<dyn FileSystem>>,
}
impl MultiCommitManager {
    pub fn is_full(&self) -> bool {
        self.members.len() >= 10
    }
    pub fn add(&mut self, fs: Arc<dyn FileSystem>) -> Result<()> {
        if self.is_full() {
            return Err(FsError::COMMIT_LIMIT);
        }
        if self.members.iter().any(|f| Arc::ptr_eq(f, &fs)) {
            return Err(FsError::DUPLICATE_COMMIT);
        }
        self.members.push(fs);
        Ok(())
    }
    fn write_context(&self, context: &dyn FileSystem, state: u32) -> Result<()> {
        if state == 1 {
            // The context file is opened for read and created only when
            // missing.
            match context.open_file("/commitinfo", OpenMode::READ) {
                Ok(_) => {}
                Err(FsError::PATH_NOT_FOUND) => {
                    context.create_file("/commitinfo", 512)?;
                    context.open_file("/commitinfo", OpenMode::READ)?;
                }
                Err(error) => return Err(error),
            }
        }
        let mut bytes = [0u8; 24];
        bytes[..4].copy_from_slice(&0x10000u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&state.to_le_bytes());
        bytes[8..12].copy_from_slice(&(self.members.len() as u32).to_le_bytes());
        bytes[16..24].copy_from_slice(&1i64.to_le_bytes());
        context
            .open_file("/commitinfo", OpenMode::READ_WRITE)?
            .write(0, &bytes, true)?;
        context.commit()
    }
    /// Context acquisition includes the service's ensure/open operations and
    /// runs under the same serialization as the member commits.
    pub fn commit(&self, open_context: impl FnOnce() -> Result<Arc<dyn FileSystem>>) -> Result<()> {
        let _serial = MULTI_COMMIT_MUTEX.lock().unwrap();
        let context = open_context()?;
        let result = (|| {
            self.write_context(context.as_ref(), 1)?;
            for (i, fs) in self.members.iter().enumerate() {
                match fs.commit_provisionally(1) {
                    Ok(()) => {}
                    Err(error @ FsError::HostFailure(_)) => return Err(error),
                    Err(error @ FsError::Horizon(_)) => {
                        for fs in &self.members[..=i] {
                            if let Err(native @ FsError::HostFailure(_)) = fs.rollback() {
                                return Err(native);
                            }
                        }
                        return Err(error);
                    }
                }
            }
            self.write_context(context.as_ref(), 2)?;
            let mut result = Ok(());
            for fs in &self.members {
                let next = fs.commit();
                if let Err(native @ FsError::HostFailure(_)) = next {
                    return Err(native);
                }
                if result.is_ok() {
                    result = next;
                }
            }
            result?;
            context.delete_file("/commitinfo")?;
            context.commit()
        })();
        // Disposal ignores returned Horizon failures, but native failures
        // escape immediately and can replace the body failure.
        if result.is_err() {
            if let Err(native @ FsError::HostFailure(_)) = context.delete_file("/commitinfo") {
                return Err(native);
            }
            if let Err(native @ FsError::HostFailure(_)) = context.commit() {
                return Err(native);
            }
        }
        result
    }
    /// Directory saves report InvalidSaveDataEntryType for provisional checks.
    /// Recovery ignores those failures and removes the context.
    pub fn recover_directory_context(context: &dyn FileSystem) -> Result<()> {
        let _serial = MULTI_COMMIT_MUTEX.lock().unwrap();
        match context.entry_type("/commitinfo") {
            Err(e) if e == FsError::PATH_NOT_FOUND => Ok(()),
            Err(e) => Err(e),
            Ok(_) => {
                context.delete_file("/commitinfo")?;
                context.commit()
            }
        }
    }
}
