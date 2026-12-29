use super::*;

const MULTI_COMMIT_CONTEXT_ID: u64 = 0x8000000000000001;

impl SaveRepository {
    /// FsSrv's save accessor consumes the owner's first-open token before cleanup.
    /// Returned filesystem failures are not propagated; host failures are.
    pub fn initialize_service_index(&self, space: u8) -> Result<()> {
        // Keep local callers behind the first-open repair while sharing the
        // index with other processes between individual saves.
        let mut transaction = self.index_guard();
        if !self.open_service_index_locked(space)? {
            return Ok(());
        }
        self.lock_index(space, &mut transaction)?;
        if let Err(error @ FsError::HostFailure(_)) =
            self.clean_up_save_data_in_space_locked(&mut transaction, space)
        {
            return Err(error);
        }
        transaction.release();
        self.lock_index(space, &mut transaction)?;
        if let Err(error @ FsError::HostFailure(_)) =
            self.complete_save_data_extension_in_space_locked(&mut transaction, space)
        {
            return Err(error);
        }
        Ok(())
    }

    fn open_service_index_locked(&self, space: u8) -> Result<bool> {
        // The temporary index is created with the manager and never first-opened.
        if space == 3 {
            return Ok(false);
        }
        let owner = self.index_owner(space, 0)?;
        let mut owner = owner.lock().unwrap();
        Ok(!std::mem::replace(&mut owner.service_opened, true))
    }
    /// Status reports open the User index and consume its first-open token,
    /// without the save-service wrapper's cleanup or extension recovery.
    pub fn save_data_index_count(&self) -> Result<i32> {
        let _transaction = self.index_transaction(1)?;
        self.open_service_index_locked(1)?;
        // GetIndexCount reads the live map, even before its first disk load.
        let owner = self.index_owner(1, 0)?;
        let count = owner.lock().unwrap().index.entries().len() as i32;
        Ok(count)
    }

    /// Clear temporary save payloads, then reset the temporary index key. Metadata
    /// outside the temp root and the same-server publication counter are retained.
    pub fn clean_up_temporary_storage(&self) -> Result<()> {
        let _guard = self.mutex.lock().unwrap();
        Self::clean_temporary_root(&self.save_root(3)?)?;
        self.temporary.lock().unwrap().1 = SaveIndex::default();
        self.accessors
            .lock()
            .unwrap()
            .retain(|(space, _), _| *space != 3);
        Ok(())
    }

    /// Clean the shared system/user index. Failed deletions keep their index
    /// entries and are returned as diagnostics. Returned commit failures are ignored;
    /// native failures from deletion or index publication escape.
    pub fn clean_up_save_data(&self) -> Result<Vec<SaveRepair>> {
        self.clean_up_save_data_in_space(0)
    }

    /// Clean the persistent index selected by a space. System/User and the two
    /// SD spaces each share an index; SafeMode has its own index. The service
    /// invokes this when an index is first opened or reopened for a new SD handle.
    pub fn clean_up_save_data_in_space(&self, space: u8) -> Result<Vec<SaveRepair>> {
        let mut transaction = self.index_transaction(space)?;
        self.clean_up_save_data_in_space_locked(&mut transaction, space)
    }

    fn clean_up_save_data_in_space_locked(
        &self,
        transaction: &mut IndexTransaction<'_>,
        space: u8,
    ) -> Result<Vec<SaveRepair>> {
        let mut reports = Vec::new();
        let (index, last) = self.repair_pending_saves(
            transaction,
            space,
            |attribute, value| {
                matches!(value.state(), 1 | 3)
                    || matches!(
                        attribute.static_id(),
                        0x8000000000000060 | 0x8000000000000075
                    )
            },
            |transaction, index, last, _, value| {
                let id = value.save_id();
                let result = self.delete_storage(value.space(), id);
                if result.is_ok() {
                    index.remove(id)?;
                }
                if let Err(error @ FsError::HostFailure(_)) =
                    self.write_index(transaction, space, index, last)
                {
                    return Err(error);
                }
                if let Err(error @ FsError::HostFailure(_)) = result {
                    return Err(error);
                }
                reports.push(SaveRepair {
                    space: value.space(),
                    id,
                    result,
                });
                Ok(())
            },
        )?;
        // Cleanup publishes live index changes even if it has no saves to delete.
        if reports.is_empty()
            && let Err(error @ FsError::HostFailure(_)) =
                self.write_index(transaction, space, &index, last)
        {
            return Err(error);
        }
        Ok(reports)
    }

    /// Resume directory-save extensions in the shared system/user index, with
    /// zero sizes, and remove the extension-context meta file.
    pub fn complete_save_data_extension(&self) -> Result<()> {
        self.complete_save_data_extension_in_space(0)
    }

    /// Complete directory extensions when the selected persistent index is first
    /// opened. The repository tracks first-open ownership; the service tracks SD handles.
    pub fn complete_save_data_extension_in_space(&self, space: u8) -> Result<()> {
        let mut transaction = self.index_transaction(space)?;
        self.complete_save_data_extension_in_space_locked(&mut transaction, space)
    }

    fn complete_save_data_extension_in_space_locked(
        &self,
        transaction: &mut IndexTransaction<'_>,
        space: u8,
    ) -> Result<()> {
        self.repair_pending_saves(
            transaction,
            space,
            |attribute, value| value.state() == 4 && attribute.kind() != 4,
            |transaction, index, last, attribute, value| {
                let id = value.save_id();
                let save_space = value.space();
                let result = self.resume_save_extension(save_space, id, attribute.kind());
                if result.is_ok() {
                    index.value_mut(id)?.0[8..16].fill(0);
                    self.write_index(transaction, space, index, last)?;
                }
                self.delete_meta(save_space, id, 2).ignore_result();
                index.value_mut(id)?.0[25] = 0;
                self.remember_index(space, index, last)?;
                result?;
                self.write_index(transaction, space, index, last)
            },
        )
        .map(|_| ())
    }

    fn resume_save_extension(&self, space: u8, id: u64, kind: u8) -> Result<()> {
        let path = self.storage.save_root(space)?.join(format!("{id:016x}"));
        if !path.is_dir() {
            return Err(if path.exists() {
                FsError::NOT_IMPLEMENTED
            } else {
                FsError::TARGET_NOT_FOUND
            });
        }
        let save = self.extra_accessor(space, id, kind, false)?;
        let mut extra = save.read_extra_data()?;
        extra.set_data_size(0);
        extra.set_journal_size(0);
        save.write_extra_data(&extra)?;
        save.commit()
    }

    // Returns the live index with its transaction held for publication.
    fn repair_pending_saves(
        &self,
        transaction: &mut IndexTransaction<'_>,
        space: u8,
        needs_repair: impl Fn(SaveAttribute, SaveValue) -> bool,
        mut repair: impl FnMut(
            &IndexTransaction<'_>,
            &mut SaveIndex,
            u64,
            SaveAttribute,
            SaveValue,
        ) -> Result<()>,
    ) -> Result<(SaveIndex, u64)> {
        let (mut index, mut last) = self.load_index(space)?;
        let candidates = index
            .entries()
            .iter()
            .copied()
            .filter(|&(attribute, value)| needs_repair(attribute, value))
            .collect::<Vec<_>>();
        // Another process can publish between repairs. Check the current row
        // and its save ownership before changing the payload or the index.
        for (position, (attribute, candidate)) in candidates.into_iter().enumerate() {
            if position != 0 {
                transaction.release();
                self.lock_index(space, transaction)?;
                (index, last) = self.load_index(space)?;
            }
            let Ok(value) = index.get(&attribute) else {
                continue;
            };
            if value.save_id() != candidate.save_id()
                || value.space() != candidate.space()
                || !needs_repair(attribute, value)
            {
                continue;
            }
            let Some(_access) = self.try_repair_access(&attribute, value.save_id())? else {
                continue;
            };
            repair(transaction, &mut index, last, attribute, value)?;
        }
        Ok((index, last))
    }

    /// Repair the two NCM system-save owner IDs. Missing saves are ignored;
    /// otherwise the last failure is the result.
    pub fn fix_save_data(&self) -> Result<()> {
        let _guard = self.mutex.lock().unwrap();
        let mut result = Ok(());
        for id in [0x8000000000000120, 0x8000000000000121] {
            let attribute = SaveAttribute::new(0, [0, 0], id, 0, 0, 0);
            let Some(_access) = self.try_repair_access(&attribute, id)? else {
                continue;
            };
            let next = (|| {
                let save = self.extra_accessor(0, id, 0, false)?;
                let mut extra = save.read_extra_data()?;
                if extra.owner_id() != 0 {
                    extra.0[0x40..0x48].fill(0);
                    save.write_extra_data(&extra)?;
                    save.commit_with_extra(|_| Ok(()))?;
                }
                Ok(())
            })();
            if let Err(error) = next
                && error != FsError::TARGET_NOT_FOUND
            {
                result = Err(error);
            }
        }
        result
    }

    /// Recover the directory-save multi-commit context. Missing indexed
    /// context saves are harmless. Service startup owns when to invoke recovery.
    pub fn recover_multi_commit(&self) -> Result<()> {
        let attribute = SaveAttribute::new(0, [0, 0], MULTI_COMMIT_CONTEXT_ID, 0, 0, 0);
        let Some(_access) = self.try_repair_access(&attribute, MULTI_COMMIT_CONTEXT_ID)? else {
            return Ok(());
        };
        match self.open(0, &attribute, false) {
            Ok(save) => MultiCommitManager::recover_directory_context(&save),
            Err(FsError::PATH_NOT_FOUND | FsError::TARGET_NOT_FOUND) => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Serialize use and recovery of the shared system save for multi-commit.
    pub fn commit_multi(
        &self,
        manager: &MultiCommitManager,
        open_context: impl FnOnce() -> Result<Arc<dyn FileSystem>>,
    ) -> Result<()> {
        let lock = SaveAccess::lock_file(self.storage.root(), MULTI_COMMIT_CONTEXT_ID)?;
        lock.lock()?;
        manager.commit(open_context)
    }
}
