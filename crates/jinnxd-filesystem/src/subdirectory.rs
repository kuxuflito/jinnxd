use crate::*;

/// A retained directory view. Callers normalize the root before opening it.
pub struct SubdirectoryFileSystem {
    base: Arc<dyn FileSystem>,
    root: String,
}
impl SubdirectoryFileSystem {
    pub fn open(base: Arc<dyn FileSystem>, root: &str) -> Result<Arc<dyn FileSystem>> {
        if root.is_empty() {
            return Ok(base);
        }
        drop(base.open_directory(root, DirectoryMode::DIRECTORIES)?);
        Ok(Arc::new(Self {
            base,
            root: root.to_owned(),
        }))
    }
    fn path(&self, path: &str) -> String {
        format!(
            "{}/{}",
            self.root.trim_end_matches('/'),
            path.trim_start_matches('/')
        )
    }
}
impl FileSystem for SubdirectoryFileSystem {
    fn entry_type(&self, path: &str) -> Result<EntryType> {
        self.base.entry_type(&self.path(path))
    }
    fn open_file(&self, path: &str, mode: OpenMode) -> Result<Arc<dyn File>> {
        self.base.open_file(&self.path(path), mode)
    }
    fn open_directory(&self, path: &str, mode: DirectoryMode) -> Result<Directory> {
        self.base.open_directory(&self.path(path), mode)
    }
    fn free_space(&self, path: &str) -> Result<u64> {
        self.base.free_space(&self.path(path))
    }
    fn total_space(&self, path: &str) -> Result<u64> {
        self.base.total_space(&self.path(path))
    }
    fn timestamp(&self, path: &str) -> Result<Timestamp> {
        self.base.timestamp(&self.path(path))
    }
    fn attributes(&self) -> Result<FileSystemAttributes> {
        let mut attributes = self.base.attributes()?;
        let bytes = self.root.len() as i32;
        for value in [
            &mut attributes.directory_path_max,
            &mut attributes.file_path_max,
        ]
        .into_iter()
        .flatten()
        {
            *value = value.saturating_sub(bytes).max(0);
        }
        let utf16 = self.root.encode_utf16().count() as i32;
        for value in [
            &mut attributes.utf16_directory_path_max,
            &mut attributes.utf16_file_path_max,
        ]
        .into_iter()
        .chain(attributes.utf16_operation_paths.iter_mut())
        .flatten()
        {
            *value = value.saturating_sub(utf16).max(0);
        }
        Ok(attributes)
    }
    fn create_file(&self, path: &str, size: i64) -> Result<()> {
        self.base.create_file(&self.path(path), size)
    }
    fn create_directory(&self, path: &str) -> Result<()> {
        self.base.create_directory(&self.path(path))
    }
    fn delete_file(&self, path: &str) -> Result<()> {
        self.base.delete_file(&self.path(path))
    }
    fn delete_directory(&self, path: &str, recursive: bool) -> Result<()> {
        self.base.delete_directory(&self.path(path), recursive)
    }
    fn clean_directory(&self, path: &str) -> Result<()> {
        self.base.clean_directory(&self.path(path))
    }
    fn rename(&self, old: &str, new: &str, directory: bool) -> Result<()> {
        self.base
            .rename(&self.path(old), &self.path(new), directory)
    }
    fn commit(&self) -> Result<()> {
        self.base.commit()
    }
    fn commit_provisionally(&self, counter: i64) -> Result<()> {
        self.base.commit_provisionally(counter)
    }
    fn rollback(&self) -> Result<()> {
        self.base.rollback()
    }
}
