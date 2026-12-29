use crate::*;
pub trait Storage: Send + Sync {
    fn size(&self) -> Result<u64>;
    fn read(&self, offset: i64, destination: &mut [u8]) -> Result<()>;
    fn read_into(&self, offset: i64, mut destination: ReadBuffer<'_>) -> Result<()> {
        destination.with_owned(|bytes| self.read(offset, bytes))
    }
    fn write(&self, offset: i64, source: &[u8]) -> Result<()>;
    fn flush(&self) -> Result<()>;
    fn set_size(&self, size: i64) -> Result<()>;
}
pub struct FileStorage {
    file: Arc<dyn File>,
    cached_size: std::sync::Mutex<Option<u64>>,
}
impl FileStorage {
    pub fn new(file: Arc<dyn File>) -> Self {
        Self {
            file,
            cached_size: std::sync::Mutex::new(None),
        }
    }
    fn range(&self, offset: i64, length: usize) -> Result<()> {
        let o = check_range(offset, length)?;
        if o + length as u64 > self.size()? {
            Err(FsError::OUT_OF_RANGE)
        } else {
            Ok(())
        }
    }
}
impl Storage for FileStorage {
    fn size(&self) -> Result<u64> {
        let mut size = self.cached_size.lock().unwrap();
        if let Some(size) = *size {
            return Ok(size);
        }
        let next = self.file.size()?;
        *size = Some(next);
        Ok(next)
    }
    fn read(&self, offset: i64, destination: &mut [u8]) -> Result<()> {
        self.read_into(offset, ReadBuffer::Owned(destination))
    }
    fn read_into(&self, offset: i64, destination: ReadBuffer<'_>) -> Result<()> {
        if destination.is_empty() {
            return Ok(());
        }
        self.range(offset, destination.len())?;
        self.file.read_into(offset, destination)?;
        Ok(())
    }
    fn write(&self, offset: i64, source: &[u8]) -> Result<()> {
        if source.is_empty() {
            return Ok(());
        }
        self.range(offset, source.len())?;
        self.file.write(offset, source, false)
    }
    fn flush(&self) -> Result<()> {
        self.file.flush()
    }
    fn set_size(&self, size: i64) -> Result<()> {
        *self.cached_size.lock().unwrap() = None;
        self.file.set_size(size)
    }
}

/// Owns a seekable stream. A read performs one stream read and reports a short
/// read after filling the destination prefix.
pub struct StreamStorage<R> {
    read_into: fn(&mut R, ReadBuffer<'_>) -> io::Result<usize>,
    reader: std::sync::Mutex<R>,
    size: u64,
}
impl<R: std::io::Read + std::io::Seek> StreamStorage<R> {
    pub fn new(reader: R) -> Result<Self>
    where
        R: ReadInto,
    {
        let mut storage = Self::from_reader(reader)?;
        storage.read_into = R::read_into;
        Ok(storage)
    }
    /// Preserves arbitrary Read implementations, including mutations on error.
    pub fn from_reader(mut reader: R) -> Result<Self> {
        let position = reader.stream_position()?;
        let size = reader.seek(std::io::SeekFrom::End(0))?;
        reader.seek(std::io::SeekFrom::Start(position))?;
        Ok(Self {
            read_into: |reader, mut destination| destination.with_owned(|bytes| reader.read(bytes)),
            reader: std::sync::Mutex::new(reader),
            size,
        })
    }
}
impl<R: std::io::Read + std::io::Seek + Send> Storage for StreamStorage<R> {
    fn size(&self) -> Result<u64> {
        Ok(self.size)
    }
    fn read(&self, offset: i64, destination: &mut [u8]) -> Result<()> {
        self.read_into(offset, ReadBuffer::Owned(destination))
    }
    fn read_into(&self, offset: i64, destination: ReadBuffer<'_>) -> Result<()> {
        let offset = u64::try_from(offset).map_err(|_| FsError::INVALID_STREAM_OFFSET)?;
        let mut reader = self.reader.lock().unwrap();
        reader.seek(std::io::SeekFrom::Start(offset))?;
        let length = destination.len();
        if (self.read_into)(&mut *reader, destination)? != length {
            return Err(FsError::OUT_OF_RANGE);
        }
        Ok(())
    }
    fn write(&self, offset: i64, _source: &[u8]) -> Result<()> {
        if offset < 0 {
            return Err(FsError::INVALID_STREAM_OFFSET);
        }
        Err(FsError::READ_ONLY_STREAM)
    }
    fn flush(&self) -> Result<()> {
        Ok(())
    }
    fn set_size(&self, _size: i64) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
}

/// Stream view of a content section: reads
/// return the requested count until the end of the stream, even when the
/// section reader stops at an internal block boundary.
pub struct ContentStream<R>(R);
impl<R> ContentStream<R> {
    pub fn new(reader: R) -> Self {
        Self(reader)
    }
}
impl<R: std::io::Read> std::io::Read for ContentStream<R> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let mut filled = 0;
        while filled < destination.len() {
            match self.0.read(&mut destination[filled..]) {
                Ok(0) => break,
                Ok(read) => filled += read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(filled)
    }
}
impl<R: ReadInto> ReadInto for ContentStream<R> {
    fn read_into(&mut self, mut destination: ReadBuffer<'_>) -> io::Result<usize> {
        let mut filled = 0;
        while filled < destination.len() {
            match self.0.read_into(destination.slice(filled..)) {
                Ok(0) => break,
                Ok(read) => filled += read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(filled)
    }
}
impl<R: std::io::Seek> std::io::Seek for ContentStream<R> {
    fn seek(&mut self, position: std::io::SeekFrom) -> io::Result<u64> {
        self.0.seek(position)
    }
}

/// Standard reader for the owned storage used by content parsers. Each reader
/// has its own cursor; the storage synchronizes its underlying seek handle.
pub struct StorageReader {
    storage: Arc<dyn Storage>,
    position: u64,
}
impl StorageReader {
    pub fn new(storage: Arc<dyn Storage>) -> Self {
        Self {
            storage,
            position: 0,
        }
    }
}
impl std::io::Read for StorageReader {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        self.read_into(ReadBuffer::Owned(destination))
    }
}
impl ReadInto for StorageReader {
    fn read_into(&mut self, mut destination: ReadBuffer<'_>) -> io::Result<usize> {
        let size = self.storage.size().map_err(io::Error::other)?;
        let length = destination
            .len()
            .min(size.saturating_sub(self.position) as usize);
        let offset =
            i64::try_from(self.position).map_err(|_| io::Error::other(FsError::OUT_OF_RANGE))?;
        self.storage
            .read_into(offset, destination.slice(..length))
            .map_err(io::Error::other)?;
        self.position += length as u64;
        Ok(length)
    }
}
impl std::io::Seek for StorageReader {
    fn seek(&mut self, seek: std::io::SeekFrom) -> io::Result<u64> {
        let next = match seek {
            std::io::SeekFrom::Start(position) => i128::from(position),
            std::io::SeekFrom::Current(offset) => i128::from(self.position) + i128::from(offset),
            std::io::SeekFrom::End(offset) => {
                i128::from(self.storage.size().map_err(io::Error::other)?) + i128::from(offset)
            }
        };
        if !(0..=i128::from(i64::MAX)).contains(&next) {
            return Err(io::Error::other(FsError::OUT_OF_RANGE));
        }
        self.position = next as u64;
        Ok(self.position)
    }
}

/// VFS per-process RomFS ownership. Replacing a source closes the old stream,
/// including reads from existing service handles; their cached size survives.
/// A read captures its backing under the revocation lock and finishes even if
/// replacement occurs during that read. Later reads observe the closed source.
#[derive(Default)]
pub struct ProcessRomFs {
    sources: std::sync::Mutex<std::collections::HashMap<u64, Arc<ProcessSource>>>,
}
impl ProcessRomFs {
    pub fn set<R: ReadInto + std::io::Seek + Send + 'static>(
        &self,
        pid: u64,
        reader: R,
    ) -> Result<()> {
        self.set_storage(pid, StreamStorage::new(reader)?)
    }
    fn set_storage<R: std::io::Read + std::io::Seek + Send + 'static>(
        &self,
        pid: u64,
        storage: StreamStorage<R>,
    ) -> Result<()> {
        let next = Arc::new(ProcessSource {
            size: storage.size()?,
            storage: std::sync::Mutex::new(Some(Arc::new(storage))),
        });
        let old = { self.sources.lock().unwrap().insert(pid, next) };
        if let Some(old) = old {
            old.close();
        }
        Ok(())
    }
    pub fn get(&self, pid: u64) -> Option<Arc<dyn Storage>> {
        self.sources
            .lock()
            .unwrap()
            .get(&pid)
            .cloned()
            .map(|x| x as Arc<dyn Storage>)
    }
    pub fn remove(&self, pid: u64) {
        let old = { self.sources.lock().unwrap().remove(&pid) };
        if let Some(old) = old {
            old.close();
        }
    }
}
impl Drop for ProcessRomFs {
    fn drop(&mut self) {
        for source in self.sources.get_mut().unwrap().values() {
            source.close();
        }
    }
}
struct ProcessSource {
    size: u64,
    storage: std::sync::Mutex<Option<Arc<dyn Storage>>>,
}
impl ProcessSource {
    fn close(&self) {
        let storage = { self.storage.lock().unwrap().take() };
        drop(storage);
    }
}
impl ProcessSource {
    fn operation(&self) -> Result<Arc<dyn Storage>> {
        self.storage
            .lock()
            .unwrap()
            .as_ref()
            .cloned()
            .ok_or(FsError::CLOSED_STREAM)
    }
}
impl Storage for ProcessSource {
    fn size(&self) -> Result<u64> {
        Ok(self.size)
    }
    fn read(&self, offset: i64, destination: &mut [u8]) -> Result<()> {
        self.operation()?.read(offset, destination)
    }
    fn read_into(&self, offset: i64, destination: ReadBuffer<'_>) -> Result<()> {
        self.operation()?.read_into(offset, destination)
    }
    fn write(&self, offset: i64, source: &[u8]) -> Result<()> {
        self.operation()?.write(offset, source)
    }
    fn flush(&self) -> Result<()> {
        self.operation()?.flush()
    }
    fn set_size(&self, _size: i64) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
}
