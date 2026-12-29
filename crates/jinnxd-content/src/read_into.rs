//! Read destinations that can publish owned bytes without borrowing guest memory.
use std::{
    fs::File,
    io::{self, Read},
    ops::{Bound, RangeBounds},
};

/// Operations on an acquired output. Implementations retain their backing for
/// the borrow and validate each range before accessing it.
pub trait ReadTarget {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn read(&self, offset: usize, bytes: &mut [u8]) -> io::Result<()>;
    fn write(&mut self, offset: usize, bytes: &[u8]) -> io::Result<()>;
    fn fill(&mut self, offset: usize, length: usize, value: u8) -> io::Result<()>;
    fn read_file(&mut self, offset: usize, length: usize, file: &mut File) -> io::Result<usize>;
    /// Only exclusively owned bytes may be exposed. Concurrently accessible
    /// guest storage must return None.
    fn owned_bytes(&mut self) -> Option<&mut [u8]> {
        None
    }
}

pub enum ReadBuffer<'a> {
    Owned(&'a mut [u8]),
    Target {
        target: &'a mut dyn ReadTarget,
        offset: usize,
        length: usize,
    },
}
impl<'a> ReadBuffer<'a> {
    pub fn new(target: &'a mut dyn ReadTarget) -> Self {
        let length = target.len();
        Self::Target {
            target,
            offset: 0,
            length,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(bytes) => bytes.len(),
            Self::Target { length, .. } => *length,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn slice(&mut self, range: impl RangeBounds<usize>) -> ReadBuffer<'_> {
        let start = match range.start_bound() {
            Bound::Included(&n) => n,
            Bound::Excluded(&n) => n.checked_add(1).unwrap(),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&n) => n.checked_add(1).unwrap(),
            Bound::Excluded(&n) => n,
            Bound::Unbounded => self.len(),
        };
        assert!(start <= end && end <= self.len());
        match self {
            Self::Owned(bytes) => ReadBuffer::Owned(&mut bytes[start..end]),
            Self::Target { target, offset, .. } => ReadBuffer::Target {
                target: &mut **target,
                offset: *offset + start,
                length: end - start,
            },
        }
    }
    pub fn read(&self, bytes: &mut [u8]) -> io::Result<()> {
        assert_eq!(bytes.len(), self.len());
        match self {
            Self::Owned(source) => {
                bytes.copy_from_slice(source);
                Ok(())
            }
            Self::Target { target, offset, .. } => target.read(*offset, bytes),
        }
    }
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        assert_eq!(bytes.len(), self.len());
        match self {
            Self::Owned(output) => {
                output.copy_from_slice(bytes);
                Ok(())
            }
            Self::Target { target, offset, .. } => target.write(*offset, bytes),
        }
    }
    pub fn fill(&mut self, value: u8) -> io::Result<()> {
        match self {
            Self::Owned(bytes) => {
                bytes.fill(value);
                Ok(())
            }
            Self::Target {
                target,
                offset,
                length,
            } => target.fill(*offset, *length, value),
        }
    }
    pub fn read_file(&mut self, file: &mut File) -> io::Result<usize> {
        match self {
            Self::Owned(bytes) => file.read(bytes),
            Self::Target {
                target,
                offset,
                length,
            } => target.read_file(*offset, *length, file),
        }
    }
    pub fn owned_bytes(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Owned(bytes) => Some(bytes),
            Self::Target {
                target,
                offset,
                length,
            } => target
                .owned_bytes()
                .map(|bytes| &mut bytes[*offset..*offset + *length]),
        }
    }
    /// Preserves the complete mutation contract of an arbitrary slice reader,
    /// including writes made before an error or beyond its returned count.
    pub fn with_owned<T, E: From<io::Error>>(
        &mut self,
        read: impl FnOnce(&mut [u8]) -> Result<T, E>,
    ) -> Result<T, E> {
        if let Some(bytes) = self.owned_bytes() {
            return read(bytes);
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(self.len())
            .map_err(io::Error::other)?;
        bytes.resize(self.len(), 0);
        self.read(&mut bytes)?;
        let result = read(&mut bytes);
        self.write(&bytes)?;
        result
    }
}

/// A stream read into an acquired output, with the same cursor and short-read
/// contract as Read. Implementations publish owned decoded bytes or use native I/O.
pub trait ReadInto: Read {
    fn read_into(&mut self, mut destination: ReadBuffer<'_>) -> io::Result<usize> {
        destination.with_owned(|bytes| self.read(bytes))
    }
    fn read_exact_into(&mut self, mut destination: ReadBuffer<'_>) -> io::Result<()> {
        let mut filled = 0;
        while filled < destination.len() {
            match self.read_into(destination.slice(filled..)) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(count) => filled += count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}
impl ReadInto for File {
    fn read_into(&mut self, mut destination: ReadBuffer<'_>) -> io::Result<usize> {
        destination.read_file(self)
    }
}
impl<T: ReadInto + ?Sized> ReadInto for Box<T> {
    fn read_into(&mut self, destination: ReadBuffer<'_>) -> io::Result<usize> {
        (**self).read_into(destination)
    }
}
impl<T: ReadInto + ?Sized> ReadInto for &mut T {
    fn read_into(&mut self, destination: ReadBuffer<'_>) -> io::Result<usize> {
        (**self).read_into(destination)
    }
}
impl<T: AsRef<[u8]>> ReadInto for io::Cursor<T> {
    fn read_into(&mut self, mut destination: ReadBuffer<'_>) -> io::Result<usize> {
        let start = self.position().min(self.get_ref().as_ref().len() as u64) as usize;
        let bytes = &self.get_ref().as_ref()[start..];
        let count = destination.len().min(bytes.len());
        destination.slice(..count).write(&bytes[..count])?;
        self.set_position(self.position() + count as u64);
        Ok(count)
    }
}
