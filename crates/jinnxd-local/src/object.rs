use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fmt,
    fs::{self, File},
    io::{self, Read, Write},
    path::Path,
    str::FromStr,
};
use tempfile::NamedTempFile;

const COPY_BUFFER_BYTES: usize = 64 * 1024;

/// The SHA-256 of a library object, in lowercase hexadecimal.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(try_from = "String", into = "String")]
pub struct ObjectId(String);

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("expected a lowercase SHA-256 digest")]
pub struct ParseObjectId;

impl ObjectId {
    pub fn digest(bytes: &[u8]) -> Self {
        Self::from_digest(&Sha256::digest(bytes))
    }

    fn from_digest(bytes: &[u8]) -> Self {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut encoded = String::with_capacity(2 * bytes.len());
        for &byte in bytes {
            encoded.push(char::from(HEX[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX[usize::from(byte & 0xf)]));
        }
        Self(encoded)
    }
}

impl FromStr for ObjectId {
    type Err = ParseObjectId;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        value.to_owned().try_into()
    }
}

impl TryFrom<String> for ObjectId {
    type Error = ParseObjectId;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        if value.len() == 64
            && value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            Ok(Self(value))
        } else {
            Err(ParseObjectId)
        }
    }
}

impl From<ObjectId> for String {
    fn from(value: ObjectId) -> Self {
        value.0
    }
}

impl fmt::Display for ObjectId {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(output)
    }
}

/// The byte identity and length of a stored object.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Object {
    pub id: ObjectId,
    pub length: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum ObjectError {
    #[error("object storage: {0}")]
    Io(#[from] io::Error),
    #[error("object length does not match the declared length {0}")]
    Length(u64),
    #[error("object digest does not match {0}")]
    Digest(ObjectId),
}

/// An object whose bytes have been written and synced on the destination filesystem.
#[derive(Debug)]
pub struct StagedObject {
    file: NamedTempFile,
    object: Object,
}

impl StagedObject {
    /// Copies exactly `length` bytes. A short or oversized source leaves no object.
    pub fn copy(
        directory: &Path,
        suffix: &str,
        mut source: impl Read,
        length: u64,
    ) -> Result<Self, ObjectError> {
        fs::create_dir_all(directory)?;
        let mut file = tempfile::Builder::new()
            .prefix(".object-")
            .suffix(suffix)
            .tempfile_in(directory)?;
        let mut hash = Sha256::new();
        let mut remaining = length;
        let mut buffer = [0; COPY_BUFFER_BYTES];
        while remaining != 0 {
            let capacity = remaining.min(COPY_BUFFER_BYTES as u64) as usize;
            let count = source.read(&mut buffer[..capacity])?;
            if count == 0 {
                return Err(ObjectError::Length(length));
            }
            file.write_all(&buffer[..count])?;
            hash.update(&buffer[..count]);
            remaining -= count as u64;
        }
        if source.read(&mut buffer[..1])? != 0 {
            return Err(ObjectError::Length(length));
        }
        file.as_file().sync_all()?;
        let object = Object {
            id: ObjectId::from_digest(&hash.finalize()),
            length,
        };
        Ok(Self { file, object })
    }

    pub fn path(&self) -> &Path {
        self.file.path()
    }

    pub fn object(&self) -> &Object {
        &self.object
    }

    pub fn verify(&self, expected: &Object) -> Result<(), ObjectError> {
        if self.object.length != expected.length {
            return Err(ObjectError::Length(expected.length));
        }
        if self.object.id != expected.id {
            return Err(ObjectError::Digest(expected.id.clone()));
        }
        Ok(())
    }

    /// Publishes the staged bytes atomically. A concurrent copy can win only
    /// when the destination contains the same bytes.
    pub fn publish(self, destination: &Path) -> Result<(), ObjectError> {
        match self.file.persist_noclobber(destination) {
            Ok(_) => sync_parent(destination)?,
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
                self.object.verify_file(destination)?;
                sync_parent(destination)?;
            }
            Err(error) => return Err(error.error.into()),
        }
        Ok(())
    }

    pub(crate) fn replace(self, destination: &Path) -> Result<(), ObjectError> {
        self.file
            .persist(destination)
            .map_err(|error| error.error)?;
        Ok(sync_parent(destination)?)
    }
}

impl Object {
    /// Hashes the whole file and checks that its length did not change while it was read.
    pub fn inspect(path: &Path) -> Result<Self, ObjectError> {
        Self::inspect_while(path, || Ok(()))
    }

    /// Hashes a local file like [`Self::inspect`], calling `check` before each
    /// read and stopping with its error.
    pub fn inspect_while(
        path: &Path,
        check: impl Fn() -> io::Result<()>,
    ) -> Result<Self, ObjectError> {
        check()?;
        let mut file = File::open(path)?;
        let declared = file.metadata()?.len();
        let mut hash = Sha256::new();
        let mut buffer = [0; COPY_BUFFER_BYTES];
        let mut length = 0;
        loop {
            check()?;
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            length += count as u64;
            if length > declared {
                return Err(ObjectError::Length(declared));
            }
            hash.update(&buffer[..count]);
        }
        if length != declared {
            return Err(ObjectError::Length(declared));
        }
        Ok(Self {
            id: ObjectId::from_digest(&hash.finalize()),
            length,
        })
    }

    /// Checks a retained object before reusing it.
    pub fn verify_file(&self, path: &Path) -> Result<(), ObjectError> {
        let actual = Self::inspect(path)?;
        if actual.length != self.length {
            return Err(ObjectError::Length(self.length));
        }
        if self.id != actual.id {
            return Err(ObjectError::Digest(self.id.clone()));
        }
        Ok(())
    }
}

fn sync_parent(
    #[cfg_attr(
        not(unix),
        expect(unused_variables, reason = "directory sync is Unix-only")
    )]
    path: &Path,
) -> io::Result<()> {
    #[cfg(unix)]
    File::open(
        path.parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new(".")),
    )?
    .sync_all()?;
    Ok(())
}
