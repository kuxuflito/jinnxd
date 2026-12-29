//! Reading and writing the files of a mounted save.
use super::{ByteCount, Fault};
use jinnxd_filesystem::{DirectoryMode, EntryType, FileSystem, OpenMode};
use std::{collections::HashMap, io::Write};

/// Files copied per read or write.
pub(super) const CHUNK: usize = 81920;
const DIRECTORY_BATCH: usize = 32;

/// A file or folder of a save, at a path relative to the save's root.
pub(super) struct TreeEntry {
    pub(super) path: String,
    pub(super) folder: bool,
    pub(super) size: u64,
}

/// The CRC-32 of each file written, by path.
pub(super) type Written = HashMap<String, u32>;

fn absolute(path: &str) -> String {
    format!("/{path}")
}

/// Every file and folder of the save, each folder before its contents, names
/// in byte order.
pub(super) fn tree(save: &dyn FileSystem) -> Result<Vec<TreeEntry>, Fault> {
    let mut entries = Vec::new();
    list(save, "", &mut entries)?;
    Ok(entries)
}

fn list(save: &dyn FileSystem, relative: &str, entries: &mut Vec<TreeEntry>) -> Result<(), Fault> {
    let mut directory = save.open_directory(&absolute(relative), DirectoryMode::ALL)?;
    let mut read = Vec::new();
    loop {
        let batch = directory.read(DIRECTORY_BATCH)?;
        if batch.is_empty() {
            break;
        }
        read.extend(batch);
    }
    read.sort_by(|a, b| a.name.cmp(&b.name));
    for entry in read {
        let name = String::from_utf8(entry.name)
            .map_err(|_| Fault::Invalid("a save entry name is not UTF-8".into()))?;
        let path = if relative.is_empty() {
            name
        } else {
            format!("{relative}/{name}")
        };
        let folder = entry.kind == EntryType::Directory;
        entries.push(TreeEntry {
            path: path.clone(),
            folder,
            size: if folder { 0 } else { entry.size },
        });
        if folder {
            list(save, &path, entries)?;
        }
    }
    Ok(())
}

/// Copies one file of the save to `output`.
pub(super) fn copy_out(
    save: &dyn FileSystem,
    path: &str,
    size: u64,
    output: &mut dyn Write,
    mut bytes: Option<&mut ByteCount<'_, '_>>,
) -> Result<(), Fault> {
    let file = save.open_file(&absolute(path), OpenMode::READ)?;
    let mut buffer = vec![0; CHUNK];
    let mut offset = 0;
    while offset < size {
        let chunk = (size - offset).min(CHUNK as u64) as usize;
        let read = file.read(offset as i64, &mut buffer[..chunk])?;
        if read == 0 {
            return Err(Fault::Invalid(format!("\"{path}\" ended early")));
        }
        output.write_all(&buffer[..read])?;
        offset += read as u64;
        if let Some(bytes) = bytes.as_deref_mut() {
            bytes.add(read)?;
        }
    }
    Ok(())
}

/// Creates each missing folder of `segments`.
pub(super) fn ensure_folder(save: &dyn FileSystem, segments: &[String]) -> Result<(), Fault> {
    for end in 1..=segments.len() {
        let path = absolute(&segments[..end].join("/"));
        match save.entry_type(&path) {
            Ok(EntryType::Directory) => {}
            Ok(EntryType::File) => {
                return Err(Fault::Invalid(format!("\"{path}\" is a file and a folder")));
            }
            Err(_) => save.create_directory(&path)?,
        }
    }
    Ok(())
}

/// Creates a file of `length` bytes and writes `input` into it. Fails when the
/// input is longer or shorter than `length`, or longer than `budget`, the bytes
/// left for the whole source. Returns the CRC-32 of what was written.
pub(super) fn copy_in(
    save: &dyn FileSystem,
    path: &str,
    length: u64,
    input: &mut dyn std::io::Read,
    budget: &mut u64,
    mut bytes: Option<&mut ByteCount<'_, '_>>,
) -> Result<u32, Fault> {
    let target = absolute(path);
    let length_i64 =
        i64::try_from(length).map_err(|_| Fault::Limit(format!("\"{path}\" is too large")))?;
    save.create_file(&target, length_i64)?;
    let file = save.open_file(&target, OpenMode::WRITE)?;
    let mut crc = crc32fast::Hasher::new();
    let mut buffer = vec![0; CHUNK];
    let mut written = 0;
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        written += read as u64;
        // A zip's entries can be larger than they declare; a folder's files
        // can grow while they are copied.
        if written > length || read as u64 > *budget {
            return Err(Fault::Limit(format!(
                "\"{path}\" is larger than it declared or over the limit"
            )));
        }
        *budget -= read as u64;
        file.write((written - read as u64) as i64, &buffer[..read], false)?;
        crc.update(&buffer[..read]);
        if let Some(bytes) = bytes.as_deref_mut() {
            bytes.add(read)?;
        }
    }
    file.flush()?;
    if written != length {
        return Err(Fault::Invalid(format!(
            "\"{path}\" is shorter than it declared"
        )));
    }
    Ok(crc.finalize())
}

/// Checks that the save holds exactly the files of `written`, each with its CRC.
pub(super) fn verify(save: &dyn FileSystem, written: &Written) -> Result<(), Fault> {
    let files = tree(save)?
        .into_iter()
        .filter(|entry| !entry.folder)
        .collect::<Vec<_>>();
    if files.len() != written.len() {
        return Err(Fault::Invalid(format!(
            "the save holds {} files, not {}",
            files.len(),
            written.len()
        )));
    }
    for file in files {
        let expected = written
            .get(&file.path)
            .ok_or_else(|| Fault::Invalid(format!("\"{}\" wasn't written", file.path)))?;
        let mut crc = CrcWriter(crc32fast::Hasher::new());
        copy_out(save, &file.path, file.size, &mut crc, None)?;
        if crc.0.finalize() != *expected {
            return Err(Fault::Invalid(format!(
                "\"{}\" doesn't read back as written",
                file.path
            )));
        }
    }
    Ok(())
}

/// A writer that only computes a CRC-32.
struct CrcWriter(crc32fast::Hasher);
impl Write for CrcWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
