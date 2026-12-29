use super::*;
use jinnxd_filesystem::OpenMode;

pub(super) fn name(bytes: &[u8], directory: bool) -> Result<&str, Error> {
    let end = bytes
        .iter()
        .position(|&value| value == 0)
        .ok_or_else(|| error(1))?;
    if end == 0
        || !bytes[..end].iter().all(|b| {
            b.is_ascii_alphanumeric() || *b == b'_' || *b == if directory { b'-' } else { b'.' }
        })
        || (!directory && bytes[end - 1] == b'.')
    {
        return Err(error(1));
    }
    Ok(std::str::from_utf8(&bytes[..end]).unwrap())
}
pub(super) fn read(
    owner: &BcatServices,
    application: u64,
    directory: Option<&str>,
    allow_missing: bool,
) -> Result<Vec<Vec<u8>>, Error> {
    let mount = owner.mount(application)?;
    let path = directory.map_or_else(
        || "/directories.meta".to_owned(),
        |name| format!("/directories/{name}/files.meta"),
    );
    let file = match mount.filesystem.open_file(&path, OpenMode::READ) {
        Ok(file) => file,
        Err(FsError::PATH_NOT_FOUND) => {
            return if allow_missing {
                Ok(Vec::new())
            } else {
                Err(error(2))
            };
        }
        Err(error) => return Err(error.into()),
    };
    let mut header = [0; 4];
    if file.read(0, &mut header)? != 4 || i32::from_le_bytes(header) != 1 {
        return Err(error(204));
    }
    let size = if directory.is_some() { 128 } else { 64 };
    let mut bytes = vec![0; size * 100];
    let count = file.read(4, &mut bytes)? / size;
    Ok(bytes[..count * size]
        .chunks_exact(size)
        .map(<[u8]>::to_vec)
        .collect())
}
pub(super) fn terminated(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes
        .iter()
        .position(|&value| value == 0)
        .unwrap_or(bytes.len())]
}
