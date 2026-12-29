use jinnxd_filesystem::FsError;

pub(super) fn is_windows_drive(path: &[u8]) -> bool {
    // The drive test has no lower bound and accepts '0:' and '?:'.
    path.len() >= 2 && path[0] & 0xdf <= b'Z' && path[1] == b':'
}

/// Validate only the Windows prefix shared by save-root and rights path policies.
/// A UNC path without a host separator leaves the prefix length zero.
pub(super) fn windows_prefix_len(path: &[u8]) -> jinnxd_filesystem::Result<usize> {
    let separator = |byte: u8| b"/\\".contains(&byte);
    if is_windows_drive(path) {
        let end = path[2..]
            .iter()
            .position(|&byte| separator(byte))
            .map_or(path.len(), |offset| offset + 2);
        if path[2..end].iter().any(|byte| b":*?<>|".contains(byte)) {
            return Err(FsError::fs(6004));
        }
        return Ok(end);
    }
    if (path.starts_with(b"\\\\?") || path.starts_with(b"\\\\."))
        && path.get(3).is_some_and(|&byte| separator(byte))
    {
        return Ok(if is_windows_drive(&path[4..]) { 6 } else { 3 });
    }
    if !path.starts_with(b"\\\\") {
        return Ok(0);
    }
    if path.get(2).is_some_and(|&byte| separator(byte)) {
        return Err(FsError::INVALID_PATH);
    }
    let Some(host_end) = path[2..]
        .iter()
        .position(|&byte| separator(byte))
        .map(|offset| offset + 2)
    else {
        return Ok(0);
    };
    let share_start = host_end + 1;
    // Check the next separator before validating the hostname.
    if path.get(share_start).is_some_and(|&byte| separator(byte)) {
        return Err(FsError::INVALID_PATH);
    }
    let host = &path[2..host_end];
    if host == b".." {
        return Err(FsError::INVALID_PATH);
    }
    if host.iter().any(|byte| b":*<>|$".contains(byte)) {
        return Err(FsError::fs(6004));
    }
    if share_start == path.len() {
        return Err(FsError::INVALID_PATH);
    }
    let share_end = path[share_start..]
        .iter()
        .position(|&byte| separator(byte))
        .map_or(path.len(), |offset| offset + share_start);
    let share = &path[share_start..share_end];
    if matches!(share, b"." | b"..") {
        return Err(FsError::INVALID_PATH);
    }
    if share.iter().any(|byte| b":*?<>|".contains(byte)) {
        return Err(FsError::fs(6004));
    }
    Ok(share_end)
}
