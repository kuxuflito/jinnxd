use super::super::windows_path::{is_windows_drive as drive, windows_prefix_len};
use super::super::wire::path;
use super::*;

impl SaveServices {
    pub(super) fn root_command(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        // Read the fixed path before requiring the base proxy.
        let path = if context.command_id == 1002 {
            Some(path(context, 0)?)
        } else {
            None
        };
        let _base = self.enter()?;
        if !self.program.has((1 << 25) | (1 << 62)) {
            return Ok(fs_error(FsError::fs(6400)));
        }
        if let Some(path) = path {
            if let Err(error) = validate_root(&path) {
                return Ok(fs_error(error));
            }
            // Empty input normalizes to '.', so every successful Set publishes
            // a nonempty root. Only its presence is used.
            *self.debug_root.lock().unwrap() = true;
        } else {
            *self.debug_root.lock().unwrap() = false;
        }
        Ok(ServiceReply::default())
    }
    pub(super) fn emulated_user_root(&self, space: u8) -> bool {
        space == 1 && *self.debug_root.lock().unwrap()
    }
    pub(super) fn read_backend_extra(
        &self,
        space: u8,
        id: u64,
        kind: u8,
    ) -> jinnxd_filesystem::Result<ExtraData> {
        if self.emulated_user_root(space) {
            // Extra-data lookup returns before opening any
            // target-manager filesystem, even in permission callbacks.
            Ok(ExtraData::default())
        } else {
            self.repository.read_extra_data(space, id, kind)
        }
    }
}

// This command only consumes normalization's result and nonempty-root state.
// Validate Windows, relative and empty paths without constructing
// an unused normalized path or exposing a general path-normalization API.
fn validate_root(input: &[u8]) -> jinnxd_filesystem::Result<()> {
    if input.is_empty() {
        return Ok(());
    }
    std::str::from_utf8(input).map_err(|_| FsError::INVALID_PATH)?;
    let invalid = |byte: u8| b":*?<>|".contains(&byte);
    let separator = |byte: u8| matches!(byte, b'/' | b'\\');
    let mut path = input.to_vec();
    if let Some(index) = path.windows(4).position(|window| window == b":///") {
        path[index + 2..index + 4].fill(b'\\');
    }
    if path.starts_with(b"@Host://") {
        path[6..8].fill(b'\\');
    }
    if path.starts_with(b"//") {
        path[..2].fill(b'\\');
    }
    // Validate mount-name syntax before rejecting mounted paths.
    for (index, &byte) in path.iter().take(16).enumerate() {
        if separator(byte) {
            break;
        }
        if byte == b':' {
            if index >= 2 {
                if path[..index].iter().any(|byte| b"*?<>|".contains(byte)) {
                    return Err(FsError::fs(6004));
                }
                return Err(FsError::INVALID_PATH);
            }
            break;
        }
    }
    let mut rest = path.as_slice();
    let current = rest[0] == b'.' && (rest.len() == 1 || separator(rest[1]));
    let windows = drive(rest) || rest.starts_with(b"\\\\");
    let relative = rest[0] != b'/' && !current && !windows;
    if relative && invalid(rest[0]) {
        return Err(FsError::INVALID_PATH);
    }
    if current {
        rest = &rest[1..];
        if rest.is_empty() {
            return Ok(());
        }
    } else if rest.starts_with(b"..") {
        return Err(FsError::fs(6006));
    }
    let prefix_length = windows_prefix_len(rest)?;
    rest = &rest[prefix_length..];
    let windows_prefix = prefix_length != 0;
    if current && windows_prefix {
        return Err(FsError::INVALID_PATH);
    }
    // After a DOS drive prefix the basic remainder must still be rooted.
    // Ordinary drive parsing already consumes the full nonseparator prefix.
    if windows_prefix && rest.first().is_some_and(|&byte| !separator(byte)) {
        return Err(FsError::INVALID_PATH);
    }
    let mut depth = 0usize;
    for component in rest.split(|&byte| separator(byte)) {
        if component.iter().any(|&byte| invalid(byte)) {
            return Err(FsError::fs(6004));
        }
        match component {
            b"" | b"." => {}
            b".." if depth == 0 && !windows_prefix => return Err(FsError::fs(6006)),
            b".." => depth = depth.saturating_sub(1),
            _ => depth += 1,
        }
    }
    Ok(())
}
