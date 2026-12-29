//! Host facts the storage browser offers as places.

/// The effective user's account name from the password database, so `USER`
/// is not needed. `None` when the user has no entry.
#[cfg(unix)]
#[expect(unsafe_code, reason = "the password database call")]
pub fn account_name() -> Option<String> {
    let mut buffer = vec![0 as libc::c_char; 1024];
    loop {
        // SAFETY: passwd is plain data that getpwuid_r fills in.
        let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
        let mut found = std::ptr::null_mut();
        // SAFETY: entry, buffer and found outlive the call, and the length
        // is the buffer's.
        let status = unsafe {
            libc::getpwuid_r(
                libc::geteuid(),
                &mut entry,
                buffer.as_mut_ptr(),
                buffer.len(),
                &mut found,
            )
        };
        if status == libc::ERANGE && buffer.len() < 1 << 20 {
            buffer.resize(buffer.len() * 2, 0);
            continue;
        }
        if status != 0 || found.is_null() || entry.pw_name.is_null() {
            return None;
        }
        // SAFETY: on success pw_name points at a terminated string in buffer.
        let name = unsafe { std::ffi::CStr::from_ptr(entry.pw_name) };
        return Some(name.to_string_lossy().into_owned()).filter(|name| !name.is_empty());
    }
}

/// The drive roots, `C:\` and so on, from the system's drive mask, without
/// probing each letter.
#[cfg(windows)]
#[expect(unsafe_code, reason = "the logical drives call")]
pub fn logical_drives() -> Vec<std::path::PathBuf> {
    // SAFETY: GetLogicalDrives takes no arguments and returns a mask.
    let drives = unsafe { windows_sys::Win32::Storage::FileSystem::GetLogicalDrives() };
    (0..26u8)
        .filter(|drive| drives & (1 << drive) != 0)
        .map(|drive| format!("{}:\\", (b'A' + drive) as char).into())
        .collect()
}

/// The user's pictures folder: `XDG_PICTURES_DIR` when absolute, else its
/// line in `user-dirs.dirs`, else `Pictures` in home. It may not exist.
/// `None` without a home folder.
#[cfg(unix)]
pub fn pictures_folder() -> Option<std::path::PathBuf> {
    const KEY: &str = "XDG_PICTURES_DIR";
    let home = std::env::home_dir()?;
    if let Some(folder) = std::env::var_os(KEY).map(std::path::PathBuf::from)
        && folder.is_absolute()
    {
        return Some(folder);
    }
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .map(std::path::PathBuf::from)
        .filter(|config| config.is_absolute())
        .unwrap_or_else(|| home.join(".config"));
    std::fs::read_to_string(config.join("user-dirs.dirs"))
        .ok()
        .and_then(|dirs| user_dirs_entry(&dirs, KEY, &home))
        .or_else(|| Some(home.join("Pictures")))
}

/// The folder `key` names in a `user-dirs.dirs` file: the first line
/// `key="$HOME/…"` or `key="/…"`, with spaces allowed around `=`.
#[cfg(unix)]
fn user_dirs_entry(dirs: &str, key: &str, home: &std::path::Path) -> Option<std::path::PathBuf> {
    dirs.lines().find_map(|line| {
        let value = line.trim_start().strip_prefix(key)?.trim_start();
        let value = value.strip_prefix('=')?.trim_start().strip_prefix('"')?;
        let (relative, value) = match value.strip_prefix("$HOME/") {
            Some(value) => (true, value),
            None if value.starts_with('/') => (false, value),
            None => return None,
        };
        let path = &value[..value.find('"').filter(|&end| end > 0)?];
        Some(if relative {
            home.join(path)
        } else {
            path.into()
        })
    })
}

/// The user's pictures folder: the Pictures known folder, without checking
/// that it exists.
#[cfg(windows)]
#[expect(unsafe_code, reason = "the known folder call")]
pub fn pictures_folder() -> Option<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::{
        System::Com::CoTaskMemFree,
        UI::Shell::{FOLDERID_Pictures, KF_FLAG_DONT_VERIFY, SHGetKnownFolderPath},
    };
    let mut path = std::ptr::null_mut();
    // SAFETY: the folder id and the out pointer outlive the call; a null
    // token names the calling user.
    let status = unsafe {
        SHGetKnownFolderPath(
            &FOLDERID_Pictures,
            KF_FLAG_DONT_VERIFY as _,
            std::ptr::null_mut(),
            &mut path,
        )
    };
    let folder = (status >= 0 && !path.is_null()).then(|| {
        // SAFETY: on success path is a terminated wide string.
        let length = (0..)
            .take_while(|&at| unsafe { *path.add(at) } != 0)
            .count();
        // SAFETY: the string has `length` units before its terminator.
        let wide = unsafe { std::slice::from_raw_parts(path, length) };
        std::ffi::OsString::from_wide(wide).into()
    });
    // SAFETY: the shell allocated path with the COM allocator; null is allowed.
    unsafe { CoTaskMemFree(path.cast()) };
    folder
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn user_dirs_lines_name_a_folder_under_home_or_an_absolute_one() {
        let home = Path::new("/home/player");
        let dirs = "# written by xdg-user-dirs-update\n\
            XDG_DESKTOP_DIR=\"$HOME/Desktop\"\n\
            XDG_PICTURES_DIR=\"Pictures\"\n  \
            XDG_PICTURES_DIR = \"$HOME/Bilder\"\n";
        assert_eq!(
            user_dirs_entry(dirs, "XDG_PICTURES_DIR", home),
            Some(home.join("Bilder"))
        );
        assert_eq!(
            user_dirs_entry("XDG_PICTURES_DIR=\"/data/pics\"", "XDG_PICTURES_DIR", home),
            Some("/data/pics".into())
        );
        assert_eq!(
            user_dirs_entry("XDG_PICTURES_DIR=\"$HOME\"", "XDG_PICTURES_DIR", home),
            None
        );
    }
}
