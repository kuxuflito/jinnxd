use crate::{CatalogError, Result};
use jinnxd_content::keys::{DerivationDiagnostic, KeyDiagnostic, KeyMode, KeySet};
use std::{
    fs,
    io::{self, Read, Seek},
    path::{Path, PathBuf},
};
use zeroize::Zeroizing;
const FILENAMES: [&str; 4] = ["prod.keys", "dev.keys", "console.keys", "title.keys"];
const MAX_KEY_BYTES: usize = 4 << 20;

pub struct KeyDiscovery {
    user: Option<PathBuf>,
    local: PathBuf,
}
#[derive(Debug, Default)]
pub struct KeyLoadReport {
    pub files: Vec<PathBuf>,
    pub diagnostics: Vec<(PathBuf, KeyDiagnostic)>,
    pub derivation: Vec<DerivationDiagnostic>,
}
impl KeyDiscovery {
    pub fn new(user_profile_keys: Option<PathBuf>, local_keys: PathBuf) -> Self {
        Self {
            user: user_profile_keys,
            local: local_keys,
        }
    }
    /// Local files override user-profile files individually. Reload mutates the
    /// existing key set, retaining keys whose files are absent on a later reload.
    pub fn reload(&self, keys: &mut KeySet) -> Result<KeyLoadReport> {
        let mut report = KeyLoadReport::default();
        let original_mode = keys.mode();
        for name in FILENAMES {
            let local = self.local.join(name);
            let path = if local.is_file() {
                Some(local)
            } else {
                self.user
                    .as_ref()
                    .map(|p| p.join(name))
                    .filter(|p| p.is_file())
            };
            let Some(path) = path else { continue };
            keys.set_mode(match name {
                "dev.keys" => KeyMode::Development,
                "prod.keys" => KeyMode::Production,
                _ => original_mode,
            });
            let text = read_key_text(&path)?;
            let diagnostics = if name == "title.keys" {
                keys.read_titles(&text, MAX_KEY_BYTES)?
            } else {
                keys.read_main(&text, MAX_KEY_BYTES)?
            };
            report
                .diagnostics
                .extend(diagnostics.into_iter().map(|d| (path.clone(), d)));
            report.files.push(path);
        }
        keys.set_mode(original_mode);
        report.derivation = keys.derive_all_keys();
        Ok(report)
    }
}
/// An explicit main-key file replaces main-key discovery; local title keys
/// remain available.
pub fn load_keys_file(path: &Path, system: &Path, keys: &mut KeySet) -> Result<KeyLoadReport> {
    let mut report = KeyLoadReport::default();
    let text = read_key_text(path)?;
    report.diagnostics.extend(
        keys.read_main(&text, MAX_KEY_BYTES)?
            .into_iter()
            .map(|item| (path.to_owned(), item)),
    );
    report.files.push(path.to_owned());
    report.derivation = keys.derive_all_keys();
    let titles = system.join("title.keys");
    if titles.is_file() {
        let text = read_key_text(&titles)?;
        report.diagnostics.extend(
            keys.read_titles(&text, MAX_KEY_BYTES)?
                .into_iter()
                .map(|item| (titles.clone(), item)),
        );
        report.files.push(titles);
    }
    Ok(report)
}
fn read_key_text(path: &Path) -> Result<Zeroizing<String>> {
    read_key_text_from(&mut fs::File::open(path)?)
}

fn read_key_text_from(input: &mut fs::File) -> Result<Zeroizing<String>> {
    let mut bytes = Zeroizing::new(Vec::new());
    input
        .take(MAX_KEY_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_KEY_BYTES {
        return Err(CatalogError::ResourceLimit);
    }
    // StreamReader and File.ReadAllLines detect these BOMs and replace invalid
    // code units. Keep decoded secrets in zeroizing buffers too.
    let text = if bytes.starts_with(&[0xff, 0xfe, 0, 0]) || bytes.starts_with(&[0, 0, 0xfe, 0xff]) {
        let little = bytes[0] == 0xff;
        let mut text = Zeroizing::new(String::new());
        for chunk in bytes[4..].chunks(4) {
            let character = if let Ok(chunk) = <[u8; 4]>::try_from(chunk) {
                char::from_u32(if little {
                    u32::from_le_bytes(chunk)
                } else {
                    u32::from_be_bytes(chunk)
                })
            } else {
                None
            };
            text.push(character.unwrap_or(char::REPLACEMENT_CHARACTER));
        }
        text
    } else if bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]) {
        let little = bytes[0] == 0xff;
        let units = Zeroizing::new(
            bytes[2..]
                .chunks_exact(2)
                .map(|b| {
                    if little {
                        u16::from_le_bytes([b[0], b[1]])
                    } else {
                        u16::from_be_bytes([b[0], b[1]])
                    }
                })
                .collect::<Vec<_>>(),
        );
        let mut text = Zeroizing::new(String::from_utf16_lossy(&units));
        if (bytes.len() - 2) % 2 != 0 {
            text.push(char::REPLACEMENT_CHARACTER);
        }
        text
    } else {
        let content = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&bytes);
        Zeroizing::new(String::from_utf8_lossy(content).into_owned())
    };
    let mut normalized = Zeroizing::new(String::with_capacity(text.len()));
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        if character == '\r' {
            if characters.peek() == Some(&'\n') {
                characters.next();
            }
            normalized.push('\n');
        } else {
            normalized.push(character);
        }
    }
    Ok(normalized)
}
pub fn verify_keys_file(path: &Path) -> Result<()> {
    let text = read_key_text(path)?;
    verify_keys_text(path, &text)
}

fn verify_keys_text(path: &Path, text: &str) -> Result<()> {
    let title = match path.file_name().and_then(|n| n.to_str()) {
        Some("title.keys") => true,
        Some("prod.keys" | "console.keys" | "dev.keys") => false,
        _ => return Err(CatalogError::InvalidKeyFile),
    };
    for line in text.lines() {
        let Some((name, value)) = line.split_once(" = ") else {
            return Err(CatalogError::InvalidKeyFile);
        };
        let valid = |s: &str| {
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        };
        if !valid(value)
            || if title {
                name.len() != 32 || value.len() != 32 || !valid(name)
            } else {
                name.is_empty()
                    || !name
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            }
        {
            return Err(CatalogError::InvalidKeyFile);
        }
    }
    Ok(())
}
/// Which key files an installation accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyInstallPolicy {
    /// Install valid files and report invalid filenames after publication.
    /// Reject a source that is the same file as its installed destination.
    AvailableFiles,
    /// A folder needs `prod.keys`; staged production keys need a header key.
    /// Invalid extra files are skipped and logged; installed files may be
    /// selected again as the source.
    ProductionKeys,
}

/// Copies and validates files in a temporary directory before publication.
/// Publication replaces `prod.keys` last and rolls back replacements on error.
/// `policy` preserves the diagnostics and setup callers' distinct input rules.
pub fn install_keys(source: &Path, destination: &Path, policy: KeyInstallPolicy) -> Result<()> {
    let folder = source.is_dir();
    if policy == KeyInstallPolicy::ProductionKeys && folder && !source.join("prod.keys").is_file() {
        return Err(CatalogError::MissingProdKeys);
    }
    if !folder && !source.is_file() {
        return Err(io::Error::from(io::ErrorKind::NotFound).into());
    }
    let files = if folder {
        let mut files = Vec::new();
        for entry in fs::read_dir(source)? {
            let file = entry?.path();
            if !file.is_file() || file.extension().is_none_or(|extension| extension != "keys") {
                continue;
            }
            files.push(file);
        }
        files
    } else {
        vec![source.to_owned()]
    };
    if files.is_empty() {
        return Err(
            io::Error::new(io::ErrorKind::NotFound, "directory contains no .keys files").into(),
        );
    }
    fs::create_dir_all(destination)?;
    let staging = tempfile::Builder::new()
        .prefix(".install-")
        .tempdir_in(destination)?;
    let mut staged = Vec::new();
    let mut failures = Vec::new();
    for file in files {
        match stage_key_file(&file, destination, staging.path(), policy) {
            Ok(path) => staged.push(path),
            Err(KeyStageFailure::Unreadable(cause)) => {
                let name = file.file_name().ok_or(CatalogError::InvalidKeyFile)?;
                if !folder || policy == KeyInstallPolicy::ProductionKeys && name == "prod.keys" {
                    return Err(match policy {
                        KeyInstallPolicy::AvailableFiles => CatalogError::InvalidKeyFile,
                        KeyInstallPolicy::ProductionKeys => CatalogError::KeyRead(Box::new(cause)),
                    });
                }
                if policy == KeyInstallPolicy::AvailableFiles {
                    failures.push(name.to_string_lossy().into_owned());
                } else {
                    log::warn!(target: "Application", "Skipped key file {}: {cause}", file.display());
                }
            }
            Err(KeyStageFailure::Write(error)) => return Err(error.into()),
        }
    }
    let prod = staging.path().join("prod.keys");
    if policy == KeyInstallPolicy::ProductionKeys && prod.is_file() {
        let mut keys = KeySet::default();
        load_keys_file(&prod, staging.path(), &mut keys)
            .map_err(|cause| CatalogError::KeyRead(Box::new(cause)))?;
        if keys.key::<32>("header_key").is_none() {
            return Err(CatalogError::MissingHeaderKey);
        }
    }
    staged.sort_by_key(|file| file.file_name().is_some_and(|name| name == "prod.keys"));
    if let Err(failure) = publish_keys(&staged, destination, staging.path()) {
        return Err(match failure.rollback {
            Some(rollback) => CatalogError::KeyInstallRollback {
                publication: failure.publication,
                rollback,
                // Failed restoration retains the original files for recovery.
                recovery: staging.keep(),
            },
            None => CatalogError::Io(failure.publication),
        });
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(CatalogError::KeyInstallFailures(failures))
    }
}

enum KeyStageFailure {
    Unreadable(CatalogError),
    Write(io::Error),
}

fn stage_key_file(
    file: &Path,
    destination: &Path,
    staging: &Path,
    policy: KeyInstallPolicy,
) -> std::result::Result<PathBuf, KeyStageFailure> {
    let name = file
        .file_name()
        .filter(|_| {
            file.extension()
                .is_some_and(|extension| extension == "keys")
        })
        .ok_or(KeyStageFailure::Unreadable(CatalogError::InvalidKeyFile))?;
    // Hold the source open so pathname changes cannot switch the copied file.
    let mut source =
        fs::File::open(file).map_err(|error| KeyStageFailure::Unreadable(error.into()))?;
    let path = staging.join(name);
    let mut output = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(KeyStageFailure::Write)?;
    let mut bounded = (&mut source).take(MAX_KEY_BYTES as u64 + 1);
    io::copy(&mut bounded, &mut output).map_err(KeyStageFailure::Write)?;
    output
        .set_permissions(
            source
                .metadata()
                .map_err(KeyStageFailure::Write)?
                .permissions(),
        )
        .map_err(KeyStageFailure::Write)?;
    output.rewind().map_err(KeyStageFailure::Write)?;
    let validation =
        read_key_text_from(&mut output).and_then(|text| verify_keys_text(&path, &text));
    drop(output);
    if let Err(cause) = validation {
        fs::remove_file(&path).map_err(KeyStageFailure::Write)?;
        return Err(KeyStageFailure::Unreadable(cause));
    }
    if policy == KeyInstallPolicy::AvailableFiles {
        let source = same_file::Handle::from_file(source).map_err(KeyStageFailure::Write)?;
        match fs::File::open(destination.join(name)) {
            Ok(target) => {
                if source == same_file::Handle::from_file(target).map_err(KeyStageFailure::Write)? {
                    return Err(KeyStageFailure::Write(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "key source and destination are the same file",
                    )));
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(KeyStageFailure::Write(error)),
        }
    }
    Ok(path)
}

struct KeyPublicationFailure {
    publication: io::Error,
    rollback: Option<io::Error>,
}

fn publish_keys(
    staged: &[PathBuf],
    destination: &Path,
    staging: &Path,
) -> std::result::Result<(), KeyPublicationFailure> {
    let backup = staging.join("backup");
    fs::create_dir(&backup).map_err(|publication| KeyPublicationFailure {
        publication,
        rollback: None,
    })?;
    let mut published = Vec::new();
    let mut replaced = Vec::new();
    let publication = (|| -> io::Result<()> {
        for file in staged {
            let name = file.file_name().unwrap();
            let target = destination.join(name);
            match fs::symlink_metadata(&target) {
                Ok(metadata) => {
                    if metadata.is_dir() {
                        return Err(io::Error::new(
                            io::ErrorKind::IsADirectory,
                            "key destination is a directory",
                        ));
                    }
                    fs::rename(&target, backup.join(name))?;
                    replaced.push(name);
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
            fs::rename(file, &target)?;
            published.push(name);
        }
        Ok(())
    })();
    if let Err(publication) = publication {
        let mut rollback = None;
        for name in published.into_iter().rev() {
            if let Err(error) = fs::remove_file(destination.join(name)) {
                rollback.get_or_insert(error);
            }
        }
        for name in replaced.into_iter().rev() {
            if let Err(error) = fs::rename(backup.join(name), destination.join(name)) {
                rollback.get_or_insert(error);
            }
        }
        return Err(KeyPublicationFailure {
            publication,
            rollback,
        });
    }
    Ok(())
}
#[cfg(test)]
mod explicit_file_tests {
    use super::*;
    #[test]
    fn explicit_keys_ignore_other_main_files_and_load_local_titles() {
        let root = std::env::temp_dir().join(format!("explicit-keys-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let explicit = root.join("chosen.keys");
        fs::write(&explicit, format!("header_key = {}\n", "11".repeat(32))).unwrap();
        fs::write(
            root.join("prod.keys"),
            format!("header_key = {}\n", "22".repeat(32)),
        )
        .unwrap();
        fs::write(
            root.join("title.keys"),
            format!("{} = {}\n", "11".repeat(16), "22".repeat(16)),
        )
        .unwrap();
        let mut keys = KeySet::default();
        let report = load_keys_file(&explicit, &root, &mut keys).unwrap();
        assert_eq!(keys.key::<32>("header_key"), Some(&[0x11; 32]));
        assert_eq!(report.files, vec![explicit, root.join("title.keys")]);
        fs::remove_dir_all(root).unwrap();
    }
}
