//! Address/mode/quality/blacklist profile, independent of native cache chunks.
use super::{ProfileEntry, hash, invalid, mode_code, number};
use crate::dispatch::persistence_session::PtcCacheInfo;
use crate::dispatch::provider::CompilationTier;
use flate2::{Compression, read::DeflateDecoder, write::DeflateEncoder};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::Path,
};

const MAGIC: &[u8; 8] = b"Pohd\0\0\0\0";
const VERSION: u32 = 7031;
pub const PROFILE_FORMAT: u32 = VERSION;
const TRANSFER_LIMIT: u64 = 64 << 20;
const HEADER_SIZE: usize = 29;
const RECORD_SIZE: usize = 14;

#[derive(Default)]
pub(in crate::dispatch) struct ProfileSnapshot {
    last_hash: [u8; 16],
}
impl ProfileSnapshot {
    pub(in crate::dispatch) fn load(
        &mut self,
        path: &Path,
        backup: Option<&Path>,
        cache_info: Option<&PtcCacheInfo>,
    ) -> io::Result<Vec<ProfileEntry>> {
        self.last_hash = [0; 16];
        let (records, hash, selected, action) = match read(path, Reading::Runtime) {
            Ok((records, hash)) => (records, hash, path, "Loaded Profiling Info"),
            Err(ReadFailure::Io(error)) => return Err(error),
            Err(ReadFailure::Rejected) => {
                match backup.map(|backup| (backup, read(backup, Reading::Runtime))) {
                    Some((backup, Ok((records, hash)))) => {
                        (records, hash, backup, "Loaded Backup Profiling Info")
                    }
                    Some((_, Err(ReadFailure::Io(error)))) => return Err(error),
                    _ => return Ok(Vec::new()),
                }
            }
        };
        self.last_hash = hash;
        if let Some(info) = cache_info {
            info.log_profile(action, selected, records.len());
        }
        Ok(records)
    }
    pub(in crate::dispatch) fn save(
        &mut self,
        path: &Path,
        records: &[ProfileEntry],
        backup: Option<&Path>,
        cache_info: Option<&PtcCacheInfo>,
    ) -> io::Result<()> {
        if let Some(backup) = backup
            && fs::metadata(path).is_ok_and(|metadata| metadata.len() != 0)
        {
            fs::copy(path, backup)?;
        }
        let mut body = Vec::with_capacity(4 + RECORD_SIZE * records.len());
        body.extend_from_slice(
            &(i32::try_from(records.len()).map_err(|_| invalid("too many profile entries"))?)
                .to_le_bytes(),
        );
        for record in records {
            body.extend_from_slice(&record.address.to_le_bytes());
            body.extend_from_slice(&u32::from(mode_code(record.mode)).to_le_bytes());
            body.extend_from_slice(&[
                u8::from(record.tier == CompilationTier::Optimized),
                u8::from(record.blacklisted),
            ]);
        }
        let body_hash = hash(&body);
        if self.last_hash == body_hash {
            return Ok(());
        }
        let mut header = MAGIC.to_vec();
        header.extend_from_slice(&VERSION.to_le_bytes());
        header.push(u8::from(cfg!(target_endian = "little")));
        header.extend_from_slice(&hash(&header));
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        let result = (|| {
            file.write_all(&header)?;
            let mut encoder = DeflateEncoder::new(&mut file, Compression::fast());
            encoder.write_all(&body_hash)?;
            encoder.write_all(&body)?;
            encoder.finish()?;
            use std::io::Seek;
            let length = file.stream_position()?;
            if length < file.metadata()?.len() {
                file.set_len(length)?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.last_hash = body_hash;
                if let Some(info) = cache_info {
                    info.log_profile("Saved Profiling Info", path, records.len());
                }
                Ok(())
            }
            Err(error) => {
                self.last_hash = [0; 16];
                if file.metadata()?.len() != 0 {
                    file.set_len(0)?;
                }
                Err(error)
            }
        }
    }
}
enum ReadFailure {
    Rejected,
    Io(io::Error),
}

#[derive(Clone, Copy)]
enum Reading {
    Runtime,
    Transfer,
}

fn read(path: &Path, reading: Reading) -> Result<(Vec<ProfileEntry>, [u8; 16]), ReadFailure> {
    // Metadata follows symlinks, and a target without readable metadata is skipped, so optional
    // cache data cannot prevent launch.
    let metadata = fs::metadata(path).map_err(|_| ReadFailure::Rejected)?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(ReadFailure::Rejected);
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(matches!(reading, Reading::Runtime))
        .open(path)
        .map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                ReadFailure::Rejected
            } else {
                ReadFailure::Io(error)
            }
        })?;
    let result = (|| {
        if metadata.len() < HEADER_SIZE as u64 {
            // A file shorter than the 29-byte header is rejected, which permits recovery through
            // backup or empty metadata.
            return Err(ReadFailure::Rejected);
        }
        let mut header = [0; HEADER_SIZE];
        file.read_exact(&mut header).map_err(|error| {
            if error.kind() == io::ErrorKind::UnexpectedEof {
                ReadFailure::Rejected
            } else {
                ReadFailure::Io(error)
            }
        })?;
        if header[..8] != *MAGIC
            || ![VERSION, 1866, 5518].contains(&u32::from_le_bytes(number(&header, 8)))
            || header[12] != u8::from(cfg!(target_endian = "little"))
            || hash(&header[..13]) != header[13..]
        {
            return Err(ReadFailure::Rejected);
        }
        let mut body = Vec::new();
        let limit = match reading {
            Reading::Runtime => u64::MAX,
            Reading::Transfer => TRANSFER_LIMIT + 1,
        };
        DeflateDecoder::new(&mut file)
            .take(limit)
            .read_to_end(&mut body)
            .map_err(|_| ReadFailure::Rejected)?;
        if body.len() as u64 >= limit || body.len() < 20 || hash(&body[16..]) != body[..16] {
            return Err(ReadFailure::Rejected);
        }
        let version = u32::from_le_bytes(number(&header, 8));
        let record_size = if version == VERSION {
            RECORD_SIZE
        } else {
            RECORD_SIZE - 1
        };
        let count = i32::from_le_bytes(number(&body, 16));
        if count < 0 || body.len() - 20 != count as usize * record_size {
            return Err(ReadFailure::Rejected);
        }
        let mut addresses = HashSet::new();
        let records = body[20..]
            .chunks_exact(record_size)
            .map(|record| {
                let mode = u32::from_le_bytes(number(record, 8));
                let address = u64::from_le_bytes(number(record, 0))
                    .wrapping_add(if version == 1866 { 0x500000 } else { 0 });
                if !addresses.insert(address) {
                    return Err(ReadFailure::Rejected);
                }
                Ok(ProfileEntry {
                    address,
                    mode: u8::try_from(mode)
                        .ok()
                        .and_then(super::mode)
                        .ok_or(ReadFailure::Rejected)?,
                    tier: if record[12] != 0 {
                        CompilationTier::Optimized
                    } else {
                        CompilationTier::Baseline
                    },
                    blacklisted: version == VERSION && record[13] != 0,
                })
            })
            .collect::<Result<Vec<_>, ReadFailure>>()?;
        Ok((records, number(&body, 0)))
    })();
    match result {
        Ok(records) => Ok(records),
        Err(ReadFailure::Io(error)) => Err(ReadFailure::Io(error)),
        Err(ReadFailure::Rejected) => {
            if matches!(reading, Reading::Runtime) {
                file.set_len(0).map_err(ReadFailure::Io)?;
            }
            Err(ReadFailure::Rejected)
        }
    }
}

/// Merges profiling addresses and compilation tiers without importing native code.
/// The caller owns the destination while it is replaced.
pub fn merge_profiles(
    destination: &Path,
    source: &Path,
    check: &dyn Fn() -> io::Result<()>,
) -> io::Result<bool> {
    check()?;
    let current = match read(destination, Reading::Transfer) {
        Ok((records, _)) => records,
        Err(ReadFailure::Rejected) => match fs::metadata(destination) {
            Ok(metadata) if metadata.len() == 0 => Vec::new(),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error),
            Ok(_) => {
                return Err(invalid(
                    "cannot merge into an invalid or oversized CPU profile",
                ));
            }
        },
        Err(ReadFailure::Io(error)) => return Err(error),
    };
    check()?;
    let (incoming, _) = match read(source, Reading::Transfer) {
        Ok(value) => value,
        Err(ReadFailure::Rejected) => return Err(invalid("invalid contributed CPU profile")),
        Err(ReadFailure::Io(error)) => return Err(error),
    };
    let mut records = BTreeMap::new();
    for entry in current {
        check()?;
        records.insert(entry.address, entry);
    }
    let mut changed = false;
    for mut entry in incoming {
        check()?;
        match records.entry(entry.address) {
            std::collections::btree_map::Entry::Occupied(mut local) => {
                let local = local.get_mut();
                if local.mode == entry.mode
                    && !local.blacklisted
                    && local.tier != entry.tier
                    && entry.tier == CompilationTier::Optimized
                {
                    local.tier = entry.tier;
                    changed = true;
                }
            }
            std::collections::btree_map::Entry::Vacant(local) => {
                entry.blacklisted = false;
                local.insert(entry);
                changed = true;
            }
        }
    }
    if !changed {
        return Ok(false);
    }
    if records.len() as u64 > (TRANSFER_LIMIT - 20) / RECORD_SIZE as u64 {
        return Err(invalid("merged CPU profile exceeds the transfer limit"));
    }
    let directory = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(directory)?;
    let file = tempfile::NamedTempFile::new_in(directory)?;
    let records: Vec<_> = records.into_values().collect();
    check()?;
    ProfileSnapshot::default().save(file.path(), &records, None, None)?;
    file.as_file().sync_all()?;
    check()?;
    file.persist(destination).map_err(|error| error.error)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::ExecutionMode;

    #[test]
    fn profile_merge_preserves_local_entries_on_retry() {
        let directory = tempfile::tempdir().unwrap();
        let local = directory.path().join("local.info");
        let incoming = directory.path().join("incoming.info");
        let entry = |address, blacklisted| ProfileEntry {
            address,
            mode: ExecutionMode::A64,
            tier: CompilationTier::Optimized,
            blacklisted,
        };
        let retained = entry(0x1000, true);
        let learned = entry(0x2000, false);
        ProfileSnapshot::default()
            .save(&local, &[retained], None, None)
            .unwrap();
        ProfileSnapshot::default()
            .save(
                &incoming,
                &[entry(retained.address, false), entry(learned.address, true)],
                None,
                None,
            )
            .unwrap();
        assert!(merge_profiles(&local, &incoming, &|| Ok(())).unwrap());
        assert!(!merge_profiles(&local, &incoming, &|| Ok(())).unwrap());
        let mut reader = ProfileSnapshot::default();
        assert_eq!(
            reader.load(&local, None, None).unwrap(),
            vec![retained, learned]
        );
    }
    #[test]
    fn profile_candidates_fall_back_to_backup_or_empty_metadata() {
        let root =
            std::env::temp_dir().join(format!("jinnxd-profile-backup-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        use crate::dispatch::persistence_session::{PersistentPaths, PtcCacheInfo};
        let paths = PersistentPaths::initialize(
            &root,
            PtcCacheInfo::new(
                1,
                "0000000000000003".into(),
                "0000000000000003".into(),
                0,
                "1.0".into(),
                "Application".into(),
                String::new(),
            ),
            true,
        )
        .unwrap()
        .unwrap();
        let actual = paths.profile.clone();
        let backup = paths.profile_backup.clone();
        let mut record = ProfileEntry {
            address: 0x1000,
            mode: ExecutionMode::A64,
            tier: CompilationTier::Optimized,
            blacklisted: true,
        };
        let mut snapshot = ProfileSnapshot::default();
        snapshot
            .save(&actual, std::slice::from_ref(&record), Some(&backup), None)
            .unwrap();
        record.address = 0x2000;
        snapshot
            .save(&actual, std::slice::from_ref(&record), Some(&backup), None)
            .unwrap();
        fs::write(&actual, b"corrupt profile").unwrap();
        let loaded = ProfileSnapshot::default()
            .load(&actual, Some(&backup), None)
            .unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(
            (
                loaded[0].address,
                loaded[0].mode,
                loaded[0].tier,
                loaded[0].blacklisted
            ),
            (0x1000, ExecutionMode::A64, CompilationTier::Optimized, true)
        );
        // Symlink candidates exercise the metadata-following robustness policy.
        #[cfg(target_os = "linux")]
        {
            fs::remove_file(&actual).unwrap();
            std::os::unix::fs::symlink("/dev/full", &actual).unwrap();
            assert_eq!(
                snapshot
                    .load(&actual, Some(&backup), Some(&paths.cache_info))
                    .unwrap(),
                loaded
            );
            fs::remove_file(&actual).unwrap();
            std::os::unix::fs::symlink(&actual, &actual).unwrap();
            assert_eq!(
                snapshot
                    .load(&actual, Some(&backup), Some(&paths.cache_info))
                    .unwrap(),
                loaded
            );
        }
        fs::remove_file(&actual).unwrap();
        fs::create_dir(&actual).unwrap();
        assert_eq!(
            snapshot
                .load(&actual, Some(&backup), Some(&paths.cache_info))
                .unwrap(),
            loaded
        );
        fs::remove_dir(&actual).unwrap();
        fs::write(&actual, [0; HEADER_SIZE]).unwrap();
        fs::remove_file(&backup).unwrap();
        assert!(
            snapshot
                .load(&actual, Some(&backup), Some(&paths.cache_info))
                .unwrap()
                .is_empty()
        );
        assert_eq!(fs::metadata(&actual).unwrap().len(), 0);
        assert!(
            snapshot
                .load(&actual, Some(&backup), Some(&paths.cache_info))
                .unwrap()
                .is_empty()
        );
        fs::remove_file(&actual).unwrap();
        assert!(
            snapshot
                .load(&actual, Some(&backup), Some(&paths.cache_info))
                .unwrap()
                .is_empty()
        );
        fs::remove_dir_all(root).unwrap();
    }
}
