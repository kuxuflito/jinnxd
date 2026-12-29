use super::super::{DATA_ACCESS, FilterOption, ProfanityFilter};
use super::*;
use crate::filesystem::ContentAccess;
use jinnxd_catalog::{InstalledCatalog, LaunchOptions, StorageId};
use jinnxd_content::{keys::KeySet, nca::NcaEncoding};
use sha2::{Digest, Sha256};
use std::sync::{
    Mutex, RwLock,
    atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Installed {
    path: std::path::PathBuf,
    owner: Arc<ContentAccess>,
}
impl Drop for Installed {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.path).unwrap();
    }
}
fn installed(kind: u8, section: bool, magic: &[u8; 4]) -> Installed {
    let path = std::env::temp_dir().join(format!(
        "ngc-installed-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut catalog = InstalledCatalog::new(&path).unwrap();
    let directory = catalog
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap();
    std::fs::create_dir_all(&directory).unwrap();
    let mut archive = vec![0; 0x1000];
    archive[0x200..0x204].copy_from_slice(b"NCA3");
    archive[0x205] = kind;
    archive[0x208..0x210].copy_from_slice(&0x1000u64.to_le_bytes());
    archive[0x210..0x218].copy_from_slice(&SYSTEM_DICTIONARY_ID.to_le_bytes());
    if section {
        archive[0x240..0x244].copy_from_slice(&6u32.to_le_bytes());
        archive[0x244..0x248].copy_from_slice(&8u32.to_le_bytes());
        archive[0x400..0x402].copy_from_slice(&2u16.to_le_bytes());
        archive[0x402..0x405].copy_from_slice(&[1, 2, 1]);
        archive[0xe00..0xe04].copy_from_slice(magic);
        archive[0xe04..0xe08].copy_from_slice(&1u32.to_le_bytes());
        archive[0xe08..0xe0c].copy_from_slice(&12u32.to_le_bytes());
        archive[0xe18..0xe20].copy_from_slice(&4u64.to_le_bytes());
        archive[0xe28..0xe34].copy_from_slice(b"version.dat\0");
        archive[0xe34..0xe38].copy_from_slice(&263u32.to_be_bytes());
        archive[0x428..0x42c].copy_from_slice(&4096u32.to_le_bytes());
        archive[0x42c..0x430].copy_from_slice(&2u32.to_le_bytes());
        archive[0x438..0x440].copy_from_slice(&32u64.to_le_bytes());
        archive[0x440..0x448].copy_from_slice(&0x200u64.to_le_bytes());
        archive[0x448..0x450].copy_from_slice(&0x38u64.to_le_bytes());
        let digest = Sha256::digest(&archive[0xe00..0xe38]);
        archive[0xc00..0xc20].copy_from_slice(&digest);
        let digest = Sha256::digest(&archive[0xc00..0xc20]);
        archive[0x408..0x428].copy_from_slice(&digest);
        let digest = Sha256::digest(&archive[0x400..0x600]);
        archive[0x280..0x2a0].copy_from_slice(&digest);
    }
    std::fs::write(
        directory.join("0123456789abcdef0123456789abcdef.nca"),
        archive,
    )
    .unwrap();
    let keys = KeySet::default();
    let options = LaunchOptions {
        encoding: NcaEncoding::Decrypted,
        ..Default::default()
    };
    catalog.refresh(&keys, options).unwrap();
    Installed {
        path,
        owner: Arc::new(ContentAccess::new(
            Arc::new(Mutex::new(catalog)),
            Arc::new(RwLock::new(keys)),
            options,
        )),
    }
}
#[test]
fn dictionary_mount_retains_installed_public_data() {
    let data = installed(5, true, b"PFS0");
    let source = dictionary_source(data.owner.clone());
    let filter = ProfanityFilter::new(source).unwrap();
    assert_eq!(filter.version(), Ok(263));
    // A dictionary filesystem without word files reports a data-access error.
    assert_eq!(
        filter.check(b"bad", 0, FilterOption::default()),
        Err(NgcError::Result(DATA_ACCESS))
    );
    drop(filter);
    let data = installed(4, true, b"PFS0");
    let source = dictionary_source(data.owner.clone());
    assert!(matches!(source(), Ok(None)));
    assert_eq!(ProfanityFilter::new(source).unwrap().version(), Ok(1));
}
#[test]
fn dictionary_mount_maps_bad_magic_and_keeps_missing_section() {
    let data = installed(5, true, b"XXXX");
    let source = dictionary_source(data.owner.clone());
    assert!(matches!(source(), Err(NgcError::Result(code)) if code == 2 | (4644 << 9)));
    let filter = ProfanityFilter::new(source).unwrap();
    assert_eq!(filter.version(), Ok(0));
    assert_eq!(
        filter.check(b"bad", 0, FilterOption::default()),
        Err(NgcError::Result(DATA_ACCESS))
    );
    let data = installed(5, false, b"PFS0");
    assert!(matches!(
        ProfanityFilter::new(dictionary_source(data.owner.clone())),
        Err(NgcError::Host(_))
    ));
}
