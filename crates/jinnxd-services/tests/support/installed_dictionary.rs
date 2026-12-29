use jinnxd_catalog::{InstalledCatalog, LaunchOptions, StorageId};
use jinnxd_content::{keys::KeySet, nca::NcaEncoding};
use jinnxd_services::filesystem::ContentAccess;
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
const SYSTEM_DICTIONARY_ID: u64 = 0x0100_0000_0000_0823;
pub struct InstalledDictionary {
    root: PathBuf,
    archive: PathBuf,
    pub content: Arc<ContentAccess>,
}
impl InstalledDictionary {
    pub fn new(version: u32) -> Self {
        let root = std::env::temp_dir().join(format!(
            "sdk-dictionary-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut catalog = InstalledCatalog::new(&root).unwrap();
        let directory = catalog
            .storage_directory(StorageId::System)
            .unwrap()
            .unwrap();
        std::fs::create_dir_all(&directory).unwrap();
        let archive = directory.join("0123456789abcdef0123456789abcdef.nca");
        std::fs::write(&archive, nca(version)).unwrap();
        let keys = KeySet::default();
        let options = LaunchOptions {
            encoding: NcaEncoding::Decrypted,
            ..Default::default()
        };
        catalog.refresh(&keys, options).unwrap();
        Self {
            root,
            archive,
            content: Arc::new(ContentAccess::new(
                Arc::new(Mutex::new(catalog)),
                Arc::new(RwLock::new(keys)),
                options,
            )),
        }
    }
    pub fn replace(&self, version: u32) {
        let replacement = self.archive.with_extension("replacement");
        std::fs::write(&replacement, nca(version)).unwrap();
        std::fs::rename(replacement, &self.archive).unwrap();
    }
    pub fn remove(&self) {
        std::fs::remove_file(&self.archive).unwrap();
    }
}
impl Drop for InstalledDictionary {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.root).unwrap();
    }
}
fn nca(version: u32) -> Vec<u8> {
    let mut archive = vec![0; 0x1000];
    archive[0x200..0x204].copy_from_slice(b"NCA3");
    archive[0x205] = 5;
    archive[0x208..0x210].copy_from_slice(&0x1000u64.to_le_bytes());
    archive[0x210..0x218].copy_from_slice(&SYSTEM_DICTIONARY_ID.to_le_bytes());
    archive[0x240..0x244].copy_from_slice(&6u32.to_le_bytes());
    archive[0x244..0x248].copy_from_slice(&8u32.to_le_bytes());
    archive[0x400..0x402].copy_from_slice(&2u16.to_le_bytes());
    archive[0x402..0x405].copy_from_slice(&[1, 2, 1]);
    archive[0xe00..0xe04].copy_from_slice(b"PFS0");
    archive[0xe04..0xe08].copy_from_slice(&1u32.to_le_bytes());
    archive[0xe08..0xe0c].copy_from_slice(&12u32.to_le_bytes());
    archive[0xe18..0xe20].copy_from_slice(&4u64.to_le_bytes());
    archive[0xe28..0xe34].copy_from_slice(b"version.dat\0");
    archive[0xe34..0xe38].copy_from_slice(&version.to_be_bytes());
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
    archive
}
