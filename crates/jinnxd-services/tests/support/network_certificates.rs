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
const TITLE: u64 = 0x0100_0000_0000_0800;

pub struct InstalledCertificates {
    pub root: PathBuf,
    pub content: Arc<ContentAccess>,
}
impl InstalledCertificates {
    pub fn new(files: Option<&[(&str, &[u8])]>) -> Self {
        let root = std::env::temp_dir().join(format!(
            "ssl-certificates-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut catalog = InstalledCatalog::new(&root).unwrap();
        let directory = catalog
            .storage_directory(StorageId::System)
            .unwrap()
            .unwrap();
        std::fs::create_dir_all(&directory).unwrap();
        let archive = directory.join("00112233445566778899aabbccddeeff.nca");
        if let Some(files) = files {
            std::fs::write(&archive, nca(files)).unwrap();
        }
        let keys = KeySet::default();
        let options = LaunchOptions {
            encoding: NcaEncoding::Decrypted,
            ..Default::default()
        };
        catalog.refresh(&keys, options).unwrap();
        Self {
            root,
            content: Arc::new(ContentAccess::new(
                Arc::new(Mutex::new(catalog)),
                Arc::new(RwLock::new(keys)),
                options,
            )),
        }
    }
    pub fn override_certificate(&self, name: &str, bytes: &[u8]) {
        let directory = self.root.join("system/ssl");
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join(format!("{name}.der")), bytes).unwrap();
    }
}
impl Drop for InstalledCertificates {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.root).unwrap();
    }
}
/// Builds the binary store's table-relative payload offsets independently of the service.
pub fn store(entries: &[(u32, u32, &[u8])]) -> Vec<u8> {
    let mut bytes = Vec::from(0x546c7373u32.to_le_bytes());
    bytes.extend((entries.len() as u32).to_le_bytes());
    let mut offset = entries.len() * 16;
    for &(id, status, data) in entries {
        bytes.extend(id.to_le_bytes());
        bytes.extend(status.to_le_bytes());
        bytes.extend((data.len() as u32).to_le_bytes());
        bytes.extend((offset as u32).to_le_bytes());
        offset += data.len();
    }
    for &(_, _, data) in entries {
        bytes.extend(data);
    }
    bytes
}
fn nca(files: &[(&str, &[u8])]) -> Vec<u8> {
    let names: Vec<u8> = files
        .iter()
        .flat_map(|(name, _)| name.bytes().chain([0]))
        .collect();
    let metadata = 16 + files.len() * 24 + names.len();
    let payload: usize = files.iter().map(|(_, data)| data.len()).sum();
    let mut pfs = vec![0; metadata + payload];
    pfs[..4].copy_from_slice(b"PFS0");
    pfs[4..8].copy_from_slice(&(files.len() as u32).to_le_bytes());
    pfs[8..12].copy_from_slice(&(names.len() as u32).to_le_bytes());
    pfs[16 + files.len() * 24..metadata].copy_from_slice(&names);
    let mut offset = 0;
    let mut name_offset = 0;
    for (i, (name, data)) in files.iter().enumerate() {
        let at = 16 + i * 24;
        pfs[at..at + 8].copy_from_slice(&(offset as u64).to_le_bytes());
        pfs[at + 8..at + 16].copy_from_slice(&(data.len() as u64).to_le_bytes());
        pfs[at + 16..at + 20].copy_from_slice(&(name_offset as u32).to_le_bytes());
        pfs[metadata + offset..metadata + offset + data.len()].copy_from_slice(data);
        offset += data.len();
        name_offset += name.len() + 1;
    }
    let size = (0xe00 + pfs.len()).next_multiple_of(0x200);
    let mut nca = vec![0; size];
    nca[0x200..0x204].copy_from_slice(b"NCA3");
    nca[0x205] = 4;
    nca[0x208..0x210].copy_from_slice(&(size as u64).to_le_bytes());
    nca[0x210..0x218].copy_from_slice(&TITLE.to_le_bytes());
    nca[0x240..0x244].copy_from_slice(&6u32.to_le_bytes());
    nca[0x244..0x248].copy_from_slice(&((size / 0x200) as u32).to_le_bytes());
    nca[0x400..0x402].copy_from_slice(&2u16.to_le_bytes());
    nca[0x402..0x405].copy_from_slice(&[1, 2, 1]);
    nca[0x428..0x42c].copy_from_slice(&4096u32.to_le_bytes());
    nca[0x42c..0x430].copy_from_slice(&2u32.to_le_bytes());
    nca[0x438..0x440].copy_from_slice(&32u64.to_le_bytes());
    nca[0x440..0x448].copy_from_slice(&0x200u64.to_le_bytes());
    nca[0x448..0x450].copy_from_slice(&(pfs.len() as u64).to_le_bytes());
    nca[0xe00..0xe00 + pfs.len()].copy_from_slice(&pfs);
    nca[0xc00..0xc20].copy_from_slice(&Sha256::digest(&pfs));
    let table = Sha256::digest(&nca[0xc00..0xc20]);
    nca[0x408..0x428].copy_from_slice(&table);
    let header = Sha256::digest(&nca[0x400..0x600]);
    nca[0x280..0x2a0].copy_from_slice(&header);
    nca
}
