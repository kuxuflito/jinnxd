use jinnxd_catalog::{InstalledCatalog, LaunchOptions, StorageId};
use jinnxd_content::{
    keys::KeySet,
    nca::{NcaContentType, NcaEncoding},
};
use jinnxd_filesystem::OpenMode;
use jinnxd_services::filesystem::ContentAccess;
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex, RwLock};

#[test]
fn installed_public_data_retains_archive_and_missing_data_error() {
    let temp = std::env::temp_dir().join(format!("jinnxd-content-{}", std::process::id()));
    let mut catalog = InstalledCatalog::new(&temp).unwrap();
    let directory = catalog
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap();
    std::fs::create_dir_all(&directory).unwrap();
    let mut archive = vec![0; 0x1000];
    archive[0x200..0x204].copy_from_slice(b"NCA3");
    archive[0x205] = 5;
    archive[0x208..0x210].copy_from_slice(&0x1000u64.to_le_bytes());
    archive[0x210..0x218].copy_from_slice(&0x823u64.to_le_bytes());
    archive[0x240..0x244].copy_from_slice(&6u32.to_le_bytes());
    archive[0x244..0x248].copy_from_slice(&8u32.to_le_bytes());
    archive[0x400..0x402].copy_from_slice(&2u16.to_le_bytes());
    archive[0x402..0x405].copy_from_slice(&[1, 2, 1]);
    archive[0xe00..0xe04].copy_from_slice(b"PFS0");
    archive[0xe04..0xe08].copy_from_slice(&1u32.to_le_bytes());
    archive[0xe08..0xe0c].copy_from_slice(&8u32.to_le_bytes());
    archive[0xe18..0xe20].copy_from_slice(&4u64.to_le_bytes());
    archive[0xe28..0xe30].copy_from_slice(b"version\0");
    archive[0xe30..0xe34].copy_from_slice(b"data");
    archive[0x428..0x42c].copy_from_slice(&4096u32.to_le_bytes());
    archive[0x42c..0x430].copy_from_slice(&2u32.to_le_bytes());
    archive[0x438..0x440].copy_from_slice(&32u64.to_le_bytes());
    archive[0x440..0x448].copy_from_slice(&0x200u64.to_le_bytes());
    archive[0x448..0x450].copy_from_slice(&0x34u64.to_le_bytes());
    let digest = Sha256::digest(&archive[0xe00..0xe34]);
    archive[0xc00..0xc20].copy_from_slice(&digest);
    let digest = Sha256::digest(&archive[0xc00..0xc20]);
    archive[0x408..0x428].copy_from_slice(&digest);
    let digest = Sha256::digest(&archive[0x400..0x600]);
    archive[0x280..0x2a0].copy_from_slice(&digest);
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
    let owner = ContentAccess::new(
        Arc::new(Mutex::new(catalog)),
        Arc::new(RwLock::new(keys)),
        options,
    );
    assert!(
        owner
            .open_filesystem(0x823, StorageId::System, NcaContentType::Data)
            .unwrap()
            .is_none()
    );
    let fs = owner
        .open_filesystem(0x823, StorageId::System, NcaContentType::PublicData)
        .unwrap()
        .unwrap();
    drop(owner);
    let mut root = super::session(Arc::new(
        jinnxd_services::filesystem::FileSystemService::new(fs.clone()),
    ));
    let mut guest = super::Guest::new();
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100] = b'/';
    assert_eq!(
        super::call(
            &mut root,
            &mut guest,
            &super::request(9, &3u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    let mut directory = guest.sessions.remove(0);
    assert_eq!(
        super::directory_call(
            &mut directory,
            &mut guest,
            &super::request(0, &[], &[], &[], &[(0x800, 0x310)])
        )
        .data,
        1i64.to_le_bytes()
    );
    assert_eq!(&guest.memory[0x800..0x808], b"version\0");
    assert_eq!(&guest.memory[0x800 + 0x300..0x800 + 0x304], &[0xcc; 4]);
    assert_eq!(&guest.memory[0x800 + 0x305..0x800 + 0x308], &[0xcc; 3]);
    directory.close().unwrap();
    root.close().unwrap();
    let file = fs.open_file("/version", OpenMode::READ).unwrap();
    drop(fs);
    let mut bytes = [0; 4];
    assert_eq!(file.read(0, &mut bytes).unwrap(), 4);
    assert_eq!(&bytes, b"data");
    drop(file);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn installed_archive_without_data_section_raises_native_fault() {
    let temp = std::env::temp_dir().join(format!("jinnxd-no-data-{}", std::process::id()));
    let mut catalog = InstalledCatalog::new(&temp).unwrap();
    let directory = catalog
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap();
    std::fs::create_dir_all(&directory).unwrap();
    let mut archive = vec![0; 0xc00];
    archive[0x200..0x204].copy_from_slice(b"NCA3");
    archive[0x205] = 5;
    archive[0x208..0x210].copy_from_slice(&0xc00u64.to_le_bytes());
    archive[0x210..0x218].copy_from_slice(&0x824u64.to_le_bytes());
    std::fs::write(
        directory.join("1123456789abcdef0123456789abcdef.nca"),
        archive,
    )
    .unwrap();
    let keys = KeySet::default();
    let options = LaunchOptions {
        encoding: NcaEncoding::Decrypted,
        ..Default::default()
    };
    catalog.refresh(&keys, options).unwrap();
    let owner = ContentAccess::new(
        Arc::new(Mutex::new(catalog)),
        Arc::new(RwLock::new(keys)),
        options,
    );
    assert!(matches!(
        owner.open_filesystem(0x824, StorageId::System, NcaContentType::PublicData),
        Err(jinnxd_ipc::ServiceFault::Native(_))
    ));
    drop(owner);
    std::fs::remove_dir_all(temp).unwrap();
}
