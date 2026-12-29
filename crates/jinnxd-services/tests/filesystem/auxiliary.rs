use super::*;
use jinnxd_catalog::{InstalledCatalog, LaunchOptions, StorageId};
use jinnxd_content::{
    keys::KeySet,
    nca::{NcaContentType, NcaEncoding},
};
use jinnxd_services::filesystem::{
    ContentAccess, LocationResolverManager, RandomService, SplService,
};
use std::sync::{Mutex, RwLock};
fn content(
    label: &str,
) -> (
    std::path::PathBuf,
    Arc<ContentAccess>,
    Arc<Mutex<InstalledCatalog>>,
) {
    let temp = std::env::temp_dir().join(format!("jinnxd-aux-{label}-{}", std::process::id()));
    let mut catalog = InstalledCatalog::new(&temp).unwrap();
    let keys = KeySet::default();
    let options = LaunchOptions {
        encoding: NcaEncoding::Decrypted,
        ..Default::default()
    };
    catalog.refresh(&keys, options).unwrap();
    let catalog = Arc::new(Mutex::new(catalog));
    (
        temp,
        Arc::new(ContentAccess::new(
            catalog.clone(),
            Arc::new(RwLock::new(keys)),
            options,
        )),
        catalog,
    )
}
#[test]
fn spl_config_uses_native_memory_and_preserves_error_payloads() {
    let mut root = session(Arc::new(SplService::new(
        jinnxd_kernel::MemorySize::GiB8,
        5,
    )));
    let mut guest = Guest::new();
    for (item, result, value) in [
        (2, 0, 9),
        (10, 0, 5),
        (6, 0, 1),
        (3, 538, 0),
        (9, 1050, 0),
        (999, 1050, 0),
    ] {
        let reply = call(
            &mut root,
            &mut guest,
            &request(0, &(item as u32).to_le_bytes(), &[], &[], &[]),
        );
        assert_eq!(reply.result, result);
        assert_eq!(reply.data, (value as u64).to_le_bytes());
    }
    let reply = call(
        &mut root,
        &mut guest,
        &request(0, &17u32.to_le_bytes(), &[], &[], &[]),
    );
    assert_eq!(reply.result, 51738);
    assert!(reply.data.is_empty());
    root.close().unwrap();
}
fn content_catalog_dir(temp: &std::path::Path) -> std::path::PathBuf {
    InstalledCatalog::new(temp)
        .unwrap()
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap()
}
#[test]
fn csrng_fills_receiver_preserving_tail_and_singleton() {
    let object = Arc::new(RandomService::new());
    let mut root = session(object.clone());
    let mut guest = Guest::new();
    let reply = call(
        &mut root,
        &mut guest,
        &request(0, &[], &[], &[], &[(0x800, 64)]),
    );
    assert_eq!(reply.result, 0);
    assert!(guest.memory[0x800..0x840].iter().any(|&byte| byte != 0xcc));
    assert_eq!(guest.memory[0x840], 0xcc);
    object.close().unwrap();
    guest.memory[0x800..0x840].fill(0xcc);
    assert_eq!(
        call(
            &mut root,
            &mut guest,
            &request(0, &[], &[], &[], &[(0x800, 64)])
        )
        .result,
        0
    );
    assert!(guest.memory[0x800..0x840].iter().any(|&byte| byte != 0xcc));
    assert_eq!(guest.memory[0x840], 0xcc);
}
fn reply_list(mut bytes: Vec<u8>, address: u64, size: u16) -> Vec<u8> {
    let header = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) | (3 << 10);
    bytes[4..8].copy_from_slice(&header.to_le_bytes());
    bytes.extend_from_slice(&(address | (u64::from(size) << 48)).to_le_bytes());
    bytes
}
#[test]
fn lr_resolves_paths_without_terminator_and_clears_manual() {
    let (temp, content, catalog) = content("lr");
    let dir = content_catalog_dir(&temp);
    let mut nca = vec![0; 0xc00];
    nca[0x200..0x204].copy_from_slice(b"NCA3");
    nca[0x208..0x210].copy_from_slice(&0xc00u64.to_le_bytes());
    nca[0x210..0x218].copy_from_slice(&42u64.to_le_bytes());
    std::fs::write(dir.join("0123456789abcdef0123456789abcdef.nca"), nca).unwrap();
    catalog
        .lock()
        .unwrap()
        .refresh(
            &KeySet::default(),
            LaunchOptions {
                encoding: NcaEncoding::Decrypted,
                ..Default::default()
            },
        )
        .unwrap();
    let expected = catalog
        .lock()
        .unwrap()
        .location(42, NcaContentType::Program, StorageId::System)
        .unwrap()
        .content_path
        .clone();
    let mut manager = session(Arc::new(LocationResolverManager::new(content.clone())));
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut manager, &mut guest, &request(0, &[3], &[], &[], &[])).result,
        0
    );
    assert_eq!(guest.sessions.len(), 1);
    let mut resolver = guest.sessions.remove(0);
    // Resolution ignores receive size and all requested content kinds.
    for id in [0, 2, 3, 4, 7] {
        guest.memory[0x800..0x900].fill(0xcc);
        assert_eq!(
            call(
                &mut resolver,
                &mut guest,
                &reply_list(request(id, &42u64.to_le_bytes(), &[], &[], &[]), 0x800, 1)
            )
            .result,
            0
        );
        assert_eq!(
            &guest.memory[0x800..0x800 + expected.len()],
            expected.as_bytes()
        );
        assert_eq!(guest.memory[0x800 + expected.len()], 0xcc);
    }
    guest.memory[0x100..0x10a].copy_from_slice(b"@Host:/m\0\0");
    assert_eq!(
        call(
            &mut resolver,
            &mut guest,
            &request(6, &42u64.to_le_bytes(), &[(0x100, 9)], &[], &[])
        )
        .result,
        0
    );
    assert!(
        catalog
            .lock()
            .unwrap()
            .location(42, NcaContentType::Manual, StorageId::System)
            .is_some()
    );
    // DeleteProgramNcaPath reads/checks manual then clears manual, leaving program.
    assert_eq!(
        call(
            &mut resolver,
            &mut guest,
            &request(12, &42u64.to_le_bytes(), &[], &[], &[])
        )
        .result,
        0
    );
    assert!(
        catalog
            .lock()
            .unwrap()
            .location(42, NcaContentType::Manual, StorageId::System)
            .is_none()
    );
    assert!(
        catalog
            .lock()
            .unwrap()
            .location(42, NcaContentType::Program, StorageId::System)
            .is_some()
    );
    resolver.close().unwrap();
    manager.close().unwrap();
    drop(content);
    drop(catalog);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn lr_accepts_invalid_storage_until_dictionary_lookup() {
    let (temp, content, _) = content("lr-invalid-storage");
    let mut manager = session(Arc::new(LocationResolverManager::new(content.clone())));
    let mut guest = Guest::new();
    guest.memory[0x100..0x108].copy_from_slice(b"path\0xxx");
    for storage in [0, 1, 2, 6, 255] {
        assert_eq!(
            call(
                &mut manager,
                &mut guest,
                &request(0, &[storage], &[], &[], &[])
            )
            .result,
            0
        );
        let mut resolver = guest.sessions.remove(0);
        for id in [0, 2, 3, 4, 7, 9, 11, 12, 13, 14, 15] {
            let bytes = request(id, &42u64.to_le_bytes(), &[], &[], &[]);
            let message = Message::decode(&bytes).unwrap();
            assert!(
                matches!(
                    resolver.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
                    DispatchOutcome::Fault(ServiceFault::Native(_))
                ),
                "storage{storage}command{id}"
            );
        }
        // Redirect reads its guest pointer before the unavailable dictionary key.
        let bytes = request(1, &42u64.to_le_bytes(), &[(0x4000, 1)], &[], &[]);
        let message = Message::decode(&bytes).unwrap();
        assert!(matches!(
            resolver.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
            DispatchOutcome::Fault(ServiceFault::Host(_))
        ));
        let bytes = request(1, &42u64.to_le_bytes(), &[(0x100, 8)], &[], &[]);
        let message = Message::decode(&bytes).unwrap();
        assert!(matches!(
            resolver.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        resolver.close().unwrap();
    }
    manager.close().unwrap();
    drop(content);
    std::fs::remove_dir_all(temp).unwrap();
}
