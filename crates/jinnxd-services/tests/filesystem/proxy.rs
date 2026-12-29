use super::*;
use jinnxd_catalog::{InstalledCatalog, LaunchOptions, ProgramMetadata};
use jinnxd_content::keys::KeySet;
use jinnxd_filesystem::{EmulatedStorage, ProcessRomFs, SaveRepository};
use jinnxd_services::filesystem::{ContentAccess, FsServices, FsTime, LoadedPrograms};
use std::sync::{Mutex, RwLock};
fn loaded(
    id: u64,
    data_flags: u64,
    descriptor_flags: u64,
    version: u8,
) -> Arc<jinnxd_catalog::LaunchContent> {
    let mut npdm = vec![0; 0x328];
    npdm[..4].copy_from_slice(b"META");
    npdm[0xc] = 1;
    npdm[0x70..0x74].copy_from_slice(&0x2ecu32.to_le_bytes());
    npdm[0x74..0x78].copy_from_slice(&0x3cu32.to_le_bytes());
    // ACI header is64, so use additional bytes below.
    npdm.resize(0x348, 0);
    npdm[0x74..0x78].copy_from_slice(&0x5cu32.to_le_bytes());
    npdm[0x78..0x7c].copy_from_slice(&0x80u32.to_le_bytes());
    npdm[0x7c..0x80].copy_from_slice(&0x26cu32.to_le_bytes());
    npdm[0x280..0x284].copy_from_slice(b"ACID");
    for (offset, value) in [
        (0x2a0, 0x240u32),
        (0x2a4, 44),
        (0x2a8, 0x26c),
        (0x2b0, 0x26c),
    ] {
        npdm[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    npdm[0x2c0] = version;
    npdm[0x2c4..0x2cc].copy_from_slice(&descriptor_flags.to_le_bytes());
    npdm[0x2ec..0x2f0].copy_from_slice(b"ACI0");
    npdm[0x2fc..0x304].copy_from_slice(&id.to_le_bytes());
    for (offset, value) in [(0x30c, 0x40u32), (0x310, 28), (0x314, 0x5c), (0x31c, 0x5c)] {
        npdm[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    npdm[0x32c] = version;
    npdm[0x330..0x338].copy_from_slice(&data_flags.to_le_bytes());
    launch_with(id, npdm)
}
/// `loaded` with the Switch 2 ACID, whose signature area is 0x100 bytes longer.
fn switch2_loaded(id: u64) -> Arc<jinnxd_catalog::LaunchContent> {
    let mut npdm = loaded(id, 0, 0, 1).metadata.bytes().unwrap().to_vec();
    npdm.splice(0x280..0x280, [0; 0x100]);
    for field in [0x70, 0x7c, 0x3a0, 0x3a8, 0x3b0] {
        let value = u32::from_le_bytes(npdm[field..field + 4].try_into().unwrap()) + 0x100;
        npdm[field..field + 4].copy_from_slice(&value.to_le_bytes());
    }
    launch_with(id, npdm)
}
fn launch_with(id: u64, npdm: Vec<u8>) -> Arc<jinnxd_catalog::LaunchContent> {
    let mut loaded = super::programs::launch(id);
    Arc::get_mut(&mut loaded).unwrap().metadata = ProgramMetadata::from_bytes(npdm).unwrap();
    loaded
}
fn owners(
    label: &str,
) -> (
    std::path::PathBuf,
    Arc<FsServices>,
    Arc<EmulatedStorage>,
    Arc<ProcessRomFs>,
) {
    owners_with_options(label, LaunchOptions::default())
}
fn owners_with_options(
    label: &str,
    options: LaunchOptions,
) -> (
    std::path::PathBuf,
    Arc<FsServices>,
    Arc<EmulatedStorage>,
    Arc<ProcessRomFs>,
) {
    owners_with_application_data(
        label,
        options,
        Arc::new(LoadedPrograms::new(
            crate::registry::create(0x1000000).unwrap().kernel.clone(),
        )),
        Arc::new(Mutex::new(jinnxd_catalog::AddOnContentCatalog::default())),
        Arc::new(|_, storage| Ok(storage)),
    )
}
fn owners_with_application_data(
    label: &str,
    options: LaunchOptions,
    programs: Arc<LoadedPrograms>,
    addons: Arc<Mutex<jinnxd_catalog::AddOnContentCatalog>>,
    romfs_mods: jinnxd_services::filesystem::RomFsMods,
) -> (
    std::path::PathBuf,
    Arc<FsServices>,
    Arc<EmulatedStorage>,
    Arc<ProcessRomFs>,
) {
    let temp = std::env::temp_dir().join(format!("jinnxd-proxy-{label}-{}", std::process::id()));
    let storage = Arc::new(EmulatedStorage::new(&temp).unwrap());
    let time = Arc::new(FsTime::new());
    let saves = Arc::new(SaveRepository::with_clock(
        storage.clone(),
        time.save_clock(),
    ));
    let romfs = Arc::new(ProcessRomFs::default());
    let content = Arc::new(ContentAccess::new(
        Arc::new(Mutex::new(InstalledCatalog::new(&temp).unwrap())),
        Arc::new(RwLock::new(KeySet::default())),
        options,
    ));
    (
        temp,
        Arc::new(FsServices::new(
            time,
            saves,
            content,
            romfs.clone(),
            programs,
            addons,
            romfs_mods,
        )),
        storage,
        romfs,
    )
}

#[path = "base_control.rs"]
mod base_control;
#[path = "base_mounts.rs"]
mod base_mounts;
#[path = "content_mounts.rs"]
mod content_mounts;
#[path = "control.rs"]
mod control;
#[path = "rights.rs"]
mod rights;
#[path = "time.rs"]
mod time;
fn set_process(pid: u64) -> Vec<u8> {
    let mut bytes = vec![0; 80];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&(15u32 | 0x80000000).to_le_bytes());
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    bytes[12..20].copy_from_slice(&pid.to_le_bytes());
    bytes[32..36].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[40..44].copy_from_slice(&1u32.to_le_bytes());
    bytes
}
#[test]
fn current_process_without_pid_routes_zero_after_base_disposal() {
    let (temp, owners, storage, romfs) = owners("descriptor-zero");
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    romfs
        .set(0, std::io::Cursor::new(b"zero".to_vec()))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut root = session(object.clone());
    object.close().unwrap();
    let mut guest = Guest::new();
    let mut bytes = vec![0; 48];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&(9u32 | 0x80000000).to_le_bytes());
    bytes[16..20].copy_from_slice(b"SFCI");
    bytes[24..28].copy_from_slice(&1u32.to_le_bytes());
    let message = Message::decode(&bytes).unwrap();
    assert_eq!(message.special_header_word(), Some(0));
    assert_eq!(message.pid(), None);
    assert_eq!(call(&mut root, &mut guest, &bytes).result, 0);
    assert_eq!(
        call(&mut root, &mut guest, &request(200, &[], &[], &[], &[])).result,
        0
    );
    let mut data = guest.sessions.remove(0);
    let mut read = vec![0; 16];
    read[8..16].copy_from_slice(&4u64.to_le_bytes());
    assert_eq!(
        call(
            &mut data,
            &mut guest,
            &request(0, &read, &[], &[], &[(0x800, 4)])
        )
        .result,
        0
    );
    assert_eq!(&guest.memory[0x800..0x804], b"zero");
    let bytes = request(1, &[], &[], &[], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        root.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    data.close().unwrap();
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}
#[test]
fn proxy_captures_authority_across_launch_and_wire_pid() {
    let (temp, owners, storage, romfs) = owners("authority");
    assert!(matches!(owners.proxy(), Err(ServiceFault::Native(_))));
    owners
        .initialize_application(&loaded(42, 1 << 21, 1 << 21, 1))
        .unwrap();
    let mut first = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut first, &mut guest, &request(18, &[], &[], &[], &[])).result,
        0
    );
    assert_eq!(guest.sessions.len(), 1);
    let mut sd = guest.sessions.remove(0);
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x105].copy_from_slice(b"/keep");
    let mut args = vec![0; 16];
    args[8..].copy_from_slice(&1i64.to_le_bytes());
    assert_eq!(
        call(
            &mut sd,
            &mut guest,
            &request(0, &args, &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    assert!(temp.join("sdcard/keep").is_file());
    sd.close().unwrap();
    owners
        .initialize_application(&loaded(43, 0, u64::MAX, 1))
        .unwrap();
    let mut second = session(owners.proxy().unwrap());
    assert_eq!(
        call(&mut second, &mut guest, &request(18, &[], &[], &[], &[])).result,
        6400 * 512 + 2
    );
    assert_eq!(call(&mut second, &mut guest, &set_process(42)).result, 0);
    assert_eq!(
        call(&mut second, &mut guest, &request(18, &[], &[], &[], &[])).result,
        6400 * 512 + 2
    );
    // The existing session retains its application binding.
    assert_eq!(
        call(&mut first, &mut guest, &request(18, &[], &[], &[], &[])).result,
        0
    );
    first.close().unwrap();
    second.close().unwrap();
    guest.sessions.clear();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}
#[test]
fn proxy_masks_debug_and_intersects_npdm_permissions() {
    let (temp, owners, storage, romfs) = owners("npdm-mask");
    let mut guest = Guest::new();
    for (data, descriptor, version) in [
        (1 << 21, 0, 1),
        (u64::MAX, u64::MAX, 0),
        (1 << 63 | 1 << 62, u64::MAX, 1),
    ] {
        owners
            .initialize_application(&loaded(42, data, descriptor, version))
            .unwrap();
        let mut root = session(owners.proxy().unwrap());
        assert_eq!(
            call(&mut root, &mut guest, &request(18, &[], &[], &[], &[])).result,
            6400 * 512 + 2
        );
        assert_eq!(
            call(
                &mut root,
                &mut guest,
                &request(130, &0u32.to_le_bytes(), &[], &[], &[])
            )
            .result,
            6400 * 512 + 2
        );
        assert!(guest.sessions.is_empty());
        root.close().unwrap();
    }
    assert!(!temp.join("sdcard").exists());
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}
#[test]
fn proxy_wire_pid_routes_romfs_and_replacement_revokes() {
    let (temp, owners, storage, romfs) = owners("romfs-pid");
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    romfs
        .set(99, std::io::Cursor::new(b"romfs".to_vec()))
        .unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    assert_eq!(call(&mut root, &mut guest, &set_process(99)).result, 0);
    assert_eq!(
        call(&mut root, &mut guest, &request(200, &[], &[], &[], &[])).result,
        0
    );
    assert_eq!(guest.sessions.len(), 1);
    let mut data = guest.sessions.remove(0);
    let mut args = vec![0; 16];
    args[8..].copy_from_slice(&5u64.to_le_bytes());
    assert_eq!(
        call(
            &mut data,
            &mut guest,
            &request(0, &args, &[], &[], &[(0x800, 8)])
        )
        .result,
        0
    );
    assert_eq!(
        &guest.memory[0x800..0x808],
        &[b'r', b'o', b'm', b'f', b's', 0xcc, 0xcc, 0xcc]
    );
    romfs
        .set(99, std::io::Cursor::new(b"new".to_vec()))
        .unwrap();
    let bytes = request(0, &args, &[], &[], &[(0x800, 8)]);
    assert!(matches!(
        NativeReceiver::new().dispatch(&mut data, &mut guest, &bytes),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(
        call(&mut data, &mut guest, &request(4, &[], &[], &[], &[])).data,
        5u64.to_le_bytes()
    );
    data.close().unwrap();
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn save_mount_paths_allow_characters_before_raw_backend_policy() {
    let name = b"odd:?\\name\0";
    let mut pfs = vec![0; 40 + name.len()];
    pfs[..4].copy_from_slice(b"PFS0");
    pfs[4..8].copy_from_slice(&1u32.to_le_bytes());
    pfs[8..12].copy_from_slice(&(name.len() as u32).to_le_bytes());
    pfs[24..32].copy_from_slice(&4u64.to_le_bytes());
    pfs[40..].copy_from_slice(name);
    pfs.extend_from_slice(b"data");
    let archive = jinnxd_content::partition::PartitionArchive::open(
        std::io::Cursor::new(pfs),
        jinnxd_content::partition::PartitionLimits {
            max_metadata_bytes: 1024,
            max_entries: 8,
        },
    )
    .unwrap();
    let fs = Arc::new(jinnxd_filesystem::PartitionFileSystem::new(archive));
    let mut normal = session(Arc::new(FileSystemService::new(fs.clone())));
    let mut save = session(Arc::new(FileSystemService::new_save(fs.clone())));
    let mut guest = Guest::new();
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100] = b'/';
    guest.memory[0x101..0x101 + name.len()].copy_from_slice(name);
    let bytes = request(8, &1u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[]);
    assert_eq!(call(&mut normal, &mut guest, &bytes).result, 6004 * 512 + 2);
    assert_eq!(call(&mut save, &mut guest, &bytes).result, 0);
    let mut file = guest.sessions.remove(0);
    let mut args = vec![0; 24];
    args[16..].copy_from_slice(&4i64.to_le_bytes());
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &request(0, &args, &[], &[], &[(0x800, 4)])
        )
        .data,
        4i64.to_le_bytes()
    );
    assert_eq!(&guest.memory[0x800..0x804], b"data");
    file.close().unwrap();
    normal.close().unwrap();
    save.close().unwrap();
}

#[test]
fn absent_owner_blocks_keep_npdm_permissions_without_span_reads() {
    let (temp, owners, storage, romfs) = owners("npdm-absent-owner");
    let mut guest = Guest::new();
    for header in [12usize, 20] {
        for (offset, size) in [(0i32, -1i32), (-1, 0), (i32::MAX, i32::MIN)] {
            let mut app = loaded(42, 1 << 21, 1 << 21, 1);
            let mut bytes = app.metadata.bytes().unwrap().to_vec();
            bytes[0x32c + header..0x330 + header].copy_from_slice(&offset.to_le_bytes());
            bytes[0x330 + header..0x334 + header].copy_from_slice(&size.to_le_bytes());
            Arc::get_mut(&mut app).unwrap().metadata = ProgramMetadata::from_bytes(bytes).unwrap();
            owners.initialize_application(&app).unwrap();
            let mut root = session(owners.proxy().unwrap());
            assert_eq!(
                call(&mut root, &mut guest, &request(18, &[], &[], &[], &[])).result,
                0
            );
            guest.sessions.clear();
            root.close().unwrap();
        }
    }
    // A positive owner size still reads the block and faults on a negative offset.
    let mut app = loaded(42, 1 << 21, 1 << 21, 1);
    let mut bytes = app.metadata.bytes().unwrap().to_vec();
    bytes[0x338..0x33c].copy_from_slice(&(-1i32).to_le_bytes());
    bytes[0x33c..0x340].copy_from_slice(&1i32.to_le_bytes());
    Arc::get_mut(&mut app).unwrap().metadata = ProgramMetadata::from_bytes(bytes).unwrap();
    assert!(matches!(
        owners.initialize_application(&app),
        Err(ServiceFault::Native(_))
    ));
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn proxy_dispose_keeps_romfs_and_children_but_revokes_base() {
    let (temp, owners, storage, romfs) = owners("dispose");
    owners
        .initialize_application(&loaded(42, 1 << 21, 1 << 21, 1))
        .unwrap();
    romfs
        .set(99, std::io::Cursor::new(b"romfs".to_vec()))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut root = session(object.clone());
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut root, &mut guest, &request(18, &[], &[], &[], &[])).result,
        0
    );
    let mut sd = guest.sessions.remove(0);
    object.close().unwrap();
    object.close().unwrap();
    for bytes in [
        request(18, &[], &[], &[], &[]),
        request(130, &0u32.to_le_bytes(), &[], &[], &[]),
    ] {
        let message = Message::decode(&bytes).unwrap();
        assert!(matches!(
            root.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    assert_eq!(call(&mut root, &mut guest, &set_process(99)).result, 0);
    assert_eq!(
        call(&mut root, &mut guest, &request(200, &[], &[], &[], &[])).result,
        0
    );
    let mut data = guest.sessions.remove(0);
    let mut args = vec![0; 16];
    args[8..].copy_from_slice(&5u64.to_le_bytes());
    assert_eq!(
        call(
            &mut data,
            &mut guest,
            &request(0, &args, &[], &[], &[(0x800, 5)])
        )
        .result,
        0
    );
    assert_eq!(&guest.memory[0x800..0x805], b"romfs");
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x105].copy_from_slice(b"/keep");
    args[8..].copy_from_slice(&1i64.to_le_bytes());
    assert_eq!(
        call(
            &mut sd,
            &mut guest,
            &request(0, &args, &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    assert!(temp.join("sdcard/keep").is_file());
    sd.close().unwrap();
    data.close().unwrap();
    root.close().unwrap();
    drop(object);
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn sd_accessibility_is_shared_and_requires_permission_to_change() {
    let (temp, owners, storage, romfs) = owners("sd-accessibility");
    owners
        .initialize_application(&loaded(42, 1 << 21, 1 << 21, 1))
        .unwrap();
    let mut first = session(owners.proxy().unwrap());
    let mut second = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    let read = request(631, &[], &[], &[], &[]);
    let reply = call(&mut first, &mut guest, &read);
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, [1]);
    assert_eq!(
        call(&mut first, &mut guest, &request(630, &[0], &[], &[], &[])).result,
        0
    );
    assert_eq!(call(&mut second, &mut guest, &read).data, [0]);
    // Changing accessibility does not remove the mounted SD filesystem.
    assert_eq!(
        call(&mut second, &mut guest, &request(18, &[], &[], &[], &[])).result,
        0
    );
    assert_eq!(guest.sessions.len(), 1);
    assert_eq!(
        call(
            &mut second,
            &mut guest,
            &request(630, &[255], &[], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(call(&mut first, &mut guest, &read).data, [1]);
    owners.initialize_application(&loaded(43, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    assert_eq!(call(&mut denied, &mut guest, &read).data, [1]);
    assert_eq!(
        call(&mut denied, &mut guest, &request(630, &[0], &[], &[], &[])).result,
        6400 * 512 + 2
    );
    assert_eq!(call(&mut first, &mut guest, &read).data, [1]);
    first.close().unwrap();
    second.close().unwrap();
    denied.close().unwrap();
    guest.sessions.clear();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn sd_accessibility_faults_after_base_disposal() {
    let (temp, owners, storage, romfs) = owners("sd-accessibility-close");
    owners
        .initialize_application(&loaded(42, 1 << 21, 1 << 21, 1))
        .unwrap();
    let object = owners.proxy().unwrap();
    object.close().unwrap();
    let mut root = session(object);
    let mut guest = Guest::new();
    for bytes in [
        request(630, &[0], &[], &[], &[]),
        request(631, &[], &[], &[], &[]),
    ] {
        let message = Message::decode(&bytes).unwrap();
        assert!(matches!(
            root.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    let mut fresh = session(owners.proxy().unwrap());
    assert_eq!(
        call(&mut fresh, &mut guest, &request(631, &[], &[], &[], &[])).data,
        [1]
    );
    fresh.close().unwrap();
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn status_counts_shared_indexes_and_consumes_first_access() {
    use jinnxd_filesystem::{ExtraData, SaveAttribute};
    let (temp, owners, storage, romfs) = owners("status-index");
    let repository = owners.save_repository();
    let system = SaveAttribute::new(0, [0; 2], 0x8000_0000_0000_1234, 0, 0, 0);
    let system_id = repository.create(0, system, ExtraData::default()).unwrap();
    repository.set_state(0, system_id, 3).unwrap();
    repository
        .create(
            1,
            SaveAttribute::new(42, [1, 2], 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    owners
        .initialize_application(&loaded(42, 1 << 5, 1 << 5, 1))
        .unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    let status = request(800, &[], &[], &[], &[]);
    let reply = call(&mut root, &mut guest, &status);
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data.len(), 128);
    assert_eq!(reply.data[44..48], 2i32.to_le_bytes());
    assert!(
        reply.data[..44]
            .iter()
            .chain(reply.data[48..].iter())
            .all(|&b| b == 0)
    );
    assert_eq!(repository.list(0).unwrap()[0].1.state(), 3);
    assert!(
        temp.join(format!("bis/system/save/{system_id:016x}"))
            .is_dir()
    );
    // The status backend wins the index's first-open token without cleanup.
    assert_eq!(
        call(&mut root, &mut guest, &request(61, &[1], &[], &[], &[])).result,
        0
    );
    assert_eq!(repository.list(0).unwrap()[0].1.state(), 3);
    assert_eq!(
        call(&mut root, &mut guest, &status).data[44..48],
        2i32.to_le_bytes()
    );
    root.close().unwrap();
    guest.sessions.clear();
    drop(repository);
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[path = "../support/mod.rs"]
mod native_support;

#[test]
fn filesystem_factories_capture_launch_and_serve_sm_lookup() {
    use jinnxd_ipc::sm::ServiceName;
    use jinnxd_kernel::{
        MemorySize, SvcCall,
        service_host::{HostedOptions, ServiceStorage, start_hle},
    };
    use jinnxd_services::filesystem::{
        SplService, hle_factories, process_services::ProcessServices,
    };
    let runtime = Arc::new(native_support::GuestRuntime::new());
    let fs_owner = start_hle(
        &runtime.processes,
        b"Fs",
        HostedOptions {
            storage: ServiceStorage::Hle { sm_server: false },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        },
        None,
    )
    .unwrap();
    let fs_server = fs_owner.wait_ready().unwrap();
    let (temp, owners, storage, romfs) = owners("hle-factories");
    let kernel = runtime.processes.lock().unwrap().kernel.clone();
    let spl = Arc::new(SplService::new(MemorySize::GiB4, 0));
    for (name, factory) in hle_factories(
        owners.clone(),
        fs_server.clone(),
        spl,
        Arc::new(ProcessServices::new(
            kernel,
            jinnxd_content::GuestTarget::Nx1,
        )),
    ) {
        if name == ServiceName(*b"fsp-srv\0") {
            let bytes = request(1, &[], &[], &[], &[]);
            let message = Message::decode(&bytes).unwrap();
            let mut guest = Guest::new();
            let context = RequestContext {
                protocol: Protocol::Cmif,
                command_id: 1,
                data: &[],
                message: &message,
                objects: Vec::new(),
                buffers: Vec::new(),
                receive_buffers: Vec::new(),
                publication: None,
                host: &mut guest,
            };
            assert!(matches!(
                factory(&context),
                Err(jinnxd_ipc::sm::SmHostFault::Native(_))
            ));
        }
        runtime.services.register_factory(name, factory).unwrap();
    }
    owners
        .initialize_application(&loaded(42, 1 << 21, 1 << 21, 1))
        .unwrap();
    let (client, thread) = runtime.client();
    let captured_owners = owners.clone();
    let captured_server = fs_server.clone();
    let common_runtime = runtime.clone();
    runtime.execute(&client, thread, move |thread, sm| {
        let first = sm.get_service(thread, ServiceName(*b"fsp-srv\0"))?;
        let response = native_support::request(thread, first, 18, &[], false)?;
        let decoded = Message::decode(&response).unwrap();
        assert_eq!(
            u32::from_le_bytes(
                decoded.cmif_data(CmifAlignment::MessageStart).unwrap()[8..12]
                    .try_into()
                    .unwrap()
            ),
            0
        );
        let child = decoded.move_handles().next().unwrap();
        assert_eq!(captured_server.session_handles().len(), 2);
        captured_owners
            .initialize_application(&loaded(43, 0, 0, 1))
            .unwrap();
        let second = sm.get_service(thread, ServiceName(*b"fsp-srv\0"))?;
        let response = native_support::request(thread, second, 18, &[], false)?;
        assert_eq!(
            u32::from_le_bytes(
                Message::decode(&response)
                    .unwrap()
                    .cmif_data(CmifAlignment::MessageStart)
                    .unwrap()[8..12]
                    .try_into()
                    .unwrap()
            ),
            6400 * 512 + 2
        );
        let response = native_support::request(thread, first, 630, &[0], false)?;
        assert_eq!(
            u32::from_le_bytes(
                Message::decode(&response)
                    .unwrap()
                    .cmif_data(CmifAlignment::MessageStart)
                    .unwrap()[8..12]
                    .try_into()
                    .unwrap()
            ),
            0
        );
        let response = native_support::request(thread, second, 631, &[], false)?;
        assert_eq!(
            Message::decode(&response)
                .unwrap()
                .cmif_data(CmifAlignment::MessageStart)
                .unwrap()[16],
            0
        );
        let random = sm.get_service(thread, ServiceName(*b"csrng\0\0\0"))?;
        let common = common_runtime.common_server();
        assert_ne!(captured_server.process_id(), common.process_id());
        assert_eq!(common.session_handles().len(), 1);
        let loader = sm.get_service(thread, ServiceName(*b"fsp-ldr\0"))?;
        assert_eq!(common.session_handles().len(), 2);
        assert_eq!(captured_server.session_handles().len(), 3);
        for handle in [first, child, second, random, loader] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: handle as i32
                    })?
                    .result,
                0
            );
        }
        Ok(())
    });
    drop(fs_owner);
    drop(fs_server);
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn first_status_counts_unloaded_index_without_cleanup() {
    use jinnxd_filesystem::{ExtraData, SaveAttribute};
    let (temp, original, storage, romfs) = owners("status-unloaded");
    let repository = original.save_repository();
    let system = SaveAttribute::new(0, [0; 2], 0x8000_0000_0000_1234, 0, 0, 0);
    let system_id = repository.create(0, system, ExtraData::default()).unwrap();
    repository.set_state(0, system_id, 3).unwrap();
    repository
        .create(
            1,
            SaveAttribute::new(42, [1, 2], 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    let content = original.content_access();
    drop(repository);
    drop(original);
    let time = Arc::new(FsTime::new());
    let fresh_repository = Arc::new(SaveRepository::with_clock(
        storage.clone(),
        time.save_clock(),
    ));
    let owners = Arc::new(FsServices::new(
        time,
        fresh_repository.clone(),
        content,
        romfs.clone(),
        Arc::new(LoadedPrograms::new(
            crate::registry::create(0x1000000).unwrap().kernel.clone(),
        )),
        Arc::new(Mutex::new(jinnxd_catalog::AddOnContentCatalog::default())),
        Arc::new(|_, storage| Ok(storage)),
    ));
    owners
        .initialize_application(&loaded(42, 1 << 5, 1 << 5, 1))
        .unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    let status = request(800, &[], &[], &[], &[]);
    let reply = call(&mut root, &mut guest, &status);
    assert_eq!(reply.result, 0);
    assert_eq!(
        reply.data[44..48],
        0i32.to_le_bytes(),
        "status must count the still-unloaded owner without accessing committed rows"
    );
    assert!(
        temp.join(format!("bis/system/save/{system_id:016x}"))
            .is_dir()
    );
    assert_eq!(
        call(&mut root, &mut guest, &request(61, &[1], &[], &[], &[])).result,
        0
    );
    assert_eq!(fresh_repository.list(0).unwrap()[0].1.state(), 3);
    assert_eq!(
        call(&mut root, &mut guest, &status).data[44..48],
        2i32.to_le_bytes()
    );
    root.close().unwrap();
    guest.sessions.clear();
    drop(fresh_repository);
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}
