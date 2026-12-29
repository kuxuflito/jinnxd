#[path = "../../jinnxd-kernel/tests/support/kernel.rs"]
mod test_kernel;
use jinnxd_catalog::{InstalledCatalog, LaunchOptions, StorageId};
use jinnxd_content::{keys::KeySet, nca::NcaEncoding};
use jinnxd_services::{
    filesystem::ContentAccess,
    system::{
        time::{DEFAULT_SOURCE_ID, TimeState},
        timezone_service::{TimeZoneFailure, TimeZoneState},
    },
};
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex, RwLock};
fn time() -> TimeState {
    TimeState::new(
        &test_kernel::wake(),
        Arc::new(jinnxd_kernel::SharedMemory::new(
            jinnxd_kernel::MemoryPages::new(0x1000).unwrap(),
            0,
            jinnxd_kernel::Permission::None,
            jinnxd_kernel::Permission::Read,
        )),
        Arc::new(|| (123, 1)),
        100,
    )
    .unwrap()
}
fn content(
    name: &str,
    files: Option<&[(&str, &[u8])]>,
) -> (
    std::path::PathBuf,
    Arc<ContentAccess>,
    Arc<Mutex<InstalledCatalog>>,
) {
    content_title(name, 0x010000000000080e, files)
}
fn content_title(
    name: &str,
    title: u64,
    files: Option<&[(&str, &[u8])]>,
) -> (
    std::path::PathBuf,
    Arc<ContentAccess>,
    Arc<Mutex<InstalledCatalog>>,
) {
    let root = std::env::temp_dir().join(format!("jinnxd-system-{name}-{}", std::process::id()));
    let mut catalog = InstalledCatalog::new(&root).unwrap();
    if let Some(files) = files {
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
        nca[0x210..0x218].copy_from_slice(&title.to_le_bytes());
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
        let dir = catalog
            .storage_directory(StorageId::System)
            .unwrap()
            .unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("112233445566778899aabbccddeeff00.nca"), nca).unwrap();
    }
    let keys = KeySet::default();
    let options = LaunchOptions {
        encoding: NcaEncoding::Decrypted,
        ..Default::default()
    };
    catalog.refresh(&keys, options).unwrap();
    let catalog = Arc::new(Mutex::new(catalog));
    (
        root,
        Arc::new(ContentAccess::new(
            catalog.clone(),
            Arc::new(RwLock::new(keys)),
            options,
        )),
        catalog,
    )
}
fn zone() -> Vec<u8> {
    let mut bytes = vec![0; 44];
    bytes[36..40].copy_from_slice(&1i32.to_be_bytes());
    bytes[40..44].copy_from_slice(&4i32.to_be_bytes());
    bytes.extend(3600i32.to_be_bytes());
    bytes.extend([0, 0]);
    bytes.extend(b"ONE\0");
    bytes
}
#[test]
fn bundled_timezones_supply_rules_and_daylight_saving() {
    let (root, content, _) = content("tz-absent", None);
    let state = TimeZoneState::new(content).unwrap();
    let time = time();
    state.initialize("Invalid/Name", &time).unwrap();
    assert_eq!(state.device_location().unwrap(), "UTC");
    assert_eq!(state.updated_time().unwrap(), time.steady_point());
    assert_ne!(state.version().unwrap(), [0; 16]);
    let names = state
        .load_names(0, state.location_count().unwrap())
        .unwrap();
    assert!(names.len() > 500);
    assert_eq!(state.load_names(1, 1).unwrap(), names[1..2]);
    for name in &names {
        state
            .set_device(name)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
    // IANA zic output independently decoded with Python zoneinfo, including
    // the spring gap, southern seasons, a quarter-hour offset and post-2038 dates.
    for (name, stamp, offset, dst) in [
        ("America/New_York", 1_710_053_999, -18_000i32, 0i32),
        ("America/New_York", 1_710_054_000, -14_400, 1),
        ("America/New_York", 2_540_246_400, -14_400, 1),
        ("America/Santiago", 2_524_608_000, -10_800, 1),
        ("America/Santiago", 2_540_246_400, -14_400, 0),
        ("Asia/Kathmandu", 3_155_760_000, 20_700, 0),
        ("America/Havana", 1_793_577_600, -14_400, 1),
    ] {
        state.set_device(name).unwrap();
        let calendar = state.calendar(stamp).unwrap();
        assert_eq!(&calendar[24..28], &dst.to_le_bytes(), "{name}");
        assert_eq!(&calendar[28..32], &offset.to_le_bytes(), "{name}");
        assert_eq!(state.posix(&calendar).unwrap(), stamp, "{name}");
    }
    assert!(matches!(
        state.set_device("Invalid/Name"),
        Err(TimeZoneFailure::Result(_))
    ));
    drop(state);
    std::fs::remove_dir_all(root).unwrap();
}
#[test]
fn timezone_cache_and_rule_load_from_owned_archive() {
    let rule = zone();
    let (root, content, _) = content(
        "tz-archive",
        Some(&[
            ("binaryList.txt", b"UTC\r\nArea/One\n"),
            ("zoneinfo/UTC", &rule),
            ("zoneinfo/Area/One", &rule),
        ]),
    );
    let state = TimeZoneState::new(content).unwrap();
    let time = time();
    state.initialize("Area/One", &time).unwrap();
    let point = time.steady_point();
    assert_eq!(point.source_id, DEFAULT_SOURCE_ID);
    assert_eq!(point.seconds, 123);
    assert_eq!(state.device_location().unwrap(), "Area/One");
    assert_eq!(state.location_count().unwrap(), 2);
    assert_eq!(state.updated_time().unwrap(), point);
    assert_eq!(state.load_names(1, 1).unwrap(), ["Area/One"]);
    assert_eq!(state.load_names(1, 2).unwrap(), ["Area/One"]);
    let calendar = state.calendar(0).unwrap();
    assert_eq!(calendar[4], 1);
    assert_eq!(&calendar[16..20], b"ONE\0");
    state.set_device("UTC").unwrap();
    assert_eq!(&state.calendar(0).unwrap()[28..32], &3600i32.to_le_bytes());
    drop(state);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn timezone_keeps_installed_errors_and_uses_bundle_on_removal() {
    let binary = zone();
    let (root, content, catalog) = content(
        "tz-availability",
        Some(&[("binaryList.txt", b"UTC\n"), ("zoneinfo/UTC", &binary)]),
    );
    let state = TimeZoneState::new(content).unwrap();
    state.initialize("UTC", &time()).unwrap();
    let directory = catalog
        .lock()
        .unwrap()
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap();
    let archive = directory.join("112233445566778899aabbccddeeff00.nca");
    let mut bytes = std::fs::read(&archive).unwrap();
    bytes[0x240..0x250].fill(0);
    std::fs::write(&archive, bytes).unwrap();
    assert!(matches!(
        state.set_device("UTC"),
        Err(TimeZoneFailure::Fault(_))
    ));
    assert!(state.initialize("UTC", &time()).is_err());
    std::fs::remove_file(archive).unwrap();
    state.set_device("UTC").unwrap();
    assert_eq!(state.calendar(0).unwrap()[4], 0);
    assert!(matches!(
        state.set_device("Invalid"),
        Err(TimeZoneFailure::Result(_))
    ));
    drop(state);
    drop(catalog);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn timezone_list_detects_utf32_before_utf16_and_splits_lines() {
    let rule = zone();
    for (name, little_endian) in [("tz-utf32-le", true), ("tz-utf32-be", false)] {
        let mut list = if little_endian {
            vec![0xff, 0xfe, 0, 0]
        } else {
            vec![0, 0, 0xfe, 0xff]
        };
        for character in "UTC\r\nArea/One\r".chars() {
            let encoded = if little_endian {
                (character as u32).to_le_bytes()
            } else {
                (character as u32).to_be_bytes()
            };
            list.extend(encoded);
        }
        let (root, content, _) = content(
            name,
            Some(&[
                ("binaryList.txt", &list),
                ("zoneinfo/UTC", &rule),
                ("zoneinfo/Area/One", &rule),
            ]),
        );
        let state = TimeZoneState::new(content).unwrap();
        state.initialize("Area/One", &time()).unwrap();
        assert_eq!(state.device_location().unwrap(), "Area/One");
        assert_eq!(state.load_names(0, 2).unwrap(), ["UTC", "Area/One"]);
        drop(state);
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn timezone_utf16_list_replaces_trailing_odd_byte() {
    let rule = zone();
    for (name, little_endian) in [("tz-utf16-le", true), ("tz-utf16-be", false)] {
        let mut list = if little_endian {
            vec![0xff, 0xfe]
        } else {
            vec![0xfe, 0xff]
        };
        for unit in "UTC\nArea/One\n".encode_utf16() {
            list.extend(if little_endian {
                unit.to_le_bytes()
            } else {
                unit.to_be_bytes()
            });
        }
        list.push(b'X');
        let (root, content, _) = content(
            name,
            Some(&[
                ("binaryList.txt", &list),
                ("zoneinfo/UTC", &rule),
                ("zoneinfo/Area/One", &rule),
            ]),
        );
        let state = TimeZoneState::new(content).unwrap();
        state.initialize("Area/One", &time()).unwrap();
        assert_eq!(state.location_count().unwrap(), 3);
        assert_eq!(
            state.load_names(0, 3).unwrap(),
            ["UTC", "Area/One", "\u{fffd}"]
        );
        drop(state);
        std::fs::remove_dir_all(root).unwrap();
    }
}

struct FirmwareMemory(jinnxd_memory::GuestAddressSpace);
impl jinnxd_ipc::ServiceHost for FirmwareMemory {
    fn read(&mut self, address: u64, out: &mut [u8]) -> Result<(), u32> {
        self.0.read(address, out).map_err(|_| 1)
    }
    fn write(&mut self, address: u64, data: &[u8]) -> Result<(), u32> {
        self.0.write(address, data).map_err(|_| 1)
    }
    fn export_session(
        &mut self,
        _: jinnxd_ipc::ServiceSession,
        _: jinnxd_ipc::SessionExport,
    ) -> Result<u32, jinnxd_ipc::ServiceFault> {
        panic!("firmware returns no session")
    }
}
fn firmware_request(
    firmware_data: [u8; 0x100],
    command: u32,
    output: bool,
) -> (jinnxd_ipc::DispatchOutcome, FirmwareMemory) {
    use jinnxd_ipc::*;
    let mut wire = vec![0; 40 + usize::from(output) * 8];
    wire[..4].copy_from_slice(&4u32.to_le_bytes());
    wire[4..8].copy_from_slice(&(8u32 | if output { 3 << 10 } else { 0 }).to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    wire[24..28].copy_from_slice(&command.to_le_bytes());
    if output {
        wire[40..].copy_from_slice(&(0x800u64 | (1u64 << 48)).to_le_bytes());
    }
    let message = Message::decode(&wire).unwrap();
    let backing = jinnxd_memory::GuestBacking::new(0x1000).unwrap();
    let mut space = jinnxd_memory::GuestAddressSpace::new(backing, 16).unwrap();
    space.map(0, 0, 0x1000).unwrap();
    space.fill(0, 0x1000, 0xa5).unwrap();
    let mut host = FirmwareMemory(space);
    let (_, factory) = jinnxd_services::system::registrations::settings_hle_registrations(
        Arc::new(RwLock::new(Default::default())),
        firmware_data,
    )
    .into_iter()
    .find(|(name, _)| *name == sm::ServiceName::decode(b"set:sys").unwrap())
    .unwrap();
    let service = factory(&RequestContext {
        protocol: Protocol::Cmif,
        command_id: command,
        data: &[],
        message: &message,
        objects: Vec::new(),
        buffers: Vec::new(),
        receive_buffers: Vec::new(),
        host: &mut host,
        publication: None,
    })
    .unwrap()
    .object;
    let mut session = ServiceSession::new(
        service,
        ServiceProfile::Hle,
        BufferRange {
            address: 0x800,
            size: 0x100,
        },
        DomainPool::new(8, 2),
    );
    (
        session.dispatch(&message, CmifAlignment::MessageStart, &mut host),
        host,
    )
}

fn select_firmware(
    catalog: &Mutex<InstalledCatalog>,
) -> jinnxd_catalog::Result<jinnxd_catalog::SystemVersion> {
    jinnxd_catalog::FirmwareManager::runtime_version_in(
        &mut catalog.lock().unwrap(),
        &KeySet::default(),
        LaunchOptions {
            encoding: NcaEncoding::Decrypted,
            ..Default::default()
        },
    )
    .map(|runtime| runtime.version)
}
#[test]
fn firmware_baseline_agrees_with_runtime_and_fills_response() {
    for command in [3, 4] {
        let (root, _, catalog) = content_title(
            &format!("firmware-default-{command}"),
            0x0100000000000809,
            None,
        );
        assert!(
            jinnxd_catalog::FirmwareManager::new(
                InstalledCatalog::new(&root).unwrap(),
                root.join("scratch"),
            )
            .current_version(
                &KeySet::default(),
                LaunchOptions {
                    encoding: NcaEncoding::Decrypted,
                    ..Default::default()
                },
            )
            .unwrap()
            .is_none()
        );
        let runtime = select_firmware(&catalog).unwrap();
        let (outcome, memory) = firmware_request(runtime.data, command, true);
        let jinnxd_ipc::DispatchOutcome::Reply(response) = outcome else {
            panic!("firmware reply")
        };
        assert_eq!(response.reply.result, 0);
        assert_eq!(response.pointers[0].size, 0x100);
        let mut bytes = [0; 256];
        memory.0.read(0x800, &mut bytes).unwrap();
        assert_eq!((runtime.major, runtime.minor, runtime.micro), (3, 0, 0));
        assert_eq!(&bytes[..3], &[runtime.major, runtime.minor, runtime.micro]);
        let version = std::ffi::CStr::from_bytes_until_nul(&bytes[0x68..0x80]).unwrap();
        assert_eq!(version.to_str().unwrap(), runtime.version_string);
        assert_eq!(&bytes[0xa6..], &[0; 90]);
        let mut tail = [0];
        memory.0.read(0x900, &mut tail).unwrap();
        assert_eq!(tail, [0xa5]);
        std::fs::remove_dir_all(root).unwrap();
    }
}
#[test]
fn installed_firmware_does_not_overwrite_response_tail() {
    let payload: Vec<u8> = (0..300).map(|i| (i % 251) as u8).collect();
    let (root, _, catalog) = content_title(
        "firmware-installed",
        0x0100000000000809,
        Some(&[("file", &payload)]),
    );
    let runtime = select_firmware(&catalog).unwrap();
    let (outcome, memory) = firmware_request(runtime.data, 4, true);
    let jinnxd_ipc::DispatchOutcome::Reply(response) = outcome else {
        panic!("firmware reply")
    };
    assert_eq!(response.reply.result, 0);
    assert_eq!(response.pointers[0].size, 256);
    let mut output = [0; 301];
    memory.0.read(0x800, &mut output).unwrap();
    assert_eq!(&output[..256], &payload[..256]);
    assert_eq!(output[0], runtime.major);
    assert_eq!(output[1], runtime.minor);
    assert_eq!(output[2], runtime.micro);
    assert_eq!(&output[256..], &[0xa5; 45]);
    std::fs::remove_dir_all(root).unwrap();
}
#[test]
fn firmware_selection_keeps_installed_file_errors() {
    let (root, _, catalog) = content_title(
        "firmware-missing-file",
        0x0100000000000809,
        Some(&[("other", b"other")]),
    );
    assert!(matches!(
        select_firmware(&catalog),
        Err(jinnxd_catalog::CatalogError::Fs(_))
    ));
    let dir = catalog
        .lock()
        .unwrap()
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap();
    std::fs::write(
        dir.join("112233445566778899aabbccddeeff00.nca"),
        b"bad header",
    )
    .unwrap();
    assert!(select_firmware(&catalog).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn firmware_archive_without_data_keeps_failure() {
    let (root, _, catalog) = content_title(
        "firmware-no-data",
        0x0100000000000809,
        Some(&[("file", b"unused")]),
    );
    let dir = catalog
        .lock()
        .unwrap()
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap();
    let path = dir.join("112233445566778899aabbccddeeff00.nca");
    let mut nca = std::fs::read(&path).unwrap();
    nca[0x240..0x280].fill(0);
    std::fs::write(path, nca).unwrap();
    assert!(matches!(
        select_firmware(&catalog),
        Err(jinnxd_catalog::CatalogError::InvalidFirmware(_))
    ));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn truncated_firmware_prevents_profile_selection() {
    let (root, _, catalog) = content_title(
        "firmware-truncated",
        0x0100000000000809,
        Some(&[("file", &[19, 0, 0])]),
    );
    assert!(matches!(
        select_firmware(&catalog),
        Err(jinnxd_catalog::CatalogError::Io(error))
            if error.kind() == std::io::ErrorKind::UnexpectedEof
    ));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn firmware_requires_descriptor_before_writing() {
    let (outcome, memory) = firmware_request([7; 0x100], 4, false);
    assert!(matches!(
        outcome,
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Native(error))
            if error.is::<std::io::Error>()
    ));
    let mut bytes = [0; 256];
    memory.0.read(0x800, &mut bytes).unwrap();
    assert_eq!(bytes, [0xa5; 256]);
}
