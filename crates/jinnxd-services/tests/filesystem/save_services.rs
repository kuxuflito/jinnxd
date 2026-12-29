use super::*;
use jinnxd_catalog::{InstalledCatalog, LaunchContent, LaunchOptions, ProgramMetadata};
use jinnxd_content::{keys::KeySet, nacp::Nacp};
use jinnxd_filesystem::{EmulatedStorage, ProcessRomFs, SaveAttribute, SaveRepository};
use jinnxd_services::filesystem::{ContentAccess, FsServices, FsTime};
use std::sync::{
    Mutex, RwLock,
    atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
const DENIED: u32 = 2 | (6400 << 9);
const UID: [u64; 2] = [0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00];
fn loaded(program: u64, bits: u64, owner: Option<(u64, u8)>) -> LaunchContent {
    let fac_size = if owner.is_some() { 44usize } else { 28 };
    let mut npdm = vec![0; 0x32c + fac_size];
    npdm[..4].copy_from_slice(b"META");
    npdm[0xc] = 1;
    for (offset, value) in [
        (0x70, 0x2ecu32),
        (0x74, 64 + fac_size as u32),
        (0x78, 0x80),
        (0x7c, 0x26c),
        (0x2a0, 0x240),
        (0x2a4, 44),
        (0x2a8, 0x26c),
        (0x2b0, 0x26c),
        (0x30c, 0x40),
        (0x310, fac_size as u32),
        (0x314, 64 + fac_size as u32),
        (0x31c, 64 + fac_size as u32),
    ] {
        npdm[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    npdm[0x280..0x284].copy_from_slice(b"ACID");
    npdm[0x2c0] = 1;
    npdm[0x2c4..0x2cc].copy_from_slice(&bits.to_le_bytes());
    npdm[0x2ec..0x2f0].copy_from_slice(b"ACI0");
    npdm[0x2fc..0x304].copy_from_slice(&program.to_le_bytes());
    npdm[0x32c] = 1;
    npdm[0x330..0x338].copy_from_slice(&bits.to_le_bytes());
    if let Some((owner, access)) = owner {
        npdm[0x340..0x344].copy_from_slice(&28u32.to_le_bytes());
        npdm[0x344..0x348].copy_from_slice(&16u32.to_le_bytes());
        npdm[0x348..0x34c].copy_from_slice(&1u32.to_le_bytes());
        npdm[0x34c] = access;
        npdm[0x350..0x358].copy_from_slice(&owner.to_le_bytes());
    }
    LaunchContent {
        source: "save-test.nro".into(),
        application_id: program,
        program_id: program,
        program_index: 0,
        metadata: ProgramMetadata::from_bytes(npdm).unwrap(),
        control: Nacp::empty(),
        modules: Vec::new(),
        exefs: None,
        romfs: None,
        content_metadata: None,
        homebrew: true,
        program_name: "save fixture".into(),
        display_version: String::new(),
        add_on_content: Default::default(),
    }
}
struct Saves {
    path: std::path::PathBuf,
    storage: Arc<EmulatedStorage>,
    repository: Arc<SaveRepository>,
    services: Arc<FsServices>,
}
impl Saves {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "jinnxd-save-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let storage = Arc::new(EmulatedStorage::new(&path).unwrap());
        let time = Arc::new(FsTime::new());
        let repository = Arc::new(SaveRepository::with_clock(
            storage.clone(),
            time.save_clock(),
        ));
        let content = Arc::new(ContentAccess::new(
            Arc::new(Mutex::new(InstalledCatalog::new(&path).unwrap())),
            Arc::new(RwLock::new(KeySet::default())),
            LaunchOptions::default(),
        ));
        let services = Arc::new(FsServices::new(
            time,
            repository.clone(),
            content,
            Arc::new(ProcessRomFs::default()),
            Arc::new(jinnxd_services::filesystem::LoadedPrograms::new(
                crate::registry::create(0x800000).unwrap().kernel.clone(),
            )),
            Arc::new(Mutex::new(jinnxd_catalog::AddOnContentCatalog::default())),
            Arc::new(|_, storage| Ok(storage)),
        ));
        Self {
            path,
            storage,
            repository,
            services,
        }
    }
    fn proxy(&self, program: u64, bits: u64, owner: Option<(u64, u8)>) -> ServiceSession {
        self.services
            .initialize_application(&loaded(program, bits, owner))
            .unwrap();
        session(self.services.proxy().unwrap())
    }
}
impl Drop for Saves {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.path).unwrap();
    }
}
fn attribute(program: u64) -> SaveAttribute {
    SaveAttribute::new(program, UID, 0, 1, 0, 0)
}
fn create_data(attribute: SaveAttribute, owner: u64) -> Vec<u8> {
    let mut data = attribute.0.to_vec();
    let mut creation = vec![0; 64];
    creation[..8].copy_from_slice(&4096i64.to_le_bytes());
    creation[8..16].copy_from_slice(&4096i64.to_le_bytes());
    creation[16..24].copy_from_slice(&0x4000i64.to_le_bytes());
    creation[24..32].copy_from_slice(&owner.to_le_bytes());
    creation[36] = 1;
    data.extend(creation);
    data.extend([0; 16]);
    data
}
fn open_data(attribute: SaveAttribute) -> Vec<u8> {
    let mut data = 1u64.to_le_bytes().to_vec();
    data.extend(attribute.0);
    data
}
fn create(
    proxy: &mut ServiceSession,
    guest: &mut Guest,
    attribute: SaveAttribute,
    owner: u64,
) -> u32 {
    call(
        proxy,
        guest,
        &request(22, &create_data(attribute, owner), &[], &[], &[]),
    )
    .result
}
fn open(
    proxy: &mut ServiceSession,
    guest: &mut Guest,
    attribute: SaveAttribute,
    readonly: bool,
) -> ServiceSession {
    assert_eq!(
        call(
            proxy,
            guest,
            &request(
                if readonly { 53 } else { 51 },
                &open_data(attribute),
                &[],
                &[],
                &[]
            )
        )
        .result,
        0
    );
    assert_eq!(
        guest.sessions.len(),
        1,
        "successful save open must export its filesystem"
    );
    guest.sessions.remove(0)
}
fn path(guest: &mut Guest) {
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x105].copy_from_slice(b"/data");
}
#[test]
fn account_save_commit_reopens_content_and_preserves_uid_order() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    let attribute = attribute(42);
    assert_eq!(create(&mut proxy, &mut guest, attribute, 42), 0);
    let rows = owners.repository.list(1).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].0.0[8..16], UID[0].to_le_bytes());
    assert_eq!(rows[0].0.0[16..24], UID[1].to_le_bytes());
    let mut filesystem = open(&mut proxy, &mut guest, attribute, false);
    path(&mut guest);
    let mut args = vec![0; 16];
    args[8..].copy_from_slice(&4i64.to_le_bytes());
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(0, &args, &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(8, &3u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    let mut file = guest.sessions.remove(0);
    guest.memory[0x500..0x504].copy_from_slice(b"save");
    let mut args = vec![0; 24];
    args[16..].copy_from_slice(&4i64.to_le_bytes());
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &request(1, &args, &[], &[(0x500, 4)], &[])
        )
        .result,
        0
    );
    file.close().unwrap();
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(10, &[], &[], &[], &[])
        )
        .result,
        0
    );
    filesystem.close().unwrap();
    // A fresh repository sees the committed index and bytes, not a service-side cache.
    let reopened = SaveRepository::new(owners.storage.clone());
    let save = reopened.open(1, &attribute, false).unwrap();
    let mut bytes = [0; 4];
    save.open_file("/data", jinnxd_filesystem::OpenMode::READ)
        .unwrap()
        .read(0, &mut bytes)
        .unwrap();
    assert_eq!(&bytes, b"save");
    drop(save);
    let mut filesystem = open(&mut proxy, &mut guest, attribute, true);
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(8, &1u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    let mut file = guest.sessions.remove(0);
    let reply = call(
        &mut file,
        &mut guest,
        &request(0, &args, &[], &[], &[(0x600, 8)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 4i64.to_le_bytes());
    assert_eq!(&guest.memory[0x600..0x604], b"save");
    assert_eq!(&guest.memory[0x604..0x608], &[0xcc; 4]);
    file.close().unwrap();
    filesystem.close().unwrap();
    proxy.close().unwrap();
}
#[test]
fn save_owner_policy_denies_create_and_open_without_mutation() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut allowed = owners.proxy(43, 1 << 35, None);
    assert_eq!(create(&mut allowed, &mut guest, attribute(43), 43), 0);
    let mut denied = owners.proxy(42, 1 << 35, None);
    assert_eq!(create(&mut denied, &mut guest, attribute(42), 43), DENIED);
    assert_eq!(owners.repository.list(1).unwrap().len(), 1);
    assert_eq!(
        call(
            &mut denied,
            &mut guest,
            &request(51, &open_data(attribute(43)), &[], &[], &[])
        )
        .result,
        DENIED
    );
    assert!(guest.sessions.is_empty());
    denied.close().unwrap();
    allowed.close().unwrap();
}
#[test]
fn open_creates_missing_own_saves_but_not_other_programs() {
    const PROGRAM: u64 = 0x0100_0000_0000_4200;
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(PROGRAM, 0, None);
    let open_in = |proxy: &mut ServiceSession, guest: &mut Guest, space: u64, kind: u8| {
        let mut data = space.to_le_bytes().to_vec();
        data.extend(SaveAttribute::new(0, UID, 0, kind, 0, 0).0);
        call(proxy, guest, &request(51, &data, &[], &[], &[])).result
    };
    // Account saves in the user space and temporary storage.
    for (space, kind) in [(1, 1), (3, 4)] {
        assert_eq!(open_in(&mut proxy, &mut guest, space, kind), 0);
        guest.sessions.remove(0).close().unwrap();
        let rows = owners.repository.list(space as u8).unwrap();
        let (key, value) = rows.iter().find(|(key, _)| key.kind() == kind).unwrap();
        assert_eq!(key.program_id(), PROGRAM);
        let extra = owners
            .repository
            .read_extra_data(space as u8, value.save_id(), kind)
            .unwrap();
        assert_eq!(extra.owner_id(), PROGRAM);
    }
    // A reopen finds the created save rather than adding another.
    assert_eq!(open_in(&mut proxy, &mut guest, 1, 1), 0);
    guest.sessions.remove(0).close().unwrap();
    assert_eq!(owners.repository.list(1).unwrap().len(), 1);
    let other = call(
        &mut proxy,
        &mut guest,
        &request(51, &open_data(attribute(43)), &[], &[], &[]),
    );
    assert_eq!(other.result, 2 | (1002 << 9));
    assert_eq!(owners.repository.list(1).unwrap().len(), 1);
    proxy.close().unwrap();
}
#[test]
fn read_only_owner_grant_allows_read_write_mount() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut creator = owners.proxy(43, 1 << 35, None);
    assert_eq!(create(&mut creator, &mut guest, attribute(43), 43), 0);
    let mut reader = owners.proxy(42, 0, Some((43, 1)));
    let mut filesystem = open(&mut reader, &mut guest, attribute(43), false);
    path(&mut guest);
    let mut args = vec![0; 16];
    args[8..].copy_from_slice(&2i64.to_le_bytes());
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(0, &args, &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(10, &[], &[], &[], &[])
        )
        .result,
        0
    );
    let save = owners.repository.open(1, &attribute(43), true).unwrap();
    assert_eq!(
        save.open_file("/data", jinnxd_filesystem::OpenMode::READ)
            .unwrap()
            .size()
            .unwrap(),
        2
    );
    drop(save);
    filesystem.close().unwrap();
    reader.close().unwrap();
    creator.close().unwrap();
}

#[test]
fn legacy_save_validity_precedes_permission_and_index_changes() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 0, None);
    for offset in [64, 72, 80] {
        let mut data = create_data(attribute(42), 42);
        data[offset..offset + 8].copy_from_slice(&(-1i64).to_le_bytes());
        assert_eq!(
            call(&mut proxy, &mut guest, &request(22, &data, &[], &[], &[])).result,
            2 | (6001 << 9)
        );
    }
    assert_eq!(create(&mut proxy, &mut guest, attribute(42), 42), DENIED);
    assert!(owners.repository.list(1).unwrap().is_empty());
    proxy.close().unwrap();
}

#[test]
fn readonly_save_mount_keeps_committed_content_readable() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    assert_eq!(create(&mut proxy, &mut guest, attribute(42), 42), 0);
    let mut filesystem = open(&mut proxy, &mut guest, attribute(42), true);
    path(&mut guest);
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(0, &[0; 16], &[(0x100, 0x301)], &[], &[])
        )
        .result,
        2 | (6369 << 9)
    );
    let save = owners.repository.open(1, &attribute(42), true).unwrap();
    assert_eq!(
        save.entry_type("/data"),
        Err(jinnxd_filesystem::FsError::PATH_NOT_FOUND)
    );
    drop(save);
    filesystem.close().unwrap();
    proxy.close().unwrap();
}

#[test]
fn save_file_children_retain_mount_quota_until_last_close() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    assert_eq!(create(&mut proxy, &mut guest, attribute(42), 42), 0);
    let mut mounts: Vec<_> = (0..10)
        .map(|_| open(&mut proxy, &mut guest, attribute(42), false))
        .collect();
    // Quota acquisition precedes looking up a different save's absent backing data.
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(51, &open_data(attribute(100)), &[], &[], &[])
        )
        .result,
        2 | (6709 << 9)
    );
    path(&mut guest);
    assert_eq!(
        call(
            &mut mounts[0],
            &mut guest,
            &request(0, &[0; 16], &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(
        call(
            &mut mounts[0],
            &mut guest,
            &request(8, &1u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    let mut file = guest.sessions.remove(0);
    mounts[0].close().unwrap();
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(51, &open_data(attribute(42)), &[], &[], &[])
        )
        .result,
        2 | (6709 << 9)
    );
    file.close().unwrap();
    let mut replacement = open(&mut proxy, &mut guest, attribute(42), false);
    replacement.close().unwrap();
    for mount in &mut mounts {
        mount.close().unwrap();
    }
    proxy.close().unwrap();
}

#[test]
fn open_count_wrapper_does_not_limit_open_files() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    assert_eq!(create(&mut proxy, &mut guest, attribute(42), 42), 0);
    let mut filesystem = open(&mut proxy, &mut guest, attribute(42), false);
    path(&mut guest);
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(0, &[0; 16], &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    let mut files = Vec::new();
    // The open-count wrapper delegates file opens without imposing a limit.
    for _ in 0..257 {
        assert_eq!(
            call(
                &mut filesystem,
                &mut guest,
                &request(8, &1u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[])
            )
            .result,
            0
        );
        files.push(guest.sessions.remove(0));
    }
    for file in &mut files {
        file.close().unwrap();
    }
    filesystem.close().unwrap();
    proxy.close().unwrap();
}

#[test]
fn system_save_command52_omits_user_mount_quota() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, (1 << 35) | (1 << 3), None);
    assert_eq!(create(&mut proxy, &mut guest, attribute(42), 42), 0);
    let system = SaveAttribute::new(0, [0, 0], 0x8000_0000_0000_1234, 0, 0, 0);
    let mut data = create_data(system, 42);
    data[100] = 0;
    assert_eq!(
        call(&mut proxy, &mut guest, &request(22, &data, &[], &[], &[])).result,
        0
    );
    let mut mounts: Vec<_> = (0..10)
        .map(|_| open(&mut proxy, &mut guest, attribute(42), false))
        .collect();
    let mut input = 0u64.to_le_bytes().to_vec();
    input.extend(system.0);
    for _ in 0..12 {
        assert_eq!(
            call(&mut proxy, &mut guest, &request(52, &input, &[], &[], &[])).result,
            0
        );
        assert_eq!(guest.sessions.len(), 1);
        mounts.push(guest.sessions.remove(0));
    }
    for mount in &mut mounts {
        mount.close().unwrap();
    }
    proxy.close().unwrap();
}

#[test]
fn masked_extra_write_checks_permission_and_preserves_bytes() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut creator = owners.proxy(43, 1 << 35, None);
    assert_eq!(create(&mut creator, &mut guest, attribute(43), 43), 0);
    let id = owners.repository.list(1).unwrap()[0].1.save_id();
    let mut caller = owners.proxy(42, 1 << 33, None);
    let mut input = 1u64.to_le_bytes().to_vec();
    input.extend(id.to_le_bytes());
    guest.memory[0x500..0x700].fill(0);
    guest.memory[0x558..0x560].copy_from_slice(&8192i64.to_le_bytes());
    guest.memory[0x800..0xa00].fill(0);
    guest.memory[0x858..0x860].fill(0xff);
    assert_eq!(
        call(
            &mut caller,
            &mut guest,
            &request(66, &input, &[], &[(0x500, 512), (0x800, 512)], &[])
        )
        .result,
        0
    );
    let reopened = SaveRepository::new(owners.storage.clone());
    let extra = reopened.read_extra_data(1, id, 1).unwrap();
    assert_eq!(extra.data_size(), 8192);
    assert_eq!(extra.owner_id(), 43);
    guest.memory[0x800..0xa00].fill(0);
    guest.memory[0x850..0x854].fill(0xff);
    guest.memory[0x550..0x554].copy_from_slice(&16u32.to_le_bytes());
    assert_eq!(
        call(
            &mut caller,
            &mut guest,
            &request(66, &input, &[], &[(0x500, 512), (0x800, 512)], &[])
        )
        .result,
        DENIED
    );
    assert_eq!(
        call(
            &mut caller,
            &mut guest,
            &request(59, &input, &[], &[(0x500, 512)], &[])
        )
        .result,
        DENIED
    );
    assert_eq!(
        owners.repository.read_extra_data(1, id, 1).unwrap().0[0x50..0x54],
        [0; 4]
    );
    caller.close().unwrap();
    creator.close().unwrap();
}

#[test]
fn restore_mask_read_uses_owner_access_and_keeps_denied_output() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut creator = owners.proxy(43, 1 << 35, None);
    let mut data = create_data(attribute(43), 43);
    data[96..100].copy_from_slice(&16u32.to_le_bytes());
    assert_eq!(
        call(&mut creator, &mut guest, &request(22, &data, &[], &[], &[])).result,
        0
    );
    let id = owners.repository.list(1).unwrap()[0].1.save_id();
    let mut reader = owners.proxy(42, 0, Some((43, 1)));
    let mut input = 1u64.to_le_bytes().to_vec();
    input.extend(id.to_le_bytes());
    guest.memory[0xa00..0xc00].fill(0xcc);
    assert_eq!(
        call(
            &mut reader,
            &mut guest,
            &request(57, &input, &[], &[], &[(0xa00, 512)])
        )
        .result,
        DENIED
    );
    assert!(guest.memory[0xa00..0xc00].iter().all(|&byte| byte == 0xcc));
    guest.memory[0x800..0xa00].fill(0);
    guest.memory[0x850] = 16;
    assert_eq!(
        call(
            &mut reader,
            &mut guest,
            &request(
                71,
                &open_data(attribute(43)),
                &[],
                &[(0x800, 512)],
                &[(0xa00, 512)]
            )
        )
        .result,
        0
    );
    let mut expected = [0; 512];
    expected[0x50] = 16;
    assert_eq!(&guest.memory[0xa00..0xc00], &expected);
    reader.close().unwrap();
    creator.close().unwrap();
}

#[test]
fn missing_non_thumbnail_meta_returns_null_then_faults() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, (1 << 35) | (1 << 17), None);
    assert_eq!(create(&mut proxy, &mut guest, attribute(42), 42), 0);
    let mut input = 1u32.to_le_bytes().to_vec();
    input.extend(2u32.to_le_bytes());
    input.extend(attribute(42).0);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(80, &input, &[], &[], &[])).result,
        0
    );
    assert_eq!(guest.sessions.len(), 1);
    let mut file = guest.sessions.remove(0);
    let bytes = request(4, &[], &[], &[], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        file.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    file.close().unwrap();
    proxy.close().unwrap();
}

#[test]
fn owner_query_uses_first_registration_and_omits_hle_buffer() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut first = owners.proxy(43, 0, Some((111, 1)));
    let mut second = owners.proxy(43, 0, None);
    let mut caller = owners.proxy(42, 1 << 13, None);
    let mut input = 0i32.to_le_bytes().to_vec();
    input.extend(2i32.to_le_bytes());
    input.extend(43u64.to_le_bytes());
    guest.memory[0xa00..0xa10].fill(0xcc);
    let reply = call(
        &mut caller,
        &mut guest,
        &request(84, &input, &[], &[], &[(0xa00, 16)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 1i32.to_le_bytes());
    assert_eq!(&guest.memory[0xa00..0xa10], &[0xcc; 16]);
    input[8..16].copy_from_slice(&999u64.to_le_bytes());
    assert_eq!(
        call(
            &mut caller,
            &mut guest,
            &request(84, &input, &[], &[], &[(0xa00, 16)])
        )
        .result,
        2 | (6605 << 9)
    );
    input[..4].copy_from_slice(&(-1i32).to_le_bytes());
    assert_eq!(
        call(
            &mut caller,
            &mut guest,
            &request(84, &input, &[], &[], &[(0xa00, 16)])
        )
        .result,
        2 | (6061 << 9)
    );
    caller.close().unwrap();
    second.close().unwrap();
    first.close().unwrap();
}

#[test]
fn metadata_file_retains_real_handle_after_proxy_close() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, (1 << 35) | (1 << 17), None);
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&42u64.to_le_bytes());
    let id = owners
        .repository
        .create_with_meta(1, attribute(42), extra, Some((2, 4)), false)
        .unwrap();
    owners
        .repository
        .open_meta(1, id, 2)
        .unwrap()
        .write(0, b"meta", true)
        .unwrap();
    let mut input = 1u32.to_le_bytes().to_vec();
    input.extend(2u32.to_le_bytes());
    input.extend(attribute(42).0);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(80, &input, &[], &[], &[])).result,
        0
    );
    let mut file = guest.sessions.remove(0);
    proxy.close().unwrap();
    assert_eq!(
        call(&mut file, &mut guest, &request(4, &[], &[], &[], &[])).data,
        4i64.to_le_bytes()
    );
    guest.memory[0xa00..0xa08].fill(0xcc);
    let mut read = vec![0; 24];
    read[16..24].copy_from_slice(&4i64.to_le_bytes());
    let reply = call(
        &mut file,
        &mut guest,
        &request(0, &read, &[], &[], &[(0xa00, 8)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 4i64.to_le_bytes());
    assert_eq!(&guest.memory[0xa00..0xa08], b"meta\xcc\xcc\xcc\xcc");
    file.close().unwrap();
}

#[test]
fn zero_capacity_owner_query_returns_total_despite_start() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut target = owners.proxy(43, 0, Some((111, 1)));
    let mut caller = owners.proxy(42, 1 << 13, None);
    let mut input = 99i32.to_le_bytes().to_vec();
    input.extend(0i32.to_le_bytes());
    input.extend(43u64.to_le_bytes());
    let reply = call(
        &mut caller,
        &mut guest,
        &request(84, &input, &[], &[], &[(0xa00, 0)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 1i32.to_le_bytes());
    caller.close().unwrap();
    target.close().unwrap();
}

#[test]
fn save_info_reader_uses_live_rows_and_shared_invalidation() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, (1 << 35) | (1 << 6), None);
    assert_eq!(create(&mut proxy, &mut guest, attribute(42), 42), 0);
    let second = SaveAttribute::new(43, UID, 0, 1, 0, 0);
    let id = owners
        .repository
        .create(1, second, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(61, &[1], &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    proxy.close().unwrap();
    let reply = reader_call(
        &mut reader,
        &mut guest,
        &request(0, &[], &[], &[], &[(0xa00, 96)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 1i64.to_le_bytes());
    assert_eq!(&guest.memory[0xa28..0xa30], &42u64.to_le_bytes());
    assert_eq!(&guest.memory[0xa10..0xa20], &attribute(42).0[8..24]);
    owners.repository.set_state(1, id, 4).unwrap();
    guest.memory[0xa00..0xa61].fill(0xcc);
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 97)])
        )
        .data,
        1i64.to_le_bytes()
    );
    assert_eq!(&guest.memory[0xa28..0xa30], &43u64.to_le_bytes());
    assert_eq!(guest.memory[0xa3b], 4);
    assert!(guest.memory[0xa3c..0xa60].iter().all(|&byte| byte == 0));
    assert_eq!(guest.memory[0xa60], 0xcc);
    assert_eq!(
        owners.repository.mark_for_deletion(&[u64::MAX]),
        Err(jinnxd_filesystem::FsError::TARGET_NOT_FOUND)
    );
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 96)])
        )
        .result,
        2 | (6068 << 9)
    );
    reader.close().unwrap();
}

#[test]
fn save_info_reader_writes_prefix_before_later_index_fault() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let first = SaveAttribute::new(10, [0, 0], 0x8000000000000010, 0, 0, 0);
    let second = SaveAttribute::new(20, [0, 0], 0x8000000000000020, 0, 0, 0);
    let id = owners
        .repository
        .create(0, first, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    owners
        .repository
        .create(0, second, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut proxy = owners.proxy(42, (1 << 6) | (1 << 14), None);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(60, &[], &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    let path = owners
        .path
        .join("bis/system/save/8000000000000000/0/imkvdb.arc");
    let mut archive = std::fs::read(&path).unwrap();
    archive[152..156].copy_from_slice(b"BAD!");
    std::fs::write(&path, archive).unwrap();
    assert_eq!(
        owners.repository.mark_for_deletion(&[id, u64::MAX]),
        Err(jinnxd_filesystem::FsError::TARGET_NOT_FOUND)
    );
    let mut receiver = NativeReceiver::new();
    receiver.fragment_memory();
    guest.memory[0xfa0..0x1060].fill(0xcc);
    let bytes = request(0, &[], &[], &[], &[(0xfa0, 192)]);
    assert!(matches!(
        receiver.dispatch(&mut reader, &mut guest, &bytes),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(&guest.memory[0xfc8..0xfd0], &10u64.to_le_bytes());
    assert!(
        guest.memory[0x1000..0x1060]
            .iter()
            .all(|&byte| byte == 0xcc)
    );
    // The completed row advanced the cursor before the next row failed.
    guest.memory[0xfa0..0x1000].fill(0xdd);
    assert!(matches!(
        receiver.dispatch(&mut reader, &mut guest, &bytes),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert!(guest.memory[0xfa0..0x1000].iter().all(|&byte| byte == 0xdd));
    reader.close().unwrap();
    proxy.close().unwrap();
}

#[test]
fn first_index_open_cleans_once_across_save_proxy_instances() {
    let owners = Saves::new();
    let old = owners
        .repository
        .create(1, attribute(42), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    owners.repository.set_state(1, old, 3).unwrap();
    let mut guest = Guest::new();
    let mut first = owners.proxy(42, 1 << 6, None);
    assert_eq!(
        call(&mut first, &mut guest, &request(61, &[1], &[], &[], &[])).result,
        0
    );
    assert!(owners.repository.list(1).unwrap().is_empty());
    let mut reader = guest.sessions.remove(0);
    reader.close().unwrap();
    first.close().unwrap();
    let new = owners
        .repository
        .create(1, attribute(42), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    owners.repository.set_state(1, new, 3).unwrap();
    let mut second = owners.proxy(43, 1 << 6, None);
    assert_eq!(
        call(&mut second, &mut guest, &request(61, &[1], &[], &[], &[])).result,
        0
    );
    assert_eq!(owners.repository.list(1).unwrap()[0].1.state(), 3);
    let mut reader = guest.sessions.remove(0);
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 96)])
        )
        .data,
        1i64.to_le_bytes()
    );
    assert_eq!(guest.memory[0xa3b], 3);
    reader.close().unwrap();
    second.close().unwrap();
}

#[cfg(unix)]
#[test]
fn initial_cleanup_failure_consumes_first_open_token() {
    let owners = Saves::new();
    let id = owners
        .repository
        .create(1, attribute(42), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    owners.repository.set_state(1, id, 3).unwrap();
    let archive = owners
        .path
        .join("bis/system/save/8000000000000000/0/imkvdb.arc");
    std::fs::remove_file(&archive).unwrap();
    std::fs::create_dir(&archive).unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 6, None);
    let bytes = request(61, &[1], &[], &[], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert!(owners.repository.list(1).unwrap().is_empty());
    // The index owner is published before cleanup; a second accessor does not retry it.
    assert_eq!(call(&mut proxy, &mut guest, &bytes).result, 0);
    let mut reader = guest.sessions.remove(0);
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 96)])
        )
        .data,
        0i64.to_le_bytes()
    );
    reader.close().unwrap();
    proxy.close().unwrap();
}

#[test]
fn sd_index_reset_reissues_cleanup_token_for_new_owner() {
    let owners = Saves::new();
    let attribute = SaveAttribute::new(42, UID, 0, 1, 0, 0);
    let id = owners
        .repository
        .create(4, attribute, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 6, None);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(61, &[4], &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    reader.close().unwrap();
    owners.repository.set_state(4, id, 3).unwrap();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(61, &[4], &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    reader.close().unwrap();
    assert_eq!(owners.repository.list(4).unwrap().len(), 1);
    owners.repository.reset_sd_index();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(61, &[4], &[], &[], &[])).result,
        0
    );
    assert!(owners.repository.list(4).unwrap().is_empty());
    let mut reader = guest.sessions.remove(0);
    reader.close().unwrap();
    proxy.close().unwrap();
}

fn filtered_input(space: u8, flags: [u8; 5], rank: u8, attribute: SaveAttribute) -> Vec<u8> {
    let mut input = vec![0; 80];
    input[..8].copy_from_slice(&u64::from(space).to_le_bytes());
    input[8..13].copy_from_slice(&flags);
    input[13] = rank;
    input[16..].copy_from_slice(&attribute.0);
    input
}

#[test]
fn save_reader_rank_and_id_filters_use_live_rows() {
    let owners = Saves::new();
    let primary = attribute(42);
    let secondary = SaveAttribute::new(42, UID, 0, 1, 1, 0);
    let id = owners
        .repository
        .create(1, primary, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    owners
        .repository
        .create(1, secondary, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 6, None);
    let input = filtered_input(1, [0; 5], 1, primary);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(68, &input, &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 192)])
        )
        .data,
        2i64.to_le_bytes()
    );
    assert_eq!(guest.memory[0xa3a], 0);
    assert_eq!(guest.memory[0xa9a], 1);
    reader.close().unwrap();
    let mut key = primary;
    key.0[24..32].copy_from_slice(&id.to_le_bytes());
    let input = filtered_input(1, [0, 0, 0, 1, 0], 1, key);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(68, &input, &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 192)])
        )
        .data,
        1i64.to_le_bytes()
    );
    assert_eq!(&guest.memory[0xa00..0xa08], &id.to_le_bytes());
    reader.close().unwrap();
    proxy.close().unwrap();
}

#[test]
fn temporary_filtered_reader_retains_snapshot_and_omits_fields() {
    let owners = Saves::new();
    let first = SaveAttribute::new(42, UID, 0, 1, 1, 7);
    let id = owners
        .repository
        .create(3, first, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 6, None);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(61, &[3], &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    proxy.close().unwrap();
    owners
        .repository
        .create(3, attribute(43), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    // The outer filter consumes no base row when there is no full output record.
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 95)])
        )
        .data,
        0i64.to_le_bytes()
    );
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 96)])
        )
        .data,
        1i64.to_le_bytes()
    );
    assert_eq!(&guest.memory[0xa00..0xa08], &id.to_le_bytes());
    assert_eq!(&guest.memory[0xa28..0xa30], &42u64.to_le_bytes());
    assert_eq!(&guest.memory[0xa38..0xa3c], &[0; 4]);
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 96)])
        )
        .data,
        0i64.to_le_bytes()
    );
    reader.close().unwrap();
}

#[test]
fn save_find_checks_permission_before_program_resolution() {
    let owners = Saves::new();
    owners
        .repository
        .create(1, attribute(42), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 0, None);
    let own = filtered_input(1, [1, 0, 0, 0, 0], 0, attribute(42));
    assert_eq!(
        reader_call(
            &mut proxy,
            &mut guest,
            &request(67, &own, &[], &[], &[(0xa00, 96)])
        )
        .result,
        DENIED
    );
    let zero = filtered_input(1, [1, 0, 0, 0, 0], 0, attribute(0));
    let reply = reader_call(
        &mut proxy,
        &mut guest,
        &request(67, &zero, &[], &[], &[(0xa00, 96)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 1i64.to_le_bytes());
    assert_eq!(&guest.memory[0xa28..0xa30], &42u64.to_le_bytes());
    guest.memory[0xa00..0xa60].fill(0xcc);
    let foreign = filtered_input(1, [1, 0, 0, 0, 0], 0, attribute(43));
    let reply = reader_call(
        &mut proxy,
        &mut guest,
        &request(67, &foreign, &[], &[], &[(0xa00, 96)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 0i64.to_le_bytes());
    assert!(guest.memory[0xa00..0xa60].iter().all(|&byte| byte == 0xcc));
    proxy.close().unwrap();
}

#[test]
fn safe_mode_reader_uses_separate_index_and_system_space() {
    let owners = Saves::new();
    let key = SaveAttribute::new(42, [0, 0], 0x8000000000001234, 0, 0, 0);
    owners
        .repository
        .create(101, key, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 14, None);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(61, &[101], &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    let reply = reader_call(
        &mut reader,
        &mut guest,
        &request(0, &[], &[], &[], &[(0xa00, 96)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 1i64.to_le_bytes());
    assert_eq!(guest.memory[0xa08], 0);
    assert_eq!(&guest.memory[0xa20..0xa28], &key.static_id().to_le_bytes());
    assert!(owners.repository.list(0).unwrap().is_empty());
    reader.close().unwrap();
    proxy.close().unwrap();
}

#[test]
fn thumbnail_directory_reaches_prohibiter_before_open() {
    let owners = Saves::new();
    let key = attribute(42);
    let id = owners
        .repository
        .create_with_meta(
            1,
            key,
            jinnxd_filesystem::ExtraData::default(),
            Some((2, 0)),
            false,
        )
        .unwrap();
    std::fs::create_dir(
        owners
            .path
            .join(format!("bis/user/saveMeta/{id:016x}/00000001.meta")),
    )
    .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 17, None);
    let mut input = 1u32.to_le_bytes().to_vec();
    input.extend(1u32.to_le_bytes());
    input.extend(key.0);
    let bytes = request(80, &input, &[], &[], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert!(guest.sessions.is_empty());
    proxy.close().unwrap();
}

#[test]
fn missing_thumbnail_returns_path_not_found_without_creation() {
    let owners = Saves::new();
    let key = attribute(42);
    let id = owners
        .repository
        .create(1, key, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 17, None);
    let mut input = 1u32.to_le_bytes().to_vec();
    input.extend(1u32.to_le_bytes());
    input.extend(key.0);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(80, &input, &[], &[], &[])).result,
        2 | (1 << 9)
    );
    assert!(matches!(
        owners.repository.open_meta(1, id, 1),
        Err(jinnxd_filesystem::FsError::PATH_NOT_FOUND)
    ));
    assert!(guest.sessions.is_empty());
    proxy.close().unwrap();
}

fn reader_call(reader: &mut ServiceSession, guest: &mut Guest, bytes: &[u8]) -> ServiceReply {
    match NativeReceiver::new().dispatch(reader, guest, bytes) {
        DispatchOutcome::Reply(response) => response.reply,
        DispatchOutcome::Fault(fault) => panic!("unexpected native reader failure: {fault:?}"),
        _ => panic!("expected reader reply"),
    }
}

#[test]
fn save_reader_acquires_base_memory_without_guest_permissions() {
    use jinnxd_memory::GuestMemory;
    let owners = Saves::new();
    owners
        .repository
        .create(1, attribute(42), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 6, None);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(61, &[1], &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    let mut receiver = NativeReceiver::new();
    let address = receiver.heap;
    receiver.memory.write(address, &[0xcc; 96]).unwrap();
    let view = receiver
        .server
        .acquire_writable_region(address, 96)
        .unwrap();
    assert_eq!(
        {
            let _callback = receiver.thread.enter_callback();
            receiver
                .thread
                .call(jinnxd_kernel::SvcCall::SetMemoryPermission {
                    address,
                    size: 0x1000,
                    permission: 0,
                })
        }
        .unwrap()
        .result,
        0
    );
    let bytes = receiver.request(address, 96);
    let message = Message::decode(&bytes).unwrap();
    let outcome = reader.dispatch(&message, CmifAlignment::MessageStart, &mut receiver);
    assert!(matches!(outcome, DispatchOutcome::Reply(ref response) if response.reply.result == 0));
    let mut bytes = [0; 96];
    view.read(0, &mut bytes).unwrap();
    assert_eq!(&bytes[40..48], &42u64.to_le_bytes());
    reader.close().unwrap();
    proxy.close().unwrap();
}

#[test]
fn closed_save_proxy_reads_inputs_and_retains_mount_child() {
    let owners = Saves::new();
    let key = attribute(42);
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&42u64.to_le_bytes());
    owners.repository.create(1, key, extra).unwrap();
    owners
        .services
        .initialize_application(&loaded(42, 1 << 6, None))
        .unwrap();
    let object = owners.services.proxy().unwrap();
    let mut proxy = session(object.clone());
    let mut guest = Guest::new();
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(51, &open_data(key), &[], &[], &[])
        )
        .result,
        0
    );
    let mut filesystem = guest.sessions.remove(0);
    object.close().unwrap();
    object.close().unwrap();
    let bytes = request(51, &open_data(key), &[], &[], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let input = 1u64
        .to_le_bytes()
        .into_iter()
        .chain(0u64.to_le_bytes())
        .collect::<Vec<_>>();
    let bytes = request(59, &input, &[], &[(0x3ff0, 512)], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    let bytes = request(59, &input, &[], &[(0x1000, 0)], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x106].copy_from_slice(b"/alive");
    let mut create = vec![0; 16];
    create[8..].copy_from_slice(&1i64.to_le_bytes());
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(0, &create, &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    filesystem.close().unwrap();
    proxy.close().unwrap();
}

#[test]
fn save_query_size_and_configuration_noops_leave_index_empty() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 0, None);
    let sizes = [8192i64, 4096]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect::<Vec<_>>();
    let reply = call(&mut proxy, &mut guest, &request(601, &sizes, &[], &[], &[]));
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 0i64.to_le_bytes());
    let sizes = [8192i64, -1]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(601, &sizes, &[], &[], &[])).result,
        2 | (6062 << 9)
    );
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(1001, &sizes, &[], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(
        call(&mut proxy, &mut guest, &request(1003, &[], &[], &[], &[])).result,
        0
    );
    assert!(owners.repository.list(1).unwrap().is_empty());
    proxy.close().unwrap();
}

#[test]
fn save_query_padding_keeps_size_permission_and_stub_order() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 0, None);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(604, &(-1i64).to_le_bytes(), &[], &[], &[])
        )
        .result,
        2 | (6062 << 9)
    );
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(604, &1i64.to_le_bytes(), &[], &[], &[])
        )
        .result,
        DENIED
    );
    assert_eq!(
        call(&mut proxy, &mut guest, &request(605, &[], &[], &[], &[])).result,
        DENIED
    );
    let mut allowed = owners.proxy(43, 1 << 23, None);
    for bytes in [
        request(604, &1i64.to_le_bytes(), &[], &[], &[]),
        request(605, &[], &[], &[], &[]),
    ] {
        let message = Message::decode(&bytes).unwrap();
        assert!(matches!(
            allowed.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    proxy.close().unwrap();
    allowed.close().unwrap();
}

#[test]
fn save_mac_update_has_no_permission_or_storage_effects() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 0, None);
    let mut input = 1u64.to_le_bytes().to_vec();
    input.extend(99u64.to_le_bytes());
    assert_eq!(
        call(&mut proxy, &mut guest, &request(65, &input, &[], &[], &[])).result,
        2 | (3001 << 9)
    );
    input[8..].copy_from_slice(&0x8000000000000000u64.to_le_bytes());
    assert_eq!(
        call(&mut proxy, &mut guest, &request(65, &input, &[], &[], &[])).result,
        2 | (6001 << 9)
    );
    assert!(owners.repository.list(1).unwrap().is_empty());
    proxy.close().unwrap();
}

#[test]
fn save_commit_id_checks_extra_access_and_hashes_zero_id() {
    use sha2::{Digest, Sha256};
    let owners = Saves::new();
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&42u64.to_le_bytes());
    let id = owners.repository.create(1, attribute(42), extra).unwrap();
    let mut guest = Guest::new();
    let mut input = 1u64.to_le_bytes().to_vec();
    input.extend(id.to_le_bytes());
    let mut denied = owners.proxy(42, 1 << 33, None);
    assert_eq!(
        call(
            &mut denied,
            &mut guest,
            &request(616, &input, &[], &[], &[])
        )
        .result,
        DENIED
    );
    let mut allowed = owners.proxy(42, (1 << 33) | (1 << 35), None);
    // Real creation commits generate a nonzero ID; explicitly persist zero to
    // exercise the runtime-extra hash fallback.
    let mut zero_commit = owners.repository.read_extra_data(1, id, 1).unwrap();
    zero_commit.0[0x68..0x70].fill(0);
    let mut commit_mask = jinnxd_filesystem::ExtraData::default();
    commit_mask.0[0x68..0x70].fill(0xff);
    owners
        .repository
        .write_extra_data(1, id, 1, &zero_commit, &commit_mask)
        .unwrap();
    let extra = owners.repository.read_extra_data(1, id, 1).unwrap();
    assert_eq!(extra.commit_id(), 0);
    let hash = Sha256::digest(extra.0);
    assert_eq!(
        call(
            &mut allowed,
            &mut guest,
            &request(616, &input, &[], &[], &[])
        )
        .data,
        &hash[..8]
    );
    let mut extra = extra;
    extra.0[0x68..0x70].copy_from_slice(&17i64.to_le_bytes());
    let mut mask = jinnxd_filesystem::ExtraData::default();
    mask.0[0x68..0x70].fill(0xff);
    owners
        .repository
        .write_extra_data(1, id, 1, &extra, &mask)
        .unwrap();
    assert_eq!(
        call(
            &mut allowed,
            &mut guest,
            &request(616, &input, &[], &[], &[])
        )
        .data,
        17i64.to_le_bytes()
    );
    denied.close().unwrap();
    allowed.close().unwrap();
}

#[test]
fn save_internal_storage_keeps_permission_and_directory_errors() {
    let owners = Saves::new();
    let id = owners
        .repository
        .create(1, attribute(42), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut input = 1u64.to_le_bytes().to_vec();
    input.extend(id.to_le_bytes());
    let mut denied = owners.proxy(42, 0, None);
    for command in [64, 615] {
        assert_eq!(
            call(
                &mut denied,
                &mut guest,
                &request(command, &input, &[], &[], &[])
            )
            .result,
            DENIED
        );
    }
    let mut allowed = owners.proxy(42, (1 << 6) | (1 << 30), None);
    {
        let command = 615;
        assert_eq!(
            call(
                &mut allowed,
                &mut guest,
                &request(command, &input, &[], &[], &[])
            )
            .result,
            2 | (4303 << 9)
        );
    }
    assert_eq!(
        call(
            &mut allowed,
            &mut guest,
            &request(64, &input, &[], &[], &[])
        )
        .result,
        DENIED
    );
    owners.repository.set_state(1, id, 4).unwrap();
    {
        let command = 615;
        assert_eq!(
            call(
                &mut allowed,
                &mut guest,
                &request(command, &input, &[], &[], &[])
            )
            .result,
            2 | (6906 << 9)
        );
    }
    assert!(guest.sessions.is_empty());
    denied.close().unwrap();
    allowed.close().unwrap();
}

#[test]
fn save_mutation_system_creation_owner_and_validation_order() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let system = SaveAttribute::new(0, [0, 0], 0x8000000000000200, 0, 0, 0);
    let mut data = create_data(system, 0);
    data[100] = 0;
    data.truncate(128);
    let mut denied = owners.proxy(42, 0, None);
    data[64..72].copy_from_slice(&(-1i64).to_le_bytes());
    assert_eq!(
        call(&mut denied, &mut guest, &request(23, &data, &[], &[], &[])).result,
        DENIED
    );
    data[24..32].copy_from_slice(&0x200u64.to_le_bytes());
    assert_eq!(
        call(&mut denied, &mut guest, &request(23, &data, &[], &[], &[])).result,
        2 | (6001 << 9)
    );
    data[24..32].copy_from_slice(&system.static_id().to_le_bytes());
    let mut allowed = owners.proxy(42, 1 << 3, None);
    assert_eq!(
        call(&mut allowed, &mut guest, &request(23, &data, &[], &[], &[])).result,
        2 | (6001 << 9)
    );
    data[64..72].copy_from_slice(&4096i64.to_le_bytes());
    assert_eq!(
        call(&mut allowed, &mut guest, &request(23, &data, &[], &[], &[])).result,
        0
    );
    let extra = owners
        .repository
        .read_extra_data(0, system.static_id(), 0)
        .unwrap();
    assert_eq!(extra.owner_id(), 42);
    assert_eq!(&extra.0[..64], &system.0);
    denied.close().unwrap();
    allowed.close().unwrap();
}

#[test]
fn save_hash_salt_checks_permission_before_creation_info() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    let mut legacy = create_data(attribute(42), 42);
    legacy.extend([0x5a; 32]);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(35, &legacy, &[], &[], &[])).result,
        DENIED
    );
    legacy[64..72].copy_from_slice(&(-1i64).to_le_bytes());
    assert_eq!(
        call(&mut proxy, &mut guest, &request(35, &legacy, &[], &[], &[])).result,
        2 | (6001 << 9)
    );
    assert!(owners.repository.list(1).unwrap().is_empty());
    let mut info = [0; 512];
    info[..4].copy_from_slice(&99u32.to_le_bytes());
    info[8..72].copy_from_slice(&attribute(42).0);
    info[72..80].copy_from_slice(&8192i64.to_le_bytes());
    info[80..88].copy_from_slice(&4096i64.to_le_bytes());
    info[88..96].copy_from_slice(&0x4000i64.to_le_bytes());
    info[96..104].copy_from_slice(&42u64.to_le_bytes());
    info[108] = 1;
    info[190] = 0xfa;
    guest.memory[0x400..0x600].copy_from_slice(&info);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(37, &[], &[], &[(0x400, 512)], &[])
        )
        .result,
        0
    );
    let rows = owners.repository.list(1).unwrap();
    assert_eq!(rows.len(), 1);
    let extra = owners
        .repository
        .read_extra_data(1, rows[0].1.save_id(), 1)
        .unwrap();
    assert_eq!(extra.data_size(), 8192);
    assert_eq!(extra.journal_size(), 4096);
    assert_eq!(extra.owner_id(), 42);
    proxy.close().unwrap();
}

#[test]
fn save_delete_checks_space_index_and_owner_write_access() {
    let owners = Saves::new();
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&43u64.to_le_bytes());
    let id = owners.repository.create(1, attribute(43), extra).unwrap();
    let mut guest = Guest::new();
    let mut denied = owners.proxy(42, 1 << 35, Some((43, 1)));
    let mut input = 0u64.to_le_bytes().to_vec();
    input.extend(id.to_le_bytes());
    assert_eq!(
        call(&mut denied, &mut guest, &request(25, &input, &[], &[], &[])).result,
        2 | (1002 << 9)
    );
    input[..8].copy_from_slice(&1u64.to_le_bytes());
    assert_eq!(
        call(&mut denied, &mut guest, &request(25, &input, &[], &[], &[])).result,
        DENIED
    );
    assert_eq!(owners.repository.list(1).unwrap()[0].1.state(), 0);
    let mut exact = 1u64.to_le_bytes().to_vec();
    exact.extend(attribute(0).0);
    let mut allowed = owners.proxy(42, 1 << 6, None);
    assert_eq!(
        call(
            &mut allowed,
            &mut guest,
            &request(28, &exact, &[], &[], &[])
        )
        .result,
        2 | (1002 << 9)
    );
    assert_eq!(
        call(
            &mut allowed,
            &mut guest,
            &request(21, &id.to_le_bytes(), &[], &[], &[])
        )
        .result,
        0
    );
    assert!(owners.repository.list(1).unwrap().is_empty());
    assert!(
        !owners
            .storage
            .save_root(1)
            .unwrap()
            .join(format!("{id:016x}"))
            .exists()
    );
    denied.close().unwrap();
    allowed.close().unwrap();
}

#[test]
fn atomic_save_delete_rolls_back_failure_and_defers_removal() {
    let owners = Saves::new();
    let a = SaveAttribute::new(0, [0, 0], 0x8000000000000200, 0, 0, 0);
    let b = SaveAttribute::new(0, [0, 0], 0x8000000000000201, 0, 0, 0);
    owners
        .repository
        .create(0, a, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    owners
        .repository
        .create(0, b, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, (1 << 6) | (1 << 14), None);
    guest.memory[0x400..0x408].copy_from_slice(&a.static_id().to_le_bytes());
    guest.memory[0x408..0x410].copy_from_slice(&99u64.to_le_bytes());
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(24, &[], &[], &[(0x400, 16)], &[])
        )
        .result,
        2 | (1002 << 9)
    );
    assert!(
        owners
            .repository
            .list(0)
            .unwrap()
            .iter()
            .all(|(_, value)| value.state() == 0)
    );
    guest.memory[0x408..0x410].copy_from_slice(&b.static_id().to_le_bytes());
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(24, &[], &[], &[(0x400, 16)], &[])
        )
        .result,
        0
    );
    assert!(
        owners
            .repository
            .list(0)
            .unwrap()
            .iter()
            .all(|(_, value)| value.state() == 3)
    );
    assert!(
        owners
            .storage
            .save_root(0)
            .unwrap()
            .join(format!("{:016x}", a.static_id()))
            .is_dir()
    );
    let mut second = owners.proxy(43, (1 << 6) | (1 << 14), None);
    assert_eq!(
        call(
            &mut second,
            &mut guest,
            &request(21, &a.static_id().to_le_bytes(), &[], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(owners.repository.list(0).unwrap().len(), 1);
    proxy.close().unwrap();
    second.close().unwrap();
}

#[test]
fn save_extension_keeps_foreign_access_sizes_and_metadata() {
    let owners = Saves::new();
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&43u64.to_le_bytes());
    let id = owners
        .repository
        .create_with_meta(1, attribute(43), extra, Some((2, 32)), false)
        .unwrap();
    let before = owners.repository.read_extra_data(1, id, 1).unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 0, None);
    let mut input = 1u64.to_le_bytes().to_vec();
    input.extend(id.to_le_bytes());
    input.extend((-100i64).to_le_bytes());
    input.extend((-200i64).to_le_bytes());
    assert_eq!(
        call(&mut proxy, &mut guest, &request(32, &input, &[], &[], &[])).result,
        0
    );
    let extra = owners.repository.read_extra_data(1, id, 1).unwrap();
    assert_eq!(extra.data_size(), -100);
    assert_eq!(extra.journal_size(), -200);
    assert_ne!(extra.commit_id(), before.commit_id());
    assert_eq!(owners.repository.list(1).unwrap()[0].1.state(), 0);
    assert!(matches!(
        owners.repository.open_meta(1, id, 2),
        Err(jinnxd_filesystem::FsError::PATH_NOT_FOUND)
    ));
    owners.repository.set_state(1, id, 2).unwrap();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(32, &input, &[], &[], &[])).result,
        2 | (4301 << 9)
    );
    owners.repository.set_state(1, id, 4).unwrap();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(32, &input, &[], &[], &[])).result,
        2 | (7 << 9)
    );
    let mut own = owners.proxy(43, 0, None);
    assert_eq!(
        call(&mut own, &mut guest, &request(32, &input, &[], &[], &[])).result,
        DENIED
    );
    proxy.close().unwrap();
    own.close().unwrap();
}

fn info2(attribute: SaveAttribute, size: i64) -> [u8; 512] {
    let mut bytes = [0; 512];
    bytes[8..72].copy_from_slice(&attribute.0);
    bytes[72..80].copy_from_slice(&size.to_le_bytes());
    bytes[88..96].copy_from_slice(&0x4000i64.to_le_bytes());
    bytes[96..104].copy_from_slice(&42u64.to_le_bytes());
    bytes[108] = 1;
    bytes
}
#[test]
fn negative_save_info2_consumes_publication_and_errors() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    guest.memory[0x400..0x600].copy_from_slice(&info2(attribute(42), -1));
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(37, &[], &[], &[(0x400, 512)], &[])
        )
        .result,
        2 | (6062 << 9)
    );
    assert!(owners.repository.list(1).unwrap().is_empty());
    guest.memory[0x400..0x600].copy_from_slice(&info2(attribute(42), 8192));
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(37, &[], &[], &[(0x400, 512)], &[])
        )
        .result,
        0
    );
    let rows = owners.repository.list(1).unwrap();
    assert_eq!(rows[0].1.save_id(), 2);
    assert_eq!(
        owners
            .repository
            .read_extra_data(1, 2, 1)
            .unwrap()
            .data_size(),
        8192
    );
    proxy.close().unwrap();
}
#[test]
fn save_creation_accepts_rank_but_faults_unknown_type() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    let mut ranked = attribute(42);
    ranked.0[33] = 3;
    guest.memory[0x400..0x600].copy_from_slice(&info2(ranked, 8192));
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(37, &[], &[], &[(0x400, 512)], &[])
        )
        .result,
        0
    );
    assert_eq!(owners.repository.list(1).unwrap()[0].0.0[33], 3);
    let mut invalid = attribute(42);
    invalid.0[32] = 6;
    guest.memory[0x400..0x600].copy_from_slice(&info2(invalid, 8192));
    let bytes = request(37, &[], &[], &[(0x400, 512)], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(owners.repository.list(1).unwrap().len(), 1);
    proxy.close().unwrap();
}
#[test]
fn save_creation_preserves_existing_index_entity() {
    let owners = Saves::new();
    let id = owners
        .repository
        .create(1, attribute(42), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    owners.repository.set_state(1, id, 3).unwrap();
    let before = owners
        .repository
        .read_extra_data(0, 0x8000000000000000, 0)
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 3, None);
    let attr = SaveAttribute::new(0, [0, 0], 0x8000000000000000, 0, 0, 0);
    let mut bytes = create_data(attr, 42);
    bytes[100] = 0;
    bytes.truncate(128);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(23, &bytes, &[], &[], &[])).result,
        2 | (2 << 9)
    );
    assert_eq!(
        owners
            .repository
            .read_extra_data(0, attr.static_id(), 0)
            .unwrap(),
        before
    );
    let reopened = SaveRepository::new(owners.storage.clone());
    assert_eq!(reopened.list(1).unwrap()[0].1.save_id(), id);
    assert_eq!(reopened.list(1).unwrap()[0].1.state(), 3);
    proxy.close().unwrap();
}
#[test]
fn legacy_save_creation_ignores_attribute_padding() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    let mut bytes = create_data(attribute(42), 42);
    bytes[60..64].fill(0xfa);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(22, &bytes, &[], &[], &[])).result,
        0
    );
    assert_eq!(owners.repository.list(1).unwrap().len(), 1);
    proxy.close().unwrap();
}

#[test]
fn save_format_failure_consumes_publication_and_cleans_entity() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    let mut bytes = info2(attribute(42), 8192);
    bytes[109] = 2;
    guest.memory[0x400..0x600].copy_from_slice(&bytes);
    let request_bytes = request(37, &[], &[], &[(0x400, 512)], &[]);
    let message = Message::decode(&request_bytes).unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert!(owners.repository.list(1).unwrap().is_empty());
    assert!(
        !owners
            .storage
            .save_root(1)
            .unwrap()
            .join("0000000000000001")
            .exists()
    );
    guest.memory[0x400..0x600].copy_from_slice(&info2(attribute(42), 8192));
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(37, &[], &[], &[(0x400, 512)], &[])
        )
        .result,
        0
    );
    assert_eq!(owners.repository.list(1).unwrap()[0].1.save_id(), 2);
    proxy.close().unwrap();
}

fn cache(
    owners: &Saves,
    space: u8,
    program: u64,
    rank: u8,
    index: u16,
    size: i64,
) -> SaveAttribute {
    let key = SaveAttribute::new(program, [0, 0], 0, 5, rank, index);
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&program.to_le_bytes());
    extra.set_data_size(size);
    extra.set_journal_size(size / 2);
    owners.repository.create(space, key, extra).unwrap();
    key
}
#[test]
fn cache_size_uses_primary_program_and_shared_accessibility() {
    let owners = Saves::new();
    cache(&owners, 1, 42, 0, 7, 8192);
    cache(&owners, 4, 42, 1, 7, 16384);
    cache(&owners, 4, 43, 0, 7, 32768);
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 21, None);
    let query = request(34, &7u16.to_le_bytes(), &[], &[], &[]);
    let expected = |size: i64| {
        let mut bytes = size.to_le_bytes().to_vec();
        bytes.extend((size / 2).to_le_bytes());
        bytes
    };
    assert_eq!(call(&mut proxy, &mut guest, &query).data, expected(8192));
    cache(&owners, 4, 42, 0, 7, 65536);
    assert_eq!(call(&mut proxy, &mut guest, &query).data, expected(65536));
    let mut setter = owners.proxy(43, 1 << 21, None);
    assert_eq!(
        call(&mut setter, &mut guest, &request(630, &[0], &[], &[], &[])).result,
        0
    );
    setter.close().unwrap();
    assert_eq!(call(&mut proxy, &mut guest, &query).data, expected(8192));
    proxy.close().unwrap();
}
#[test]
fn cache_open_checks_accessibility() {
    let owners = Saves::new();
    let key = cache(&owners, 1, 42, 0, 0, 8192);
    cache(&owners, 4, 42, 0, 0, 16384);
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, (1 << 35) | (1 << 21), None);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(630, &[0], &[], &[], &[])).result,
        0
    );
    let mut filesystem = open(&mut proxy, &mut guest, key, false);
    path(&mut guest);
    let mut args = [0; 16];
    args[8..].copy_from_slice(&4i64.to_le_bytes());
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(0, &args, &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(
        call(
            &mut filesystem,
            &mut guest,
            &request(10, &[], &[], &[], &[])
        )
        .result,
        0
    );
    filesystem.close().unwrap();
    use jinnxd_filesystem::FileSystem;
    assert_eq!(
        owners
            .repository
            .open(1, &key, false)
            .unwrap()
            .entry_type("/data")
            .unwrap(),
        jinnxd_filesystem::EntryType::File
    );
    assert_eq!(
        owners
            .repository
            .open(4, &key, false)
            .unwrap()
            .entry_type("/data"),
        Err(jinnxd_filesystem::FsError::PATH_NOT_FOUND)
    );
    assert_eq!(
        call(&mut proxy, &mut guest, &request(630, &[1], &[], &[], &[])).result,
        0
    );
    proxy.close().unwrap();
}
#[test]
fn cache_reader_filters_primary_rows_and_retains_child() {
    let owners = Saves::new();
    cache(&owners, 1, 42, 0, 3, 8192);
    cache(&owners, 1, 42, 1, 4, 16384);
    cache(&owners, 1, 43, 0, 5, 32768);
    owners
        .repository
        .create(1, attribute(42), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 21, None);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(630, &[0], &[], &[], &[])).result,
        0
    );
    assert_eq!(
        call(&mut proxy, &mut guest, &request(62, &[], &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    proxy.close().unwrap();
    let reply = reader_call(
        &mut reader,
        &mut guest,
        &request(0, &[], &[], &[], &[(0xa00, 192)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 1i64.to_le_bytes());
    assert_eq!(guest.memory[0xa09], 5);
    assert_eq!(&guest.memory[0xa28..0xa30], &42u64.to_le_bytes());
    assert_eq!(&guest.memory[0xa38..0xa3a], &3u16.to_le_bytes());
    reader.close().unwrap();
    let mut empty = owners.proxy(44, 0, None);
    assert_eq!(
        call(&mut empty, &mut guest, &request(62, &[], &[], &[], &[])).result,
        0
    );
    let mut reader = guest.sessions.remove(0);
    assert_eq!(
        reader_call(
            &mut reader,
            &mut guest,
            &request(0, &[], &[], &[], &[(0xa00, 96)])
        )
        .data,
        0i64.to_le_bytes()
    );
    reader.close().unwrap();
    empty.close().unwrap();
}
#[test]
fn cache_delete_uses_selected_index_and_client_authority() {
    let owners = Saves::new();
    let key = cache(&owners, 1, 42, 0, 7, 8192);
    cache(&owners, 4, 42, 0, 7, 16384);
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 0, None);
    let query = request(33, &7u16.to_le_bytes(), &[], &[], &[]);
    assert_eq!(call(&mut proxy, &mut guest, &query).result, 0);
    assert!(owners.repository.list(4).unwrap().is_empty());
    assert_eq!(owners.repository.list(1).unwrap()[0].0, key);
    assert_eq!(call(&mut proxy, &mut guest, &query).result, 0);
    assert!(owners.repository.list(1).unwrap().is_empty());
    assert_eq!(call(&mut proxy, &mut guest, &query).result, 2 | (1002 << 9));
    proxy.close().unwrap();
}

#[test]
fn save_verify_reads_nested_files_and_keeps_hle_copy_private() {
    use jinnxd_filesystem::{FileSystem, OpenMode};
    let owners = Saves::new();
    let key = attribute(42);
    let id = owners
        .repository
        .create(1, key, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let save = owners.repository.open(1, &key, false).unwrap();
    save.create_directory("/nested").unwrap();
    save.create_file("/nested/data", 513).unwrap();
    save.open_file("/nested/data", OpenMode::WRITE)
        .unwrap()
        .write(0, &[0x5a; 513], false)
        .unwrap();
    save.commit().unwrap();
    drop(save);
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 6, None);
    let mut data = 0u64.to_le_bytes().to_vec();
    data.extend(id.to_le_bytes());
    guest.memory[0x900..0x980].fill(0xcc);
    let query = request(613, &data, &[], &[], &[(0x900, 128)]);
    assert_eq!(call(&mut proxy, &mut guest, &query).result, 0);
    assert_eq!(&guest.memory[0x900..0x980], &[0xcc; 128]);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(602, &id.to_le_bytes(), &[], &[], &[(0x900, 128)])
        )
        .result,
        0
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Writable directory-save initialization restores the committed tree.
        // Obstruct both real copies so reopening cannot remove the obstruction.
        let data_files: Vec<_> = ["0", "1"]
            .into_iter()
            .map(|tree| {
                owners
                    .storage
                    .save_root(1)
                    .unwrap()
                    .join(format!("{id:016x}/{tree}/nested/data"))
            })
            .collect();
        for data_file in &data_files {
            std::fs::set_permissions(data_file, std::fs::Permissions::from_mode(0o0)).unwrap();
        }
        assert_eq!(call(&mut proxy, &mut guest, &query).result, 2 | (7 << 9));
        assert_eq!(
            call(
                &mut proxy,
                &mut guest,
                &request(613, &data, &[], &[], &[(0x900, 0)])
            )
            .result,
            2 | (7 << 9)
        );
        for data_file in data_files {
            // A failed restore can remove the working copy before copying the
            // denied committed file. The next open recreates that working file.
            if data_file.exists() {
                std::fs::set_permissions(data_file, std::fs::Permissions::from_mode(0o600))
                    .unwrap();
            }
        }
    }
    let zero_work = request(613, &data, &[], &[], &[(0x900, 0)]);
    assert!(matches!(
        proxy.dispatch(
            &Message::decode(&zero_work).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let empty_id = owners
        .repository
        .create(1, attribute(43), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(602, &empty_id.to_le_bytes(), &[], &[], &[(0x900, 0)])
        )
        .result,
        0
    );
    assert_eq!(&guest.memory[0x900..0x980], &[0xcc; 128]);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(602, &u64::MAX.to_le_bytes(), &[], &[], &[(0x900, 128)])
        )
        .result,
        2 | (1002 << 9)
    );
    proxy.close().unwrap();
    let mut denied = owners.proxy(42, 0, None);
    assert_eq!(
        call(
            &mut denied,
            &mut guest,
            &request(602, &u64::MAX.to_le_bytes(), &[], &[], &[(0x900, 128)])
        )
        .result,
        DENIED
    );
    denied.close().unwrap();
}
#[test]
fn save_verify_prepares_memory_before_permission_and_lifetime() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    owners
        .services
        .initialize_application(&loaded(42, 0, None))
        .unwrap();
    let object = owners.services.proxy().unwrap();
    let mut proxy = session(object.clone());
    let bytes = request(602, &u64::MAX.to_le_bytes(), &[], &[], &[(0x5000, 128)]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    object.close().unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    proxy.close().unwrap();
}
#[test]
fn save_corruption_keeps_directory_error_and_raw_write_extent() {
    let owners = Saves::new();
    let id = owners
        .repository
        .create(1, attribute(42), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 1 << 24, None);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(603, &id.to_le_bytes(), &[], &[], &[])
        )
        .result,
        2 | (6000 << 9)
    );
    let mut data = 0u64.to_le_bytes().to_vec();
    data.extend(id.to_le_bytes());
    assert_eq!(
        call(&mut proxy, &mut guest, &request(614, &data, &[], &[], &[])).result,
        2 | (6000 << 9)
    );
    let entity = owners
        .storage
        .save_root(1)
        .unwrap()
        .join(format!("{id:016x}"));
    std::fs::remove_dir_all(&entity).unwrap();
    std::fs::write(&entity, [0x5a; 0x8000]).unwrap();
    data.extend(0x1000i64.to_le_bytes());
    assert_eq!(
        call(&mut proxy, &mut guest, &request(1110, &data, &[], &[], &[])).result,
        0
    );
    let bytes = std::fs::read(&entity).unwrap();
    assert_eq!(&bytes[..0x1000], &[0x5a; 0x1000]);
    assert_eq!(&bytes[0x1000..0x5000], &[0xaa; 0x4000]);
    assert_eq!(&bytes[0x5000..], &[0x5a; 0x3000]);
    data[16..24].copy_from_slice(&(-1i64).to_le_bytes());
    assert_eq!(
        call(&mut proxy, &mut guest, &request(1110, &data, &[], &[], &[])).result,
        2 | (3005 << 9)
    );
    assert_eq!(std::fs::read(&entity).unwrap(), bytes);
    std::fs::write(&entity, [0x5a; 0x8000]).unwrap();
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(614, &data[..16], &[], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(std::fs::read(entity).unwrap(), [0xaa; 0x8000]);
    proxy.close().unwrap();
    let mut denied = owners.proxy(42, 0, None);
    assert_eq!(
        call(
            &mut denied,
            &mut guest,
            &request(603, &u64::MAX.to_le_bytes(), &[], &[], &[])
        )
        .result,
        DENIED
    );
    denied.close().unwrap();
}
#[test]
fn save_free_space_reads_one_byte_without_save_permission() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    let mut proxy = owners.proxy(42, 0, None);
    let reply = call(
        &mut proxy,
        &mut guest,
        &request(
            612,
            &[1, 0xfa, 0xfa, 0xfa, 0xfa, 0xfa, 0xfa, 0xfa],
            &[],
            &[],
            &[],
        ),
    );
    assert_eq!(reply.result, 0);
    assert!(i64::from_le_bytes(reply.data.try_into().unwrap()) > 0);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(612, &[255], &[], &[], &[])).result,
        2 | (6001 << 9)
    );
    proxy.close().unwrap();
}
#[test]
fn save_transfer_key_reads_input_before_permission_and_close() {
    let owners = Saves::new();
    let mut guest = Guest::new();
    owners
        .services
        .initialize_application(&loaded(42, 1 << 63, None))
        .unwrap();
    let object = owners.services.proxy().unwrap();
    let mut proxy = session(object.clone());
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(1100, &[], &[], &[(0x800, 0)], &[])
        )
        .result,
        DENIED
    );
    let bytes = request(1100, &[], &[], &[(0x5000, 16)], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    object.close().unwrap();
    assert!(matches!(
        proxy.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    proxy.close().unwrap();
}

fn save_control(command: u32, data: &[u8]) -> Vec<u8> {
    let mut bytes = request(command, data, &[], &[], &[]);
    bytes[..4].copy_from_slice(&5u32.to_le_bytes());
    bytes
}
fn save_domain(target: u32, command: u32, data: &[u8], objects: &[u32]) -> Vec<u8> {
    let mut bytes = vec![0; 8 + (48 + data.len() + objects.len() * 4).next_multiple_of(4)];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    let words = (bytes.len() - 8) as u32 / 4;
    bytes[4..8].copy_from_slice(&words.to_le_bytes());
    bytes[16] = 1;
    bytes[17] = objects.len() as u8;
    bytes[18..20].copy_from_slice(&((16 + data.len()) as u16).to_le_bytes());
    bytes[20..24].copy_from_slice(&target.to_le_bytes());
    bytes[32..36].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[40..44].copy_from_slice(&command.to_le_bytes());
    bytes[48..48 + data.len()].copy_from_slice(data);
    for (index, object) in objects.iter().enumerate() {
        bytes[48 + data.len() + index * 4..52 + data.len() + index * 4]
            .copy_from_slice(&object.to_le_bytes());
    }
    bytes
}
fn save_domain_request(
    target: u32,
    command: u32,
    data: &[u8],
    pointers: &[(u32, u16)],
    send: &[(u32, u32)],
) -> Vec<u8> {
    let mut bytes = request(command, data, pointers, send, &[]);
    let descriptor_end = 8 + pointers.len() * 8 + send.len() * 12;
    let raw_start = descriptor_end.next_multiple_of(16);
    bytes.splice(raw_start..raw_start, [0; 16]);
    let words = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) + 4;
    bytes[4..8].copy_from_slice(&words.to_le_bytes());
    bytes[raw_start] = 1;
    bytes[raw_start + 2..raw_start + 4].copy_from_slice(&((16 + data.len()) as u16).to_le_bytes());
    bytes[raw_start + 4..raw_start + 8].copy_from_slice(&target.to_le_bytes());
    bytes
}
fn save_domain_reply(
    proxy: &mut ServiceSession,
    guest: &mut Guest,
    bytes: &[u8],
) -> ServiceResponse {
    match proxy.dispatch(
        &Message::decode(bytes).unwrap(),
        CmifAlignment::MessageStart,
        guest,
    ) {
        DispatchOutcome::Reply(reply) => reply,
        DispatchOutcome::Fault(fault) => panic!("unexpected multi-commit fault: {fault:?}"),
        _ => panic!("expected multi-commit reply"),
    }
}
fn save_domain_close(proxy: &mut ServiceSession, guest: &mut Guest, id: u32) {
    let mut bytes = save_domain(id, 0, &[], &[]);
    bytes[16] = 2;
    bytes[18..20].fill(0);
    assert_eq!(save_domain_reply(proxy, guest, &bytes).reply.result, 0);
}
#[test]
fn multicommit_members_keep_content_after_proxy_close() {
    use jinnxd_filesystem::FileSystem;
    let owners = Saves::new();
    let key = attribute(42);
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&42u64.to_le_bytes());
    let id = owners.repository.create(1, key, extra).unwrap();
    owners
        .services
        .initialize_application(&loaded(42, 1 << 6, None))
        .unwrap();
    let object = owners.services.proxy().unwrap();
    let mut proxy = session(object.clone());
    let mut guest = Guest::new();
    let root = u32::from_le_bytes(
        call(&mut proxy, &mut guest, &save_control(0, &[]))
            .data
            .try_into()
            .unwrap(),
    );
    let manager = save_domain_reply(&mut proxy, &mut guest, &save_domain(root, 1200, &[], &[]))
        .domain_objects
        .unwrap()[0];
    let context_path = owners
        .storage
        .save_root(0)
        .unwrap()
        .join("8000000000000001");
    assert!(!context_path.exists());
    let filesystem = save_domain_reply(
        &mut proxy,
        &mut guest,
        &save_domain(root, 51, &open_data(key), &[]),
    )
    .domain_objects
    .unwrap()[0];
    assert_eq!(
        save_domain_reply(
            &mut proxy,
            &mut guest,
            &save_domain(manager, 1, &[], &[filesystem])
        )
        .reply
        .result,
        0
    );
    assert!(!context_path.exists());
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x106].copy_from_slice(b"/value");
    let mut create = vec![0; 16];
    create[8..].copy_from_slice(&4i64.to_le_bytes());
    assert_eq!(
        save_domain_reply(
            &mut proxy,
            &mut guest,
            &save_domain_request(filesystem, 0, &create, &[(0x100, 0x301)], &[])
        )
        .reply
        .result,
        0
    );
    let file_reply = save_domain_reply(
        &mut proxy,
        &mut guest,
        &save_domain_request(filesystem, 8, &2u32.to_le_bytes(), &[(0x100, 0x301)], &[]),
    );
    assert_eq!(file_reply.reply.result, 0);
    let file = file_reply.domain_objects.unwrap()[0];
    guest.memory[0x500..0x504].copy_from_slice(b"save");
    let mut write = vec![0; 24];
    write[16..].copy_from_slice(&4i64.to_le_bytes());
    assert_eq!(
        save_domain_reply(
            &mut proxy,
            &mut guest,
            &save_domain_request(file, 1, &write, &[], &[(0x500, 4)])
        )
        .reply
        .result,
        0
    );
    save_domain_close(&mut proxy, &mut guest, file);
    save_domain_close(&mut proxy, &mut guest, filesystem);
    object.close().unwrap();
    assert_eq!(
        save_domain_reply(&mut proxy, &mut guest, &save_domain(manager, 2, &[], &[]))
            .reply
            .result,
        0
    );
    assert_eq!(
        std::fs::read(
            owners
                .storage
                .save_root(1)
                .unwrap()
                .join(format!("{id:016x}/0/value"))
        )
        .unwrap(),
        b"save"
    );
    assert!(context_path.is_dir());
    let context_key = SaveAttribute::new(0, [0, 0], 0x8000000000000001, 0, 0, 0);
    let extra = owners
        .repository
        .read_extra_data(0, 0x8000000000000001, 0)
        .unwrap();
    assert_eq!(extra.data_size(), 0xc000);
    assert_eq!(extra.journal_size(), 0xc000);
    let context = owners.repository.open(0, &context_key, false).unwrap();
    assert_eq!(
        context.entry_type("/commitinfo"),
        Err(jinnxd_filesystem::FsError::PATH_NOT_FOUND)
    );
    save_domain_close(&mut proxy, &mut guest, manager);
    proxy.close().unwrap();
}
#[test]
fn multicommit_checks_limit_duplicates_and_mount_lifetime() {
    let owners = Saves::new();
    let keys: Vec<_> = (0..10)
        .map(|index| SaveAttribute::new(42, [UID[0] + index, UID[1]], 0, 1, 0, 0))
        .collect();
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&42u64.to_le_bytes());
    for key in &keys {
        owners.repository.create(1, *key, extra.clone()).unwrap();
    }
    let mut proxy = owners.proxy(42, 1 << 6, None);
    let mut guest = Guest::new();
    let root = u32::from_le_bytes(
        call(&mut proxy, &mut guest, &save_control(0, &[]))
            .data
            .try_into()
            .unwrap(),
    );
    let manager = save_domain_reply(&mut proxy, &mut guest, &save_domain(root, 1200, &[], &[]))
        .domain_objects
        .unwrap()[0];
    let mut filesystems = Vec::new();
    for &key in &keys {
        let filesystem = save_domain_reply(
            &mut proxy,
            &mut guest,
            &save_domain(root, 51, &open_data(key), &[]),
        )
        .domain_objects
        .unwrap()[0];
        assert_eq!(
            save_domain_reply(
                &mut proxy,
                &mut guest,
                &save_domain(manager, 1, &[], &[filesystem])
            )
            .reply
            .result,
            0
        );
        if filesystems.is_empty() {
            assert_eq!(
                save_domain_reply(
                    &mut proxy,
                    &mut guest,
                    &save_domain(manager, 1, &[], &[filesystem])
                )
                .reply
                .result,
                2 | (6463 << 9)
            );
        }
        filesystems.push(filesystem);
    }
    // At capacity the member limit takes precedence over duplicate identity.
    assert_eq!(
        save_domain_reply(
            &mut proxy,
            &mut guest,
            &save_domain(manager, 1, &[], &[filesystems[0]])
        )
        .reply
        .result,
        2 | (6710 << 9)
    );
    let wrong_type = save_domain(manager, 1, &[], &[root]);
    assert!(matches!(
        proxy.dispatch(
            &Message::decode(&wrong_type).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    for filesystem in filesystems {
        save_domain_close(&mut proxy, &mut guest, filesystem);
    }
    assert_eq!(
        save_domain_reply(
            &mut proxy,
            &mut guest,
            &save_domain(root, 51, &open_data(keys[0]), &[])
        )
        .reply
        .result,
        2 | (6709 << 9)
    );
    save_domain_close(&mut proxy, &mut guest, manager);
    assert_eq!(
        save_domain_reply(
            &mut proxy,
            &mut guest,
            &save_domain(root, 51, &open_data(keys[0]), &[])
        )
        .reply
        .result,
        0
    );
    proxy.close().unwrap();
}
#[cfg(unix)]
#[test]
fn multicommit_keeps_context_directory_create_error() {
    use jinnxd_filesystem::FileSystem;
    let owners = Saves::new();
    let key = SaveAttribute::new(0, [0, 0], 0x8000000000000001, 0, 0, 0);
    owners
        .repository
        .create(0, key, jinnxd_filesystem::ExtraData::default())
        .unwrap();
    let context = owners.repository.open(0, &key, false).unwrap();
    context.create_directory("/commitinfo").unwrap();
    context.commit().unwrap();
    drop(context);
    let mut proxy = owners.proxy(42, 0, None);
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(1200, &[], &[], &[], &[])).result,
        0
    );
    let mut manager = guest.sessions.remove(0);
    // The Unix host rejects creating a file over a directory as a native
    // collision. The context update attempts its commit even after the failure.
    let bytes = request(2, &[], &[], &[], &[]);
    match manager.dispatch(
        &Message::decode(&bytes).unwrap(),
        CmifAlignment::MessageStart,
        &mut guest,
    ) {
        DispatchOutcome::Fault(ServiceFault::Native(error)) => assert_eq!(
            error.downcast_ref::<jinnxd_filesystem::FsError>(),
            Some(&jinnxd_filesystem::FsError::DIRECTORY_COLLISION),
        ),
        _ => panic!("expected native context-create collision"),
    }
    assert_eq!(
        owners
            .repository
            .open(0, &key, false)
            .unwrap()
            .entry_type("/commitinfo"),
        Ok(jinnxd_filesystem::EntryType::Directory)
    );
    manager.close().unwrap();
    proxy.close().unwrap();
}

fn save_root_path(proxy: &mut ServiceSession, guest: &mut Guest, path: &[u8]) -> ServiceReply {
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x100 + path.len()].copy_from_slice(path);
    call(
        proxy,
        guest,
        &request(1002, &[], &[(0x100, 0x301)], &[], &[]),
    )
}
#[test]
fn save_debug_root_guest_path_results_and_preparation_order() {
    let owners = Saves::new();
    let mut proxy = owners.proxy(42, 1 << 25, None);
    let mut guest = Guest::new();
    // Recorded from a reference implementation. Only results and root
    // presence are checked; creating a User target-manager faults.
    let cases: &[(&[u8], u32)] = &[
        (b"", 0),
        (b".", 0),
        (b"..", 6006),
        (b"foo/../bar", 0),
        (b"/../root", 6006),
        (b"C:foo", 0),
        (b"0:/a", 0),
        (b"?:/a", 0),
        (b"[:/a", 6004),
        (b"//host/share/path", 0),
        (b"//host", 0),
        (b"//host//share", 6005),
        (b"//ho?st/share", 0),
        (b"bad:name", 6005),
        (b"?/root", 6005),
        (b"/a?", 6004),
        (b"./C:/foo", 6004),
        (b"\\\\?\\C:\\foo", 0),
        (&[0xff], 6005),
    ];
    for &(path, description) in cases {
        assert_eq!(
            save_root_path(&mut proxy, &mut guest, path).result,
            if description == 0 {
                0
            } else {
                2 | (description << 9)
            },
            "path bytes {path:?}"
        );
    }
    // After the DOS prefix and drive, the remaining path must start with a separator.
    assert_eq!(
        save_root_path(&mut proxy, &mut guest, b"\\\\?\\C:foo").result,
        2 | (6005 << 9)
    );
    assert_eq!(
        call(&mut proxy, &mut guest, &request(1013, &[], &[], &[], &[])).result,
        0
    );
    proxy.close().unwrap();
    let mut denied = owners.proxy(42, 0, None);
    assert_eq!(
        save_root_path(&mut denied, &mut guest, &[0xff]).result,
        DENIED
    );
    assert_eq!(
        call(&mut denied, &mut guest, &request(1013, &[], &[], &[], &[])).result,
        DENIED
    );
    let invalid = request(1002, &[], &[(0xffff, 0x301)], &[], &[]);
    assert!(matches!(
        denied.dispatch(
            &Message::decode(&invalid).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    denied.close().unwrap();
}
#[test]
fn debug_save_root_keeps_user_extra_and_physical_scopes() {
    let owners = Saves::new();
    let user = attribute(42);
    let system = SaveAttribute::new(42, [0, 0], 0x8000000000000033, 0, 0, 0);
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&42u64.to_le_bytes());
    extra.set_data_size(4096);
    let user_id = owners.repository.create(1, user, extra.clone()).unwrap();
    let system_id = owners.repository.create(0, system, extra.clone()).unwrap();
    let user_original = owners.repository.read_extra_data(1, user_id, 1).unwrap();
    let system_original = owners.repository.read_extra_data(0, system_id, 0).unwrap();
    let mut proxy = owners.proxy(
        42,
        (1 << 25) | (1 << 30) | (1 << 14) | (1 << 5) | (1 << 21),
        None,
    );
    let mut guest = Guest::new();
    let mut query = 1u64.to_le_bytes().to_vec();
    query.extend(user_id.to_le_bytes());
    assert_eq!(
        call(&mut proxy, &mut guest, &request(615, &query, &[], &[], &[])).result,
        2 | (4303 << 9)
    );
    assert_eq!(save_root_path(&mut proxy, &mut guest, b"").result, 0);
    let query_bytes = request(615, &query, &[], &[], &[]);
    assert!(matches!(
        proxy.dispatch(
            &Message::decode(&query_bytes).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    // Invalid normalization does not clear a previously published root.
    assert_eq!(
        save_root_path(&mut proxy, &mut guest, b"/a?").result,
        2 | (6004 << 9)
    );
    assert!(matches!(
        proxy.dispatch(
            &Message::decode(&query_bytes).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let mut missing = 1u64.to_le_bytes().to_vec();
    missing.extend(u64::MAX.to_le_bytes());
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(615, &missing, &[], &[], &[])
        )
        .result,
        2 | (1002 << 9)
    );
    owners.repository.set_state(1, user_id, 4).unwrap();
    assert_eq!(
        call(&mut proxy, &mut guest, &query_bytes).result,
        2 | (6906 << 9)
    );
    owners.repository.set_state(1, user_id, 0).unwrap();
    let mut system_query = 0u64.to_le_bytes().to_vec();
    system_query.extend(system_id.to_le_bytes());
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(615, &system_query, &[], &[], &[])
        )
        .result,
        2 | (4303 << 9)
    );
    guest.memory[0x800..0xa00].fill(0xcc);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(57, &query, &[], &[], &[(0x800, 512)])
        )
        .result,
        0
    );
    assert_eq!(&guest.memory[0x800..0xa00], &[0; 512]);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(57, &system_query, &[], &[], &[(0x800, 512)])
        )
        .result,
        0
    );
    assert_eq!(&guest.memory[0x800..0xa00], &system_original.0);
    guest.memory[0x1000..0x1200].fill(0xff);
    guest.memory[0x1400..0x1600].fill(0xff);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(66, &query, &[], &[(0x1000, 512), (0x1400, 512)], &[])
        )
        .result,
        0
    );
    assert_eq!(
        owners.repository.read_extra_data(1, user_id, 1).unwrap().0,
        user_original.0
    );
    let cache = SaveAttribute::new(42, [0, 0], 0, 5, 0, 3);
    owners.repository.create(1, cache, extra.clone()).unwrap();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(630, &[0], &[], &[], &[])).result,
        0
    );
    let sizes = call(
        &mut proxy,
        &mut guest,
        &request(34, &3u16.to_le_bytes(), &[], &[], &[]),
    );
    assert_eq!(sizes.result, 0);
    assert_eq!(sizes.data, [0; 16]);
    // Independent proxies retain their own root state.
    let mut ordinary = owners.proxy(42, 1 << 30, None);
    assert_eq!(
        call(&mut ordinary, &mut guest, &query_bytes).result,
        2 | (4303 << 9)
    );
    ordinary.close().unwrap();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(1013, &[], &[], &[], &[])).result,
        0
    );
    assert_eq!(
        call(&mut proxy, &mut guest, &query_bytes).result,
        2 | (4303 << 9)
    );
    proxy.close().unwrap();
}
#[test]
fn debug_save_root_checks_owner_permission_and_verify_errors() {
    let owners = Saves::new();
    let key = attribute(42);
    let mut extra = jinnxd_filesystem::ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&42u64.to_le_bytes());
    let id = owners.repository.create(1, key, extra).unwrap();
    let mut proxy = owners.proxy(42, (1 << 25) | (1 << 6) | (1 << 13) | (1 << 5), None);
    let mut guest = Guest::new();
    assert_eq!(
        save_root_path(&mut proxy, &mut guest, b"relative").result,
        0
    );
    let mut data = 1u64.to_le_bytes().to_vec();
    data.extend(id.to_le_bytes());
    let open = request(51, &open_data(key), &[], &[], &[]);
    assert!(matches!(
        proxy.dispatch(
            &Message::decode(&open).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let verify = request(613, &data, &[], &[], &[(0x1000, 16)]);
    assert!(matches!(
        proxy.dispatch(
            &Message::decode(&verify).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    // Extension reaches emulated-root creation after publishing state4.
    let mut extend = data.clone();
    extend.extend(8192i64.to_le_bytes());
    extend.extend(4096i64.to_le_bytes());
    let bytes = request(32, &extend, &[], &[], &[]);
    assert!(matches!(
        proxy.dispatch(
            &Message::decode(&bytes).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(
        owners
            .repository
            .list(1)
            .unwrap()
            .iter()
            .find(|(_, v)| v.save_id() == id)
            .unwrap()
            .1
            .state(),
        4
    );
    owners.repository.set_state(1, id, 0).unwrap();
    // Creation still ensures the physical directory. Its final emulated extra
    // write is a no-op, so it does not initialize a directory-backed save filesystem.
    let created = SaveAttribute::new(42, [UID[0] + 100, UID[1]], 0, 1, 0, 0);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(22, &create_data(created, 42), &[], &[], &[])
        )
        .result,
        0
    );
    let created_id = owners
        .repository
        .list(1)
        .unwrap()
        .iter()
        .find(|(a, _)| *a == created)
        .unwrap()
        .1
        .save_id();
    let physical = owners
        .storage
        .save_root(1)
        .unwrap()
        .join(format!("{created_id:016x}"));
    assert!(physical.is_dir());
    assert_eq!(std::fs::read_dir(&physical).unwrap().count(), 0);
    proxy.close().unwrap();
    // Extra-data access observes a zero owner for emulated User saves.
    // With no general read grant, owned System saves lose their owner grant.
    let system_user = SaveAttribute::new(42, [0, 0], 0x8000000000000034, 0, 0, 0);
    let mut owned = jinnxd_filesystem::ExtraData::default();
    owned.0[0x40..0x48].copy_from_slice(&42u64.to_le_bytes());
    let system_user_id = owners.repository.create(1, system_user, owned).unwrap();
    let mut permission = owners.proxy(42, 1 << 25, None);
    let mut query = 1u64.to_le_bytes().to_vec();
    query.extend(system_user_id.to_le_bytes());
    assert_eq!(
        call(
            &mut permission,
            &mut guest,
            &request(57, &query, &[], &[], &[(0x800, 512)])
        )
        .result,
        0
    );
    assert_eq!(save_root_path(&mut permission, &mut guest, b".").result, 0);
    assert_eq!(
        call(
            &mut permission,
            &mut guest,
            &request(57, &query, &[], &[], &[(0x800, 512)])
        )
        .result,
        DENIED
    );
    permission.close().unwrap();
}

#[test]
fn reserved_indexer_skips_row_creation_and_cleanup_token() {
    let owners = Saves::new();
    let reserved = SaveAttribute::new(42, [0, 0], 0x8000000000000000, 0, 0, 0);
    let mut data = create_data(reserved, 42);
    data[100] = 0;
    data.truncate(128);
    let mut proxy = owners.proxy(42, 1 << 3, None);
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut proxy, &mut guest, &request(23, &data, &[], &[], &[])).result,
        0
    );
    let pending = owners
        .repository
        .create(1, attribute(43), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    owners.repository.set_state(1, pending, 3).unwrap();
    let mut open_reserved = 0u64.to_le_bytes().to_vec();
    open_reserved.extend(reserved.0);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(52, &open_reserved, &[], &[], &[])
        )
        .result,
        0
    );
    guest.sessions.remove(0).close().unwrap();
    assert_eq!(
        owners
            .repository
            .list(1)
            .unwrap()
            .iter()
            .find(|(_, value)| value.save_id() == pending)
            .unwrap()
            .1
            .state(),
        3
    );
    // The reserved branch applies owner policy and read-only/quota wrappers.
    let mut readonly = Vec::new();
    for _ in 0..10 {
        assert_eq!(
            call(
                &mut proxy,
                &mut guest,
                &request(53, &open_reserved, &[], &[], &[])
            )
            .result,
            0
        );
        readonly.push(guest.sessions.remove(0));
    }
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(51, &open_reserved, &[], &[], &[])
        )
        .result,
        2 | (6709 << 9)
    );
    path(&mut guest);
    assert_eq!(
        call(
            &mut readonly[0],
            &mut guest,
            &request(0, &[0; 16], &[(0x100, 0x301)], &[], &[])
        )
        .result,
        2 | (6369 << 9)
    );
    for mut child in readonly {
        child.close().unwrap();
    }
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(51, &open_reserved, &[], &[], &[])
        )
        .result,
        0
    );
    guest.sessions.remove(0).close().unwrap();
    let mut reader = owners.proxy(42, 1 << 6, None);
    assert_eq!(
        call(
            &mut reader,
            &mut guest,
            &request(61, &1u64.to_le_bytes(), &[], &[], &[])
        )
        .result,
        0
    );
    guest.sessions.remove(0).close().unwrap();
    assert!(owners.repository.list(1).unwrap().is_empty());
    reader.close().unwrap();
    proxy.close().unwrap();
}
#[test]
fn reserved_missing_and_debug_user_skip_index_initialization() {
    let reserved = SaveAttribute::new(42, [0, 0], 0x8000000000000000, 0, 0, 0);
    let owners = Saves::new();
    let physical = owners
        .storage
        .save_root(0)
        .unwrap()
        .join("8000000000000000");
    let mut proxy = owners.proxy(42, (1 << 3) | (1 << 6), None);
    let mut guest = Guest::new();
    let mut data = 0u64.to_le_bytes().to_vec();
    data.extend(reserved.0);
    assert_eq!(
        call(&mut proxy, &mut guest, &request(52, &data, &[], &[], &[])).result,
        2 | (1002 << 9)
    );
    assert!(!physical.exists());
    let pending = owners
        .repository
        .create(1, attribute(43), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    owners.repository.set_state(1, pending, 3).unwrap();
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(61, &1u64.to_le_bytes(), &[], &[], &[])
        )
        .result,
        0
    );
    guest.sessions.remove(0).close().unwrap();
    assert!(owners.repository.list(1).unwrap().is_empty());
    proxy.close().unwrap();
    let debug = Saves::new();
    let pending = debug
        .repository
        .create(1, attribute(43), jinnxd_filesystem::ExtraData::default())
        .unwrap();
    debug.repository.set_state(1, pending, 3).unwrap();
    let mut proxy = debug.proxy(42, (1 << 3) | (1 << 25), None);
    assert_eq!(save_root_path(&mut proxy, &mut guest, b".").result, 0);
    data[..8].copy_from_slice(&1u64.to_le_bytes());
    let bytes = request(52, &data, &[], &[], &[]);
    assert!(matches!(
        proxy.dispatch(
            &Message::decode(&bytes).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(
        debug
            .repository
            .list(1)
            .unwrap()
            .iter()
            .find(|(_, value)| value.save_id() == pending)
            .unwrap()
            .1
            .state(),
        3
    );
    proxy.close().unwrap();
}
#[test]
fn debug_save_create_keeps_unindexed_file_and_durable_row() {
    let owners = Saves::new();
    let physical = owners
        .storage
        .save_root(1)
        .unwrap()
        .join("0000000000000001");
    std::fs::write(&physical, b"unindexed sentinel").unwrap();
    let mut proxy = owners.proxy(42, (1 << 25) | (1 << 13), None);
    let mut guest = Guest::new();
    assert_eq!(save_root_path(&mut proxy, &mut guest, b".").result, 0);
    assert_eq!(
        call(
            &mut proxy,
            &mut guest,
            &request(22, &create_data(attribute(42), 42), &[], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(std::fs::read(&physical).unwrap(), b"unindexed sentinel");
    let fresh = SaveRepository::new(owners.storage.clone());
    let rows = fresh.list(1).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].0, attribute(42));
    assert_eq!(rows[0].1.save_id(), 1);
    assert_eq!(rows[0].1.state(), 0);
    proxy.close().unwrap();
}
#[test]
fn unc_duplicate_separator_precedes_invalid_hostname() {
    let owners = Saves::new();
    let mut proxy = owners.proxy(42, 1 << 25, None);
    let mut guest = Guest::new();
    for &(path, description) in &[
        (b"//bad*//share".as_slice(), 6005),
        (b"//bad*/".as_slice(), 6004),
        (b"//..//share".as_slice(), 6005),
        (b"//bad$//share".as_slice(), 6005),
        (b"//bad$/".as_slice(), 6004),
    ] {
        assert_eq!(
            save_root_path(&mut proxy, &mut guest, path).result,
            2 | (description << 9)
        );
    }
    proxy.close().unwrap();
}

#[test]
fn normal_save_creation_keeps_file_after_image_failure() {
    let owners = Saves::new();
    let physical = owners
        .storage
        .save_root(1)
        .unwrap()
        .join("0000000000000001");
    std::fs::write(&physical, b"unindexed sentinel").unwrap();
    let mut proxy = owners.proxy(42, 1 << 13, None);
    let mut guest = Guest::new();
    let bytes = request(22, &create_data(attribute(42), 42), &[], &[], &[]);
    match proxy.dispatch(
        &Message::decode(&bytes).unwrap(),
        CmifAlignment::MessageStart,
        &mut guest,
    ) {
        DispatchOutcome::Fault(ServiceFault::Native(error)) => assert_eq!(
            error.downcast_ref::<jinnxd_filesystem::FsError>(),
            Some(&jinnxd_filesystem::FsError::HostFailure(
                jinnxd_filesystem::HostFailure::UnimplementedSaveImage
            ))
        ),
        _ => panic!("expected actual file image initialization native fault"),
    }
    assert_eq!(std::fs::read(&physical).unwrap(), b"unindexed sentinel");
    let fresh = SaveRepository::new(owners.storage.clone());
    assert!(fresh.list(1).unwrap().is_empty());
    proxy.close().unwrap();
}

#[test]
fn reserved_file_open_skips_index_and_reaches_image_fault() {
    let owners = Saves::new();
    let physical = owners
        .storage
        .save_root(0)
        .unwrap()
        .join("8000000000000000");
    std::fs::write(&physical, b"reserved image sentinel").unwrap();
    let reserved = SaveAttribute::new(42, [0, 0], 0x8000000000000000, 0, 0, 0);
    let mut data = 0u64.to_le_bytes().to_vec();
    data.extend(reserved.0);
    let mut proxy = owners.proxy(42, 1 << 3, None);
    let mut guest = Guest::new();
    let bytes = request(52, &data, &[], &[], &[]);
    match proxy.dispatch(
        &Message::decode(&bytes).unwrap(),
        CmifAlignment::MessageStart,
        &mut guest,
    ) {
        DispatchOutcome::Fault(ServiceFault::Native(error)) => assert_eq!(
            error.downcast_ref::<jinnxd_filesystem::FsError>(),
            Some(&jinnxd_filesystem::FsError::HostFailure(
                jinnxd_filesystem::HostFailure::UnimplementedSaveImage
            ))
        ),
        _ => panic!("reserved file must reach actual image initialization native fault"),
    }
    assert_eq!(
        std::fs::read(&physical).unwrap(),
        b"reserved image sentinel"
    );
    assert_eq!(
        std::fs::read_dir(physical.parent().unwrap())
            .unwrap()
            .count(),
        1
    );
    proxy.close().unwrap();
}

fn indexed_file_open(command: u32) {
    let owners = Saves::new();
    let mut proxy = owners.proxy(42, 1 << 35, None);
    let mut guest = Guest::new();
    assert_eq!(create(&mut proxy, &mut guest, attribute(42), 42), 0);
    let mut mounted = open(&mut proxy, &mut guest, attribute(42), false);
    mounted.close().unwrap();
    let rows = owners.repository.list(1).unwrap();
    let physical = owners
        .storage
        .save_root(1)
        .unwrap()
        .join(format!("{:016x}", rows[0].1.save_id()));
    std::fs::remove_dir_all(&physical).unwrap();
    std::fs::write(&physical, b"indexed image sentinel").unwrap();
    let bytes = request(command, &open_data(attribute(42)), &[], &[], &[]);
    match proxy.dispatch(
        &Message::decode(&bytes).unwrap(),
        CmifAlignment::MessageStart,
        &mut guest,
    ) {
        DispatchOutcome::Fault(ServiceFault::Native(error)) => assert_eq!(
            error.downcast_ref::<jinnxd_filesystem::FsError>(),
            Some(&jinnxd_filesystem::FsError::HostFailure(
                jinnxd_filesystem::HostFailure::UnimplementedSaveImage
            ))
        ),
        _ => panic!("indexed file must reach actual image initialization native fault"),
    }
    assert_eq!(std::fs::read(&physical).unwrap(), b"indexed image sentinel");
    assert_eq!(
        SaveRepository::new(owners.storage.clone()).list(1).unwrap(),
        rows
    );
    #[cfg(unix)]
    if command == 53 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&physical, std::fs::Permissions::from_mode(0o400)).unwrap();
        // Read-only save mounts open their image storage with read/write access.
        assert_eq!(
            call(
                &mut proxy,
                &mut guest,
                &request(command, &open_data(attribute(42)), &[], &[], &[])
            )
            .result,
            2 | (7 << 9)
        );
        std::fs::set_permissions(&physical, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            SaveRepository::new(owners.storage.clone()).list(1).unwrap(),
            rows
        );
    }
    proxy.close().unwrap();
}

#[test]
fn indexed_file_rw_failure_keeps_durable_row() {
    indexed_file_open(51);
}

#[test]
fn indexed_readonly_file_uses_rw_storage_and_keeps_row() {
    indexed_file_open(53);
}
