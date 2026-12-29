pub(crate) fn programs() -> std::sync::Arc<crate::filesystem::LoadedPrograms> {
    let registry = crate::tests::registry(0x1000000).unwrap();
    std::sync::Arc::new(crate::filesystem::LoadedPrograms::new(
        registry.kernel.clone(),
    ))
}
fn account_service(
    store: std::sync::Arc<super::AccountStore>,
    admin: bool,
) -> super::AccountService {
    super::AccountService::new(
        store,
        if admin {
            super::AccountAccess::Administrator
        } else {
            super::AccountAccess::Application
        },
        programs(),
        false,
    )
}
use super::*;
use crate::tests::capture_logs;
use jinnxd_ipc::*;
use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
pub(crate) struct Directory(pub(crate) PathBuf);
impl Directory {
    pub(crate) fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "application-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
pub(crate) struct SdkMemory {
    thread: jinnxd_kernel::HostedThread,
    _registry: jinnxd_kernel::ProcessRegistry,
    owner: jinnxd_kernel::RetainedProcessMemory,
    heap: u64,
    reads: Vec<usize>,
}
impl Drop for SdkMemory {
    fn drop(&mut self) {
        let result = {
            let _callback = self.thread.enter_callback();
            self.thread.finish()
        };
        if !std::thread::panicking() {
            result.unwrap();
        }
    }
}
#[derive(Default)]
pub(crate) struct Host {
    pub(crate) memory: Vec<u8>,
    pub(crate) sessions: Vec<ServiceSession>,
    pub(crate) receiving: Option<Arc<jinnxd_kernel::service_host::HostedServer>>,
    pub(crate) sdk_memory: Option<SdkMemory>,
}
impl Host {
    fn prepare_sdk_memory(&mut self, session: &mut ServiceSession) -> u64 {
        use jinnxd_memory::GuestMemory;
        if self.sdk_memory.is_none() {
            let (registry, server, mut thread) = receiving_server();
            let _callback = thread.enter_callback();
            let reply = thread
                .call(jinnxd_kernel::SvcCall::SetHeapSize { size: 0x200000 })
                .unwrap();
            assert_eq!(reply.result, 0);
            let heap = reply.outputs[0];
            let owner = thread.ipc_context().process.memory.clone();
            self.receiving = Some(server);
            self.sdk_memory = Some(SdkMemory {
                thread,
                _registry: registry,
                owner,
                heap,
                reads: Vec::new(),
            });
        }
        let memory = self.sdk_memory.as_ref().unwrap();
        // The Vec initializes and observes the fixture; service IO uses only the receiver heap.
        memory.owner.write(memory.heap, &self.memory).unwrap();
        session.pointer_buffer.address = memory.heap + 0x1000;
        memory.heap
    }
    fn fragment_sdk_memory(&mut self, session: &mut ServiceSession) {
        self.prepare_sdk_memory(session);
        let memory = self.sdk_memory.as_mut().unwrap();
        let address = memory.owner.layout().stack.start + 0x1000000;
        for offset in (0..self.memory.len()).step_by(0x1000) {
            let page = jinnxd_kernel::MemoryPages::new(0x1000).unwrap();
            memory
                .owner
                .map_pages(
                    address + offset as u64,
                    &page,
                    jinnxd_kernel::PageState::Stack,
                    jinnxd_kernel::Permission::ReadWrite,
                )
                .unwrap();
        }
        memory.heap = address;
    }
    fn observe_sdk_memory(&mut self) {
        use jinnxd_memory::GuestMemory;
        if let Some(memory) = &self.sdk_memory {
            memory.owner.read(memory.heap, &mut self.memory).unwrap();
        }
    }
}
impl ServiceHost for Host {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        self.receiving
            .as_ref()
            .map(|s| s.as_ref() as &dyn std::any::Any)
    }
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        if let Some(memory) = &mut self.sdk_memory {
            use jinnxd_memory::GuestMemory;
            memory.reads.push(output.len());
            return memory
                .owner
                .read(address, output)
                .map_err(|_| jinnxd_kernel::KernelError::InvalidMemoryState.result_code());
        }
        output.copy_from_slice(
            self.memory
                .get(address as usize..address as usize + output.len())
                .ok_or(99u32)?,
        );
        Ok(())
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        if let Some(memory) = &self.sdk_memory {
            use jinnxd_memory::GuestMemory;
            return memory
                .owner
                .write(address, input)
                .map_err(|_| jinnxd_kernel::KernelError::InvalidMemoryState.result_code());
        }
        self.memory
            .get_mut(address as usize..address as usize + input.len())
            .ok_or(99u32)?
            .copy_from_slice(input);
        Ok(())
    }
    fn export_session(
        &mut self,
        session: ServiceSession,
        _: SessionExport,
    ) -> Result<u32, ServiceFault> {
        self.sessions.push(session);
        Ok(self.sessions.len() as u32)
    }
}
pub(crate) fn session(service: ServiceObject) -> ServiceSession {
    ServiceSession::new(
        service,
        ServiceProfile::Hle,
        BufferRange {
            address: 0x1000,
            size: 0x1000,
        },
        DomainPool::new(64, 16),
    )
}
pub(crate) fn call(
    session: &mut ServiceSession,
    host: &mut Host,
    id: u32,
    data: &[u8],
) -> ServiceReply {
    match call_outcome(session, host, id, data) {
        DispatchOutcome::Reply(r) => r.reply,
        _ => panic!("expected CMIF reply"),
    }
}
pub(crate) fn call_outcome(
    session: &mut ServiceSession,
    host: &mut Host,
    id: u32,
    data: &[u8],
) -> DispatchOutcome {
    let mut bytes = vec![0; 8 + (32 + data.len()).next_multiple_of(4)];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    let words = ((bytes.len() - 8) / 4) as u32;
    bytes[4..8].copy_from_slice(&words.to_le_bytes());
    bytes[16..20].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[24..28].copy_from_slice(&id.to_le_bytes());
    bytes[32..32 + data.len()].copy_from_slice(data);
    let message = Message::decode(&bytes).unwrap();
    session.dispatch(&message, CmifAlignment::MessageStart, host)
}

#[test]
fn account_default_profile_is_saved_and_null_uid_is_rejected() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut account = session(Arc::new(account_service(store, false)));
    let mut host = Host::default();
    assert_eq!(call(&mut account, &mut host, 0, &[]).data, [1, 0, 0, 0]);
    assert_eq!(call(&mut account, &mut host, 1, &[0; 16]).result, 0x287c);
    assert_eq!(
        call(&mut account, &mut host, 4, &[]).data,
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    let profiles: serde_json::Value =
        serde_json::from_slice(&fs::read(root.0.join("system/Profiles.json")).unwrap()).unwrap();
    assert_eq!(profiles["profiles"][0]["name"], "Player");
    let reopened = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut restarted = session(Arc::new(account_service(reopened, false)));
    assert_eq!(call(&mut restarted, &mut host, 0, &[]).data, [1, 0, 0, 0]);
}

#[test]
fn registration_requires_frontend_user_creation() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut host = Host::default();
    let mut permitted = |access, user_creation| {
        let service = AccountService::new(store.clone(), access, programs(), user_creation);
        call(&mut session(Arc::new(service)), &mut host, 50, &[]).data
    };
    assert_eq!(permitted(AccountAccess::Application, false), [0]);
    assert_eq!(permitted(AccountAccess::Application, true), [1]);
    assert_eq!(permitted(AccountAccess::System, false), [1]);
}

/// Setting `root` to `<data>/system` writes the nested profiles migrated
/// by `open`.
fn write_profiles(root: &std::path::Path, user: UserId, name: &str) {
    let store = AccountStore::open(root, None).unwrap();
    store.add_user(user, name, Vec::new()).unwrap();
    store.open_user(user).unwrap();
}
fn user_names(store: &AccountStore) -> Vec<(UserId, Option<String>)> {
    let users = store.users().into_iter();
    users.map(|user| (user.user_id, user.name)).collect()
}

#[test]
fn unloadable_nested_profiles_leave_current_profiles_unchanged() {
    let root = Directory::new();
    let current = UserId([0x1111, 0x2222]);
    write_profiles(&root.0, current, "Current");
    let nested = root.0.join("system/system/Profiles.json");
    fs::create_dir_all(nested.parent().unwrap()).unwrap();
    fs::write(&nested, b"{ not json").unwrap();
    let store = AccountStore::open(&root.0, None).unwrap();
    assert_eq!(
        user_names(&store),
        [
            (UserId::DEFAULT, Some("Player".to_owned())),
            (current, Some("Current".to_owned()))
        ]
    );
    assert_eq!(store.last_opened_user(), Some(current));
    assert_eq!(fs::read(&nested).unwrap(), b"{ not json");

    // A nested entry that cannot be read does not fail the open either.
    fs::remove_file(&nested).unwrap();
    fs::create_dir(&nested).unwrap();
    assert_eq!(
        AccountStore::open(&root.0, None)
            .unwrap()
            .last_opened_user(),
        Some(current)
    );
    assert!(nested.is_dir());
}

#[test]
fn nested_profiles_preserve_unloadable_current_copy() {
    let root = Directory::new();
    let earlier = UserId([0x3333, 0x4444]);
    write_profiles(&root.0.join("system"), earlier, "Earlier");
    fs::write(root.0.join("system/Profiles.json"), b"{ not json").unwrap();
    let store = AccountStore::open(&root.0, None).unwrap();
    assert_eq!(store.last_opened_user(), Some(earlier));
    assert_eq!(
        fs::read(root.0.join("system/Profiles.json.corrupt")).unwrap(),
        b"{ not json"
    );
    assert!(!root.0.join("system/system/Profiles.json").exists());
}

#[test]
fn concurrent_profile_migration_merges_without_temporary_files() {
    let root = Directory::new();
    let (current, earlier) = (UserId([0x1111, 0x2222]), UserId([0x3333, 0x4444]));
    write_profiles(&root.0, current, "Current");
    write_profiles(&root.0.join("system"), earlier, "Earlier");
    let start = std::sync::Barrier::new(8);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                start.wait();
                AccountStore::open(&root.0, None).unwrap();
            });
        }
    });
    let store = AccountStore::open(&root.0, None).unwrap();
    assert_eq!(store.last_opened_user(), Some(current));
    assert!(store.contains(earlier));
    assert!(
        root.0
            .join("system/system/Profiles.json.migrated")
            .is_file()
    );
    let names: Vec<_> = fs::read_dir(root.0.join("system"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert!(
        !names
            .iter()
            .any(|name| name.to_string_lossy().ends_with(".tmp")),
        "{names:?}"
    );
}

/// Application records at `level` that name `path`.
fn records_naming(
    logs: &[(log::Level, String, String)],
    level: log::Level,
    path: &std::path::Path,
) -> usize {
    let path = path.display().to_string();
    let naming = |(l, target, message): &&(log::Level, String, String)| {
        *l == level && target == "Application" && message.contains(&path)
    };
    logs.iter().filter(naming).count()
}

/// Profiles read before a bad entry or last opened user survive loading.
/// Nested profiles are added to those entries, and the default profile opens.
#[test]
fn nested_profiles_merge_into_partly_invalid_file() {
    let (current, after, earlier) = (
        UserId([0x1111, 0x2222]),
        UserId([0x5555, 0x6666]),
        UserId([0x3333, 0x4444]),
    );
    let profile = |id: UserId, name: &str| {
        serde_json::json!({
            "user_id": id.to_string(), "name": name, "image": null,
            "last_modified_timestamp": 1, "account_state": "Closed", "online_play_state": "Closed"
        })
    };
    let bad_entry = serde_json::json!({
        "profiles": [profile(current, "Current"), {"user_id": "bad", "name": "Broken"}, profile(after, "After")],
        "last_opened": current.to_string()
    });
    let bad_last_opened = serde_json::json!({
        "profiles": [profile(current, "Current"), profile(after, "After")],
        "last_opened": "bad"
    });
    for (file, read) in [
        (bad_entry, vec![current]),
        (bad_last_opened, vec![current, after]),
    ] {
        let root = Directory::new();
        write_profiles(&root.0.join("system"), earlier, "Earlier");
        let path = root.0.join("system/Profiles.json");
        fs::write(&path, serde_json::to_vec(&file).unwrap()).unwrap();
        let store = AccountStore::open(&root.0, None).unwrap();
        let users: Vec<UserId> = store.users().iter().map(|user| user.user_id).collect();
        let expected = [read, vec![earlier, UserId::DEFAULT]].concat();
        assert_eq!(users, expected);
        assert_eq!(store.last_opened_user(), Some(UserId::DEFAULT));
        assert!(!root.0.join("system/Profiles.json.corrupt").exists());
        assert!(
            root.0
                .join("system/system/Profiles.json.migrated")
                .is_file()
        );
    }
}

#[test]
fn repeated_migration_keeps_prior_corrupt_and_migrated_copies() {
    let root = Directory::new();
    let system = root.0.join("system");
    write_profiles(&system, UserId([0x3333, 0x4444]), "Earlier");
    fs::write(system.join("Profiles.json"), b"{ not json").unwrap();
    fs::write(system.join("Profiles.json.corrupt"), b"earlier copy").unwrap();
    AccountStore::open(&root.0, None).unwrap();
    assert_eq!(
        fs::read(system.join("Profiles.json.corrupt")).unwrap(),
        b"earlier copy"
    );
    assert_eq!(
        fs::read(system.join("Profiles.json.corrupt.1")).unwrap(),
        b"{ not json"
    );

    write_profiles(&system, UserId([0x5555, 0x6666]), "Later");
    let nested = system.join("system/Profiles.json");
    let later = fs::read(&nested).unwrap();
    fs::write(nested.with_extension("json.migrated"), b"earlier copy").unwrap();
    AccountStore::open(&root.0, None).unwrap();
    assert_eq!(
        fs::read(nested.with_extension("json.migrated")).unwrap(),
        b"earlier copy"
    );
    assert_eq!(
        fs::read(nested.with_extension("json.migrated.1")).unwrap(),
        later
    );
}

#[test]
fn unparsable_nested_profiles_are_reported_once_per_process() {
    let root = Directory::new();
    let nested = root.0.join("system/system/Profiles.json");
    fs::create_dir_all(nested.parent().unwrap()).unwrap();
    fs::write(&nested, b"{ not json").unwrap();
    let ((), logs) = capture_logs(|| {
        for _ in 0..3 {
            AccountStore::open(&root.0, None).unwrap();
        }
    });
    assert_eq!(records_naming(&logs, log::Level::Warn, &nested), 1);
    assert_eq!(fs::read(&nested).unwrap(), b"{ not json");
}

#[cfg(unix)]
#[test]
fn unparsable_profiles_warn_once_through_symlink_alias() {
    let root = Directory::new();
    let nested = root.0.join("system/system/Profiles.json");
    fs::create_dir_all(nested.parent().unwrap()).unwrap();
    fs::write(&nested, b"{ not json").unwrap();
    let alias = root.0.with_extension("alias");
    std::os::unix::fs::symlink(&root.0, &alias).unwrap();
    let ((), logs) = capture_logs(|| {
        AccountStore::open(&alias, None).unwrap();
        AccountStore::open(&root.0, None).unwrap();
    });
    fs::remove_file(&alias).unwrap();
    let warnings: Vec<_> = logs
        .iter()
        .filter(|(level, target, message)| {
            *level == log::Level::Warn
                && target == "Application"
                && message.contains("could not be parsed")
        })
        .collect();
    assert_eq!(
        warnings.len(),
        1,
        "same nested file warned twice: {warnings:?}"
    );
    assert_eq!(
        records_naming(
            &logs,
            log::Level::Warn,
            &alias.join("system/system/Profiles.json")
        ),
        1
    );
    assert_eq!(records_naming(&logs, log::Level::Warn, &nested), 0);
    assert_eq!(fs::read(&nested).unwrap(), b"{ not json");
}

#[test]
fn profile_warning_identity_survives_file_removal_after_read() {
    let root = Directory::new();
    let nested = root.0.join("system/system/Profiles.json");
    fs::create_dir_all(nested.parent().unwrap()).unwrap();
    fs::write(&nested, b"{ not json").unwrap();
    let bytes = fs::read(&nested).unwrap();
    fs::remove_file(&nested).unwrap();
    let ((), logs) = capture_logs(|| {
        for _ in 0..2 {
            AccountStore::migrate_nested_contents(&root.0, &bytes).unwrap();
        }
    });
    assert_eq!(records_naming(&logs, log::Level::Warn, &nested), 1);
    assert!(!root.0.join("system/Profiles.json").exists());
    assert!(!nested.exists());
}

/// Another process moved the nested file after this process read it, whether
/// the destination file was missing, did not load, or loaded. Only the
/// process that moves the file reports the move, and this one keeps no copy.
#[test]
fn profiles_moved_by_another_process_do_not_warn() {
    for current in [None, Some("corrupt"), Some("loads")] {
        let root = Directory::new();
        let system = root.0.join("system");
        if current == Some("loads") {
            write_profiles(&root.0, UserId([0x1111, 0x2222]), "Current");
        }
        write_profiles(&system, UserId([0x3333, 0x4444]), "Earlier");
        if current == Some("corrupt") {
            fs::write(system.join("Profiles.json"), b"{ not json").unwrap();
        }
        let nested = system.join("system/Profiles.json");
        let bytes = fs::read(&nested).unwrap();
        fs::remove_file(&nested).unwrap();
        let (result, logs) =
            capture_logs(|| AccountStore::migrate_nested_contents(&root.0, &bytes));
        result.unwrap();
        assert_eq!(records_naming(&logs, log::Level::Info, &nested), 0);
        assert_eq!(records_naming(&logs, log::Level::Warn, &nested), 0);
        let mut names: Vec<_> = fs::read_dir(&system)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        let expected = if current.is_some() {
            vec!["Profiles.json", "system"]
        } else {
            vec!["system"]
        };
        assert_eq!(names, expected);
        assert_eq!(fs::read_dir(system.join("system")).unwrap().count(), 0);
    }
}

#[test]
fn cloud_backup_resets_on_reinitialization() {
    let mut cloud = session(Arc::new(CloudSaveService::default()));
    let mut host = Host::default();
    let mut uid = [0; 16];
    uid[0] = 1;
    assert_eq!(call(&mut cloud, &mut host, 13, &uid).result, 0xcab3);
    assert_eq!(call(&mut cloud, &mut host, 0, &[]).result, 0);
    assert_eq!(call(&mut cloud, &mut host, 13, &[0; 16]).result, 0xc8b3);
    assert_eq!(call(&mut cloud, &mut host, 13, &uid).data, [2]);
    let mut setting = vec![1, 0, 0, 0, 0, 0, 0, 0];
    setting.extend(uid);
    assert_eq!(call(&mut cloud, &mut host, 14, &setting).result, 0);
    assert_eq!(call(&mut cloud, &mut host, 13, &uid).data, [1]);
    call(&mut cloud, &mut host, 0, &[]);
    assert_eq!(call(&mut cloud, &mut host, 13, &uid).data, [2]);
}
#[test]
fn profile_returns_base_image_size_and_missing_buffer_error() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut account = session(Arc::new(account_service(store, false)));
    let mut host = Host::default();
    assert_eq!(call(&mut account, &mut host, 2, &[]).result, 0x407c);
    let mut uid = [0; 16];
    uid[0] = 1;
    assert_eq!(call(&mut account, &mut host, 5, &uid).result, 0);
    assert_eq!(host.sessions.len(), 1);
    let mut profile = host.sessions.remove(0);
    let base = call(&mut profile, &mut host, 1, &[]);
    assert_eq!(base.data.len(), 56);
    assert_eq!(&base.data[..16], &uid);
    assert_eq!(&base.data[24..30], b"Player");
    assert!(base.data[30..].iter().all(|byte| *byte == 0));
    let image_size = call(&mut profile, &mut host, 10, &[]);
    assert!(u32::from_le_bytes(image_size.data.try_into().unwrap()) > 100);
    let mut unknown = [0; 16];
    unknown[0] = 99;
    assert_eq!(call(&mut account, &mut host, 5, &unknown).result, 0xc87c);
    assert_eq!(call(&mut account, &mut host, 5, &[0; 16]).result, 0x287c);
}
#[test]
fn account_mutations_persist_selection_and_reset_online_state() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::with_clock(&root.0, None, Arc::new(|| 1234)).unwrap());
    let other = UserId([0x1122, 0x3344]);
    store.add_user(other, "Second", vec![7, 8, 9]).unwrap();
    assert!(store.contains(other));
    store.open_user(other).unwrap();
    store.set_online(other, true).unwrap();
    store.set_name(other, "Renamed").unwrap();
    store.set_image(other, vec![3, 2, 1]).unwrap();
    assert!(!store.profile(UserId::DEFAULT).unwrap().lock().unwrap().open);
    assert!(store.profile(other).unwrap().lock().unwrap().online);
    store.close_user(other).unwrap();
    let restored = AccountStore::with_clock(&root.0, None, Arc::new(|| 2345)).unwrap();
    let p = restored.profile(other).unwrap();
    let p = p.lock().unwrap();
    assert_eq!(p.name.as_deref(), Some("Renamed"));
    assert_eq!(p.image.as_deref(), Some([3, 2, 1].as_slice()));
    assert!(p.open);
    assert!(!p.online);
    assert_eq!(p.last_modified_timestamp, 2345);
    let selected = AccountStore::with_clock(&root.0, Some("Player"), Arc::new(|| 3456)).unwrap();
    assert!(
        selected
            .profile(UserId::DEFAULT)
            .unwrap()
            .lock()
            .unwrap()
            .open
    );
}
/// Encodes the real HIPC descriptors used by the HLE families.
#[expect(
    clippy::too_many_arguments,
    reason = "wire fixtures specify each independent HIPC descriptor family at the call site"
)]
pub(crate) fn call_buffers(
    session: &mut ServiceSession,
    host: &mut Host,
    id: u32,
    data: &[u8],
    send: &[(u32, u32)],
    receive: &[(u32, u32)],
    pointers: &[(u32, u16)],
    outputs: &[(u32, u16)],
) -> ServiceReply {
    match buffer_outcome(session, host, id, data, send, receive, pointers, outputs) {
        DispatchOutcome::Reply(r) => r.reply,
        _ => panic!("expected CMIF reply"),
    }
}
#[expect(
    clippy::too_many_arguments,
    reason = "wire fixtures specify each independent HIPC descriptor family at the call site"
)]
pub(super) fn buffer_outcome(
    session: &mut ServiceSession,
    host: &mut Host,
    id: u32,
    data: &[u8],
    send: &[(u32, u32)],
    receive: &[(u32, u32)],
    pointers: &[(u32, u16)],
    outputs: &[(u32, u16)],
) -> DispatchOutcome {
    let buffers = Buffers {
        send,
        receive,
        pointers,
        outputs,
    };
    outcome_with_copy_handles(session, host, id, data, buffers, &[])
}

/// The HIPC buffer descriptors of a request, each as the call site writes them.
#[derive(Default)]
pub(crate) struct Buffers<'a> {
    send: &'a [(u32, u32)],
    receive: &'a [(u32, u32)],
    pointers: &'a [(u32, u16)],
    outputs: &'a [(u32, u16)],
}

/// Dispatches CMIF request `id` with `data`, `buffers` and the copy handles `copy`.
pub(crate) fn outcome_with_copy_handles(
    session: &mut ServiceSession,
    host: &mut Host,
    id: u32,
    data: &[u8],
    buffers: Buffers<'_>,
    copy: &[u32],
) -> DispatchOutcome {
    let Buffers {
        send,
        receive,
        pointers,
        outputs,
    } = buffers;
    let base = if session.profile == ServiceProfile::Horizon {
        host.prepare_sdk_memory(session)
    } else {
        0
    };
    let handles = if copy.is_empty() {
        0
    } else {
        4 + copy.len() * 4
    };
    let start = 8 + handles + pointers.len() * 8 + (send.len() + receive.len()) * 12;
    let sfci = start.next_multiple_of(16);
    let sizes = (outputs.len() * 2).next_multiple_of(4);
    let raw_len = (sfci - start + 16 + data.len() + 16 + sizes).next_multiple_of(4);
    let end = start + raw_len;
    let mut bytes = vec![0; end + outputs.len() * 8];
    bytes[..4].copy_from_slice(
        &(4u32
            | ((pointers.len() as u32) << 16)
            | ((send.len() as u32) << 20)
            | ((receive.len() as u32) << 24))
            .to_le_bytes(),
    );
    let mode = if outputs.is_empty() {
        0
    } else {
        outputs.len() as u32 + 2
    };
    let handle_descriptor = if copy.is_empty() { 0 } else { 1 << 31 };
    bytes[4..8]
        .copy_from_slice(&((raw_len as u32 / 4) | (mode << 10) | handle_descriptor).to_le_bytes());
    let mut cursor = 8;
    if !copy.is_empty() {
        bytes[cursor..cursor + 4].copy_from_slice(&((copy.len() as u32) << 1).to_le_bytes());
        cursor += 4;
        for &handle in copy {
            bytes[cursor..cursor + 4].copy_from_slice(&handle.to_le_bytes());
            cursor += 4;
        }
    }
    for &(address, size) in pointers {
        let address = base + u64::from(address);
        let high = ((address >> 20) & 0xf000) | ((address >> 30) & 0x1c0);
        bytes[cursor..cursor + 4]
            .copy_from_slice(&((u32::from(size) << 16) | high as u32).to_le_bytes());
        bytes[cursor + 4..cursor + 8].copy_from_slice(&(address as u32).to_le_bytes());
        cursor += 8;
    }
    for &(address, size) in send.iter().chain(receive) {
        let address = base + u64::from(address);
        bytes[cursor..cursor + 4].copy_from_slice(&size.to_le_bytes());
        bytes[cursor + 4..cursor + 8].copy_from_slice(&(address as u32).to_le_bytes());
        let high = ((address >> 4) & 0xf0000000) | ((address >> 34) & 0x1c);
        bytes[cursor + 8..cursor + 12].copy_from_slice(&(high as u32).to_le_bytes());
        cursor += 12;
    }
    bytes[sfci..sfci + 4].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[sfci + 8..sfci + 12].copy_from_slice(&id.to_le_bytes());
    bytes[sfci + 16..sfci + 16 + data.len()].copy_from_slice(data);
    for (i, &(address, size)) in outputs.iter().enumerate() {
        bytes[end - sizes + i * 2..end - sizes + i * 2 + 2].copy_from_slice(&size.to_le_bytes());
        bytes[end + i * 8..end + i * 8 + 8].copy_from_slice(
            &((base + u64::from(address)) | (u64::from(size) << 48)).to_le_bytes(),
        );
    }
    let message = Message::decode(&bytes).unwrap();
    let outcome = session.dispatch(&message, CmifAlignment::MessageStart, host);
    host.observe_sdk_memory();
    outcome
}

#[test]
fn account_lists_zero_unused_ids_and_check_image_capacity() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut account = session(Arc::new(account_service(store, false)));
    let mut host = Host {
        memory: vec![0xcc; 0x4000],
        ..Host::default()
    };
    assert_eq!(
        call_buffers(
            &mut account,
            &mut host,
            2,
            &[],
            &[],
            &[],
            &[],
            &[(0x200, 40)]
        )
        .result,
        0
    );
    assert_eq!(
        &host.memory[0x1000..0x1010],
        &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert!(host.memory[0x1010..0x1028].iter().all(|b| *b == 0));
    let mut uid = [0; 16];
    uid[0] = 1;
    call(&mut account, &mut host, 5, &uid);
    let mut profile = host.sessions.remove(0);
    assert_eq!(
        call_buffers(
            &mut profile,
            &mut host,
            11,
            &[],
            &[],
            &[(0x200, 1)],
            &[],
            &[]
        )
        .result,
        0x3e7c
    );
    assert_eq!(host.memory[0x200], 0xcc);
}
#[test]
fn ngct_oversized_text_preserves_passthrough_output() {
    let mut ngct = session(Arc::new(NgctService));
    let mut host = Host {
        memory: vec![0xcc; 0x4000],
        ..Host::default()
    };
    host.memory[0x200..0x204].copy_from_slice(b"text");
    assert_eq!(
        call_buffers(&mut ngct, &mut host, 0, &[], &[], &[], &[(0x200, 4)], &[]).data,
        [0]
    );
    assert_eq!(
        call_buffers(
            &mut ngct,
            &mut host,
            0,
            &[],
            &[],
            &[],
            &[(0x200, 1025)],
            &[]
        )
        .data,
        [1]
    );
    call_buffers(
        &mut ngct,
        &mut host,
        1,
        &[],
        &[],
        &[],
        &[(0x200, 4)],
        &[(0x300, 16)],
    );
    assert_eq!(&host.memory[0x1000..0x1004], b"text");
    assert_eq!(host.memory[0x1004], 0xcc);
    host.memory[0x1000] = 0x55;
    call_buffers(
        &mut ngct,
        &mut host,
        1,
        &[],
        &[],
        &[],
        &[(0x200, 1025)],
        &[(0x300, 16)],
    );
    assert_eq!(host.memory[0x1000], 0x55);
}

#[test]
fn profile_reply_descriptor_check_precedes_guest_write() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut account = session(Arc::new(account_service(store, false)));
    let mut host = Host {
        memory: vec![0xcc; 0x4000],
        ..Host::default()
    };
    call(&mut account, &mut host, 5, &UserId::DEFAULT.to_bytes());
    let mut profile = host.sessions.remove(0);
    let outcome = buffer_outcome(
        &mut profile,
        &mut host,
        0,
        &[],
        &[],
        &[(0x200, 256)],
        &[],
        &[(0x300, 256)],
    );
    assert!(matches!(
        outcome,
        DispatchOutcome::Fault(ServiceFault::MissingReplyPointer(0))
    ));
    assert!(host.memory.iter().all(|b| *b == 0xcc));
    let reply = call_buffers(
        &mut profile,
        &mut host,
        0,
        &[],
        &[],
        &[],
        &[],
        &[(0x300, 256)],
    );
    assert_eq!(reply.data.len(), 56);
    assert_eq!(host.memory[0x1004], 1);
    assert!(host.memory[0x1080..0x1100].iter().all(|b| *b == 0xcc));
}
#[test]
fn profile_name_truncates_utf8_and_reserves_nul() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    store.set_name(UserId::DEFAULT, &"é".repeat(20)).unwrap();
    let mut account = session(Arc::new(account_service(store, false)));
    let mut host = Host::default();
    call(&mut account, &mut host, 5, &UserId::DEFAULT.to_bytes());
    let mut profile = host.sessions.remove(0);
    let reply = call(&mut profile, &mut host, 1, &[]);
    assert_eq!(&reply.data[24..55], &"é".repeat(20).as_bytes()[..31]);
    assert_eq!(reply.data[55], 0);
}
#[test]
fn persisted_account_id_has_uuid_v4_bits() {
    let root = Directory::new();
    let store = AccountStore::open(&root.0, None).unwrap();
    for _ in 0..8 {
        store
            .add_user(UserId::default(), "Random", Vec::new())
            .unwrap();
    }
    let saved: serde_json::Value =
        serde_json::from_slice(&fs::read(root.0.join("system/Profiles.json")).unwrap()).unwrap();
    for p in saved["profiles"].as_array().unwrap() {
        let id = p["user_id"].as_str().unwrap();
        if id != UserId::DEFAULT.to_string() {
            assert_eq!(id.as_bytes()[12], b'4');
            assert!(matches!(id.as_bytes()[16], b'8' | b'9' | b'a' | b'b'));
        }
    }
}
#[test]
fn account_manager_validates_id_and_snapshots_open_users() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let other = UserId([0x1122, 0x3344]);
    store.add_user(other, "Second", vec![1]).unwrap();
    let mut account = session(Arc::new(account_service(store.clone(), false)));
    let mut host = Host {
        memory: vec![0xcc; 0x4000],
        ..Host::default()
    };
    assert_eq!(call(&mut account, &mut host, 101, &[0; 16]).result, 0x287c);
    assert_eq!(
        call(&mut account, &mut host, 101, &other.to_bytes()).result,
        0
    );
    let mut manager = host.sessions.remove(0);
    assert_eq!(
        call(&mut manager, &mut host, 1, &[]).data,
        0xcafei64.to_le_bytes()
    );
    assert_eq!(call(&mut manager, &mut host, 160, &[]).result, 0);
    store.open_user(other).unwrap();
    call_buffers(
        &mut account,
        &mut host,
        131,
        &[],
        &[],
        &[],
        &[],
        &[(0x300, 32)],
    );
    assert_eq!(&host.memory[0x1000..0x1010], &UserId::DEFAULT.to_bytes());
    assert!(host.memory[0x1010..0x1020].iter().all(|b| *b == 0));
    assert_eq!(call(&mut account, &mut host, 110, &[0; 16]).result, 0x287c);
    assert_eq!(
        call(&mut account, &mut host, 110, &other.to_bytes()).result,
        0x407c
    );
    assert_eq!(
        call_buffers(
            &mut account,
            &mut host,
            110,
            &other.to_bytes(),
            &[(0x200, 1)],
            &[],
            &[],
            &[]
        )
        .result,
        0x3e7c
    );
}
#[test]
fn admin_profile_editor_reads_buffers_without_mutation() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut account = session(Arc::new(account_service(store.clone(), true)));
    let mut host = Host {
        memory: vec![0xcc; 0x4000],
        ..Host::default()
    };
    assert_eq!(call(&mut account, &mut host, 205, &[0; 16]).result, 0xc87c);
    assert_eq!(
        call(&mut account, &mut host, 205, &UserId::DEFAULT.to_bytes()).result,
        0
    );
    let mut editor = host.sessions.remove(0);
    assert_eq!(
        call_buffers(
            &mut editor,
            &mut host,
            101,
            &[],
            &[(0x400, 8)],
            &[],
            &[(0x300, 128)],
            &[]
        )
        .result,
        0
    );
    assert_eq!(
        store
            .profile(UserId::DEFAULT)
            .unwrap()
            .lock()
            .unwrap()
            .name
            .as_deref(),
        Some("Player")
    );
}
#[test]
fn legacy_profiles_accept_relaxed_json_and_recover_entries() {
    let root = Directory::new();
    let store = AccountStore::open(&root.0, None).unwrap();
    let other = UserId([0x1122, 0x3344]);
    store.add_user(other, "Second", vec![1]).unwrap();
    store.open_user(other).unwrap();
    let path = root.0.join("system/Profiles.json");
    let json = fs::read_to_string(&path).unwrap();
    fs::write(
        &path,
        format!("\u{feff}/*legacy*/{}", json.replacen("\n}", ",\n}", 1)),
    )
    .unwrap();
    let restored = AccountStore::open(&root.0, None).unwrap();
    assert!(restored.contains(other));
    assert!(restored.profile(other).unwrap().lock().unwrap().open);
    let mut saved: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    saved["profiles"].as_array_mut().unwrap().push(
        serde_json::json!({"user_id":"bad","name":"Broken","image":"","last_modified_timestamp":1}),
    );
    fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
    let recovered = AccountStore::open(&root.0, None).unwrap();
    assert!(recovered.contains(other));
    assert!(
        recovered
            .profile(UserId::DEFAULT)
            .unwrap()
            .lock()
            .unwrap()
            .open
    );
    assert!(!recovered.profile(other).unwrap().lock().unwrap().open);
}
#[test]
fn token_cache_signs_rs256_and_reuses_session_token() {
    use base64ct::{Base64UrlUnpadded, Encoding};
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut account = session(Arc::new(account_service(store, false)));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    call(&mut account, &mut host, 101, &UserId::DEFAULT.to_bytes());
    let mut manager = host.sessions.remove(0);
    let reply = call_buffers(
        &mut manager,
        &mut host,
        3,
        &[],
        &[],
        &[(0x200, 1)],
        &[],
        &[],
    );
    assert_eq!(reply.result, 0);
    let length = u32::from_le_bytes(reply.data.try_into().unwrap()) as usize;
    assert!(length > 256);
    let token = host.memory[0x200..0x200 + length].to_vec();
    let parts = std::str::from_utf8(&token)
        .unwrap()
        .split('.')
        .collect::<Vec<_>>();
    assert_eq!(parts.len(), 3);
    let header: serde_json::Value =
        serde_json::from_slice(&Base64UrlUnpadded::decode_vec(parts[0]).unwrap()).unwrap();
    let payload: serde_json::Value =
        serde_json::from_slice(&Base64UrlUnpadded::decode_vec(parts[1]).unwrap()).unwrap();
    assert_eq!(header["alg"], "RS256");
    assert_eq!(header["typ"], "id_token");
    assert_eq!(header["kid"], "System.Security.Cryptography.RSAParameters");
    assert_eq!(payload["aud"], "ed9e2f05d286f7b8");
    assert_eq!(payload["sn"], "XAW10000000000");
    assert!(
        (10800..=10801)
            .contains(&(payload["exp"].as_i64().unwrap() - payload["iat"].as_i64().unwrap()))
    );
    for field in ["sub", "di", "bs:did"] {
        let id = payload[field].as_str().unwrap();
        assert_eq!(id.len(), 32);
        assert!(
            id.bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        );
    }
    assert_eq!(Base64UrlUnpadded::decode_vec(parts[2]).unwrap().len(), 256);
    let cached = call_buffers(
        &mut manager,
        &mut host,
        4,
        &[],
        &[],
        &[(0x2000, 1)],
        &[],
        &[],
    );
    assert_eq!(cached.data, (length as u32).to_le_bytes());
    assert_eq!(&host.memory[0x2000..0x2000 + length], token);
}
#[test]
fn account_async_task_completes_with_subscribed_license() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut account = session(Arc::new(account_service(store, false)));
    let (_registry, server, mut thread) = receiving_server();
    let _callback = thread.enter_callback();
    let mut host = Host {
        receiving: Some(server),
        ..Host::default()
    };
    call(&mut account, &mut host, 101, &UserId::DEFAULT.to_bytes());
    let mut manager = host.sessions.remove(0);
    for command in [2, 170] {
        assert_eq!(call(&mut manager, &mut host, command, &[]).result, 0);
        let mut async_context = host.sessions.remove(0);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while call(&mut async_context, &mut host, 2, &[]).data != [1] {
            assert!(
                std::time::Instant::now() < deadline,
                "stub async task did not complete"
            );
            std::thread::yield_now();
        }
        assert_eq!(call(&mut async_context, &mut host, 1, &[]).result, 0);
        assert_eq!(call(&mut async_context, &mut host, 3, &[]).result, 0);
        if command == 170 {
            assert_eq!(
                call(&mut async_context, &mut host, 100, &[]).data,
                1u32.to_le_bytes()
            );
        }
    }
    thread.finish().unwrap();
}

#[test]
fn account_list_leaves_trailing_partial_entry_untouched() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut account = session(Arc::new(account_service(store, false)));
    let mut host = Host {
        memory: vec![0xcc; 0x1044],
        ..Host::default()
    };
    call_buffers(
        &mut account,
        &mut host,
        2,
        &[],
        &[],
        &[],
        &[],
        &[(0x300, 19)],
    );
    assert_eq!(&host.memory[0x1000..0x1010], &UserId::DEFAULT.to_bytes());
    assert_eq!(&host.memory[0x1010..0x1013], &[0xcc; 3]);
}
#[test]
fn profile_fill_preserves_prefix_before_host_fault() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut account = session(Arc::new(account_service(store, false)));
    let mut host = Host {
        memory: vec![0xcc; 0x1044],
        ..Host::default()
    };
    call(&mut account, &mut host, 5, &UserId::DEFAULT.to_bytes());
    let mut profile = host.sessions.remove(0);
    host.memory.fill(0xcc);
    assert!(matches!(
        buffer_outcome(
            &mut profile,
            &mut host,
            0,
            &[],
            &[],
            &[],
            &[],
            &[(0x300, 128)]
        ),
        DispatchOutcome::Fault(ServiceFault::Host(99))
    ));
    assert!(host.memory[0x1000..0x1040].iter().all(|b| *b == 0));
    assert_eq!(&host.memory[0x1040..], &[0xcc; 4]);
}
#[test]
fn profile_import_validates_images_and_enums_first() {
    let root = Directory::new();
    let store = AccountStore::open(&root.0, None).unwrap();
    let other = UserId([0x1122, 0x3344]);
    store.add_user(other, "Second", vec![1]).unwrap();
    let path = root.0.join("system/Profiles.json");
    let original: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let mut saved = original.clone();
    saved["profiles"].as_array_mut().unwrap().push(serde_json::json!({"user_id":UserId([0x55,0x66]).to_string(),"name":"Bad image","image":"!!bad","last_modified_timestamp":1}));
    fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
    assert!(!AccountStore::open(&root.0, None).unwrap().contains(other));
    let mut saved = original.clone();
    saved["profiles"][1]["account_state"] = serde_json::json!(1);
    fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
    assert!(AccountStore::open(&root.0, None).unwrap().contains(other));
    let mut saved = original;
    saved["profiles"][1]["online_play_state"] = serde_json::json!("NotAState");
    fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
    assert!(!AccountStore::open(&root.0, None).unwrap().contains(other));
}
#[test]
fn profile_keys_keep_case_until_restart_and_default_nulls() {
    let root = Directory::new();
    let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let other = UserId([0xab, 0xcd]);
    store.add_user(other, "Second", vec![1]).unwrap();
    let path = root.0.join("system/Profiles.json");
    let mut saved: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    saved["profiles"][1]["user_id"] = serde_json::json!(other.to_string().to_uppercase());
    fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
    let upper = AccountStore::open(&root.0, None).unwrap();
    assert!(!upper.contains(other));
    upper
        .set_name(other, "Updated through profile enumeration")
        .unwrap();
    let restored = Arc::new(AccountStore::open(&root.0, None).unwrap());
    assert!(restored.contains(other));
    let mut saved: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let p = saved["profiles"][1].as_object_mut().unwrap();
    for key in [
        "name",
        "image",
        "last_modified_timestamp",
        "account_state",
        "online_play_state",
    ] {
        p.remove(key);
    }
    fs::write(&path, serde_json::to_vec(&saved).unwrap()).unwrap();
    let defaults = Arc::new(AccountStore::open(&root.0, None).unwrap());
    assert!(defaults.contains(other));
    let mut account = session(Arc::new(account_service(defaults, false)));
    let mut host = Host::default();
    call(&mut account, &mut host, 5, &other.to_bytes());
    let mut profile = host.sessions.remove(0);
    assert_eq!(&call(&mut profile, &mut host, 1, &[]).data[24..], &[0; 32]);
    assert!(matches!(
        call_outcome(&mut profile, &mut host, 10, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}
#[test]
fn parental_initialization_checks_metadata_unless_permitted() {
    let mut service = session(Arc::new(ParentalService::new(programs(), 0x303, 7)));
    let mut host = Host::default();
    assert!(matches!(
        call_outcome(&mut service, &mut host, 1, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let mut skip = session(Arc::new(ParentalService::new(programs(), 0x8040, 7)));
    assert_eq!(call(&mut skip, &mut host, 1, &[]).result, 0);
}

#[test]
fn profile_delete_removes_matching_saves_and_persists_selection() {
    use jinnxd_filesystem::{EmulatedStorage, ExtraData, SaveAttribute, SaveRepository};
    let root = Directory::new();
    let accounts = AccountStore::open(&root.0, None).unwrap();
    let user = UserId([0x1122, 0x3344]);
    accounts.add_user(user, "Delete", vec![1]).unwrap();
    accounts.open_user(user).unwrap();
    let saves = SaveRepository::new(Arc::new(EmulatedStorage::new(&root.0).unwrap()));
    let a = saves
        .create(
            1,
            SaveAttribute::new(0x10, user.0, 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    let b = saves
        .create(
            1,
            SaveAttribute::new(0x20, user.0, 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    let keep = saves
        .create(
            1,
            SaveAttribute::new(0x10, UserId::DEFAULT.0, 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    let system = saves
        .create(
            0,
            SaveAttribute::new(0x30, user.0, 0x8000000000000020, 0, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    accounts.delete_user(user, &saves).unwrap();
    assert_eq!(
        saves
            .list(1)
            .unwrap()
            .iter()
            .map(|x| x.1.save_id())
            .collect::<Vec<_>>(),
        [keep]
    );
    assert!(
        saves
            .list(0)
            .unwrap()
            .iter()
            .any(|x| x.1.save_id() == system)
    );
    assert!(
        !saves
            .list(1)
            .unwrap()
            .iter()
            .any(|x| [a, b].contains(&x.1.save_id()))
    );
    assert!(!accounts.contains(user));
    let restarted = AccountStore::open(&root.0, None).unwrap();
    assert!(!restarted.contains(user));
    assert!(
        restarted
            .profile(UserId::DEFAULT)
            .unwrap()
            .lock()
            .unwrap()
            .open
    );
}
pub(crate) fn call_pid_outcome(
    session: &mut ServiceSession,
    host: &mut Host,
    id: u32,
    pid: u64,
    data: &[u8],
) -> DispatchOutcome {
    let mut bytes = vec![0; 20 + (36 + data.len()).next_multiple_of(4)];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    let words = (bytes.len() - 20) as u32 / 4;
    bytes[4..8].copy_from_slice(&(words | 0x80000000).to_le_bytes());
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    bytes[12..20].copy_from_slice(&pid.to_le_bytes());
    bytes[32..36].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[40..44].copy_from_slice(&id.to_le_bytes());
    bytes[48..48 + data.len()].copy_from_slice(data);
    let message = Message::decode(&bytes).unwrap();
    session.dispatch(&message, CmifAlignment::MessageStart, host)
}
#[test]
fn parental_factory_uses_pid_and_ignores_initialize_placeholder() {
    let mut factory = session(Arc::new(ParentalFactory::new(programs(), 0x40)));
    let mut host = Host::default();
    let DispatchOutcome::Reply(reply) = call_pid_outcome(&mut factory, &mut host, 0, 0, &[]) else {
        panic!("factory expected reply");
    };
    assert_eq!(reply.reply.result, 0);
    assert_eq!(host.sessions.len(), 1);
    let mut child = host.sessions.remove(0);
    assert_eq!(call(&mut child, &mut host, 1, &[]).result, 0x10a8e);
    let mut no_metadata = session(Arc::new(ParentalFactory::new(programs(), 1)));
    assert!(matches!(
        call_pid_outcome(&mut no_metadata, &mut host, 0, 15, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert!(matches!(
        call_pid_outcome(&mut no_metadata, &mut host, 1, 15, &[]),
        DispatchOutcome::Reply(_)
    ));
}

pub(crate) fn launch_content(
    program_id: u64,
    control: [u8; 0x4000],
) -> Arc<jinnxd_catalog::LaunchContent> {
    Arc::new(jinnxd_catalog::LaunchContent {
        source: PathBuf::new(),
        application_id: program_id,
        program_id,
        program_index: 0,
        metadata: jinnxd_catalog::ProgramMetadata::default(),
        control: jinnxd_content::nacp::Nacp::parse(&control).unwrap(),
        modules: Vec::new(),
        exefs: None,
        romfs: None,
        content_metadata: None,
        homebrew: false,
        program_name: String::new(),
        display_version: String::new(),
        add_on_content: Default::default(),
    })
}
#[test]
fn application_account_uses_pid_and_loaded_nacp() {
    let root = Directory::new();
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let programs = programs();
    let mut nacp = [0; 0x4000];
    nacp[0x3026] = 1;
    programs.register(21, launch_content(0x0100000000001010, nacp), false);
    let mut account = session(Arc::new(AccountService::new(
        accounts,
        AccountAccess::Application,
        programs,
        false,
    )));
    let mut host = Host::default();
    for command in [100, 140, 160] {
        let DispatchOutcome::Reply(reply) =
            call_pid_outcome(&mut account, &mut host, command, 21, &[])
        else {
            panic!("initialize expected reply");
        };
        assert_eq!(reply.reply.result, 0);
    }
    let DispatchOutcome::Reply(reply) = call_pid_outcome(&mut account, &mut host, 150, 21, &[])
    else {
        panic!("lock expected reply");
    };
    assert_eq!(reply.reply.data, [1]);
    assert!(matches!(
        call_pid_outcome(&mut account, &mut host, 150, 22, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}

fn sdk_session(object: ServiceObject) -> ServiceSession {
    ServiceSession::new(
        object,
        ServiceProfile::Horizon,
        BufferRange {
            address: 0x1000,
            size: 0x1000,
        },
        DomainPool::new(24, 32),
    )
}
#[test]
fn arp_registrar_retains_orphan_when_slot_reuses() {
    use super::arp::{ArpRegistry, ReaderService, WriterService};
    let registry = Arc::new(ArpRegistry::new());
    let mut writer = sdk_session(Arc::new(WriterService::new(registry.clone())));
    let mut reader = sdk_session(Arc::new(ReaderService::new(registry)));
    let mut host = Host::default();
    assert_eq!(call(&mut writer, &mut host, 0, &[]).result, 0);
    let mut orphan = host.sessions.remove(0);
    assert_eq!(
        call(&mut writer, &mut host, 1, &0u64.to_le_bytes()).result,
        0
    );
    assert_eq!(call(&mut writer, &mut host, 0, &[]).result, 0);
    let mut current = host.sessions.remove(0);
    assert_eq!(call(&mut orphan, &mut host, 1, &[9; 16]).result, 0);
    let missing = call(&mut reader, &mut host, 0, &0u64.to_le_bytes());
    assert_eq!(missing.result, 0xcc9d);
    assert!(missing.data.is_empty());
    assert_eq!(call(&mut current, &mut host, 1, &[7; 16]).result, 0);
    assert_eq!(call(&mut orphan, &mut host, 1, &[8; 16]).result, 0x549d);
    assert_eq!(
        call(&mut reader, &mut host, 0, &0u64.to_le_bytes()).data,
        [7; 16]
    );
    assert!(matches!(
        call_outcome(&mut reader, &mut host, 0, &2u64.to_le_bytes()),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}
#[test]
fn arp_updater_uses_live_slot_and_keeps_pid_on_delete() {
    use super::arp::{ArpRegistry, ReaderService, WriterService};
    let registry = Arc::new(ArpRegistry::new());
    let mut writer = sdk_session(Arc::new(WriterService::new(registry.clone())));
    let mut reader = sdk_session(Arc::new(ReaderService::new(registry)));
    let mut host = Host::default();
    call(&mut writer, &mut host, 2, &0u64.to_le_bytes());
    let mut updater = host.sessions.remove(0);
    let mut args = 77u64.to_le_bytes().to_vec();
    args.extend([3; 16]);
    assert!(matches!(
        call_outcome(&mut updater, &mut host, 1, &args),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    call(&mut writer, &mut host, 0, &[]);
    let mut registrar = host.sessions.remove(0);
    assert!(matches!(
        call_outcome(&mut registrar, &mut host, 0, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(call(&mut updater, &mut host, 1, &args).result, 0);
    assert_eq!(
        call(&mut reader, &mut host, 3, &77u64.to_le_bytes()).data,
        0u64.to_le_bytes()
    );
    assert_eq!(
        call(&mut reader, &mut host, 2, &0u64.to_le_bytes()).data,
        [3; 16]
    );
    assert_eq!(call(&mut updater, &mut host, 2, &[]).result, 0);
    assert_eq!(
        call(&mut reader, &mut host, 2, &0u64.to_le_bytes()).data,
        [0; 16]
    );
    assert_eq!(
        call(&mut reader, &mut host, 3, &77u64.to_le_bytes()).result,
        0
    );
}

#[test]
fn profile_enums_accept_strings_numbers_and_last_valid_value() {
    let root = Directory::new();
    let path = root.0.join("system/Profiles.json");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let id = UserId([0x1122, 0x3344]);
    for state in [
        " 1 ",
        " +42 ",
        "-1",
        "Open, Closed",
        "  open , CLOSED  ",
        "Closed,",
    ] {
        let file = format!(
            r#"{{"profiles":[{{"user_id":"{id}","name":"First","name":"Last","account_state":{},"online_play_state":"Closed"}}]}}"#,
            serde_json::to_string(state).unwrap()
        );
        fs::write(&path, file).unwrap();
        let store = AccountStore::open(&root.0, None).unwrap();
        assert!(store.contains(id), "accepted enum form {state:?}");
        assert_eq!(
            store.profile(id).unwrap().lock().unwrap().name.as_deref(),
            Some("Last")
        );
    }
    fs::write(
        &path,
        format!(
            r#"{{"profiles":[],"profiles":[{{"user_id":"{id}","image":"AQ==","image":"Ag=="}}]}}"#
        ),
    )
    .unwrap();
    let store = AccountStore::open(&root.0, None).unwrap();
    assert_eq!(
        store.profile(id).unwrap().lock().unwrap().image.as_deref(),
        Some([2].as_slice())
    );
    for invalid in [
        r#""image":"!!bad","image":"AQ==""#,
        r#""account_state":"Bad","account_state":"Open""#,
        r#""name":7,"name":"Good""#,
    ] {
        fs::write(
            &path,
            format!(r#"{{"profiles":[{{"user_id":"{id}",{invalid}}}]}}"#),
        )
        .unwrap();
        assert!(!AccountStore::open(&root.0, None).unwrap().contains(id));
    }
}

#[test]
fn arp_notifier_owns_startup_event_until_registry_shutdown() {
    use super::arp::{ArpRegistry, ReaderService, WriterService};
    use jinnxd_kernel::{
        HostedThread, PreparationOptions, ProcessMemoryInput, SvcCall,
        service_host::{HostedOptions, HostedServer, ServiceStorage},
    };
    let mut processes = crate::tests::registry(0x1000000).unwrap();
    let process = processes
        .create_hosted(
            ProcessMemoryInput::hosted_service(b"arp", PreparationOptions::default()).unwrap(),
        )
        .unwrap();
    process.start_hosted().unwrap();
    let tid = process.main_thread_id();
    let mut thread = HostedThread::attach(process.clone(), tid).unwrap();
    let _callback = thread.enter_callback();
    let server = HostedServer::new(
        &process,
        tid,
        HostedOptions {
            storage: ServiceStorage::Hle { sm_server: false },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        },
    )
    .unwrap();
    let pair = thread.call(SvcCall::CreateEvent {}).unwrap();
    assert_eq!(pair.result, 0);
    let writable = pair.outputs[0] as u32;
    let readable = pair.outputs[1] as u32;
    let registry = Arc::new(ArpRegistry::new());
    registry
        .initialize_event(&server, writable, readable)
        .unwrap();
    let event = server.readable_event_from_handle(readable).unwrap();
    assert!(!event.is_signaled());
    let mut reader = sdk_session(Arc::new(ReaderService::new(registry.clone())));
    let mut writer = sdk_session(Arc::new(WriterService::new(registry.clone())));
    let mut host = Host::default();
    call(&mut reader, &mut host, 4, &[]);
    let mut notifier = host.sessions.remove(0);
    assert_eq!(
        call(&mut notifier, &mut host, 0, &[]).copy_handles,
        [readable]
    );
    assert_eq!(
        call(&mut notifier, &mut host, 0, &[]).copy_handles,
        [readable]
    );
    call(&mut writer, &mut host, 1, &0u64.to_le_bytes());
    assert!(event.is_signaled());
    event.clear();
    call(&mut writer, &mut host, 1, &0u64.to_le_bytes());
    assert!(event.is_signaled());
    registry.shutdown();
    registry.shutdown();
    assert!(server.readable_event_from_handle(readable).is_none());
    assert!(server.writable_event_from_handle(writable).is_none());
    thread.finish().unwrap();
}
#[test]
fn arp_fixed_buffers_keep_partial_output_and_preparation_order() {
    use super::arp::{ArpRegistry, ReaderService, WriterService};
    let registry = Arc::new(ArpRegistry::new());
    let mut reader = sdk_session(Arc::new(ReaderService::new(registry.clone())));
    let mut writer = sdk_session(Arc::new(WriterService::new(registry)));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    assert_eq!(
        call_buffers(
            &mut reader,
            &mut host,
            1,
            &0u64.to_le_bytes(),
            &[],
            &[(0x4000, 0x4000)],
            &[],
            &[]
        )
        .result,
        0xcc9d
    );
    assert!(host.memory[0x4000..0x8000].iter().all(|b| *b == 0));
    call(&mut writer, &mut host, 0, &[]);
    let mut registrar = host.sessions.remove(0);
    host.memory[0x4000..0x8000].fill(7);
    assert_eq!(
        call_buffers(
            &mut registrar,
            &mut host,
            2,
            &[],
            &[(0x4000, 0x4000)],
            &[],
            &[],
            &[]
        )
        .result,
        0
    );
    host.memory[0x4000..0x8000].fill(0xcc);
    assert_eq!(
        call_buffers(
            &mut reader,
            &mut host,
            1,
            &0u64.to_le_bytes(),
            &[],
            &[(0x4000, 0x4000)],
            &[],
            &[]
        )
        .result,
        0
    );
    assert!(host.memory[0x4000..0x8000].iter().all(|b| *b == 7));
    call(&mut writer, &mut host, 0, &[]);
    host.sessions.clear();
    assert!(matches!(
        buffer_outcome(
            &mut reader,
            &mut host,
            5,
            &[],
            &[],
            &[(0x8000, 8)],
            &[],
            &[]
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(&host.memory[0x8000..0x8008], &0u64.to_le_bytes());
    assert_eq!(&host.memory[0x8008..0x8010], &[0xcc; 8]);
}

#[test]
fn ns_control_data_uses_loaded_nacp_without_capacity_checks() {
    use super::ns::{ApplicationManagerService, NsGetterService};
    let programs = programs();
    let mut nacp = [0; 0x4000];
    nacp[0x10] = 5;
    nacp[0x3fff] = 9;
    programs.register(31, launch_content(0x1234, nacp), false);
    let mut direct = session(Arc::new(ApplicationManagerService::new(programs.clone())));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    // Getters have no pid placeholder in their inline arguments, but the real sender descriptor selects metadata.
    let range = BufferRange {
        address: 0x4000,
        size: 1,
    };
    let data = [0; 16];
    let bytes = pid_buffer_request(400, 31, &data, range);
    let message = Message::decode(&bytes).unwrap();
    let DispatchOutcome::Reply(reply) =
        direct.dispatch(&message, CmifAlignment::MessageStart, &mut host)
    else {
        panic!("NS expected reply");
    };
    assert_eq!(reply.reply.result, 0);
    assert_eq!(&host.memory[0x4000..0x8000], &nacp);
    assert_eq!(host.memory[0x8000], 0xcc);
    let mut getter = session(Arc::new(NsGetterService::new(programs)));
    for (command, child_command) in [(7989, 0), (7996, 400)] {
        assert_eq!(call(&mut getter, &mut host, command, &[]).result, 0);
        let mut child = host.sessions.remove(0);
        let bytes = pid_buffer_request(child_command, 31, &data, range);
        let message = Message::decode(&bytes).unwrap();
        assert!(matches!(
            child.dispatch(&message, CmifAlignment::MessageStart, &mut host),
            DispatchOutcome::Reply(_)
        ));
    }
}
fn pid_buffer_request(id: u32, pid: u64, data: &[u8], range: BufferRange) -> Vec<u8> {
    let start = 32usize;
    let cmif = start;
    let end = (cmif + 16 + data.len() + 16).next_multiple_of(4);
    let mut bytes = vec![0; end];
    bytes[..4].copy_from_slice(&(4u32 | 1 << 24).to_le_bytes());
    bytes[4..8].copy_from_slice(&(((end - start) as u32 / 4) | 0x80000000).to_le_bytes());
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    bytes[12..20].copy_from_slice(&pid.to_le_bytes());
    bytes[20..24].copy_from_slice(&(range.size as u32).to_le_bytes());
    bytes[24..28].copy_from_slice(&(range.address as u32).to_le_bytes());
    bytes[cmif..cmif + 4].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[cmif + 8..cmif + 12].copy_from_slice(&id.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
    bytes
}

fn pid_alias_request(
    id: u32,
    pid: u64,
    data: &[u8],
    send: &[BufferRange],
    receive: &[BufferRange],
) -> Vec<u8> {
    let start = 20 + 12 * (send.len() + receive.len());
    let cmif = start.next_multiple_of(16);
    let end = (cmif + 16 + data.len() + 16).next_multiple_of(4);
    let mut bytes = vec![0; end];
    bytes[..4].copy_from_slice(
        &(4u32 | ((send.len() as u32) << 20) | ((receive.len() as u32) << 24)).to_le_bytes(),
    );
    bytes[4..8].copy_from_slice(&(((end - start) as u32 / 4) | 0x80000000).to_le_bytes());
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    bytes[12..20].copy_from_slice(&pid.to_le_bytes());
    for (index, range) in send.iter().chain(receive).enumerate() {
        let offset = 20 + index * 12;
        bytes[offset..offset + 4].copy_from_slice(&(range.size as u32).to_le_bytes());
        bytes[offset + 4..offset + 8].copy_from_slice(&(range.address as u32).to_le_bytes());
    }
    bytes[cmif..cmif + 4].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[cmif + 8..cmif + 12].copy_from_slice(&id.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
    bytes
}
fn dispatch_bytes(service: &mut ServiceSession, host: &mut Host, bytes: &[u8]) -> ServiceReply {
    let message = Message::decode(bytes).unwrap();
    match service.dispatch(&message, CmifAlignment::MessageStart, host) {
        DispatchOutcome::Reply(r) => r.reply,
        DispatchOutcome::Fault(f) => panic!("unexpected native failure {f:?}"),
        _ => panic!("expected reply"),
    }
}
#[test]
fn aoc_lists_catalog_from_caller_base_and_keeps_output_tail() {
    use super::aoc::AddOnContentService;
    let (_registry, server, mut thread) = receiving_server();
    let _callback = thread.enter_callback();
    let programs = programs();
    let mut nacp = [0; 0x4000];
    nacp[0x3070..0x3078].copy_from_slice(&0x2000u64.to_le_bytes());
    programs.register(41, launch_content(0x1000, nacp), false);
    let mut catalog = jinnxd_catalog::AddOnContentCatalog::default();
    let mut keys = jinnxd_content::keys::KeySet::default();
    for id in [0xabc0, 0x2003] {
        catalog
            .add(id, PathBuf::from("merged.nsp"), None, true, &mut keys)
            .unwrap();
    }
    let mut aoc = session(Arc::new(AddOnContentService::new(
        &server.scheduler_wake(),
        Arc::new(std::sync::Mutex::new(catalog)),
        programs,
    )));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        receiving: Some(server),
        ..Host::default()
    };
    let DispatchOutcome::Reply(count) =
        call_pid_outcome(&mut aoc, &mut host, 0, 41, &0x9999u64.to_le_bytes())
    else {
        panic!("expected count");
    };
    assert_eq!(count.reply.data, 2u32.to_le_bytes());
    let mut data = 0x9999u64.to_le_bytes().to_vec();
    data.extend(0u32.to_le_bytes());
    data.extend(3u32.to_le_bytes());
    let range = BufferRange {
        address: 0x4000,
        size: 12,
    };
    let result = dispatch_bytes(
        &mut aoc,
        &mut host,
        &pid_alias_request(1, 41, &data, &[], &[range]),
    );
    assert_eq!(result.data, 2u32.to_le_bytes());
    assert_eq!(&host.memory[0x4000..0x4004], &3u32.to_le_bytes());
    assert_eq!(&host.memory[0x4004..0x4008], &0x8bc0u32.to_le_bytes());
    assert_eq!(&host.memory[0x4008..0x400c], &[0xcc; 4]);
    data[12..16].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        dispatch_bytes(
            &mut aoc,
            &mut host,
            &pid_alias_request(1, 41, &data, &[], &[range])
        )
        .result,
        0x190a6
    );
    data[8..12].copy_from_slice(&2u32.to_le_bytes());
    data[12..16].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        dispatch_bytes(
            &mut aoc,
            &mut host,
            &pid_alias_request(1, 99, &data, &[], &[range])
        )
        .data,
        0u32.to_le_bytes()
    );
    assert_eq!(call(&mut aoc, &mut host, 100, &[]).result, 0);
    let mut purchases = host.sessions.remove(0);
    let empty = call(&mut purchases, &mut host, 3, &[]);
    assert_eq!(empty.result, 0x320a4);
    assert_eq!(empty.data, [0; 0x80]);
    thread.finish().unwrap();
}
#[test]
fn pdm_rechecks_first_title_and_keeps_empty_statistics_tail() {
    use super::pdm::PlayStatisticsService;
    let root = Directory::new();
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let programs = programs();
    let mut nacp = [0; 0x4000];
    nacp[0x3210] = 1;
    nacp[0x3190..0x3198].copy_from_slice(&17u64.to_le_bytes());
    programs.register(51, launch_content(0x1000, nacp), false);
    let mut pdm = session(Arc::new(PlayStatisticsService::new(accounts, programs)));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    host.memory[0x100..0x108].copy_from_slice(&17u64.to_le_bytes());
    host.memory[0x108..0x110].copy_from_slice(&88u64.to_le_bytes());
    let send = [BufferRange {
        address: 0x100,
        size: 16,
    }];
    let receive = [BufferRange {
        address: 0x200,
        size: 19,
    }];
    let result = dispatch_bytes(
        &mut pdm,
        &mut host,
        &pid_alias_request(13, 51, &[], &send, &receive),
    );
    assert_eq!(result.data, 0i32.to_le_bytes());
    assert_eq!(&host.memory[0x200..0x210], &[0; 16]);
    assert_eq!(&host.memory[0x210..0x213], &[0xcc; 3]);
    host.memory[0x200..0x213].fill(0xcc);
    host.memory[0x100..0x108].copy_from_slice(&88u64.to_le_bytes());
    assert_eq!(
        dispatch_bytes(
            &mut pdm,
            &mut host,
            &pid_alias_request(13, 51, &[], &send, &receive)
        )
        .result,
        0x3e880
    );
    assert!(host.memory[0x200..0x213].iter().all(|b| *b == 0xcc));
    assert_eq!(
        dispatch_bytes(
            &mut pdm,
            &mut host,
            &pid_alias_request(16, 99, &[0; 16], &send, &receive)
        )
        .result,
        0xcab2
    );
}

pub(crate) fn receiving_server() -> (
    jinnxd_kernel::ProcessRegistry,
    Arc<jinnxd_kernel::service_host::HostedServer>,
    jinnxd_kernel::HostedThread,
) {
    use jinnxd_kernel::{
        HostedThread, PreparationOptions, ProcessMemoryInput,
        service_host::{HostedOptions, HostedServer, ServiceStorage},
    };
    let mut registry = crate::tests::registry(0x1000000).unwrap();
    let process = registry
        .create_hosted(
            ProcessMemoryInput::hosted_service(
                b"application-fixture",
                PreparationOptions::default(),
            )
            .unwrap(),
        )
        .unwrap();
    process.start_hosted().unwrap();
    let tid = process.main_thread_id();
    let thread = HostedThread::attach(process.clone(), tid).unwrap();
    let server = HostedServer::new(
        &process,
        tid,
        HostedOptions {
            storage: ServiceStorage::Hle { sm_server: false },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        },
    )
    .unwrap();
    (registry, server, thread)
}

#[test]
fn friends_completion_event_is_cached_signaled_and_owned() {
    use super::friends::FriendsService;
    let root = Directory::new();
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let (_registry, server, mut thread) = receiving_server();
    let _callback = thread.enter_callback();
    let service = Arc::new(FriendsService::for_sdk(accounts, &server).unwrap());
    let mut friends = sdk_session(service.clone());
    let mut host = Host::default();
    let first = call(&mut friends, &mut host, 0, &[]);
    assert_eq!(first.copy_handles.len(), 1);
    let handle = first.copy_handles[0];
    let readable = server.readable_event_from_handle(handle).unwrap();
    assert!(readable.is_signaled());
    assert_eq!(call(&mut friends, &mut host, 0, &[]).copy_handles, [handle]);
    service.close().unwrap();
    service.close().unwrap();
    assert!(server.readable_event_from_handle(handle).is_none());
    thread.finish().unwrap();
}
#[test]
fn friends_registration_key_uses_little_endian_uuid() {
    use super::friends::FriendsService;
    let root = Directory::new();
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let (_registry, server, mut thread) = receiving_server();
    let service = {
        let _callback = thread.enter_callback();
        Arc::new(FriendsService::for_sdk(accounts, &server).unwrap())
    };
    let mut friends = sdk_session(service.clone());
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    let mut args = vec![0; 24];
    args[0] = 1;
    args[8..24].copy_from_slice(&UserId::DEFAULT.to_bytes());
    assert_eq!(
        call_buffers(&mut friends, &mut host, 10700, &args, &[], &[], &[], &[]).result,
        0
    );
    let key = &host.memory[0x1fc0..0x2000];
    assert_eq!(&key[..2], &0x101u16.to_le_bytes());
    assert!(key[2] < 8);
    assert_eq!(key[3], 0);
    assert_eq!(key[4], 1);
    assert!(key[5..16].iter().all(|b| *b == 0));
    assert_eq!(key[23] >> 4, 4);
    assert_eq!(key[24] & 0xc0, 0x80);
    assert!(key[32..].iter().all(|b| *b == 0));
    host.memory.fill(0xcc);
    assert_eq!(
        call_buffers(&mut friends, &mut host, 20102, &args, &[], &[], &[], &[]).result,
        0
    );
    assert!(host.memory[0x1800..0x2000].iter().all(|b| *b == 0));
    assert_eq!(host.memory[0x17ff], 0xcc);
    {
        let _callback = thread.enter_callback();
        service.close().unwrap();
        thread.finish().unwrap();
    }
}
#[test]
fn friends_notifications_order_update_request_and_keep_event() {
    use super::friends::{FriendsCreator, NotificationHub};
    let root = Directory::new();
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let (_registry, server, mut thread) = receiving_server();
    let _callback = thread.enter_callback();
    let hub = Arc::new(NotificationHub::default());
    let mut creator = sdk_session(Arc::new(FriendsCreator::new(accounts, hub.clone(), 3)));
    let mut host = Host {
        receiving: Some(server.clone()),
        ..Host::default()
    };
    assert_eq!(call(&mut creator, &mut host, 1, &[0; 16]).result, 0x479);
    call(&mut creator, &mut host, 1, &UserId::DEFAULT.to_bytes());
    let mut notification = host.sessions.remove(0);
    let handle = call(&mut notification, &mut host, 0, &[]).copy_handles[0];
    let event = server.readable_event_from_handle(handle).unwrap();
    assert!(!event.is_signaled());
    hub.signal_new_friend_request(UserId::DEFAULT);
    hub.signal_friend_list_update(UserId::DEFAULT);
    hub.signal_friend_list_update(UserId::DEFAULT);
    assert!(event.is_signaled());
    let update = call(&mut notification, &mut host, 2, &[]);
    let request = call(&mut notification, &mut host, 2, &[]);
    assert_eq!(u32::from_le_bytes(update.data[..4].try_into().unwrap()), 1);
    assert_eq!(
        u32::from_le_bytes(request.data[..4].try_into().unwrap()),
        0x65
    );
    assert_eq!(call(&mut notification, &mut host, 2, &[]).result, 0x1e79);
    call(&mut notification, &mut host, 1, &[]);
    assert!(event.is_signaled());
    event.clear();
    // Closing the SDK session releases resources even when another clone remains.
    let bytes = [2, 0, 0, 0, 0, 0, 0, 0];
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        notification.dispatch(&message, CmifAlignment::MessageStart, &mut host),
        DispatchOutcome::Closed
    ));
    hub.signal_friend_list_update(UserId::DEFAULT);
    assert!(!event.is_signaled());
    assert!(server.readable_event_from_handle(handle).is_some());
    thread.finish().unwrap();
}
#[test]
fn telemetry_keeps_null_id_size_order_and_ascii_terminator() {
    use super::misc::TelemetryService;
    let mut telemetry = session(Arc::new(TelemetryService));
    let mut host = Host {
        memory: vec![b'A', 0],
        ..Host::default()
    };
    let range = (0, 64);
    assert_eq!(
        call_buffers(
            &mut telemetry,
            &mut host,
            1,
            &UserId::DEFAULT.to_bytes(),
            &[range],
            &[],
            &[],
            &[]
        )
        .result,
        0
    );
    let too_big = (0, 65);
    assert_eq!(
        call_buffers(
            &mut telemetry,
            &mut host,
            1,
            &[0; 16],
            &[too_big],
            &[],
            &[],
            &[]
        )
        .result,
        0xc8ef
    );
    assert_eq!(
        call_buffers(
            &mut telemetry,
            &mut host,
            1,
            &UserId::DEFAULT.to_bytes(),
            &[too_big],
            &[],
            &[],
            &[]
        )
        .result,
        0xcaef
    );
    host.memory[1] = b'B';
    assert!(matches!(
        buffer_outcome(
            &mut telemetry,
            &mut host,
            1,
            &UserId::DEFAULT.to_bytes(),
            &[range],
            &[],
            &[],
            &[]
        ),
        DispatchOutcome::Fault(ServiceFault::Host(_))
    ));
    assert!(matches!(
        buffer_outcome(&mut telemetry, &mut host, 0, &[0; 8], &[], &[], &[], &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let DispatchOutcome::Reply(r) = call_pid_outcome(&mut telemetry, &mut host, 0, 7, &[0; 8])
    else {
        panic!("expected stub initialize");
    };
    assert_eq!(r.reply.result, 0);
}
#[test]
fn notification_accessors_return_stub_counts_and_events() {
    use super::misc::{NotificationApplicationService, NotificationSystemService};
    let (_registry, server, mut thread) = receiving_server();
    let _callback = thread.enter_callback();
    let mut host = Host {
        receiving: Some(server.clone()),
        ..Host::default()
    };
    let mut application = session(Arc::new(NotificationApplicationService));
    assert_eq!(call(&mut application, &mut host, 520, &[]).data, [0; 4]);
    let DispatchOutcome::Reply(r) = call_pid_outcome(&mut application, &mut host, 1000, 7, &[0; 8])
    else {
        panic!("expected initialize");
    };
    assert_eq!(r.reply.result, 0);
    let mut system = session(Arc::new(NotificationSystemService));
    call(&mut system, &mut host, 1000, &[]);
    let mut first = host.sessions.remove(0);
    let handle = call(&mut first, &mut host, 0, &[]).copy_handles[0];
    assert!(
        !server
            .readable_event_from_handle(handle)
            .unwrap()
            .is_signaled()
    );
    assert_eq!(call(&mut first, &mut host, 0, &[]).copy_handles, [handle]);
    call(&mut system, &mut host, 1040, &[]);
    let mut second = host.sessions.remove(0);
    assert_ne!(call(&mut second, &mut host, 0, &[]).copy_handles, [handle]);
    thread.finish().unwrap();
}
#[test]
fn empty_news_push_and_migration_commands_stay_unsupported() {
    let mut service = session(Arc::new(super::empty::EmptyService));
    let mut host = Host::default();
    assert!(matches!(
        call_pid_outcome(&mut service, &mut host, 0, 7, &[]),
        DispatchOutcome::Unsupported { command_id: 0, .. }
    ));
}

#[test]
fn arp_checks_full_receiver_span_before_fixed_size() {
    use super::arp::{ArpRegistry, ReaderService};
    let mut reader = sdk_session(Arc::new(ReaderService::new(Arc::new(ArpRegistry::new()))));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    // Empty registry: the large output is validated but no entry consumes its bytes.
    assert_eq!(
        call_buffers(
            &mut reader,
            &mut host,
            5,
            &[],
            &[],
            &[(0x4000, 0x100000)],
            &[],
            &[]
        )
        .result,
        0
    );
    assert!(
        host.sdk_memory.as_ref().unwrap().reads.is_empty(),
        "unused SDK output copied into a byte buffer"
    );
    assert!(host.memory.iter().all(|b| *b == 0xcc));
    assert!(matches!(
        buffer_outcome(
            &mut reader,
            &mut host,
            1,
            &0u64.to_le_bytes(),
            &[],
            &[(0x4000, 8)],
            &[],
            &[]
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert!(
        matches!(buffer_outcome(&mut reader, &mut host, 1, &0u64.to_le_bytes(), &[], &[(0x1ffffc, 8)], &[], &[]), DispatchOutcome::Fault(ServiceFault::Host(e)) if e == jinnxd_kernel::KernelError::InvalidMemoryState.result_code())
    );
    assert!(
        matches!(buffer_outcome(&mut reader, &mut host, 1, &0u64.to_le_bytes(), &[], &[(0x1fc000, 0x8000)], &[], &[]), DispatchOutcome::Fault(ServiceFault::Host(e)) if e == jinnxd_kernel::KernelError::InvalidMemoryState.result_code())
    );
    // Both faults precede handler output; the complete mapped prefix stays intact.
    use jinnxd_memory::GuestMemory;
    let memory = host.sdk_memory.as_ref().unwrap();
    let mut prefix = [0; 0x4000];
    memory
        .owner
        .read(memory.heap + 0x1fc000, &mut prefix)
        .unwrap();
    assert!(prefix.iter().all(|b| *b == 0));
}

#[test]
fn friends_unused_span_checks_holes_without_payload_read() {
    use super::friends::FriendsService;
    let root = Directory::new();
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut friends = sdk_session(Arc::new(FriendsService::new(accounts)));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    assert_eq!(
        call_buffers(
            &mut friends,
            &mut host,
            10110,
            &[0; 24],
            &[],
            &[(0x4000, 0x100000)],
            &[],
            &[]
        )
        .result,
        0
    );
    assert!(
        host.sdk_memory.as_ref().unwrap().reads.is_empty(),
        "unused Friends span copied into a byte buffer"
    );
    assert!(
        matches!(buffer_outcome(&mut friends, &mut host, 10110, &[0; 24], &[], &[(0x1ff000, 0x2000)], &[], &[]), DispatchOutcome::Fault(ServiceFault::Host(e)) if e == jinnxd_kernel::KernelError::InvalidMemoryState.result_code())
    );
    assert!(host.memory.iter().all(|b| *b == 0xcc));
}

#[test]
fn arp_fragmented_output_commits_prefix_on_handler_failure() {
    use super::arp::{ArpRegistry, ReaderService, WriterService};
    let registry = Arc::new(ArpRegistry::new());
    let mut reader = sdk_session(Arc::new(ReaderService::new(registry.clone())));
    let mut writer = sdk_session(Arc::new(WriterService::new(registry)));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    host.fragment_sdk_memory(&mut reader);
    call(&mut writer, &mut host, 0, &[]);
    call(&mut writer, &mut host, 0, &[]);
    assert!(matches!(
        buffer_outcome(
            &mut reader,
            &mut host,
            5,
            &[],
            &[],
            &[(0x7ffc, 8)],
            &[],
            &[]
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(&host.memory[0x7ffc..0x8004], &0u64.to_le_bytes());
    assert_eq!(host.memory[0x7ffb], 0xcc);
    assert_eq!(host.memory[0x8004], 0xcc);
    assert_eq!(
        call_buffers(
            &mut reader,
            &mut host,
            1,
            &0u64.to_le_bytes(),
            &[],
            &[(0x4000, 0x4000)],
            &[],
            &[]
        )
        .result,
        0xcc9d
    );
    assert!(host.memory[0x4000..0x8000].iter().all(|b| *b == 0));
}

#[test]
fn friends_fragmented_fixed_output_reaches_receiver() {
    use super::friends::FriendsService;
    let root = Directory::new();
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut friends = sdk_session(Arc::new(FriendsService::new(accounts)));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    host.fragment_sdk_memory(&mut friends);
    // Put the fixed pointer allocation across two independently mapped pages.
    friends.pointer_buffer.size = 0x1400;
    assert_eq!(
        call_buffers(&mut friends, &mut host, 20102, &[0; 24], &[], &[], &[], &[]).result,
        0
    );
    assert!(host.memory[0x1c00..0x2400].iter().all(|b| *b == 0));
    assert_eq!(host.memory[0x1bff], 0xcc);
    assert_eq!(host.memory[0x2400], 0xcc);
}

#[test]
fn friends_overlap_commits_captured_span_after_fixed_write() {
    use super::friends::FriendsService;
    let root = Directory::new();
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let mut friends = sdk_session(Arc::new(FriendsService::new(accounts)));
    let mut host = Host {
        memory: vec![0xcc; 0x10000],
        ..Host::default()
    };
    host.fragment_sdk_memory(&mut friends);
    // Fixed pointer output ends at 0x2000. The later writable buffer overlaps it
    // and spans independent backing pages, so its captured bytes write back
    // during reverse commits after the fixed field was set to default.
    assert_eq!(
        call_buffers(
            &mut friends,
            &mut host,
            20301,
            &[0; 24],
            &[],
            &[(0x1000, 0x2000)],
            &[],
            &[]
        )
        .result,
        0
    );
    assert!(host.memory[0x1fc8..0x2000].iter().all(|b| *b == 0xcc));
    assert!(host.memory.iter().all(|b| *b == 0xcc));
}
