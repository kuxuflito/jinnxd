#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;

use jinnxd_catalog::{AddOnContentCatalog, InstalledCatalog, LaunchOptions};
use jinnxd_content::keys::KeySet;
use jinnxd_filesystem::{EmulatedStorage, SaveRepository};
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{HostedThread, SvcCall, service_host::HostedRunError};
use jinnxd_services::{
    application::{AccountStore, UserId, fonts::FontStore, hle_factories, mii::MiiDatabase},
    filesystem::{ContentAccess, LoadedPrograms},
};
use std::sync::{Arc, Mutex, RwLock};
use support::{GuestRuntime, request};

struct Fixture {
    runtime: GuestRuntime,
    accounts: Arc<AccountStore>,
    _root: TemporaryRoot,
}
impl Fixture {
    fn new(label: &str) -> Self {
        let runtime = GuestRuntime::new();
        let root = std::env::temp_dir().join(format!(
            "application-registration-{}-{label}",
            std::process::id()
        ));
        let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
        let kernel = runtime.processes.lock().unwrap().kernel.clone();
        let programs = Arc::new(LoadedPrograms::new(kernel.clone()));
        let content = Arc::new(ContentAccess::new(
            Arc::new(Mutex::new(InstalledCatalog::new(&root).unwrap())),
            Arc::new(RwLock::new(KeySet::default())),
            LaunchOptions::default(),
        ));
        let fonts = Arc::new(FontStore::new(content, kernel.boot_memory.font.clone()));
        let repository = Arc::new(SaveRepository::new(Arc::new(
            EmulatedStorage::new(&root).unwrap(),
        )));
        // Horizon initializes this database at boot before static-service lookup.
        let mii = MiiDatabase::open(repository, 0).unwrap();
        for (name, factory) in hle_factories(
            kernel.scheduler.wake_handle(),
            accounts.clone(),
            programs,
            Arc::new(Mutex::new(AddOnContentCatalog::default())),
            fonts,
            mii,
            false,
            jinnxd_content::GuestTarget::Nx1,
        ) {
            runtime.services.register_factory(name, factory).unwrap();
        }
        Self {
            runtime,
            accounts,
            _root: TemporaryRoot(root),
        }
    }
}
struct TemporaryRoot(std::path::PathBuf);
impl Drop for TemporaryRoot {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn application_lookup_shares_accounts_and_checks_permissions() {
    let fixture = Fixture::new("accounts");
    let accounts = fixture.accounts.clone();
    let runtime = &fixture.runtime;
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let mut handles = Vec::new();
        for (name, permitted) in [(b"acc:u0\0\0", 0), (b"acc:u1\0\0", 1), (b"acc:su\0\0", 1)] {
            let handle = sm.get_service(thread, ServiceName(*name))?;
            assert_eq!(
                raw(&request(thread, handle, 50, &[], false)?)[16],
                permitted
            );
            handles.push(handle);
        }
        accounts.add_user(UserId([2, 0]), "Second", vec![]).unwrap();
        for &handle in &handles {
            let reply = request(thread, handle, 0, &[], false)?;
            assert_eq!(raw(&reply)[16..20], 2i32.to_le_bytes());
        }
        for (name, permitted) in [
            (b"pctl\0\0\0\0", true),
            (b"pctl:a\0\0", true),
            (b"pctl:r\0\0", false),
            (b"pctl:s\0\0", true),
        ] {
            let factory = sm.get_service(thread, ServiceName(*name))?;
            let child = moved(&request(thread, factory, 1, &0u64.to_le_bytes(), true)?);
            let reply = request(thread, child, 1063, &[1], false)?;
            assert_eq!(result(&reply), if permitted { 0 } else { 0x10a8e });
            handles.extend([factory, child]);
        }
        let first = sm.get_service(thread, ServiceName(*b"olsc:u\0\0"))?;
        assert_eq!(result(&request(thread, first, 0, &[], false)?), 0);
        let mut enabled = 1u64.to_le_bytes().to_vec();
        enabled.extend(UserId::DEFAULT.to_bytes());
        assert_eq!(result(&request(thread, first, 14, &enabled, false)?), 0);
        assert_eq!(
            raw(&request(
                thread,
                first,
                13,
                &UserId::DEFAULT.to_bytes(),
                false
            )?)[16],
            1
        );
        let second = sm.get_service(thread, ServiceName(*b"olsc:u\0\0"))?;
        assert_eq!(
            result(&request(
                thread,
                second,
                13,
                &UserId::DEFAULT.to_bytes(),
                false
            )?),
            0xcab3
        );
        assert_eq!(result(&request(thread, second, 0, &[], false)?), 0);
        assert_eq!(
            raw(&request(
                thread,
                second,
                13,
                &UserId::DEFAULT.to_bytes(),
                false
            )?)[16],
            2
        );
        handles.extend([first, second]);
        for handle in handles {
            close(thread, handle)?;
        }
        Ok(())
    });
}

#[test]
fn mii_roots_share_database_with_system_permission_checks() {
    let fixture = Fixture::new("mii");
    let runtime = &fixture.runtime;
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let system = sm.get_service(thread, ServiceName(*b"mii:e\0\0\0"))?;
        let user = sm.get_service(thread, ServiceName(*b"mii:u\0\0\0"))?;
        let system_db = moved(&request(thread, system, 0, &0u32.to_le_bytes(), false)?);
        let user_db = moved(&request(thread, user, 0, &0u32.to_le_bytes(), false)?);
        let id = [0; 17];
        assert_eq!(
            result(&request(thread, user_db, 11, &id, false)?),
            (203 << 9) | 126
        );
        assert_eq!(result(&request(thread, system_db, 11, &id, false)?), 0);
        let character =
            raw(&request(thread, system_db, 7, &0u32.to_le_bytes(), false)?)[16..104].to_vec();
        assert_eq!(
            result(&request(thread, system_db, 26, &character, false)?),
            0
        );
        let reply = request(thread, user_db, 2, &1u32.to_le_bytes(), false)?;
        assert_eq!(raw(&reply)[16..20], 1u32.to_le_bytes());
        let font = sm.get_service(thread, ServiceName(*b"pl:s\0\0\0\0"))?;
        assert_eq!(
            raw(&request(thread, font, 1, &0u32.to_le_bytes(), false)?)[16..20],
            1i32.to_le_bytes()
        );
        for handle in [system_db, user_db, system, user, font] {
            close(thread, handle)?;
        }
        Ok(())
    });
}
fn raw(bytes: &[u8]) -> Vec<u8> {
    Message::decode(bytes)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()
        .to_vec()
}
fn result(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(raw(bytes)[8..12].try_into().unwrap())
}
fn moved(bytes: &[u8]) -> u32 {
    assert_eq!(result(bytes), 0);
    Message::decode(bytes)
        .unwrap()
        .move_handles()
        .next()
        .unwrap()
}
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    assert_eq!(
        thread
            .call(SvcCall::CloseHandle {
                handle: handle as i32
            })?
            .result,
        0
    );
    Ok(())
}
