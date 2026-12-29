use super::data::*;
fn valid_id() -> [u8; 16] {
    let mut id = [0; 16];
    id[8] = 0x80;
    id
}
#[test]
fn packed_default_round_trip_keeps_body_face_and_nickname() {
    let core = CoreData::default_mii(0);
    let info = core.to_char_info(valid_id());
    assert!(core.is_valid());
    assert!(info.is_valid());
    assert_eq!(info.0[41], 64); // Height in unpacked CharInfo.
    assert_eq!(info.0[42], 64);
    assert_eq!(info.0[49], 68); // First exposed default's hair type.
    assert_eq!(
        &info.0[16..30],
        &[110, 0, 111, 0, 32, 0, 110, 0, 97, 0, 109, 0, 101, 0]
    );
    assert_eq!(info.to_core_data(), core);
}
#[test]
fn store_crc_rejects_data_and_device_corruption_independently() {
    let store = StoreData::new(CoreData::default_mii(0), valid_id());
    assert!(store.is_valid());
    let mut body = store.clone();
    body.0[0] ^= 1;
    assert!(!body.data_crc_valid());
    let mut device = store.clone();
    device.0[66] ^= 1;
    assert!(device.data_crc_valid());
    assert!(!device.is_valid());
}
#[test]
fn all_default_faces_are_valid_and_have_matching_create_id() {
    for index in 0..6 {
        let core = CoreData::default_mii(index);
        let info = core.to_char_info(valid_id());
        assert!(info.is_valid(), "default {index}");
        assert_eq!(&info.0[..16], &valid_id());
    }
}
use super::database::*;
use jinnxd_filesystem::{EmulatedStorage, SaveRepository};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Fixture(std::path::PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "mii-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn repository(&self) -> Arc<SaveRepository> {
        Arc::new(SaveRepository::new(Arc::new(
            EmulatedStorage::new(&self.0).unwrap(),
        )))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[test]
fn mutation_updates_other_sessions_and_survives_restart() {
    let fixture = Fixture::new();
    let repo = fixture.repository();
    let db = MiiDatabase::open(repo.clone(), 0).unwrap();
    let mut writer = db.session(0);
    let mut reader = db.session(0);
    let store = StoreData::new(CoreData::default_mii(0), valid_id());
    assert_eq!(db.add(&mut writer, store.clone()).unwrap(), 0);
    assert_eq!(db.count(&reader, 1), 1);
    assert!(!db.is_updated(&mut writer, 1));
    assert!(db.is_updated(&mut reader, 1));
    assert!(!db.is_updated(&mut reader, 1));
    drop(db);
    let reopened = MiiDatabase::open(repo, 0).unwrap();
    assert_eq!(reopened.get(&reopened.session(0), 0), store);
    let mut writer = reopened.session(0);
    assert_eq!(reopened.delete(&mut writer, valid_id()).unwrap(), 0);
    drop(reopened);
    let final_db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    assert_eq!(final_db.count(&final_db.session(0), 1), 0);
}
#[test]
fn special_entries_are_hidden_and_changes_reject_normal_key() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut special = db.session(0xa523b78f);
    let mut normal = db.session(0);
    let mut core = CoreData::default_mii(0);
    core.0[3] |= 0x80;
    let store = StoreData::new(core, valid_id());
    assert_eq!(
        db.add(&mut normal, store.clone()).unwrap(),
        (202 << 9) | 126
    );
    assert_eq!(db.add(&mut special, store).unwrap(), 0);
    assert_eq!(db.count(&normal, 1), 0);
    assert_eq!(db.count(&special, 1), 1);
    assert_eq!(
        db.delete(&mut normal, valid_id()).unwrap(),
        (202 << 9) | 126
    );
    assert_eq!(db.delete(&mut special, valid_id()).unwrap(), 0);
}
use super::{MiiImageService, MiiStaticService};
use jinnxd_ipc::*;
#[derive(Default)]
struct Host {
    sessions: Vec<ServiceSession>,
    memory: Vec<u8>,
}
impl ServiceHost for Host {
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        output.copy_from_slice(&self.memory[address as usize..address as usize + output.len()]);
        Ok(())
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        self.memory[address as usize..address as usize + input.len()].copy_from_slice(input);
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
fn request(id: u32, data: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 8 + (32 + data.len()).next_multiple_of(4)];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    let words = (bytes.len() - 8) as u32 / 4;
    bytes[4..8].copy_from_slice(&words.to_le_bytes());
    bytes[16..20].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[24..28].copy_from_slice(&id.to_le_bytes());
    bytes[32..32 + data.len()].copy_from_slice(data);
    bytes
}
fn session(object: ServiceObject) -> ServiceSession {
    ServiceSession::new(
        object,
        ServiceProfile::Hle,
        BufferRange {
            address: 0,
            size: 0,
        },
        DomainPool::new(32, 32),
    )
}
fn call(s: &mut ServiceSession, h: &mut Host, id: u32, data: &[u8]) -> DispatchOutcome {
    let bytes = request(id, data);
    let message = Message::decode(&bytes).unwrap();
    s.dispatch(&message, CmifAlignment::MessageStart, h)
}
fn reply(o: DispatchOutcome) -> ServiceReply {
    match o {
        DispatchOutcome::Reply(r) => r.reply,
        _ => panic!("expected guest reply"),
    }
}
#[test]
fn mii_factory_shares_database_and_keeps_invalid_default_reply() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut host = Host::default();
    let mut stat = session(Arc::new(MiiStaticService::new(db, false)));
    assert_eq!(
        reply(call(&mut stat, &mut host, 0, &0u32.to_le_bytes())).result,
        0
    );
    let mut database = host.sessions.pop().expect("database session");
    assert_eq!(
        reply(call(&mut database, &mut host, 2, &2u32.to_le_bytes())).data,
        6u32.to_le_bytes()
    );
    let invalid = reply(call(&mut database, &mut host, 7, &6u32.to_le_bytes()));
    assert_eq!(invalid.result, (1 << 9) | 126);
    assert_eq!(invalid.data, vec![0; 0x58]);
    let built = reply(call(&mut database, &mut host, 7, &0u32.to_le_bytes()));
    assert_eq!(built.result, 0);
    assert!(CharInfo(built.data.try_into().unwrap()).is_valid());
    assert!(matches!(
        call(&mut database, &mut host, 23, &[0; 0x60]),
        DispatchOutcome::Fault(_)
    ));
    assert_eq!(
        reply(call(&mut database, &mut host, 15, &[])).result,
        (204 << 9) | 126
    );
}
#[test]
fn mii_image_stub_is_empty_and_unknown_commands_fail() {
    let mut host = Host::default();
    let mut image = session(Arc::new(MiiImageService::new()));
    assert_eq!(reply(call(&mut image, &mut host, 0, &[1])).data, [0]);
    assert_eq!(
        reply(call(&mut image, &mut host, 11, &[])).data,
        [0, 0, 0, 0]
    );
    assert!(matches!(
        call(&mut image, &mut host, 1, &[]),
        DispatchOutcome::Unsupported { .. }
    ));
}
#[test]
fn random_generation_uses_xorshift_and_requested_demographics() {
    let mut rng = super::random::MiiRandom::new(0);
    assert_eq!(
        [rng.next(), rng.next(), rng.next(), rng.next()],
        [3656013424, 504890837, 504890902, 504890837]
    );
    for age in 0..3 {
        for gender in 0..2 {
            for race in 0..3 {
                let core = rng.build(age, gender, race).unwrap();
                assert!(core.is_valid());
                let info = core.to_char_info(valid_id());
                assert_eq!(info.0[40], gender);
                assert_eq!(info.0[41], 64);
                assert_eq!(info.0[42], 64);
            }
        }
    }
}
use jinnxd_filesystem::{FileSystem, OpenMode};
#[test]
fn mii_startup_repairs_device_crc_without_broken_flag() {
    let fixture = Fixture::new();
    let repo = fixture.repository();
    let db = MiiDatabase::open(repo.clone(), 0).unwrap();
    let store = StoreData::new(CoreData::default_mii(0), valid_id());
    assert_eq!(db.add(&mut db.session(0), store.clone()).unwrap(), 0);
    drop(db);
    let fs = repo.open_id(0, 0x8000000000000030, 0, false).unwrap();
    let file = fs
        .open_file("/MiiDatabase.dat", OpenMode::READ_WRITE)
        .unwrap();
    let mut data = vec![0; 0x1a98];
    file.read(0, &mut data).unwrap();
    data[4 + 66] ^= 1;
    let crc = super::data::crc16(&data[..0x1a96], 0);
    data[0x1a96..].copy_from_slice(&crc.to_be_bytes());
    file.write(0, &data, true).unwrap();
    drop(file);
    fs.commit().unwrap();
    drop(fs);
    let reopened = MiiDatabase::open(repo, 0).unwrap();
    assert!(!reopened.is_broken_clear().unwrap());
    assert_eq!(reopened.get(&reopened.session(0), 0), store);
}
#[test]
fn mii_bad_database_crc_reports_once_and_formats_save() {
    let fixture = Fixture::new();
    let repo = fixture.repository();
    let db = MiiDatabase::open(repo.clone(), 0).unwrap();
    assert_eq!(
        db.add(
            &mut db.session(0),
            StoreData::new(CoreData::default_mii(0), valid_id())
        )
        .unwrap(),
        0
    );
    drop(db);
    let fs = repo.open_id(0, 0x8000000000000030, 0, false).unwrap();
    let file = fs
        .open_file("/MiiDatabase.dat", OpenMode::READ_WRITE)
        .unwrap();
    file.write(0, b"BROK", true).unwrap();
    drop(file);
    fs.commit().unwrap();
    drop(fs);
    let reopened = MiiDatabase::open(repo.clone(), 0).unwrap();
    assert_eq!(reopened.count(&reopened.session(0), 1), 0);
    assert!(reopened.is_broken_clear().unwrap());
    assert!(!reopened.is_broken_clear().unwrap());
    drop(reopened);
    let final_db = MiiDatabase::open(repo, 0).unwrap();
    assert!(!final_db.is_broken_clear().unwrap());
    assert_eq!(final_db.count(&final_db.session(0), 1), 0);
}
fn call_buffer(
    s: &mut ServiceSession,
    h: &mut Host,
    id: u32,
    flags: u32,
    size: u32,
) -> DispatchOutcome {
    let mut bytes = vec![0; 68];
    bytes[..4].copy_from_slice(&(4u32 | (1 << 24)).to_le_bytes());
    bytes[4..8].copy_from_slice(&12u32.to_le_bytes());
    bytes[8..12].copy_from_slice(&size.to_le_bytes());
    bytes[12..16].copy_from_slice(&256u32.to_le_bytes());
    bytes[32..36].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[40..44].copy_from_slice(&id.to_le_bytes());
    bytes[48..52].copy_from_slice(&flags.to_le_bytes());
    let message = Message::decode(&bytes).unwrap();
    s.dispatch(&message, CmifAlignment::MessageStart, h)
}
#[test]
fn mii_enumeration_writes_partial_elements_and_keeps_permission() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut host = Host {
        memory: vec![0xcc; 512],
        ..Host::default()
    };
    let mut stat = session(Arc::new(MiiStaticService::new(db, false)));
    reply(call(&mut stat, &mut host, 0, &0u32.to_le_bytes()));
    let mut database = host.sessions.pop().unwrap();
    let partial = reply(call_buffer(&mut database, &mut host, 3, 2, 0x5c + 3));
    assert_eq!(partial.result, (2 << 9) | 126);
    assert_eq!(partial.data, 1i32.to_le_bytes());
    assert!(CharInfo(host.memory[256..344].try_into().unwrap()).is_valid());
    assert_eq!(&host.memory[344..348], &1u32.to_le_bytes());
    assert_eq!(host.memory[348], 0xcc);
    assert!(matches!(
        call_buffer(&mut database, &mut host, 8, 2, 0x48),
        DispatchOutcome::Fault(_)
    ));
}
fn database_session(
    db: Arc<MiiDatabase>,
    system: bool,
    test_mode: bool,
    host: &mut Host,
) -> ServiceSession {
    let mut static_service = session(Arc::new(
        MiiStaticService::new(db, system).with_test_mode(test_mode),
    ));
    assert_eq!(
        reply(call(&mut static_service, host, 0, &0u32.to_le_bytes())).result,
        0
    );
    host.sessions.pop().unwrap()
}
#[test]
fn mii_conversion_replaces_split_utf16_nickname() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut host = Host::default();
    let mut database = database_session(db, false, false, &mut host);
    let mut info = CoreData::default_mii(0).to_char_info(valid_id());
    info.0[16..38].fill(0);
    for index in 0..9 {
        info.0[16 + index * 2] = b'A'
    }
    info.0[34..36].copy_from_slice(&0xd83du16.to_le_bytes());
    info.0[36..38].copy_from_slice(&0xde00u16.to_le_bytes());
    assert!(info.is_valid());
    let converted = reply(call(&mut database, &mut host, 25, &info.0));
    assert_eq!(converted.result, 0);
    let core = CoreData(converted.data.try_into().unwrap());
    assert!(core.is_valid());
    assert_eq!(&core.0[28..34], &[63, 0, 63, 0, 63, 0]);
}
#[test]
fn mii_move_rejects_zero_and_same_position_without_notification() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut writer = db.session(0);
    for index in 0..3 {
        let mut id = valid_id();
        id[0] = index + 1;
        assert_eq!(
            db.add(
                &mut writer,
                StoreData::new(CoreData::default_mii(index as usize), id)
            )
            .unwrap(),
            0
        )
    }
    let mut observer = db.session(0);
    let mut id = valid_id();
    id[0] = 2;
    assert_eq!(db.move_entry(&mut writer, id, 0).unwrap(), (1 << 9) | 126);
    assert_eq!(db.move_entry(&mut writer, id, 1).unwrap(), (3 << 9) | 126);
    assert!(!db.is_updated(&mut observer, 1));
    id[0] = 1;
    assert_eq!(db.move_entry(&mut writer, id, 2).unwrap(), 0);
    assert!(db.is_updated(&mut observer, 1));
    assert_eq!(db.get(&writer, 0).id()[0], 2);
    assert_eq!(db.get(&writer, 1).id()[0], 3);
    assert_eq!(db.get(&writer, 2).id()[0], 1);
    let deleted_id = db.get(&writer, 1).id();
    assert_eq!(db.delete(&mut writer, deleted_id).unwrap(), 0);
    assert_eq!(db.count(&writer, 1), 2);
    assert_eq!(db.get(&writer, 1).id()[0], 1);
}
#[test]
fn database_full_rejects_append_but_allows_replacement() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut writer = db.session(0);
    for index in 0..100 {
        let mut id = valid_id();
        id[0] = index;
        assert_eq!(
            db.add(&mut writer, StoreData::new(CoreData::default_mii(0), id))
                .unwrap(),
            0
        )
    }
    assert!(db.full());
    let mut id = valid_id();
    id[0] = 100;
    assert_eq!(
        db.add(&mut writer, StoreData::new(CoreData::default_mii(0), id))
            .unwrap(),
        (5 << 9) | 126
    );
    id[0] = 50;
    assert_eq!(
        db.add(&mut writer, StoreData::new(CoreData::default_mii(1), id))
            .unwrap(),
        0
    );
    assert_eq!(db.count(&writer, 1), 100);
    assert_eq!(db.get(&writer, 50).char_info().0[49], 55);
}
#[test]
fn mii_append_refreshes_id_and_update_keeps_unchanged_payload() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut host = Host::default();
    let mut database = database_session(db.clone(), false, false, &mut host);
    let info = CoreData::default_mii(0).to_char_info(valid_id());
    assert_eq!(reply(call(&mut database, &mut host, 26, &info.0)).result, 0);
    let stored = db.get(&db.session(0), 0).char_info();
    assert_ne!(&stored.0[..16], &valid_id());
    assert_eq!(stored.0[7] & 0x80, 0);
    assert_eq!(stored.0[15] & 0x80, 0);
    let mut request = stored.0.to_vec();
    request.extend_from_slice(&1u32.to_le_bytes());
    let latest = reply(call(&mut database, &mut host, 5, &request));
    assert_eq!(latest.result, (3 << 9) | 126);
    assert_eq!(latest.data, stored.0);
    assert_eq!(
        reply(call(&mut database, &mut host, 21, &stored.0)).data,
        0i32.to_le_bytes()
    );
}
#[test]
fn interface_version_checks_old_data_after_source_flags() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut host = Host::default();
    let mut database = database_session(db, false, false, &mut host);
    reply(call(&mut database, &mut host, 22, &1u32.to_le_bytes()));
    let mut old = vec![0; 88];
    old.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        reply(call(&mut database, &mut host, 5, &old)).result,
        (4 << 9) | 126
    );
    old[88..92].copy_from_slice(&1u32.to_le_bytes());
    let invalid = reply(call(&mut database, &mut host, 5, &old));
    assert_eq!(invalid.result, (100 << 9) | 126);
    assert_eq!(invalid.data, vec![0; 88]);
}
#[test]
fn test_mode_destroy_sets_broken_flag_once_and_resets_live_data() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut host = Host::default();
    let mut database = database_session(db.clone(), true, true, &mut host);
    let store = StoreData::new(CoreData::default_mii(0), valid_id());
    assert_eq!(
        reply(call(&mut database, &mut host, 13, &store.0)).result,
        0
    );
    assert_eq!(reply(call(&mut database, &mut host, 15, &[])).result, 0);
    assert_eq!(
        reply(call(&mut database, &mut host, 2, &1u32.to_le_bytes())).data,
        0u32.to_le_bytes()
    );
    assert_eq!(reply(call(&mut database, &mut host, 20, &[])).data, [1]);
    assert_eq!(reply(call(&mut database, &mut host, 20, &[])).data, [0]);
}
#[test]
fn mii_random_narrows_gender_and_rejects_other_parameters() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut host = Host::default();
    let mut database = database_session(db, false, false, &mut host);
    let mut args = Vec::new();
    for value in [0u32, 256, 0] {
        args.extend_from_slice(&value.to_le_bytes())
    }
    let valid = reply(call(&mut database, &mut host, 6, &args));
    assert_eq!(valid.result, 0);
    assert_eq!(valid.data[40], 0);
    args[..4].copy_from_slice(&4u32.to_le_bytes());
    let invalid = reply(call(&mut database, &mut host, 6, &args));
    assert_eq!(invalid.result, (1 << 9) | 126);
    assert_eq!(invalid.data, vec![0; 88]);
}
#[cfg(unix)]
#[test]
fn mii_format_keeps_filesystem_collision_error() {
    let fixture = Fixture::new();
    let repo = fixture.repository();
    let db = MiiDatabase::open(repo.clone(), 0).unwrap();
    let fs = repo.open_id(0, 0x8000000000000030, 0, false).unwrap();
    fs.delete_file("/MiiDatabase.dat").unwrap();
    fs.create_directory("/MiiDatabase.dat").unwrap();
    let mut host = Host::default();
    let mut database = database_session(db, true, true, &mut host);
    assert!(matches!(
        call(&mut database, &mut host, 17, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}
#[test]
fn mii_store_accepts_invalid_id_but_find_and_info_reject() {
    let store = StoreData::new(CoreData::default_mii(0), [0; 16]);
    assert!(store.is_valid());
    assert!(!store.char_info().is_valid());
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut metadata = db.session(0);
    assert_eq!(db.add(&mut metadata, store).unwrap(), 0);
    assert_eq!(db.find([0; 16], true), -1);
}
#[test]
fn authorized_special_replacement_is_rejected() {
    let fixture = Fixture::new();
    let db = MiiDatabase::open(fixture.repository(), 0).unwrap();
    let mut metadata = db.session(0xa523b78f);
    let mut core = CoreData::default_mii(0);
    core.0[3] |= 0x80;
    let store = StoreData::new(core, valid_id());
    assert_eq!(db.add(&mut metadata, store.clone()).unwrap(), 0);
    assert_eq!(db.add(&mut metadata, store).unwrap(), (202 << 9) | 126);
}
#[cfg(unix)]
#[test]
fn mii_initialization_keeps_creation_failure_after_missing_path() {
    let fixture = Fixture::new();
    let repo = fixture.repository();
    let db = MiiDatabase::open(repo.clone(), 0).unwrap();
    drop(db);
    let fs = repo.open_id(0, 0x8000000000000030, 0, false).unwrap();
    fs.delete_file("/MiiDatabase.dat").unwrap();
    fs.create_directory("/MiiDatabase.dat").unwrap();
    fs.commit().unwrap();
    drop(fs);
    assert!(matches!(
        MiiDatabase::open(repo, 0),
        Err(jinnxd_filesystem::FsError::DIRECTORY_COLLISION)
    ));
}
#[cfg(unix)]
#[test]
fn mii_destroy_failure_keeps_corrupt_database_until_clear() {
    let fixture = Fixture::new();
    let repo = fixture.repository();
    let db = MiiDatabase::open(repo.clone(), 0).unwrap();
    let mut metadata = db.session(0);
    assert_eq!(
        db.add(
            &mut metadata,
            StoreData::new(CoreData::default_mii(0), valid_id())
        )
        .unwrap(),
        0
    );
    let fs = repo.open_id(0, 0x8000000000000030, 0, false).unwrap();
    fs.delete_file("/MiiDatabase.dat").unwrap();
    fs.create_directory("/MiiDatabase.dat").unwrap();
    let mut host = Host::default();
    let mut database = database_session(db.clone(), true, true, &mut host);
    assert!(matches!(
        call(&mut database, &mut host, 15, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(db.count(&metadata, 1), 1);
    assert!(matches!(
        call(&mut database, &mut host, 20, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(db.count(&metadata, 1), 0);
    assert_eq!(reply(call(&mut database, &mut host, 20, &[])).data, [0]);
}
#[test]
fn create_id_entropy_rejects_excluded_signed_random_endpoint() {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&i64::MAX.to_le_bytes());
    assert!(super::data::create_id_from_words(bytes).is_none());
    bytes.fill(0);
    bytes[8..].copy_from_slice(&i64::MAX.to_le_bytes());
    assert!(super::data::create_id_from_words(bytes).is_none());
    let id = super::data::create_id_from_words([0; 16]).unwrap();
    assert!(super::data::valid_id(&id));
    assert_eq!(id[8], 0x80);
}
#[test]
fn random_all_selection_uses_gender_age_race_draw_order() {
    let mut all = super::random::MiiRandom::new(0);
    let mut explicit = super::random::MiiRandom::new(0);
    // The first three random draws choose male, normal age, and Asian race.
    assert_eq!(explicit.next() % 2, 0);
    assert_eq!(explicit.next() % 10, 7);
    assert_eq!(explicit.next() % 10, 2);
    assert_eq!(
        all.build(3, 2, 3).unwrap(),
        explicit.build(1, 0, 2).unwrap()
    );
}
#[test]
fn mii_mount_failure_returns_not_mounted_on_save() {
    let fixture = Fixture::new();
    let repo = fixture.repository();
    // A secondary save occupies the requested static ID but does not match the normal rank.
    repo.create(
        0,
        jinnxd_filesystem::SaveAttribute::new(0, [0, 0], 0x8000000000000030, 0, 1, 0),
        jinnxd_filesystem::ExtraData::default(),
    )
    .unwrap();
    let db = MiiDatabase::open(repo, 0).unwrap();
    let mut writer = db.session(0);
    assert_eq!(db.count(&writer, 1), 0);
    let result = db.add(
        &mut writer,
        StoreData::new(CoreData::default_mii(0), valid_id()),
    );
    assert_eq!(
        result,
        Err(jinnxd_filesystem::FsError::Horizon((6905 << 9) | 2))
    );
    assert_eq!(db.count(&writer, 1), 1);
}
