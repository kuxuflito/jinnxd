use super::*;
use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, Message, ServiceFault, ServiceHost,
    ServiceProfile, ServiceSession, SessionExport,
};

pub(crate) struct Memory(pub(crate) jinnxd_memory::GuestAddressSpace);
impl ServiceHost for Memory {
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        self.0.read(address, output).map_err(|_| 1)
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        self.0.write(address, input).map_err(|_| 1)
    }
    fn export_session(&mut self, _: ServiceSession, _: SessionExport) -> Result<u32, ServiceFault> {
        panic!("settings returns no child sessions")
    }
}
pub(crate) fn call(service: Arc<dyn Service>, command: u32, data: &[u8]) -> ServiceReply {
    let mut wire = vec![0u8; 8 + (32 + data.len()).next_multiple_of(4)];
    wire[..4].copy_from_slice(&4u32.to_le_bytes());
    let raw_words = (wire.len() as u32 - 8) / 4;
    wire[4..8].copy_from_slice(&raw_words.to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    wire[24..28].copy_from_slice(&command.to_le_bytes());
    wire[32..32 + data.len()].copy_from_slice(data);
    let message = Message::decode(&wire).unwrap();
    let backing = jinnxd_memory::GuestBacking::new(0x1000).unwrap();
    let mut address_space = jinnxd_memory::GuestAddressSpace::new(backing, 16).unwrap();
    address_space.map(0, 0, 0x1000).unwrap();
    let mut memory = Memory(address_space);
    let mut session = ServiceSession::new(
        service,
        ServiceProfile::Hle,
        BufferRange {
            address: 0,
            size: 0,
        },
        jinnxd_ipc::DomainPool::new(8, 2),
    );
    let DispatchOutcome::Reply(response) =
        session.dispatch(&message, CmifAlignment::AbsoluteAddress(0), &mut memory)
    else {
        panic!("expected CMIF reply")
    };
    response.reply
}
#[test]
fn language_commands_keep_extended_table_and_invalid_indices() {
    let service = Arc::new(SettingsService {
        state: Arc::new(RwLock::new(SettingsState::default())),
        system: false,
    });
    assert_eq!(call(service.clone(), 3, &[]).data, 15u32.to_le_bytes());
    assert_eq!(call(service.clone(), 6, &[]).data, 20u32.to_le_bytes());
    assert_eq!(
        call(service.clone(), 2, &19u32.to_le_bytes()).data,
        i64::from_le_bytes([b't', b'h', 0, 0, 0, 0, 0, 0]).to_le_bytes()
    );
    assert_eq!(
        call(service.clone(), 2, &20u32.to_le_bytes()).result,
        (625 << 9) | 105
    );
    assert_eq!(
        call(service, 2, &u32::MAX.to_le_bytes()).result,
        (625 << 9) | 105
    );
}
#[test]
fn invalid_region_falls_back_to_usa() {
    let state = Arc::new(RwLock::new(SettingsState {
        region: 99,
        ..SettingsState::default()
    }));
    let service = Arc::new(SettingsService {
        state,
        system: false,
    });
    assert_eq!(call(service, 4, &[]).data, 1u32.to_le_bytes());
}

#[test]
fn nx_lookup_preserves_typed_network_and_clock_settings() {
    assert_eq!(
        setting("nsd", "environment_identifier"),
        Some(SettingValue::String("lp1"))
    );
    assert_eq!(setting("nsd", "test_mode"), Some(SettingValue::Bool(false)));
    assert_eq!(
        setting("time", "standard_network_clock_sufficient_accuracy_minutes"),
        Some(SettingValue::Int(43200))
    );
    assert_eq!(setting("does_not_exist", "value"), None);
}

fn buffered_call(
    command: u32,
    b: Option<(u64, u64)>,
    c: Option<(u64, u16)>,
) -> (DispatchOutcome, Memory) {
    let raw_offset = 8 + usize::from(b.is_some()) * 12;
    let raw_end = raw_offset + 32;
    let mut wire = vec![0u8; raw_end + usize::from(c.is_some()) * 8];
    wire[..4].copy_from_slice(&(4u32 | if b.is_some() { 1 << 24 } else { 0 }).to_le_bytes());
    wire[4..8].copy_from_slice(&(8u32 | if c.is_some() { 3 << 10 } else { 0 }).to_le_bytes());
    if let Some((address, size)) = b {
        wire[8..12].copy_from_slice(&(size as u32).to_le_bytes());
        wire[12..16].copy_from_slice(&(address as u32).to_le_bytes());
        let high = ((size >> 32) as u32) << 24
            | ((address >> 32) as u32 & 15) << 28
            | ((address >> 36) as u32 & 7) << 2;
        wire[16..20].copy_from_slice(&high.to_le_bytes());
    }
    let start = raw_offset.next_multiple_of(16);
    wire[start..start + 4].copy_from_slice(b"SFCI");
    wire[start + 8..start + 12].copy_from_slice(&command.to_le_bytes());
    if let Some((address, size)) = c {
        wire[raw_end..raw_end + 8]
            .copy_from_slice(&(address | u64::from(size) << 48).to_le_bytes());
    }
    let message = Message::decode(&wire).unwrap();
    let backing = jinnxd_memory::GuestBacking::new(0x1000).unwrap();
    let mut space = jinnxd_memory::GuestAddressSpace::new(backing, 16).unwrap();
    space.map(0, 0, 0x1000).unwrap();
    space.fill(0, 0x1000, 0xa5).unwrap();
    let mut memory = Memory(space);
    let service = Arc::new(SettingsService {
        state: Arc::new(RwLock::new(SettingsState::default())),
        system: false,
    });
    let mut session = ServiceSession::new(
        service,
        ServiceProfile::Hle,
        BufferRange {
            address: 0x300,
            size: 0x100,
        },
        jinnxd_ipc::DomainPool::new(8, 2),
    );
    let outcome = session.dispatch(&message, CmifAlignment::AbsoluteAddress(0), &mut memory);
    (outcome, memory)
}
#[test]
fn language_lists_distinguish_map_alias_and_receive_list() {
    for (command, written, untouched, count) in [(1, 0x300, 0x100, 3i32), (5, 0x100, 0x300, 2)] {
        let (outcome, memory) = buffered_call(command, Some((0x100, 20)), Some((0x300, 24)));
        let DispatchOutcome::Reply(response) = outcome else {
            panic!("expected buffer reply")
        };
        assert_eq!(response.reply.data, count.to_le_bytes());
        let mut bytes = [0; 8];
        memory.0.read(written, &mut bytes).unwrap();
        assert_eq!(bytes, [b'j', b'a', 0, 0, 0, 0, 0, 0]);
        memory.0.read(untouched, &mut bytes).unwrap();
        assert_eq!(bytes, [0xa5; 8]);
        memory
            .0
            .read(written + count as u64 * 8, &mut bytes[..4])
            .unwrap();
        assert_eq!(&bytes[..4], &[0xa5; 4]);
    }
}
#[test]
fn language_missing_descriptors_and_unmapped_output_fault() {
    assert!(matches!(
        buffered_call(1, None, None).0,
        DispatchOutcome::Fault(_)
    ));
    assert!(matches!(
        buffered_call(5, None, None).0,
        DispatchOutcome::Fault(_)
    ));
    assert!(matches!(
        buffered_call(5, Some((0x2000, 8)), None).0,
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
}
#[test]
fn oversized_language_buffer_casts_count_before_limit() {
    let (outcome, memory) = buffered_call(5, Some((0x100, 0x400000000)), None);
    let DispatchOutcome::Reply(response) = outcome else {
        panic!("expected count reply")
    };
    assert_eq!(response.reply.data, i32::MIN.to_le_bytes());
    let mut bytes = [0; 8];
    memory.0.read(0x100, &mut bytes).unwrap();
    assert_eq!(bytes, [0xa5; 8]);
}

#[test]
fn review_language_write_fault_keeps_earlier_elements() {
    let (outcome, memory) = buffered_call(5, Some((0xff8, 16)), None);
    assert!(matches!(
        outcome,
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    let mut bytes = [0; 8];
    memory.0.read(0xff8, &mut bytes).unwrap();
    assert_eq!(bytes, [b'j', b'a', 0, 0, 0, 0, 0, 0]);
}

fn system_service() -> Arc<SystemSettingsService> {
    Arc::new(SystemSettingsService {
        state: Arc::new(RwLock::new(SettingsState::default())),
        firmware_data: [0; 0x100],
    })
}

pub(crate) fn content() -> Arc<crate::filesystem::ContentAccess> {
    let root = std::env::var_os("TMPDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("system-empty-catalog");
    Arc::new(crate::filesystem::ContentAccess::new(
        Arc::new(std::sync::Mutex::new(
            jinnxd_catalog::InstalledCatalog::new(&root).unwrap(),
        )),
        Arc::new(RwLock::new(jinnxd_content::keys::KeySet::default())),
        jinnxd_catalog::LaunchOptions::default(),
    ))
}
#[test]
fn system_theme_shares_boot_state_and_keeps_raw_values() {
    let service = system_service();
    assert_eq!(
        call(service.clone(), 24, &(-123i32).to_le_bytes()).result,
        0
    );
    assert_eq!(call(service.clone(), 23, &[]).data, (-123i32).to_le_bytes());
    assert_eq!(service.state.read().unwrap().theme_color, -123);
    assert_eq!(call(service.clone(), 60, &[]).data, vec![1]);
    assert_eq!(call(service.clone(), 62, &[]).data, vec![0]);
    assert_eq!(call(service.clone(), 68, &[]).data, b"RYU00000000000");
    assert_eq!(
        call(service, 90, &[]).data,
        crate::application::mii::MII_AUTHOR_ID
    );
}
pub(crate) fn descriptor_call(
    service: Arc<dyn Service>,
    command: u32,
    data: &[u8],
    pointers: &[(u32, u16)],
    send: &[(u32, u32)],
    receive: &[(u32, u32)],
    contents: &[(u64, &[u8])],
) -> (DispatchOutcome, Memory) {
    let descriptor_end = 8 + pointers.len() * 8 + (send.len() + receive.len()) * 12;
    let raw_start = descriptor_end.next_multiple_of(16);
    let end = (raw_start + 16 + data.len() + 16).next_multiple_of(4);
    let mut bytes = vec![0; end];
    let header = 4
        | ((pointers.len() as u32) << 16)
        | ((send.len() as u32) << 20)
        | ((receive.len() as u32) << 24);
    bytes[..4].copy_from_slice(&header.to_le_bytes());
    bytes[4..8].copy_from_slice(&(((end - descriptor_end) / 4) as u32).to_le_bytes());
    let mut pos = 8;
    for &(address, size) in pointers {
        bytes[pos..pos + 4].copy_from_slice(&(u32::from(size) << 16).to_le_bytes());
        bytes[pos + 4..pos + 8].copy_from_slice(&address.to_le_bytes());
        pos += 8;
    }
    for &(address, size) in send.iter().chain(receive) {
        bytes[pos..pos + 4].copy_from_slice(&size.to_le_bytes());
        bytes[pos + 4..pos + 8].copy_from_slice(&address.to_le_bytes());
        pos += 12;
    }
    bytes[raw_start..raw_start + 4].copy_from_slice(b"SFCI");
    bytes[raw_start + 8..raw_start + 12].copy_from_slice(&command.to_le_bytes());
    bytes[raw_start + 16..raw_start + 16 + data.len()].copy_from_slice(data);
    let message = Message::decode(&bytes).unwrap();
    let backing = jinnxd_memory::GuestBacking::new(0x10000).unwrap();
    let mut space = jinnxd_memory::GuestAddressSpace::new(backing, 16).unwrap();
    space.map(0, 0, 0x10000).unwrap();
    space.fill(0, 0x10000, 0xa5).unwrap();
    for &(address, value) in contents {
        space.write(address, value).unwrap();
    }
    let mut memory = Memory(space);
    let mut session = ServiceSession::new(
        service,
        ServiceProfile::Hle,
        BufferRange {
            address: 0x300,
            size: 0x100,
        },
        jinnxd_ipc::DomainPool::new(8, 2),
    );
    let outcome = session.dispatch(&message, CmifAlignment::MessageStart, &mut memory);
    (outcome, memory)
}
fn system_descriptor_call(
    command: u32,
    data: &[u8],
    pointers: &[(u32, u16)],
    send: &[(u32, u32)],
    receive: &[(u32, u32)],
    contents: &[(u64, &[u8])],
) -> (DispatchOutcome, Memory) {
    descriptor_call(
        system_service(),
        command,
        data,
        pointers,
        send,
        receive,
        contents,
    )
}
#[test]
fn nx_value_keeps_short_integer_write_and_string_fault() {
    let (outcome, memory) = system_descriptor_call(
        38,
        &[],
        &[(0x100, 4), (0x110, 50)],
        &[],
        &[(0x200, 1)],
        &[
            (0x100, b"time"),
            (0x110, b"standard_network_clock_sufficient_accuracy_minutes"),
        ],
    );
    assert!(matches!(outcome, DispatchOutcome::Reply(_)));
    let mut value = [0; 5];
    memory.0.read(0x200, &mut value).unwrap();
    assert_eq!(&value[..4], &43200i32.to_le_bytes());
    assert_eq!(value[4], 0xa5);
    let (outcome, memory) = system_descriptor_call(
        38,
        &[],
        &[(0x100, 3), (0x110, 22)],
        &[],
        &[(0x200, 64)],
        &[(0x100, b"nsd"), (0x110, b"environment_identifier")],
    );
    assert!(matches!(
        outcome,
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let mut sentinel = [0; 4];
    memory.0.read(0x200, &mut sentinel).unwrap();
    assert_eq!(sentinel, [0xa5; 4]);
}
#[test]
fn nickname_ignores_size_and_checks_null_before_write() {
    let (outcome, memory) = system_descriptor_call(77, &[], &[], &[], &[(0x200, 1)], &[]);
    assert!(matches!(outcome, DispatchOutcome::Reply(_)));
    let mut name = [0; 16];
    memory.0.read(0x200, &mut name).unwrap();
    assert_eq!(&name, b"jinnxd's Switch\0");
    let (outcome, _) = system_descriptor_call(77, &[], &[], &[], &[(0, 0x80)], &[]);
    let DispatchOutcome::Reply(reply) = outcome else {
        panic!("expected nickname guest error")
    };
    assert_eq!(reply.reply.result, (808 << 9) | 105);
}

#[test]
fn keyboard_v1_changes_default_layout_and_writes_whole_table() {
    for (layout, command, first) in [(0, 7, 1), (0, 9, 7), (99, 7, 7)] {
        let service = Arc::new(SettingsService {
            state: Arc::new(RwLock::new(SettingsState {
                keyboard_layout: layout,
                ..SettingsState::default()
            })),
            system: false,
        });
        let (outcome, memory) =
            descriptor_call(service, command, &[], &[], &[], &[(0x800, 1)], &[]);
        assert!(matches!(outcome, DispatchOutcome::Reply(_)));
        let mut header = [0; 12];
        memory.0.read(0x800, &mut header).unwrap();
        assert_eq!(header, [first, 0, 0, 0, 7, 0, 0, 0, 0x88, 0, 0, 0]);
        let mut tail = [0; 4];
        memory.0.read(0x800 + 4092, &mut tail).unwrap();
        assert_eq!(tail, [0; 4]);
        memory.0.read(0x800 + 4096, &mut tail).unwrap();
        assert_eq!(tail, [0xa5; 4]);
    }
}
#[test]
fn us_keyboard_uses_uk_map_with_chinese_language_overrides() {
    for (language, marker, offset, value) in [
        (0, [1, 0, 0, 3], 348, [0xa3, 0]),
        (0x736e61482d687a, [1, 0, 0, 0], 64, [1, 0x10]),
        (0x746e61482d687a, [0x61, 0, 0, 0], 64, [1, 0x10]),
    ] {
        let service = Arc::new(SettingsService {
            state: Arc::new(RwLock::new(SettingsState {
                keyboard_layout: 1,
                language_code: language,
                ..SettingsState::default()
            })),
            system: false,
        });
        let (outcome, memory) = descriptor_call(service, 9, &[], &[], &[], &[(0x800, 4096)], &[]);
        assert!(matches!(outcome, DispatchOutcome::Reply(_)));
        let mut bytes = [0; 4];
        memory.0.read(0x800, &mut bytes).unwrap();
        assert_eq!(bytes, marker);
        memory.0.read(0x800 + offset, &mut bytes[..2]).unwrap();
        assert_eq!(bytes[..2], value);
    }
}

#[test]
fn nickname_ascii_replaces_each_utf16_unit() {
    let system = system_service();
    system.state.write().unwrap().nickname = "A😀B".into();
    let user = Arc::new(SettingsService {
        state: system.state.clone(),
        system: false,
    });
    for (service, command) in [
        (user as Arc<dyn Service>, 11),
        (system as Arc<dyn Service>, 77),
    ] {
        let (outcome, memory) =
            descriptor_call(service, command, &[], &[], &[], &[(0x800, 1)], &[]);
        assert!(matches!(outcome, DispatchOutcome::Reply(_)));
        let mut bytes = [0; 6];
        memory.0.read(0x800, &mut bytes).unwrap();
        assert_eq!(&bytes, b"A??B\0\xa5");
    }
}

pub(crate) fn short_scalar_call(
    service: Arc<dyn Service>,
    command: u32,
    data: &[u8],
) -> DispatchOutcome {
    assert_eq!(data.len() % 4, 0);
    let mut wire = vec![0; 32 + data.len()];
    wire[..4].copy_from_slice(&4u32.to_le_bytes());
    let words = ((wire.len() - 8) / 4) as u32;
    wire[4..8].copy_from_slice(&words.to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    wire[24..28].copy_from_slice(&command.to_le_bytes());
    wire[32..].copy_from_slice(data);
    let message = Message::decode(&wire).unwrap();
    let backing = jinnxd_memory::GuestBacking::new(0x1000).unwrap();
    let memory = jinnxd_memory::GuestAddressSpace::new(backing, 16).unwrap();
    let mut host = Memory(memory);
    let mut session = ServiceSession::new(
        service,
        ServiceProfile::Hle,
        BufferRange {
            address: 0,
            size: 0,
        },
        jinnxd_ipc::DomainPool::new(8, 2),
    );
    session.dispatch(&message, CmifAlignment::MessageStart, &mut host)
}
#[test]
fn language_scalar_fault_precedes_invalid_index() {
    let service = Arc::new(SettingsService {
        state: Arc::new(RwLock::new(SettingsState::default())),
        system: false,
    });
    assert!(matches!(
        short_scalar_call(service, 2, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}
