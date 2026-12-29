use super::*;
use crate::system::settings::tests::{Memory, content, descriptor_call};
use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, Message, ServiceFault, ServiceProfile,
    ServiceSession,
};

fn service(initialized: bool) -> Arc<StaticTimeService> {
    let time = super::ipc_tests::state();
    let timezone = Arc::new(super::super::timezone_service::TimeZoneState::new(content()).unwrap());
    if initialized {
        timezone.initialize("UTC", &time).unwrap();
    }
    Arc::new(StaticTimeService {
        time,
        timezone,
        permissions: 0,
        glue: false,
        shared_handle: Mutex::new(None),
    })
}

fn snapshot_request(
    service: Arc<StaticTimeService>,
    command: u32,
    data: &[u8],
    output: bool,
) -> (DispatchOutcome, Memory) {
    let raw_end = 8 + (32 + data.len()).next_multiple_of(4);
    let mut wire = vec![0; raw_end + usize::from(output) * 8];
    wire[..4].copy_from_slice(&4u32.to_le_bytes());
    wire[4..8].copy_from_slice(
        &(((raw_end - 8) as u32 / 4) | if output { 3 << 10 } else { 0 }).to_le_bytes(),
    );
    wire[16..20].copy_from_slice(b"SFCI");
    wire[24..28].copy_from_slice(&command.to_le_bytes());
    wire[32..32 + data.len()].copy_from_slice(data);
    if output {
        wire[raw_end..].copy_from_slice(&(0x800u64 | (1u64 << 48)).to_le_bytes());
    }
    let message = Message::decode(&wire).unwrap();
    let backing = jinnxd_memory::GuestBacking::new(0x1000).unwrap();
    let mut space = jinnxd_memory::GuestAddressSpace::new(backing, 16).unwrap();
    space.map(0, 0, 0x1000).unwrap();
    space.fill(0, 0x1000, 0xa5).unwrap();
    let mut memory = Memory(space);
    let mut session = ServiceSession::new(
        service,
        ServiceProfile::Hle,
        BufferRange {
            address: 0x800,
            size: 0x100,
        },
        jinnxd_ipc::DomainPool::new(8, 2),
    );
    (
        session.dispatch(&message, CmifAlignment::MessageStart, &mut memory),
        memory,
    )
}

#[test]
fn snapshot_checks_pointer_before_context_and_timezone() {
    let (outcome, _) = snapshot_request(service(false), 401, &[7], false);
    assert!(matches!(
        outcome,
        DispatchOutcome::Fault(ServiceFault::MissingReplyPointer(0))
    ));
    let (outcome, _) = snapshot_request(service(false), 400, &[7], true);
    let DispatchOutcome::Reply(response) = outcome else {
        panic!("expected uninitialized timezone result")
    };
    assert_eq!(response.reply.result, UNINITIALIZED_CLOCK);
}

#[test]
fn snapshot_writes_calendar_and_network_fallback_to_short_list() {
    let service = service(true);
    let user = SystemClockContext {
        offset: 100,
        steady: SteadyClockTimePoint {
            seconds: 0,
            source_id: DEFAULT_SOURCE_ID,
        },
    };
    let network = SystemClockContext {
        offset: 900,
        steady: SteadyClockTimePoint {
            seconds: 0,
            source_id: [9; 16],
        },
    };
    let mut input = vec![7; 8];
    input.extend(user.encode());
    input.extend(network.encode());
    let (outcome, memory) = snapshot_request(service, 401, &input, true);
    let DispatchOutcome::Reply(response) = outcome else {
        panic!("expected snapshot")
    };
    assert_eq!(response.reply.result, 0);
    assert_eq!(response.pointers[0].size, 0xd0);
    let mut wire = [0; 0xd1];
    memory.0.read(0x800, &mut wire).unwrap();
    assert_eq!(SystemClockContext::decode(&wire[..32]).unwrap(), user);
    assert_eq!(SystemClockContext::decode(&wire[32..64]).unwrap(), network);
    assert_eq!(&wire[64..72], &100i64.to_le_bytes());
    assert_eq!(&wire[72..80], &0i64.to_le_bytes());
    assert_eq!(&wire[80..87], &[0xb2, 7, 1, 1, 0, 1, 40]);
    assert_eq!(&wire[88..95], &[0xb2, 7, 1, 1, 0, 0, 0]);
    assert_eq!(&wire[168..172], b"UTC\0");
    assert_eq!(&wire[204..209], &[1, 7, 0, 0, 0xa5]);
}

#[test]
fn snapshot_differences_use_offsets_and_network_fallback() {
    let mut a = [0; 0xd0];
    let mut b = [0; 0xd0];
    a[..8].copy_from_slice(&9i64.to_le_bytes());
    b[..8].copy_from_slice(&12i64.to_le_bytes());
    for (command, expected) in [(500, 3_000_000_000i64), (501, 0)] {
        let (outcome, _) = descriptor_call(
            service(true),
            command,
            &[],
            &[(0x100, 0xd0), (0x300, 0xd0)],
            &[],
            &[],
            &[(0x100, &a), (0x300, &b)],
        );
        let DispatchOutcome::Reply(response) = outcome else {
            panic!("expected difference")
        };
        assert_eq!(response.reply.data, expected.to_le_bytes());
    }
    a[204] = 1;
    b[204] = 1;
    let (outcome, _) = descriptor_call(
        service(true),
        500,
        &[],
        &[(0x100, 0xd0), (0x300, 0xd0)],
        &[],
        &[],
        &[(0x100, &a), (0x300, &b)],
    );
    let DispatchOutcome::Reply(response) = outcome else {
        panic!("expected zero automatic difference")
    };
    assert_eq!(response.reply.data, 0i64.to_le_bytes());
    b[152..168].fill(1);
    let (outcome, _) = descriptor_call(
        service(true),
        501,
        &[],
        &[(0x100, 0xd0), (0x300, 0xd0)],
        &[],
        &[],
        &[(0x100, &a), (0x300, &b)],
    );
    let DispatchOutcome::Reply(response) = outcome else {
        panic!("expected missing time")
    };
    assert_eq!(response.reply.result, (200 << 9) | 116);
    a[72..80].copy_from_slice(&1i64.to_le_bytes());
    b[72..80].copy_from_slice(&4i64.to_le_bytes());
    let (outcome, _) = descriptor_call(
        service(true),
        501,
        &[],
        &[(0x100, 0xd0), (0x300, 0xd0)],
        &[],
        &[],
        &[(0x100, &a), (0x300, &b)],
    );
    let DispatchOutcome::Reply(response) = outcome else {
        panic!("expected network fallback")
    };
    assert_eq!(response.reply.data, 3_000_000_000i64.to_le_bytes());
}
