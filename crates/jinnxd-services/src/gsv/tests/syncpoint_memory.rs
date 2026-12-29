//! Command 204's syncpoint memory, read the way nn::syncpt reads it.
use super::video::Fixture;
use jinnxd_kernel::{Permission, TransferMemory};
use jinnxd_memory::GuestMemory;
use std::sync::Arc;

/// Where the fixture's heap holds the client's two memories.
const WRITABLE: u64 = 0x100000;
const READ_ONLY: u64 = 0x101000;
/// More syncpoints than the GPU has, so the last ones read as invalid.
const COUNT: u32 = 256;
const INVALID_ID: u32 = 200;

fn request(version: u32) -> Vec<u8> {
    [
        &version.to_le_bytes()[..],
        &COUNT.to_le_bytes(),
        &0x1000u64.to_le_bytes(),
        &0x2000u64.to_le_bytes(),
    ]
    .concat()
}

/// The client's two transfer memories as server handles, `base` bytes into
/// the heap beyond the usual place; pages already transferred cannot be
/// transferred again.
fn memories(f: &Fixture, base: u64) -> [u32; 2] {
    let heap = f.receiver.heap + base;
    [
        (WRITABLE, 0x1000, Permission::ReadWrite),
        (READ_ONLY, 0x2000, Permission::Read),
    ]
    .map(|(offset, size, permission)| {
        let memory =
            TransferMemory::new(f.receiver.memory.clone(), heap + offset, size, permission)
                .unwrap();
        f.receiver
            .server
            .export_transfer_memory(Arc::new(memory))
            .unwrap()
    })
}

fn word(f: &Fixture, offset: u64) -> u64 {
    let mut bytes = [0; 8];
    f.receiver
        .memory
        .read(f.receiver.heap + offset, &mut bytes)
        .unwrap();
    u64::from_le_bytes(bytes)
}

// The memory's header, a request through the client's event and its
// acknowledgement are the contract nn::syncpt reads syncpoints through; a
// refused attachment leaves no handle behind.
#[test]
fn syncpoint_memory_answers_requests_and_refusals_close_handles() {
    let mut f = Fixture::new();
    let refused = memories(&f, 0x10000);
    assert!(f.supervisor_fails_with(204, &request(2), &refused));
    for handle in refused {
        assert!(
            f.receiver
                .server
                .transfer_memory_from_handle(handle)
                .is_none()
        );
    }

    let reply = f.supervisor(204, &request(1), &memories(&f, 0));
    let [request_event, acknowledge_event] = reply.copy_handles[..] else {
        panic!("204 replies with two events");
    };
    let header = [0, 8, 0x10, 0x18].map(|offset| word(&f, READ_ONLY + offset));
    // Version 1, base 0, the count, values at 0x40; request summary 0 and
    // acknowledge summary 0x1040; request bits 0x100, acknowledge bits 0x1100.
    assert_eq!(
        header,
        [
            1,
            u64::from(COUNT) | 0x40 << 32,
            0x1040 << 32,
            0x100 | 0x1100 << 32,
        ]
    );

    // Arm syncpoint 0 and the invalid one, as the client does.
    for (word_index, bit) in [(0, 1u64), (INVALID_ID / 64, 1 << (INVALID_ID % 64))] {
        let offset = WRITABLE + 0x100 + u64::from(word_index) * 8;
        let armed = word(&f, offset) | bit;
        f.receiver
            .memory
            .write(f.receiver.heap + offset, &armed.to_le_bytes())
            .unwrap();
    }
    let summary = 1u64 | 1 << (INVALID_ID / 64);
    f.receiver
        .memory
        .write(f.receiver.heap + WRITABLE, &summary.to_le_bytes())
        .unwrap();
    let server = f.receiver.server.clone();
    // The server waits on the request event once its HLE worker starts.
    let _callback = f.receiver.thread.enter_callback();
    server.startup_hle(&mut f.receiver.thread).unwrap();
    server
        .writable_event_from_handle(request_event)
        .unwrap()
        .signal();
    // Serve what the worker would select: the wake event, which registering
    // signals, and the request event.
    let ready: Vec<_> = server
        .wait_handles()
        .unwrap()
        .into_iter()
        .map(|(handle, _)| handle)
        .filter(|&handle| {
            server
                .readable_event_from_handle(handle)
                .is_some_and(|event| event.is_signaled())
        })
        .collect();
    assert_eq!(ready.len(), 2, "the wake and request events are ready");
    for handle in ready {
        server.process_ready(handle).unwrap();
    }

    let acknowledge = server
        .readable_event_from_handle(acknowledge_event)
        .unwrap();
    assert!(acknowledge.is_signaled());
    assert_eq!(word(&f, READ_ONLY + 0x1100), 1);
    assert_eq!(
        word(&f, READ_ONLY + 0x1100 + u64::from(INVALID_ID / 64) * 8),
        1 << (INVALID_ID % 64)
    );
    assert_eq!(word(&f, READ_ONLY + 0x1040), summary);
    assert_eq!(word(&f, READ_ONLY + 0x40), 0);
    assert_eq!(
        word(&f, READ_ONLY + 0x40 + u64::from(INVALID_ID) * 8),
        u64::MAX
    );
}
