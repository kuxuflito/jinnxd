use super::receiver_fixture::{Receiver, session};
use super::*;
use jinnxd_audio::result::INVALID_UPDATE_INFO;
use jinnxd_ipc::DispatchOutcome;
use jinnxd_kernel::{PageState, Permission, RetainedProcessMemory};
use jinnxd_memory::GuestMemory;

fn rev5_configuration() -> [u8; 52] {
    let mut config = [0; 52];
    for (offset, value) in [(0, 48_000u32), (4, 240), (8, 2), (16, 1), (20, 1)] {
        config[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    config[48..].copy_from_slice(b"REV5");
    config
}
fn renderer(receiver: &Receiver) -> (Arc<RendererRuntime>, jinnxd_ipc::ServiceSession) {
    renderer_with(receiver, &rev5_configuration())
}
fn renderer_with(
    receiver: &Receiver,
    config: &[u8],
) -> (Arc<RendererRuntime>, jinnxd_ipc::ServiceSession) {
    let config = RendererConfiguration::parse(config).unwrap();
    let runtime = RendererRuntime::with_control(
        &receiver.server,
        Arc::new(|_| panic!("buffer dispatch does not start playback")),
        DeviceChannels::Stereo,
        Arc::default(),
        monotonic_renderer_ticks(jinnxd_content::GuestTarget::Nx1),
    )
    .unwrap();
    let id = runtime.acquire().unwrap();
    let object = Arc::new(RendererSession::new(
        id,
        &runtime,
        &receiver.server,
        runtime
            .open_graph(config, RendererPlatform::Switch, config.work_buffer_size())
            .unwrap(),
        receiver.memory.clone(),
        0,
        receiver
            .server
            .export_process(receiver.process.clone())
            .unwrap(),
    ));
    (runtime, session(object))
}
fn decode(value: &serde_json::Value) -> Vec<u8> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|byte| byte.as_u64().unwrap() as u8)
        .collect()
}
fn reference(name: &str) -> serde_json::Value {
    include_str!("../../../../../tests/fixtures/audio-renderer-buffers.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|record| record["test"] == name)
        .unwrap()
}
fn empty_request() -> Vec<u8> {
    let record = include_str!("../../../../../tests/fixtures/audio-renderer.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|record| {
            record["kind"] == "update" && record["revision"] == 5 && record["test"] == "empty"
        })
        .unwrap();
    decode(&record["input"])
}
fn remap(memory: &RetainedProcessMemory, target: u64, source: u64) {
    let old = memory.resolve_pages(target, 4096).unwrap();
    let pages = memory.resolve_pages(source, 4096).unwrap();
    memory.unmap_pages(target, &old, PageState::Heap).unwrap();
    memory
        .map_pages(target, &pages, PageState::Heap, Permission::ReadWrite)
        .unwrap();
}
fn aliases(receiver: &Receiver, fragmented: bool) -> (u64, u64) {
    let output = receiver.heap + 0x4000;
    let performance = receiver.heap + 0x8000;
    if fragmented {
        remap(&receiver.memory, output + 4096, receiver.heap + 0xd000);
    }
    remap(&receiver.memory, performance, output);
    remap(&receiver.memory, performance + 4096, output + 4096);
    receiver.memory.write(output, &[0xa5; 8192]).unwrap();
    (output, performance)
}
fn assert_output(receiver: &Receiver, output: u64, reference: &serde_json::Value) {
    let mut actual = vec![0; 8192];
    receiver.memory.read(output, &mut actual).unwrap();
    let expected = decode(&reference["output"]);
    assert!(
        actual == expected,
        "{}: first differing byte {:?}",
        reference["test"],
        actual.iter().zip(&expected).position(|(a, b)| a != b)
    );
}
#[test]
fn renderer_input_failure_preserves_output() {
    for (fragmented, name) in [
        (false, "direct-input-acquisition-fault"),
        (true, "fragmented-input-acquisition-fault"),
    ] {
        let mut receiver = Receiver::new();
        let (runtime, mut renderer) = renderer(&receiver);
        let (output, performance) = aliases(&receiver, fragmented);
        let input = receiver.heap + 0x200000;
        assert!(matches!(
            receiver.dispatch(
                &mut renderer,
                4,
                &[],
                &[],
                &[(input, 80)],
                &[(output, 8192), (performance, 8192)]
            ),
            DispatchOutcome::Fault(_)
        ));
        assert_output(&receiver, output, &reference(name));
        renderer.close().unwrap();
        runtime.shutdown().unwrap();
    }
}
#[test]
fn renderer_fault_commits_performance_before_output() {
    for (fragmented, name) in [
        (false, "direct-performance-alias-update-fault"),
        (true, "fragmented-performance-alias-update-fault"),
    ] {
        let mut receiver = Receiver::new();
        let (runtime, mut renderer) = renderer(&receiver);
        let (output, performance) = aliases(&receiver, fragmented);
        let input = receiver.heap + 0x1000;
        receiver.memory.write(input, &empty_request()).unwrap();
        assert!(matches!(
            receiver.dispatch(
                &mut renderer,
                4,
                &[],
                &[],
                &[(input, 64)],
                &[(output, 8192), (performance, 8192)]
            ),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        assert_output(&receiver, output, &reference(name));
        renderer.close().unwrap();
        runtime.shutdown().unwrap();
    }
}

#[test]
fn retained_input_reads_live_physical_bytes_after_virtual_remap() {
    for fragmented in [false, true] {
        let receiver = Receiver::new();
        let input = receiver.heap + 0x1000;
        let alias = receiver.heap + 0x8000;
        if fragmented {
            remap(&receiver.memory, input + 4096, receiver.heap + 0xd000);
        }
        remap(&receiver.memory, alias, input);
        remap(&receiver.memory, alias + 4096, input + 4096);
        receiver.memory.write(input, &[0x11; 8192]).unwrap();
        let sequence = receiver
            .server
            .acquire_read_only_sequence(input, 8192)
            .unwrap();
        assert!(sequence.is_contiguous(0, 64));
        assert_eq!(sequence.is_contiguous(4090, 64), !fragmented);
        remap(&receiver.memory, input, receiver.heap + 0xe000);
        remap(&receiver.memory, input + 4096, receiver.heap + 0xf000);
        receiver.memory.write(input, &[0x22; 8192]).unwrap();
        receiver.memory.write(alias + 4090, &[0x33; 64]).unwrap();
        let mut bytes = [0; 80];
        sequence.read(4082, &mut bytes).unwrap();
        assert_eq!(&bytes[..8], &[0x11; 8]);
        assert_eq!(&bytes[8..72], &[0x33; 64]);
        assert_eq!(&bytes[72..], &[0x11; 8]);
    }
}

#[test]
fn signed_length_conversion_faults_preserve_acquired_views() {
    for (phase, name) in [
        (0, "output-size-overflow"),
        (1, "performance-size-overflow"),
        (2, "input-size-overflow"),
    ] {
        let mut receiver = Receiver::new();
        let (runtime, mut renderer) = renderer(&receiver);
        let (output, performance) = aliases(&receiver, true);
        let input = receiver.heap + 0x1000;
        receiver.memory.write(input, &empty_request()).unwrap();
        let mut sizes = [8192, 8192, 80];
        sizes[phase] = 0x80000000;
        assert!(matches!(
            receiver.dispatch(
                &mut renderer,
                4,
                &[],
                &[],
                &[(input, sizes[2])],
                &[(output, sizes[0]), (performance, sizes[1])]
            ),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        assert_output(&receiver, output, &reference(name));
        assert_eq!(
            receiver.call(&mut renderer, 0, &[], &[], &[], &[]).data,
            48_000u32.to_le_bytes()
        );
        renderer.close().unwrap();
        runtime.shutdown().unwrap();
    }
}

#[test]
fn update_accepts_a_header_split_across_physical_pages() {
    // Output starts at header byte 36, inside the header's first physical
    // run. An owned header copy prevents aliased output writes from changing
    // the header while the request is parsed.
    let records: Vec<serde_json::Value> =
        include_str!("../../../../../tests/fixtures/audio-renderer-update-alias.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    let case = |phase: u64| {
        records
            .iter()
            .find(|record| {
                record["revision"] == 5
                    && record["test"] == "header-segmented-splitter"
                    && record["phase"] == phase
            })
            .unwrap()
    };
    let (split, contiguous) = (case(0), case(1));
    assert_eq!(split["result"], INVALID_UPDATE_INFO);

    let mut receiver = Receiver::new();
    let (runtime, mut renderer) = renderer_with(&receiver, &decode(&split["configuration"]));
    let first = receiver.heap + 0x1000;
    let second = first + 0x1000;
    // A second virtual view keeps the header's first page physically followed
    // by its original neighbour, so the output view stays direct.
    let output_view = receiver.heap + 0x8000;
    remap(&receiver.memory, output_view, first);
    remap(&receiver.memory, output_view + 0x1000, second);
    // The input's second page moves to a distant physical page, splitting the
    // header after byte 40.
    remap(&receiver.memory, second, receiver.heap + 0xd000);
    let input = second - 40;
    let request = decode(&split["input"]);
    receiver.memory.write(input, &request).unwrap();
    let output = output_view + 0x1000 - 40 + 36;
    let reply = receiver.call(
        &mut renderer,
        4,
        &[],
        &[],
        &[(input, request.len() as u64)],
        &[(output, 512), (0, 0)],
    );
    assert_eq!(reply.result, 0);
    let mut actual = vec![0; 512];
    receiver.memory.read(output, &mut actual).unwrap();
    assert_eq!(contiguous["result"], 0);
    assert_eq!(actual, decode(&contiguous["output"]));
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
}
#[test]
fn an_update_fault_fails_only_its_request() {
    // An unsent wave buffer for an 8-bit PCM voice fails this request.
    // The session keeps the sections already applied and answers later commands.
    let mut receiver = Receiver::new();
    let (runtime, mut renderer) = renderer(&receiver);
    let mut request = empty_request();
    let word = |offset: usize| {
        u32::from_le_bytes(request[offset..offset + 4].try_into().unwrap()) as usize
    };
    let voice = 64 + word(4) + word(8) + word(16);
    let clean = request.clone();
    // An in-use mono voice of format 1 with an unsent wave buffer.
    request[voice + 9] = 1;
    request[voice + 11] = 1;
    request[voice + 24] = 1;
    let input = receiver.heap + 0x1000;
    let output = receiver.heap + 0x4000;
    receiver.memory.write(input, &request).unwrap();
    let update = [(input, request.len() as u64)];
    let views = [(output, 8192), (0, 0)];
    match receiver.dispatch(&mut renderer, 4, &[], &[], &update, &views) {
        DispatchOutcome::Fault(ServiceFault::Native(error)) => assert!(matches!(
            error.downcast_ref::<RenderFault>(),
            Some(RenderFault::Unsupported("sample format"))
        )),
        _ => panic!("the update must fault"),
    }
    let reply = receiver.call(&mut renderer, 0, &[], &[], &[], &[]);
    assert_eq!(reply.result, 0);
    receiver.memory.write(input, &clean).unwrap();
    let reply = receiver.call(&mut renderer, 4, &[], &[], &update, &views);
    assert_eq!(reply.result, 0);
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
}
#[test]
fn view_access_faults_reach_the_service_unchanged() {
    let faults = buffers::ViewFaults::default();
    let access = faults.record(ServiceFault::Host(0xCA01));
    assert!(matches!(
        faults.service_fault(access),
        ServiceFault::Host(0xCA01)
    ));
    // Faults raised by the renderer itself keep their own error.
    match faults.service_fault(RenderFault::InputRange) {
        ServiceFault::Native(error) => assert!(matches!(
            error.downcast_ref::<RenderFault>(),
            Some(RenderFault::InputRange)
        )),
        _ => panic!("renderer faults are native"),
    }
}
