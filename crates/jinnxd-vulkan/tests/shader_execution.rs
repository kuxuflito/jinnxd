use jinnxd_vulkan::{Device, Instance, compute::*};
use std::time::{Duration, Instant};

#[test]
#[ignore = "requires Vulkan shader objects, Khronos validation and spirv-val"]
fn sparse_uniform_and_storage_sets_preserve_ranges_and_contents() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let mut consumer = ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
    let uniform = consumer.create_buffer(&11u32.to_le_bytes()).unwrap();
    let output = consumer.create_buffer(&[0; 256]).unwrap();
    let layout = ComputeLayout::new(vec![
        BufferDeclaration {
            set: 1,
            binding: 5,
            kind: BufferKind::Uniform,
            access: BufferAccess::Read,
            min_size: 4,
        },
        BufferDeclaration {
            set: 3,
            binding: 7,
            kind: BufferKind::Storage,
            access: BufferAccess::Write,
            min_size: 1,
        },
    ])
    .unwrap();
    let bytes = include_bytes!("../shaders/compute-uniform.spv");
    let words: Box<[u32]> = bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    // SAFETY: the uniform load uses its declared four-byte minimum. All output accesses
    // check OpArrayLength and use only x when y=z=0, so dispatches cannot race.
    let source = unsafe { HostComputeSource::new(words, [1; 3], layout) }.unwrap();
    let dispatch = |uniform_size| {
        Dispatch::new(
            source.clone(),
            [80, 2, 2],
            vec![
                BufferBinding {
                    set: 1,
                    binding: 5,
                    buffer: uniform.clone(),
                    offset: 0,
                    size: uniform_size,
                },
                BufferBinding {
                    set: 3,
                    binding: 7,
                    buffer: output.clone(),
                    offset: 0,
                    size: 256,
                },
            ],
            vec![
                ReadbackRange {
                    buffer: output.clone(),
                    offset: 0,
                    size: 256,
                },
                ReadbackRange {
                    buffer: uniform.clone(),
                    offset: 0,
                    size: 4,
                },
            ],
        )
        .unwrap()
    };
    let rejected = consumer
        .try_push(ComputeOp::Dispatch(dispatch(1)))
        .unwrap_err();
    assert_eq!(rejected.reason, OpRejectReason::InvalidInput);
    let id = consumer.try_push(ComputeOp::Dispatch(dispatch(4))).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let result = loop {
        consumer.poll(&mut queue).unwrap();
        if let Some(result) = consumer.take_completed() {
            break result;
        }
        assert!(
            Instant::now() < deadline,
            "sparse descriptor completion watchdog"
        );
        std::thread::yield_now();
    };
    assert_eq!(result.id, id);
    assert!(matches!(result.status, OperationStatus::Complete));
    let values: Vec<_> = result.readbacks[0]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    assert_eq!(values, (0..64).map(|i| i * 3 + 11).collect::<Vec<u32>>());
    assert_eq!(&*result.readbacks[1], &11u32.to_le_bytes());
    consumer.shutdown(&mut queue).unwrap();
    drop((consumer, uniform, output, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
