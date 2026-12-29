use jinnxd_vulkan::{Device, Instance, graphics::*};

/// Inserts `count` long OpString debug instructions after the execution mode,
/// growing the module without changing its behavior.
fn pad_with_debug_strings(words: &mut Vec<u32>, count: usize) {
    const OP_STRING: u32 = 7;
    const OP_EXECUTION_MODE: u32 = 16;
    // 64,999 literal words: 259,995 bytes of text and the terminating NUL.
    let literal = 64_999;
    let mut at = 5;
    loop {
        let opcode = words[at] & 0xffff;
        at += (words[at] >> 16) as usize;
        if opcode == OP_EXECUTION_MODE {
            break;
        }
    }
    let mut padding = Vec::new();
    for _ in 0..count {
        let id = words[3];
        words[3] += 1;
        padding.push(((2 + literal) << 16) as u32 | OP_STRING);
        padding.push(id);
        padding.extend(std::iter::repeat_n(
            u32::from_le_bytes(*b"aaaa"),
            literal - 1,
        ));
        padding.push(u32::from_le_bytes(*b"aaa\0"));
    }
    words.splice(at..at, padding);
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn emitted_spirv_larger_than_one_mebibyte_compiles() {
    use jinnxd_vulkan::compute::{
        BufferAccess, BufferDeclaration, BufferKind, CompileLimits, ComputeCompiler, ComputeLayout,
        HostComputeSource, Priority, ShaderStatus,
    };
    use std::time::{Duration, Instant};
    // Exercise a module above one mebibyte through native shader creation.
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let layout = ComputeLayout::new(vec![BufferDeclaration {
        set: 0,
        binding: 0,
        kind: BufferKind::Storage,
        access: BufferAccess::Write,
        min_size: 1,
    }])
    .unwrap();
    let mut words = include_bytes!("../shaders/compute-write.spv")
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect::<Vec<_>>();
    pad_with_debug_strings(&mut words, 5);
    assert!(words.len() * 4 > 1024 * 1024);
    // SAFETY: the write module bounds its stores by OpArrayLength and ignores
    // invocations outside y=z=0.
    let source = unsafe { HostComputeSource::new(words.into(), [1; 3], layout) }.unwrap();
    let ticket = compiler.try_compile(source, Priority::Demand).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let shader = loop {
        match ticket.poll() {
            ShaderStatus::Ready(shader) => break shader,
            ShaderStatus::Pending => {}
            status => panic!("unexpected compiler status: {status:?}"),
        }
        assert!(Instant::now() < deadline, "compute compilation watchdog");
        std::thread::yield_now();
    };
    let program = ShaderProgram::from_compute_shader(shader);
    drop(ticket);
    compiler.shutdown();
    drop(compiler);
    drop((program, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
