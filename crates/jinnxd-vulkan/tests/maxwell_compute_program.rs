use jinnxd_shader::{
    CompilationInput, CompileOptions, ComputeState, HostCapabilities, Stage, StageCapture,
};
use jinnxd_vulkan::{
    Device, Instance,
    compute::{
        CompileLimits, CompileRejectReason, ComputeCompiler, Priority, ProgramSource, ProgramStatus,
    },
    graphics::*,
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/constant_capture.rs"]
mod constant;

fn input(
    host: HostCapabilities,
    local_size: [u32; 3],
    shared_memory_bytes: u32,
) -> CompilationInput {
    // Read guest CB0's address and scalar, square it, then store through that address.
    let instructions = [
        (0x1326 << 50) | 2 | (7 << 16),
        (0x1326 << 50) | 1 | (7 << 16) | (2 << 20),
        0x5c68_0000_0017_0104,
        (0x3bb6 << 50) | (4 << 48) | 4 | (2 << 8) | (7 << 16),
        0xe300_0000_0007_000f,
    ];
    let words = instructions
        .chunks(3)
        .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied()))
        .collect::<Vec<_>>();
    CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &[],
            ComputeState {
                local_size,
                local_memory_bytes: 0,
                shared_memory_bytes,
            },
            constant::resources(1),
        )
        .unwrap(),
        host,
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap()
}
fn ready(ticket: &jinnxd_vulkan::compute::ProgramCompileTicket) -> Arc<ShaderProgram> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match ticket.poll() {
            ProgramStatus::Ready(program) => return program,
            ProgramStatus::Pending => {}
            status => panic!("{status:?}"),
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn compute_program_keeps_discovered_metadata_after_shutdown() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let source =
        ProgramSource::guest(input(device.capabilities().shader_host(), [1; 3], 0)).unwrap();
    let first = compiler
        .try_prepare_program(source.clone(), Priority::Demand)
        .unwrap();
    let program = ready(&first);
    let cached = compiler
        .try_prepare_program(source, Priority::Demand)
        .unwrap();
    assert!(Arc::ptr_eq(&program, &ready(&cached)));
    compiler.shutdown();
    assert_eq!(program.local_size(), Some([1; 3]));
    let metadata = program.guest_metadata(Stage::Compute).unwrap();
    assert_eq!(metadata.constant_buffers[0].slot, 0);
    assert!(metadata.storage_buffers[0].write);
    // The support buffer, which every program declares, and the two buffers.
    assert_eq!(program.layout().descriptors.len(), 3);
    drop((program, first, cached, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn compute_admission_checks_limits_and_host_identity() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let host = device.capabilities().shader_host();
    let limits = device.limits();
    let mut wrong_host = host;
    wrong_host.shader_float64 = !wrong_host.shader_float64;
    // Guest programs this host cannot build fail without a worker run, and
    // the caller skips their dispatches.
    for capture in [
        input(host, [limits.max_compute_work_group_size[0] + 1, 1, 1], 0),
        input(host, [limits.max_compute_work_group_invocations, 2, 1], 0),
        input(host, [0, 1, 1], 0),
        input(host, [1; 3], limits.max_compute_shared_memory_size + 1),
    ] {
        let source = ProgramSource::guest(capture).unwrap();
        let ticket = compiler
            .try_prepare_program(source, Priority::Demand)
            .unwrap();
        assert!(matches!(ticket.poll(), ProgramStatus::Failed(_)));
    }
    // A capture for another host is a caller error.
    let source = ProgramSource::guest(input(wrong_host, [1; 3], 0)).unwrap();
    let rejected = compiler
        .try_prepare_program(source.clone(), Priority::Demand)
        .unwrap_err();
    assert_eq!(rejected.reason, CompileRejectReason::InvalidInput);
    assert_eq!(rejected.source, source);
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn compute_program_cancellation_retries_on_shared_queue() {
    use jinnxd_vulkan::fault::ComputeBuildGate;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(
        device.clone(),
        CompileLimits {
            max_pending_shaders: 1,
            max_cached_shaders: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let source =
        ProgramSource::guest(input(device.capabilities().shader_host(), [1; 3], 0)).unwrap();
    let gate = ComputeBuildGate::arm();
    let first = compiler
        .try_prepare_program(source.clone(), Priority::Demand)
        .unwrap();
    gate.wait_entered(1);
    let joined = compiler
        .try_prepare_program(source.clone(), Priority::Demand)
        .unwrap();
    assert!(matches!(joined.poll(), ProgramStatus::Pending));
    assert!(compiler.cancel_program_shared(&joined));
    assert!(matches!(first.poll(), ProgramStatus::Cancelled));
    gate.release(0);
    drop(gate);
    let deadline = Instant::now() + Duration::from_secs(20);
    let retry = loop {
        match compiler.try_prepare_program(source.clone(), Priority::Demand) {
            Ok(ticket) if matches!(ticket.poll(), ProgramStatus::Cancelled) => {}
            Ok(ticket) => break ticket,
            Err(rejected) => panic!("demand program refused: {:?}", rejected.reason),
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    };
    let program = ready(&retry);
    compiler.shutdown();
    drop((
        program, first, joined, retry, compiler, queue, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

static WARNINGS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
struct WarningLog;
impl log::Log for WarningLog {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.target() == "Gpu" && metadata.level() == log::Level::Warn
    }
    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            WARNINGS.lock().unwrap().push(record.args().to_string());
        }
    }
    fn flush(&self) {}
}
static WARNING_LOG: WarningLog = WarningLog;

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn translator_warnings_are_logged_with_the_shader_prefix() {
    // An LDC with the invalid size 7 lowers to nothing and a translator
    // warning, logged with the prefix "Shader translator: ".
    log::set_logger(&WARNING_LOG).unwrap();
    log::set_max_level(log::LevelFilter::Warn);
    let instance = Instance::new(&[], true).unwrap();
    let (device, _queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let invalid_ldc = 0xef90_0000_0000_0000 | (7 << 48) | 6 | (255 << 8) | (7 << 16);
    let words = [0, invalid_ldc, 0xe300_0000_0007_000f];
    let input = CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            constant::resources(1),
        )
        .unwrap(),
        device.capabilities().shader_host(),
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    let ticket = compiler
        .try_prepare_program(ProgramSource::guest(input).unwrap(), Priority::Demand)
        .unwrap();
    ready(&ticket);
    compiler.shutdown();
    let translator: Vec<_> = WARNINGS
        .lock()
        .unwrap()
        .iter()
        .filter(|message| message.starts_with("Shader translator: "))
        .cloned()
        .collect();
    assert_eq!(translator, ["Shader translator: Invalid LDC size: 7."]);
}
