#[path = "support/compute.rs"]
mod support;
use jinnxd_vulkan::compute::*;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn ready(ticket: &CompileTicket) -> Arc<ComputeShader> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match ticket.poll() {
            ShaderStatus::Ready(p) => return p,
            ShaderStatus::Pending => {
                assert!(Instant::now() < deadline, "native compiler watchdog");
                std::thread::yield_now();
            }
            status => panic!("native compilation failed: {status:?}"),
        }
    }
}
fn validate(words: &[u32]) {
    let path =
        std::env::temp_dir().join(format!("jinnxd-native-compute-{}.spv", std::process::id()));
    std::fs::write(
        &path,
        words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let output = std::process::Command::new(
        std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into()),
    )
    .args(["--target-env", "vulkan1.1"])
    .arg(&path)
    .output()
    .expect("spirv-val required");
    std::fs::remove_file(path).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
#[test]
#[ignore = "requires X11 display, validation layers and spirv-val"]
fn host_sources_create_shaders() {
    support::with_presenter(|_presenter, _queue, device| {
        let mut compiler = ComputeCompiler::new(
            device.clone(),
            CompileLimits {
                workers: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let bytes = include_bytes!("../../jinnxd-vulkan/shaders/compute-write.spv");
        let words: Box<[u32]> = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        validate(&words);
        let layout = ComputeLayout::new(vec![BufferDeclaration {
            min_size: 1,
            set: 0,
            kind: BufferKind::Storage,
            binding: 0,
            access: BufferAccess::Write,
        }])
        .unwrap();
        // SAFETY: the repository-owned module uses only Shader capability and logical
        // addressing. Its sole write checks GlobalInvocationId.x < OpArrayLength;
        // y=z=0 prevents duplicate writers in multidimensional dispatches.
        // It has no reads, physical addresses, or other resources, for any groups.
        let source = unsafe { HostComputeSource::new(words, [1; 3], layout) }.unwrap();
        let first = compiler
            .try_compile(source.clone(), Priority::Demand)
            .unwrap();
        let shader = ready(&first);
        let cached = compiler.try_compile(source, Priority::Demand).unwrap();
        assert!(Arc::ptr_eq(&shader, &ready(&cached)));
        compiler.shutdown();
    });
}
