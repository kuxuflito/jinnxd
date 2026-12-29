use super::{constant, shader};
use jinnxd_vulkan::compute::*;
use shader::{CompilationInput, CompileOptions, ComputeState, HostCapabilities, StageCapture};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// Whether the module declares the Float64 capability.
pub(crate) fn declares_float64(words: &[u32]) -> bool {
    use rspirv::{
        dr::{Operand, load_words},
        spirv::Capability,
    };
    load_words(words)
        .unwrap()
        .capabilities
        .iter()
        .any(|instruction| instruction.operands[..] == [Operand::Capability(Capability::Float64)])
}

pub(crate) fn code(instructions: &[u64]) -> Vec<u64> {
    let mut words = Vec::new();
    for chunk in instructions.chunks(3) {
        words.push(0);
        words.extend(chunk);
    }
    words
}

pub(crate) fn input(
    host: HostCapabilities,
    instructions: &[u64],
    local: [u32; 3],
    memory: u32,
) -> CompilationInput {
    CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &code(instructions),
            &[],
            ComputeState {
                local_size: local,
                local_memory_bytes: memory,
                shared_memory_bytes: memory,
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
            address_translation: shader::AddressTranslation::Tables,
            task_stage: shader::TaskStage::Native,
        },
    )
    .unwrap()
}

pub(crate) fn validation(words: &[u32]) -> Result<(), String> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "production-{}-{}.spv",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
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
    .args(["--target-env", "vulkan1.3"])
    .arg(&path)
    .output()
    .expect("SPIRV_VAL required");
    if output.status.success() {
        std::fs::remove_file(&path).unwrap();
        Ok(())
    } else {
        Err(format!(
            "{} (module: {})",
            String::from_utf8_lossy(&output.stderr),
            path.display(),
        ))
    }
}

pub(crate) fn validate(words: &[u32]) {
    validation(words).unwrap();
}

pub(crate) fn drain(
    consumer: &mut ComputeConsumer,
    queue: &mut jinnxd_vulkan::Queue,
    count: usize,
) -> Vec<Vec<u32>> {
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut outputs = Vec::new();
    while outputs.len() < count {
        consumer.poll(queue).unwrap();
        while let Some(result) = consumer.take_completed() {
            assert!(
                matches!(result.status, OperationStatus::Complete),
                "{:?}",
                result.status
            );
            outputs.push(
                result.readbacks[0]
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
            );
        }
        assert!(Instant::now() < deadline, "compute completion watchdog");
        std::thread::yield_now();
    }
    outputs
}

pub(crate) fn dispatch(
    source: HostComputeSource,
    bindings: Vec<BufferBinding>,
    output: Arc<ComputeBuffer>,
) -> ComputeOp {
    ComputeOp::Dispatch(
        Dispatch::new(
            source,
            [1; 3],
            bindings,
            vec![ReadbackRange {
                size: output.size(),
                offset: 0,
                buffer: output,
            }],
        )
        .unwrap(),
    )
}
