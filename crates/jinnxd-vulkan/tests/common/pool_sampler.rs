//! Pool-handle program preparation shared by separate-sampler metadata suites.
use super::capture;
use jinnxd_vulkan::{
    Device,
    compute::{ComputeCompiler, Priority, ProgramSource, ProgramStatus},
    graphics::*,
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

pub fn prepared(compiler: &ComputeCompiler, source: ProgramSource) -> Arc<ShaderProgram> {
    let ticket = compiler
        .try_prepare_program(source, Priority::Demand)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match ticket.poll() {
            ProgramStatus::Ready(program) => return program,
            ProgramStatus::Pending => assert!(Instant::now() < deadline),
            status => panic!("pool shader preparation: {status:?}"),
        }
        std::thread::yield_now();
    }
}

/// The recorded pool-handle sample program: the handle is loaded from
/// storage, so texture and sampler come from separate pool arrays. `dc` sets
/// the bindless TEX depth-compare bit (reference R7 = 0.0).
pub fn program(compiler: &ComputeCompiler, device: &Arc<Device>, dc: bool) -> Arc<ShaderProgram> {
    let mut record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-pool-handle-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "pool-handle-sample-debug")
            .unwrap();
    assert_eq!(record["input"]["words"][9], "de800020a0670104");
    if dc {
        record["input"]["words"][9] = format!("{:016x}", 0xde800020a0670104u64 | (1 << 50)).into();
    }
    prepared(
        compiler,
        ProgramSource::guest(capture::recorded(
            &record["input"],
            device.capabilities().shader_host(),
        ))
        .unwrap(),
    )
}
