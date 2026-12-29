//! Texture rows written by viewport and scissor commands.
use super::{
    fixture::{Address, CPU_UNCACHED, GPU_CACHED, Script, Value, run, texture},
    state::program,
};

#[test]
#[ignore = "requires headless Vulkan"]
fn lower_left_draws_keep_offscreen_texture_rows() {
    const WIDTH: u64 = 4;
    const HEIGHT: u64 = 4;
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    const RED: [u8; 4] = [255, 0, 0, 255];
    const MOV_ZERO: u64 = 0x0100_0000_0007_f000;
    const MOV_ONE: u64 = 0x0103_f800_0007_f000;
    const EXIT: u64 = 0xe300_0000_0007_000f;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let mut expected = BLUE.repeat((WIDTH * HEIGHT) as usize);
    script.data(storage, &expected);
    let texture = texture(&mut script, &objects, pool, 0, WIDTH, HEIGHT);
    let targets = script.object();
    script.pointer(targets, texture);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                buffer,
                Value(1),
                Address(targets),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(1), Value(1), Value(1), Value(1)],
        )
        .call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(1), Value(1), Value(1), Value(1)],
        );
    program(
        &mut script,
        &objects,
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    script.call(
        "nvnCommandBufferDrawArrays",
        &[buffer, Value(0), Value(0), Value(1)],
    );
    script.submit_and_wait(&objects);
    let observed = script.object();
    let bytes = expected.len();
    for offset in (0..bytes as u64).step_by(8) {
        script.observe(storage + offset, observed + offset);
    }
    let first = ((WIDTH + 1) * BLUE.len() as u64) as usize;
    expected[first..first + RED.len()].copy_from_slice(&RED);
    assert_eq!(run(&script).bytes(observed, bytes), expected);
}
