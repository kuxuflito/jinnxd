//! Counter reports through their real entries.
use super::fixture::{Address, CPU_UNCACHED, GPU_CACHED, Script, Value, run, run_on_host};

const RED_FRAGMENT: &[u64] = &[
    0x0103_f800_0007_f000,
    0x0100_0000_0007_f001,
    0x0100_0000_0007_f002,
    0x0103_f800_0007_f003,
    0xe300_0000_0007_000f,
];

/// A GPU copy right after a report reads the report rather than the destination's submitted
/// bytes, and the CPU reads both words after the fence.
#[test]
#[ignore = "requires headless Vulkan"]
fn report_values_reach_gpu_copies_and_the_cpu_after_the_fence() {
    let mut script = Script::default();
    let objects = script.device();
    let (_, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(storage, &[0xaa; 0x100]);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferReportValue",
            &[buffer, Value(0xffff_ffff_8765_4321), Address(storage)],
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Address(storage),
                Address(storage + 0x100),
                Value(16),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(16), Address(storage + 0x20)],
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Address(storage + 0x20),
                Address(storage + 0x120),
                Value(16),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    for (from, to) in [
        (0, 0),
        (8, 8),
        (0x100, 16),
        (0x108, 24),
        (0x20, 32),
        (0x28, 40),
        (0x120, 48),
        (0x128, 56),
    ] {
        script.observe(storage + from, observed + to);
    }
    let finished = run(&script);
    assert_eq!(finished.u64(observed), 0x8765_4321);
    assert_ne!(finished.u64(observed + 8), 0);
    assert_eq!(finished.u64(observed + 16), finished.u64(observed));
    assert_eq!(finished.u64(observed + 24), finished.u64(observed + 8));
    assert_eq!(finished.u64(observed + 32), 0);
    assert!(finished.u64(observed + 40) >= finished.u64(observed + 8));
    assert_eq!(finished.u64(observed + 48), 0);
    assert_eq!(finished.u64(observed + 56), finished.u64(observed + 40));
}

/// Report timestamps lie on the clock of nvnDeviceGetCurrentTimestampInNanoseconds at the fast
/// GPU time's rate, between its readings before submission and after the fence, and follow
/// command order.
#[test]
#[ignore = "requires headless Vulkan"]
fn report_timestamps_follow_the_device_clock() {
    check_device_clock(Script::default(), 625, 384);
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn ampere_reports_nanosecond_ticks() {
    check_device_clock(Script::api_231(), 1, 1);
}

fn check_device_clock(mut script: Script, numerator: u64, denominator: u64) {
    let objects = script.device();
    let (_, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let buffer = Address(objects.command_buffer);
    let times = script.object();
    let now = "nvnDeviceGetCurrentTimestampInNanoseconds";
    script
        .call_with(now, &[Address(objects.device)], &[], Some(times))
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(0), Address(storage)],
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Address(storage + 0x400),
                Address(storage + 0x800),
                Value(0x400),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(16), Address(storage + 0x10)],
        );
    script.submit_and_wait(&objects);
    script
        .call_with(now, &[Address(objects.device)], &[], Some(times + 8))
        .call(
            "nvnCommandBufferReportValue",
            &[buffer, Value(7), Address(storage + 0x20)],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    for (index, offset) in [0x8, 0x18, 0x28, 0x20].into_iter().enumerate() {
        script.observe(storage + offset, observed + index as u64 * 8);
    }
    // The guest reads its report with the same conversion the device publishes.
    script.call_with(
        "nvnDeviceGetTimestampInNanoseconds",
        &[Address(objects.device), Address(storage)],
        &[],
        Some(times + 16),
    );
    let finished = run(&script);
    let raw = finished.u64(observed);
    let converted = (u128::from(raw) * u128::from(numerator) / u128::from(denominator)) as u64;
    assert_eq!(finished.u64(times + 16), converted);
    let ticks = |nanoseconds: u64| {
        (u128::from(nanoseconds) * u128::from(denominator)
            / u128::from(numerator)
            / u128::from(jinnxd_gpu::FAST_GPU_TIME_DIVISOR)) as u64
    };
    // Calibration uncertainty and rounding stay far below a millisecond.
    let tolerance = ticks(1_000_000);
    let [before, between] = [times, times + 8].map(|time| ticks(finished.u64(time)));
    let [first, second, third, value] = [0, 8, 16, 24].map(|at| finished.u64(observed + at));
    assert!(first + tolerance >= before, "{first} before {before}");
    assert!(first < second, "{first} not before {second}");
    assert!(second <= between + tolerance, "{second} after {between}");
    assert!(third + tolerance >= between, "{third} before {between}");
    assert_eq!(value, 7);
}

/// A point program and two targets let reports span render-pass and submission
/// boundaries through the driver's resource and fence paths.
fn counter_scene() -> (Script, super::fixture::Objects, u64, u64) {
    use super::{fixture::texture, state::program};
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
    let first = texture(&mut script, &objects, pool, 0, 1, 1);
    let second = texture(&mut script, &objects, pool, 0x100, 1, 1);
    let targets = script.object();
    script.pointer(targets, first).pointer(targets + 8, second);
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
            &[buffer, Value(0), Value(0), Value(1), Value(1)],
        )
        .call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(0), Value(0), Value(1), Value(1)],
        );
    program(&mut script, &objects, RED_FRAGMENT);
    (script, objects, storage + 0x1000, targets)
}

fn check_counter_totals(counter: u64) {
    let (mut script, objects, reports, targets) = counter_scene();
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferDrawArrays",
        &[buffer, Value(0), Value(0), Value(1)],
    );
    script.call(
        "nvnCommandBufferReportCounter",
        &[buffer, Value(counter), Address(reports + 64)],
    );
    script
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                buffer,
                Value(1),
                Address(targets + 8),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        );
    script.submit_and_wait(&objects);
    script
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(counter), Address(reports)],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(counter), Address(reports + 16)],
        )
        .call("nvnCommandBufferResetCounter", &[buffer, Value(counter)])
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(counter), Address(reports + 32)],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(counter), Address(reports + 48)],
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Address(reports),
                Address(reports + 0x100),
                Value(64),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(reports + 64, observed + 128);
    for offset in (0..64).step_by(8) {
        script.observe(reports + offset, observed + offset);
        script.observe(reports + 0x100 + offset, observed + 64 + offset);
    }
    let finished = match run_on_host(|_| &script) {
        Err(jinnxd_gpu::ChannelError::HostDriver(failure)) => {
            use std::error::Error;
            let fault = failure
                .source()
                .unwrap()
                .downcast_ref::<jinnxd_gpu::HostDriverUnsupported>()
                .expect("counter support must reject the NVN operation");
            assert_eq!(fault.entry, "nvnCommandBufferReportCounter");
            return;
        }
        finished => finished.unwrap(),
    };
    assert_eq!(finished.u64(observed + 128), 0);
    for (index, count) in [3, 4, 0, 1].into_iter().enumerate() {
        let offset = index as u64 * 16;
        assert_eq!(finished.u64(observed + offset), count);
        assert_ne!(finished.u64(observed + offset + 8), 0);
        assert_eq!(finished.u64(observed + 64 + offset), count);
        assert_eq!(
            finished.u64(observed + 64 + offset + 8),
            finished.u64(observed + offset + 8)
        );
    }
}

/// Reports include preceding passes and submissions and accumulate until the
/// next reset starts a new interval.
#[test]
#[ignore = "requires headless Vulkan"]
fn samples_passed_accumulate_until_reset() {
    check_counter_totals(1);
}

/// Supporting hosts accumulate primitive totals; other hosts fault at the report
/// without attempting a reset or draw.
#[test]
#[ignore = "requires headless Vulkan"]
fn primitives_generated_accumulate_until_reset() {
    check_counter_totals(13);
}

/// Transform-feedback primitive reports count the primitives captures wrote since the reset,
/// read inside and outside a capture: primitives beyond a full buffer and draws outside a
/// capture count nothing, and the total carries across submissions.
#[test]
#[ignore = "requires headless Vulkan"]
fn transform_feedback_primitives_count_what_captures_write() {
    check_transform_feedback_primitives(super::transform_feedback::CaptureProgram::Switch1);
}

/// Switch 2 layouts in either form count captured primitives as Switch 1 layouts do.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn switch2_layout_primitives_count_what_captures_write() {
    for program in super::transform_feedback::CaptureProgram::SWITCH2 {
        check_transform_feedback_primitives(program);
    }
}

fn check_transform_feedback_primitives(program: super::transform_feedback::CaptureProgram) {
    use super::transform_feedback::{VERTEX_BYTES, capture_scene};
    const TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN: u64 = 14;
    let vertices = [
        [0.25, 0.5, 0.0, 1.0],
        [-0.5, 0.75, 0.0, 1.0],
        [0.125, -0.25, 0.0, 1.0],
    ];
    let (mut script, objects) = capture_scene(program, &vertices);
    let (_, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (captured, controls, reports) = (storage, storage + 0x100, storage + 0x200);
    let buffer = Address(objects.command_buffer);
    let counter = Value(TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    let draw = |script: &mut Script, points: u64| {
        script.call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(points)],
        );
    };
    let report = |script: &mut Script, slot: u64| {
        script.call(
            "nvnCommandBufferReportCounter",
            &[buffer, counter, Address(reports + slot * 16)],
        );
    };
    let transform_feedback = |script: &mut Script, entry: &'static str, control: u64| {
        script.call(entry, &[buffer, Address(control)]);
    };
    // The buffer holds three points: the second draw of the first capture fits two of three.
    script
        .call("nvnCommandBufferResetCounter", &[buffer, counter])
        .call(
            "nvnCommandBufferBindTransformFeedbackBuffer",
            &[buffer, Value(0), Address(captured), Value(3 * VERTEX_BYTES)],
        );
    transform_feedback(
        &mut script,
        "nvnCommandBufferBeginTransformFeedback",
        controls,
    );
    draw(&mut script, 1);
    report(&mut script, 0);
    draw(&mut script, 3);
    transform_feedback(
        &mut script,
        "nvnCommandBufferEndTransformFeedback",
        controls,
    );
    draw(&mut script, 1);
    report(&mut script, 1);
    script.submit_and_wait(&objects);
    let control = controls + 0x20;
    transform_feedback(
        &mut script,
        "nvnCommandBufferBeginTransformFeedback",
        control,
    );
    draw(&mut script, 1);
    transform_feedback(&mut script, "nvnCommandBufferEndTransformFeedback", control);
    report(&mut script, 2);
    script.call("nvnCommandBufferResetCounter", &[buffer, counter]);
    report(&mut script, 3);
    script.submit_and_wait(&objects);
    let observed = script.object();
    for slot in 0..4 {
        script.observe(reports + slot * 16, observed + slot * 8);
    }
    let finished = run(&script);
    for (slot, count) in [1, 3, 4, 0].into_iter().enumerate() {
        assert_eq!(finished.u64(observed + slot as u64 * 8), count);
    }
}

/// Both comparison senses gate runs of draws and clears, including partial-mask
/// helper clears; operand writes and unconditional enable end the run.
#[test]
#[ignore = "requires headless Vulkan"]
fn conditional_modes_gate_draws_and_bound_target_clears() {
    use super::fixture::texture;
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    const RED: [u8; 4] = [255, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    let (mut script, objects, reports, _) = counter_scene();
    script.call(
        "nvnCommandBufferResetCounter",
        &[Address(objects.command_buffer), Value(1)],
    );
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(storage, &BLUE);
    let target = texture(&mut script, &objects, pool, 0, 1, 1);
    let targets = script.object();
    script.pointer(targets, target);
    let color = script.object();
    let region = script.object();
    script.data(
        color,
        &[0.0f32, 1.0, 0.0, 1.0].map(f32::to_le_bytes).concat(),
    );
    script.data(
        region,
        &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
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
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(1), Address(reports)],
        )
        .call(
            "nvnCommandBufferReportValue",
            &[buffer, Value(1), Address(reports + 16)],
        )
        .call(
            "nvnCommandBufferSetRenderEnableConditional",
            &[buffer, Value(0), Address(reports)],
        );
    // Change only the upper half of one operand after enabling the comparison.
    script.call(
        "nvnCommandBufferClearBuffer",
        &[buffer, Address(reports + 4), Value(4), Value(1)],
    );
    let blue = script.object();
    script.data(
        blue,
        &[0.0f32, 0.0, 1.0, 1.0].map(f32::to_le_bytes).concat(),
    );
    script.call(
        "nvnCommandBufferClearTexture",
        &[
            buffer,
            Address(target),
            Value(0),
            Address(region),
            Address(blue),
            Value(0xf),
        ],
    );
    for step in 0..6 {
        match step {
            1 => {
                script.call(
                    "nvnCommandBufferClearBuffer",
                    &[buffer, Address(reports + 20), Value(4), Value(1)],
                );
            }
            2 => {
                script.call(
                    "nvnCommandBufferSetRenderEnableConditional",
                    &[buffer, Value(1), Address(reports)],
                );
            }
            3 => {
                script.call(
                    "nvnCommandBufferReportValue",
                    &[buffer, Value(2), Address(reports + 16)],
                );
            }
            4 => {
                script
                    .call(
                        "nvnCommandBufferClearBuffer",
                        &[buffer, Address(reports + 16), Value(4), Value(1)],
                    )
                    .call(
                        "nvnCommandBufferClearBuffer",
                        &[buffer, Address(reports + 20), Value(4), Value(1)],
                    );
            }
            5 => {
                script.call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)]);
            }
            _ => {}
        }
        script.call(
            "nvnCommandBufferClearColor",
            &[
                buffer,
                Value(0),
                Address(color),
                Value(if step == 2 || step == 3 { 0x3 } else { 0xf }),
            ],
        );
        if step == 0 || step == 1 || step == 4 || step == 5 {
            script
                .call(
                    "nvnCommandBufferDrawArrays",
                    &[buffer, Value(0), Value(0), Value(1)],
                )
                .call(
                    "nvnCommandBufferSetScissor",
                    &[buffer, Value(0), Value(0), Value(1), Value(1)],
                )
                .call(
                    "nvnCommandBufferDrawArrays",
                    &[buffer, Value(0), Value(0), Value(1)],
                );
        }
        script.call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                Address(target),
                Value(0),
                Address(region),
                Address(reports + 0x300 + step * 16),
                Value(0),
            ],
        );
    }
    script.call(
        "nvnCommandBufferReportCounter",
        &[buffer, Value(1), Address(reports + 0x500)],
    );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(reports + 0x500, observed + 6 * 8);
    for step in 0..6 {
        script.observe(reports + 0x300 + step * 16, observed + step * 8);
    }
    let finished = run(&script);
    assert_eq!(finished.u64(observed + 6 * 8), 5);
    for (index, expected) in [BLUE, RED, RED, GREEN, GREEN, RED].into_iter().enumerate() {
        assert_eq!(finished.bytes(observed + index as u64 * 8, 4), expected);
    }
}

/// A condition on two counter reports of an earlier pass in the same submission gates the
/// later pass on the GPU, in both comparison senses.
#[test]
#[ignore = "requires headless Vulkan"]
fn conditions_on_reports_in_flight_gate_later_passes() {
    check_conditions_on_reports_in_flight(1);
}
/// As above, with the reports' difference counted over two rendering instances, which the
/// GPU sums.
#[test]
#[ignore = "requires headless Vulkan"]
fn conditions_summed_over_instances_gate_later_passes() {
    check_conditions_on_reports_in_flight(2);
}
fn check_conditions_on_reports_in_flight(instances: u64) {
    use super::fixture::texture;
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    let (mut script, objects, reports, _) = counter_scene();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(storage, &[0, 0, 255, 255]);
    let target = texture(&mut script, &objects, pool, 0, 1, 1);
    let targets = script.object();
    script.pointer(targets, target);
    let color = script.object();
    let region = script.object();
    script.data(
        color,
        &[0.0f32, 1.0, 0.0, 1.0].map(f32::to_le_bytes).concat(),
    );
    script.data(
        region,
        &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
    let buffer = Address(objects.command_buffer);
    script
        .call("nvnCommandBufferResetCounter", &[buffer, Value(1)])
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(1), Address(reports)],
        );
    for instance in 0..instances {
        if instance > 0 {
            // A buffer clear ends the rendering instance, and the next draw begins another.
            script.call(
                "nvnCommandBufferClearBuffer",
                &[buffer, Address(reports + 0x400), Value(4), Value(0)],
            );
        }
        script.call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        );
    }
    script
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(1), Address(reports + 16)],
        )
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
        // The totals differ: not-equal clears, equal skips the draw.
        .call(
            "nvnCommandBufferSetRenderEnableConditional",
            &[buffer, Value(1), Address(reports)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(color), Value(0xf)],
        )
        .call(
            "nvnCommandBufferSetRenderEnableConditional",
            &[buffer, Value(0), Address(reports)],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)])
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                Address(target),
                Value(0),
                Address(region),
                Address(reports + 0x300),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(reports + 0x300, observed);
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 4), GREEN);
}

/// Reports with no draw between them read the same total, and a condition on the next
/// draw's difference from them, still in flight, gates a later pass on the GPU.
#[test]
#[ignore = "requires headless Vulkan"]
fn reports_without_draws_between_share_their_total() {
    use super::fixture::texture;
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    let (mut script, objects, reports, _) = counter_scene();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(storage, &[0, 0, 255, 255]);
    let target = texture(&mut script, &objects, pool, 0, 1, 1);
    let targets = script.object();
    script.pointer(targets, target);
    let color = script.object();
    let region = script.object();
    script.data(
        color,
        &[0.0f32, 1.0, 0.0, 1.0].map(f32::to_le_bytes).concat(),
    );
    script.data(
        region,
        &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call("nvnCommandBufferResetCounter", &[buffer, Value(1)]);
    for offset in [0, 16] {
        script.call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(1), Address(reports + offset)],
        );
    }
    script
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(1), Address(reports + 32)],
        )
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
        // The second and third totals differ: not-equal clears, equal skips the draw.
        .call(
            "nvnCommandBufferSetRenderEnableConditional",
            &[buffer, Value(1), Address(reports + 16)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(color), Value(0xf)],
        )
        .call(
            "nvnCommandBufferSetRenderEnableConditional",
            &[buffer, Value(0), Address(reports + 16)],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)])
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                Address(target),
                Value(0),
                Address(region),
                Address(reports + 0x300),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(reports + 0x300, observed);
    for offset in [0, 16, 32] {
        script.observe(reports + offset, observed + 8 + offset);
    }
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 4), GREEN);
    for (offset, total) in [(0, 0), (16, 0), (32, 1)] {
        assert_eq!(finished.u64(observed + 8 + offset), total);
    }
}

/// Conditions on buffer words that an earlier submission's GPU writes set, with that
/// submission not yet retired, gate the later pass in both comparison senses.
#[test]
#[ignore = "requires headless Vulkan"]
fn conditions_on_words_of_earlier_parts_gate_draws() {
    use super::fixture::texture;
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    let (mut script, objects, reports, _) = counter_scene();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(storage, &[0, 0, 255, 255]);
    let target = texture(&mut script, &objects, pool, 0, 1, 1);
    let targets = script.object();
    script.pointer(targets, target);
    let [green, red] = [[0.0f32, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]].map(|color| {
        let address = script.object();
        script.data(address, &color.map(f32::to_le_bytes).concat());
        address
    });
    let region = script.object();
    script.data(
        region,
        &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
    let buffer = Address(objects.command_buffer);
    let set_words = |script: &mut Script, first: u64, second: u64| {
        for (offset, value) in [(0, first), (16, second)] {
            script.call(
                "nvnCommandBufferClearBuffer",
                &[buffer, Address(reports + offset), Value(8), Value(value)],
            );
        }
    };
    // A condition on the scene's target sees the words first; later conditions know their
    // writers.
    set_words(&mut script, 1, 1);
    script
        .call(
            "nvnCommandBufferSetRenderEnableConditional",
            &[buffer, Value(0), Address(reports)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(green), Value(0xf)],
        )
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)]);
    set_words(&mut script, 1, 2);
    script.submit(&objects).fence(&objects);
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
        // The words differ: not-equal clears, equal skips its clear.
        .call(
            "nvnCommandBufferSetRenderEnableConditional",
            &[buffer, Value(1), Address(reports)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(green), Value(0xf)],
        )
        .call(
            "nvnCommandBufferSetRenderEnableConditional",
            &[buffer, Value(0), Address(reports)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(red), Value(0xf)],
        )
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)])
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                Address(target),
                Value(0),
                Address(region),
                Address(reports + 0x300),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(reports + 0x300, observed);
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 4), GREEN);
}
