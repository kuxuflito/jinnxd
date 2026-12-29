// The public host entry needs the process main thread, so this target has no libtest harness.
#[path = "../../jinnxd-gpu/tests/common/mod.rs"]
mod process;
use jinnxd_gpu::*;
use jinnxd_host::{GuestControl, GuestLifecycle, GuestRuntime, Options};
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

const STARTUP: &str = "guest_startup_panic_stops_and_drops_lifecycle";
const SOURCE: &str = "guest_source_capture_preserves_bytes_crop_and_flip";
#[cfg(unix)]
const INTERRUPT: &str = "interruption_keeps_renderer_open_through_gpu_shutdown";
const COLORS: [[u8; 4]; 6] = [
    [255, 0, 0, 255],
    [0, 255, 0, 255],
    [0, 0, 255, 255],
    [255, 0, 0, 255],
    [0, 255, 0, 255],
    [0, 0, 255, 255],
];
type Capture = (u32, u32, bool, Vec<u8>);

struct Lease(Arc<AtomicUsize>);
impl DisplayFrameLease for Lease {
    fn wait(&mut self) -> Result<(), DisplayError> {
        Ok(())
    }
    fn release(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}
struct Source(Arc<Mutex<VecDeque<DisplayFrame>>>);
impl DisplayFrameSource for Source {
    fn acquire(&mut self) -> Result<Option<DisplayFrame>, DisplayError> {
        Ok(self.0.lock().unwrap().pop_front())
    }
}
#[derive(Default)]
struct LifecycleState {
    thread: Option<std::thread::ThreadId>,
    updates: usize,
    stopped: bool,
    dropped: bool,
    panic_start: bool,
    captures: Vec<Capture>,
    validation: Option<jinnxd_vulkan::ValidationLog>,
}
struct Sequence {
    runtime: GpuRuntime,
    channel: ChannelId,
    owner: jinnxd_kernel::RetainedProcessMemory,
    frames: Arc<Mutex<VecDeque<DisplayFrame>>>,
    info: DisplayFrameInfo,
    released: Arc<AtomicUsize>,
    syncpoint: u32,
    /// The syncpoint value the GPU thread reaches once it has run the
    /// pending commands.
    target: u32,
    published: usize,
    pending: bool,
    deadline: Instant,
}
struct Lifecycle {
    state: Arc<Mutex<LifecycleState>>,
    sequence: Option<Sequence>,
}
impl GuestLifecycle for Lifecycle {
    fn start(&mut self) -> jinnxd_vulkan::Result<()> {
        let mut state = self.state.lock().unwrap();
        state.thread = Some(std::thread::current().id());
        let panic = state.panic_start;
        drop(state);
        assert!(!panic, "startup panic probe");
        Ok(())
    }
    fn update(&mut self) -> jinnxd_vulkan::Result<bool> {
        let delivered = {
            let mut state = self.state.lock().unwrap();
            assert_eq!(state.thread, Some(std::thread::current().id()));
            state.updates += 1;
            state.captures.len()
        };
        if let Some(sequence) = &mut self.sequence {
            assert!(
                Instant::now() < sequence.deadline,
                "source capture timed out: pending={} published={} delivered={} sync={:?} target={} released={} queued={}",
                sequence.pending,
                sequence.published,
                delivered,
                sequence.runtime.syncpoints().value(sequence.syncpoint),
                sequence.target,
                sequence.released.load(Ordering::Acquire),
                sequence.frames.lock().unwrap().len()
            );
            if sequence.pending {
                // Publish the next source only after the GPU thread has run
                // its original FIFO work.
                let value = sequence
                    .runtime
                    .syncpoints()
                    .value(sequence.syncpoint)
                    .map_err(|error| jinnxd_vulkan::Error::Message(error.to_string()))?;
                if value >= sequence.target {
                    sequence.frames.lock().unwrap().push_back(DisplayFrame::new(
                        DisplayFrameInfo {
                            frame_number: sequence.published as u64 + 1,
                            host_driver_fence: None,
                            ..sequence.info
                        },
                        sequence.owner.clone(),
                        Box::new(Lease(sequence.released.clone())),
                    ));
                    sequence.published += 1;
                    sequence.pending = false;
                    sequence.deadline = Instant::now() + Duration::from_secs(20);
                }
            } else if sequence.published < COLORS.len() && delivered == sequence.published {
                let pixel = COLORS[sequence.published];
                let mut words = Vec::new();
                for (offset, value) in [
                    (0xd80, (f32::from(pixel[0]) / 255.0).to_bits()),
                    (0xd84, (f32::from(pixel[1]) / 255.0).to_bits()),
                    (0xd88, (f32::from(pixel[2]) / 255.0).to_bits()),
                    (0xd8c, 1f32.to_bits()),
                    (0x19d0, 15 << 2),
                    (0x74, (sequence.syncpoint << 8) | 1),
                ] {
                    method(&mut words, offset, value);
                }
                sequence
                    .runtime
                    .enqueue_host_commands(sequence.channel, &words)
                    .map_err(|error| jinnxd_vulkan::Error::Message(error.to_string()))?;
                sequence.target += 1;
                sequence.pending = true;
                sequence.deadline = Instant::now() + Duration::from_secs(20);
            }
        }
        Ok(false)
    }
    fn shutdown(&mut self) -> jinnxd_vulkan::Result<()> {
        let mut state = self.state.lock().unwrap();
        assert_eq!(state.thread, Some(std::thread::current().id()));
        state.stopped = true;
        Ok(())
    }
}
impl Drop for Lifecycle {
    fn drop(&mut self) {
        self.state.lock().unwrap().dropped = true;
    }
}
fn method(words: &mut Vec<u32>, offset: u32, value: u32) {
    words.extend([(1 << 29) | (1 << 16) | (offset / 4), value]);
}
fn options(frames: Option<u32>) -> Options {
    Options {
        width: 64,
        height: 64,
        validation: true,
        frames,
        ..Default::default()
    }
}
fn guest_startup_panic_stops_and_drops_lifecycle() {
    let state = Arc::new(Mutex::new(LifecycleState {
        panic_start: true,
        ..Default::default()
    }));
    let observed = state.clone();
    let result = jinnxd_host::run_guest(
        options(None),
        GuestControl::default(),
        move |native| {
            let (_, queue) = GpuRuntime::new();
            observed.lock().unwrap().validation =
                Some(native.renderer.device().instance().validation_log());
            let executor = NativeEngineExecutor::new_with_settings(
                queue,
                native.renderer,
                native.compiler,
                Default::default(),
            )
            .unwrap();
            Ok(GuestRuntime {
                executor,
                frames: Box::new(Source(Arc::default())),
                statistics: Arc::default(),
                control: native.control,
                firmware: None,
                lifecycle: Some(Box::new(Lifecycle {
                    state: observed,
                    sequence: None,
                })),
            })
        },
        |_, _| {},
    );
    assert!(matches!(result, Err(ref error) if error.to_string().contains("panicked")));
    let state = state.lock().unwrap();
    assert!(
        state.stopped && state.dropped,
        "startup returned before worker teardown"
    );
    assert!(state.validation.as_ref().unwrap().messages().is_empty());
}

fn guest_source_capture_preserves_bytes_crop_and_flip() {
    const ALIGN: u64 = 65536;
    let (memory, cpu) = process::process(4 * ALIGN / PAGE_SIZE);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), jinnxd_gpu::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    let syncpoint = runtime.channel_syncpoint(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            ALIGN,
            cpu,
            4 * ALIGN,
            MappingKind::PITCH,
        )
        .unwrap();
    let record: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-graphics-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    for (key, offset) in [("vertex_words", 0), ("fragment_words", 4096)] {
        let bytes: Vec<_> = record["input"][key]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|word| {
                u64::from_str_radix(word.as_str().unwrap(), 16)
                    .unwrap()
                    .to_le_bytes()
            })
            .collect();
        memory.write(cpu + offset, &bytes).unwrap();
    }
    let vertices: Vec<_> = [-1f32, -1., 0., 1., 3., -1., 0., 1., -1., 3., 0., 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    memory.write(cpu + ALIGN, &vertices).unwrap();
    let mut words = Vec::new();
    for (offset, value) in [
        (0x124, 2),
        (0x800, 0),
        (0x804, (3 * ALIGN) as u32),
        (0x808, 4),
        (0x80c, 2),
        (0x810, 0xd5),
        (0x814, 0),
        (0x818, 1),
        (0x121c, 1),
        (0x1538, 0),
        (0xff4, 4 << 16),
        (0xff8, 2 << 16),
        (0xc00, 4 << 16),
        (0xc04, 2 << 16),
        (0x12cc, 2),
        (0x12e8, 2),
        (0x12e4, 2),
        (0x1360, 2),
        (0x37c, 1),
        (0x1918, 0),
        (0x192c, 1),
        (0xa00, 2f32.to_bits()),
        (0xa04, 1f32.to_bits()),
        (0xa08, 1f32.to_bits()),
        (0xa0c, 2f32.to_bits()),
        (0xa10, 1f32.to_bits()),
        (0xa14, 0),
        (0xc08, 0),
        (0xc0c, 1f32.to_bits()),
        (0xd7c, 1),
        (0x193c, 1),
        (0xe00, 0),
        (0x13ac, 0),
        (0x1608, 0),
        (0x160c, ALIGN as u32),
        (0x2040, 1),
        (0x2044, 0),
        (0x2140, 1),
        (0x2144, 4096),
        (0x1c00, 16 | 1 << 12),
        (0x1c04, 0),
        (0x1c08, (2 * ALIGN) as u32),
        (0x1f00, 0),
        (0x1f04, (2 * ALIGN + 47) as u32),
        (0x1160, 1 << 21 | 7 << 27),
        (0xd74, 0),
        (0xd78, 3),
        (0x1a00, 0x1111),
        (0x1618, 4),
        (0x1614, 0),
        (0x74, (syncpoint << 8) | 1),
    ] {
        method(&mut words, offset, value)
    }
    runtime.enqueue_host_commands(id, &words).unwrap();
    let state = Arc::new(Mutex::new(LifecycleState::default()));
    let observed = state.clone();
    let control = GuestControl::default();
    let capture_state = state.clone();
    let next_capture = control.clone();
    control.set_capture_sink(Some(Arc::new(move |capture| {
        let count = {
            let mut state = capture_state.lock().unwrap();
            state.captures.push((
                capture.width,
                capture.height,
                capture.flip_y,
                capture.data().to_vec(),
            ));
            state.captures.len()
        };
        if count < COLORS.len() {
            next_capture.request_capture();
        }
    })));
    control.request_capture();
    let frames = Arc::new(Mutex::new(VecDeque::new()));
    let released = Arc::new(AtomicUsize::new(0));
    let released_frames = released.clone();
    let telemetry_path = std::env::temp_dir().join(format!(
        "jinnxd-present-events-{}.jsonl",
        std::process::id()
    ));
    let mut telemetry = jinnxd_host::frame_events::FrameEventWriter::open(&telemetry_path).unwrap();
    let mut presentation = options(Some(COLORS.len() as u32));
    presentation.frame_events = Some(telemetry.sink());
    let result = jinnxd_host::run_guest(
        presentation,
        control.clone(),
        move |native| {
            observed.lock().unwrap().validation =
                Some(native.renderer.device().instance().validation_log());
            let executor = NativeEngineExecutor::new_with_settings(
                queue,
                native.renderer,
                native.compiler,
                Default::default(),
            )
            .unwrap();
            Ok(GuestRuntime {
                executor,
                frames: Box::new(Source(frames.clone())),
                statistics: Arc::default(),
                control: native.control,
                firmware: None,
                lifecycle: Some(Box::new(Lifecycle {
                    state: observed,
                    sequence: Some(Sequence {
                        runtime,
                        channel: id,
                        owner,
                        frames,
                        info: DisplayFrameInfo {
                            process_id: 1,
                            cpu_address: cpu + 2 * ALIGN,
                            width: 4,
                            height: 2,
                            stride: 0,
                            is_linear: false,
                            gob_blocks_y: 1,
                            gob: jinnxd_gpu::GobArrangement::Tegra,
                            format: DisplayFormat::Rgba8,
                            crop: DisplayCrop {
                                left: 1,
                                right: 3,
                                top: 0,
                                bottom: 2,
                                flip_y: true,
                                is_stretched: true,
                                ..Default::default()
                            },
                            swap_interval: 1,
                            timestamp: 0,
                            frame_number: 1,
                            host_driver_fence: None,
                        },
                        released: released_frames,
                        syncpoint,
                        target: 1,
                        published: 0,
                        pending: true,
                        deadline: Instant::now() + Duration::from_secs(30),
                    }),
                })),
            })
        },
        |_, _| {},
    );
    // The sink owns a request-control clone until the public host has returned.
    control.set_capture_sink(None);
    result.unwrap();
    telemetry
        .finish(jinnxd_host::frame_events::Completion::Clean)
        .unwrap();
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(&telemetry_path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        rows.iter()
            .filter(|row| row["event"] == "guest_frame")
            .count(),
        COLORS.len()
    );
    assert_eq!(rows.last().unwrap()["complete"], true);
    std::fs::remove_file(telemetry_path).unwrap();
    let state = state.lock().unwrap();
    assert_ne!(state.thread, Some(std::thread::current().id()));
    assert!(state.updates >= 2);
    assert!(state.stopped && state.dropped);
    assert_eq!(state.captures.len(), COLORS.len());
    for ((width, height, flip_y, bytes), expected) in state.captures.iter().zip(COLORS) {
        assert_eq!((*width, *height), (2, 2));
        assert!(*flip_y);
        assert!(bytes.chunks_exact(4).all(|pixel| pixel == expected));
    }
    assert_eq!(released.load(Ordering::Acquire), COLORS.len());
    assert!(state.validation.as_ref().unwrap().messages().is_empty());
    drop((context, memory));
}

/// Interrupts the session once its main loop runs.
#[cfg(unix)]
struct Interrupt {
    renderer: jinnxd_vulkan::gal::ThreadedRenderer,
    buffer: jinnxd_vulkan::gal::BufferHandle,
    checked: Arc<std::sync::atomic::AtomicBool>,
    sent: bool,
}
#[cfg(unix)]
impl GuestLifecycle for Interrupt {
    fn start(&mut self) -> jinnxd_vulkan::Result<()> {
        Ok(())
    }
    fn update(&mut self) -> jinnxd_vulkan::Result<bool> {
        if !self.sent {
            self.sent = true;
            let status = std::process::Command::new("kill")
                .args(["-INT", &std::process::id().to_string()])
                .status()
                .map_err(|error| jinnxd_vulkan::Error::Message(error.to_string()))?;
            assert!(status.success());
        }
        Ok(false)
    }
    fn shutdown(&mut self) -> jinnxd_vulkan::Result<()> {
        let mut data = [0; 4];
        self.renderer
            .get_buffer_data(&self.buffer, 0, &mut data)
            .unwrap();
        assert_eq!(data, [71; 4]);
        self.checked.store(true, Ordering::Release);
        Ok(())
    }
}

/// The host keeps the renderer open until the session finishes shutdown.
#[cfg(unix)]
fn interruption_keeps_renderer_open_through_gpu_shutdown() {
    let checked = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let shutdown_checked = checked.clone();
    jinnxd_host::run_guest(
        options(None),
        GuestControl::default(),
        move |native| {
            let buffer = native
                .renderer
                .create_buffer(4, Default::default())
                .unwrap();
            native
                .renderer
                .set_buffer_data(buffer, 0, &[71; 4])
                .unwrap();
            let renderer = native.renderer.clone();
            let executor = NativeEngineExecutor::new_with_settings(
                GpuRuntime::new().1,
                native.renderer,
                native.compiler,
                Default::default(),
            )
            .unwrap();
            Ok(GuestRuntime {
                executor,
                frames: Box::new(Source(Arc::default())),
                statistics: Arc::default(),
                control: native.control,
                firmware: None,
                lifecycle: Some(Box::new(Interrupt {
                    renderer,
                    buffer,
                    checked: shutdown_checked,
                    sent: false,
                })),
            })
        },
        |_, _| {},
    )
    .unwrap();
    assert!(checked.load(Ordering::Acquire));
}

fn main() {
    let cases: &[(&str, fn())] = &[
        (STARTUP, guest_startup_panic_stops_and_drops_lifecycle),
        (SOURCE, guest_source_capture_preserves_bytes_crop_and_flip),
        #[cfg(unix)]
        (
            INTERRUPT,
            interruption_keeps_renderer_open_through_gpu_shutdown,
        ),
    ];
    let mut run = false;
    let mut list = false;
    let mut exact = false;
    let mut terse = false;
    let mut filters = Vec::new();
    let mut skips = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--ignored" | "--include-ignored" => run = true,
            "--list" => list = true,
            "--exact" => exact = true,
            "--skip" => skips.extend(args.next()),
            "--format" => terse = args.next().as_deref() == Some("terse"),
            "--test-threads" | "--color" | "--logfile" | "-Z" => {
                let _ = args.next();
            }
            _ if arg.starts_with('-') => {}
            _ => filters.push(arg),
        }
    }
    let matches = |name: &str, pattern: &str| {
        if exact {
            name == pattern
        } else {
            name.contains(pattern)
        }
    };
    let selected: Vec<_> = cases
        .iter()
        .filter(|(name, _)| {
            filters.is_empty() || filters.iter().any(|filter| matches(name, filter))
        })
        .filter(|(name, _)| !skips.iter().any(|skip| matches(name, skip)))
        .collect();
    if list {
        // libtest's list format: every case is ignored, so it appears in both the
        // plain and the `--ignored` list; terse output has no summary line.
        for (name, _) in &selected {
            println!("{name}: test");
        }
        if !terse {
            println!("{} tests, 0 benchmarks", selected.len());
        }
        return;
    }
    if !run {
        for (name, _) in &selected {
            println!("test {name} ... ignored, requires native Vulkan and a window system");
        }
        println!(
            "test result: ok. 0 passed; 0 failed; {} ignored",
            selected.len()
        );
        return;
    }
    let count = selected.len();
    println!("running {count} tests");
    for (name, case) in selected {
        let passed = if count == 1 {
            std::panic::catch_unwind(case).is_ok()
        } else {
            // Each subject runs in its own process, whose main thread owns SDL video.
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", name, "--nocapture"])
                .status()
                .is_ok_and(|status| status.success())
        };
        if !passed {
            eprintln!("test {name} ... FAILED");
            std::process::exit(101);
        }
        println!("test {name} ... ok");
    }
    println!("test result: ok. {count} passed; 0 failed; 0 ignored");
}
