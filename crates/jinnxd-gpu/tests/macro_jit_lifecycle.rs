use jinnxd_gpu::{MacroDevice, MacroEngine, MacroError};

const DEVICE_ERROR: MacroError = MacroError::InvalidInstruction(0xfeed);
const PANIC_TAG: u32 = 0x4d4d45;

#[derive(Default)]
enum Fault {
    #[default]
    None,
    Error,
    Panic,
}
#[derive(Default)]
struct Device {
    writes: Vec<(u32, u32)>,
    reads: u32,
    fault: Fault,
}
impl MacroDevice for Device {
    type Error = MacroError;
    fn read(&mut self, offset: u32) -> Result<u32, Self::Error> {
        self.reads += 1;
        Ok(offset)
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), Self::Error> {
        match self.fault {
            Fault::Error => return Err(DEVICE_ERROR),
            Fault::Panic => std::panic::panic_any(PANIC_TAG),
            Fault::None => {}
        }
        self.writes.push((offset, value));
        Ok(())
    }
}
fn imm(assignment: u32, dst: u32, src: u32, value: i32) -> u32 {
    1 | assignment << 4 | dst << 8 | src << 11 | (value as u32) << 14
}
fn rewrite(engine: &mut MacroEngine, offset: u32, words: &[u32]) {
    engine.write_upload(0x114, offset).unwrap();
    for &word in words {
        engine.write_upload(0x118, word).unwrap();
    }
}
fn bind(engine: &mut MacroEngine, position: u32) {
    engine.write_upload(0x11c, 0).unwrap();
    engine.write_upload(0x120, position).unwrap();
}
fn fetching_program() -> [u32; 5] {
    [
        imm(2, 0, 0, 0x1060),
        imm(0, 2, 0, 0),
        imm(4, 0, 2, 0) | 0x80,
        0,
        0,
    ]
}
fn engine(jit: bool) -> MacroEngine {
    let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
    engine.set_hle_enabled(false, false);
    engine.set_jit_enabled(jit);
    engine
}

#[test]
fn terminal_device_error_preserves_fifo_and_cached_code() {
    for jit in [true, false] {
        let mut engine = engine(jit);
        rewrite(&mut engine, 0, &fetching_program());
        bind(&mut engine, 0);
        engine.start(0, 1).unwrap();
        engine.argument(0, 0x1000, 7).unwrap();
        engine.argument(0, 0x1004, 11).unwrap();
        let mut device = Device {
            fault: Fault::Error,
            ..Default::default()
        };
        assert_eq!(engine.execute(0, &mut device), Err(DEVICE_ERROR));
        device.fault = Fault::None;
        // Execution consumes the pending start even when the device returns an error.
        assert_eq!(engine.execute(0, &mut device), Ok(()));
        assert!(
            device.writes.is_empty(),
            "an execute without a start ran the macro"
        );
        rewrite(&mut engine, 2, &[imm(4, 0, 0, 99) | 0x80]);
        engine.start(0, 2).unwrap();
        assert_eq!(engine.execute(0, &mut device), Ok(()));
        assert_eq!(device.writes, [(0x180, if jit { 11 } else { 99 })]);
        // Both arguments have been consumed exactly once, even though the
        // interpreter's changed send did not use the second fetched value.
        rewrite(&mut engine, 2, &[fetching_program()[2]]);
        engine.start(0, 3).unwrap();
        assert_eq!(engine.execute(0, &mut device), Ok(()));
        assert_eq!(device.writes.last(), Some(&(0x180, 0)));
    }
}

#[test]
fn failed_compile_keeps_fifo_and_retries_after_start() {
    let mut engine = engine(true);
    let invalid = 6 | 0x80;
    rewrite(&mut engine, 0, &[invalid, 0]);
    bind(&mut engine, 0);
    engine.start(0, 1).unwrap();
    engine.argument(0, 0x1000, 7).unwrap();
    let mut device = Device::default();
    assert_eq!(
        engine.execute(0, &mut device),
        Err(MacroError::InvalidInstruction(invalid))
    );
    assert_eq!(engine.execute(0, &mut device), Ok(()));
    rewrite(&mut engine, 0, &fetching_program());
    engine.start(0, 2).unwrap();
    assert_eq!(engine.execute(0, &mut device), Ok(()));
    assert_eq!(device.writes, [(0x180, 7)]);
}

#[test]
fn callback_panic_keeps_remaining_fifo_for_fresh_call() {
    for jit in [true, false] {
        let mut engine = engine(jit);
        rewrite(&mut engine, 0, &fetching_program());
        bind(&mut engine, 0);
        engine.start(0, 1).unwrap();
        engine.argument(0, 0x1000, 7).unwrap();
        engine.argument(0, 0x1004, 11).unwrap();
        let mut device = Device {
            fault: Fault::Panic,
            ..Default::default()
        };
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.execute(0, &mut device)
        }))
        .expect_err("device panic must return to the Rust caller");
        assert_eq!(panic.downcast_ref::<u32>(), Some(&PANIC_TAG));
        device.fault = Fault::None;
        engine.start(0, 2).unwrap();
        assert_eq!(engine.execute(0, &mut device), Ok(()));
        assert_eq!(device.writes, [(0x180, 11)]);
    }
}

#[test]
fn jit_exit_delay_at_ram_end_avoids_interpreter_prefetch() {
    for jit in [false, true] {
        let mut engine = engine(jit);
        rewrite(
            &mut engine,
            65534,
            &[imm(2, 0, 0, 0x1060) | 0x80, imm(4, 0, 0, 17)],
        );
        bind(&mut engine, 65534);
        engine.start(0, 0).unwrap();
        let mut device = Device::default();
        let result = engine.execute(0, &mut device);
        if jit {
            assert_eq!(result, Ok(()));
            assert_eq!(device.writes, [(0x180, 17)]);
        } else {
            assert_eq!(result, Err(MacroError::InvalidCodeAddress));
            assert!(device.writes.is_empty());
        }
    }
}

#[repr(transparent)]
#[derive(Default)]
struct AlternateDevice(Device);
impl MacroDevice for AlternateDevice {
    type Error = MacroError;
    fn read(&mut self, _: u32) -> Result<u32, Self::Error> {
        self.0.reads += 1;
        Ok(0x1234)
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), Self::Error> {
        self.0.write(offset, value)
    }
}

#[test]
fn cached_native_entry_uses_the_current_device_type() {
    let mut engine = engine(true);
    rewrite(
        &mut engine,
        0,
        &[imm(2, 0, 0, 0x1060), 5 | 4 << 4 | 0x60 << 14 | 0x80, 0, 0],
    );
    bind(&mut engine, 0);
    let mut first = Device::default();
    engine.start(0, 0).unwrap();
    assert_eq!(engine.execute(0, &mut first), Ok(()));
    assert_eq!(first.writes, [(0x180, 0x180)]);
    let mut second = AlternateDevice::default();
    engine.start(0, 0).unwrap();
    assert_eq!(engine.execute(0, &mut second), Ok(()));
    assert_eq!(second.0.writes, [(0x180, 0x1234)]);
    assert_eq!((first.reads, second.0.reads), (1, 1));
    assert_eq!(first.writes, [(0x180, 0x180)]);
}

struct WarningLogger;
static LOGGER: WarningLogger = WarningLogger;
static LOG_INIT: std::sync::Once = std::sync::Once::new();
thread_local! {
    static WARNINGS: std::cell::RefCell<Vec<(log::Level, String)>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}
impl log::Log for WarningLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.target() == "Gpu" && metadata.level() == log::Level::Warn
    }
    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            WARNINGS.with_borrow_mut(|warnings| {
                warnings.push((record.level(), record.target().to_owned()));
            });
        }
    }
    fn flush(&self) {}
}

#[test]
fn missing_fifo_arguments_return_zero_and_emit_warnings() {
    LOG_INIT.call_once(|| {
        log::set_logger(&LOGGER).unwrap();
        log::set_max_level(log::LevelFilter::Warn);
    });
    for jit in [true, false] {
        let mut engine = engine(jit);
        rewrite(&mut engine, 0, &fetching_program());
        bind(&mut engine, 0);
        engine.start(0, 0).unwrap();
        let mut device = Device::default();
        WARNINGS.with_borrow_mut(Vec::clear);
        assert_eq!(engine.execute(0, &mut device), Ok(()));
        assert_eq!(device.writes, [(0x180, 0)]);
        let warnings = WARNINGS.take();
        assert_eq!(
            warnings,
            // Explicit fetch and the zero-encoded exit delay both fetch.
            vec![(log::Level::Warn, "Gpu".to_owned()); 2]
        );
    }
}
