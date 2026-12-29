//! A guest program that drives the host driver through its real entries. A test lists the calls
//! the program makes (`Script`), with the guest memory they use, and `run` loads the program as
//! a module that links the selected release, binds the host driver to it, runs it on a headless GPU
//! and returns the module's memory once the program finished.
//!
//! The program looks up `nvnDeviceGetProcAddress` through the bootstrap loader, looks up and
//! calls each entry of the script in order with its integer and floating-point arguments, stores
//! a call's result where the script asks, then copies the values the script observes and exits.
// The GPU runs as a session runs it, through the headless renderer and GPU thread fixtures of
// jinnxd-gpu's own tests, shared by path as its test binaries share them: a test-support feature
// for them would put test fixtures in a product crate's features.
#[path = "../../../jinnxd-gpu/tests/common/gal.rs"]
mod gal;
#[expect(
    dead_code,
    reason = "the driver tests use only part of the shared driver module helper"
)]
#[path = "../common/nvn_driver.rs"]
mod nvn_driver;
#[expect(
    dead_code,
    reason = "the driver tests use only part of the shared GPU helper"
)]
#[path = "../../../jinnxd-gpu/tests/common/router.rs"]
mod router;

use jinnxd_content::{GuestTarget, npdm::homebrew_default, parse_nso};
use nvn_driver::{Driver, Item};
// The GPU helper names these through its parent module, as jinnxd-gpu's test roots import them.
use jinnxd_gpu::{
    ChannelError, ChannelId, DisplayFrame, GpuArchitecture, GpuBack, GpuFront, GpuRuntime,
    NativeEngineExecutor, NativeEngineSettings,
    shader_session::{
        ProcessShaderSession, ShaderCacheNamespace, ShaderSessionOptions, TranslationTarget,
    },
};
use jinnxd_kernel::{
    GuestPlatform, PreparationLimits, PreparationOptions, ProcessConfig, ProcessError, ProcessHalt,
    ProcessMemoryInput, ProcessRegistry,
};
use jinnxd_memory::GuestMemory;
use jinnxd_nvn::{Binding, GpuPath, Host, TaskStage};
use jinnxd_vulkan::{
    Device, Instance, Queue,
    compute::{ComputeCompiler, StageModules},
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// The module's layout, as offsets from its base: code, read-only data, data and BSS.
const RO: usize = 0x2000;
const DATA: usize = 0x9000;
const BSS: usize = 0xb000;
const MIN_IMAGE_END: usize = 0x80000;
/// The exported `nvnBootstrapLoader`, which binding overwrites with a branch to the host driver.
const LOADER: usize = 0x40;
const ENTRY: usize = 0x80;
const SYMBOLS: usize = RO;
const STRINGS: usize = RO + 0x100;
const MARKER: usize = RO + 0x200;
/// The entry names the program looks up, each in its own `NAME_BYTES`.
const NAMES: usize = RO + 0x400;
const NAME_BYTES: usize = 0x40;
const NAMES_END: usize = RO + 0x3000;
const MAX_CALLS: usize = (NAMES_END - NAMES) / NAME_BYTES - 1;
/// The driver's lookup tables and device information (`nvn_driver`), after the program, the
/// names and the dynamic section.
const DRIVER_CODE: usize = 0x1000;
const DRIVER_READ_ONLY: usize = NAMES_END;
const DRIVER_DATA: usize = DATA + 0x100;
/// Device-information items the fixture's releases compute, with item 98 added where present.
const COMPUTED_ITEMS: &[u32] = &[23, 24, 43, 45, 55, 56, 58, 59, 61, 62, 63, 64, 65];
/// The calls the program makes, in order, then the observed values, written to BSS after the
/// module loads.
const CALLS: u64 = BSS as u64;
const OBSERVED: u64 = CALLS + ((MAX_CALLS + 1) * CALL_BYTES) as u64;
const MAX_OBSERVED: usize = 32;
const DONE: u64 = OBSERVED + ((MAX_OBSERVED + 1) * 16) as u64;
/// Where `Script::object` and `Script::storage` place guest memory.
const OBJECTS: u64 = 0x10000;
const STORAGE: u64 = 0x20000;

const LOOKUP: &str = "nvnDeviceGetProcAddress";
#[derive(Clone, Copy, Default)]
pub(super) enum Release {
    V4_4_1,
    V4_5_0,
    V5_4_150,
    V5_4_151,
    V7_3_2,
    #[default]
    V8_2_0,
    Api231,
    Api231_40,
    V10_4_1,
    V11_4_0,
    V11_4_3,
    V12_3_1,
    V13_3_5,
    V13_3_9,
}

impl Release {
    pub(super) fn texture_extent(self) -> u32 {
        match self {
            Self::V4_4_1 | Self::V4_5_0 | Self::V5_4_150 | Self::V5_4_151 => 0xb0,
            Self::V10_4_1 | Self::V11_4_0 | Self::V11_4_3 => 0xa8,
            Self::V12_3_1 => 0x70,
            Self::V7_3_2
            | Self::V8_2_0
            | Self::V13_3_5
            | Self::V13_3_9
            | Self::Api231
            | Self::Api231_40 => 0x80,
        }
    }
}

/// `NVNmemoryPoolFlags`.
pub const CPU_NO_ACCESS: u64 = 0x1;
pub const CPU_UNCACHED: u64 = 0x2;
pub const CPU_CACHED: u64 = 0x4;
pub const GPU_NO_ACCESS: u64 = 0x8;
pub const GPU_CACHED: u64 = 0x20;
pub const PHYSICAL: u64 = 0x100;
pub const VIRTUAL: u64 = 0x200;
/// `NVN_TEXTURE_FLAGS_LINEAR` and `NVN_FORMAT_RGBA8`.
const TEXTURE_LINEAR: u64 = 0x10;
const FORMAT_RGBA8: u64 = 0x25;
/// Bytes per RGBA8 texel.
const TEXEL_BYTES: u64 = 4;
/// `NVNsyncCondition` and `NVNsyncWaitResult`.
const ALL_GPU_COMMANDS_COMPLETE: u64 = 0;
pub const ALREADY_SIGNALED: u64 = 0;
pub const CONDITION_SATISFIED: u64 = 1;
/// The command memory each command buffer takes from its pool, and its control memory.
const COMMAND_MEMORY: u64 = 0x4000;
const CONTROL_MEMORY: u64 = 0x1000;
/// The bytes an object gets from `Script::object`, enough for any NVN object or builder.
const OBJECT_BYTES: u64 = 0x400;

/// An argument of a call: a value, or an address as an offset from the module's base.
#[derive(Clone, Copy)]
pub enum Argument {
    Value(u64),
    Address(u64),
}
pub use Argument::{Address, Value};

/// An entry call, or a guest word copy when `name` is absent.
struct Call {
    name: Option<&'static str>,
    arguments: [Argument; 8],
    floats: [f32; 4],
    result: Option<u64>,
    /// The result that ends a repeated call, and the repetitions it may take.
    poll: Option<(u64, u64)>,
}

/// A change of the process's mappings that the host makes when the syncpoint's call result
/// arrives, before it increments the syncpoint, as a game gives memory back: the pages of `size`
/// bytes at `at` are unmapped and, with `from`, the pages at `from` are mapped in their place.
struct Remap {
    at: u64,
    size: u64,
    from: Option<u64>,
}

/// The device, queue, command buffer and sync of a script, after `Script::device`.
#[derive(Clone, Copy)]
pub struct Objects {
    pub device: u64,
    pub queue: u64,
    pub command_buffer: u64,
    pub sync: u64,
    /// Where a test stores the handle of an ended recording for the submit that names it.
    pub handles: u64,
}

/// The calls a guest program makes and the guest memory they use, as offsets from the module's
/// base.
pub struct Script {
    release: Release,
    calls: Vec<Call>,
    data: Vec<(u64, Vec<u8>)>,
    pointers: Vec<(u64, u64)>,
    observed: Vec<(u64, u64)>,
    syncpoint: Option<(u64, u64)>,
    remaps: Vec<Remap>,
    objects: u64,
    storage: u64,
    /// The Texture filtering level the host driver binds with.
    forced_anisotropy: Option<f32>,
    /// The rules of the game's mods the host driver binds with.
    program_replacements: jinnxd_mods::ProgramReplacements,
    /// The shader cache directory the session loads its programs from and saves them to.
    shader_cache: Option<std::path::PathBuf>,
}
impl Default for Script {
    fn default() -> Self {
        Self {
            release: Release::default(),
            calls: Vec::new(),
            data: Vec::new(),
            pointers: Vec::new(),
            observed: Vec::new(),
            syncpoint: None,
            remaps: Vec::new(),
            objects: OBJECTS,
            storage: STORAGE,
            forced_anisotropy: None,
            program_replacements: Default::default(),
            shader_cache: None,
        }
    }
}
impl Script {
    /// Uses the 7.3.2 marker and device-information version for binding.
    pub fn release_7_3_2() -> Self {
        Self::with_release(Release::V7_3_2)
    }
    /// Binds the host driver with the rules of the game's mods `replacements`.
    pub(super) fn replace_programs(
        &mut self,
        replacements: jinnxd_mods::ProgramReplacements,
    ) -> &mut Self {
        self.program_replacements = replacements;
        self
    }
    /// Loads the session's programs from the shader cache in `directory` and saves them to it.
    pub(super) fn cache_shaders(&mut self, directory: std::path::PathBuf) -> &mut Self {
        self.shader_cache = Some(directory);
        self
    }
    /// Binds the host driver with Texture filtering level `level`.
    pub(super) fn force_anisotropy(&mut self, level: f32) -> &mut Self {
        self.forced_anisotropy = Some(level);
        self
    }
    pub(super) fn with_release(release: Release) -> Self {
        Self {
            release,
            ..Self::default()
        }
    }
    pub fn api_231() -> Self {
        Self {
            release: Release::Api231,
            ..Self::default()
        }
    }
    pub(super) fn ampere_control_minor(&self) -> u32 {
        match self.release {
            Release::Api231_40 => 20,
            _ => 11,
        }
    }
    /// Calls entry `name` with integer arguments.
    pub fn call(&mut self, name: &'static str, arguments: &[Argument]) -> &mut Self {
        self.call_with(name, arguments, &[], None)
    }
    /// Calls entry `name` with integer and floating-point arguments, and stores its result at
    /// `result`.
    pub fn call_with(
        &mut self,
        name: &'static str,
        arguments: &[Argument],
        floats: &[f32],
        result: Option<u64>,
    ) -> &mut Self {
        assert!(self.calls.len() < MAX_CALLS, "more than {MAX_CALLS} calls");
        let mut all = [Value(0); 8];
        all[..arguments.len()].copy_from_slice(arguments);
        let mut all_floats = [0.0; 4];
        all_floats[..floats.len()].copy_from_slice(floats);
        self.calls.push(Call {
            name: Some(name),
            arguments: all,
            floats: all_floats,
            result,
            poll: None,
        });
        self
    }
    /// Calls entry `name` until it returns `value`, at most `POLL_ATTEMPTS` more times, and
    /// stores its last result at `result`. Each call's result is the poll's progress, so a
    /// bounded count only ends a poll whose value never comes.
    pub fn poll(
        &mut self,
        name: &'static str,
        arguments: &[Argument],
        value: u64,
        result: u64,
    ) -> &mut Self {
        self.call_with(name, arguments, &[], Some(result));
        self.calls.last_mut().expect("the call was added").poll = Some((value, POLL_ATTEMPTS));
        self
    }
    /// Copies a whole fixture object slot on the guest thread between entry calls.
    pub fn copy_object(&mut self, from: u64, to: u64) -> &mut Self {
        self.copy_words(from, to, OBJECT_BYTES / 8)
    }
    /// Copies eight-byte words between entry calls.
    pub(super) fn copy_words(&mut self, from: u64, to: u64, words: u64) -> &mut Self {
        assert!(self.calls.len() < MAX_CALLS, "more than {MAX_CALLS} calls");
        let mut arguments = [Value(0); 8];
        arguments[..3].copy_from_slice(&[Address(from), Address(to), Value(words)]);
        self.calls.push(Call {
            name: None,
            arguments,
            floats: [0.0; 4],
            result: None,
            poll: None,
        });
        self
    }
    /// Guest memory for one object or builder, zeroed.
    pub fn object(&mut self) -> u64 {
        let object = self.objects;
        self.objects += OBJECT_BYTES;
        assert!(self.objects <= STORAGE, "too many objects");
        object
    }
    /// `size` bytes of page-aligned guest memory for a memory pool's storage, zeroed.
    pub fn storage(&mut self, size: u64) -> u64 {
        let storage = self.storage;
        self.storage += size.next_multiple_of(0x1000);
        storage
    }
    /// Moves the next pool's storage to a multiple of `alignment`, such as a 64 KiB unit of the
    /// address segments that no other pool shares.
    pub fn align_storage(&mut self, alignment: u64) -> &mut Self {
        self.storage = self.storage.next_multiple_of(alignment);
        self
    }
    /// Writes `bytes` at `address` before the program starts.
    pub fn data(&mut self, address: u64, bytes: &[u8]) -> &mut Self {
        self.data.push((address, bytes.to_vec()));
        self
    }
    /// Writes the address of `to` at `at` before the program starts, as an entry that takes an
    /// array of objects reads them.
    pub fn pointer(&mut self, at: u64, to: u64) -> &mut Self {
        self.pointers.push((at, to));
        self
    }
    /// Writes a session syncpoint id at `id_at` and increments it once the guest stores a
    /// call result at `after_call`, using the same CPU increment as the NvRm control service.
    pub fn syncpoint(&mut self, id_at: u64, after_call: u64) -> &mut Self {
        assert!(
            self.syncpoint.is_none(),
            "the script uses one session syncpoint"
        );
        self.syncpoint = Some((id_at, after_call));
        self.data(after_call, &u64::MAX.to_le_bytes())
    }
    /// Unmaps the `size` bytes of storage at `at` when the syncpoint's call result arrives,
    /// before the increment, and maps the pages at `from` in their place when given. Unmapped
    /// bytes read as zero in the finished memory.
    pub fn remap_at_syncpoint(&mut self, at: u64, size: u64, from: Option<u64>) -> &mut Self {
        self.remaps.push(Remap { at, size, from });
        self
    }
    /// Has the program copy the eight bytes at `from` to `to` after its last call, so a test
    /// sees them as the program saw them then.
    pub fn observe(&mut self, from: u64, to: u64) -> &mut Self {
        assert!(
            self.observed.len() < MAX_OBSERVED,
            "too many observed values"
        );
        self.observed.push((from, to));
        self
    }

    /// Initializes a device and a queue, and a command buffer whose command memory comes from
    /// a pool of its own, and begins recording.
    pub fn device(&mut self) -> Objects {
        let builder = self.object();
        let device = self.object();
        self.call("nvnDeviceBuilderSetDefaults", &[Address(builder)])
            .call("nvnDeviceBuilderSetFlags", &[Address(builder), Value(0)])
            .call("nvnDeviceInitialize", &[Address(device), Address(builder)]);
        let builder = self.object();
        let queue = self.object();
        self.call("nvnQueueBuilderSetDefaults", &[Address(builder)])
            .call(
                "nvnQueueBuilderSetDevice",
                &[Address(builder), Address(device)],
            )
            .call("nvnQueueInitialize", &[Address(queue), Address(builder)]);
        let commands = self
            .pool(device, CPU_UNCACHED | GPU_CACHED, COMMAND_MEMORY)
            .0;
        let control = self.storage(CONTROL_MEMORY);
        let command_buffer = self.object();
        self.call(
            "nvnCommandBufferInitialize",
            &[Address(command_buffer), Address(device)],
        )
        .call(
            "nvnCommandBufferAddCommandMemory",
            &[
                Address(command_buffer),
                Address(commands),
                Value(0),
                Value(COMMAND_MEMORY),
            ],
        )
        .call(
            "nvnCommandBufferAddControlMemory",
            &[
                Address(command_buffer),
                Address(control),
                Value(CONTROL_MEMORY),
            ],
        )
        .call("nvnCommandBufferBeginRecording", &[Address(command_buffer)]);
        let sync = self.object();
        self.call("nvnSyncInitialize", &[Address(sync), Address(device)]);
        Objects {
            device,
            queue,
            command_buffer,
            sync,
            handles: self.object(),
        }
    }
    /// Initializes a memory pool of `size` bytes with `flags`; its object and its storage.
    pub fn pool(&mut self, device: u64, flags: u64, size: u64) -> (u64, u64) {
        let storage = self.storage(size);
        (self.pool_over(device, flags, storage, size), storage)
    }
    /// A memory pool over `size` bytes of guest memory at `storage`, which other pools may share.
    pub fn pool_over(&mut self, device: u64, flags: u64, storage: u64, size: u64) -> u64 {
        let pool = self.object();
        self.initialize_pool(pool, device, flags, (storage, size));
        pool
    }
    /// Initializes the pool object at `pool`, new or finalized, over the guest memory `storage`,
    /// an address and a size.
    pub fn initialize_pool(
        &mut self,
        pool: u64,
        device: u64,
        flags: u64,
        (storage, size): (u64, u64),
    ) {
        let builder = self.object();
        self.call("nvnMemoryPoolBuilderSetDefaults", &[Address(builder)])
            .call(
                "nvnMemoryPoolBuilderSetDevice",
                &[Address(builder), Address(device)],
            )
            .call(
                "nvnMemoryPoolBuilderSetFlags",
                &[Address(builder), Value(flags)],
            )
            .call(
                "nvnMemoryPoolBuilderSetStorage",
                &[Address(builder), Address(storage), Value(size)],
            )
            .call(
                "nvnMemoryPoolInitialize",
                &[Address(pool), Address(builder)],
            );
    }
    /// Ends the recording, submits it, begins the next one, fences the queue and waits on the
    /// fence; the wait's result goes to the returned address.
    pub fn submit_and_wait(&mut self, device: &Objects) -> u64 {
        self.submit(device);
        self.fence_and_wait(device)
    }
    /// Ends the recording, submits it and begins the next one.
    pub fn submit(&mut self, device: &Objects) -> &mut Self {
        let buffer = Address(device.command_buffer);
        self.call_with(
            "nvnCommandBufferEndRecording",
            &[buffer],
            &[],
            Some(device.handles),
        )
        .call(
            "nvnQueueSubmitCommands",
            &[Address(device.queue), Value(1), Address(device.handles)],
        )
        .call("nvnCommandBufferBeginRecording", &[buffer])
    }
    /// Fences the queue and flushes it, without waiting.
    pub fn fence(&mut self, device: &Objects) -> &mut Self {
        self.call(
            "nvnQueueFenceSync",
            &[
                Address(device.queue),
                Address(device.sync),
                Value(ALL_GPU_COMMANDS_COMPLETE),
                Value(0),
            ],
        )
        .call("nvnQueueFlush", &[Address(device.queue)])
    }
    /// Fences the queue and waits on the fence; the wait's result goes to the returned address.
    pub fn fence_and_wait(&mut self, device: &Objects) -> u64 {
        let result = self.object();
        self.fence(device).call_with(
            "nvnSyncWait",
            &[Address(device.sync), Value(u64::MAX)],
            &[],
            Some(result),
        );
        result
    }
}

/// Initializes a linear RGBA8 texture of `width` by `height` at `offset` in `pool`.
pub fn texture(
    script: &mut Script,
    objects: &Objects,
    pool: u64,
    offset: u64,
    width: u64,
    height: u64,
) -> u64 {
    let builder = Address(script.object());
    let texture = script.object();
    script
        .call("nvnTextureBuilderSetDefaults", &[builder])
        .call(
            "nvnTextureBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call(
            "nvnTextureBuilderSetFlags",
            &[builder, Value(TEXTURE_LINEAR)],
        )
        .call(
            "nvnTextureBuilderSetSize2D",
            &[builder, Value(width), Value(height)],
        )
        .call(
            "nvnTextureBuilderSetFormat",
            &[builder, Value(FORMAT_RGBA8)],
        )
        .call(
            "nvnTextureBuilderSetStride",
            &[builder, Value(width * TEXEL_BYTES)],
        )
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(offset)],
        )
        .call("nvnTextureInitialize", &[Address(texture), builder]);
    texture
}

/// The module's memory after the program finished, by offset from the module's base.
pub struct Finished {
    memory: Vec<u8>,
    base: u64,
    /// The programs the session created from its shader cache before the program started.
    pub loaded_programs: usize,
}
impl Finished {
    /// Whether the process address `address` lies in the code of the module's driver.
    pub fn is_driver_code(&self, address: u64) -> bool {
        (self.base + DRIVER_CODE as u64..self.base + RO as u64).contains(&address)
    }
    pub fn bytes(&self, address: u64, length: usize) -> &[u8] {
        let start = address as usize - BSS;
        &self.memory[start..start + length]
    }
    pub fn u64(&self, address: u64) -> u64 {
        u64::from_le_bytes(self.bytes(address, 8).try_into().unwrap())
    }
}

/// Runs `script` and returns the module's memory once the program finished.
pub fn run(script: &Script) -> Finished {
    run_on_host(|_| script).unwrap()
}

/// Runs `script` with sparse buffer support disabled on the headless device.
pub(super) fn run_without_sparse_buffers(script: &Script) -> Finished {
    run_with_device(jinnxd_vulkan::fault::device_without_sparse_buffers, |_| {
        script
    })
    .unwrap()
}

/// Runs `script` and returns whether the program halted.
pub fn halts(script: &Script) -> bool {
    execute(Device::headless, |_| script).unwrap().1.is_some()
}

/// Chooses a script from the running renderer's capabilities and retains GPU failures.
pub fn run_on_host<'a>(
    script: impl FnOnce(&jinnxd_vulkan::gal::ThreadedRenderer) -> &'a Script,
) -> Result<Finished, ChannelError> {
    run_with_device(Device::headless, script)
}

type CreateDevice = fn(&Arc<Instance>) -> jinnxd_vulkan::Result<(Arc<Device>, Queue)>;

fn run_with_device<'a>(
    create_device: CreateDevice,
    script: impl FnOnce(&jinnxd_vulkan::gal::ThreadedRenderer) -> &'a Script,
) -> Result<Finished, ChannelError> {
    let (finished, halt) = execute(create_device, script)?;
    assert!(halt.is_none(), "the program halted: {halt:?}");
    Ok(finished)
}

/// Runs the chosen script to its completion marker or a guest fault, retaining GPU failures.
fn execute<'a>(
    create_device: CreateDevice,
    script: impl FnOnce(&jinnxd_vulkan::gal::ThreadedRenderer) -> &'a Script,
) -> Result<(Finished, Option<Arc<ProcessHalt>>), ChannelError> {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = create_device(&instance).unwrap();
    let host_device = device.clone();
    // The fixture binds the renderer's GPU thread to the thread that makes it; the back binds it
    // again below.
    let mut native = std::thread::scope(|scope| {
        scope
            .spawn(|| gal::Native::new(device, queue))
            .join()
            .unwrap()
    });
    let script = script(&native.renderer);
    let architecture = match script.release {
        Release::Api231 | Release::Api231_40 => GpuArchitecture::Ampere,
        _ => GpuArchitecture::Maxwell,
    };
    let (runtime, queue) = GpuRuntime::new();
    drop(runtime);
    let mut gpu = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                architecture,
                ..NativeEngineSettings::default()
            },
        )
        .unwrap(),
    );
    let image_end = (script.storage as usize).max(MIN_IMAGE_END);
    let input = ProcessMemoryInput::application(
        &[parse_nso(
            &module(&script.calls, script.release, image_end),
            image_end as u32,
        )
        .unwrap()],
        &homebrew_default(),
        b"driver",
        0,
        PreparationLimits {
            max_modules: 1,
            max_code_bytes: image_end as u64,
            max_metadata_bytes: 0x10000,
        },
        PreparationOptions::default(),
    )
    .unwrap();
    let mut registry = ProcessRegistry::configured(
        Default::default(),
        GuestPlatform::for_target(GuestTarget::Nx1),
    )
    .unwrap();
    let id = registry
        .create_application(
            input,
            ProcessConfig {
                process_id: 0,
                main_thread_id: 0,
                memory_limit: 0,
                thread_limit: 1,
                tls_page_limit: 1,
                check_kernel_version: false,
                allow_code_memory_for_jit: false,
            },
        )
        .unwrap();
    let process = registry.process(id).unwrap();
    let memory = process.memory().unwrap();
    let base = memory.modules()[0].base_address;
    memory.write(base + CALLS, &records(script, base)).unwrap();
    for (address, bytes) in &script.data {
        memory.write(base + address, bytes).unwrap();
    }
    for &(at, to) in &script.pointers {
        memory.write(base + at, &(base + to).to_le_bytes()).unwrap();
    }
    let replacement_outcomes = Arc::default();
    let shader_status = script.shader_cache.as_ref().map(|directory| {
        let mut shaders = shader_session(script, directory, &host_device, &native.compiler);
        shaders.set_stage_modules(StageModules {
            modules: script.program_replacements.stage_modules(),
            outcomes: Arc::clone(&replacement_outcomes),
        });
        let status = shaders.status();
        gpu.executor()
            .register_shader_session(memory.retained_owner(), shaders)
            .unwrap();
        status
    });
    // A session's `GPU.Back` thread is the renderer's GPU thread, which orders the executor's
    // reads of GPU results after the work it queued.
    gpu.start_with(|back| {
        back.renderer().bind_gpu_thread();
        back.initialize_shader_cache(|| false);
    });
    let mut syncpoint = script.syncpoint.map(|(id_at, after_call)| {
        let id = gpu.runtime().syncpoints().allocate(true).unwrap();
        memory.write(base + id_at, &id.to_le_bytes()).unwrap();
        (id, after_call)
    });
    let host = Host {
        gpu: gpu.runtime(),
        device: &host_device,
        display: None,
        nv: None,
        gsv: None,
        process_id: id,
        forced_anisotropy: script.forced_anisotropy,
        program_replacements: script.program_replacements.clone(),
        replacement_outcomes,
        task_stage: TaskStage::Native,
        gpu_time: jinnxd_gpu::GpuTime::Fast,
        large_level_conversion: jinnxd_gpu::LargeLevelConversion::OverFrames,
    };
    let binding = jinnxd_nvn::bind(&process, GpuPath::Host, &host).unwrap();
    assert!(matches!(binding, Binding::Bound { .. }), "{binding:?}");
    process.start().unwrap();

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut done = [0; 8];
    let execution = loop {
        if let Some(halt) = process.halt() {
            break Ok(Some(halt));
        }
        memory.read(base + DONE, &mut done).unwrap();
        if done != [0; 8] {
            break Ok(None);
        }
        assert!(Instant::now() < deadline, "the program did not finish");
        if let Err(error) = gpu.dispatch_calls() {
            break Err(error);
        }
        if let Some((id, after_call)) = syncpoint {
            let mut result = [0; 8];
            memory.read(base + after_call, &mut result).unwrap();
            if u64::from_le_bytes(result) != u64::MAX {
                for remap in &script.remaps {
                    apply(&memory, base, remap);
                }
                gpu.runtime().syncpoints().increment_cpu(id).unwrap();
                syncpoint = None;
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    };
    if matches!(&execution, Ok(None)) {
        assert!(
            syncpoint.is_none(),
            "the script completed before its syncpoint increment"
        );
    }
    let mut finished = vec![0; image_end - BSS];
    read_mapped(&memory, base, &script.remaps, &mut finished);

    drop(process);
    let halt = execution.as_ref().ok().cloned().flatten();
    match registry.detach_all().shutdown() {
        Ok(()) => assert!(halt.is_none(), "shutdown must retain the fault"),
        Err(ProcessError::Termination(retained)) => {
            assert!(
                execution.is_err()
                    || halt
                        .as_ref()
                        .is_some_and(|halt| Arc::ptr_eq(halt, &retained))
            );
        }
        Err(error) => panic!("process shutdown failed: {error:?}"),
    }
    let retirement = gpu.retire();
    native.finish().unwrap();
    retirement?;
    execution?;
    drop(instance);
    let messages = validation.messages();
    assert!(messages.is_empty(), "{messages:#?}");
    Ok((
        Finished {
            memory: finished,
            base,
            loaded_programs: shader_status
                .map_or(0, |status| status.poll().prepared_cached_programs),
        },
        halt,
    ))
}

/// The shader session of a launch that runs `script` with the shader cache in `directory`.
fn shader_session(
    script: &Script,
    directory: &std::path::Path,
    device: &Device,
    compiler: &Arc<ComputeCompiler>,
) -> ProcessShaderSession {
    let translation =
        jinnxd_nvn::prepared_translation(device, script.forced_anisotropy, TaskStage::Native);
    ProcessShaderSession::new(
        compiler.clone(),
        ShaderSessionOptions {
            namespace: Some(ShaderCacheNamespace::program(1)),
            cache_directory: Some(directory.to_path_buf()),
            translation: TranslationTarget::HostDriver(translation),
            ..Default::default()
        },
    )
    .unwrap()
}

/// Makes `remap`'s change of the module's mappings at `base`, with the state and permission the
/// unmapped pages had.
fn apply(memory: &jinnxd_kernel::PreparedProcessMemory, base: u64, remap: &Remap) {
    let at = base + remap.at;
    let info = memory.query_memory(at).unwrap();
    memory.free_pages(at, remap.size, info.state).unwrap();
    if let Some(from) = remap.from {
        let pages = memory.resolve_pages(base + from, remap.size).unwrap();
        memory
            .map_pages(at, &pages, info.state, info.permission)
            .unwrap();
    }
}

/// Reads the module's memory from `BSS` on into `finished`, with zeros where `remaps` left no
/// pages.
fn read_mapped(
    memory: &jinnxd_kernel::PreparedProcessMemory,
    base: u64,
    remaps: &[Remap],
    finished: &mut [u8],
) {
    let mut holes: Vec<_> = remaps
        .iter()
        .filter(|remap| remap.from.is_none())
        .map(|remap| remap.at as usize - BSS..(remap.at + remap.size) as usize - BSS)
        .collect();
    holes.sort_unstable_by_key(|hole| hole.start);
    let mut at = 0;
    for hole in holes
        .into_iter()
        .chain(std::iter::once(finished.len()..finished.len()))
    {
        memory
            .retained_owner()
            .cpu_view()
            .read(base + (BSS + at) as u64, &mut finished[at..hole.start])
            .unwrap();
        at = hole.end;
    }
}

/// The bytes of one `CALLS` record: the name's address, eight integer arguments, four
/// floating-point arguments, the result's address (zero for none), the result that ends a
/// poll and the poll's remaining repetitions (zero for an ordinary call).
const CALL_BYTES: usize = 8 + 8 * 8 + 4 * 4 + 8 + 8 + 8;
const FLOATS_AT: u32 = 8 + 8 * 8;
const RESULT_AT: u32 = FLOATS_AT + 4 * 4;
const POLL_VALUE_AT: u32 = RESULT_AT + 8;
const POLL_ATTEMPTS_AT: u32 = POLL_VALUE_AT + 8;
/// The repetitions of a polled call; far more than the executor needs to make progress.
const POLL_ATTEMPTS: u64 = 1 << 24;

/// `ADR xd, target` at `at`.
fn adr(register: u32, at: usize, target: u64) -> u32 {
    let offset = (target as i64 - at as i64) as u32;
    0x1000_0000 | (offset & 3) << 29 | ((offset >> 2) & 0x7ffff) << 5 | register
}
/// The instructions from `at` to `target`, as a branch encodes them.
fn words(at: usize, target: usize) -> u32 {
    ((target as i64 - at as i64) / 4) as u32
}
/// `B` from `at` to `target`.
fn branch(at: usize, target: usize) -> u32 {
    0x1400_0000 | (words(at, target) & 0x3ff_ffff)
}
/// `CBZ xt` from `at` to `target`.
fn cbz(register: u32, at: usize, target: usize) -> u32 {
    0xb400_0000 | (words(at, target) & 0x7ffff) << 5 | register
}
/// `B.EQ` from `at` to `target`.
fn branch_equal(at: usize, target: usize) -> u32 {
    0x5400_0000 | (words(at, target) & 0x7ffff) << 5
}
/// `CMP xn, xm`.
fn compare(first: u32, second: u32) -> u32 {
    0xeb00_001f | second << 16 | first << 5
}
/// `LDR xt, [xn, #offset]`.
fn load(register: u32, base: u32, offset: u32) -> u32 {
    0xf940_0000 | (offset / 8) << 10 | base << 5 | register
}
/// `LDR st, [xn, #offset]`.
fn load_float(register: u32, base: u32, offset: u32) -> u32 {
    0xbd40_0000 | (offset / 4) << 10 | base << 5 | register
}
/// `STR xt, [xn, #offset]`.
fn store(register: u32, base: u32, offset: u32) -> u32 {
    0xf900_0000 | (offset / 8) << 10 | base << 5 | register
}
/// `LDP xt1, xt2, [xn, #offset]`.
fn load_pair(first: u32, second: u32, base: u32, offset: u32) -> u32 {
    0xa940_0000 | (offset / 8) << 15 | second << 10 | base << 5 | first
}
/// `ADD xd, xn, #value`.
fn add(register: u32, value: u32) -> u32 {
    0x9100_0000 | value << 10 | register << 5 | register
}
const BLR_X16: u32 = 0xd63f_0200;
const BLR_X21: u32 = 0xd63f_02a0;

/// The program: looks up `nvnDeviceGetProcAddress` through the bootstrap loader, makes each
/// call of `CALLS` through it, performs guest copies, copies observations, sets `DONE` and exits.
fn program() -> Vec<u32> {
    let mut code = Vec::new();
    let at = |code: &Vec<u32>| ENTRY + code.len() * 4;
    code.push(adr(0, at(&code), (NAMES - NAME_BYTES) as u64));
    code.push(adr(16, at(&code), LOADER as u64));
    code.push(BLR_X16);
    code.push(0xaa00_03f5); // mov x21, x0
    code.push(adr(19, at(&code), CALLS));
    let next = at(&code);
    code.push(load(1, 19, 0));
    let copy_or_done = code.len();
    code.push(0); // cbz x1, copy
    code.push(0xd280_0000); // mov x0, #0: the device
    code.push(BLR_X21);
    code.push(0xaa00_03f0); // mov x16, x0
    for (pair, offset) in (0..4).zip((8..).step_by(16)) {
        code.push(load_pair(pair * 2, pair * 2 + 1, 19, offset));
    }
    for float in 0..4 {
        code.push(load_float(float, 19, FLOATS_AT + float * 4));
    }
    code.push(BLR_X16);
    code.push(load(9, 19, RESULT_AT));
    code.push(cbz(9, at(&code), at(&code) + 8));
    code.push(store(0, 9, 0));
    // A poll repeats the call until it returns the record's value or its repetitions run out.
    code.push(load(10, 19, POLL_ATTEMPTS_AT));
    let ordinary = code.len();
    code.push(0); // cbz x10, advance
    code.push(load(11, 19, POLL_VALUE_AT));
    code.push(compare(0, 11));
    let reached = code.len();
    code.push(0); // b.eq advance
    code.push(0xd100_054a); // sub x10, x10, #1
    code.push(store(10, 19, POLL_ATTEMPTS_AT));
    code.push(branch(at(&code), next));
    let advance = at(&code);
    code[ordinary] = cbz(10, ENTRY + ordinary * 4, advance);
    code[reached] = branch_equal(ENTRY + reached * 4, advance);
    code.push(add(19, CALL_BYTES as u32));
    code.push(branch(at(&code), next));
    let copy = at(&code);
    code[copy_or_done] = cbz(1, ENTRY + copy_or_done * 4, copy);
    code.push(load(0, 19, 8));
    let calls_done = code.len();
    code.push(0); // cbz x0, observe
    code.push(load(1, 19, 16));
    code.push(load(2, 19, 24));
    let word = at(&code);
    code.push(load(3, 0, 0));
    code.push(store(3, 1, 0));
    code.push(add(0, 8));
    code.push(add(1, 8));
    code.push(0xd100_0442); // sub x2, x2, #1
    code.push(cbz(2, at(&code), advance));
    code.push(branch(at(&code), word));
    let observe = at(&code);
    code[calls_done] = cbz(0, ENTRY + calls_done * 4, observe);
    code.push(adr(19, at(&code), OBSERVED));
    let next = at(&code);
    code.push(load(1, 19, 0));
    let observed_done = code.len();
    code.push(0); // cbz x1, done
    code.push(load(0, 1, 0));
    code.push(load(2, 19, 8));
    code.push(store(0, 2, 0));
    code.push(add(19, 16));
    code.push(branch(at(&code), next));
    let done = at(&code);
    code[observed_done] = cbz(1, ENTRY + observed_done * 4, done);
    code.push(0xd280_0020); // mov x0, #1
    code.push(adr(1, at(&code), DONE));
    code.push(store(0, 1, 0));
    code.push(0xd400_00e1); // svc #7: exit the process
    assert!(at(&code) <= DRIVER_CODE, "the program outgrew its room");
    code
}

fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
    bytes[at..at + value.len()].copy_from_slice(value);
}
/// An uncompressed NSO of the module: the program, a MOD0 header whose dynamic section exports
/// `nvnBootstrapLoader`, the selected release marker, a driver whose lookup answers the looked-up
/// names, and those names.
fn module(calls: &[Call], release: Release, image_end: usize) -> Vec<u8> {
    let mut memory = vec![0; BSS];
    put(&mut memory, 0, &branch(0, ENTRY).to_le_bytes());
    put(&mut memory, 4, &8u32.to_le_bytes());
    put(&mut memory, 8, b"MOD0");
    put(&mut memory, 12, &((DATA - 8) as u32).to_le_bytes());
    put(&mut memory, LOADER, &0xd65f_03c0u32.to_le_bytes()); // ret
    for (index, instruction) in program().iter().enumerate() {
        put(&mut memory, ENTRY + index * 4, &instruction.to_le_bytes());
    }
    // Eight bytes is the extent of the Switch 2 external pool builder's exported getters.
    let symbol = SYMBOLS + 24;
    put(&mut memory, symbol, &1u32.to_le_bytes());
    memory[symbol + 4] = 0x12;
    put(&mut memory, symbol + 6, &1u16.to_le_bytes());
    put(&mut memory, symbol + 8, &(LOADER as u64).to_le_bytes());
    put(&mut memory, symbol + 16, &8u64.to_le_bytes());
    put(&mut memory, STRINGS + 1, b"nvnBootstrapLoader\0");
    let (marker, major, minor, item_count) = match release {
        Release::V4_4_1 => ("4_4_1", 53, 105, 98),
        Release::V4_5_0 => ("4_5_0", 53, 105, 98),
        Release::V5_4_150 => ("5_4_150", 53, 209, 98),
        Release::V5_4_151 => ("5_4_151", 53, 209, 98),
        Release::V7_3_2 => ("7_3_2", 53, 311, 98),
        Release::V8_2_0 => ("8_2_0", 53, 312, 98),
        Release::V10_4_1 => ("10_4_1", 53, 313, 99),
        Release::V11_4_0 => ("11_4_0", 53, 314, 102),
        Release::V11_4_3 => ("11_4_3", 53, 314, 102),
        Release::V12_3_1 => ("12_3_1", 55, 8, 105),
        Release::V13_3_5 => ("13_3_5", 55, 12, 105),
        Release::V13_3_9 => ("13_3_9", 55, 12, 105),
        Release::Api231 | Release::Api231_40 => {
            let gate = SYMBOLS + 48;
            let gate_name = 1 + b"nvnBootstrapLoader\0".len();
            put(&mut memory, gate, &(gate_name as u32).to_le_bytes());
            memory[gate + 4] = 0x11;
            put(&mut memory, gate + 6, &1u16.to_le_bytes());
            put(&mut memory, gate + 8, &((DATA + 0xf8) as u64).to_le_bytes());
            put(&mut memory, gate + 16, &4u64.to_le_bytes());
            put(&mut memory, STRINGS + gate_name, b"nvnPrivate0\0");
            match release {
                Release::Api231_40 => ("22_2_8", 231, 40, 170),
                _ => ("19_3_3", 231, 16, 98),
            }
        }
    };
    let marker = format!("SDK MW+Nintendo+NintendoSDK_NVN-{marker}-Release\0");
    put(&mut memory, MARKER, marker.as_bytes());
    put(&mut memory, NAMES - NAME_BYTES, LOOKUP.as_bytes());
    for (index, call) in calls.iter().enumerate() {
        if let Some(name) = call.name {
            put(&mut memory, NAMES + index * NAME_BYTES, name.as_bytes());
        }
    }
    let miss_names = [
        "nvnTextureGetNvRmSurfaceNVX",
        "nvnSyncGetNvRmSyncNVX",
        "nvnSyncInitializeFromNvRmSyncNVX",
    ];
    let mut names: Vec<&str> = calls
        .iter()
        .filter_map(|call| {
            call.name
                .filter(|name| !miss_names.contains(name))
                .map(|name| &name[3..])
        })
        .chain(["DeviceGetInteger", "MemoryPoolGetFlags", &LOOKUP[3..]])
        .collect();
    names.sort_unstable();
    names.dedup();
    let items: Vec<Item> = (0u32..item_count)
        .map(|item| match item {
            0 => Item::Constant(major),
            1 => Item::Constant(minor),
            48 | 159 if matches!(release, Release::Api231_40) => Item::Constant(20),
            157 if matches!(release, Release::Api231_40) => Item::Constant(14),
            125 | 154 if matches!(release, Release::Api231_40) => Item::Computed,
            98 => Item::Computed,
            _ if COMPUTED_ITEMS.contains(&item) => Item::Computed,
            _ => Item::Constant(1),
        })
        .collect();
    let relocations = nvn_driver::write(
        &mut memory,
        &Driver {
            code: DRIVER_CODE,
            read_only: DRIVER_READ_ONLY,
            data: DRIVER_DATA,
            names: &names,
            miss_names: &miss_names,
            items: &items,
            texture_extent: release.texture_extent(),
        },
    );
    const DT_STRTAB: u64 = 5;
    const DT_SYMTAB: u64 = 6;
    const DT_STRSZ: u64 = 10;
    const DT_SYMENT: u64 = 11;
    let dynamic = [
        (DT_STRTAB, STRINGS as u64),
        (DT_SYMTAB, SYMBOLS as u64),
        (DT_STRSZ, 0x20),
        (DT_SYMENT, 24),
    ]
    .into_iter()
    .chain(relocations);
    for (index, (tag, value)) in dynamic.enumerate() {
        put(&mut memory, DATA + index * 16, &tag.to_le_bytes());
        put(&mut memory, DATA + index * 16 + 8, &value.to_le_bytes());
    }

    let mut nso = vec![0; 0x100];
    put(&mut nso, 0, b"NSO0");
    for (index, (start, end)) in [(0, RO), (RO, DATA), (DATA, BSS)].into_iter().enumerate() {
        let header = 0x10 + index * 0x10;
        put(&mut nso, header, &((0x100 + start) as u32).to_le_bytes());
        put(&mut nso, header + 4, &(start as u32).to_le_bytes());
        put(&mut nso, header + 8, &((end - start) as u32).to_le_bytes());
    }
    put(&mut nso, 0x3c, &((image_end - BSS) as u32).to_le_bytes());
    nso.extend_from_slice(&memory);
    nso
}

/// The `CALLS` records and observed values for a module loaded at `base`.
fn records(script: &Script, base: u64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((DONE - CALLS) as usize);
    for (index, call) in script.calls.iter().enumerate() {
        let name = call
            .name
            .map_or(0, |_| base + (NAMES + index * NAME_BYTES) as u64);
        bytes.extend_from_slice(&name.to_le_bytes());
        for argument in call.arguments {
            let value = match argument {
                Value(value) => value,
                Address(offset) => base + offset,
            };
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for float in call.floats {
            bytes.extend_from_slice(&float.to_le_bytes());
        }
        let result = call.result.map_or(0, |offset| base + offset);
        bytes.extend_from_slice(&result.to_le_bytes());
        let (value, attempts) = call.poll.unwrap_or_default();
        bytes.extend_from_slice(&value.to_le_bytes());
        bytes.extend_from_slice(&attempts.to_le_bytes());
    }
    bytes.resize((OBSERVED - CALLS) as usize, 0);
    for &(from, to) in &script.observed {
        bytes.extend_from_slice(&(base + from).to_le_bytes());
        bytes.extend_from_slice(&(base + to).to_le_bytes());
    }
    bytes.resize((DONE - CALLS) as usize, 0);
    bytes
}
