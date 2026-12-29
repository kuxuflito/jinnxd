//! The host driver: jinnxd's replacement for the NVN graphics driver that Switch games link into
//! their `sdk` module. Guest code calls its entries as host functions
//! (`jinnxd_cpu::guest::HostFunctions`).
// `Driver: Send` reaches through the services', GPU runtime's and renderer's types deeper than
// the default limit of 128.
#![recursion_limit = "256"]
mod commands;
mod descriptor_tables;
mod device;
mod device_information;
mod dlss;
mod draw;
mod entries;
mod event;
mod executor;
mod fields;
mod formats;
mod groups;
mod guest;
mod guest_texture;
mod image_table;
mod images;
mod inline_gate;
mod lookup;
mod memory;
mod module;
mod names;
mod nvrm_mem;
mod objects;
mod pools;
mod program;
mod queue;
mod record;
mod rectangles;
mod release;
mod reports;
mod sampler;
mod stage_queries;
mod state;
mod surface;
mod sync;
mod texels;
mod texture;
mod timeline;
mod unsupported;
mod virtual_pools;
mod window;

use ash::vk;
pub use draw::prepared_translation;
use entries::{Driver, Shared};
use executor::{Executor, Submissions};
use jinnxd_cpu::{
    dispatch::lifecycle::ProcessArchitecture,
    guest::{HostFunction, HostFunctionFacility, HostFunctionsFull},
};
use jinnxd_gpu::GpuRuntime;
use jinnxd_kernel::{Process, RetainedProcessMemory};
use jinnxd_services::display::DisplayManager;
/// How the host driver runs the game's task programs (the `graphics.task_stage` setting).
pub use jinnxd_shader::TaskStage;
pub use lookup::LookupError;
pub use release::{ApiVersion, ReleaseError};
use std::sync::Arc;
use timeline::Timeline;

/// The name the `sdk` module exports for the driver's first lookup.
const BOOTSTRAP_LOADER: &str = "nvnBootstrapLoader";
/// The prefix of every NVN entry name.
const ENTRY_PREFIX: &str = "nvn";
/// A64 `ret`. An export whose code is this one instruction returns at once and does nothing.
const RETURN_ONLY: [u8; 4] = 0xd65f_03c0_u32.to_le_bytes();

/// Which path runs a game's graphics (the `graphics.gpu_path` setting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuPath {
    /// The host driver for any 64-bit game whose driver's release has the facts it needs, the
    /// emulated GPU otherwise.
    #[default]
    Automatic,
    /// Never the host driver.
    Emulated,
    /// Selects the host driver. Switch 2 launches require a successful bind.
    Host,
}

/// The outcome of `bind`.
#[derive(Debug)]
pub enum Binding {
    /// Guest calls to the game's driver reach the host driver.
    Bound { sdk_build_id: [u8; 32] },
    /// The setting leaves this game on the emulated GPU.
    NotSelected,
}

#[derive(Debug)]
pub enum BindError {
    /// The process has no memory or no module exports `nvnBootstrapLoader`.
    NoDriver,
    /// The process is a 32-bit program; the host driver serves 64-bit drivers only.
    Aarch32,
    /// The game's driver is a release the host driver cannot bind.
    Release(ReleaseError),
    /// Another driver owns the process's host functions.
    AlreadyBound,
    Full(HostFunctionsFull),
    /// An exported entry is smaller than the branch to the host driver that replaces it.
    Small {
        name: String,
        size: u64,
    },
    /// Writing the branch to the host driver over an export or a looked-up procedure failed.
    Patch {
        name: String,
        error: jinnxd_memory::GuestMemoryError,
    },
    /// The device lacks 64-bit buffer device addresses (`VK_KHR_buffer_device_address` +
    /// `shaderInt64`), which memory pools and guest shaders require.
    DeviceAddresses,
    /// The device has no conditional rendering, which render conditions gate draws with.
    ConditionalRendering,
    /// The device has no timeline semaphores, which the driver's submissions signal.
    TimelineSemaphores,
    /// The device cannot write sampler, texture, image and texel buffer arrays in place while
    /// they are bound, which pool heaps and pool-indexed arrays require.
    PoolArrays,
    /// The release's family can draw with task and mesh shaders, and the device lacks one of
    /// them.
    MeshShaders,
    /// The release's family requires `nvnPrivate0` (`inline_gate`), which the driver does not
    /// export.
    NoInlineGate,
    /// `nvnPrivate0` cannot be read from guest memory.
    InlineGateUnreadable(jinnxd_memory::GuestMemoryError),
    /// `nvnPrivate0` is nonzero before the game runs.
    InlineGateSet(u32),
}
impl std::fmt::Display for BindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoDriver => f.write_str("no module exports the NVN bootstrap loader"),
            Self::Aarch32 => {
                f.write_str("the game is a 32-bit program, which the host driver does not serve")
            }
            Self::Release(error) => error.fmt(f),
            Self::AlreadyBound => f.write_str("the process's host functions have an owner"),
            Self::Full(error) => error.fmt(f),
            Self::Small { name, size } => {
                write!(
                    f,
                    "{name} has {size} bytes, too few for the branch to the host driver"
                )
            }
            Self::Patch { name, error } => write!(f, "cannot redirect {name}: {error:?}"),
            Self::DeviceAddresses => {
                f.write_str("the device has no 64-bit buffer device addresses")
            }
            Self::ConditionalRendering => f.write_str("the device has no conditional rendering"),
            Self::TimelineSemaphores => f.write_str("the device has no timeline semaphores"),
            Self::PoolArrays => {
                f.write_str("the device cannot write descriptor arrays while they are bound")
            }
            Self::MeshShaders => {
                f.write_str("the host driver requires task and mesh shader support for API 231")
            }
            Self::NoInlineGate => f.write_str("the driver does not export nvnPrivate0"),
            Self::InlineGateUnreadable(error) => {
                write!(f, "cannot read nvnPrivate0: {error:?}")
            }
            Self::InlineGateSet(value) => {
                write!(f, "nvnPrivate0 reads {value} before the game runs")
            }
        }
    }
}
impl std::error::Error for BindError {}
impl BindError {
    /// Whether the game or the device is one the host driver does not serve, rather than a bind
    /// that went wrong.
    pub fn is_unserved(&self) -> bool {
        matches!(
            self,
            Self::NoDriver
                | Self::Aarch32
                | Self::Release(ReleaseError::NoFamily { .. })
                | Self::DeviceAddresses
                | Self::ConditionalRendering
                | Self::TimelineSemaphores
                | Self::PoolArrays
                | Self::MeshShaders
        )
    }
}

/// The services the host driver works with.
pub struct Host<'a> {
    /// The GPU runtime whose GPU thread runs the executor.
    pub gpu: &'a GpuRuntime,
    /// The device the executor's renderer records on.
    pub device: &'a Arc<jinnxd_vulkan::Device>,
    /// The display whose layers the driver's windows present to.
    pub display: Option<Arc<DisplayManager>>,
    /// The nvmap driver, which names texture storage to the video engines.
    pub nv: Option<Arc<jinnxd_services::nv::NvDriver>>,
    /// The Switch 2 graphics supervisor, which backs native image and memory
    /// handles imported via `nvnMemoryPoolBuilderSetNativeHandleNVX`.
    pub gsv: Option<Arc<jinnxd_services::gsv::GraphicsSystem>>,
    pub process_id: u64,
    /// The Texture filtering level; `None` keeps each sampler's own level.
    pub forced_anisotropy: Option<f32>,
    /// The rules of the game's enabled mods that skip or replace its compute programs.
    pub program_replacements: jinnxd_mods::ProgramReplacements,
    /// What the modules of these rules run as, which the session's loaded programs share.
    pub replacement_outcomes: Arc<jinnxd_vulkan::compute::ReplacementOutcomes>,
    pub task_stage: TaskStage,
    pub gpu_time: jinnxd_gpu::GpuTime,
    pub large_level_conversion: jinnxd_gpu::LargeLevelConversion,
}

/// Redirects the game's NVN driver to the host driver when `path` selects it. Call it after the
/// process's modules are loaded and before its first thread runs. The emulated path reads
/// nothing. A bind that fails leaves the process as it was, and its error names what is
/// missing.
pub fn bind(process: &Process, path: GpuPath, host: &Host<'_>) -> Result<Binding, BindError> {
    let Some(Selected {
        owner,
        sdk,
        exports,
        release,
        procedures,
        gate,
    }) = select(process, path, host.device)?
    else {
        return Ok(Binding::NotSelected);
    };
    let sdk = &sdk;
    let nvrm_mem = release
        .nvrm_mem
        .and_then(|facts| nvrm_mem::Tree::bind(facts, sdk.base_address, &exports));
    // Each export in the build's name set branches to its entry. Other `nvn` exports branch to a
    // body that stops the call and names the export. An export outside the name set that consists
    // of a lone `ret` runs as is. Each redirected export must hold its branch or bind fails before
    // writing any of them.
    let named: Vec<(&module::Export, usize)> = exports
        .iter()
        .filter_map(|export| Some((export, entries::build_index(&export.name, release.build)?)))
        .collect();
    let unknown: Vec<&module::Export> = exports
        .iter()
        .filter(|export| {
            export.function
                && export.name.starts_with(ENTRY_PREFIX)
                && entries::build_index(&export.name, release.build).is_none()
                && !returns_only(&owner, export)
        })
        .collect();
    if !unknown.is_empty() {
        let names: Vec<&str> = unknown.iter().map(|export| export.name.as_str()).collect();
        log::info!(target: "Nvn", "entries the host driver does not know stop when called: {}", names.join(", "));
    }
    let functions = process.host_functions();
    let shading_rate = host.device.capabilities().shading_rate_tile.is_some();
    let addresses = (0..entries::ENTRIES)
        .map(|index| {
            if !entries::entry_in_build(index, release.build) {
                return Ok(0);
            }
            functions.register(HostFunction {
                name: entries::name(index),
                facility: Some(HostFunctionFacility::HostDriver),
                call: entries::body(index, release.family, shading_rate),
                data: index as u64,
            })
        })
        .collect::<Result<Box<[u64]>, _>>()
        .map_err(BindError::Full)?;
    let control_memory_return = functions
        .register(HostFunction {
            name: "nvnCommandBufferEndRecording continuation",
            facility: Some(HostFunctionFacility::HostDriver),
            call: commands::end_recording_after_control_callback,
            data: entries::index("nvnCommandBufferEndRecording")
                .expect("EndRecording has an NVN entry") as u64,
        })
        .map_err(BindError::Full)?;
    let unknown_addresses = (0..unknown.len())
        .map(|index| {
            functions.register(HostFunction {
                name: entries::UNKNOWN_ENTRY,
                facility: Some(HostFunctionFacility::HostDriver),
                call: entries::unknown_entry,
                data: index as u64,
            })
        })
        .collect::<Result<Vec<u64>, _>>()
        .map_err(BindError::Full)?;
    let mut redirected: Vec<(&module::Export, u64)> = named
        .iter()
        .map(|&(export, index)| (export, addresses[index]))
        .chain(unknown.iter().copied().zip(unknown_addresses))
        .collect();
    if let Some((export, _)) = redirected
        .iter()
        .find(|&&(export, target)| export.size < Code::branch_to(target).len as u64)
    {
        return Err(BindError::Small {
            name: export.name.clone(),
            size: export.size,
        });
    }
    // Each procedure the game's lookup answers for one name alone branches to its entry as an
    // export does, and the lookup answers it, so a mod that patches a looked-up procedure patches
    // code that reaches the entry. A procedure with fewer bytes of its own than the branch keeps
    // the entry's host function as its answer, which a mod cannot patch.
    let mut answers = addresses.clone();
    let mut looked_up = Vec::new();
    for procedure in procedures {
        let address = sdk.base_address + procedure.offset;
        let exported = redirected
            .iter()
            .find(|(export, _)| export.address == address)
            .map(|(export, _)| entries::build_index(&export.name, release.build));
        let fits = procedure.size >= Code::branch_to(addresses[procedure.index]).len as u64;
        match exported {
            Some(index) if index == Some(procedure.index) => answers[procedure.index] = address,
            None if fits => {
                answers[procedure.index] = address;
                looked_up.push((
                    module::Export {
                        name: entries::name(procedure.index).to_owned(),
                        address,
                        size: procedure.size,
                        function: true,
                    },
                    procedure.index,
                ));
            }
            _ => {}
        }
    }
    redirected.extend(
        looked_up
            .iter()
            .map(|(procedure, index)| (procedure, addresses[*index])),
    );
    let patches = patch(&owner, &redirected)?;
    let unknown = unknown.iter().map(|export| export.name.clone()).collect();
    let shared = Shared {
        timeline: Arc::new(Timeline::new(
            process.scheduler_wake(),
            host.gpu.host_driver_waker(),
        )),
        submissions: Arc::new(Submissions::default()),
        memory: owner.clone(),
        epoch: std::time::Instant::now(),
        runs: entries::runs(release.family),
        uniform_pages: Arc::new(pools::UniformPages::new()),
        family: release.family,
        unsaved_surfaces: Arc::default(),
        finalized_pools: Default::default(),
        open_saves: Arc::default(),
        recordings: Arc::default(),
        created_programs: Arc::default(),
    };
    let graphics_constant_buffer_size = release.build.graphics_constant_buffer_size;
    let driver = Driver::new(
        release,
        gate,
        nvrm_mem,
        entries::BoundEntries { answers, unknown },
        control_memory_return,
        shared.clone(),
        host,
    );
    if !functions.set_owner(Arc::new(driver)) {
        restore(&owner, &patches);
        return Err(BindError::AlreadyBound);
    }
    // A call that dispatches to a redirected export or procedure reaches its host function
    // without running the branch, while the branch is there.
    for &(export, target) in &redirected {
        functions.redirect(export.address, target, Code::branch_to(target).bytes());
    }
    host.gpu.install_host_driver(
        Box::new(Executor::new(shared, graphics_constant_buffer_size, host)),
        owner.clone(),
    );
    Ok(Binding::Bound {
        sdk_build_id: sdk.build_id,
    })
}

/// Whether `bind` selects the host driver for `process` on `device` when `path` is the setting:
/// false when the setting leaves the game on the emulated GPU, and the error that stops `bind`
/// before it changes anything otherwise. It reads the process's modules and changes nothing.
///
/// `bind` can refuse after this accepts: where an export is shorter than the branch to the
/// host function registered for it (`BindError::Small`), which depends on that function's
/// address, or where the process's host function table is full (`BindError::Full`). Shaders
/// prepared for the host driver are then not the ones play asks for.
pub fn selects(
    process: &Process,
    path: GpuPath,
    device: &Arc<jinnxd_vulkan::Device>,
) -> Result<bool, BindError> {
    select(process, path, device).map(|selected| selected.is_some())
}

/// What `bind` reads from the process before it changes anything.
struct Selected {
    owner: RetainedProcessMemory,
    /// The module that links the game's driver.
    sdk: jinnxd_kernel::ModuleInfo,
    exports: Vec<module::Export>,
    release: release::BoundRelease,
    procedures: Vec<release::Procedure>,
    gate: inline_gate::InlineGate,
}

/// Finds the game's driver and checks that the host driver serves it on `device`; none when
/// `path` leaves the game on the emulated GPU.
fn select(
    process: &Process,
    path: GpuPath,
    device: &Arc<jinnxd_vulkan::Device>,
) -> Result<Option<Selected>, BindError> {
    if path == GpuPath::Emulated {
        return Ok(None);
    }
    let memory = process.memory().ok_or(BindError::NoDriver)?;
    if memory.metadata().architecture() == ProcessArchitecture::Aarch32 {
        return Err(BindError::Aarch32);
    }
    device_support(device)?;
    let owner = memory.retained_owner();
    // Only the dynamic section and symbols of each module are read; the whole image only of the
    // module that exports the loader.
    let found = memory
        .modules()
        .iter()
        .filter_map(|module| Some((module, module::exports(&owner, module)?)))
        .find(|(_, exports)| exports.iter().any(|export| export.name == BOOTSTRAP_LOADER));
    let Some((sdk, exports)) = found else {
        return Err(BindError::NoDriver);
    };
    let image =
        module::ModuleImage::read(&owner, sdk).map_err(|error| BindError::Release(error.into()))?;
    let (release, procedures) = release::read(&image).map_err(BindError::Release)?;
    drop(image);
    if release.family.control.isa() == jinnxd_shader::ShaderIsa::Ampere {
        let features = device.enabled_features();
        if !features.task_shader || !features.mesh_shader {
            return Err(BindError::MeshShaders);
        }
    }
    let gate = inline_gate::InlineGate::find(&exports, release.family, &owner)?;
    Ok(Some(Selected {
        sdk: sdk.clone(),
        owner,
        exports,
        release,
        procedures,
        gate,
    }))
}

/// Whether `device` has what the driver requires: 64-bit buffer device addresses,
/// conditional rendering, which render conditions gate draws with, and timeline semaphores
/// whose values may lie as far apart as the driver's submissions signal them.
fn device_support(device: &Arc<jinnxd_vulkan::Device>) -> Result<(), BindError> {
    if !device.has_host_driver_device_addresses() {
        return Err(BindError::DeviceAddresses);
    }
    if !device.supports_driver_conditional() {
        return Err(BindError::ConditionalRendering);
    }
    if !device.enabled_features().timeline_semaphore {
        return Err(BindError::TimelineSemaphores);
    }
    // Programs read the texture and sampler pools through pool heaps and pool-indexed image and
    // texel buffer arrays through persistent sets; the executor writes all of them in place
    // while commands that bound them are pending.
    let pool_arrays = [
        vk::DescriptorType::SAMPLER,
        vk::DescriptorType::SAMPLED_IMAGE,
        vk::DescriptorType::STORAGE_IMAGE,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    ];
    if !pool_arrays
        .into_iter()
        .all(|kind| device.supports_persistent_array(kind))
    {
        return Err(BindError::PoolArrays);
    }
    Ok(())
}

/// Returns an external host-memory import handle if `device` supports and passes all
/// required pool buffer binding checks.
pub(crate) fn guest_memory_import(
    device: &Arc<jinnxd_vulkan::Device>,
) -> Option<jinnxd_vulkan::GuestMemoryImport> {
    let capabilities = device.capabilities();
    if !(capabilities.guest_memory_bindings && device.probe_guest_memory_bindings().is_ok()) {
        return None;
    }
    capabilities.device_addresses.import().ok()
}

/// Whether `export`'s code is a lone `ret`.
fn returns_only(memory: &RetainedProcessMemory, export: &module::Export) -> bool {
    let mut code = [0; RETURN_ONLY.len()];
    export.size == RETURN_ONLY.len() as u64
        && memory.read_mapped(export.address, &mut code).is_ok()
        && code == RETURN_ONLY
}

/// Writes each redirected export's or procedure's branch over its start and returns each one's
/// address and original bytes; when a write fails, the ones already written are restored.
fn patch(
    memory: &RetainedProcessMemory,
    redirected: &[(&module::Export, u64)],
) -> Result<Vec<(u64, Code)>, BindError> {
    let mut patches = Vec::with_capacity(redirected.len());
    for &(export, target) in redirected {
        let branch = Code::branch_to(target);
        let mut original = Code {
            bytes: [0; Code::LONGEST],
            len: branch.len,
        };
        let written = memory
            .read_mapped(export.address, &mut original.bytes[..branch.len])
            .and_then(|()| memory.write_mapped(export.address, branch.bytes()));
        if let Err(error) = written {
            restore(memory, &patches);
            return Err(BindError::Patch {
                name: export.name.clone(),
                error,
            });
        }
        patches.push((export.address, original));
    }
    Ok(patches)
}
/// Writes back the original bytes of redirected exports and procedures.
fn restore(memory: &RetainedProcessMemory, patches: &[(u64, Code)]) {
    for (address, original) in patches {
        // The bytes were read from and written to this mapping moments before.
        if let Err(error) = memory.write_mapped(*address, original.bytes()) {
            log::error!(target: "Nvn", "cannot restore the export at {address:#x}: {error:?}");
        }
    }
}

/// Code written over a redirected export's entry, or the entry's bytes it replaced.
#[derive(Clone, Copy)]
struct Code {
    bytes: [u8; Code::LONGEST],
    len: usize,
}

impl Code {
    /// The bytes of the longest branch.
    const LONGEST: usize = 16;

    /// A branch to `target` that clobbers only `x16`, which AAPCS64 reserves for exactly this
    /// use. A low host address needs one MOVZ and a BR, so the branch fits
    /// an exported getter consisting of a load and a return.
    fn branch_to(target: u64) -> Self {
        const MOVZ_X16: u32 = 0xd280_0010;
        const MOVK_X16_LSL_16: u32 = 0xf2a0_0010;
        const LDR_X16_PLUS_8: u32 = 0x5800_0050;
        const BR_X16: u32 = 0xd61f_0200;
        const IMMEDIATE_SHIFT: u32 = 5;
        let mut code = Self {
            bytes: [0; Self::LONGEST],
            len: 0,
        };
        match u32::try_from(target) {
            Ok(target) => {
                let low = target & 0xffff;
                let high = target >> 16;
                code.push(&(MOVZ_X16 | low << IMMEDIATE_SHIFT).to_le_bytes());
                if high != 0 {
                    code.push(&(MOVK_X16_LSL_16 | high << IMMEDIATE_SHIFT).to_le_bytes());
                }
                code.push(&BR_X16.to_le_bytes());
            }
            Err(_) => {
                code.push(&LDR_X16_PLUS_8.to_le_bytes());
                code.push(&BR_X16.to_le_bytes());
                code.push(&target.to_le_bytes());
            }
        }
        code
    }
    fn push(&mut self, bytes: &[u8]) {
        self.bytes[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
    }
    fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}
