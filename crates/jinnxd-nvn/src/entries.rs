//! The driver's entries: one host function per name, the lookup that hands their addresses to
//! the game, and the record of which entries the game calls.
use super::{
    BOOTSTRAP_LOADER, commands, device, dlss, event,
    executor::{Submissions, Work, WorkClaim},
    fields::{self, Accessor, Field},
    groups, guest,
    images::UnsavedSurfaces,
    memory, names,
    objects::{Objects, recording::RecordingObjects},
    pools::UniformPages,
    program, queue, record,
    release::{
        BoundRelease,
        family::{BuildFacts, Family},
    },
    sampler, state, surface, sync, texels, texture,
    timeline::Timeline,
    virtual_pools, window,
};
use crate::inline_gate::InlineGate;
use jinnxd_cpu::guest::{HostCall, HostCallFailed, HostFunctionCall};
use jinnxd_gpu::{FinalizedPools, HostDriverUnsupported, OpenSaves};
use std::{
    ops::Range,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

/// Every entry in `names`, then the bootstrap loader.
pub(crate) const ENTRIES: usize = BOOTSTRAP_INDEX + 1;
const BOOTSTRAP_INDEX: usize = names::COUNT;
const UNCALLED: u64 = u64::MAX;
/// The longest entry name a lookup reads from guest memory.
const MAX_NAME: usize = 128;

/// How an entry is implemented.
#[derive(Clone)]
pub(crate) enum Entry {
    Call(HostFunctionCall),
    /// Stores or loads fields of the object in `x0` (`fields::access`).
    Access(Accessor),
    /// Records a command in the command buffer in `x0` (`record::record`).
    Record(&'static record::Recorded),
}

impl Entry {
    pub(crate) const fn set(fields: &'static [Field]) -> Self {
        Self::Access(Accessor::Set(fields))
    }
    pub(crate) const fn set_marked(value: Field, set: Field) -> Self {
        Self::Access(Accessor::SetMarked { value, set })
    }
    pub(crate) const fn set_floats(fields: &'static [Field]) -> Self {
        Self::Access(Accessor::SetFloats(fields))
    }
    pub(crate) const fn get(field: Field) -> Self {
        Self::Access(Accessor::Get(field))
    }
    pub(crate) const fn get_float(field: Field) -> Self {
        Self::Access(Accessor::GetFloat(field))
    }
    pub(crate) const fn get_through(fields: &'static [Field]) -> Self {
        Self::Access(Accessor::GetThrough(fields))
    }
    pub(crate) const fn get_if_set(value: Field, set: Field) -> Self {
        Self::Access(Accessor::GetIfSet { value, set })
    }
    pub(crate) const fn defaults(cleared: Range<u32>, values: &'static [(Field, u64)]) -> Self {
        Self::Access(Accessor::Defaults { cleared, values })
    }
    pub(crate) const fn set_from(offset: u32, length: u32) -> Self {
        Self::Access(Accessor::SetFrom { offset, length })
    }
    pub(crate) const fn get_into(offset: u32, length: u32) -> Self {
        Self::Access(Accessor::GetInto { offset, length })
    }
    pub(crate) const fn constant(value: u64) -> Self {
        Self::Access(Accessor::Constant(value))
    }
    pub(crate) const NOTHING: Self = Self::Access(Accessor::Nothing);
    pub(crate) const fn set_bits(fields: &'static [fields::Bits]) -> Self {
        Self::Access(Accessor::SetBits(fields))
    }
    pub(crate) const fn get_bits(bits: fields::Bits) -> Self {
        Self::Access(Accessor::GetBits(bits))
    }
    pub(crate) const fn get_bits_through(fields: &'static [fields::Bits]) -> Self {
        Self::Access(Accessor::GetBitsThrough(fields))
    }
}

/// The implemented entries of the objects; the command buffer's commands are in `groups`.
const MODULES: &[&[(&str, Entry)]] = &[
    &[
        (BOOTSTRAP_LOADER, Entry::Call(bootstrap_loader)),
        (
            "nvnDeviceGetProcAddress",
            Entry::Call(device_get_proc_address),
        ),
    ],
    device::ENTRIES,
    queue::ENTRIES,
    memory::ENTRIES,
    virtual_pools::ENTRIES,
    event::ENTRIES,
    sync::ENTRIES,
    commands::ENTRIES,
    texture::ENTRIES,
    sampler::ENTRIES,
    sampler::GETTERS,
    program::ENTRIES,
    window::ENTRIES,
    texels::ENTRIES,
    surface::ENTRIES,
    state::ENTRIES,
];

const SWITCH2_MODULES: &[&[(&str, Entry)]] = &[
    dlss::ENTRIES,
    groups::calls::SWITCH2_ENTRIES,
    groups::draws::SWITCH2_ENTRIES,
    groups::state::SWITCH2_ENTRIES,
];

pub(crate) fn name(index: usize) -> &'static str {
    names::name(index).unwrap_or(BOOTSTRAP_LOADER)
}
/// The entry index of `name`.
pub(crate) fn index(name: &str) -> Option<usize> {
    if name == BOOTSTRAP_LOADER {
        return Some(BOOTSTRAP_INDEX);
    }
    names::index(name)
}

/// Whether the host recognizes the entry for this build.
pub(crate) fn entry_in_build(index: usize, build: &BuildFacts) -> bool {
    index == BOOTSTRAP_INDEX || build.name_set.includes(index)
}

/// The entry index for a name recognized by this build.
pub(crate) fn build_index(name: &str, build: &BuildFacts) -> Option<usize> {
    index(name).filter(|&index| entry_in_build(index, build))
}

fn implementation(index: usize, family: &Family) -> Option<Entry> {
    let name = name(index);
    let switch2 = if family.switch2 { SWITCH2_MODULES } else { &[] };
    switch2
        .iter()
        .chain(MODULES)
        .chain(groups::GROUPS)
        .flat_map(|module| module.iter())
        .find(|(entry, _)| *entry == name)
        .map(|(_, entry)| entry.clone())
}
/// How the executor runs the commands each entry records, by entry index; none for an entry
/// that records none.
pub(crate) fn runs(family: &Family) -> Arc<[Option<record::Run>]> {
    (0..ENTRIES)
        .map(|index| match implementation(index, family) {
            Some(Entry::Record(recorded)) => Some(recorded.run),
            _ => None,
        })
        .collect()
}
pub(crate) fn body(index: usize, family: &Family, shading_rate: bool) -> HostFunctionCall {
    if !shading_rate
        && groups::shading_rate::ENTRIES
            .iter()
            .any(|(entry, _)| *entry == name(index))
    {
        return commands::charge_only;
    }
    match implementation(index, family) {
        Some(Entry::Call(call)) => call,
        Some(Entry::Access(_)) => access,
        Some(Entry::Record(recorded)) => recorded.body.unwrap_or(record::record),
        None => unimplemented,
    }
}

/// What a driver's entries and its executor share.
#[derive(Clone)]
pub(crate) struct Shared {
    pub(crate) timeline: Arc<Timeline>,
    pub(crate) submissions: Arc<Submissions>,
    /// The process memory the driver runs in.
    pub(crate) memory: jinnxd_kernel::RetainedProcessMemory,
    /// The origin of the device's timestamps.
    pub(crate) epoch: Instant,
    /// How the executor runs each entry's commands (`runs`), which submission reads too.
    pub(crate) runs: Arc<[Option<record::Run>]>,
    pub(crate) uniform_pages: Arc<UniformPages>,
    /// The API family of the game's driver.
    pub(crate) family: &'static Family,
    pub(crate) unsaved_surfaces: Arc<UnsavedSurfaces>,
    /// The pools whose storage the game finalized, until the executor retires them.
    pub(crate) finalized_pools: FinalizedPools,
    /// The saves of textures whose storage may lack GPU writes, which event polls protect.
    pub(crate) open_saves: Arc<OpenSaves>,
    /// The published recordings, whose reach the executor prepares.
    pub(crate) recordings: Arc<crate::commands::RecordingSnapshots>,
    /// The program contents no draw has used, which the executor's threads make ready.
    pub(crate) created_programs: Arc<crate::draw::CreatedPrograms>,
}

/// What bind established about the entries: the address the lookup answers for each, and the
/// exports outside the build's name set, which stop when called.
pub(crate) struct BoundEntries {
    /// The address the lookup answers for each entry, by index: the game's own procedure where
    /// bind redirected that procedure to the entry, the entry's host function otherwise.
    pub(crate) answers: Box<[u64]>,
    /// The names of the `nvn` functions the driver module exports outside its name set, by the
    /// data of their branch's body.
    pub(crate) unknown: Box<[String]>,
}

/// The state every entry shares.
pub(crate) struct Driver {
    release: BoundRelease,
    pub(crate) inline_gate: InlineGate,
    entries: BoundEntries,
    accessors: Box<[Option<Accessor>]>,
    records: Box<[Option<&'static record::Recorded>]>,
    control_memory_return: u64,
    objects: Mutex<Objects>,
    /// The objects' pool ranges, published after each change so that a submission reads them
    /// without the objects mutex.
    pool_ranges: arc_swap::ArcSwap<crate::pools::PoolRanges>,
    pub(crate) recording_objects: RecordingObjects,
    shared: Shared,
    gpu: jinnxd_gpu::GpuRuntime,
    display: Option<Arc<jinnxd_services::display::DisplayManager>>,
    nv: Option<Arc<jinnxd_services::nv::NvDriver>>,
    gsv: Option<Arc<jinnxd_services::gsv::GraphicsSystem>>,
    /// The nnSdk's `NvRmMem` handle tree, for builds whose layout is recorded.
    nvrm_mem: Option<crate::nvrm_mem::Tree>,
    process_id: u64,
    /// First-call ordinals, or UNCALLED. Atomics order concurrent observations without logging,
    /// growing storage or taking a lock while an entry records.
    called: Box<[AtomicU64]>,
    call_order: AtomicU64,
}
impl Driver {
    pub(crate) fn new(
        release: BoundRelease,
        inline_gate: InlineGate,
        nvrm_mem: Option<crate::nvrm_mem::Tree>,
        entries: BoundEntries,
        control_memory_return: u64,
        shared: Shared,
        host: &crate::Host<'_>,
    ) -> Self {
        let recording_objects = RecordingObjects::new(shared.recordings.clone());
        let family = release.family;
        Self {
            release,
            inline_gate,
            control_memory_return,
            shared,
            gpu: host.gpu.clone(),
            display: host.display.clone(),
            nv: host.nv.clone(),
            gsv: host.gsv.clone(),
            nvrm_mem,
            process_id: host.process_id,
            accessors: (0..entries.answers.len())
                .map(|index| match implementation(index, family) {
                    Some(Entry::Access(accessor)) => Some(accessor),
                    _ => None,
                })
                .collect(),
            records: (0..entries.answers.len())
                .map(|index| match implementation(index, family) {
                    Some(Entry::Record(recorded)) => Some(recorded),
                    _ => None,
                })
                .collect(),
            called: entries
                .answers
                .iter()
                .map(|_| AtomicU64::new(UNCALLED))
                .collect(),
            call_order: AtomicU64::new(0),
            entries,
            objects: Mutex::default(),
            pool_ranges: arc_swap::ArcSwap::from_pointee(Default::default()),
            recording_objects,
        }
    }
    pub(crate) fn control_memory_return(&self) -> u64 {
        self.control_memory_return
    }

    /// The driver of the calling entry's table.
    pub(crate) fn enter<'a>(call: &HostCall<'a>) -> &'a Self {
        let driver = call
            .owner::<Self>()
            .expect("NVN entries are registered by their driver");
        let called = &driver.called[call.data() as usize];
        if called.load(Ordering::Relaxed) == UNCALLED {
            let order = driver.call_order.fetch_add(1, Ordering::Relaxed);
            called.fetch_min(order, Ordering::Relaxed);
        }
        driver
    }

    pub(crate) fn release(&self) -> &BoundRelease {
        &self.release
    }
    pub(crate) fn epoch(&self) -> Instant {
        self.shared.epoch
    }
    pub(crate) fn objects(&self) -> MutexGuard<'_, Objects> {
        self.objects.lock().unwrap()
    }
    /// The live pools' storage ranges as last published.
    pub(crate) fn pool_ranges(&self) -> crate::pools::PoolRanges {
        crate::pools::PoolRanges::clone(&self.pool_ranges.load())
    }
    /// Publishes the objects' pool ranges after a change, once the work that adds or releases
    /// the pool is queued: a submission that sees a pool then queues its work after the pool's.
    pub(crate) fn publish_pool_ranges(&self, objects: &Objects) {
        self.pool_ranges
            .store(Arc::new(objects.pool_ranges.clone()));
    }
    /// An nvmap handle over `size` bytes of process memory at `address`; none without the nvmap
    /// driver or with its handles exhausted.
    pub(crate) fn nvmap_handle(&self, address: u64, size: u32) -> Option<u32> {
        self.nv.as_ref()?.create_allocated_map(address, size)
    }
    pub(crate) fn release_nvmap_handle(&self, handle: u32) {
        if let Some(nv) = &self.nv {
            nv.release_map(handle);
        }
    }
    pub(crate) fn gsv(&self) -> Option<&jinnxd_services::gsv::GraphicsSystem> {
        self.gsv.as_deref()
    }
    pub(crate) fn process_id(&self) -> u64 {
        self.process_id
    }
    pub(crate) fn nvrm_mem(&self) -> Option<&crate::nvrm_mem::Tree> {
        self.nvrm_mem.as_ref()
    }
    /// Whether the display paces frames without a limit, the setting a hotkey switches during a
    /// session; false without a display.
    pub(crate) fn unbounded_pacing(&self) -> bool {
        self.display
            .as_ref()
            .is_some_and(|display| display.unbounded_pacing())
    }
    /// The host producer of the layer the game opened; none without a display or before the
    /// game opens a layer.
    pub(crate) fn host_window(&self) -> Option<jinnxd_services::display::HostWindow> {
        self.display.as_ref()?.host_window(self.process_id)
    }
    pub(crate) fn host_native_window(
        &self,
        layer: u64,
        textures: usize,
    ) -> Result<
        jinnxd_services::display::HostNativeWindow,
        jinnxd_services::display::NativeWindowError,
    > {
        self.display
            .as_ref()
            .ok_or(jinnxd_services::display::NativeWindowError::NoLayer(layer))?
            .host_native_window(self.process_id, layer, self.memory(), textures)
    }
    /// The process memory the driver's host functions run in.
    pub(crate) fn memory(&self) -> &jinnxd_kernel::RetainedProcessMemory {
        &self.shared.memory
    }
    /// How the executor runs the commands entry `index` records; none for an entry that
    /// records none.
    pub(crate) fn run(&self, index: usize) -> Option<record::Run> {
        self.shared.runs[index]
    }
    pub(crate) fn recorded(&self, index: usize) -> &'static record::Recorded {
        self.records[index].expect("only recording entries append commands")
    }
    pub(crate) fn timeline(&self) -> &Arc<Timeline> {
        &self.shared.timeline
    }
    /// Guest syncpoints shared with the emulated GPU and NvRm services.
    pub(crate) fn syncpoints(&self) -> &jinnxd_gpu::SyncpointManager {
        self.gpu.syncpoints()
    }
    pub(crate) fn reserve_uniform(&self, address: u64, size: u64) {
        self.shared.uniform_pages.reserve(address, size);
    }
    /// Claims room for the `count` work items the calling entry queues, waiting while the
    /// executor is behind. `None` when the call restarts: the entry returns at once.
    pub(crate) fn claim_work(
        &self,
        call: &mut HostCall<'_>,
        count: usize,
    ) -> guest::Result<Option<WorkClaim<'_>>> {
        self.shared.submissions.claim(call, self, count)
    }
    /// Queues `work` for the executor in claimed room and tells the GPU thread.
    pub(crate) fn submit(
        &self,
        claim: &mut WorkClaim<'_>,
        work: Work,
    ) -> Result<(), jinnxd_gpu::HostDriverError> {
        claim.push(work)?;
        self.wake_executor();
        Ok(())
    }
    /// Queues passive resource state `work` in claimed room without immediately waking the GPU
    /// thread while the queue has plenty of headroom. Returns whether the caller should wake the
    /// executor after dropping any lock it holds, because queued work reached the batch threshold.
    pub(crate) fn enqueue_passive(
        &self,
        claim: &mut WorkClaim<'_>,
        work: Work,
    ) -> Result<bool, jinnxd_gpu::HostDriverError> {
        const PASSIVE_WAKE_THRESHOLD: usize = 256;
        claim.push(work)?;
        Ok(self.shared.submissions.outstanding() >= PASSIVE_WAKE_THRESHOLD)
    }
    /// The surfaces whose GPU writes have not reached their CPU-mappable storage.
    pub(crate) fn unsaved_surfaces(&self) -> &UnsavedSurfaces {
        &self.shared.unsaved_surfaces
    }
    pub(crate) fn open_saves(&self) -> &OpenSaves {
        &self.shared.open_saves
    }
    pub(crate) fn created_programs(&self) -> &crate::draw::CreatedPrograms {
        &self.shared.created_programs
    }
    pub(crate) fn finalized_pools(&self) -> &FinalizedPools {
        &self.shared.finalized_pools
    }
    pub(crate) fn submissions(&self) -> &Submissions {
        &self.shared.submissions
    }
    pub(crate) fn wake_executor(&self) {
        self.shared.timeline.work_arrived();
        self.gpu.host_driver_work();
    }
    pub(crate) fn queue_fence(
        &self,
        claim: &mut WorkClaim<'_>,
        queue: u32,
    ) -> Result<u64, jinnxd_gpu::HostDriverError> {
        let value = self
            .shared
            .submissions
            .fence(claim, queue, &self.shared.timeline)?;
        self.wake_executor();
        Ok(value)
    }
    /// Starts the queue's submitted work on the GPU.
    pub(crate) fn flush(
        &self,
        claim: &mut WorkClaim<'_>,
        queue: u32,
    ) -> Result<(), jinnxd_gpu::HostDriverError> {
        self.shared.submissions.flush(claim, queue)?;
        self.wake_executor();
        Ok(())
    }
    /// Records the presenting queue's position; returns its token and the fence value the
    /// presentation's completion reaches. In unbounded pacing the presentation takes no fence
    /// value, so nothing holds the window's textures after the display shows them.
    pub(crate) fn present(
        &self,
        claim: &mut WorkClaim<'_>,
        queue: u32,
        address: u64,
        pools: crate::pools::PoolRanges,
    ) -> Result<(u64, Option<u64>), jinnxd_gpu::HostDriverError> {
        let release = (!self.unbounded_pacing()).then_some(&*self.shared.timeline);
        let presented = self
            .shared
            .submissions
            .present(claim, queue, address, pools, release)?;
        self.wake_executor();
        Ok(presented)
    }
    /// The address the game gets for `name`; zero for a name the game's own driver does not
    /// answer, as that driver answers it.
    fn lookup(&self, name: &str) -> u64 {
        match index(name) {
            Some(index) if index == BOOTSTRAP_INDEX || self.release.answers(index) => {
                self.entries.answers[index]
            }
            _ => {
                log::warn!(target: "Nvn", "lookup of an entry the game's driver does not have: {name}");
                0
            }
        }
    }
}
impl Drop for Driver {
    fn drop(&mut self) {
        // The executor's threads that make programs ready end here when the executor cannot end
        // them: a GPU thread that panicked leaks it.
        self.shared.created_programs.close();
        let mut order: Vec<_> = self
            .called
            .iter()
            .enumerate()
            .filter_map(|(index, called)| {
                let order = called.load(Ordering::Relaxed);
                (order != UNCALLED).then_some((order, index))
            })
            .collect();
        order.sort_unstable_by_key(|&(order, _)| order);
        let called: Vec<_> = order.into_iter().map(|(_, index)| name(index)).collect();
        log::info!(target: "Nvn", "entries called, in first-call order: {}", called.join(", "));
    }
}
/// Reads the entry name at `address` and answers its address in `x0`.
fn answer_lookup(
    call: &mut HostCall<'_>,
    driver: &Driver,
    address: u64,
) -> Result<(), HostCallFailed> {
    let name = read_name(call, address).ok_or_else(|| {
        log::error!(target: "Nvn", "unreadable entry name at {address:#x}");
        HostCallFailed
    })?;
    let entry = driver.lookup(&name);
    guest::set_result(call, entry);
    Ok(())
}
fn read_name(call: &HostCall<'_>, address: u64) -> Option<String> {
    let mut bytes = Vec::new();
    for offset in 0..MAX_NAME as u64 {
        let mut byte = [0];
        call.memory()
            .read(address.checked_add(offset)?, &mut byte)
            .ok()?;
        if byte[0] == 0 {
            return String::from_utf8(bytes).ok();
        }
        bytes.push(byte[0]);
    }
    None
}

/// `nvnBootstrapLoader(name)`.
fn bootstrap_loader(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let driver = Driver::enter(call);
    let name = guest::argument(call, 0);
    answer_lookup(call, driver, name)
}

/// `nvnDeviceGetProcAddress(device, name)`.
fn device_get_proc_address(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let driver = Driver::enter(call);
    let name = guest::argument(call, 1);
    answer_lookup(call, driver, name)
}

/// Every entry described by an `Accessor`.
fn access(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let driver = Driver::enter(call);
    let accessor = driver.accessors[call.data() as usize]
        .clone()
        .expect("access is registered only for entries with an accessor");
    fields::access(call, accessor)
}

/// Shown for the body of exports outside the build's name set.
pub(crate) const UNKNOWN_ENTRY: &str = "an NVN entry the host driver does not know";

/// Stops an exported `nvn` function outside the build's name set with an error naming it.
pub(crate) fn unknown_entry(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    let driver = call
        .owner::<Driver>()
        .expect("NVN entries are registered by their driver");
    let name = driver.entries.unknown[call.data() as usize].clone();
    Err(call.fail(Box::new(HostDriverUnsupported {
        entry: name.into(),
        what: "an entry the host driver does not know".to_owned(),
    })))
}

/// Every entry the driver does not implement: the game stops with a fault naming the entry.
fn unimplemented(call: &mut HostCall<'_>) -> Result<(), HostCallFailed> {
    Driver::enter(call);
    Err(call.fail(crate::unsupported::unsupported(
        name(call.data() as usize),
        "this entry",
    )))
}
