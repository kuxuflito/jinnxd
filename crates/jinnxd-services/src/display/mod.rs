//! VI and Android buffer queues share the existing kernel, NV and GPU owners.
pub mod adjunct;
mod buffer;
pub mod capture;
mod frame;
mod host_native_window;
mod host_window;
mod native;
mod pacing;
mod parcel;
mod queue;
mod servers;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
mod vi;
use crate::{
    applet::{layers::IndirectLayers, state::AppletState},
    nv::NvDriver,
    system::settings::SettingsState,
};
pub use buffer::AndroidFence;
pub use frame::DisplaySource;
pub use host_native_window::{HostNativeWindow, NativeWindowError};
pub use host_window::{COLOR_FORMAT_A8B8G8R8, Dequeued, HostSurface, HostWindow, HostWindowError};
use jinnxd_ipc::{ServiceFault, ServiceObject};
use jinnxd_kernel::{ReadableEvent, RetainedProcessMemory, WritableEvent, event_pair};
pub(crate) use native::{BufferSlots, EventIds, NativePresentation};
use parcel::fault;
use queue::BufferQueue;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex, RwLock, Weak,
        atomic::{AtomicBool, AtomicU32},
    },
};

/// The runtime resolves its existing process owner; display does not register
/// another copy of guest memory or GPU caches.
pub trait DisplayProcesses: Send + Sync {
    fn memory(&self, pid: u64) -> Option<RetainedProcessMemory>;
}
impl DisplayProcesses for jinnxd_kernel::KernelRegistry {
    fn memory(&self, pid: u64) -> Option<RetainedProcessMemory> {
        self.process(pid)
            .map(|process| process.resources.memory.clone())
    }
}
#[derive(Clone, Copy, PartialEq)]
enum LayerState {
    Closed,
    Open,
    Stray,
}
struct Layer {
    binder: i32,
    queue: Arc<BufferQueue>,
    state: LayerState,
}
#[derive(Default)]
struct Layers {
    entries: BTreeMap<i64, Layer>,
    next_binder: i32,
    render: i64,
}

/// Events a display client owns that signal at every vsync, by the client's
/// slot; an empty slot signals nothing.
#[derive(Default)]
pub(crate) struct VsyncEvents(pub(crate) Mutex<Vec<Option<WritableEvent>>>);

pub struct DisplayManager {
    pub(crate) nv: Arc<NvDriver>,
    pub(crate) processes: Arc<dyn DisplayProcesses>,
    pub(crate) applets: Arc<AppletState>,
    pub(crate) indirect: Arc<IndirectLayers>,
    pub(crate) settings: Arc<RwLock<SettingsState>>,
    layers: Mutex<Layers>,
    frames: Mutex<VecDeque<jinnxd_gpu::DisplayFrame>>,
    /// Switch 2 presentations waiting for their fences, in submission order.
    native: Mutex<VecDeque<NativePresentation>>,
    native_layers: Mutex<BTreeMap<(u64, u64), Arc<BufferSlots>>>,
    frame_fault: Mutex<Option<String>>,
    available: Arc<AtomicU32>,
    ready_waiters: Mutex<Vec<(Arc<AtomicBool>, jinnxd_gpu::SyncpointWaiter)>>,
    vsync_read: ReadableEvent,
    vsync_write: WritableEvent,
    /// Further events each vsync signals; an entry ends with its owner.
    vsync_events: Mutex<Vec<Weak<VsyncEvents>>>,
    pacing: Arc<pacing::Pacing>,
    aspect: RwLock<(bool, f32, f32)>,
    no_vsync_capability: bool,
    ticks: crate::system::time::TickSource,
    statistics: Arc<jinnxd_common::statistics::PerformanceStatistics>,
    host_display_identity: RwLock<Option<Vec<u8>>>,
}
impl DisplayManager {
    pub fn new(
        nv: Arc<NvDriver>,
        processes: Arc<dyn DisplayProcesses>,
        applets: Arc<AppletState>,
        indirect: Arc<IndirectLayers>,
        settings: Arc<RwLock<SettingsState>>,
        no_vsync_capability: bool,
        ticks: crate::system::time::TickSource,
    ) -> std::io::Result<Arc<Self>> {
        let (vsync_read, vsync_write) = event_pair(&nv.scheduler_wake());
        let manager = Arc::new(Self {
            nv,
            processes,
            applets,
            indirect,
            settings,
            layers: Mutex::default(),
            frames: Mutex::default(),
            native: Mutex::default(),
            native_layers: Mutex::default(),
            frame_fault: Mutex::default(),
            available: Arc::default(),
            ready_waiters: Mutex::default(),
            statistics: Arc::default(),
            vsync_read,
            vsync_write,
            vsync_events: Mutex::default(),
            no_vsync_capability,
            ticks,
            host_display_identity: RwLock::default(),
            pacing: pacing::Pacing::new(),
            aspect: RwLock::new((false, 16.0, 9.0)),
        });
        manager.pacing.start(Arc::downgrade(&manager))?;
        Ok(manager)
    }
    pub fn statistics(&self) -> Arc<jinnxd_common::statistics::PerformanceStatistics> {
        self.statistics.clone()
    }
    fn create(&self, owner: u64, state: LayerState) -> Result<(i64, i32), ServiceFault> {
        let mut layers = self.layers.lock().unwrap();
        let id = layers
            .entries
            .keys()
            .next_back()
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| fault("display layer IDs exhausted"))?;
        layers.next_binder = layers
            .next_binder
            .checked_add(1)
            .ok_or_else(|| fault("binder IDs exhausted"))?;
        let binder = layers.next_binder;
        log::info!(target: "SurfaceFlinger", "CreateLayerFromId: Creating layer {id}");
        layers.entries.insert(
            id,
            Layer {
                binder,
                queue: BufferQueue::new(
                    owner,
                    self.nv.clone(),
                    self.pacing.clone(),
                    self.ticks.clone(),
                    self.statistics.clone(),
                ),
                state,
            },
        );
        Ok((id, binder))
    }
    fn open(&self, id: i64) -> Result<i32, u32> {
        let mut layers = self.layers.lock().unwrap();
        let layer = layers
            .entries
            .get_mut(&id)
            .filter(|l| l.state == LayerState::Closed)
            .ok_or(vi::error(1))?;
        layer.state = LayerState::Open;
        let binder = layer.binder;
        layers.render = id;
        Ok(binder)
    }
    fn close(&self, id: i64) -> u32 {
        let mut layers = self.layers.lock().unwrap();
        let Some(layer) = layers.entries.get_mut(&id) else {
            log::error!(target: "SurfaceFlinger", "CloseLayer: Failed to close layer {id}");
            return vi::error(7);
        };
        if layer.state == LayerState::Open {
            layer.state = LayerState::Closed;
        }
        if layers.render == id {
            layers.render = layers.entries.keys().next_back().copied().unwrap_or(0);
        }
        0
    }
    fn destroy(&self, id: i64, stray: bool) -> u32 {
        let mut layers = self.layers.lock().unwrap();
        let (caller, kind) = if stray {
            ("DestroyStrayLayer", "stray")
        } else {
            ("DestroyManagedLayer", "managed")
        };
        let Some(layer) = layers.entries.get(&id) else {
            log::error!(
                target: "SurfaceFlinger",
                "{caller}: Failed to destroy {kind} layer {id} (not found)"
            );
            return vi::error(7);
        };
        if (layer.state == LayerState::Stray) != stray {
            log::error!(
                target: "SurfaceFlinger",
                "{caller}: Failed to destroy {kind} layer {id} (permission denied)"
            );
            return vi::error(5);
        }
        let open = layer.state == LayerState::Open;
        let layer = layers.entries.remove(&id).unwrap();
        if (stray || open) && layers.render == id {
            layers.render = layers.entries.keys().next_back().copied().unwrap_or(0);
        }
        drop(layers);
        layer.queue.shutdown();
        0
    }
    fn binder(&self, id: i32) -> Option<Arc<BufferQueue>> {
        self.layers
            .lock()
            .unwrap()
            .entries
            .values()
            .find(|l| l.binder == id)
            .map(|l| l.queue.clone())
    }
    pub fn set_render_layer(&self, id: i64) {
        self.layers.lock().unwrap().render = id;
    }
    pub fn set_host_display_identity(&self, identity: Option<Vec<u8>>) {
        *self.host_display_identity.write().unwrap() = identity;
    }
    pub fn set_aspect(&self, stretched: bool, x: f32, y: f32) {
        *self.aspect.write().unwrap() = (stretched, x, y);
    }
    pub fn configure_pacing(
        &self,
        target_hz: u64,
        tick_scalar: u32,
        unbounded: bool,
    ) -> Result<(), ServiceFault> {
        self.pacing.configure(target_hz, tick_scalar, unbounded)
    }
    /// Whether frames are paced without a limit.
    pub fn unbounded_pacing(&self) -> bool {
        self.pacing.unbounded()
    }
    pub fn shutdown(&self) {
        self.pacing.stop();
        self.frames.lock().unwrap().clear();
        self.native.lock().unwrap().clear();
        self.ready_waiters.lock().unwrap().clear();
        for layer in self.layers.lock().unwrap().entries.values() {
            layer.queue.shutdown();
        }
    }
    pub fn signal_vsync(&self) {
        self.vsync_write.signal();
        self.vsync_events.lock().unwrap().retain(|events| {
            let Some(events) = events.upgrade() else {
                return false;
            };
            for event in events.0.lock().unwrap().iter().flatten() {
                event.signal();
            }
            true
        });
    }
    /// Whether the console is docked, which selects the output resolution.
    pub(crate) fn docked(&self) -> bool {
        self.settings.read().unwrap().docked
    }
    /// Signals `events` at every vsync for as long as they exist.
    pub(crate) fn add_vsync_events(&self, events: &Arc<VsyncEvents>) {
        self.vsync_events
            .lock()
            .unwrap()
            .push(Arc::downgrade(events));
    }
    pub fn frame_source(self: &Arc<Self>) -> DisplaySource {
        DisplaySource(self.clone())
    }
    pub fn root(self: &Arc<Self>, service_type: u32) -> ServiceObject {
        Arc::new(vi::Root {
            manager: self.clone(),
            kind: service_type,
        })
    }
}
impl crate::applet::seams::DisplayLayers for DisplayManager {
    fn create_layer(&self, pid: u64) -> Result<i64, ServiceFault> {
        self.create(pid, LayerState::Closed).map(|p| p.0)
    }
    fn set_render_layer(&self, layer: i64) -> Result<(), ServiceFault> {
        DisplayManager::set_render_layer(self, layer);
        Ok(())
    }
}
impl Drop for DisplayManager {
    fn drop(&mut self) {
        self.pacing.stop();
        self.frames.lock().unwrap().clear();
        self.native.get_mut().unwrap().clear();
        self.ready_waiters.lock().unwrap().clear();
        for layer in self.layers.get_mut().unwrap().entries.values() {
            layer.queue.shutdown();
        }
    }
}
