//! The host NVN producer of a Switch 2 display layer. The display session and NVN share
//! the slot reservations, pacing and frame leases that keep a displayed texture live.
use super::{
    BufferSlots, Dequeued, DisplayManager, HostSurface, NativePresentation,
    native::{SlotClaim, WindowEvent},
};
use jinnxd_gpu::{DisplayCrop, DisplayError, DisplayFormat, DisplayFrameInfo, GobArrangement};
use jinnxd_kernel::{ReadableEvent, RetainedProcessMemory, event_pair};
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

/// The source of a native window initialization or presentation failure.
#[derive(Debug)]
pub enum NativeWindowError {
    NoLayer(u64),
    TextureCount(usize),
    Unacquired(usize),
    EmptyCrop([i32; 4]),
}

impl std::fmt::Display for NativeWindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoLayer(layer) => {
                write!(f, "Switch 2 display layer {layer:#x} has no registration")
            }
            Self::TextureCount(count) => write!(f, "native window contains {count} textures"),
            Self::Unacquired(slot) => write!(
                f,
                "native window texture {slot} has no acquired display slot"
            ),
            Self::EmptyCrop(crop) => write!(f, "native window crop {crop:?} is outside its image"),
        }
    }
}
impl std::error::Error for NativeWindowError {}

pub struct HostNativeWindow {
    display: Arc<DisplayManager>,
    owner: u64,
    memory: RetainedProcessMemory,
    slots: Arc<BufferSlots>,
    free: WindowEvent,
    acquired: Box<[Option<SlotClaim>]>,
    /// The GPU consumer releases texture indices independently of the layer's display slots.
    held_textures: Arc<AtomicU32>,
    next: usize,
    presented: u64,
}

impl DisplayManager {
    pub(crate) fn bind_native_layer(&self, owner: u64, layer: u64, slots: &Arc<BufferSlots>) {
        self.native_layers
            .lock()
            .unwrap()
            .insert((owner, layer), slots.clone());
    }
    pub(crate) fn unbind_native_layer(&self, owner: u64, layer: u64, slots: &Arc<BufferSlots>) {
        use std::collections::btree_map::Entry;
        let mut layers = self.native_layers.lock().unwrap();
        if let Entry::Occupied(entry) = layers.entry((owner, layer))
            && Arc::ptr_eq(entry.get(), slots)
        {
            entry.remove();
        }
    }

    pub(crate) fn unbind_native_session(&self, slots: &Arc<BufferSlots>) {
        self.native_layers
            .lock()
            .unwrap()
            .retain(|_, bound| !Arc::ptr_eq(bound, slots));
    }

    /// Binds to the same layer token the guest's display session registered.
    pub fn host_native_window(
        self: &Arc<Self>,
        owner: u64,
        layer: u64,
        memory: &RetainedProcessMemory,
        count: usize,
    ) -> Result<HostNativeWindow, NativeWindowError> {
        if !(1..=BufferSlots::COUNT as usize).contains(&count) {
            return Err(NativeWindowError::TextureCount(count));
        }
        let slots = self
            .native_layers
            .lock()
            .unwrap()
            .get(&(owner, layer))
            .cloned()
            .ok_or(NativeWindowError::NoLayer(layer))?;
        let free = Arc::new(event_pair(&self.nv.scheduler_wake()));
        let acquired = (0..count).map(|_| None).collect();
        Ok(HostNativeWindow {
            display: self.clone(),
            owner,
            memory: memory.clone(),
            slots,
            free,
            acquired,
            held_textures: Arc::default(),
            next: 0,
            presented: 0,
        })
    }
}

impl HostNativeWindow {
    pub fn free_event(&self) -> &ReadableEvent {
        &self.free.0
    }

    /// Reserves a free active texture until its presented frame retires, arming the window's
    /// event before reporting a wait.
    pub fn dequeue(&mut self, active: usize) -> Dequeued {
        let acquired = self.try_dequeue(active);
        if matches!(acquired, Dequeued::WouldBlock) {
            self.slots.arm(&self.free);
            return self.try_dequeue(active);
        }
        acquired
    }

    fn try_dequeue(&mut self, active: usize) -> Dequeued {
        let mut available = self.slots.available();
        if available == 0 {
            return Dequeued::WouldBlock;
        }
        let active = active.min(self.acquired.len());
        let held = self.held_textures.load(Ordering::Acquire);
        let Some(image) = (0..active)
            .map(|offset| (self.next + offset) % active)
            .find(|image| held & (1 << image) == 0)
        else {
            return Dequeued::WouldBlock;
        };
        while available != 0 {
            let slot = available.trailing_zeros();
            if let Some(mut claim) = self.slots.reserve(slot) {
                claim.hold_texture(&self.held_textures, image);
                self.acquired[image] = Some(claim);
                self.next = image + 1;
                return Dequeued::Slot(image);
            }
            available &= available - 1;
        }
        Dequeued::WouldBlock
    }

    /// Sends the executor's present token with the frame so capture waits for this queue.
    pub fn present(
        &mut self,
        slot: usize,
        (surface, format): (HostSurface, DisplayFormat),
        crop: DisplayCrop,
        interval: u32,
        fence: u64,
    ) -> Result<(), DisplayError> {
        let Some(claim) = self.acquired.get_mut(slot).and_then(Option::take) else {
            return Err(Box::new(NativeWindowError::Unacquired(slot)));
        };
        let rect = [crop.left, crop.top, crop.right, crop.bottom];
        let [left, top, right, bottom] = self
            .display
            .native_crop(rect.map(|v| v.max(0) as u32), surface.width, surface.height)
            .ok_or(NativeWindowError::EmptyCrop(rect))?;
        let mut claim = claim;
        claim.queue();
        self.presented += 1;
        self.display.present_native(NativePresentation {
            info: DisplayFrameInfo {
                process_id: self.owner,
                cpu_address: surface.address,
                width: surface.width,
                height: surface.height,
                stride: 0,
                is_linear: false,
                gob_blocks_y: 1 << surface.block_height_log2,
                gob: GobArrangement::Turing,
                format,
                crop: DisplayCrop {
                    left: left as i32,
                    top: top as i32,
                    right: right as i32,
                    bottom: bottom as i32,
                    ..crop
                },
                swap_interval: interval.clamp(1, 4) as i32,
                timestamp: 0,
                frame_number: self.presented,
                host_driver_fence: Some(fence),
            },
            memory: self.memory.clone(),
            fence: None,
            claim,
        })
    }
}
