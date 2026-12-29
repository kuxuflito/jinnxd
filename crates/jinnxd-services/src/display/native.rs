//! Native images presented through the Switch 2 display session.
//!
//! A buffer slot is available until a presentation claims it. The
//! presentation waits in submission order until its fence is reached; the
//! next composing vsync then makes it the display frame, whose lease holds
//! the slot while the GPU consumer reads the image. Releasing the lease, or
//! dropping a presentation that was never composed, makes the slot available
//! again. No timeout releases a slot.
//!
//! What paces the client is the slots it is told are available: none while
//! `BufferSlots::WAITING_LIMIT` presentations wait for composition. The
//! client's library then waits for the layer's event id (`EventIds`), which
//! fires when a presentation is composed and when a slot is released.
use super::DisplayManager;
use jinnxd_gpu::{DisplayError, DisplayFrame, DisplayFrameInfo, DisplayFrameLease};
use jinnxd_kernel::{ReadableEvent, RetainedProcessMemory, WritableEvent};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
    time::Duration,
};

/// The event ids of a display session. The client's library chooses an id
/// for each event of a display or a layer and registers it, waits on the
/// session's one event, and then reads the set of ids that fired. The GPU
/// consumer and the compositor clock fire ids from their own threads while
/// the session's server reads the set, so the set is behind a lock.
#[derive(Default)]
pub(crate) struct EventIds {
    state: Mutex<EventIdState>,
}

#[derive(Default)]
struct EventIdState {
    /// A bit for each id that fired since the set was read.
    fired: [u32; EventIds::WORDS],
    /// The session's event, once the client asked for it.
    event: Option<WritableEvent>,
}

impl EventIds {
    /// The bytes of the fired set as the client reads it.
    const BYTES: usize = 0x80;
    const WORDS: usize = Self::BYTES / 4;
    /// The ids the fired set has a bit for.
    pub(crate) const COUNT: u32 = Self::BYTES as u32 * 8;

    /// Sets the event that tells the client an id fired, and signals it
    /// for the ids that fired before it was set.
    pub(crate) fn attach(&self, event: WritableEvent) {
        let mut state = self.state.lock().unwrap();
        if state.fired.iter().any(|word| *word != 0) {
            event.signal();
        }
        state.event = Some(event);
    }

    /// Marks `id` fired and signals the session's event. An id past
    /// `COUNT` has no bit and fires nothing.
    fn fire(&self, id: u32) {
        let mut state = self.state.lock().unwrap();
        let Some(word) = state.fired.get_mut(id as usize / 32) else {
            return;
        };
        *word |= 1 << (id % 32);
        if let Some(event) = &state.event {
            event.signal();
        }
    }

    /// The fired set, a bit for each id in little-endian words, which this
    /// read empties.
    pub(crate) fn take(&self) -> [u8; Self::BYTES] {
        let fired = std::mem::take(&mut self.state.lock().unwrap().fired);
        let mut bytes = [0; Self::BYTES];
        for (chunk, word) in bytes.chunks_exact_mut(4).zip(fired) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

/// The buffer slots of a display layer and which of them a presentation
/// holds. The GPU consumer releases slots from its own thread, so the mask
/// and the count are atomic.
///
/// Lock order: the display's presentation or frame queue, or the GPU's queue
/// of uncomposed frames, when a claim drops inside it, then the slot
/// notifications, then the event ids' state, then the scheduler's lock, which
/// signalling the session's event takes.
pub(crate) struct BufferSlots {
    held: AtomicU64,
    /// Presentations that hold a slot and are not composed.
    waiting: AtomicU32,
    notifications: Mutex<SlotNotifications>,
    events: Arc<EventIds>,
}

pub(super) type WindowEvent = Arc<(ReadableEvent, WritableEvent)>;

struct SlotNotifications {
    /// A layer's event id for an available slot.
    ids: Vec<(u64, u32)>,
    /// Blocked host producers. Windows may have different available texture indices.
    windows: Vec<WindowEvent>,
}

/// A layer's event ids were registered while `BufferSlots::LAYERS` other
/// layers have theirs.
#[derive(Debug)]
pub(crate) struct LayersFull;

impl BufferSlots {
    /// Slots of a layer.
    pub(super) const COUNT: u32 = 15;
    const ALL: u64 = (1 << Self::COUNT) - 1;
    /// The presentations that may wait for composition before the client is
    /// told no slot is available. The console's number is not known; this
    /// one is measured on Mario Kart World. With one, most of its frames,
    /// which take a little more than a vsync, wait for a further vsync. Two
    /// and three were run three times each in turn, and two more runs were
    /// made with two: its steady frame was 17.13 to 17.62 ms against 17.40 to
    /// 17.83 ms with three, so two is not the slower, and it leaves at most
    /// one presentation queued after a composition where three leaves two.
    /// Without a limit the game queues a presentation in every slot while it
    /// draws faster than the display.
    ///
    /// The limit is in what the client is told. A presentation into an
    /// unheld slot is never refused, so a client that fills several slots
    /// from one answer can pass it.
    const WAITING_LIMIT: u32 = 2;

    /// The layers that can register event ids: a layer registers two of
    /// the session's.
    const LAYERS: usize = EventIds::COUNT as usize / 2;

    pub(crate) fn new(events: Arc<EventIds>) -> Self {
        Self {
            held: AtomicU64::new(0),
            waiting: AtomicU32::new(0),
            notifications: Mutex::new(SlotNotifications {
                ids: Vec::with_capacity(Self::LAYERS),
                windows: Vec::new(),
            }),
            events,
        }
    }

    /// Claims `slot` for a presentation; `None` when the slot is past the
    /// layer's slots or already held.
    pub(crate) fn claim(self: &Arc<Self>, slot: u32) -> Option<SlotClaim> {
        let mut claim = self.reserve(slot)?;
        claim.queue();
        Some(claim)
    }

    /// Reserves a slot before rendering. Its wait for composition starts at present.
    pub(super) fn reserve(self: &Arc<Self>, slot: u32) -> Option<SlotClaim> {
        let bit = 1u64.checked_shl(slot).filter(|bit| bit & Self::ALL != 0)?;
        let previous = self.held.fetch_or(bit, Ordering::AcqRel);
        (previous & bit == 0).then(|| SlotClaim {
            slots: self.clone(),
            bit,
            texture: None,
            waiting: false,
        })
    }

    /// Whether no presentation holds `slot`.
    pub(crate) fn is_free(&self, slot: u32) -> bool {
        1u64.checked_shl(slot)
            .is_some_and(|bit| bit & Self::ALL & !self.held.load(Ordering::Acquire) != 0)
    }

    /// The slots the client may fill, as a mask: those no presentation
    /// holds, and none while `WAITING_LIMIT` presentations wait for
    /// composition.
    pub(crate) fn available(&self) -> u64 {
        if self.waiting.load(Ordering::Acquire) >= Self::WAITING_LIMIT {
            return 0;
        }
        !self.held.load(Ordering::Acquire) & Self::ALL
    }

    /// The answer to the client's query for `layer`'s available slots. The
    /// client's library empties its record of the layer's id, queries, and
    /// then waits for the id before it reads the answer, so an answer with
    /// a slot fires the id: nothing else would end that wait while every
    /// presentation is composed and released already.
    pub(crate) fn query(&self, layer: u64) -> u64 {
        let available = self.available();
        if available != 0 {
            let notifications = self.notifications.lock().unwrap();
            if let Some(&(_, id)) = notifications.ids.iter().find(|(bound, _)| *bound == layer) {
                self.events.fire(id);
            }
        }
        available
    }

    /// Makes `id` the event id that tells `layer`'s client a slot may be
    /// available.
    pub(crate) fn bind_available_id(&self, layer: u64, id: u32) -> Result<(), LayersFull> {
        let mut notifications = self.notifications.lock().unwrap();
        let ids = &mut notifications.ids;
        ids.retain(|(bound, _)| *bound != layer);
        if ids.len() == Self::LAYERS {
            return Err(LayersFull);
        }
        ids.push((layer, id));
        Ok(())
    }

    /// Forgets `layer`'s event id.
    pub(crate) fn unbind_available_id(&self, layer: u64) {
        self.notifications
            .lock()
            .unwrap()
            .ids
            .retain(|(bound, _)| *bound != layer);
    }

    /// Arms this window before it rechecks availability. Another window cannot clear its event.
    pub(super) fn arm(&self, event: &WindowEvent) {
        let mut notifications = self.notifications.lock().unwrap();
        event.0.clear();
        if !notifications
            .windows
            .iter()
            .any(|waiting| Arc::ptr_eq(waiting, event))
        {
            notifications.windows.push(event.clone());
        }
    }

    /// Fires every layer's id and wakes the host windows waiting for a texture.
    fn signal_available(&self) {
        let mut notifications = self.notifications.lock().unwrap();
        for event in notifications.windows.drain(..) {
            event.1.signal();
        }
        for &(_, id) in &notifications.ids {
            self.events.fire(id);
        }
    }
}

/// A held buffer slot, released when dropped.
pub(crate) struct SlotClaim {
    slots: Arc<BufferSlots>,
    bit: u64,
    /// A host window's texture travels with its independent display slot until release.
    texture: Option<(Arc<AtomicU32>, u32)>,
    /// Whether the claim's presentation counts as waiting for composition.
    waiting: bool,
}

impl SlotClaim {
    pub(super) fn hold_texture(&mut self, held: &Arc<AtomicU32>, index: usize) {
        let bit = 1 << index;
        held.fetch_or(bit, Ordering::Relaxed);
        self.texture = Some((held.clone(), bit));
    }

    pub(super) fn queue(&mut self) {
        self.slots.waiting.fetch_add(1, Ordering::AcqRel);
        self.waiting = true;
    }

    /// Ends the presentation's wait for composition, which can take the
    /// slots off the limit, so the client is told.
    fn composed(&mut self) {
        if std::mem::take(&mut self.waiting) {
            self.slots.waiting.fetch_sub(1, Ordering::AcqRel);
            self.slots.signal_available();
        }
    }
}

impl Drop for SlotClaim {
    fn drop(&mut self) {
        if self.waiting {
            self.slots.waiting.fetch_sub(1, Ordering::AcqRel);
        }
        if let Some((held, bit)) = &self.texture {
            held.fetch_and(!bit, Ordering::Release);
        }
        self.slots.held.fetch_and(!self.bit, Ordering::AcqRel);
        self.slots.signal_available();
    }
}

/// A submitted image waiting for its fence and the next composing vsync.
pub(crate) struct NativePresentation {
    pub(crate) info: DisplayFrameInfo,
    pub(crate) memory: RetainedProcessMemory,
    /// The syncpoint and value that signal the image is drawn; `None` when
    /// the client passed no fence.
    pub(crate) fence: Option<(u32, u32)>,
    pub(crate) claim: SlotClaim,
}

/// The lease of a composed presentation: it holds the buffer slot until the
/// GPU consumer releases the frame.
struct NativeLease {
    claim: Option<SlotClaim>,
}

impl DisplayFrameLease for NativeLease {
    /// Composition waited for the fence already.
    fn wait(&mut self) -> Result<(), DisplayError> {
        Ok(())
    }
    fn release(&mut self) {
        self.claim = None;
    }
}

/// The Switch 2's built-in panel, in pixels (Nintendo's published hardware
/// specification).
const HANDHELD_PANEL: (u32, u32) = (1920, 1080);

impl DisplayManager {
    /// Clips the crop to the image and, when they overlap, the handheld panel.
    pub(crate) fn native_crop(
        &self,
        [left, top, right, bottom]: [u32; 4],
        width: u32,
        height: u32,
    ) -> Option<[u32; 4]> {
        let (mut right, mut bottom) = (right.min(width), bottom.min(height));
        if left >= right || top >= bottom {
            return None;
        }
        let (panel_width, panel_height) = HANDHELD_PANEL;
        if !self.settings.read().unwrap().docked && left < panel_width && top < panel_height {
            right = right.min(panel_width);
            bottom = bottom.min(panel_height);
        }
        Some([left, top, right, bottom])
    }

    /// Queues `presentation` behind earlier ones, with the display's
    /// stretch and aspect ratio policy, and records it as a game frame.
    pub(crate) fn present_native(
        &self,
        mut presentation: NativePresentation,
    ) -> Result<(), DisplayError> {
        let (stretched, x, y) = *self.aspect.read().unwrap();
        let crop = &mut presentation.info.crop;
        (crop.is_stretched, crop.aspect_ratio_x, crop.aspect_ratio_y) = (stretched, x, y);
        let mut native = self.native.lock().unwrap();
        native.try_reserve(1)?;
        native.push_back(presentation);
        drop(native);
        self.statistics.record_game_frame();
        self.pacing.queued();
        Ok(())
    }

    /// The display frame of the oldest presentation, once its fence is
    /// reached; `None` while it is not or none is queued.
    pub(super) fn compose_native(&self) -> Result<Option<DisplayFrame>, DisplayError> {
        let mut native = self.native.lock().unwrap();
        let Some(front) = native.front() else {
            return Ok(None);
        };
        if let Some((syncpoint, value)) = front.fence
            && !self
                .nv
                .runtime()
                .syncpoints()
                .wait(syncpoint, value, Duration::ZERO)?
        {
            return Ok(None);
        }
        let mut presentation = native.pop_front().expect("a queued presentation");
        drop(native);
        presentation.claim.composed();
        self.pacing.frame(presentation.info.swap_interval);
        Ok(Some(DisplayFrame::new(
            presentation.info,
            presentation.memory,
            Box::new(NativeLease {
                claim: Some(presentation.claim),
            }),
        )))
    }
}
