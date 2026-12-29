//! The order and the pace at which the surfaces' waiting levels convert. A load leaves a
//! converting texture's large levels waiting (`jinnxd_gpu::LargeLevels`); every present
//! converts some of their planes, those of the smallest level first across all surfaces and
//! the newest among equals, within an allowance of texels that accrues with time. A game that
//! loads hundreds of textures at once so spreads their conversions over the following frames
//! instead of holding the frames' draws behind them.
//!
//! A surface is listed under its next waiting plane. The list keeps entries of surfaces that
//! ended or whose planes changed; a present drops the ones that no longer name a surface's
//! key.
use super::{Host, HostImage, HostImages};
use jinnxd_common::host_time::HostInstant;
use jinnxd_gpu::LargeLevels;
use jinnxd_vulkan::driver::DriverRecorder;
use std::{cmp::Reverse, collections::BTreeSet};

/// Texels of waiting planes converted per second at most. On an RX 6800M a texel costs up to
/// about a nanosecond of GPU time (`jinnxd_vulkan::driver` bounds a job's texture work by the
/// same measure), so this takes at most a twelfth of that GPU.
const TEXELS_PER_SECOND: i64 = 80_000_000;
/// The most allowance kept, 20 ms of the rate: a present converts at most this much at once,
/// except for one plane that is larger. It adds under 2 ms to that frame's GPU work on the
/// RX 6800M and 1.5 to 2.5 ms on an Arc B390. A game presenting less than fifty times a second
/// so converts less than the rate, in step with its frames: a GPU that limits the frame rate
/// gives each frame the same share.
const MOST_ALLOWANCE: i64 = TEXELS_PER_SECOND / 50;
/// Texels a plane's conversion is counted as beyond its own: its passes' dispatches and its
/// copy cost about as much whatever its size.
const PLANE_TEXELS: i64 = 20_000;
/// The listed surfaces past which a present converts regardless of the allowance. A listed
/// surface's waiting planes keep the blocks of the loads that left them, each load's blocks
/// whole, so this bounds the number of textures holding blocks, not the bytes they hold.
const MOST_WAITING_SURFACES: usize = 4096;

/// A surface's place in the order: its next plane's texels, then the newest listing.
pub(super) type WaitingKey = (u64, Reverse<u64>);

pub(super) struct WaitingLevels {
    order: BTreeSet<(WaitingKey, u32)>,
    listings: u64,
    /// The texels a present may convert. A plane larger than `MOST_ALLOWANCE` converts from
    /// a full allowance and leaves it negative, so the rate holds across such planes.
    allowance: i64,
    refilled: HostInstant,
}

impl Default for WaitingLevels {
    fn default() -> Self {
        Self {
            order: BTreeSet::new(),
            listings: 0,
            allowance: 0,
            refilled: HostInstant::now(),
        }
    }
}

impl WaitingLevels {
    /// Lists surface `id` under what `host`'s image waits for now, after a load or a
    /// conversion changed it. True when the first level its sampled views may show changed:
    /// the host's views are dropped, and the texture pool slots that name the surface must
    /// show its image again.
    pub(super) fn list(&mut self, id: u32, host: &mut Host) -> bool {
        let next = host.image.next_waiting_texels();
        if next != host.waiting.map(|(texels, _)| texels) {
            if let Some(key) = host.waiting.take() {
                self.order.remove(&(key, id));
            }
            if let Some(texels) = next {
                self.listings += 1;
                let key = (texels, Reverse(self.listings));
                self.order.insert((key, id));
                host.waiting = Some(key);
            }
        }
        let shown_from = host.image.first_converted_level();
        if shown_from == host.shown_from {
            return false;
        }
        host.shown_from = shown_from;
        host.views.clear();
        host.display.clear();
        host.sampled.clear();
        true
    }
    /// Adds the allowance of the time since the last call.
    fn refill(&mut self) {
        let now = HostInstant::now();
        let nanos = now.duration_since(self.refilled).as_nanos() as i64;
        self.refilled = now;
        let accrued = nanos.min(1_000_000_000) * TEXELS_PER_SECOND / 1_000_000_000;
        self.allowance = (self.allowance + accrued).min(MOST_ALLOWANCE);
    }
    /// The first listed entry, when the allowance covers its plane, is full, or the list is
    /// past its bound.
    fn take(&mut self) -> Option<(WaitingKey, u32)> {
        let &((texels, _), _) = self.order.first()?;
        if texels as i64 > self.allowance
            && self.allowance < MOST_ALLOWANCE
            && self.order.len() <= MOST_WAITING_SURFACES
        {
            return None;
        }
        self.order.pop_first()
    }
    /// A plane of `texels` converts: they leave the allowance.
    fn spend(&mut self, texels: u64) {
        self.allowance -= texels as i64 + PLANE_TEXELS;
    }
}

impl Host {
    /// Whether a reload of a region leaves the image's large levels waiting. A surface with
    /// block targets converts them with the reload: the targets copy into its levels and load
    /// from them in command order.
    pub(super) fn reloaded_large_levels(&self) -> LargeLevels {
        match self.block_targets.is_empty() {
            true => LargeLevels::Wait,
            false => LargeLevels::Convert,
        }
    }
}

impl HostImages {
    /// Converts the waiting planes this present's allowance covers, before the recorder's open
    /// part (`GuestImage::convert_next_plane`).
    pub(crate) fn convert_waiting_levels(&mut self, recorder: &mut DriverRecorder) {
        self.waiting.refill();
        while let Some((key, id)) = self.waiting.take() {
            let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut) else {
                continue;
            };
            let Some(host) = image.host.as_mut().filter(|host| host.waiting == Some(key)) else {
                continue;
            };
            host.waiting = None;
            self.waiting.spend(key.0);
            host.image.convert_next_plane(recorder);
            if self.waiting.list(id, host) {
                self.restored_slots.extend_from_slice(&image.named);
            }
        }
    }
    /// Converts every waiting level of surface `id`, in command order: what follows reads or
    /// writes its texels other than through a sampled view.
    pub(super) fn convert_waiting_of(&mut self, id: u32, recorder: &mut DriverRecorder) {
        if let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut) {
            convert_waiting(
                (&mut self.waiting, &mut self.restored_slots),
                (id, image),
                recorder,
            );
        }
    }
    /// Lists surface `id` again after a load of its image (`WaitingLevels::list`).
    pub(super) fn waiting_changed(&mut self, id: u32) {
        let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut) else {
            return;
        };
        let Some(host) = image.host.as_mut() else {
            return;
        };
        if self.waiting.list(id, host) {
            self.restored_slots.extend_from_slice(&image.named);
        }
    }
}

/// `HostImages::convert_waiting_of` for a caller that holds other fields of the images.
pub(super) fn convert_waiting(
    (waiting, restored_slots): (&mut WaitingLevels, &mut Vec<(u32, u32)>),
    (id, image): (u32, &mut HostImage),
    recorder: &mut DriverRecorder,
) {
    let Some(host) = image.host.as_mut().filter(|host| host.image.waits()) else {
        return;
    };
    host.image.convert_waiting(recorder);
    if waiting.list(id, host) {
        restored_slots.extend_from_slice(&image.named);
    }
}
