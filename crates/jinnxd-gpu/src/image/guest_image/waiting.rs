//! The levels of a host image whose ASTC conversion waits. A load converts a texture's small
//! levels at once and leaves the larger ones here, with the blocks they convert from, so that a
//! game loading many textures in one frame does not hand the GPU all their conversions in that
//! frame: the driver converts the waiting levels over the following frames, a plane at a time
//! within an allowance.
//!
//! While levels wait, the image's sampled views keep the guest's base level and level count,
//! so size and level queries answer as on the console, and take the first converted level
//! (`GuestImage::first_converted_level`) as their minimum level (`VK_EXT_image_view_min_lod`).
//! Sampling clamps its level of detail, after the program's bias and explicit level and the
//! sampler's clamps, to at least that whole level, for linear mip and anisotropic filtering
//! too: the texture shows at lower detail, never the texels a waiting level held before. Levels
//! wait only with `LargeLevelConversion::OverFrames` on a device with that extension
//! (`GuestImages::large_levels`). An image's last level never waits, so a sampled
//! view always has a level to show. Everything else that reads or writes the image's texels
//! needs them whole: the driver converts the waiting levels first
//! (`GuestImage::convert_waiting`).
//!
//! A fetch with an explicit level under a view's minimum level reads undefined texels until
//! that level converts. The driver cannot convert first for such programs: the translation
//! records which bindings query sizes, not which fetch, and pool textures are chosen by handle
//! at run time. Only ASTC levels the GPU converts wait, left by a load of converted storage
//! (`GuestImages::load_converted`) or a reload of a surface without block targets, never in an
//! image with a virtual mapping, raw form or sample grid, and they convert over the following
//! presents.
use super::GuestImage;
use jinnxd_vulkan::{
    driver::{DriverRecorder, LoadOrder},
    graphics::{AstcSource, ImageView},
};
use std::sync::Arc;

/// Texels of the largest level, per layer, that a load converts at once; a larger level waits.
/// A 64 by 64 level and the levels under it hold 5,461 texels together, a thousandth of what
/// the larger levels of a 2,048 by 2,048 texture hold.
const INLINE_LEVEL_TEXELS: u64 = 64 * 64;

/// An ASTC plane whose conversion waits.
pub(super) struct WaitingPlane {
    /// The level of the image the plane lies in.
    level: u32,
    /// The view of the level the conversion writes through.
    view: Arc<ImageView>,
    source: AstcSource,
}

/// When a loaded texture's large levels convert (the `graphics.large_level_conversion` setting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LargeLevelConversion {
    /// Over the frames after the load, on a device with `VK_EXT_image_view_min_lod`.
    #[default]
    OverFrames,
    /// With the load.
    AtLoad,
}

/// Whether a load leaves an image's larger levels waiting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LargeLevels {
    /// Every level converts with the load.
    Convert,
    /// The levels over `INLINE_LEVEL_TEXELS` wait, except the image's last.
    Wait,
}

impl GuestImage {
    /// Whether levels of the image wait for their conversion.
    pub fn waits(&self) -> bool {
        !self.waiting.is_empty()
    }
    /// The first level of the image whose texels are converted, when levels wait: the levels
    /// under it are not to be shown.
    pub fn first_converted_level(&self) -> Option<u32> {
        self.waiting.iter().map(|plane| plane.level + 1).max()
    }
    /// The texels of the waiting plane `convert_next_plane` converts: one of the smallest
    /// level that waits.
    pub fn next_waiting_texels(&self) -> Option<u64> {
        let plane = &self.waiting[self.next_waiting_plane()?];
        Some(plane.source.plane.texels())
    }
    /// Whether `view`, a view of the image, samples a level that waits: a level from its
    /// minimum level up, or any of its levels when it has none.
    pub fn waits_within(&self, view: &ImageView) -> bool {
        let shown = view.subresources();
        let first = view.min_level().unwrap_or(shown.base_mip_level);
        let sampled = first..shown.base_mip_level + shown.level_count;
        self.waiting
            .iter()
            .any(|plane| sampled.contains(&plane.level))
    }
    /// Converts a plane of the smallest waiting level. The conversion joins the recorder's
    /// batch before its open part, where conversions share their passes: no command of the
    /// part reads or writes the level, which no view showed while it waited.
    pub fn convert_next_plane(&mut self, recorder: &mut DriverRecorder) {
        let Some(next) = self.next_waiting_plane() else {
            return;
        };
        let plane = self.waiting.swap_remove(next);
        recorder.convert_astc(plane.view, plane.source, LoadOrder::BeforePart);
    }
    /// Converts every waiting level, after the recorder's commands so far: what follows reads
    /// or writes the image's texels other than through a sampled view.
    pub fn convert_waiting(&mut self, recorder: &mut DriverRecorder) {
        for plane in self.waiting.drain(..) {
            recorder.convert_astc(plane.view, plane.source, LoadOrder::InCommandOrder);
        }
    }
    /// The planes that wait to convert into `view` no longer do: a load writes the view.
    pub(super) fn stop_waiting(&mut self, view: &Arc<ImageView>) {
        self.waiting.retain(|plane| !Arc::ptr_eq(&plane.view, view));
    }
    /// Records the conversion of `source` into `view`, the view of level `level` loads write
    /// through, in `order`, or with `LargeLevels::Wait` leaves a large level waiting.
    pub(super) fn record_astc(
        &mut self,
        (view, level): (Arc<ImageView>, u32),
        source: AstcSource,
        (order, large): (LoadOrder, LargeLevels),
        recorder: &mut DriverRecorder,
    ) {
        let large = large == LargeLevels::Wait
            && self.level_texels(level) > INLINE_LEVEL_TEXELS
            && level + 1 < self.base.mips.end;
        if large {
            self.waiting.push(WaitingPlane {
                level,
                view,
                source,
            });
        } else {
            recorder.convert_astc(view, source, order);
        }
    }
    /// The texels of one layer of level `level`.
    fn level_texels(&self, level: u32) -> u64 {
        self.storage_image()
            .info()
            .extent
            .iter()
            .map(|&extent| u64::from((extent >> level).max(1)))
            .product()
    }
    /// The index of a waiting plane of the smallest level that waits.
    fn next_waiting_plane(&self) -> Option<usize> {
        (0..self.waiting.len()).max_by_key(|&plane| self.waiting[plane].level)
    }
}
