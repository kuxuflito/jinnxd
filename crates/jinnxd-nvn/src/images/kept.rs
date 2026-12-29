//! Host images kept after their surface ended. A game that streams textures places the same
//! bytes again and again: several copies of a texture as it arrives, and the texture once more
//! each time the view returns to it. The console samples those bytes as they are; the host
//! converts ASTC blocks on the GPU at every load, which costs about a millisecond of GPU time
//! per million texels. An image whose texels are still the conversion of the bytes it loaded
//! (`GuestImage::converted_from`) therefore waits here when its surface ends, and the next
//! texture with the same description and bytes takes it instead of a new image and a new
//! conversion (`HostImages::create`).
//!
//! The images wait in the order they came. A present drops those that waited
//! `KEPT_FRAMES`, the oldest beyond the limit on their bytes, and under device memory pressure
//! all of them before any live image is evicted (`HostImages::trim_kept`).
use jinnxd_gpu::{GuestImage, HostDriverError};
use std::collections::VecDeque;

/// The presents an image waits for a texture of its bytes: longer than a game takes to turn
/// its view away from a texture and back.
const KEPT_FRAMES: u64 = 1800;
/// Divides the device memory budget into the limit on the kept images' bytes, within the two
/// bounds below.
const KEPT_BUDGET_SHARE: u64 = 16;
const KEPT_MIN_BYTES: u64 = 256 << 20;
const KEPT_MAX_BYTES: u64 = 1024 << 20;

struct Kept {
    converted_from: u128,
    image: GuestImage,
    bytes: u64,
    /// The present frame in which the image's surface ended.
    frame: u64,
}

/// The kept images, oldest first.
#[derive(Default)]
pub(super) struct KeptImages {
    images: VecDeque<Kept>,
    bytes: u64,
}
impl KeptImages {
    /// Keeps `image`, whose texels are the conversion of the bytes hashing to
    /// `converted_from`, from present frame `frame`.
    pub(super) fn keep(&mut self, converted_from: u128, image: GuestImage, frame: u64) {
        let bytes = image.texel_bytes();
        self.bytes += bytes;
        self.images.push_back(Kept {
            converted_from,
            image,
            bytes,
            frame,
        });
    }
    /// Takes the newest kept image converted from the bytes hashing to `converted_from` that
    /// `serves` the texture asking.
    ///
    /// # Errors
    /// Returns the error of `serves`.
    pub(super) fn take(
        &mut self,
        converted_from: u128,
        mut serves: impl FnMut(&GuestImage) -> Result<bool, HostDriverError>,
    ) -> Result<Option<GuestImage>, HostDriverError> {
        for index in (0..self.images.len()).rev() {
            let kept = &self.images[index];
            if kept.converted_from == converted_from && serves(&kept.image)? {
                let kept = self
                    .images
                    .remove(index)
                    .expect("an index within the queue");
                self.bytes -= kept.bytes;
                return Ok(Some(kept.image));
            }
        }
        Ok(None)
    }
    /// Removes the oldest image when it waited `KEPT_FRAMES` by present frame `frame`, when
    /// the kept bytes exceed their share of device memory budget `budget`, or when `pressed`,
    /// the device being short of memory. Returns it with its bytes.
    pub(super) fn pop_excess(
        &mut self,
        frame: u64,
        budget: Option<u64>,
        pressed: bool,
    ) -> Option<(GuestImage, u64)> {
        let limit = budget.map_or(KEPT_MIN_BYTES, |budget| {
            (budget / KEPT_BUDGET_SHARE).clamp(KEPT_MIN_BYTES, KEPT_MAX_BYTES)
        });
        let oldest = self.images.front()?;
        if !pressed && self.bytes <= limit && oldest.frame + KEPT_FRAMES > frame {
            return None;
        }
        let kept = self.images.pop_front()?;
        self.bytes -= kept.bytes;
        Some((kept.image, kept.bytes))
    }
}
