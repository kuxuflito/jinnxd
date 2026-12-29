//! Decoding and coordinate conversion for NVN copy regions.
use crate::unsupported::unsupported;
use ash::vk;
use jinnxd_gpu::HostDriverError;
/// The bytes of an `NVNcopyRegion`: offsets, then extents, of three 32-bit values each.
pub(super) const REGION_SIZE: usize = 0x18;

/// An `NVNcopyRegion`: the offsets, then the extents, in texels.
#[derive(Clone, Copy, Debug)]
pub(super) struct Region {
    pub(super) x: i32,
    pub(super) y: i32,
    pub(super) z: i32,
    pub(super) width: i32,
    pub(super) height: i32,
    pub(super) depth: i32,
}
impl Region {
    pub(super) fn from_bytes(bytes: &[u8]) -> Self {
        let value =
            |index: usize| i32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
        Self {
            x: value(0),
            y: value(1),
            z: value(2),
            width: value(3),
            height: value(4),
            depth: value(5),
        }
    }
    pub(super) fn corners(&self) -> Result<[[i32; 2]; 2], HostDriverError> {
        let end = |start: i32, extent: i32| {
            start.checked_add(extent).ok_or_else(|| {
                unsupported(
                    "nvnCommandBufferCopyTextureToTexture",
                    format!("a region past the coordinate range ({self:?})"),
                )
            })
        };
        Ok([
            [self.x, self.y],
            [end(self.x, self.width)?, end(self.y, self.height)?],
        ])
    }
    pub(super) fn texels(&self) -> vk::Rect2D {
        vk::Rect2D {
            offset: vk::Offset2D {
                x: self.x.max(0),
                y: self.y.max(0),
            },
            extent: vk::Extent2D {
                width: self.width.max(0) as u32,
                height: self.height.max(0) as u32,
            },
        }
    }
}
