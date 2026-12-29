use super::TextureInfo;
use crate::{
    Error, Format, Result,
    graphics::{ImageView, PlanarGuestMode, ViewInfo},
};
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    Plain,
    NativeD24,
    EmulatedD24,
    Z32S8,
}
struct Slot {
    /// The level, counted from the view's first, and the number of layers the slot holds.
    level: u32,
    layers: u32,
    host_offset: usize,
    host_size: usize,
    guest_size: usize,
    depth_size: usize,
    stencil: bool,
}
pub(super) struct Copy {
    pub(super) view: Arc<ImageView>,
    pub(super) offset: u64,
    pub(super) size: u64,
    pub(super) source_offset: [u32; 3],
    pub(super) extent: [u32; 3],
    pub(super) row_length: u32,
}
pub(super) struct TextureData {
    pub(super) copies: Vec<Copy>,
    pub(super) host_size: u64,
    encoding: Encoding,
    slots: Vec<Slot>,
}
impl TextureData {
    pub(super) fn new(
        view: Arc<ImageView>,
        info: &TextureInfo,
        selection: Option<[u32; 2]>,
    ) -> Result<Self> {
        use vk::Format as F;
        let d24 = matches!(
            info.format,
            Format::D24UnormS8Uint | Format::S8UintD24Unorm | Format::X8UintD24Unorm
        );
        let encoding = match (d24, info.format, info.image.format) {
            (true, _, F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32) => Encoding::NativeD24,
            (true, _, F::D32_SFLOAT_S8_UINT) => Encoding::EmulatedD24,
            (_, Format::D32FloatS8Uint, F::D32_SFLOAT_S8_UINT) => Encoding::Z32S8,
            _ => Encoding::Plain,
        };
        let range = view.subresources();
        let levels = if let Some([_, level]) = selection {
            if level >= range.level_count {
                return Err(Error::Unsupported("GAL texture read mip"));
            }
            level..level + 1
        } else {
            0..range.level_count
        };
        let volume = view.image().info().kind == vk::ImageType::TYPE_3D
            && view.kind == vk::ImageViewType::TYPE_3D;
        let mut result = Self {
            copies: Vec::new(),
            host_size: 0,
            encoding,
            slots: Vec::new(),
        };
        for level in levels {
            let mip = range.base_mip_level + level;
            let mut extent = info.image.extent.map(|size| (size >> mip).max(1));
            let mut offset = [0; 3];
            let layers = if volume {
                if let Some([layer, _]) = selection {
                    if layer >= extent[2] {
                        return Err(Error::Unsupported("GAL texture read slice"));
                    }
                    offset[2] = layer;
                    extent[2] = 1;
                }
                0..1
            } else if let Some([layer, _]) = selection {
                if layer >= range.layer_count {
                    return Err(Error::Unsupported("GAL texture read layer"));
                }
                range.base_array_layer + layer..range.base_array_layer + layer + 1
            } else {
                range.base_array_layer..range.base_array_layer + range.layer_count
            };
            if !volume {
                extent[2] = 1;
            }
            let aspect = if encoding == Encoding::Plain {
                range.aspect_mask
            } else {
                vk::ImageAspectFlags::DEPTH
            };
            let [bw, bh, native_bytes] = info.image.transfer_block(aspect)?;
            let guest_bytes = match encoding {
                Encoding::NativeD24 | Encoding::EmulatedD24 => 4,
                Encoding::Z32S8 => 8,
                Encoding::Plain => native_bytes,
            };
            let stride = extent[0]
                .div_ceil(bw)
                .checked_mul(guest_bytes)
                .and_then(|bytes| bytes.checked_add(3))
                .map(|bytes| bytes & !3)
                .ok_or(Error::Unsupported("GAL texture row size"))?;
            let guest_size = u64::from(stride)
                .checked_mul(u64::from(extent[1].div_ceil(bh)))
                .and_then(|bytes| bytes.checked_mul(u64::from(extent[2])))
                .and_then(|bytes| bytes.checked_mul(u64::from(layers.end - layers.start)))
                .ok_or(Error::Unsupported("GAL texture mip size"))?;
            let host_size = guest_size
                .checked_mul(
                    if matches!(encoding, Encoding::NativeD24 | Encoding::EmulatedD24) {
                        2
                    } else {
                        1
                    },
                )
                .ok_or(Error::Unsupported("GAL texture host mip size"))?;
            let depth_size = match encoding {
                Encoding::Z32S8 => guest_size / 2,
                _ => guest_size,
            };
            let stencil = encoding != Encoding::Plain
                && info.image.aspect().contains(vk::ImageAspectFlags::STENCIL);
            let kind = if volume {
                vk::ImageViewType::TYPE_3D
            } else if view.kind == vk::ImageViewType::TYPE_1D
                || view.kind == vk::ImageViewType::TYPE_1D_ARRAY
            {
                vk::ImageViewType::TYPE_1D_ARRAY
            } else {
                vk::ImageViewType::TYPE_2D_ARRAY
            };
            let make_view = |aspect| {
                view.image().view(ViewInfo {
                    kind,
                    aspect,
                    mips: mip..mip + 1,
                    layers: layers.clone(),
                    components: vk::ComponentMapping::default(),
                })
            };
            let row_length = stride / guest_bytes * bw;
            result.copies.push(Copy {
                view: make_view(aspect)?,
                offset: result.host_size,
                size: depth_size,
                source_offset: offset,
                extent,
                row_length,
            });
            if stencil {
                result.copies.push(Copy {
                    view: make_view(vk::ImageAspectFlags::STENCIL)?,
                    offset: result.host_size + depth_size,
                    size: depth_size / 4,
                    source_offset: offset,
                    extent,
                    row_length,
                });
            }
            result.slots.push(Slot {
                level,
                layers: layers.end - layers.start,
                host_offset: usize::try_from(result.host_size)
                    .map_err(|_| Error::Unsupported("GAL texture host address size"))?,
                host_size: usize::try_from(host_size)
                    .map_err(|_| Error::Unsupported("GAL texture host address size"))?,
                guest_size: usize::try_from(guest_size)
                    .map_err(|_| Error::Unsupported("GAL texture guest address size"))?,
                depth_size: usize::try_from(depth_size)
                    .map_err(|_| Error::Unsupported("GAL texture depth address size"))?,
                stencil,
            });
            result.host_size = result
                .host_size
                .checked_add(host_size)
                .ok_or(Error::Unsupported("GAL texture total size"))?;
        }
        Ok(result)
    }
    /// Where `convert` puts each level's layers: the level, the number of layers and the bytes
    /// of one layer, in output order, one layer after another.
    pub(super) fn slices(&self) -> Vec<super::background::FlushSlice> {
        self.slots
            .iter()
            .map(|slot| super::background::FlushSlice {
                level: slot.level,
                layers: slot.layers,
                layer_bytes: slot.guest_size / slot.layers.max(1) as usize,
            })
            .collect()
    }
    pub(super) fn convert(&self, storage: &mut [u8], stencil: &mut Vec<u8>) -> Result<usize> {
        let mut output_offset = 0;
        for slot in &self.slots {
            let start = slot.host_offset;
            match self.encoding {
                Encoding::Plain => {
                    storage.copy_within(start..start + slot.guest_size, output_offset);
                }
                Encoding::NativeD24 | Encoding::EmulatedD24 => {
                    for pixel in 0..slot.guest_size / 4 {
                        let at = start + pixel * 4;
                        let word = u32::from_le_bytes(storage[at..at + 4].try_into().unwrap());
                        let mode = if self.encoding == Encoding::EmulatedD24 {
                            PlanarGuestMode::EmulatedD24S8
                        } else {
                            PlanarGuestMode::NativeD24S8
                        };
                        let stencil = if slot.stencil {
                            storage[start + slot.depth_size + pixel]
                        } else {
                            0
                        };
                        storage[output_offset + pixel * 4..output_offset + pixel * 4 + 4]
                            .copy_from_slice(&(mode.pack_word(word, stencil) as u32).to_le_bytes());
                    }
                }
                Encoding::Z32S8 => {
                    let count = slot.guest_size / 8;
                    stencil.clear();
                    stencil
                        .try_reserve(count)
                        .map_err(|_| Error::Unsupported("GAL texture stencil scratch"))?;
                    stencil.extend_from_slice(
                        &storage[start + slot.depth_size..start + slot.depth_size + count],
                    );
                    for pixel in (0..count).rev() {
                        let at = start + pixel * 4;
                        let depth: [u8; 4] = storage[at..at + 4].try_into().unwrap();
                        let at = output_offset + pixel * 8;
                        storage[at..at + 4].copy_from_slice(&depth);
                        storage[at + 4..at + 8]
                            .copy_from_slice(&u32::from(stencil[pixel]).to_le_bytes());
                    }
                }
            }
            debug_assert!(slot.host_size >= slot.guest_size);
            output_offset += slot.guest_size;
        }
        Ok(output_offset)
    }
}
impl PlanarGuestMode {
    /// One guest texel assembled from the depth word and stencil byte of Vulkan aspect transfers.
    pub fn pack_word(self, depth: u32, stencil: u8) -> u64 {
        match self {
            Self::Z32S8 => u64::from(depth) | (u64::from(stencil) << 32),
            Self::NativeD24 => u64::from(depth << 8),
            Self::NativeD24S8 => u64::from((depth << 8) | u32::from(stencil)),
            Self::EmulatedD24S8 => {
                u64::from((depth_to_d24(f32::from_bits(depth)) << 8) | u32::from(stencil))
            }
        }
    }
}
fn depth_to_d24(depth: f32) -> u32 {
    if depth.is_nan() || depth <= 0.0 {
        return 0;
    }
    if depth >= 1.0 {
        return 0xff_ffff;
    }
    let bits = depth.to_bits();
    let exponent = bits >> 23;
    let mantissa = u64::from(if exponent == 0 {
        bits & 0x7f_ffff
    } else {
        (bits & 0x7f_ffff) | 0x80_0000
    });
    let shift = if exponent == 0 { 149 } else { 150 - exponent };
    if shift >= 50 {
        return 0;
    }
    ((mantissa * 0xff_ffff + (1 << (shift - 1))) >> shift) as u32
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn float_depth_rounding_preserves_d24_endpoints_and_nan() {
        assert_eq!(depth_to_d24(f32::NAN), 0);
        assert_eq!(depth_to_d24(-1.0), 0);
        assert_eq!(depth_to_d24(0.0), 0);
        assert_eq!(depth_to_d24(0.5), 0x80_0000);
        assert_eq!(depth_to_d24(1.0), 0xff_ffff);
        assert_eq!(depth_to_d24(f32::INFINITY), 0xff_ffff);
    }
    #[test]
    fn depth_packing_ignores_high_bits_and_compacts_slots() {
        let layout = TextureData {
            copies: Vec::new(),
            host_size: 16,
            encoding: Encoding::NativeD24,
            slots: vec![
                Slot {
                    level: 0,
                    layers: 1,
                    host_offset: 0,
                    host_size: 8,
                    guest_size: 4,
                    depth_size: 4,
                    stencil: true,
                },
                Slot {
                    level: 0,
                    layers: 1,
                    host_offset: 8,
                    host_size: 8,
                    guest_size: 4,
                    depth_size: 4,
                    stencil: false,
                },
            ],
        };
        let mut bytes = [
            0x56, 0x34, 0x12, 0xff, 0x7f, 0, 0, 0, 0xef, 0xcd, 0xab, 0xaa, 0, 0, 0, 0,
        ];
        let size = layout.convert(&mut bytes, &mut Vec::new()).unwrap();
        assert_eq!(
            &bytes[..size],
            &[0x7f, 0x56, 0x34, 0x12, 0, 0xef, 0xcd, 0xab]
        );
    }
    #[test]
    fn z32s8_interleave_saves_stencil_before_depth_expansion() {
        let layout = TextureData {
            copies: Vec::new(),
            host_size: 16,
            encoding: Encoding::Z32S8,
            slots: vec![Slot {
                level: 0,
                layers: 1,
                host_offset: 0,
                host_size: 16,
                guest_size: 16,
                depth_size: 8,
                stencil: true,
            }],
        };
        let mut bytes = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee,
        ];
        let size = layout.convert(&mut bytes, &mut Vec::new()).unwrap();
        assert_eq!(size, 16);
        assert_eq!(bytes, [1, 2, 3, 4, 9, 0, 0, 0, 5, 6, 7, 8, 10, 0, 0, 0]);
    }
}
