use crate::{GpuArchitecture, sampler_pool::SamplerError};
use ash::vk;
use jinnxd_shader::{ComparisonFunction, ComparisonMipmap, SamplerComparison};
use jinnxd_vulkan::{
    gal::{Sampler, ThreadedRenderer},
    graphics::{SamplerBorderColor, SamplerInfo},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// The anisotropy level that the Texture filtering setting `setting` forces on the samplers it
/// applies to; `None` for Auto (-1) or another value outside zero to sixteen.
pub fn forced_anisotropy(setting: f32) -> Option<f32> {
    (0.0..=16.0).contains(&setting).then_some(setting)
}

/// A guest binding can retain this entry after pool invalidation. Retirement
/// deletes its native samplers, which every clone of their handles shares;
/// the handles stay for identity only.
pub struct GuestSampler {
    is_srgb: bool,
    comparison: SamplerComparison,
    renderer: ThreadedRenderer,
    ordinary: Sampler,
    forced: Option<Sampler>,
    retired: AtomicBool,
}

impl GuestSampler {
    pub(crate) fn new(
        renderer: &ThreadedRenderer,
        bytes: &[u8; 32],
        policy: f32,
        architecture: GpuArchitecture,
    ) -> Result<Arc<Self>, SamplerError> {
        let device = renderer.device();
        // Maxwell decoding leaves the reduction filter unread.
        let reduction = match architecture {
            GpuArchitecture::Maxwell => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
            GpuArchitecture::Ampere => ampere_reduction(bytes)?,
        };
        // The integer capability bound truncates fractional native limits.
        let cap = device.limits().max_sampler_anisotropy as i32 as f32;
        let (mut info, is_srgb, force_eligible, comparison) =
            decode(bytes, cap, device.supports_custom_border_color());
        info.reduction = reduction;
        let ordinary = renderer.create_sampler(info.clone())?;
        let forced = if let Some(level) = forced_anisotropy(policy).filter(|_| force_eligible) {
            let requested = level.min(cap);
            // Values below one reach native creation unchanged; only exactly
            // one disables anisotropy. No lower bound is applied here.
            info.anisotropy = (requested != 1.0).then_some(requested);
            Some(renderer.create_sampler(info)?)
        } else {
            None
        };
        Ok(Arc::new(Self {
            is_srgb,
            comparison,
            renderer: renderer.clone(),
            ordinary,
            forced,
            retired: AtomicBool::new(false),
        }))
    }

    pub(crate) fn comparison(&self) -> SamplerComparison {
        self.comparison
    }

    pub fn is_srgb(&self) -> bool {
        self.is_srgb
    }
    pub fn is_disposed(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }

    /// `can_force_anisotropy` is the texture owner's eligibility result.
    /// A retired guest binding must obtain a current pool entry before rebinding.
    pub fn for_texture(&self, can_force_anisotropy: bool) -> Option<Sampler> {
        if self.is_disposed() {
            return None;
        }
        Some(
            match &self.forced {
                Some(forced) if can_force_anisotropy => forced,
                _ => &self.ordinary,
            }
            .clone(),
        )
    }

    pub(crate) fn retire(&self) {
        if !self.retired.swap(true, Ordering::AcqRel) {
            self.renderer.delete_sampler(self.ordinary.clone());
            if let Some(forced) = &self.forced {
                self.renderer.delete_sampler(forced.clone());
            }
        }
    }
}

/// The reduction mode of an Ampere sampler header. NVIDIA's C797 sampler
/// header (`clc797tex.h`) keeps every Maxwell field and adds
/// `FORCED_INVALID` (word 0, bit 31), which fails here. Native sampler
/// creation fails a minimum or maximum `REDUCTION_FILTER` (word 1, bits 10
/// and 11) on a device without `samplerFilterMinmax`.
fn ampere_reduction(bytes: &[u8; 32]) -> Result<vk::SamplerReductionMode, SamplerError> {
    let word = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let unsupported = |field, value| SamplerError::UnsupportedDescriptor { field, value };
    if word(0) >> 31 != 0 {
        return Err(unsupported("forced invalid", 1));
    }
    let filter = (word(4) >> 10) & 3;
    match filter {
        0 => Ok(vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        1 => Ok(vk::SamplerReductionMode::MIN),
        2 => Ok(vk::SamplerReductionMode::MAX),
        _ => Err(unsupported("reduction filter", filter)),
    }
}

pub(crate) fn decode_sampling(header: &[u8; 12]) -> (SamplerComparison, Option<vk::CompareOp>) {
    let word = |offset| u32::from_le_bytes(header[offset..offset + 4].try_into().unwrap());
    let (word0, word1, word2) = (word(0), word(4), word(8));
    let compare =
        (word0 & (1 << 9) != 0).then(|| vk::CompareOp::from_raw(((word0 >> 10) & 7) as i32));
    let function = match compare {
        Some(vk::CompareOp::LESS) => ComparisonFunction::Less,
        Some(vk::CompareOp::EQUAL) => ComparisonFunction::Equal,
        Some(vk::CompareOp::LESS_OR_EQUAL) => ComparisonFunction::LessOrEqual,
        Some(vk::CompareOp::GREATER) => ComparisonFunction::Greater,
        Some(vk::CompareOp::NOT_EQUAL) => ComparisonFunction::NotEqual,
        Some(vk::CompareOp::GREATER_OR_EQUAL) => ComparisonFunction::GreaterOrEqual,
        Some(vk::CompareOp::ALWAYS) => ComparisonFunction::Always,
        Some(_) => ComparisonFunction::Never,
        // The console returns the filtered first channel through a sampler with comparison
        // disabled.
        None => ComparisonFunction::Disabled,
    };
    let minification = (word1 >> 4) & 3;
    let mip_filter = (word1 >> 6) & 3;
    let mipmap = match (minification, mip_filter) {
        (1 | 2, 2) => ComparisonMipmap::Nearest,
        (1 | 2, 3) => ComparisonMipmap::Linear,
        _ => ComparisonMipmap::None,
    };
    let lod_range_units = if mipmap == ComparisonMipmap::None {
        SamplerComparison::NO_MIP_LOD_RANGE_UNITS
    } else {
        [(word2 & 0xfff) as u16, ((word2 >> 12) & 0xfff) as u16]
    };
    let lod_bias_units = (((word1 >> 12) as i16) << 3) >> 3;
    (
        SamplerComparison {
            function,
            linear_magnification: word1 & 3 == 2,
            linear_minification: minification == 2 && mip_filter != 0,
            mipmap,
            lod_bias_units,
            lod_range_units,
        },
        compare,
    )
}

fn decode(
    bytes: &[u8; 32],
    max_anisotropy: f32,
    custom_border: bool,
) -> (SamplerInfo, bool, bool, SamplerComparison) {
    let (sampling, compare) = decode_sampling(bytes[..12].try_into().unwrap());
    let word = |offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    let word0 = word(0);
    let force_eligible = sampling.linear_minification && sampling.mipmap != ComparisonMipmap::None;
    let anisotropy = [1.0f32, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0][((word0 >> 20) & 7) as usize]
        .min(max_anisotropy);
    let color = [
        f32::from_bits(word(16)),
        f32::from_bits(word(20)),
        f32::from_bits(word(24)),
        f32::from_bits(word(28)),
    ];
    let border = if color[..3] == [0.0; 3] && color[3] == 0.0 {
        SamplerBorderColor::Predefined(vk::BorderColor::FLOAT_TRANSPARENT_BLACK)
    } else if color[..3] == [0.0; 3] && color[3] == 1.0 {
        SamplerBorderColor::Predefined(vk::BorderColor::FLOAT_OPAQUE_BLACK)
    } else if color == [1.0; 4] {
        SamplerBorderColor::Predefined(vk::BorderColor::FLOAT_OPAQUE_WHITE)
    } else if custom_border {
        SamplerBorderColor::CustomRgba(color)
    } else {
        SamplerBorderColor::Predefined(vk::BorderColor::FLOAT_OPAQUE_BLACK)
    };
    let address = |raw| match raw {
        0 => vk::SamplerAddressMode::REPEAT,
        1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 | 6 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    let info = SamplerInfo {
        mag: if sampling.linear_magnification {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        min: if sampling.linear_minification {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        mipmap: if sampling.mipmap == ComparisonMipmap::Linear {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        address: [
            address(word0 & 7),
            address((word0 >> 3) & 7),
            address((word0 >> 6) & 7),
        ],
        lod_bias: sampling.lod_bias(),
        lod: sampling.lod_range(),
        anisotropy: (anisotropy != 1.0).then_some(anisotropy),
        compare,
        border,
        unnormalized: false,
        reduction: vk::SamplerReductionMode::WEIGHTED_AVERAGE,
    };
    (info, word0 & (1 << 13) != 0, force_eligible, sampling)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_sampler_fields_decode_bias_compare_and_limits() {
        let mut bytes = [0; 32];
        let word0 = 1u32 | (5 << 3) | (6 << 6) | (1 << 9) | (5 << 10) | (1 << 13) | (6 << 20);
        bytes[..4].copy_from_slice(&word0.to_le_bytes());
        bytes[4..8].copy_from_slice(&0x01f00ee2u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&0x002c0180u32.to_le_bytes());
        for (dest, value) in bytes[16..]
            .chunks_exact_mut(4)
            .zip([0.125f32, 0.25, 0.5, 1.0])
        {
            dest.copy_from_slice(&value.to_le_bytes());
        }
        let (info, srgb, force, _) = decode(&bytes, 10.0, true);
        assert_eq!(
            info.address,
            [
                vk::SamplerAddressMode::MIRRORED_REPEAT,
                vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
                vk::SamplerAddressMode::CLAMP_TO_BORDER
            ]
        );
        assert_eq!(info.mag, vk::Filter::LINEAR);
        assert_eq!(info.min, vk::Filter::LINEAR);
        assert_eq!(info.mipmap, vk::SamplerMipmapMode::LINEAR);
        assert_eq!(info.compare, Some(vk::CompareOp::NOT_EQUAL));
        assert_eq!(info.anisotropy, Some(10.0));
        assert_eq!(info.lod, [1.5, 2.75]);
        assert_eq!(info.lod_bias, -1.0);
        match info.border {
            SamplerBorderColor::CustomRgba(color) => assert_eq!(color, [0.125, 0.25, 0.5, 1.0]),
            _ => panic!("custom descriptor border was constrained"),
        }
        assert!(srgb && force);
        assert!(!info.unnormalized);
    }

    #[test]
    fn filter_combinations_set_lod_and_anisotropy_eligibility() {
        for (word1, min, mip, lod, force) in [
            (
                0x51u32,
                vk::Filter::NEAREST,
                vk::SamplerMipmapMode::NEAREST,
                [0.0, 0.25],
                false,
            ),
            (
                0x61,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::NEAREST,
                [0.0, 0.25],
                false,
            ),
            (
                0x91,
                vk::Filter::NEAREST,
                vk::SamplerMipmapMode::NEAREST,
                [1.0, 2.0],
                false,
            ),
            (
                0xa1,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::NEAREST,
                [1.0, 2.0],
                true,
            ),
            (
                0xd1,
                vk::Filter::NEAREST,
                vk::SamplerMipmapMode::LINEAR,
                [1.0, 2.0],
                false,
            ),
            (
                0xe1,
                vk::Filter::LINEAR,
                vk::SamplerMipmapMode::LINEAR,
                [1.0, 2.0],
                true,
            ),
            (
                0xf3,
                vk::Filter::NEAREST,
                vk::SamplerMipmapMode::NEAREST,
                [0.0, 0.25],
                false,
            ),
        ] {
            let mut bytes = [0; 32];
            bytes[4..8].copy_from_slice(&word1.to_le_bytes());
            bytes[8..12].copy_from_slice(&0x00200100u32.to_le_bytes());
            let (info, _, eligible, _) = decode(&bytes, 16.0, false);
            assert_eq!(
                (info.min, info.mipmap, info.lod, eligible),
                (min, mip, lod, force),
                "{word1:x}"
            );
            assert_eq!(info.mag, vk::Filter::NEAREST);
            assert!(info.compare.is_none());
        }
    }

    #[test]
    fn anisotropy_and_compare_modes_reach_native_creation() {
        for (index, anisotropy, compare) in [
            (0, None, vk::CompareOp::NEVER),
            (1, Some(2.0), vk::CompareOp::LESS),
            (2, Some(4.0), vk::CompareOp::EQUAL),
            (3, Some(6.0), vk::CompareOp::LESS_OR_EQUAL),
            (4, Some(8.0), vk::CompareOp::GREATER),
            (5, Some(10.0), vk::CompareOp::NOT_EQUAL),
            (6, Some(12.0), vk::CompareOp::GREATER_OR_EQUAL),
            (7, Some(16.0), vk::CompareOp::ALWAYS),
        ] {
            let mut bytes = [0; 32];
            let word0 = (index << 20) | (index << 10) | (1 << 9);
            bytes[..4].copy_from_slice(&u32::to_le_bytes(word0));
            let (info, _, _, _) = decode(&bytes, 16.0, false);
            assert_eq!(info.anisotropy, anisotropy);
            assert_eq!(info.compare, Some(compare));
        }
    }
}
