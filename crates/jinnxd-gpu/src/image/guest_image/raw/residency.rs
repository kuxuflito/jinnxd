//! Copies reach only resident guest blocks once an array has an explicit page map.
use super::{GuestImage, GuestImages, RawBlockCopy};
use crate::HostDriverError;
use jinnxd_texture::TexelRegion;
use jinnxd_vulkan::driver::DriverRecorder;
use smallvec::SmallVec;

impl GuestImages {
    /// Returns the writable pieces only when the explicit map cuts the rectangle.
    /// Initial residency must be recorded before allocating epoch-local upload data.
    pub(super) fn astc_write_regions(
        &self,
        image: &mut GuestImage,
        region: TexelRegion,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<SmallVec<[TexelRegion; 2]>>, HostDriverError> {
        let Some(state) = &image.pages else {
            return Ok(None);
        };
        if !state.explicit {
            self.prepare_virtual_write(image, region, recorder)?;
            return Ok(None);
        }
        let span = image.layout.enclosing_gobs(region)?;
        let span = span.start as u64..span.end as u64;
        let mut runs = state.runs(span.clone(), true).peekable();
        if runs.peek() == Some(&span) {
            return Ok(None);
        }
        let mut parts = SmallVec::new();
        for run in runs {
            for tile in image
                .layout
                .texel_regions(run.start as usize..run.end as usize)?
            {
                parts.extend(super::intersection(region, tile));
            }
        }
        Ok(Some(parts))
    }
}
impl RawBlockCopy {
    pub(super) fn keep_regions(&mut self, f: [u32; 2], region: TexelRegion, parts: &[TexelRegion]) {
        let mut pieces = SmallVec::new();
        for part in parts {
            let start: [u32; 2] =
                std::array::from_fn(|i| (part.offset[i] - region.offset[i]) / f[i]);
            let end: [u32; 2] = std::array::from_fn(|i| start[i] + part.extent[i].div_ceil(f[i]));
            for (source, delta, extent) in &self.pieces {
                let begin: [u32; 2] = std::array::from_fn(|i| start[i].max(delta[i]));
                let size: [u32; 2] = std::array::from_fn(|i| {
                    end[i].min(delta[i] + extent[i]).saturating_sub(begin[i])
                });
                if !size.contains(&0) {
                    let offset = std::array::from_fn(|i| begin[i] - delta[i]);
                    pieces.push((source.at(offset), begin, size));
                }
            }
        }
        self.pieces = pieces;
    }
}
