//! GPU copies between private image allocations that project the same physical GOBs.
use super::{super::PendingLoad, GuestImage, HostDriverError};
use crate::texture_upload::{Conversion, region_target};
use jinnxd_texture::{GOB_BYTES, GOB_ROWS, MemoryLayout};
use jinnxd_vulkan::{
    driver::{DriverImageCopy, DriverRecorder},
    graphics::SampleCopy,
};
use smallvec::SmallVec;
use std::ops::Range;

impl GuestImage {
    /// Whether this direct-conversion image can supply initial aliased texels to a fresh image
    /// with `info` and `layout` via GPU copy without loading guest storage first.
    pub fn can_copy_alias_direct_for(
        &self,
        info: &crate::TextureInfo,
        layout: &jinnxd_texture::TextureLayout,
    ) -> bool {
        if !matches!(self.conversion, Conversion::Direct)
            || self.raw.is_some()
            || self.info.format != info.format
            || self.info.target != info.target
            || self.info.samples_in_x != info.samples_in_x
            || self.info.samples_in_y != info.samples_in_y
            || self.info.gob != info.gob
        {
            return false;
        }
        let normalize = |layout: &jinnxd_texture::TextureLayout| {
            let mut desc = *layout.descriptor();
            if let MemoryLayout::BlockLinear { layer_stride, .. } = &mut desc.memory_layout {
                *layer_stride = layout.layer_stride() as u64;
            }
            desc
        };
        normalize(&self.layout) == normalize(layout)
    }

    /// Private aliases copy the guest bytes only when native storage keeps their encoding.
    pub fn can_copy_alias(&self, reader: &Self) -> bool {
        if !matches!(
            (self.conversion, reader.conversion),
            (Conversion::Direct, Conversion::Direct)
        ) {
            return false;
        }
        let descriptor = |image: &Self| {
            let mut desc = *image.layout.descriptor();
            if let MemoryLayout::BlockLinear { layer_stride, .. } = &mut desc.memory_layout {
                *layer_stride = image.layout.layer_stride() as u64;
            }
            desc
        };
        descriptor(self) == descriptor(reader)
    }

    /// Whether this virtual image maps pages as sparse tiles.
    pub fn is_tiled_virtual(&self) -> bool {
        self.pages.as_ref().is_some_and(|pages| pages.tiled)
    }

    /// The byte stride between layers of this image's guest layout, or zero for a single layer.
    pub fn alias_layer_stride(&self) -> usize {
        self.layout.layer_stride()
    }

    /// Whether the bytes `src..src + len` in this image and `dst..dst + len` in an image of the
    /// same layout hold the same texel positions, with the window over which pairs with the same
    /// layer-local delta get the same answer (`TextureLayout::texel_positions_window`).
    pub fn alias_texels_line_up(&self, src: usize, dst: usize, len: usize) -> (bool, Range<usize>) {
        self.layout.texel_positions_window(src, dst, len)
    }

    pub fn alias_copy(
        &mut self,
        mut reader: Option<&mut Self>,
        pairs: impl Iterator<Item = (u64, u64, Range<u64>)>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let destination = reader.as_deref().unwrap_or(self);
        let whole_layout = self.can_copy_alias(destination);
        let source = self.pages.as_ref().expect("a mapped writer");
        let target = destination.pages.as_ref().expect("a mapped reader");
        let mut runs = Vec::<(Range<usize>, Range<usize>)>::new();
        for (from, to, span) in pairs {
            let source_page = source.mapped_page(from).expect("a mapped page");
            let target_page = target.mapped_page(to).expect("a mapped page");
            let src = source_page.image_byte(span.start) as usize;
            let dst = target_page.image_byte(span.start) as usize;
            let len = (span.end - span.start) as usize;
            if !src.is_multiple_of(GOB_BYTES)
                || !dst.is_multiple_of(GOB_BYTES)
                || !len.is_multiple_of(GOB_BYTES)
            {
                continue;
            }
            if whole_layout
                && let Some((a, b)) = runs.last_mut()
                && a.end == src
                && b.end == dst
            {
                a.end += len;
                b.end += len;
            } else {
                runs.push((src..src + len, dst..dst + len));
            }
        }
        let mut pieces = Vec::new();
        let mut copied = SmallVec::<[Range<u64>; 4]>::new();
        'run: for (src, dst) in runs {
            let first = pieces.len();
            let mut left = self.layout.texel_regions(src.clone())?;
            let mut right = destination.layout.texel_regions(dst.clone())?;
            loop {
                let (a, b) = match (left.next(), right.next()) {
                    (Some(a), Some(b)) => (a, b),
                    (None, None) => break,
                    _ => {
                        pieces.truncate(first);
                        continue 'run;
                    }
                };
                let ma = &self.layout.mips()[a.level as usize];
                let mb = &destination.layout.mips()[b.level as usize];
                let rows =
                    ma.gob_blocks_y * GOB_ROWS as u32 * self.layout.descriptor().block_height;
                let posa = self.layout.enclosing_gobs(a)?;
                let posb = destination.layout.enclosing_gobs(b)?;
                if a.extent != b.extent
                    || !super::super::blocks::same_slab_order((&a, ma), (&b, mb))
                    || ma.gob_blocks_y != mb.gob_blocks_y
                    || a.offset[1] % rows != b.offset[1] % rows
                    || (ma.row_of_gobs != mb.row_of_gobs && a.extent[1] > rows - a.offset[1] % rows)
                    || posa.start - src.start != posb.start - dst.start
                    || posa.len() != posb.len()
                {
                    pieces.truncate(first);
                    continue 'run;
                }
                pieces.push((a, b));
            }
            copied.push(dst.start as u64..dst.end as u64);
        }
        if pieces.is_empty() {
            return Ok(());
        }
        self.pack_sample_grid(recorder)?;
        if let Some(target) = reader.as_deref() {
            target.pack_sample_grid(recorder)?;
        }
        let destination = reader.as_deref().unwrap_or(self);
        let loads: SmallVec<[PendingLoad; 4]> = copied
            .into_iter()
            .map(|bytes| destination.begin_copy(bytes, recorder))
            .collect();
        let mut copy = DriverImageCopy::new(self.storage_image(), destination.storage_image());
        for (a, b) in pieces {
            let (sv, from, extent) = region_target(&self.storage_image().info(), a);
            let (dv, to, _) =
                region_target(&reader.as_deref().unwrap_or(self).storage_image().info(), b);
            let source = self.load_view(sv)?;
            let target = reader.as_deref_mut().unwrap_or(&mut *self).load_view(dv)?;
            copy.add(&source, &target, [from, to], extent)?;
        }
        recorder.copy_mapped_image(copy);
        let target = reader.unwrap_or(self);
        target.copy_sample_grid(
            target.base.layers.clone(),
            SampleCopy::ToMultisample,
            recorder,
        )?;
        for load in loads {
            load.sent(recorder);
        }
        Ok(())
    }
}
