use std::ops::Range;

use crate::TextureLayout;

/// Subresource queries used by texture view matching, overlap checks and
/// per-slice synchronization.
///
/// A subresource is one (layer, level) pair of a 2D texture, or one (z, level)
/// pair of a 3D texture. 3D order is level-major, then z; 2D order is
/// layer-major, then level. Layered 3D textures list only layer zero, which
/// matches the recorded subresource offsets; whether the other layers need
/// entries is open until a console check of layered render targets with a Z
/// GOB count above one.
impl TextureLayout {
    pub fn subresource_count(&self) -> usize {
        if self.is_3d() {
            self.mips.iter().map(|mip| mip.depth as usize).sum()
        } else {
            self.mips.len() * self.desc.layers as usize
        }
    }

    /// Guest byte offset of a subresource, or None past `subresource_count`.
    pub fn subresource_offset(&self, index: usize) -> Option<usize> {
        let (layer_or_z, level) = self.subresource_at(index)?;
        let mip = &self.mips[level as usize];
        Some(if self.is_3d() {
            self.byte_offset_unchecked(mip, 0, 0, 0, layer_or_z)
        } else {
            layer_or_z as usize * self.layer_stride() + mip.guest_offset
        })
    }

    /// (layer, level) of a subresource; the layer is z for 3D textures.
    fn subresource_at(&self, index: usize) -> Option<(u32, u32)> {
        if index >= self.subresource_count() {
            return None;
        }
        if !self.is_3d() {
            let levels = self.mips.len();
            return Some(((index / levels) as u32, (index % levels) as u32));
        }
        let mut z = index;
        for (level, mip) in self.mips.iter().enumerate() {
            if z < mip.depth as usize {
                return Some((z as u32, level as u32));
            }
            z -= mip.depth as usize;
        }
        None
    }

    /// Finds the (layer, level) of the subresource starting exactly at `offset`.
    /// Offsets increase strictly with the index.
    pub fn find_subresource(&self, offset: usize) -> Option<(u32, u32)> {
        let (mut low, mut high) = (0, self.subresource_count());
        while low < high {
            let middle = low + (high - low) / 2;
            match self.subresource_offset(middle)?.cmp(&offset) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return self.subresource_at(middle),
            }
        }
        None
    }

    /// Guest ranges used for overlap tests: one per mip for 3D textures, capped
    /// at the guest size, otherwise one slice per subresource.
    pub fn regions(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        (0..self.region_count()).filter_map(|index| self.region(index))
    }

    /// Guest range of region `index` in `regions` order, or None past the last region.
    pub fn region(&self, index: usize) -> Option<Range<usize>> {
        if index >= self.region_count() {
            return None;
        }
        if self.is_3d() {
            let mip = &self.mips[index];
            let size = mip.guest_size.min(self.guest_size() - mip.guest_offset);
            return Some(mip.guest_offset..mip.guest_offset + size);
        }
        let start = self.subresource_offset(index)?;
        Some(start..start + self.mips[index % self.mips.len()].slice_size)
    }

    fn region_count(&self) -> usize {
        if self.is_3d() {
            self.mips.len()
        } else {
            self.subresource_count()
        }
    }
}
