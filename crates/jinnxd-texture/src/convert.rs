use crate::divide::for_each_piece;
use crate::{LayoutError, MemoryLayout, MipLayout, TextureLayout};

fn require(actual: usize, required: usize) -> Result<(), LayoutError> {
    if actual < required {
        Err(LayoutError::BufferTooSmall { required, actual })
    } else {
        Ok(())
    }
}

impl TextureLayout {
    /// Copies guest storage to mip-major host rows. Padding and excess bytes stay
    /// unchanged, except defined pitch padding copied up to the host row stride.
    /// Both buffers are validated before any write. A level of
    /// [`DIVIDE_BYTES`](crate::DIVIDE_BYTES) of host rows or more divides its
    /// rows among threads started for it; a smaller one allocates nothing.
    pub fn linearize(&self, guest: &[u8], host: &mut [u8]) -> Result<(), LayoutError> {
        require(guest.len(), self.guest_size())?;
        require(host.len(), self.host_size())?;
        for mip in &self.mips {
            let len = self.level_host_size(mip);
            self.level_to_host(
                mip,
                guest,
                &mut host[mip.host_offset..mip.host_offset + len],
            );
        }
        Ok(())
    }

    /// Copies the guest storage of mip `level` to its host rows, with `host`
    /// starting at the mip's first host byte, `host_offset` in the
    /// whole-texture host layout. Padding, validation and the division of a
    /// large level among threads are as for `linearize`.
    pub fn linearize_level(
        &self,
        level: u32,
        guest: &[u8],
        host: &mut [u8],
    ) -> Result<(), LayoutError> {
        let mip = self
            .mips
            .get(level as usize)
            .ok_or(LayoutError::CoordinateOutOfRange)?;
        require(guest.len(), self.guest_size())?;
        let len = self.level_host_size(mip);
        require(host.len(), len)?;
        self.level_to_host(mip, guest, &mut host[..len]);
        Ok(())
    }

    /// Copies host rows to guest storage, preserving unselected guest padding.
    /// Equal pitch and host strides copy entire rows at once.
    /// A short buffer leaves the destination unchanged; no allocation occurs.
    pub fn swizzle(&self, host: &[u8], guest: &mut [u8]) -> Result<(), LayoutError> {
        self.require_pitch_readback()?;
        require(host.len(), self.host_size())?;
        require(guest.len(), self.guest_size())?;
        for mip in &self.mips {
            let slices = host[mip.host_offset..].chunks_exact(mip.host_slice_stride);
            let positions =
                (0..self.desc.layers).flat_map(|layer| (0..mip.depth).map(move |z| (layer, z)));
            for ((layer, z), slice) in positions.zip(slices) {
                self.slice_to_guest(mip, (layer, z), slice, 0, guest);
            }
        }
        Ok(())
    }

    /// Copies one parent-layout slice to host rows starting at byte zero.
    ///
    /// The slice uses the GOB blocks of its mip in the parent texture, as the
    /// size calculation and whole-texture conversions do, so a slice converts
    /// the same bytes as the whole texture at mips where the Z GOB count halves.
    ///
    /// `guest` starts at texture byte `guest_offset`, which must not pass the
    /// slice's first byte (zero for pitch), and must reach the slice's final
    /// byte, or the full extent for pitch; `host` needs this mip's
    /// host_slice_stride.
    pub fn linearize_slice(
        &self,
        level: u32,
        layer: u32,
        z: u32,
        guest_offset: usize,
        guest: &[u8],
        host: &mut [u8],
    ) -> Result<(), LayoutError> {
        let mip = self.select(level, layer, z)?;
        self.require_window(mip, layer, z, guest_offset, guest.len())?;
        require(host.len(), mip.host_slice_stride)?;
        let rows = host.chunks_exact_mut(mip.host_row_stride);
        for (y, host_row) in (0..mip.height_blocks).zip(rows) {
            self.row_to_host(mip, (layer, z, y), guest_offset, guest, host_row);
        }
        Ok(())
    }

    /// Updates one slice while preserving the rest of the parent texture.
    /// `host` starts at zero; geometry, `guest_offset` and the `guest` bound
    /// are as for `linearize_slice`. No allocation occurs.
    pub fn swizzle_slice(
        &self,
        level: u32,
        layer: u32,
        z: u32,
        guest_offset: usize,
        host: &[u8],
        guest: &mut [u8],
    ) -> Result<(), LayoutError> {
        self.require_pitch_readback()?;
        let mip = self.select(level, layer, z)?;
        require(host.len(), mip.host_slice_stride)?;
        self.require_window(mip, layer, z, guest_offset, guest.len())?;
        self.slice_to_guest(mip, (layer, z), host, guest_offset, guest);
        Ok(())
    }

    fn require_window(
        &self,
        mip: &MipLayout,
        layer: u32,
        z: u32,
        guest_offset: usize,
        len: usize,
    ) -> Result<(), LayoutError> {
        let start = match self.desc.memory_layout {
            MemoryLayout::Pitch { .. } => 0,
            MemoryLayout::BlockLinear { .. } => self.byte_offset_unchecked(mip, layer, 0, 0, z),
        };
        if guest_offset > start {
            return Err(LayoutError::CoordinateOutOfRange);
        }
        require(len, self.slice_end(mip, layer, z) - guest_offset)
    }

    /// A pitch readback with unequal strides would copy `width * bpp` bytes per
    /// block row, which for compressed blocks exceeds the row, so those
    /// readbacks are unsupported rather than given a new length.
    fn require_pitch_readback(&self) -> Result<(), LayoutError> {
        if let MemoryLayout::Pitch { stride } = self.desc.memory_layout {
            let mip = &self.mips[0];
            if stride as usize != mip.host_row_stride && self.desc.width != mip.width_blocks {
                return Err(LayoutError::UnsupportedGeometry);
            }
        }
        Ok(())
    }

    /// One past the greatest guest byte a slice transfer touches.
    fn slice_end(&self, mip: &MipLayout, layer: u32, z: u32) -> usize {
        match self.desc.memory_layout {
            MemoryLayout::Pitch { .. } => self.guest_size(),
            MemoryLayout::BlockLinear { .. } => {
                let row_bytes = mip.width_blocks as usize * self.desc.bytes_per_block as usize;
                self.byte_offset_unchecked(mip, layer, row_bytes - 1, mip.height_blocks - 1, z) + 1
            }
        }
    }

    /// The host bytes of every slice of `mip`.
    fn level_host_size(&self, mip: &MipLayout) -> usize {
        mip.host_slice_stride * mip.depth as usize * self.desc.layers as usize
    }

    /// Copies the guest storage of every slice of `mip` to `host`, the
    /// level's host rows. The rows of a large level divide among threads;
    /// each thread writes rows no other writes.
    fn level_to_host(&self, mip: &MipLayout, guest: &[u8], host: &mut [u8]) {
        let stride = mip.host_row_stride;
        let (height, depth) = (mip.height_blocks as usize, mip.depth as usize);
        for_each_piece(host, stride, |first_row, rows| {
            for (row, host_row) in (first_row..).zip(rows.chunks_exact_mut(stride)) {
                let (slice, y) = (row / height, (row % height) as u32);
                let position = ((slice / depth) as u32, (slice % depth) as u32, y);
                self.row_to_host(mip, position, 0, guest, host_row);
            }
        });
    }

    /// Copies the rows of `host`, the host rows of the slice at `layer` and
    /// `z` of `mip`, to `guest`, which starts at texture byte
    /// `guest_offset`.
    fn slice_to_guest(
        &self,
        mip: &MipLayout,
        (layer, z): (u32, u32),
        host: &[u8],
        guest_offset: usize,
        guest: &mut [u8],
    ) {
        let rows = host.chunks_exact(mip.host_row_stride);
        for (y, host_row) in (0..mip.height_blocks).zip(rows) {
            self.row_to_guest(mip, (layer, z, y), host_row, guest_offset, guest);
        }
    }

    /// The bytes of blocks in a row of `mip`. Only they copy to and from
    /// block-linear storage; the last may end inside a segment, as a row of
    /// twelve-byte texels does.
    fn row_bytes(&self, mip: &MipLayout) -> usize {
        mip.width_blocks as usize * self.desc.bytes_per_block as usize
    }

    /// Copies row `y` of the slice at `layer` and `z` of `mip` from `guest`,
    /// which starts at texture byte `guest_offset`, to `host_row`, the row's
    /// host bytes.
    fn row_to_host(
        &self,
        mip: &MipLayout,
        (layer, z, y): (u32, u32, u32),
        guest_offset: usize,
        guest: &[u8],
        host_row: &mut [u8],
    ) {
        match self.desc.memory_layout {
            MemoryLayout::Pitch { stride } => {
                let stride = stride as usize;
                let length = stride.min(mip.host_row_stride);
                let start = y as usize * stride - guest_offset;
                host_row[..length].copy_from_slice(&guest[start..start + length]);
            }
            MemoryLayout::BlockLinear { gob, .. } => self
                .guest_row(mip, gob, (layer, z, y))
                .for_each_span(0, self.row_bytes(mip), |byte, at, length| {
                    let start = byte - guest_offset;
                    host_row[at..at + length].copy_from_slice(&guest[start..start + length]);
                }),
        }
    }

    /// Copies `host_row`, the host bytes of row `y` of the slice at `layer`
    /// and `z` of `mip`, to `guest`, which starts at texture byte
    /// `guest_offset`.
    fn row_to_guest(
        &self,
        mip: &MipLayout,
        (layer, z, y): (u32, u32, u32),
        host_row: &[u8],
        guest_offset: usize,
        guest: &mut [u8],
    ) {
        match self.desc.memory_layout {
            MemoryLayout::Pitch { stride } => {
                let stride = stride as usize;
                let length = if stride == mip.host_row_stride {
                    stride
                } else {
                    self.row_bytes(mip)
                };
                let start = y as usize * stride - guest_offset;
                guest[start..start + length].copy_from_slice(&host_row[..length]);
            }
            MemoryLayout::BlockLinear { gob, .. } => self
                .guest_row(mip, gob, (layer, z, y))
                .for_each_span(0, self.row_bytes(mip), |byte, at, length| {
                    let start = byte - guest_offset;
                    guest[start..start + length].copy_from_slice(&host_row[at..at + length]);
                }),
        }
    }
}
