//! Output surfaces: `A8B8G8R8`/`X8B8G8R8`,
//! `A8R8G8B8` and NV12; other formats write nothing.
//!
//! Each plane is assembled in a rented or kept buffer and written whole, so row
//! padding and lines past the composed size carry the buffer's earlier bytes. Channel
//! narrowing follows the recorded executes: groups of 8 (RGBA) or 16 (luma)
//! pixels and 8 chroma pairs saturate, the remaining pixels of each row wrap.
//! NV12 chroma groups shift each 64-bit pair of channels right by 2 as a
//! whole, so the low bits of B (and of the next pixel's G) enter the top of
//! the previous channel before saturation. This leak is the first candidate
//! for a console comparison.

use std::ops::Range;

use jinnxd_texture::GOB_ROWS;

use crate::pool::{self, BufferPool};
use crate::surface::{Pixel, PlaneLayout, Surface, downsample, downsample_saturating};
use crate::types::{OutputSurfaceConfig, PixelFormat, PlaneOffsets};
use crate::{DeviceMemory, VicError, write_memory};

mod simd;

/// Byte order of an RGBA output plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChannelOrder {
    /// `A8B8G8R8` and `X8B8G8R8`: R, G, B, A in memory.
    Rgba,
    /// `A8R8G8B8`: B, G, R, A in memory.
    Bgra,
}

/// The channel order of an RGBA output format, `None` for other formats.
pub(crate) fn rgba_order(config: &OutputSurfaceConfig) -> Option<ChannelOrder> {
    match PixelFormat::from_raw(config.out_pixel_format())? {
        PixelFormat::A8B8G8R8 | PixelFormat::X8B8G8R8 => Some(ChannelOrder::Rgba),
        PixelFormat::A8R8G8B8 => Some(ChannelOrder::Bgra),
        _ => None,
    }
}

/// Composed pixels, asked for one row at a time from row 0 down.
pub(crate) trait ComposedRows {
    fn width(&self) -> usize;
    fn height(&self) -> usize;
    /// Row `y`, at least [`width`](Self::width) pixels.
    fn row(&mut self, y: usize) -> &[Pixel];
}

impl ComposedRows for &Surface {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.height
    }

    fn row(&mut self, y: usize) -> &[Pixel] {
        &self.pixels.data[y * self.width..]
    }
}

/// Where an RGBA output plane is assembled before its one guest write.
enum RgbaAssembly {
    /// The packed plane, whole, in a buffer rented from the byte pool.
    Pooled,
    /// The packed plane, whole, in the kept large packed plane. A
    /// block-linear target is converted into a rented buffer.
    LargePacked,
    /// GOB rows converted into the kept large block-linear plane.
    LargeBlockLinear { gobs: usize },
}

fn rgba_assembly(layout: &PlaneLayout) -> RgbaAssembly {
    if pool::pooled(layout.height * layout.pitch()) {
        return RgbaAssembly::Pooled;
    }
    match layout.gob_blocks_in_y {
        Some(gobs) if !pool::pooled(layout.size()) => RgbaAssembly::LargeBlockLinear { gobs },
        _ => RgbaAssembly::LargePacked,
    }
}

/// Whether writing an RGBA output of `width` x `height` pixels rents a
/// buffer from the byte pool.
pub(crate) fn rgba_rents_from_pool(
    config: &OutputSurfaceConfig,
    width: usize,
    height: usize,
) -> bool {
    let layout = PlaneLayout {
        width,
        height,
        bytes_per_pixel: 4,
        gob_blocks_in_y: gob_blocks_in_y(config),
    };
    match rgba_assembly(&layout) {
        RgbaAssembly::Pooled => true,
        RgbaAssembly::LargePacked => layout.gob_blocks_in_y.is_some(),
        RgbaAssembly::LargeBlockLinear { .. } => false,
    }
}

fn gob_blocks_in_y(config: &OutputSurfaceConfig) -> Option<usize> {
    (config.out_blk_kind() != 0).then(|| 1 << config.out_blk_height())
}

pub(crate) fn write<M: DeviceMemory + ?Sized>(
    memory: &mut M,
    buffers: &mut BufferPool<u8>,
    large: &mut LargePlanes,
    input: &Surface,
    config: &OutputSurfaceConfig,
    offsets: &PlaneOffsets,
) -> Result<(), VicError> {
    if let Some(order) = rgba_order(config) {
        return write_rgba(memory, buffers, large, input, config, offsets.luma, order);
    }
    match PixelFormat::from_raw(config.out_pixel_format()) {
        Some(PixelFormat::Y8___V8U8_N420) => {
            Output::new(memory, buffers, large, config).write_nv12(input, config, offsets)
        }
        Some(format) => {
            log::error!(target: "Vic", "Write: Unsupported pixel format \"{format:?}\".");
            Ok(())
        }
        None => {
            log::error!(target: "Vic", "Write: Unsupported pixel format \"{}\".", config.out_pixel_format());
            Ok(())
        }
    }
}

/// Writes an RGBA output plane of `rows` at `offset`.
pub(crate) fn write_rgba<M: DeviceMemory + ?Sized>(
    memory: &mut M,
    buffers: &mut BufferPool<u8>,
    large: &mut LargePlanes,
    rows: impl ComposedRows,
    config: &OutputSurfaceConfig,
    offset: u32,
    order: ChannelOrder,
) -> Result<(), VicError> {
    Output::new(memory, buffers, large, config).write_rgba(rows, offset, order)
}

struct Output<'a, M: ?Sized> {
    memory: &'a mut M,
    buffers: &'a mut BufferPool<u8>,
    large: &'a mut LargePlanes,
    gob_blocks_in_y: Option<usize>,
}

/// Output planes too large for the pool. Renting one gives a new zeroed
/// buffer that no later execute sees, so these keep one buffer per plane
/// geometry instead: a conversion writes the same bytes of it on every
/// execute, and the bytes it never writes stay zero from allocation.
///
/// `packed` holds whole packed planes: linear planes, and block-linear ones
/// whose block-linear plane fits in the pool. A larger block-linear plane is
/// converted from one GOB row of packed rows at a time in `strip`.
#[derive(Debug, Default)]
pub(crate) struct LargePlanes {
    packed: LargePlane,
    block_linear: LargePlane,
    strip: Vec<u8>,
}

#[derive(Debug, Default)]
struct LargePlane {
    geometry: Option<(PlaneLayout, usize)>,
    data: Vec<u8>,
}

impl LargePlane {
    /// The plane's `len` bytes, zeroed when the geometry changes. A buffer
    /// too small for the new geometry is freed before the larger one is
    /// allocated, so the two are never held at once.
    fn take(&mut self, layout: PlaneLayout, len: usize) -> Result<&mut [u8], VicError> {
        if self.geometry != Some((layout, len)) {
            self.geometry = None;
            if self.data.capacity() < len {
                self.data = Vec::new();
            }
            self.data.clear();
            self.data
                .try_reserve_exact(len)
                .map_err(|_| VicError::OutOfMemory { elements: len })?;
            self.data.resize(len, 0);
            self.geometry = Some((layout, len));
        }
        Ok(&mut self.data)
    }
}

fn narrow(vector: bool, value: u16) -> u8 {
    if vector {
        downsample_saturating(value)
    } else {
        downsample(value)
    }
}

fn rgba_row(input: &[Pixel], output: &mut [u8], width: usize, order: ChannelOrder) {
    let vector_end = width & !7;
    let start = simd::rgba(input, output, vector_end, order);
    for x in start..width {
        let p = input[x];
        let (first, third) = match order {
            ChannelOrder::Rgba => (p.r, p.b),
            ChannelOrder::Bgra => (p.b, p.r),
        };
        output[x * 4..x * 4 + 4].copy_from_slice(&[
            narrow(x < vector_end, first),
            narrow(x < vector_end, p.g),
            narrow(x < vector_end, third),
            narrow(x < vector_end, p.a),
        ]);
    }
}

fn luma_row(input: &[Pixel], output: &mut [u8], width: usize) {
    let vector_end = width & !15;
    let start = simd::luma(input, output, vector_end);
    for x in start..width {
        output[x] = narrow(x < vector_end, input[x].r);
    }
}

fn chroma_row(input: &[Pixel], output: &mut [u8], width: usize) {
    let vector_end = width & !7;
    let start = simd::chroma(input, output, vector_end);
    for x in (start..vector_end).step_by(2) {
        // The same cross-channel leak and signed pack as the vector groups.
        let (a, b) = (input[2 * x], input[2 * x + 2]);
        let lane =
            u64::from(a.g) | u64::from(a.b) << 16 | u64::from(b.g) << 32 | u64::from(b.b) << 48;
        for (i, out) in output[2 * x..2 * x + 4].iter_mut().enumerate() {
            *out = ((lane >> 2 >> (16 * i)) as u16 as i16).clamp(0, 255) as u8;
        }
    }
    for x in vector_end..width {
        let p = input[2 * x];
        output[2 * x] = downsample(p.g);
        output[2 * x + 1] = downsample(p.b);
    }
}

impl<'a, M: DeviceMemory + ?Sized> Output<'a, M> {
    fn new(
        memory: &'a mut M,
        buffers: &'a mut BufferPool<u8>,
        large: &'a mut LargePlanes,
        config: &OutputSurfaceConfig,
    ) -> Self {
        Self {
            memory,
            buffers,
            large,
            gob_blocks_in_y: gob_blocks_in_y(config),
        }
    }

    fn layout(&self, width: usize, height: usize, bytes_per_pixel: usize) -> PlaneLayout {
        PlaneLayout {
            width,
            height,
            bytes_per_pixel,
            gob_blocks_in_y: self.gob_blocks_in_y,
        }
    }

    fn write_rgba(
        &mut self,
        mut rows: impl ComposedRows,
        offset: u32,
        order: ChannelOrder,
    ) -> Result<(), VicError> {
        let (width, height) = (rows.width(), rows.height());
        let layout = self.layout(width, height, 4);
        let stride = layout.pitch();
        let mut pack = |dst: &mut [u8], range: Range<usize>| {
            let first = range.start;
            for y in range {
                rgba_row(rows.row(y), &mut dst[(y - first) * stride..], width, order);
            }
        };
        let len = height * stride;
        match rgba_assembly(&layout) {
            RgbaAssembly::Pooled => {
                let mut dst = self.buffers.rent(len)?;
                pack(&mut dst.data, 0..height);
                self.write_plane(&layout, dst.span(), offset)?;
                self.buffers.give_back(dst);
                Ok(())
            }
            RgbaAssembly::LargePacked => {
                let packed = self.large.packed.take(layout, len)?;
                pack(packed, 0..height);
                write_plane(
                    self.memory,
                    self.buffers,
                    &mut self.large.block_linear,
                    &layout,
                    packed,
                    offset,
                )
            }
            RgbaAssembly::LargeBlockLinear { gobs } => {
                let dst = self.large.block_linear.take(layout, layout.size())?;
                let strip = &mut self.large.strip;
                strip.resize(GOB_ROWS * stride, 0);
                for top in (0..height).step_by(GOB_ROWS) {
                    let range = top..(top + GOB_ROWS).min(height);
                    pack(strip, range.clone());
                    layout.copy_rows_to_block_linear(gobs, range, strip, dst);
                }
                write_memory(self.memory, offset, dst)
            }
        }
    }

    fn write_nv12(
        &mut self,
        input: &Surface,
        config: &OutputSurfaceConfig,
        offsets: &PlaneOffsets,
    ) -> Result<(), VicError> {
        let luma = self.layout(
            config.out_luma_width() as usize + 1,
            config.out_luma_height() as usize + 1,
            1,
        );
        let width = luma.width.min(input.width);
        let height = luma.height.min(input.height);
        let y_stride = luma.pitch();
        let mut dst = self.buffers.rent(luma.height * y_stride)?;
        for y in 0..height {
            luma_row(
                &input.pixels.data[y * input.width..],
                &mut dst.data[y * y_stride..],
                width,
            );
        }
        self.write_plane(&luma, dst.span(), offsets.luma)?;
        self.buffers.give_back(dst);

        let chroma = self.layout(
            config.out_chroma_width() as usize + 1,
            config.out_chroma_height() as usize + 1,
            2,
        );
        let uv_width = chroma.width.min(width.div_ceil(2));
        let uv_height = chroma.height.min(height.div_ceil(2));
        let uv_stride = chroma.pitch();
        let mut dst = self.buffers.rent(chroma.height * uv_stride)?;
        for y in 0..uv_height {
            let row = &input.pixels.data[2 * y * input.width..];
            let out = &mut dst.data[y * uv_stride..];
            chroma_row(row, out, uv_width);
        }
        self.write_plane(&chroma, dst.span(), offsets.chroma_u)?;
        self.buffers.give_back(dst);
        Ok(())
    }

    fn write_plane(
        &mut self,
        layout: &PlaneLayout,
        src: &[u8],
        offset: u32,
    ) -> Result<(), VicError> {
        write_plane(
            self.memory,
            self.buffers,
            &mut self.large.block_linear,
            layout,
            src,
            offset,
        )
    }
}

/// Writes a plane assembled with rows `pitch()` apart, as is for linear
/// targets or converted to block-linear in a second buffer.
fn write_plane<M: DeviceMemory + ?Sized>(
    memory: &mut M,
    buffers: &mut BufferPool<u8>,
    large: &mut LargePlane,
    layout: &PlaneLayout,
    src: &[u8],
    offset: u32,
) -> Result<(), VicError> {
    let Some(gobs) = layout.gob_blocks_in_y else {
        return write_memory(memory, offset, src);
    };
    let len = layout.size();
    if !pool::pooled(len) {
        let dst = large.take(*layout, len)?;
        layout.copy_rows_to_block_linear(gobs, 0..layout.height, src, dst);
        return write_memory(memory, offset, dst);
    }
    let mut dst = buffers.rent(len)?;
    layout.copy_rows_to_block_linear(gobs, 0..layout.height, src, &mut dst.data);
    write_memory(memory, offset, dst.span())?;
    buffers.give_back(dst);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PixelFormat;

    #[test]
    fn packed_rows_saturate_groups_wrap_tails_and_preserve_padding() {
        let pixels = [Pixel {
            r: 4096,
            g: 1027,
            b: 511,
            a: 65535,
        }; 18];
        // Offset both slices so the native kernels must allow unaligned access.
        let input = &pixels[1..];
        for order in [ChannelOrder::Rgba, ChannelOrder::Bgra] {
            let mut bytes = [0xa5; 73];
            rgba_row(input, &mut bytes[1..], 17, order);
            let (group, tail) = match order {
                ChannelOrder::Rgba => ([255, 255, 127, 255], [0, 0, 127, 255]),
                ChannelOrder::Bgra => ([127, 255, 255, 255], [127, 0, 0, 255]),
            };
            for pixel in bytes[1..65].chunks_exact(4) {
                assert_eq!(pixel, group);
            }
            assert_eq!(&bytes[65..69], &tail);
            assert_eq!(bytes[0], 0xa5);
            assert_eq!(&bytes[69..], &[0xa5; 4]);
        }
        let mut bytes = [0xa5; 22];
        luma_row(input, &mut bytes[1..], 17);
        assert_eq!(&bytes[1..17], &[255; 16]);
        assert_eq!(bytes[17], 0);
        assert_eq!(bytes[0], 0xa5);
        assert_eq!(&bytes[18..], &[0xa5; 4]);
    }

    #[test]
    fn chroma_odd_width_keeps_lane_leakage_signed_pack_and_tail() {
        let mut pixels = [Pixel::default(); 17];
        for i in 0..9 {
            pixels[2 * i].g = 1024;
            pixels[2 * i].b = if i.is_multiple_of(2) { 1 } else { 2 };
        }
        let mut bytes = [0xa5; 23];
        // A group needs only fifteen luma pixels, including its last sample.
        chroma_row(&pixels[..15], &mut bytes[1..], 8);
        assert_eq!(
            &bytes[1..17],
            &[255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0]
        );
        assert_eq!(&bytes[17..], &[0xa5; 6]);
        chroma_row(&pixels, &mut bytes[1..], 9);
        assert_eq!(&bytes[17..19], &[0, 0]);
        assert_eq!(bytes[0], 0xa5);
        assert_eq!(&bytes[19..], &[0xa5; 4]);
    }

    /// Guest memory that keeps its last write.
    #[derive(Default)]
    struct LastWrite(Vec<u8>);

    impl DeviceMemory for LastWrite {
        fn read(&self, _: u64, _: &mut [u8]) -> Result<(), crate::MemoryFault> {
            unreachable!()
        }
        fn write(&mut self, _: u64, data: &[u8]) -> Result<(), crate::MemoryFault> {
            self.0 = data.to_vec();
            Ok(())
        }
    }

    /// Writes a block-linear RGBA surface of `width` x `height` pixels filled
    /// from `seed` and returns the plane written to the guest.
    fn write_large(large: &mut LargePlanes, width: usize, height: usize, seed: u16) -> Vec<u8> {
        let mut surfaces = BufferPool::default();
        let mut input = Surface::new(&mut surfaces, width, height).unwrap();
        for (i, pixel) in input.pixels.data.iter_mut().enumerate() {
            let value = (i as u16).wrapping_mul(seed) & 0x3ff;
            *pixel = Pixel {
                r: value,
                g: value ^ 0x155,
                b: value ^ 0x2aa,
                a: 0x3ff,
            };
        }
        // A8B8G8R8, block-linear with 16 GOBs per block.
        let format = (0..=u8::MAX)
            .find(|&raw| PixelFormat::from_raw(raw) == Some(PixelFormat::A8B8G8R8))
            .unwrap();
        let mut bytes = [0; crate::ConfigStruct::SIZE];
        bytes[32..40].copy_from_slice(&(u64::from(format) | 1 << 11 | 4 << 15).to_le_bytes());
        let config = crate::ConfigStruct::from_bytes(&bytes).output_surface_config;
        let mut memory = LastWrite::default();
        write(
            &mut memory,
            &mut BufferPool::default(),
            large,
            &input,
            &config,
            &PlaneOffsets::default(),
        )
        .unwrap();
        memory.0
    }

    /// Planes above the pool's size limit are rented as new zeroed buffers;
    /// the kept planes must write the same bytes, including the zero bytes
    /// past the last row of a 1080-row surface, after other geometries and
    /// pixels.
    #[test]
    fn large_planes_write_as_new_zeroed_buffers() {
        let fresh = write_large(&mut LargePlanes::default(), 1920, 1080, 7);
        let mut large = LargePlanes::default();
        write_large(&mut large, 1920, 1088, 3);
        write_large(&mut large, 1920, 1080, 5);
        assert!(write_large(&mut large, 1920, 1080, 7) == fresh);
        // The ninth row of 128-row blocks holds rows 1024 to 1151: GOBs 7 to
        // 15 of each of its 120 GOB columns lie past row 1079.
        let (gob, block) = (512, 512 * 16);
        for column in 0..120 {
            let start = 8 * 120 * block + column * block + 7 * gob;
            assert!(fresh[start..start + 9 * gob].iter().all(|&byte| byte == 0));
        }
    }

    #[test]
    fn native_dispatch_rejects_short_allocations_before_access() {
        let pixels = [Pixel::default(); 16];
        let mut bytes = [0xa5; 32];
        assert_eq!(
            simd::rgba(&pixels[..7], &mut bytes, 8, ChannelOrder::Rgba),
            0
        );
        assert_eq!(
            simd::rgba(&pixels, &mut bytes[..31], 8, ChannelOrder::Bgra),
            0
        );
        assert_eq!(simd::luma(&pixels[..15], &mut bytes, 16), 0);
        assert_eq!(simd::luma(&pixels, &mut bytes[..15], 16), 0);
        assert_eq!(simd::chroma(&pixels[..14], &mut bytes, 8), 0);
        assert_eq!(simd::chroma(&pixels, &mut bytes[..15], 8), 0);
        assert_eq!(bytes, [0xa5; 32]);
    }
}
