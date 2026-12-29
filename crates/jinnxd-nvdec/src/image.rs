//! Surface transfers between guest memory and decoded pictures. Guest surfaces
//! are 8-bit 4:2:0, block-linear with two GOBs per block: a luma plane and an
//! interleaved UV plane. Pitch-linear and high bit depth surfaces are not
//! supported.
//!
//! Offsets are register values in 256-byte units. Output regions are acquired
//! and released in a fixed order: direct backing publishes after conversion,
//! staging writes back when its region is dropped, and bytes the layout skips
//! keep their contents.

use crate::error::NvdecError;
use crate::layout::{Piece, PlaneLayout, gob_segments, read_region};
use crate::memory::{DeviceMemory, OutputSpan, WritableRegion, device_address};
use crate::surface::{PlanarSurface, PlanarSurfaceMut};
use jinnxd_texture::{GOB_BYTES, GOB_ROW_BYTES, GOB_ROWS, GobArrangement, SEGMENT_BYTES};

/// A plane of host rows: `stride` bytes apart, starting at `start`.
#[derive(Clone, Copy)]
struct Rows<'a> {
    data: &'a [u8],
    start: usize,
    stride: usize,
}

impl Rows<'_> {
    fn at(&self, y: usize, x: usize) -> Option<usize> {
        let index = self.start + y * self.stride + x;
        (index < self.data.len()).then_some(index)
    }
}

fn stride(value: i32) -> usize {
    value.max(0) as usize
}

/// Fills the surface from guest memory, reading each plane into `buffer`.
pub fn read_surface<M, S>(
    memory: &M,
    surface: &mut S,
    luma_offset: u32,
    chroma_offset: u32,
    buffer: &mut Vec<u8>,
) -> Result<(), NvdecError>
where
    M: DeviceMemory + ?Sized,
    S: PlanarSurfaceMut + ?Sized,
{
    let (width, height, y_stride) = (surface.width(), surface.height(), surface.stride());
    let (uv_width, uv_height, uv_stride) =
        (surface.uv_width(), surface.uv_height(), surface.uv_stride());
    let [y_plane, u_plane, v_plane] = surface.planes_mut();

    let luma = PlaneLayout::new(width, height, 1);
    let source = read_region(memory, device_address(luma_offset), luma.span()?, buffer)?;
    read_luma(&luma, source, y_plane, stride(y_stride));

    let chroma = PlaneLayout::new(uv_width, uv_height, 2);
    let source = read_region(
        memory,
        device_address(chroma_offset),
        chroma.span()?,
        buffer,
    )?;
    read_chroma(&chroma, source, u_plane, v_plane, stride(uv_stride));
    Ok(())
}

fn read_luma(layout: &PlaneLayout, source: &[u8], plane: &mut [u8], stride: usize) {
    let segment = |plane: &mut [u8], y: usize, x: usize, offset: usize, len: usize| {
        let at = y * stride + x;
        if let (Some(dst), Some(src)) = (
            plane.get_mut(at..at + len),
            source.get(offset..offset + len),
        ) {
            dst.copy_from_slice(src);
        }
    };
    layout.pieces(|piece| match piece {
        Piece::Gob { top, left, base } => {
            // Rows at least a GOB apart do not overlap, so the order of the
            // GOB's segments does not matter.
            let end = (top + GOB_ROWS - 1) * stride + left + GOB_ROW_BYTES;
            match source.get(base..base + GOB_BYTES) {
                Some(gob) if stride >= GOB_ROW_BYTES && end <= plane.len() => {
                    let rows = &mut plane[top * stride + left..end];
                    GobArrangement::Tegra.copy_to_rows(gob, rows, stride);
                }
                _ => gob_segments(top, left, base, |y, x, offset| {
                    segment(plane, y, x, offset, SEGMENT_BYTES)
                }),
            }
        }
        Piece::Segment { y, x, offset, len } => segment(plane, y, x, offset, len),
    });
}

fn read_chroma(layout: &PlaneLayout, source: &[u8], u: &mut [u8], v: &mut [u8], stride: usize) {
    let segment = |u: &mut [u8], v: &mut [u8], y: usize, x: usize, offset: usize, len: usize| {
        for pair in (0..len).step_by(2) {
            let at = y * stride + (x + pair) / 2;
            if let (Some(u), Some(v), Some(src)) = (
                u.get_mut(at),
                v.get_mut(at),
                source.get(offset + pair..offset + pair + 2),
            ) {
                *u = src[0];
                *v = src[1];
            }
        }
    };
    const PAIRS: usize = GOB_ROW_BYTES / 2;
    layout.pieces(|piece| match piece {
        Piece::Gob { top, left, base } => {
            let end = (top + GOB_ROWS - 1) * stride + left / 2 + PAIRS;
            match source.get(base..base + GOB_BYTES) {
                Some(gob) if stride >= PAIRS && end <= u.len().min(v.len()) => {
                    let mut rows = [0; GOB_BYTES];
                    GobArrangement::Tegra.copy_to_rows(gob, &mut rows, GOB_ROW_BYTES);
                    for (row, pairs) in rows.chunks_exact(GOB_ROW_BYTES).enumerate() {
                        let at = (top + row) * stride + left / 2;
                        deinterleave(pairs, &mut u[at..at + PAIRS], &mut v[at..at + PAIRS]);
                    }
                }
                _ => gob_segments(top, left, base, |y, x, offset| {
                    segment(u, v, y, x, offset, SEGMENT_BYTES)
                }),
            }
        }
        Piece::Segment { y, x, offset, len } => segment(u, v, y, x, offset, len),
    });
}

/// Reused conversion storage: the plane being converted.
#[derive(Default)]
pub struct SurfaceWriteScratch {
    plane: StagedPlane,
}

/// Converted bytes at their block-linear offsets, published as one span per
/// run of adjacent pieces. A frame-sized plane is mostly a single run, so
/// publication copies a few large ranges instead of one 16-byte segment at a
/// time. Bytes outside the spans are stale and never published, so bytes the
/// layout skips keep their guest contents.
#[derive(Default)]
struct StagedPlane {
    bytes: Vec<u8>,
    spans: Vec<OutputSpan>,
}
impl StagedPlane {
    fn prepare(&mut self, region: &WritableRegion) -> Result<(), NvdecError> {
        self.spans.clear();
        // The buffer only grows: a smaller plane uses its prefix, so the
        // bytes are not zero-filled again on every frame.
        if let Some(more) = region.size().checked_sub(self.bytes.len()) {
            self.bytes
                .try_reserve(more)
                .map_err(|_| NvdecError::OutOfMemory)?;
            self.bytes.resize(region.size(), 0);
        }
        Ok(())
    }
    /// The `len` bytes at `offset`, recorded for publication. Pieces arrive in
    /// ascending offset order, so a piece adjacent to the previous one extends
    /// its span.
    fn stage(&mut self, offset: usize, len: usize) -> &mut [u8] {
        match self.spans.last_mut() {
            Some(span) if span.offset + span.size == offset => span.size += len,
            _ => self.spans.push(OutputSpan {
                offset,
                source: offset,
                size: len,
            }),
        }
        &mut self.bytes[offset..offset + len]
    }
    fn publish(&self, region: &mut WritableRegion) {
        region.write_batch(&self.bytes, &self.spans);
    }
}

/// Writes the surface as one frame.
pub fn write_surface_with_scratch<M, S>(
    memory: &mut M,
    surface: &S,
    luma_offset: u32,
    chroma_offset: u32,
    scratch: &mut SurfaceWriteScratch,
) -> Result<(), NvdecError>
where
    M: DeviceMemory + ?Sized,
    S: PlanarSurface + ?Sized,
{
    let [y_plane, u_plane, v_plane] = surface.planes();
    let (y_stride, uv_stride) = (stride(surface.stride()), stride(surface.uv_stride()));
    let luma = PlaneLayout::new(surface.width(), surface.height(), 1);
    let rows = Rows {
        data: y_plane,
        start: 0,
        stride: y_stride,
    };
    let mut luma_region = memory.acquire_output(device_address(luma_offset), luma.span()?)?;
    luma_region.refresh_copy(memory);
    write_luma(&mut luma_region, &luma, rows, scratch)?;
    luma_region.publish_copy(memory);

    let chroma = PlaneLayout::new(surface.uv_width(), surface.uv_height(), 2);
    let rows = |data| Rows {
        data,
        start: 0,
        stride: uv_stride,
    };
    let mut chroma_region = memory.acquire_output(device_address(chroma_offset), chroma.span()?)?;
    chroma_region.refresh_copy(memory);
    write_chroma(
        &mut chroma_region,
        &chroma,
        rows(u_plane),
        rows(v_plane),
        scratch,
    )?;
    chroma_region.publish_copy(memory);
    Ok(())
}

/// Writes the surface's even rows to the top field and its odd rows to the
/// bottom field, each half the height rounded down.
pub fn write_surface_fields_with_scratch<M, S>(
    memory: &mut M,
    surface: &S,
    luma_top_offset: u32,
    chroma_top_offset: u32,
    luma_bottom_offset: u32,
    chroma_bottom_offset: u32,
    scratch: &mut SurfaceWriteScratch,
) -> Result<(), NvdecError>
where
    M: DeviceMemory + ?Sized,
    S: PlanarSurface + ?Sized,
{
    let [y_plane, u_plane, v_plane] = surface.planes();
    let (y_stride, uv_stride) = (stride(surface.stride()), stride(surface.uv_stride()));
    let field = |data, start, stride| Rows {
        data,
        start,
        stride: stride * 2,
    };

    let luma = PlaneLayout::new(surface.width(), surface.height() / 2, 1);
    let span = luma.span()?;
    let mut luma_top = memory.acquire_output(device_address(luma_top_offset), span)?;
    let mut luma_bottom = memory.acquire_output(device_address(luma_bottom_offset), span)?;
    luma_top.refresh_copy(memory);
    write_luma(&mut luma_top, &luma, field(y_plane, 0, y_stride), scratch)?;
    luma_top.publish_copy(memory);
    // The bottom field starts one row into each plane; a plane shorter than
    // one row fails after that plane's top field was written.
    if y_stride > y_plane.len() {
        return Err(NvdecError::InvalidSurfaceSize);
    }
    luma_bottom.refresh_copy(memory);
    write_luma(
        &mut luma_bottom,
        &luma,
        field(y_plane, y_stride, y_stride),
        scratch,
    )?;
    luma_bottom.publish_copy(memory);

    let chroma = PlaneLayout::new(surface.uv_width(), surface.uv_height() / 2, 2);
    let span = chroma.span()?;
    let mut chroma_top = memory.acquire_output(device_address(chroma_top_offset), span)?;
    let mut chroma_bottom = memory.acquire_output(device_address(chroma_bottom_offset), span)?;
    let (u, v) = (field(u_plane, 0, uv_stride), field(v_plane, 0, uv_stride));
    chroma_top.refresh_copy(memory);
    write_chroma(&mut chroma_top, &chroma, u, v, scratch)?;
    chroma_top.publish_copy(memory);
    if uv_stride > u_plane.len() || uv_stride > v_plane.len() {
        return Err(NvdecError::InvalidSurfaceSize);
    }
    let (u, v) = (
        field(u_plane, uv_stride, uv_stride),
        field(v_plane, uv_stride, uv_stride),
    );
    chroma_bottom.refresh_copy(memory);
    write_chroma(&mut chroma_bottom, &chroma, u, v, scratch)?;
    chroma_bottom.publish_copy(memory);
    Ok(())
}

fn write_luma(
    region: &mut WritableRegion,
    layout: &PlaneLayout,
    rows: Rows<'_>,
    scratch: &mut SurfaceWriteScratch,
) -> Result<(), NvdecError> {
    let plane = &mut scratch.plane;
    plane.prepare(region)?;
    let region_size = region.size();
    let segment = |plane: &mut StagedPlane, y: usize, x: usize, offset: usize, len: usize| {
        if let Some(source) = rows.at(y, x) {
            let size = len
                .min(rows.data.len() - source)
                .min(region_size.saturating_sub(offset));
            if size != 0 {
                plane
                    .stage(offset, size)
                    .copy_from_slice(&rows.data[source..source + size]);
            }
        }
    };
    layout.pieces(|piece| match piece {
        Piece::Gob { top, left, base } => {
            let end = rows.start + (top + GOB_ROWS - 1) * rows.stride + left + GOB_ROW_BYTES;
            if end <= rows.data.len() && base + GOB_BYTES <= region_size {
                let first = rows.start + top * rows.stride + left;
                let gob = plane.stage(base, GOB_BYTES);
                GobArrangement::Tegra.copy_from_rows(&rows.data[first..end], rows.stride, gob);
            } else {
                gob_segments(top, left, base, |y, x, offset| {
                    segment(plane, y, x, offset, SEGMENT_BYTES)
                });
            }
        }
        Piece::Segment { y, x, offset, len } => segment(plane, y, x, offset, len),
    });
    plane.publish(region);
    Ok(())
}

fn write_chroma(
    region: &mut WritableRegion,
    layout: &PlaneLayout,
    u: Rows<'_>,
    v: Rows<'_>,
    scratch: &mut SurfaceWriteScratch,
) -> Result<(), NvdecError> {
    let plane = &mut scratch.plane;
    plane.prepare(region)?;
    let region_size = region.size();
    // A segment takes the pairs both planes hold from its first pixel on.
    let segment = |plane: &mut StagedPlane, y: usize, x: usize, offset: usize, len: usize| {
        if let (Some(su), Some(sv)) = (u.at(y, x / 2), v.at(y, x / 2)) {
            let size = len
                .min((u.data.len() - su).min(v.data.len() - sv) * 2)
                .min(region_size.saturating_sub(offset))
                & !1;
            if size != 0 {
                let pairs = size / 2;
                interleave(
                    plane.stage(offset, size),
                    &u.data[su..su + pairs],
                    &v.data[sv..sv + pairs],
                );
            }
        }
    };
    const PAIRS: usize = GOB_ROW_BYTES / 2;
    layout.pieces(|piece| match piece {
        Piece::Gob { top, left, base } => {
            let last = |rows: Rows<'_>| {
                rows.start + (top + GOB_ROWS - 1) * rows.stride + left / 2 + PAIRS
                    <= rows.data.len()
            };
            if last(u) && last(v) && base + GOB_BYTES <= region_size {
                let mut rows = [0; GOB_BYTES];
                for (row, pairs) in rows.chunks_exact_mut(GOB_ROW_BYTES).enumerate() {
                    let su = u.start + (top + row) * u.stride + left / 2;
                    let sv = v.start + (top + row) * v.stride + left / 2;
                    interleave(pairs, &u.data[su..su + PAIRS], &v.data[sv..sv + PAIRS]);
                }
                let gob = plane.stage(base, GOB_BYTES);
                GobArrangement::Tegra.copy_from_rows(&rows, GOB_ROW_BYTES, gob);
            } else {
                gob_segments(top, left, base, |y, x, offset| {
                    segment(plane, y, x, offset, SEGMENT_BYTES)
                });
            }
        }
        Piece::Segment { y, x, offset, len } => segment(plane, y, x, offset, len),
    });
    plane.publish(region);
    Ok(())
}

fn interleave(output: &mut [u8], u: &[u8], v: &[u8]) {
    let mut pixel = 0;
    #[cfg(target_arch = "x86_64")]
    {
        while pixel + 32 <= u.len() {
            // SAFETY: SSE2 is part of the x86-64 baseline. The slices are
            // bounds-checked here: 32 bytes of each input and 64 bytes of
            // output, as `interleave_stripe` requires.
            unsafe {
                interleave_stripe(
                    &mut output[pixel * 2..pixel * 2 + 64],
                    &u[pixel..pixel + 32],
                    &v[pixel..pixel + 32],
                );
            }
            pixel += 32;
        }
    }
    for index in pixel..u.len() {
        output[index * 2] = u[index];
        output[index * 2 + 1] = v[index];
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn interleave_stripe(output: &mut [u8], u: &[u8], v: &[u8]) {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };
    // SAFETY: the caller supplies 32-byte inputs and a 64-byte output, so
    // every 16-byte access at `half * 16` and `half * 32 (+ 16)` stays inside
    // its slice; unaligned loads and stores need no alignment.
    unsafe {
        for half in 0..2 {
            let a = _mm_loadu_si128(u.as_ptr().add(half * 16).cast::<__m128i>());
            let b = _mm_loadu_si128(v.as_ptr().add(half * 16).cast::<__m128i>());
            _mm_storeu_si128(
                output.as_mut_ptr().add(half * 32).cast::<__m128i>(),
                _mm_unpacklo_epi8(a, b),
            );
            _mm_storeu_si128(
                output.as_mut_ptr().add(half * 32 + 16).cast::<__m128i>(),
                _mm_unpackhi_epi8(a, b),
            );
        }
    }
}

/// Splits interleaved UV pairs into `u` and `v`, one pair per output byte.
fn deinterleave(pairs: &[u8], u: &mut [u8], v: &mut [u8]) {
    for ((pair, u), v) in pairs.chunks_exact(2).zip(u).zip(v) {
        *u = pair[0];
        *v = pair[1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AcquiredWriter, NvdecSurface};
    use std::{cell::RefCell, rc::Rc};

    struct Memory {
        bytes: Rc<RefCell<Vec<u8>>>,
        writes: Rc<RefCell<usize>>,
        direct: bool,
    }
    struct Writer {
        memory: Rc<RefCell<Vec<u8>>>,
        writes: Rc<RefCell<usize>>,
        address: usize,
    }
    impl AcquiredWriter for Writer {
        fn direct(&self) -> bool {
            true
        }
        fn write_batch(&self, bytes: &[u8], spans: &[OutputSpan]) {
            *self.writes.borrow_mut() += 1;
            let mut memory = self.memory.borrow_mut();
            for span in spans {
                memory[self.address + span.offset..self.address + span.offset + span.size]
                    .copy_from_slice(&bytes[span.source..span.source + span.size]);
            }
        }
        fn write(&self, offset: usize, bytes: &[u8]) {
            *self.writes.borrow_mut() += 1;
            self.memory.borrow_mut()[self.address + offset..self.address + offset + bytes.len()]
                .copy_from_slice(bytes);
        }
    }
    impl DeviceMemory for Memory {
        fn read(&self, address: u64, output: &mut [u8]) {
            output.copy_from_slice(
                &self.bytes.borrow()[address as usize..address as usize + output.len()],
            );
        }
        fn write(&mut self, address: u64, bytes: &[u8]) {
            self.bytes.borrow_mut()[address as usize..address as usize + bytes.len()]
                .copy_from_slice(bytes);
        }
        fn acquire_output(&self, address: u64, size: usize) -> Result<WritableRegion, NvdecError> {
            if self.direct {
                WritableRegion::from_output(
                    address,
                    size,
                    Box::new(Writer {
                        memory: self.bytes.clone(),
                        writes: self.writes.clone(),
                        address: address as usize,
                    }),
                )
            } else {
                WritableRegion::acquire(self, address, size)
            }
        }
        fn acquire_writable(
            &self,
            address: u64,
            output: &mut [u8],
        ) -> Option<Box<dyn AcquiredWriter>> {
            self.read(address, output);
            self.direct.then(|| {
                Box::new(Writer {
                    memory: self.bytes.clone(),
                    writes: self.writes.clone(),
                    address: address as usize,
                }) as Box<dyn AcquiredWriter>
            })
        }
    }
    #[test]
    fn surface_publication_batches_planes_and_keeps_gaps() {
        for (width, height) in [(130, 18), (1920, 1080)] {
            let mut surface = NvdecSurface::vp9(width, height).unwrap();
            for (plane, bytes) in surface.planes_mut().into_iter().enumerate() {
                for (index, byte) in bytes.iter_mut().enumerate() {
                    *byte = (index + plane * 51) as u8;
                }
            }
            let memory = |direct| Memory {
                bytes: Rc::new(RefCell::new(vec![0xa7; 0x500000])),
                writes: Rc::default(),
                direct,
            };
            let mut expected = memory(false);
            let mut actual = memory(true);
            let mut scratch = SurfaceWriteScratch::default();
            write_surface_with_scratch(&mut expected, &surface, 0, 0x2000, &mut scratch).unwrap();
            let mut scratch = SurfaceWriteScratch::default();
            write_surface_with_scratch(&mut actual, &surface, 0, 0x2000, &mut scratch).unwrap();
            assert_eq!(*actual.bytes.borrow(), *expected.bytes.borrow());
            assert_eq!(*actual.writes.borrow(), 2, "one publication per plane");
            let mut scratch = SurfaceWriteScratch::default();
            write_surface_with_scratch(&mut actual, &surface, 0, 0x2000, &mut scratch).unwrap();
            let capacities = |scratch: &SurfaceWriteScratch| {
                (
                    scratch.plane.bytes.capacity(),
                    scratch.plane.spans.capacity(),
                )
            };
            let first = capacities(&scratch);
            write_surface_with_scratch(&mut actual, &surface, 0, 0x2000, &mut scratch).unwrap();
            assert_eq!(capacities(&scratch), first);
            assert_eq!(*actual.writes.borrow(), 6);
            let region = actual.acquire_output(0, 4096).unwrap();
            assert!(
                region.bytes().is_empty(),
                "direct conversion has no destination snapshot"
            );
        }
    }
}

#[cfg(test)]
mod interleave_tests {
    use super::interleave;

    #[test]
    fn chroma_stripes_and_tails_match_pair_order() {
        for count in [0, 1, 7, 31, 32, 33, 63, 64, 65] {
            let u: Vec<u8> = (0..count).map(|n| n as u8).collect();
            let v: Vec<u8> = (0..count).map(|n| 255 - n as u8).collect();
            let mut output = vec![0; count * 2];
            interleave(&mut output, &u, &v);
            assert_eq!(
                output,
                u.iter()
                    .zip(&v)
                    .flat_map(|(&u, &v)| [u, v])
                    .collect::<Vec<_>>()
            );
        }
    }
}
