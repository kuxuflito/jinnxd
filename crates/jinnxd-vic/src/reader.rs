//! Input surfaces. One format is read, NV12 (`Y8___V8U8_N420`); any other
//! format yields a surface of the luma size that keeps the pool's stale
//! pixels.

use crate::pool::{BufferPool, Rented};
use crate::surface::{Pixel, PlaneLayout, Surface, pitch, upsample};
use crate::types::{DeinterlaceMode, PixelFormat, PlaneOffsets, SlotConfig, SlotSurfaceConfig};
use crate::{DeviceMemory, VicError, scaler};

/// Input storage is independent of the observable byte pool. Oversized reads
/// use a temporary instance so neither success nor a fault retains them.
#[derive(Debug, Default)]
pub(crate) struct InputStaging {
    data: Vec<u8>,
}

const MAX_STAGING_BYTES: usize = 2048 * 2048;

impl InputStaging {
    fn read<M: DeviceMemory + ?Sized>(
        &mut self,
        memory: &M,
        offset: u32,
        size: usize,
    ) -> Result<&[u8], VicError> {
        if size > self.data.capacity() {
            self.data
                .try_reserve_exact(size - self.data.len())
                .map_err(|_| VicError::OutOfMemory { elements: size })?;
        }
        self.data.resize(size, 0);
        // DeviceMemory may leave holes untouched; fresh input vectors were zeroed.
        self.data.fill(0);
        memory.read(crate::types::extend_offset(offset), &mut self.data)?;
        Ok(&self.data)
    }
}

/// What reading a slot's planes needs besides the plane itself.
struct Slot<'a, M: ?Sized> {
    memory: &'a M,
    config: &'a SlotConfig,
    offsets: &'a [PlaneOffsets; 8],
    gob_blocks_in_y: Option<usize>,
}

pub(crate) fn read<M: DeviceMemory + ?Sized>(
    memory: &M,
    surfaces: &mut BufferPool<Pixel>,
    buffers: &mut BufferPool<u8>,
    staging: &mut InputStaging,
    config: &SlotConfig,
    surface_config: &SlotSurfaceConfig,
    offsets: &[PlaneOffsets; 8],
) -> Result<Surface, VicError> {
    if !is_nv12(surface_config) {
        match PixelFormat::from_raw(surface_config.slot_pixel_format()) {
            Some(format) => {
                log::error!(target: "Vic", "Read: Unsupported pixel format \"{:?}\".", format)
            }
            None => {
                log::error!(target: "Vic", "Read: Unsupported pixel format \"{}\".", surface_config.slot_pixel_format())
            }
        }
        return Surface::new(
            surfaces,
            surface_config.slot_luma_width() as usize + 1,
            surface_config.slot_luma_height() as usize + 1,
        );
    }
    let planes = read_nv12(memory, buffers, staging, config, surface_config, offsets)?;
    let mut output = Surface::new(surfaces, planes.width, planes.height)?;
    for (y, row) in output
        .pixels
        .data
        .chunks_exact_mut(planes.width)
        .take(planes.height)
        .enumerate()
    {
        planes.convert_row(y, row);
    }
    planes.give_back(buffers);
    Ok(output)
}

/// Whether a slot's input format is NV12, the one format [`read`] converts.
pub(crate) fn is_nv12(surface_config: &SlotSurfaceConfig) -> bool {
    PixelFormat::from_raw(surface_config.slot_pixel_format()) == Some(PixelFormat::Y8___V8U8_N420)
}

/// Width and height of the pixels a slot's planes convert to: field inputs
/// fill every other line of a frame twice their height.
pub(crate) fn converted_size(
    config: &SlotConfig,
    surface_config: &SlotSurfaceConfig,
) -> (usize, usize) {
    let luma_height = surface_config.slot_luma_height() as usize + 1;
    (
        surface_config.slot_luma_width() as usize + 1,
        luma_height << usize::from(config.frame_format().is_field()),
    )
}

/// An NV12 slot's planes in linear rows, rented from the byte pool.
pub(crate) struct Nv12Planes {
    luma: Rented<u8>,
    chroma: Rented<u8>,
    pub(crate) width: usize,
    pub(crate) height: usize,
    chroma_width: usize,
    native: bool,
}

/// Reads an NV12 slot's luma and chroma planes at full height.
pub(crate) fn read_nv12<M: DeviceMemory + ?Sized>(
    memory: &M,
    buffers: &mut BufferPool<u8>,
    staging: &mut InputStaging,
    config: &SlotConfig,
    surface_config: &SlotSurfaceConfig,
    offsets: &[PlaneOffsets; 8],
) -> Result<Nv12Planes, VicError> {
    let slot = Slot {
        memory,
        config,
        offsets,
        gob_blocks_in_y: (surface_config.slot_blk_kind() != 0)
            .then(|| 1 << surface_config.slot_blk_height()),
    };
    let luma_width = surface_config.slot_luma_width() as usize + 1;
    let luma_height = surface_config.slot_luma_height() as usize + 1;
    let chroma_width = surface_config.slot_chroma_width() as usize + 1;
    let chroma_height = surface_config.slot_chroma_height() as usize + 1;
    let luma = read_plane(&slot, buffers, staging, 0, luma_width, luma_height, 1)?;
    let chroma = read_plane(&slot, buffers, staging, 1, chroma_width, chroma_height, 2)?;
    let (width, height) = converted_size(config, surface_config);
    Ok(Nv12Planes {
        luma,
        chroma,
        width,
        height,
        chroma_width,
        native: native_conversion(),
    })
}

/// Whether the host has the vector NV12 conversion's instructions.
fn native_conversion() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("sse4.1") && std::is_x86_feature_detected!("ssse3")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl Nv12Planes {
    /// Converts row `y` to 10-bit RGBA (luma in R, chroma in G and B) in
    /// `output`, `width` pixels, as the recorded executes convert it: whole
    /// 16-pixel groups get an alpha channel of 0x3FC, the remaining pixels
    /// 0x3FF and chroma pairs shifted by one pixel (pixel `k` of the
    /// remainder takes the pair at `2 * ((k + 1) / 2)`). Reads past the
    /// chroma plane see the rest of its buffer, then zero.
    pub(crate) fn convert_row(&self, y: usize, output: &mut [Pixel]) {
        let width = self.width;
        let luma = self
            .luma
            .data
            .get(y * pitch(width, 1)..)
            .unwrap_or_default();
        let chroma = self
            .chroma
            .data
            .get((y >> 1) * pitch(self.chroma_width, 2)..)
            .unwrap_or_default();
        let byte = |buffer: &[u8], index: usize| buffer.get(index).copied().unwrap_or(0);
        let vector_end = width & !0xf;
        let mut native_end = 0;
        if self.native {
            native_end = vector_end.min(luma.len()).min(chroma.len()) & !0xf;
            #[cfg(target_arch = "x86_64")]
            if native_end != 0 {
                // SAFETY: `native` is set only after runtime SSE4.1 and SSSE3
                // detection, and the three slices hold whole 16-pixel groups,
                // which bound the kernel's unaligned loads and stores.
                unsafe {
                    nv12_sse41(
                        &luma[..native_end],
                        &chroma[..native_end],
                        &mut output[..native_end],
                    );
                }
            }
        }
        for (x, pixel) in output.iter_mut().enumerate().take(width).skip(native_end) {
            let (uv, a) = if x < vector_end {
                (x & !1, 0x3fc)
            } else {
                (vector_end + 2 * (x - vector_end).div_ceil(2), 0x3ff)
            };
            *pixel = Pixel {
                r: upsample(byte(luma, x)),
                g: upsample(byte(chroma, uv)),
                b: upsample(byte(chroma, uv + 1)),
                a,
            };
        }
    }

    pub(crate) fn give_back(self, buffers: &mut BufferPool<u8>) {
        buffers.give_back(self.luma);
        buffers.give_back(self.chroma);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn nv12_sse41(luma: &[u8], chroma: &[u8], output: &mut [Pixel]) {
    use std::arch::x86_64::*;
    // Each 16-byte load contains 16 luma samples or eight interleaved UV pairs.
    // Duplicate UV words before interleaving and rearrange to RGBA byte order.
    let shuffle = _mm_setr_epi8(0, 2, 3, 1, 4, 6, 7, 5, 8, 10, 11, 9, 12, 14, 15, 13);
    let alpha = _mm_set1_epi32(0xff000000u32 as i32);
    for x in (0..output.len()).step_by(16) {
        // SAFETY: the caller passes whole 16-byte luma and chroma groups and
        // whole 16-Pixel output groups, so each access at `x` stays in bounds.
        unsafe {
            let y = _mm_loadu_si128(luma.as_ptr().add(x).cast());
            let uv = _mm_loadu_si128(chroma.as_ptr().add(x).cast());
            let y0 = _mm_cvtepu8_epi16(y);
            let y1 = _mm_cvtepu8_epi16(_mm_srli_si128::<8>(y));
            let uv0 = _mm_unpacklo_epi16(uv, uv);
            let uv1 = _mm_unpackhi_epi16(uv, uv);
            let groups = [
                _mm_unpacklo_epi16(y0, uv0),
                _mm_unpackhi_epi16(y0, uv0),
                _mm_unpacklo_epi16(y1, uv1),
                _mm_unpackhi_epi16(y1, uv1),
            ];
            for (i, group) in groups.into_iter().enumerate() {
                let rgba = _mm_or_si128(_mm_shuffle_epi8(group, shuffle), alpha);
                let low = _mm_slli_epi16::<2>(_mm_cvtepu8_epi16(rgba));
                let high = _mm_slli_epi16::<2>(_mm_cvtepu8_epi16(_mm_srli_si128::<8>(rgba)));
                // repr(C) Pixel is four consecutive u16 channels, eight bytes.
                _mm_storeu_si128(output.as_mut_ptr().add(x + i * 4).cast(), low);
                _mm_storeu_si128(output.as_mut_ptr().add(x + i * 4 + 2).cast(), high);
            }
        }
    }
}

/// One plane at full height, deinterlaced for field and interlaced formats
/// (`ReadBuffer`).
fn read_plane<M: DeviceMemory + ?Sized>(
    slot: &Slot<'_, M>,
    buffers: &mut BufferPool<u8>,
    staging: &mut InputStaging,
    plane: usize,
    width: usize,
    height: usize,
    bytes_per_pixel: usize,
) -> Result<Rented<u8>, VicError> {
    let layout = PlaneLayout {
        width,
        height,
        bytes_per_pixel,
        gob_blocks_in_y: slot.gob_blocks_in_y,
    };
    let frame_format = slot.config.frame_format();
    let is_luma = plane == 0;
    let is_field = frame_format.is_field();
    let is_top_field = frame_format.is_top_field(is_luma);
    let stride = layout.pitch();
    let (start, dst_stride) = match (is_field, is_top_field) {
        (false, _) => (0, stride),
        (true, true) => (0, stride * 2),
        (true, false) => (stride, stride * 2),
    };
    let current = slot.offsets[0].plane(plane);
    let mut buffer = read_buffer(
        slot.memory,
        buffers,
        staging,
        &layout,
        current,
        start,
        dst_stride,
    )?;
    if !is_field && !frame_format.is_interlaced() {
        return Ok(buffer);
    }

    let mut field = |enabled: bool, offsets: &PlaneOffsets| {
        enabled
            .then(|| {
                read_buffer(
                    slot.memory,
                    buffers,
                    staging,
                    &layout,
                    offsets.plane(plane),
                    0,
                    stride,
                )
            })
            .transpose()
    };
    let prev = field(slot.config.prev_field_enable(), &slot.offsets[1])?;
    let next = field(slot.config.next_field_enable(), &slot.offsets[2])?;
    let row = width * bytes_per_pixel;
    match DeinterlaceMode::from_raw(slot.config.deinterlace_mode()) {
        Some(DeinterlaceMode::Weave) => {
            scaler::weave(&mut buffer, prev.as_ref(), row, stride, is_top_field)?
        }
        Some(DeinterlaceMode::BobField) => scaler::bob(&mut buffer, row, stride, is_top_field)?,
        Some(DeinterlaceMode::Bob) => {
            let config = slot.config;
            let is_current_top = if is_luma {
                config.is_even()
            } else {
                config.chroma_even()
            };
            let top = is_current_top ^ frame_format.is_interlaced_bottom_first();
            scaler::bob(&mut buffer, row, stride, top)?
        }
        Some(DeinterlaceMode::NewBob | DeinterlaceMode::Disi1) => scaler::motion_adaptive(
            &mut buffer,
            prev.as_ref(),
            next.as_ref(),
            row,
            stride,
            is_top_field,
        )?,
        Some(DeinterlaceMode::WeaveLumaBobFieldChroma) if is_luma => {
            scaler::weave(&mut buffer, prev.as_ref(), row, stride, is_top_field)?
        }
        Some(DeinterlaceMode::WeaveLumaBobFieldChroma) => {
            scaler::bob(&mut buffer, row, stride, is_top_field)?
        }
        None => {
            log::error!(target: "Vic", "ReadBuffer: Unsupported deinterlace mode \"{}\".", slot.config.deinterlace_mode())
        }
    }
    for field in [prev, next].into_iter().flatten() {
        buffers.give_back(field);
    }
    Ok(buffer)
}

/// Reads a plane into rows `dst_stride` apart from `start` of a rented buffer
/// (`ReadBufferLinear`, `ReadBufferBlockLinear`). Lines the plane does not
/// cover keep the buffer's stale bytes.
fn read_buffer<M: DeviceMemory + ?Sized>(
    memory: &M,
    buffers: &mut BufferPool<u8>,
    staging: &mut InputStaging,
    layout: &PlaneLayout,
    offset: u32,
    start: usize,
    dst_stride: usize,
) -> Result<Rented<u8>, VicError> {
    let size = layout.size();
    let mut oversized = InputStaging::default();
    let staging = if size > MAX_STAGING_BYTES {
        &mut oversized
    } else {
        staging
    };
    // A fault must occur before renting conversion storage from the byte pool.
    let src = staging.read(memory, offset, size)?;
    let mut dst = buffers.rent(dst_stride * layout.height)?;
    layout.copy_to_linear(src, &mut dst.data[..dst.len], start, dst_stride);
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryFault;
    use std::cell::Cell;

    struct SparseMemory {
        fail: Cell<bool>,
    }

    impl DeviceMemory for SparseMemory {
        fn read(&self, address: u64, data: &mut [u8]) -> Result<(), MemoryFault> {
            // A partial access deliberately leaves the rest of the span alone.
            data[0] = if address == 0 { 23 } else { 41 };
            if self.fail.get() {
                Err(MemoryFault {
                    address,
                    size: data.len() as u64,
                })
            } else {
                Ok(())
            }
        }

        fn write(&mut self, _: u64, _: &[u8]) -> Result<(), MemoryFault> {
            unreachable!()
        }
    }

    #[test]
    fn faults_precede_pool_rental_and_reused_staging_is_zeroed() {
        let memory = SparseMemory {
            fail: Cell::new(true),
        };
        let mut buffers = BufferPool::default();
        let mut seed = buffers.rent(16).unwrap();
        seed.data.fill(0x77);
        buffers.give_back(seed);
        let mut staging = InputStaging::default();
        let layout = PlaneLayout {
            width: 16,
            height: 1,
            bytes_per_pixel: 1,
            gob_blocks_in_y: None,
        };
        assert!(matches!(
            read_buffer(&memory, &mut buffers, &mut staging, &layout, 0, 0, 256),
            Err(VicError::Memory(_))
        ));
        let seed = buffers.rent(16).unwrap();
        assert_eq!(
            seed.data, [0x77; 16],
            "faulting read must leave the old pool slot free"
        );
        buffers.give_back(seed);
        staging.data.fill(0x99);
        memory.fail.set(false);
        let output = read_buffer(&memory, &mut buffers, &mut staging, &layout, 0, 0, 256).unwrap();
        assert_eq!(output.data[0], 23);
        assert!(output.data[1..256].iter().all(|&byte| byte == 0));
        buffers.give_back(output);
    }

    #[test]
    fn oversized_reads_bound_staging_after_success_and_fault() {
        let memory = SparseMemory {
            fail: Cell::new(false),
        };
        let mut buffers = BufferPool::default();
        let mut staging = InputStaging::default();
        staging.read(&memory, 0, 256).unwrap();
        let pointer = staging.data.as_ptr();
        let capacity = staging.data.capacity();
        let layout = PlaneLayout {
            width: 1,
            height: MAX_STAGING_BYTES / 256 + 1,
            bytes_per_pixel: 1,
            gob_blocks_in_y: None,
        };
        let output = read_buffer(&memory, &mut buffers, &mut staging, &layout, 0, 0, 256).unwrap();
        assert_eq!(output.len, MAX_STAGING_BYTES + 256);
        buffers.give_back(output);
        memory.fail.set(true);
        assert!(matches!(
            read_buffer(&memory, &mut buffers, &mut staging, &layout, 0, 0, 256),
            Err(VicError::Memory(_))
        ));
        assert_eq!(staging.data.as_ptr(), pointer);
        assert_eq!(staging.data.capacity(), capacity);
        assert!(capacity <= MAX_STAGING_BYTES);
    }

    #[test]
    fn short_backing_keeps_scalar_group_and_tail_semantics() {
        let mut buffers = BufferPool::default();
        let mut luma = buffers.rent(19).unwrap();
        let mut chroma = buffers.rent(17).unwrap();
        for (i, value) in luma.data.iter_mut().enumerate() {
            *value = (i * 13) as u8;
        }
        for (i, value) in chroma.data.iter_mut().enumerate() {
            *value = (i * 17 + 7) as u8;
        }
        let planes = Nv12Planes {
            luma,
            chroma,
            width: 35,
            height: 1,
            chroma_width: 1,
            native: native_conversion(),
        };
        let mut output = [Pixel::default(); 35];
        planes.convert_row(0, &mut output);
        for (x, pixel) in output.into_iter().enumerate() {
            let uv = if x < 32 {
                x & !1
            } else {
                32 + 2 * (x - 32).div_ceil(2)
            };
            assert_eq!(
                pixel,
                Pixel {
                    r: upsample(planes.luma.data.get(x).copied().unwrap_or(0)),
                    g: upsample(planes.chroma.data.get(uv).copied().unwrap_or(0)),
                    b: upsample(planes.chroma.data.get(uv + 1).copied().unwrap_or(0)),
                    a: if x < 32 { 0x3fc } else { 0x3ff },
                }
            );
        }
    }
}
