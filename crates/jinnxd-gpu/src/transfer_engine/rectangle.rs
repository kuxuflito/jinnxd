//! Pixel copies between the staged spans of a DMA rectangle copy.
//!
//! Each span holds the bytes from the lowest to one past the highest corner
//! byte of its surface's rectangle, and knows where its lowest- and
//! highest-starting pixels lie (`CopySurface::range`). Every pixel accesses
//! the same number of bytes from its start, so the copy checks those two
//! pixels once, before any byte moves, and then addresses pixels without
//! per-pixel checks or results.
//!
//! Pixels are copied in row order and left to right. Block-linear pixels of
//! twelve bytes sit four bytes apart and overlap, so a later pixel overwrites
//! part of an earlier one.

use super::{ComponentRemap, CopySurface, DmaCopy, PixelAddressing, SurfaceSpan, TransferError};

/// One surface of a rectangle copy, addressed within its staged span.
pub(super) struct StagedSurface {
    addressing: PixelAddressing,
    span: SurfaceSpan,
    x: u32,
    y: u32,
}

impl StagedSurface {
    pub(super) fn new(
        surface: &CopySurface,
        addressing: PixelAddressing,
        span: SurfaceSpan,
    ) -> Self {
        Self {
            addressing,
            span,
            x: surface.x,
            y: surface.y,
        }
    }
    /// Checks that every pixel starts inside the span and that `bytes` from
    /// each pixel's start stay inside it. A pixel that accesses no bytes may
    /// start past the end.
    fn check_access(&self, bytes: u32) -> Result<(), TransferError> {
        let end = self.span.highest_pixel + i64::from(bytes);
        if self.span.lowest_pixel < 0 || (bytes > 0 && end > self.span.size as i64) {
            return Err(TransferError::InvalidGeometry);
        }
        Ok(())
    }
    /// The span offset of row `y` of the rectangle, before its column term.
    fn row(&self, y: u32) -> i64 {
        self.addressing.row_offset(self.y + y) - self.span.start
    }
    /// The span index of pixel `x` in a row from [`row`](Self::row).
    fn pixel(&self, row: i64, x: u32) -> usize {
        (row + self.addressing.column_offset(self.x + x)) as usize
    }
    /// Pixels from `x` that lie back to back in memory, for pixels that sit
    /// `bytes_per_pixel` apart.
    #[inline]
    fn contiguous_pixels(&self, x: u32, bytes_per_pixel: u64) -> u64 {
        self.addressing.contiguous_bytes(self.x + x) / bytes_per_pixel
    }
}

/// Copies the rectangle from `input` into `output`, both staged spans of
/// `copy`, with or without component remapping.
pub(super) fn copy(
    copy: &DmaCopy,
    input: &[u8],
    output: &mut [u8],
    source: &StagedSurface,
    destination: &StagedSurface,
) -> Result<(), TransferError> {
    let rectangle = Rectangle {
        input,
        source,
        destination,
        width: copy.width,
        height: copy.height,
    };
    match copy.remap.as_ref().filter(|remap| !remap.identity()) {
        None => copy_identity(copy, rectangle, output),
        Some(remap) => copy_remapped(remap, rectangle, output),
    }
}

/// The read side of a copy and its size in pixels.
#[derive(Clone, Copy)]
struct Rectangle<'a> {
    input: &'a [u8],
    source: &'a StagedSurface,
    destination: &'a StagedSurface,
    width: u32,
    height: u32,
}

type PixelCopy = fn(Rectangle<'_>, &mut [u8]);

/// The longest run of bytes block-linear pixels keep back to back.
const SEGMENT: usize = jinnxd_texture::GOB_SEGMENT as usize;

/// Copies whole source pixels.
fn copy_identity(
    copy: &DmaCopy,
    rectangle: Rectangle<'_>,
    output: &mut [u8],
) -> Result<(), TransferError> {
    let bytes_per_pixel = copy.source.bytes_per_pixel;
    // The pixel size is a constant in each copier, so that the run lengths
    // computed for every GOB segment divide by a constant.
    let (copy_runs, copy_pixels): (PixelCopy, PixelCopy) = match bytes_per_pixel {
        1 => (copy_runs::<1>, copy_pixels::<1>),
        2 => (copy_runs::<2>, copy_pixels::<2>),
        4 => (copy_runs::<4>, copy_pixels::<4>),
        8 => (copy_runs::<8>, copy_pixels::<8>),
        12 => (copy_runs::<12>, copy_pixels::<12>),
        16 => (copy_runs::<16>, copy_pixels::<16>),
        _ => return Err(TransferError::Unsupported("DMA identity pixel size")),
    };
    // A whole source pixel is written into each destination pixel.
    rectangle.source.check_access(bytes_per_pixel)?;
    rectangle.destination.check_access(bytes_per_pixel)?;
    // Pixels sit `bytes_per_pixel` apart in pitch layouts and, for powers of
    // two, in block-linear ones.
    let packed = |surface: &CopySurface| {
        surface.bytes_per_pixel == bytes_per_pixel
            && (surface.linear || bytes_per_pixel.is_power_of_two())
    };
    if packed(&copy.source) && packed(&copy.destination) {
        copy_runs(rectangle, output);
    } else {
        copy_pixels(rectangle, output);
    }
    Ok(())
}

/// Copies runs of pixels that are contiguous on both sides with one slice
/// copy each: whole rows between pitch layouts, GOB segments otherwise.
fn copy_runs<const BYTES: usize>(rectangle: Rectangle<'_>, output: &mut [u8]) {
    let Rectangle {
        input,
        source,
        destination,
        width,
        height,
    } = rectangle;
    for y in 0..height {
        let source_row = source.row(y);
        let destination_row = destination.row(y);
        let mut x = 0;
        while x < width {
            let count = u64::from(width - x)
                .min(source.contiguous_pixels(x, BYTES as u64))
                .min(destination.contiguous_pixels(x, BYTES as u64)) as u32;
            let length = count as usize * BYTES;
            let from = source.pixel(source_row, x);
            let to = destination.pixel(destination_row, x);
            if length == SEGMENT {
                // A whole segment moves as one fixed-size copy.
                output[to..to + SEGMENT].copy_from_slice(&input[from..from + SEGMENT]);
            } else {
                output[to..to + length].copy_from_slice(&input[from..from + length]);
            }
            x += count;
        }
    }
}

fn copy_pixels<const BYTES: usize>(rectangle: Rectangle<'_>, output: &mut [u8]) {
    let Rectangle {
        input,
        source,
        destination,
        width,
        height,
    } = rectangle;
    for y in 0..height {
        let source_row = source.row(y);
        let destination_row = destination.row(y);
        for x in 0..width {
            let from = source.pixel(source_row, x);
            let to = destination.pixel(destination_row, x);
            output[to..to + BYTES].copy_from_slice(&input[from..from + BYTES]);
        }
    }
}

/// Where a destination component's bytes come from.
#[derive(Clone, Copy)]
enum Component {
    /// A source component, at this byte offset in the source pixel.
    Source(usize),
    /// A remap constant in little-endian order; the copy uses its low bytes.
    Constant([u8; 4]),
    /// The destination component keeps its bytes.
    Keep,
}

/// Mapping values 0 to 3 select a source component, 4 and 5 the two
/// constants, and 6 and 7 leave the destination component unchanged.
fn copy_remapped(
    remap: &ComponentRemap,
    rectangle: Rectangle<'_>,
    output: &mut [u8],
) -> Result<(), TransferError> {
    let size = remap.component_size;
    let mut components = [Component::Keep; 4];
    // Bytes each pixel reads from its source pixel and writes to its
    // destination pixel, counted to the end of the last component accessed.
    let (mut source_bytes, mut destination_bytes) = (0, 0);
    for (index, (component, &mapping)) in components
        .iter_mut()
        .zip(&remap.mapping[..remap.destination_components as usize])
        .enumerate()
    {
        *component = match mapping {
            0..4 => {
                source_bytes = source_bytes.max((mapping + 1) * size);
                Component::Source((mapping * size) as usize)
            }
            4 | 5 => Component::Constant(remap.constants[mapping as usize - 4].to_le_bytes()),
            _ => continue,
        };
        destination_bytes = (index as u32 + 1) * size;
    }
    rectangle.source.check_access(source_bytes)?;
    rectangle.destination.check_access(destination_bytes)?;
    let components = &components[..remap.destination_components as usize];
    match size {
        1 => remap_pixels::<1>(rectangle, output, components),
        2 => remap_pixels::<2>(rectangle, output, components),
        3 => remap_pixels::<3>(rectangle, output, components),
        _ => remap_pixels::<4>(rectangle, output, components),
    }
    Ok(())
}

fn remap_pixels<const SIZE: usize>(
    rectangle: Rectangle<'_>,
    output: &mut [u8],
    components: &[Component],
) {
    let Rectangle {
        input,
        source,
        destination,
        width,
        height,
    } = rectangle;
    for y in 0..height {
        let source_row = source.row(y);
        let destination_row = destination.row(y);
        for x in 0..width {
            let from = source.pixel(source_row, x);
            let to = destination.pixel(destination_row, x);
            for (index, component) in components.iter().enumerate() {
                let at = to + index * SIZE;
                let bytes = match *component {
                    Component::Source(offset) => &input[from + offset..from + offset + SIZE],
                    Component::Constant(ref constant) => &constant[..SIZE],
                    Component::Keep => continue,
                };
                output[at..at + SIZE].copy_from_slice(bytes);
            }
        }
    }
}
