//! Composition in one pass over the picture, for an execute whose output comes
//! entirely from one slot: each output row is converted from the slot's NV12
//! planes, blended in place and narrowed into the output plane while it is in
//! cache, instead of going through the full path's two pixel surfaces.
//!
//! An execute takes the single pass when it shows none of the pools'
//! leftovers: one enabled slot with NV12 input, an RGBA output whose plane
//! does not come from the byte pool, and a target rectangle at (0, 0) whose
//! clipped edges cover the whole output on the blender's aligned path. Every
//! output pixel is then the aligned blend of the converted pixel at the same
//! row and column, which is what the full path writes. The slot's planes are
//! read and returned to the byte pool as the full path does, so that pool
//! ends in the same state. The pixel pool is not used: a later execute that
//! shows stale pixels shows those of the last execute that composed into
//! pixel surfaces.

use crate::blender::{self, Rectangle};
use crate::pool::BufferPool;
use crate::reader::{self, InputStaging, Nv12Planes};
use crate::surface::Pixel;
use crate::types::{ConfigStruct, OutputSurfaceConfig, PlaneOffsets, SlotStruct};
use crate::writer::{self, ChannelOrder, ComposedRows, LargePlanes};
use crate::{DeviceMemory, VicError, output_size};

/// An execute the single pass composes.
pub(crate) struct SinglePass<'a> {
    slot: &'a SlotStruct,
    offsets: &'a [PlaneOffsets; 8],
    config: &'a OutputSurfaceConfig,
    width: usize,
    height: usize,
    order: ChannelOrder,
}

impl<'a> SinglePass<'a> {
    /// The single pass for `config`, if the execute shows no pool leftovers.
    pub(crate) fn plan(
        config: &'a ConfigStruct,
        slot_surfaces: &'a [[PlaneOffsets; 8]; 8],
    ) -> Option<Self> {
        let mut enabled = config
            .slot_struct
            .iter()
            .zip(slot_surfaces)
            .filter(|(slot, _)| slot.slot_config.slot_enable());
        let (slot, offsets) = enabled.next()?;
        if enabled.next().is_some() || !reader::is_nv12(&slot.slot_surface_config) {
            return None;
        }
        let surface_config = &config.output_surface_config;
        let order = writer::rgba_order(surface_config)?;
        let (width, height) = output_size(surface_config);
        if writer::rgba_rents_from_pool(surface_config, width, height) {
            return None;
        }
        let (src_width, src_height) =
            reader::converted_size(&slot.slot_config, &slot.slot_surface_config);
        let target = Rectangle::target(&config.output_config, width, height);
        let (x1, x2, y1, y2) = blender::clip(target, src_width, src_height);
        let covers = x1 == 0 && y1 == 0 && x2 == width as i32 && y2 == height as i32;
        (covers && blender::is_aligned(x1, x2)).then_some(Self {
            slot,
            offsets,
            config: surface_config,
            width,
            height,
            order,
        })
    }

    /// Reads the slot's planes and writes the composed output plane.
    pub(crate) fn run<M: DeviceMemory + ?Sized>(
        self,
        memory: &mut M,
        buffers: &mut BufferPool<u8>,
        staging: &mut InputStaging,
        large: &mut LargePlanes,
        row: &mut Vec<Pixel>,
        output: &PlaneOffsets,
    ) -> Result<(), VicError> {
        let slot = self.slot;
        let planes = reader::read_nv12(
            memory,
            buffers,
            staging,
            &slot.slot_config,
            &slot.slot_surface_config,
            self.offsets,
        )?;
        row.resize(planes.width, Pixel::default());
        let rows = Rows {
            planes: &planes,
            slot,
            row,
            width: self.width,
            height: self.height,
        };
        // The writer rents nothing from the byte pool, so returning the planes
        // after it leaves the pool as the full path does.
        let result = writer::write_rgba(
            memory,
            buffers,
            large,
            rows,
            self.config,
            output.luma,
            self.order,
        );
        planes.give_back(buffers);
        result
    }
}

/// Output rows composed one at a time in `row`, which holds a converted row
/// of the slot.
struct Rows<'a> {
    planes: &'a Nv12Planes,
    slot: &'a SlotStruct,
    row: &'a mut [Pixel],
    width: usize,
    height: usize,
}

impl ComposedRows for Rows<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn height(&self) -> usize {
        self.height
    }

    fn row(&mut self, y: usize) -> &[Pixel] {
        self.planes.convert_row(y, self.row);
        let composed = &mut self.row[..self.width];
        blender::blend_aligned_row(self.slot, composed);
        composed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vic;
    use crate::reference::Flat;
    use crate::surface::Surface;

    /// An output with tail columns and a partial last GOB row, large enough
    /// for the RGBA plane to exceed the byte pool's limit.
    const WIDTH: u64 = 1028;
    const HEIGHT: u64 = 1030;
    /// A slot wider and taller than the output.
    const SLOT_WIDTH: u64 = 1040;
    const SLOT_HEIGHT: u64 = 1036;
    const LUMA: u64 = 1 << 16;
    const CHROMA: u64 = 2 << 20;
    const OUTPUT: u64 = 4 << 20;

    fn set(bytes: &mut [u8], at: usize, word: u64) {
        bytes[at..at + 8].copy_from_slice(&word.to_le_bytes());
    }

    /// A block-linear NV12 slot covering an `A8R8G8B8` output, block-linear
    /// with 16 GOBs per block or linear, with a matrix drawn from `seed`.
    fn covered(block_linear: bool, seed: u64) -> ConfigStruct {
        let mut bytes = [0; ConfigStruct::SIZE];
        // Output: target rectangle right and bottom edges; format, block
        // kind and height, surface size.
        set(&mut bytes, 24, (WIDTH - 1) << 16 | (HEIGHT - 1) << 48);
        let block = if block_linear { 1 << 11 | 4 << 15 } else { 0 };
        set(
            &mut bytes,
            32,
            32 | block | (WIDTH - 1) << 32 | (HEIGHT - 1) << 46,
        );
        let slot = ConfigStruct::SLOTS;
        // Enabled, progressive; soft clamp 0 to 1023.
        set(&mut bytes, slot, 1);
        set(&mut bytes, slot + 16, 1023 << 10);
        // NV12 with 4 GOBs per block; luma and chroma sizes.
        set(&mut bytes, slot + 64, 68 | 1 << 11 | 2 << 15);
        set(
            &mut bytes,
            slot + 72,
            (SLOT_WIDTH - 1)
                | (SLOT_HEIGHT - 1) << 14
                | (SLOT_WIDTH / 2 - 1) << 32
                | (SLOT_HEIGHT / 2 - 1) << 46,
        );
        let mut state = seed;
        for word in 0..4 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            set(&mut bytes, slot + 96 + 8 * word, state);
        }
        // Matrix enable.
        bytes[slot + 111] |= 0x80;
        ConfigStruct::from_bytes(&bytes)
    }

    /// The single pass writes what composing whole pixel surfaces writes, for
    /// block-linear and linear outputs.
    #[test]
    fn single_pass_writes_what_the_full_path_writes() {
        let mut slots = [[PlaneOffsets::default(); 8]; 8];
        slots[0][0] = PlaneOffsets {
            luma: (LUMA >> 8) as u32,
            chroma_u: (CHROMA >> 8) as u32,
            chroma_v: 0,
        };
        let output = PlaneOffsets {
            luma: (OUTPUT >> 8) as u32,
            ..PlaneOffsets::default()
        };
        for (block_linear, seed) in [(true, 3), (false, 5)] {
            let config = covered(block_linear, seed);
            assert!(SinglePass::plan(&config, &slots).is_some());
            let memory_size = 10 << 20;
            let mut single = Flat::seeded(memory_size, seed);
            Vic::new()
                .execute(&mut single, &config, &slots, &output)
                .unwrap();
            let mut full = Flat::seeded(memory_size, seed);
            let mut vic = Vic::new();
            let mut surface =
                Surface::new(&mut vic.surfaces, WIDTH as usize, HEIGHT as usize).unwrap();
            vic.compose(&mut full, &config, &slots, &output, &mut surface)
                .unwrap();
            assert_eq!(single.writes.len(), 1);
            assert!(single.writes == full.writes);
        }
    }
}
