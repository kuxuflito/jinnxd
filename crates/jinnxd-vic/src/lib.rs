//! The VIC (video image compositor) processing core: reads the enabled slots'
//! input surfaces, deinterlaces them, applies the color matrix and soft clamp,
//! composes them into one output surface and writes it in the output format.
//! The device registers are not here.
//!
//! Composition reproduces the recorded executes of a reference implementation
//! on x86-64, including results that may differ from the hardware: pooled
//! buffers that carry earlier executes' pixels into the output, and the vector
//! paths' quirks described in each module. They stay until a console
//! comparison shows what the hardware writes.
//!
//! An execute composed entirely from one slot, which shows none of these
//! leftovers, takes a single pass over the picture (see `single_pass`); every
//! other execute composes whole pixel surfaces.
//!
//! # Use by the device
//!
//! The VIC device (registers, Host1x method routing, device memory) owns one
//! [`Vic`] per device, because the buffer pools it keeps between executes
//! carry stale data into later outputs. On a write to the `Execute` register
//! (byte offset 0x300) it runs:
//!
//! ```ignore
//! // `bytes`: the `ConfigStruct::SIZE` bytes at `set_config_struct_offset << 8`.
//! let config = ConfigStruct::from_bytes(&bytes);
//! vic.execute(&mut memory, &config, &regs.set_surface_x_slot_x, &regs.set_output_surface)?;
//! ```
//!
//! - `set_config_struct_offset` (register 0x708) and every [`PlaneOffsets`]
//!   value are register values in 256-byte units; the core shifts the plane
//!   offsets.
//! - `set_surface_x_slot_x` (0x400, 8 slots x 8 surfaces x 3 planes of `u32`)
//!   holds per slot the current surface at index 0 and the previous and next
//!   fields at 1 and 2; `set_output_surface` is at 0x720.
//! - [`DeviceMemory`] is the device's view of guest memory; a fault ends the
//!   execute with [`VicError::Memory`]. The recorded executes assume device
//!   memory that does not fault on unmapped pages of a non-contiguous range:
//!   reads return zeros and writes to those pages are skipped.
//! - An error ends the execute and is returned to the device. Writes issued
//!   before the error stay done.
//! - Unsupported input/output formats and deinterlace modes are logged and the
//!   execute continues.

mod blender;
mod pool;
mod reader;
mod scaler;
mod single_pass;
mod surface;
mod types;
mod writer;

use blender::Rectangle;
use pool::BufferPool;
use single_pass::SinglePass;
use surface::{Pixel, Surface};
use types::OutputSurfaceConfig;
pub use types::{ConfigStruct, PlaneOffsets};

/// Device memory as the VIC sees it.
pub trait DeviceMemory {
    fn read(&self, address: u64, data: &mut [u8]) -> Result<(), MemoryFault>;
    fn write(&mut self, address: u64, data: &[u8]) -> Result<(), MemoryFault>;
}

/// A device memory access that could not be completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryFault {
    pub address: u64,
    pub size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VicError {
    Memory(MemoryFault),
    /// A buffer sized from guest registers could not be allocated.
    OutOfMemory {
        elements: usize,
    },
    /// A deinterlace access outside the plane's buffers or to a disabled
    /// field.
    Deinterlace,
    /// A soft clamp with low above high on the general blend path.
    SoftClampRange {
        low: i32,
        high: i32,
    },
}

impl std::fmt::Display for VicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Memory(fault) => {
                write!(
                    f,
                    "device memory fault at {:#x} ({:#x} bytes)",
                    fault.address, fault.size
                )
            }
            Self::OutOfMemory { elements } => write!(f, "cannot allocate {elements} elements"),
            Self::Deinterlace => f.write_str("deinterlace access outside the plane"),
            Self::SoftClampRange { low, high } => {
                write!(f, "soft clamp low {low} above high {high}")
            }
        }
    }
}

impl std::error::Error for VicError {}

impl From<MemoryFault> for VicError {
    fn from(fault: MemoryFault) -> Self {
        Self::Memory(fault)
    }
}

pub(crate) fn write_memory<M: DeviceMemory + ?Sized>(
    memory: &mut M,
    offset: u32,
    data: &[u8],
) -> Result<(), VicError> {
    Ok(memory.write(types::extend_offset(offset), data)?)
}

/// One VIC's composition state: observable pools and separate input staging.
#[derive(Debug, Default)]
pub struct Vic {
    surfaces: BufferPool<Pixel>,
    buffers: BufferPool<u8>,
    input_staging: reader::InputStaging,
    large_planes: writer::LargePlanes,
    /// The row a single pass composes.
    single_pass_row: Vec<Pixel>,
}

impl Vic {
    pub fn new() -> Self {
        Self::default()
    }

    /// Composes the enabled slots into the output surface and writes it.
    pub fn execute<M: DeviceMemory + ?Sized>(
        &mut self,
        memory: &mut M,
        config: &ConfigStruct,
        slot_surfaces: &[[PlaneOffsets; 8]; 8],
        output_surface: &PlaneOffsets,
    ) -> Result<(), VicError> {
        if let Some(pass) = SinglePass::plan(config, slot_surfaces) {
            return pass.run(
                memory,
                &mut self.buffers,
                &mut self.input_staging,
                &mut self.large_planes,
                &mut self.single_pass_row,
                output_surface,
            );
        }
        let (width, height) = output_size(&config.output_surface_config);
        let mut output = Surface::new(&mut self.surfaces, width, height)?;
        let result = self.compose(memory, config, slot_surfaces, output_surface, &mut output);
        self.surfaces.give_back(output.pixels);
        result
    }

    fn compose<M: DeviceMemory + ?Sized>(
        &mut self,
        memory: &mut M,
        config: &ConfigStruct,
        slot_surfaces: &[[PlaneOffsets; 8]; 8],
        output_surface: &PlaneOffsets,
        output: &mut Surface,
    ) -> Result<(), VicError> {
        let target = Rectangle::target(&config.output_config, output.width, output.height);
        for (slot, offsets) in config.slot_struct.iter().zip(slot_surfaces) {
            if !slot.slot_config.slot_enable() {
                continue;
            }
            let src = reader::read(
                memory,
                &mut self.surfaces,
                &mut self.buffers,
                &mut self.input_staging,
                &slot.slot_config,
                &slot.slot_surface_config,
                offsets,
            )?;
            let result = blender::blend_one(output, &src, slot, target);
            self.surfaces.give_back(src.pixels);
            result?;
        }
        writer::write(
            memory,
            &mut self.buffers,
            &mut self.large_planes,
            output,
            &config.output_surface_config,
            output_surface,
        )
    }
}

/// Width and height of the output surface.
fn output_size(config: &OutputSurfaceConfig) -> (usize, usize) {
    (
        config.out_surface_width() as usize + 1,
        config.out_surface_height() as usize + 1,
    )
}

#[cfg(test)]
mod reference;
