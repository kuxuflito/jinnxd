//! VP9 decoding as the guest's NVDEC drives it: the guest supplies the parsed
//! frame header, the probability tables and the compressed tile data; the
//! decoder returns the frame, the backward-adaptation counts and the colocated
//! motion vectors.
//!
//! A leaf crate without workspace dependencies, so it builds and tests in
//! isolation.

mod common;
mod constants;
mod decode_frame;
mod decode_mv;
pub mod decoder;
mod detokenize;
mod dsp;
mod frame_pixels;
pub mod guest;
mod idct;
mod loop_filter;
mod luts;
mod mode_info;
mod mv;
mod pred_common;
mod quant;
mod recon_intra;
mod scale;
mod segmentation;
pub mod surface;
mod tile;
mod tx;
mod types;
pub mod video;
mod worker;

pub use decoder::{DecodeError, Decoder, Reference};

#[cfg(test)]
mod test_fixture;
