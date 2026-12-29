//! Checked pitch-linear and block-linear texture memory transfers and software
//! conversions for formats the host cannot sample, including ETC2 decoding,
//! packed component expansion and optional BC7 recompression.
//!
//! Descriptor dimensions are texels; address coordinates are opaque compression
//! blocks. Block-linear storage names its GOB arrangement, which differs
//! between the Switch and the Switch 2. Guest memory is layer-major, host
//! memory is mip-major with 4-byte rows.
//! No guest memory access or GPU synchronization occurs here.
#![forbid(unsafe_code)]
mod astc;
mod bc7_encode;
mod bcn;
mod convert;
mod divide;
mod error;
mod etc2;
mod extent;
mod gob;
mod layout;
mod packed;
mod region;
mod size;
mod subresource;
mod surface;
pub use astc::AstcFormat;
pub use bc7_encode::encode_bc7;
pub use bcn::BcFormat;
pub use divide::{DIVIDE_BYTES, PIECE_BYTES, divide};
pub use error::LayoutError;
pub use etc2::Etc2Format;
pub use extent::TextureExtent;
pub use gob::{GOB_BYTES, GOB_ROW_BYTES, GOB_ROWS, GobArrangement, SEGMENT_BYTES};
pub use layout::{MemoryLayout, MipLayout, TextureDescriptor, TextureLayout};
pub use packed::PackedConversion;
pub use region::{BlockSurface, TexelRegion};
pub use size::{MAX_BLOCK_HEIGHT_LOG2, block_height_log2, mip_gob_blocks};
pub use surface::{GOB_SEGMENT, SurfaceLayout};
