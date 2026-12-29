//! The entry registry for clears, copies, copy pitches and downsampling.
mod buffer_image;
mod buffers;
mod clears;
mod downsample;
mod images;
mod region;
mod texture_copy;
mod uniforms;

use crate::{
    entries::Entry,
    record::{Charge, Dispatch, Length, NO_EFFECT, Recorded, Run},
    texture,
};
pub(crate) use buffer_image::CopyStrides;
use buffer_image::{
    Stride, copy_buffer_to_texture, copy_stride, copy_texture_to_buffer, record_copy_stride,
    set_copy_stride,
};
use buffers::{clear_buffer, copy_buffer};
use clears::{clear_color, clear_depth_stencil, clear_texture};
use downsample::{downsample, downsample_texture_view};
use region::REGION_SIZE;
use texture_copy::copy_texture;
use uniforms::{COMMAND_BYTES, record_update_uniform, update_uniform};

const VIEW: Length = Length::Fixed(texture::VIEW_SIZE as u32);
/// `NVNcopyRegion`: six 32-bit values.
const REGION: Length = Length::Fixed(REGION_SIZE as u32);
/// Four 32-bit components, whose bits the target format interprets as floats or integers.
const COLOR: Length = Length::Fixed(16);
const TEXTURE_CLEAR_DATA: &[(usize, Length)] =
    &[(1, Length::Texture), (2, VIEW), (3, REGION), (4, COLOR)];

const DOWNSAMPLE: Recorded = Recorded::with(
    &[(1, Length::Texture), (2, Length::Texture)],
    Run::Execute(downsample),
)
.taking(0, 0);
const DOWNSAMPLE_VIEW: Recorded = Recorded::with(
    &[
        (1, Length::Texture),
        (2, VIEW),
        (3, Length::Texture),
        (4, VIEW),
    ],
    Run::Execute(downsample_texture_view),
)
.taking(0, 0);

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnCommandBufferUpdateUniformBuffer",
        Entry::Record(
            &Recorded {
                // Observed payloads contain 1, 2, 4 or 16 words. Using dataSize/4 beyond
                // those shapes is inferred; each word adds four command bytes.
                charge: Charge::Command(COMMAND_BYTES),
                ..Recorded::by(record_update_uniform, Run::Write(update_uniform))
            }
            .taking(3, 0),
        ),
    ),
    (
        "nvnCommandBufferClearBuffer",
        Entry::Record(&Recorded::plain(Run::Write(clear_buffer)).taking(3, 0)),
    ),
    (
        "nvnCommandBufferClearColor",
        Entry::Record(
            &Recorded::with(&[(2, COLOR)], Run::Gated(Dispatch::Call(clear_color))).taking(3, 0),
        ),
    ),
    (
        "nvnCommandBufferClearColori",
        Entry::Record(
            &Recorded::with(&[(2, COLOR)], Run::Gated(Dispatch::Call(clear_color))).taking(3, 0),
        ),
    ),
    (
        "nvnCommandBufferClearColorui",
        Entry::Record(
            &Recorded::with(&[(2, COLOR)], Run::Gated(Dispatch::Call(clear_color))).taking(3, 0),
        ),
    ),
    (
        "nvnCommandBufferClearDepthStencil",
        Entry::Record(
            &Recorded::plain(Run::Gated(Dispatch::Call(clear_depth_stencil))).taking(3, 1),
        ),
    ),
    (
        "nvnCommandBufferClearTexture",
        Entry::Record(
            &Recorded::with(TEXTURE_CLEAR_DATA, Run::Execute(clear_texture)).taking(5, 0),
        ),
    ),
    (
        "nvnCommandBufferClearTexturei",
        Entry::Record(
            &Recorded::with(TEXTURE_CLEAR_DATA, Run::Execute(clear_texture)).taking(5, 0),
        ),
    ),
    (
        "nvnCommandBufferClearTextureui",
        Entry::Record(
            &Recorded::with(TEXTURE_CLEAR_DATA, Run::Execute(clear_texture)).taking(5, 0),
        ),
    ),
    (
        "nvnCommandBufferCopyBufferToBuffer",
        Entry::Record(&Recorded::plain(Run::Write(copy_buffer)).taking(4, 0)),
    ),
    (
        "nvnCommandBufferCopyBufferToTexture",
        Entry::Record(
            &Recorded::with(
                &[(2, Length::Texture), (3, VIEW), (4, REGION)],
                Run::Execute(copy_buffer_to_texture),
            )
            .taking(5, 0),
        ),
    ),
    (
        "nvnCommandBufferCopyTextureToBuffer",
        Entry::Record(
            &Recorded::with(
                &[(1, Length::Texture), (2, VIEW), (3, REGION)],
                Run::Execute(copy_texture_to_buffer),
            )
            .taking(5, 0),
        ),
    ),
    (
        "nvnCommandBufferCopyTextureToTexture",
        Entry::Record(
            &Recorded::with(
                &[
                    (1, Length::Texture),
                    (2, VIEW),
                    (3, REGION),
                    (4, Length::Texture),
                    (5, VIEW),
                    (6, REGION),
                ],
                Run::Execute(copy_texture),
            )
            .taking(7, 0),
        ),
    ),
    (
        "nvnCommandBufferSetCopyRowStride",
        Entry::Record(
            &Recorded::by(
                |call| record_copy_stride(call, Stride::Row),
                Run::State(Dispatch::Call(set_copy_stride)),
            )
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferSetCopyImageStride",
        Entry::Record(
            &Recorded::by(
                |call| record_copy_stride(call, Stride::Image),
                Run::State(Dispatch::Call(set_copy_stride)),
            )
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferGetCopyRowStride",
        Entry::Call(|call| copy_stride(call, Stride::Row)),
    ),
    (
        "nvnCommandBufferGetCopyImageStride",
        Entry::Call(|call| copy_stride(call, Stride::Image)),
    ),
    ("nvnCommandBufferDownsample", Entry::Record(&DOWNSAMPLE)),
    (
        "nvnCommandBufferTiledDownsample",
        Entry::Record(&DOWNSAMPLE),
    ),
    (
        "nvnCommandBufferDownsampleTextureView",
        Entry::Record(&DOWNSAMPLE_VIEW),
    ),
    (
        "nvnCommandBufferTiledDownsampleTextureView",
        Entry::Record(&DOWNSAMPLE_VIEW),
    ),
    // A discard lets the targets' contents become undefined; keeping them is one such content.
    (
        "nvnCommandBufferDiscardColor",
        Entry::Record(&Recorded::plain(NO_EFFECT)),
    ),
    (
        "nvnCommandBufferDiscardDepthStencil",
        Entry::Record(&Recorded::plain(NO_EFFECT)),
    ),
];
