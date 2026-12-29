//! Whole-frame decoding for decoders that receive the compressed frames
//! themselves, such as the Switch 2 video decoder service: each input is one
//! VP8 frame, one VP9 frame or superframe, or one AV1 temporal unit, headers
//! included.
//!
//! Decoding is split into sending frames and receiving pictures, so AV1
//! frames are decoded in parallel and their pictures return some frames after
//! their input. Each picture carries the timestamp sent with the frame that
//! showed it, and a picture held back can be taken without new input.

use crate::dav1d;
use crate::error::CodecError;
use crate::ffmpeg::{Codec, Context};
use crate::surface::Surface;

/// A codec decoded from whole frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCodec {
    H264,
    Vp8,
    Vp9,
    /// Decoded only by libdav1d: directly, or through FFmpeg when libdav1d
    /// cannot be loaded on its own.
    Av1,
}

impl FrameCodec {
    fn codec(self) -> Codec {
        match self {
            Self::H264 => Codec::H264,
            Self::Vp8 => Codec::Vp8,
            Self::Vp9 => Codec::Vp9,
            Self::Av1 => Codec::Av1,
        }
    }

    /// Whether the codec may output pictures out of submission order (e.g.
    /// H.264 B-frames).
    pub fn reorders(self) -> bool {
        matches!(self, Self::H264)
    }
}

/// Decoding threads per context, at most. FFmpeg splits a VP9 frame by tile
/// columns and a VP8 frame by partitions; libdav1d runs its threads over
/// the AV1 frames in flight.
const MAX_THREADS: u32 = 4;

/// AV1 frames libdav1d decodes in parallel. A single-tile stream keeps its
/// threads busy only with several frames in flight: on one 1080p stream,
/// standalone FFmpeg decodes 102 pictures a second with one frame and one
/// thread, 189 with two frames and four threads and 247 with four of each.
/// VP8 and VP9 keep one frame in flight: their slice threads already split
/// each frame, and FFmpeg's frame threads would hold every picture back by a
/// frame per thread. AV1 through FFmpeg keeps one frame too, as FFmpeg gives
/// no way to take a held picture before the end of the stream.
const AV1_FRAMES_IN_FLIGHT: u32 = 4;

/// Whether [`FrameDecoder::send`] took the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sent {
    /// The frame is decoding; a frame the decoder rejects is also taken and
    /// shows no picture.
    Accepted,
    /// The decoder holds pictures: receive one, then send the frame again.
    Full,
}

/// What a receive returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Received {
    /// A shown picture, with the timestamp of the frame that showed it, if
    /// the decoder kept it.
    Picture(Option<i64>),
    /// No picture until another frame is sent.
    NeedsInput,
    /// After [`FrameDecoder::end_stream`]: every picture has been received
    /// and the decoder takes a new stream.
    Ended,
    /// A frame failed to decode and shows no picture; the next receive
    /// follows the next send.
    Discarded,
}

/// The library a stream is decoded with.
enum Engine {
    /// FFmpeg's context, reopened by the first send after a reset.
    Ffmpeg {
        codec: FrameCodec,
        context: Option<Context>,
        /// Annex-B parameter sets sent with the first frame after the open
        /// and after each reset; empty when none were configured.
        config: Vec<u8>,
        config_sent: bool,
    },
    Dav1d(dav1d::Decoder),
}

/// One decoder for a stream.
pub struct FrameDecoder {
    codec: FrameCodec,
    engine: Engine,
}

impl FrameDecoder {
    /// Opens the decoder, so a missing library or decoder is reported before
    /// the first frame arrives.
    pub fn open(codec: FrameCodec) -> Result<Self, CodecError> {
        Self::open_with_config(codec, Vec::new())
    }

    /// Opens the decoder with configuration bytes sent ahead of the first
    /// frame after the open and after each reset: for H.264, Annex-B
    /// parameter sets. Other codecs take none.
    pub fn open_with_config(codec: FrameCodec, config: Vec<u8>) -> Result<Self, CodecError> {
        let engine = match codec {
            FrameCodec::Av1 => match dav1d::Decoder::open(threads(), AV1_FRAMES_IN_FLIGHT) {
                Ok(decoder) => Engine::Dav1d(decoder),
                Err(CodecError::Dav1dUnavailable(detail)) => {
                    log_dav1d_unavailable(&detail);
                    Self::ffmpeg(codec, Vec::new())?
                }
                Err(error) => return Err(error),
            },
            FrameCodec::H264 => Self::ffmpeg(codec, config)?,
            FrameCodec::Vp8 | FrameCodec::Vp9 => Self::ffmpeg(codec, Vec::new())?,
        };
        Ok(Self { codec, engine })
    }

    /// The codec this decoder was opened for.
    pub fn codec(&self) -> FrameCodec {
        self.codec
    }

    fn ffmpeg(codec: FrameCodec, config: Vec<u8>) -> Result<Engine, CodecError> {
        Ok(Engine::Ffmpeg {
            codec,
            context: Some(Self::open_context(codec)?),
            config,
            config_sent: false,
        })
    }

    fn open_context(codec: FrameCodec) -> Result<Context, CodecError> {
        Context::open_with_threads(codec.codec(), threads(), 1)
    }

    /// Forgets the stream and drops the pictures it holds: the next frame
    /// must be a key frame.
    pub fn reset(&mut self) {
        match &mut self.engine {
            Engine::Ffmpeg {
                context,
                config_sent,
                ..
            } => {
                *context = None;
                *config_sent = false;
            }
            Engine::Dav1d(decoder) => decoder.reset(),
        }
    }

    /// Sends one compressed frame; its picture, if shown, carries
    /// `timestamp`. Receive once after each frame sent, before the next
    /// send.
    ///
    /// # Errors
    /// The decoder's library is unavailable or out of memory.
    pub fn send(&mut self, frame: &[u8], timestamp: i64) -> Result<Sent, CodecError> {
        match &mut self.engine {
            Engine::Ffmpeg {
                codec,
                context,
                config,
                config_sent,
            } => {
                let ctx = ffmpeg_context(*codec, context)?;
                if !*config_sent && !config.is_empty() {
                    let mut combined = Vec::with_capacity(config.len() + frame.len());
                    combined.extend_from_slice(config);
                    combined.extend_from_slice(frame);
                    let sent = ctx.send_packet(&combined, timestamp)?;
                    if sent == Sent::Accepted {
                        *config_sent = true;
                    }
                    Ok(sent)
                } else {
                    ctx.send_packet(frame, timestamp)
                }
            }
            Engine::Dav1d(decoder) => decoder.send(frame, timestamp),
        }
    }

    /// Ends the stream: the pictures held back follow, then
    /// [`Received::Ended`]. No frame is sent until then.
    ///
    /// # Errors
    /// FFmpeg or its decoder is unavailable.
    pub fn end_stream(&mut self) -> Result<(), CodecError> {
        match &mut self.engine {
            Engine::Ffmpeg { codec, context, .. } => ffmpeg_context(*codec, context)?.send_end(),
            Engine::Dav1d(decoder) => decoder.end_stream(),
        }
        Ok(())
    }

    /// Takes the picture ready after the last frame sent into `output`, or
    /// after [`Self::end_stream`] the next picture held back.
    ///
    /// # Errors
    /// The picture has an unsupported format, and is dropped, or the
    /// decoder is out of memory.
    pub fn receive(&mut self, output: &mut Surface) -> Result<Received, CodecError> {
        match &mut self.engine {
            Engine::Ffmpeg {
                context: Some(context),
                ..
            } => context.receive_picture(output),
            Engine::Ffmpeg { context: None, .. } => Ok(Received::NeedsInput),
            Engine::Dav1d(decoder) => decoder.receive(output),
        }
    }

    /// Waits for the oldest frame in flight and takes its picture into
    /// `output` without ending the stream; [`Received::NeedsInput`] when no
    /// picture is held back.
    ///
    /// # Errors
    /// The picture has an unsupported format, and is dropped, or the
    /// decoder is out of memory.
    pub fn receive_held(&mut self, output: &mut Surface) -> Result<Received, CodecError> {
        match &mut self.engine {
            // FFmpeg's contexts keep one frame in flight, whose picture the
            // receive after its send took.
            Engine::Ffmpeg { .. } => Ok(Received::NeedsInput),
            Engine::Dav1d(decoder) => decoder.receive_held(output),
        }
    }
}

/// Decoding threads: the host's, at most [`MAX_THREADS`].
fn threads() -> u32 {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get() as u32)
        .min(MAX_THREADS)
}

/// The FFmpeg context, reopened after a reset.
fn ffmpeg_context(
    codec: FrameCodec,
    context: &mut Option<Context>,
) -> Result<&mut Context, CodecError> {
    Ok(match context {
        Some(context) => context,
        empty => empty.insert(FrameDecoder::open_context(codec)?),
    })
}

#[cold]
fn log_dav1d_unavailable(detail: &str) {
    log::info!(
        target: "FFmpeg",
        "libdav1d not loadable ({detail}); AV1 is decoded through FFmpeg one frame at a time"
    );
}
