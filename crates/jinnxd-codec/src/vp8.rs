//! VP8 through FFmpeg. NVDEC hands over the frame without its uncompressed
//! header; the decoder rebuilds the header from the picture setup.

use crate::error::CodecError;
use crate::ffmpeg::{Codec, Context};
use crate::surface::Surface;

/// The guest's VP8 picture setup, the fields the decoder reads. NVDEC reads
/// [`Vp8GuestPictureInfo::SIZE`] bytes at the picture setup offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vp8GuestPictureInfo {
    pub frame_width: u16,
    pub frame_height: u16,
    pub key_frame: u8,
    pub version: u8,
    pub first_part_size: u32,
    /// Bitstream length NVDEC passes to the decoder.
    pub vld_buffer_size: u32,
}

impl Vp8GuestPictureInfo {
    pub const SIZE: usize = 188;

    pub fn from_bytes(bytes: &[u8; Self::SIZE]) -> Self {
        let u16_at = |offset: usize| u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
        let u32_at =
            |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        Self {
            frame_width: u16_at(56),
            frame_height: u16_at(58),
            key_frame: bytes[60],
            version: bytes[61],
            first_part_size: u32_at(64),
            vld_buffer_size: u32_at(72),
        }
    }

    pub fn convert(&self) -> Vp8PictureInfo {
        Vp8PictureInfo {
            key_frame: self.key_frame != 0,
            first_part_size: self.first_part_size,
            version: u32::from(self.version),
            frame_width: self.frame_width,
            frame_height: self.frame_height,
        }
    }
}

/// The fields the decoder writes into the rebuilt frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vp8PictureInfo {
    pub key_frame: bool,
    pub first_part_size: u32,
    pub version: u32,
    pub frame_width: u16,
    pub frame_height: u16,
}

/// The frame with its uncompressed header (frame tag, and for key frames the
/// start code and dimensions) in front of the guest bitstream. The show-frame
/// bit is always set and the scaling bits are zero; the size fields are
/// truncated to their 19 and 14 bits.
pub(crate) fn frame_with_header(info: &Vp8PictureInfo, bitstream: &[u8]) -> Vec<u8> {
    let header_size = if info.key_frame { 10 } else { 3 };
    let mut frame = vec![0; header_size];
    let first_part = info.first_part_size << 5;
    frame[0] = u8::from(!info.key_frame) | ((info.version & 7) << 1) as u8 | 1 << 4;
    frame[0] |= first_part as u8;
    frame[1] = (first_part >> 8) as u8;
    frame[2] = (first_part >> 16) as u8;
    if info.key_frame {
        frame[3..6].copy_from_slice(&[0x9d, 0x01, 0x2a]);
        frame[6] = info.frame_width as u8;
        frame[7] = ((info.frame_width >> 8) & 0x3f) as u8;
        frame[8] = info.frame_height as u8;
        frame[9] = ((info.frame_height >> 8) & 0x3f) as u8;
    }
    frame.extend_from_slice(bitstream);
    frame
}

/// One FFmpeg VP8 context for the stream.
#[derive(Default)]
pub struct Vp8Decoder {
    context: Option<Context>,
}

impl Vp8Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Name of the FFmpeg decoder in use (`vp8` for the native one), once a
    /// decode has opened it.
    pub fn decoder_name(&self) -> Option<&str> {
        self.context.as_ref().map(Context::decoder_name)
    }

    /// Decodes one frame into `output`. `Ok(true)` when a frame was produced;
    /// `Ok(false)` for no frame (an invisible frame) or a decode error. `Err`
    /// when FFmpeg or its VP8 decoder is unavailable or the frame has an
    /// unsupported layout.
    pub fn decode(
        &mut self,
        info: &Vp8PictureInfo,
        output: &mut Surface,
        bitstream: &[u8],
    ) -> Result<bool, CodecError> {
        let frame = frame_with_header(info, bitstream);
        let context = match &mut self.context {
            Some(context) => context,
            empty => empty.insert(Context::open(Codec::Vp8)?),
        };
        Ok(context.decode_frame(output, &frame)? == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixture::{guest_bytes, packet_summary, records, seeded};

    #[test]
    fn frames_match_the_recording() {
        assert_eq!(
            records().next().unwrap()["vp8"],
            Vp8GuestPictureInfo::SIZE as u64
        );
        let mut steps = 0;
        for record in records().filter(|r| r["codec"] == "vp8") {
            let id = record["id"].as_str().unwrap();
            for (index, step) in record["steps"].as_array().unwrap().iter().enumerate() {
                let guest = Vp8GuestPictureInfo::from_bytes(&guest_bytes::<
                    { Vp8GuestPictureInfo::SIZE },
                >(step));
                let info = guest.convert();
                let fields = [
                    u64::from(guest.frame_width),
                    u64::from(guest.frame_height),
                    u64::from(guest.vld_buffer_size),
                    u64::from(info.key_frame),
                    u64::from(info.version),
                    u64::from(info.first_part_size),
                ];
                let expected: Vec<u64> = step["fields"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                assert_eq!(fields.to_vec(), expected, "{id}/{index} fields");
                let bitstream = seeded(
                    step["bitstream_seed"].as_u64().unwrap(),
                    step["bitstream_len"].as_u64().unwrap() as usize,
                );
                assert_eq!(
                    packet_summary(&frame_with_header(&info, &bitstream)),
                    step["packet"].as_str().unwrap(),
                    "{id}/{index}"
                );
                steps += 1;
            }
        }
        assert!(steps >= 20);
    }
}
