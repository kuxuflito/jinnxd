//! Decode diagnostics for distribution checks, using the normal NVDEC codec API.

use jinnxd_codec::{
    FrameCodec, FrameDecoder, FrameField, H264Decoder, H264PictureInfo, Received, Sent, Surface,
    Vp8Decoder, Vp8PictureInfo,
};

const H264_SAMPLE: &[u8] = include_bytes!("../../../tests/fixtures/codec-smoke/intra.h264");
const VP8_SAMPLE: &[u8] = include_bytes!("../../../tests/fixtures/codec-smoke/vp8.ivf");
const VP9_SAMPLE: &[u8] = include_bytes!("../../../tests/fixtures/codec-smoke/vp9.ivf");
const AV1_SAMPLE: &[u8] = include_bytes!("../../../tests/fixtures/codec-smoke/av1.ivf");
const H264_DIMENSIONS: (i32, i32) = (96, 64);
const VP8_DIMENSIONS: (u16, u16) = (90, 62);
const H264_PICTURES: usize = 6;
const VP8_PICTURES: usize = 18;
const VP8_SHOWN: usize = 16;
const VP8_HIDDEN: usize = 2;
const VP9_DIMENSIONS: (u16, u16) = (64, 48);
const VP9_PICTURES: usize = 4;
const AV1_DIMENSIONS: (u16, u16) = (64, 48);
const AV1_PICTURES: usize = 4;
const IVF_HEADER_BYTES: usize = 32;
const IVF_PACKET_HEADER_BYTES: usize = 12;
const VP8_FRAME_TAG_BYTES: usize = 3;
const VP8_KEY_FRAME_HEADER_BYTES: usize = 10;

fn h264_packets(stream: &[u8]) -> Result<Vec<&[u8]>, String> {
    let starts: Vec<_> = stream
        .windows(3)
        .enumerate()
        .filter(|(_, bytes)| *bytes == [0, 0, 1])
        .map(|(offset, _)| {
            if offset > 0 && stream[offset - 1] == 0 {
                offset - 1
            } else {
                offset
            }
        })
        .collect();
    if starts.first() != Some(&0) {
        return Err("invalid H.264 sample start code".into());
    }
    let mut packets = Vec::new();
    for (index, &start) in starts.iter().enumerate() {
        let end = starts.get(index + 1).copied().unwrap_or(stream.len());
        let nal = &stream[start..end];
        let header = nal.iter().position(|&byte| byte == 1).unwrap() + 1;
        let kind = nal.get(header).ok_or("truncated H.264 NAL header")? & 0x1f;
        match kind {
            7 | 8 => {}
            1 | 5 => {
                // This intra sample has one picture per slice. first_mb_in_slice=0
                // starts with a one bit in Exp-Golomb coding.
                if nal.get(header + 1).ok_or("truncated H.264 slice")? & 0x80 == 0 {
                    return Err("H.264 sample has a continuation slice".into());
                }
                packets.push(nal);
            }
            _ => return Err(format!("unexpected H.264 sample NAL type {kind}")),
        }
    }
    Ok(packets)
}

fn vp8_packets(stream: &[u8]) -> Result<Vec<&[u8]>, String> {
    let packets = ivf_packets(stream, b"VP80", VP8_DIMENSIONS)?;
    for packet in &packets {
        vp8_frame(packet)?;
    }
    Ok(packets)
}

/// The frames of an IVF file of `codec` at `dimensions`.
fn ivf_packets<'a>(
    stream: &'a [u8],
    codec: &[u8; 4],
    dimensions: (u16, u16),
) -> Result<Vec<&'a [u8]>, String> {
    let header = stream
        .get(..IVF_HEADER_BYTES)
        .ok_or("truncated IVF header")?;
    let word = |offset| u16::from_le_bytes([header[offset], header[offset + 1]]);
    if &header[..4] != b"DKIF"
        || word(4) != 0
        || usize::from(word(6)) != IVF_HEADER_BYTES
        || &header[8..12] != codec
        || (word(12), word(14)) != dimensions
    {
        return Err("invalid sample IVF header".into());
    }
    let declared = u32::from_le_bytes(header[24..28].try_into().unwrap()) as usize;
    let mut packets = Vec::new();
    let mut offset = IVF_HEADER_BYTES;
    while offset < stream.len() {
        let header_end = offset
            .checked_add(IVF_PACKET_HEADER_BYTES)
            .ok_or("IVF offset overflow")?;
        let header = stream
            .get(offset..header_end)
            .ok_or("truncated IVF packet header")?;
        let length = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        let end = header_end
            .checked_add(length)
            .ok_or("IVF packet length overflow")?;
        packets.push(stream.get(header_end..end).ok_or("truncated IVF packet")?);
        offset = end;
    }
    if packets.len() != declared {
        return Err("incomplete IVF packet count".into());
    }
    Ok(packets)
}

fn vp8_frame(packet: &[u8]) -> Result<(Vp8PictureInfo, bool, &[u8]), String> {
    let tag = packet
        .get(..VP8_FRAME_TAG_BYTES)
        .ok_or("truncated VP8 frame tag")?;
    let tag = u32::from(tag[0]) | u32::from(tag[1]) << 8 | u32::from(tag[2]) << 16;
    let key_frame = tag & 1 == 0;
    let header_bytes = if key_frame {
        VP8_KEY_FRAME_HEADER_BYTES
    } else {
        VP8_FRAME_TAG_BYTES
    };
    let body = packet
        .get(header_bytes..)
        .ok_or("truncated VP8 frame header")?;
    if key_frame {
        let dimensions = (
            u16::from_le_bytes([packet[6], packet[7]]) & 0x3fff,
            u16::from_le_bytes([packet[8], packet[9]]) & 0x3fff,
        );
        if packet[3..6] != [0x9d, 0x01, 0x2a] || dimensions != VP8_DIMENSIONS {
            return Err("invalid VP8 sample key-frame header".into());
        }
    }
    Ok((
        Vp8PictureInfo {
            key_frame,
            first_part_size: tag >> 5,
            version: tag >> 1 & 7,
            frame_width: VP8_DIMENSIONS.0,
            frame_height: VP8_DIMENSIONS.1,
        },
        tag & 0x10 != 0,
        body,
    ))
}

fn check(surface: &Surface, dimensions: (i32, i32)) -> Result<(), String> {
    if (surface.width(), surface.height()) != dimensions
        || surface.field() != FrameField::Progressive
    {
        return Err("decoded picture dimensions/field do not match the sample".into());
    }
    if surface.stride() < surface.width() || surface.uv_stride() < surface.uv_width() {
        return Err("decoded picture has an invalid stride".into());
    }
    for (plane, width, height, stride) in [
        (
            surface.y_plane(),
            surface.width(),
            surface.height(),
            surface.stride(),
        ),
        (
            surface.u_plane(),
            surface.uv_width(),
            surface.uv_height(),
            surface.uv_stride(),
        ),
        (
            surface.v_plane(),
            surface.uv_width(),
            surface.uv_height(),
            surface.uv_stride(),
        ),
    ] {
        let required = (height as usize - 1)
            .checked_mul(stride as usize)
            .and_then(|bytes| bytes.checked_add(width as usize))
            .ok_or("decoded picture plane extent overflow")?;
        if plane.len() < required {
            return Err("decoded picture plane is truncated".into());
        }
    }
    Ok(())
}

// Guest parameters for the embedded H.264 stream; the decoder reconstructs SPS/PPS.
fn h264_info() -> H264PictureInfo {
    H264PictureInfo {
        chroma_format_idc: 1,
        qpprime_y_zero_transform_bypass_flag: false,
        log2_max_frame_num_minus4: 11,
        pic_order_cnt_type: 2,
        log2_max_pic_order_cnt_lsb_minus4: 0,
        delta_pic_order_always_zero_flag: false,
        pic_width_in_mbs_minus1: 5,
        pic_height_in_map_units_minus1: 3,
        frame_mbs_only_flag: true,
        mb_adaptive_frame_field_flag: false,
        direct_8x8_inference_flag: false,
        entropy_coding_mode_flag: false,
        pic_order_present_flag: false,
        num_ref_idx_l0_active_minus1: 0,
        num_ref_idx_l1_active_minus1: 0,
        weighted_pred_flag: false,
        weighted_bipred_idc: 0,
        pic_init_qp_minus26: 0,
        chroma_qp_index_offset: 0,
        second_chroma_qp_index_offset: 0,
        deblocking_filter_control_present_flag: true,
        constrained_intra_pred_flag: false,
        redundant_pic_cnt_present_flag: false,
        transform_8x8_mode_flag: false,
        scaling_matrix_present: true,
        scaling_lists_4x4: [[16; 16]; 6],
        scaling_lists_8x8: [[16; 64]; 2],
    }
}

/// The frames of each encoded sample.
struct Samples<'a> {
    h264: Vec<&'a [u8]>,
    vp8: Vec<&'a [u8]>,
    vp9: Vec<&'a [u8]>,
    av1: Vec<&'a [u8]>,
}

impl Samples<'static> {
    fn read() -> Result<Self, String> {
        Ok(Self {
            h264: h264_packets(H264_SAMPLE)?,
            vp8: vp8_packets(VP8_SAMPLE)?,
            vp9: ivf_packets(VP9_SAMPLE, b"VP90", VP9_DIMENSIONS)?,
            av1: ivf_packets(AV1_SAMPLE, b"AV01", AV1_DIMENSIONS)?,
        })
    }
}

pub(crate) fn run() -> Result<(), String> {
    println!("{}", decode(&Samples::read()?)?);
    Ok(())
}

fn decode(samples: &Samples<'_>) -> Result<serde_json::Value, String> {
    if samples.h264.len() != H264_PICTURES
        || samples.vp8.len() != VP8_PICTURES
        || samples.vp9.len() != VP9_PICTURES
        || samples.av1.len() != AV1_PICTURES
    {
        return Err("incomplete encoded samples".into());
    }
    let mut shown = 0;
    for packet in &samples.vp8 {
        shown += usize::from(vp8_frame(packet)?.1);
    }
    if (shown, samples.vp8.len() - shown) != (VP8_SHOWN, VP8_HIDDEN) {
        return Err("incomplete encoded samples: VP8 shown/hidden counts".into());
    }
    let versions = jinnxd_codec::library_versions().map_err(|error| error.to_string())?;
    let mut h264 = H264Decoder::new();
    let mut surface = Surface::new(H264_DIMENSIONS.0, H264_DIMENSIONS.1);
    let mut h264_frames = 0;
    for packet in &samples.h264 {
        if !h264
            .decode(&h264_info(), &mut surface, packet)
            .map_err(|error| error.to_string())?
        {
            return Err("H.264 decoder returned no picture".into());
        }
        check(&surface, H264_DIMENSIONS)?;
        h264_frames += 1;
    }
    let mut vp8 = Vp8Decoder::new();
    let dimensions = (i32::from(VP8_DIMENSIONS.0), i32::from(VP8_DIMENSIONS.1));
    let mut surface = Surface::new(dimensions.0, dimensions.1);
    let (mut vp8_frames, mut visible_frames, mut hidden_frames) = (0, 0, 0);
    for packet in &samples.vp8 {
        let (info, shown, body) = vp8_frame(packet)?;
        // The normal decoder reconstructs show_frame=1, including hidden inputs.
        if !vp8
            .decode(&info, &mut surface, body)
            .map_err(|error| error.to_string())?
        {
            return Err("VP8 decoder returned no picture".into());
        }
        check(&surface, dimensions)?;
        vp8_frames += 1;
        if shown {
            visible_frames += 1;
        } else {
            hidden_frames += 1;
        }
    }
    let vp9_frames = decode_whole_frames(FrameCodec::Vp9, &samples.vp9, VP9_DIMENSIONS)?;
    // libdav1d first: without it, AV1 would decode through FFmpeg.
    let (dav1d, library) = jinnxd_codec::dav1d_library().map_err(|error| error.to_string())?;
    let av1_frames = decode_whole_frames(FrameCodec::Av1, &samples.av1, AV1_DIMENSIONS)?;
    Ok(serde_json::json!({
        "avcodec": versions.0, "avutil": versions.1,
        "h264": {"decoder": h264.decoder_name(), "frames": h264_frames},
        "vp8": {"decoder": vp8.decoder_name(), "frames": vp8_frames,
                "visible_frames": visible_frames, "hidden_frames": hidden_frames},
        "vp9": {"frames": vp9_frames},
        "av1": {"dav1d": dav1d, "library": library, "frames": av1_frames},
    }))
}

/// Decodes a whole stream of `codec` as the Switch 2 video decoder does: one
/// receive after each frame sent, then the pictures held back after the end
/// of the stream. Returns the number of pictures.
fn decode_whole_frames(
    codec: FrameCodec,
    packets: &[&[u8]],
    dimensions: (u16, u16),
) -> Result<usize, String> {
    let dimensions = (i32::from(dimensions.0), i32::from(dimensions.1));
    let mut decoder = FrameDecoder::open(codec).map_err(|error| error.to_string())?;
    let mut surface = Surface::new(dimensions.0, dimensions.1);
    let mut pictures = 0;
    let mut receive = |decoder: &mut FrameDecoder| -> Result<Received, String> {
        let received = decoder
            .receive(&mut surface)
            .map_err(|error| error.to_string())?;
        if let Received::Picture(_) = received {
            check(&surface, dimensions)?;
            pictures += 1;
        }
        Ok(received)
    };
    for (timestamp, packet) in (0..).zip(packets) {
        while decoder
            .send(packet, timestamp)
            .map_err(|error| error.to_string())?
            == Sent::Full
        {
            receive(&mut decoder)?;
        }
        receive(&mut decoder)?;
    }
    decoder.end_stream().map_err(|error| error.to_string())?;
    while let Received::Picture(_) = receive(&mut decoder)? {}
    Ok(pictures)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_samples_have_complete_picture_metadata() {
        let Samples {
            h264,
            vp8,
            vp9,
            av1,
        } = Samples::read().unwrap();
        assert_eq!(h264.len(), 6);
        assert_eq!(vp8.len(), 18);
        assert_eq!(vp9.len(), 4);
        assert_eq!(av1.len(), 4);
        let shown = vp8
            .iter()
            .filter(|packet| vp8_frame(packet).unwrap().1)
            .count();
        assert_eq!((shown, vp8.len() - shown), (16, 2));
    }

    #[test]
    fn encoded_streams_reject_truncated_headers_and_packets() {
        assert!(h264_packets(b"not an Annex-B stream").is_err());
        assert!(h264_packets(&[0, 0, 1, 5]).is_err());
        assert!(vp8_packets(&VP8_SAMPLE[..31]).is_err());
        assert!(vp8_packets(&VP8_SAMPLE[..VP8_SAMPLE.len() - 1]).is_err());
    }

    #[test]
    fn incomplete_samples_fail_before_loading_libraries() {
        let truncations: [fn(&mut Samples<'static>); 3] = [
            |samples| samples.h264.clear(),
            |samples| samples.vp8.truncate(17),
            |samples| samples.av1.truncate(3),
        ];
        for truncate in truncations {
            let mut samples = Samples::read().unwrap();
            truncate(&mut samples);
            assert!(
                decode(&samples)
                    .unwrap_err()
                    .contains("incomplete encoded samples")
            );
        }
    }

    #[test]
    #[ignore = "requires host FFmpeg and libdav1d; explicitly run for package diagnostic validation"]
    fn native_samples_decode_complete_progressive_pictures() {
        let decoded = decode(&Samples::read().unwrap()).unwrap();
        assert_eq!(decoded["h264"]["frames"], 6);
        assert_eq!(decoded["vp9"]["frames"], 4);
        assert_eq!(decoded["av1"]["frames"], 4);
        assert_eq!(decoded["vp8"]["frames"], 18);
        assert_eq!(decoded["vp8"]["visible_frames"], 16);
        assert_eq!(decoded["vp8"]["hidden_frames"], 2);
    }

    #[test]
    #[ignore = "requires host FFmpeg; explicitly run for package diagnostic validation"]
    fn native_decoder_must_return_a_picture_for_each_packet() {
        let mut samples = Samples::read().unwrap();
        samples.h264[0] = &[0, 0, 0];
        assert!(
            decode(&samples)
                .unwrap_err()
                .contains("returned no picture")
        );
    }
}
