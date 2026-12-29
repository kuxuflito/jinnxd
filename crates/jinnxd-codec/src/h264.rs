//! H.264 through FFmpeg. NVDEC hands over parsed parameter sets and the slice
//! data only; the decoder rebuilds an SPS and a PPS from the picture setup and
//! prepends them to every packet.

use crate::error::CodecError;
use crate::ffmpeg::{Codec, Context};
use crate::surface::Surface;

/// The guest's H.264 picture setup, the fields the decoder reads. NVDEC reads
/// [`H264GuestPictureInfo::SIZE`] bytes at the picture setup offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H264GuestPictureInfo {
    pub bitstream_size: u32,
    pub log2_max_pic_order_cnt_lsb_minus4: u32,
    pub delta_pic_order_always_zero_flag: u32,
    pub frame_mbs_only_flag: u32,
    pub pic_width_in_mbs: u32,
    pub pic_height_in_mbs: u32,
    pub entropy_coding_mode_flag: u32,
    pub pic_order_present_flag: u32,
    pub num_ref_idx_l0_active_minus1: u32,
    pub num_ref_idx_l1_active_minus1: u32,
    pub deblocking_filter_control_present_flag: u32,
    pub redundant_pic_cnt_present_flag: u32,
    pub transform_8x8_mode_flag: u32,
    pub luma_top_field_offset: u32,
    pub luma_bottom_field_offset: u32,
    pub luma_frame_offset: u32,
    pub chroma_top_field_offset: u32,
    pub chroma_bottom_field_offset: u32,
    pub chroma_frame_offset: u32,
    /// Packed SPS/PPS fields; see the accessors.
    pub flags: u64,
    pub scaling_lists_4x4: [[u8; 16]; 6],
    pub scaling_lists_8x8: [[u8; 64]; 2],
    flags2: u32,
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

/// Sign-extends `length` bits at `lsb`.
fn extract_signed(packed: u64, lsb: u32, length: u32) -> i32 {
    ((packed << (64 - (lsb + length))) as i64 >> (64 - length)) as i32
}

impl H264GuestPictureInfo {
    /// Size of the guest structure, alignment padding included.
    pub const SIZE: usize = 768;

    pub fn from_bytes(bytes: &[u8; Self::SIZE]) -> Self {
        let mut scaling_lists_4x4 = [[0; 16]; 6];
        for (index, list) in scaling_lists_4x4.iter_mut().enumerate() {
            list.copy_from_slice(&bytes[448 + index * 16..][..16]);
        }
        let mut scaling_lists_8x8 = [[0; 64]; 2];
        for (index, list) in scaling_lists_8x8.iter_mut().enumerate() {
            list.copy_from_slice(&bytes[544 + index * 64..][..64]);
        }
        Self {
            bitstream_size: u32_at(bytes, 72),
            log2_max_pic_order_cnt_lsb_minus4: u32_at(bytes, 88),
            delta_pic_order_always_zero_flag: u32_at(bytes, 92),
            frame_mbs_only_flag: u32_at(bytes, 96),
            pic_width_in_mbs: u32_at(bytes, 100),
            pic_height_in_mbs: u32_at(bytes, 104),
            entropy_coding_mode_flag: u32_at(bytes, 112),
            pic_order_present_flag: u32_at(bytes, 116),
            num_ref_idx_l0_active_minus1: u32_at(bytes, 120),
            num_ref_idx_l1_active_minus1: u32_at(bytes, 124),
            deblocking_filter_control_present_flag: u32_at(bytes, 128),
            redundant_pic_cnt_present_flag: u32_at(bytes, 132),
            transform_8x8_mode_flag: u32_at(bytes, 136),
            luma_top_field_offset: u32_at(bytes, 148),
            luma_bottom_field_offset: u32_at(bytes, 152),
            luma_frame_offset: u32_at(bytes, 156),
            chroma_top_field_offset: u32_at(bytes, 160),
            chroma_bottom_field_offset: u32_at(bytes, 164),
            chroma_frame_offset: u32_at(bytes, 168),
            flags: u64::from_le_bytes(bytes[176..184].try_into().unwrap()),
            scaling_lists_4x4,
            scaling_lists_8x8,
            flags2: u32_at(bytes, 720),
        }
    }

    fn flag(&self, bit: u32) -> bool {
        self.flags & (1 << bit) != 0
    }

    fn mb_adaptive_frame_field_flag(&self) -> bool {
        self.flag(0)
    }

    fn direct_8x8_inference_flag(&self) -> bool {
        self.flag(1)
    }

    fn weighted_pred_flag(&self) -> bool {
        self.flag(2)
    }

    fn constrained_intra_pred_flag(&self) -> bool {
        self.flag(3)
    }

    fn log2_max_frame_num_minus4(&self) -> u32 {
        (self.flags >> 8) as u32 & 0xf
    }

    fn chroma_format_idc(&self) -> u16 {
        ((self.flags >> 12) & 3) as u16
    }

    fn pic_order_cnt_type(&self) -> u32 {
        (self.flags >> 14) as u32 & 3
    }

    fn pic_init_qp_minus26(&self) -> i32 {
        extract_signed(self.flags, 16, 6)
    }

    fn chroma_qp_index_offset(&self) -> i32 {
        extract_signed(self.flags, 22, 5)
    }

    fn second_chroma_qp_index_offset(&self) -> i32 {
        extract_signed(self.flags, 27, 5)
    }

    fn weighted_bipred_idc(&self) -> u32 {
        (self.flags >> 32) as u32 & 3
    }

    /// Index into the NVDEC picture offset registers for the output surface.
    pub fn output_surface_index(&self) -> u32 {
        (self.flags >> 34) as u32 & 0x7f
    }

    fn qpprime_y_zero_transform_bypass_flag(&self) -> bool {
        self.flags2 & (1 << 1) != 0
    }

    /// The decoder input. The scaling matrix is always marked present, with
    /// the guest's lists.
    pub fn convert(&self) -> H264PictureInfo {
        H264PictureInfo {
            chroma_format_idc: self.chroma_format_idc(),
            qpprime_y_zero_transform_bypass_flag: self.qpprime_y_zero_transform_bypass_flag(),
            log2_max_frame_num_minus4: self.log2_max_frame_num_minus4(),
            pic_order_cnt_type: self.pic_order_cnt_type(),
            log2_max_pic_order_cnt_lsb_minus4: self.log2_max_pic_order_cnt_lsb_minus4,
            delta_pic_order_always_zero_flag: self.delta_pic_order_always_zero_flag != 0,
            pic_width_in_mbs_minus1: self.pic_width_in_mbs.wrapping_sub(1),
            pic_height_in_map_units_minus1: (self.pic_height_in_mbs
                >> if self.frame_mbs_only_flag != 0 { 0 } else { 1 })
            .wrapping_sub(1),
            frame_mbs_only_flag: self.frame_mbs_only_flag != 0,
            mb_adaptive_frame_field_flag: self.mb_adaptive_frame_field_flag(),
            direct_8x8_inference_flag: self.direct_8x8_inference_flag(),
            entropy_coding_mode_flag: self.entropy_coding_mode_flag != 0,
            pic_order_present_flag: self.pic_order_present_flag != 0,
            num_ref_idx_l0_active_minus1: self.num_ref_idx_l0_active_minus1,
            num_ref_idx_l1_active_minus1: self.num_ref_idx_l1_active_minus1,
            weighted_pred_flag: self.weighted_pred_flag(),
            weighted_bipred_idc: self.weighted_bipred_idc(),
            pic_init_qp_minus26: self.pic_init_qp_minus26(),
            chroma_qp_index_offset: self.chroma_qp_index_offset(),
            second_chroma_qp_index_offset: self.second_chroma_qp_index_offset(),
            deblocking_filter_control_present_flag: self.deblocking_filter_control_present_flag
                != 0,
            constrained_intra_pred_flag: self.constrained_intra_pred_flag(),
            redundant_pic_cnt_present_flag: self.redundant_pic_cnt_present_flag != 0,
            transform_8x8_mode_flag: self.transform_8x8_mode_flag != 0,
            scaling_matrix_present: true,
            scaling_lists_4x4: self.scaling_lists_4x4,
            scaling_lists_8x8: self.scaling_lists_8x8,
        }
    }
}

/// The parameter set fields the decoder writes into its SPS and PPS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H264PictureInfo {
    pub chroma_format_idc: u16,
    pub qpprime_y_zero_transform_bypass_flag: bool,
    pub log2_max_frame_num_minus4: u32,
    pub pic_order_cnt_type: u32,
    pub log2_max_pic_order_cnt_lsb_minus4: u32,
    pub delta_pic_order_always_zero_flag: bool,
    pub pic_width_in_mbs_minus1: u32,
    pub pic_height_in_map_units_minus1: u32,
    pub frame_mbs_only_flag: bool,
    pub mb_adaptive_frame_field_flag: bool,
    pub direct_8x8_inference_flag: bool,
    pub entropy_coding_mode_flag: bool,
    pub pic_order_present_flag: bool,
    pub num_ref_idx_l0_active_minus1: u32,
    pub num_ref_idx_l1_active_minus1: u32,
    pub weighted_pred_flag: bool,
    pub weighted_bipred_idc: u32,
    pub pic_init_qp_minus26: i32,
    pub chroma_qp_index_offset: i32,
    pub second_chroma_qp_index_offset: i32,
    pub deblocking_filter_control_present_flag: bool,
    pub constrained_intra_pred_flag: bool,
    pub redundant_pic_cnt_present_flag: bool,
    pub transform_8x8_mode_flag: bool,
    pub scaling_matrix_present: bool,
    pub scaling_lists_4x4: [[u8; 16]; 6],
    pub scaling_lists_8x8: [[u8; 64]; 2],
}

/// Size of the fixed work buffer for the rebuilt parameter sets.
const WORK_BUFFER_SIZE: usize = 0x200;

/// MSB-first bit writer over the fixed work buffer. Exp-Golomb codes use
/// 32-bit wrapping arithmetic, so out-of-range guest values encode as in the
/// recorded reference packets: a picture width or height of 0 wraps to
/// `u32::MAX` and writes an empty code, leaving a malformed SPS. What the
/// hardware does with such a setup is unknown.
struct BitWriter {
    buffer: [u8; WORK_BUFFER_SIZE],
    offset: usize,
    pending: i32,
    pending_bits: i32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buffer: [0; WORK_BUFFER_SIZE],
            offset: 0,
            pending: 0,
            pending_bits: 0,
        }
    }

    fn bit(&mut self, value: bool) -> Result<(), CodecError> {
        self.bits(value as i32, 1)
    }

    fn bits(&mut self, value: i32, size: i32) -> Result<(), CodecError> {
        let mut position = 0;
        let mut remaining = size;
        while remaining > 0 {
            if self.pending_bits == 8 {
                self.flush()?;
            }
            let count = remaining.min(8 - self.pending_bits);
            let mask = (1 << count) - 1;
            let source_shift = size - position - count;
            let destination_shift = 8 - self.pending_bits - count;
            self.pending |= (value.wrapping_shr(source_shift as u32) & mask) << destination_shift;
            position += count;
            self.pending_bits += count;
            remaining -= count;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), CodecError> {
        if self.pending_bits != 0 {
            *self
                .buffer
                .get_mut(self.offset)
                .ok_or(CodecError::ParameterSetOverflow)? = self.pending as u8;
            self.offset += 1;
            self.pending = 0;
            self.pending_bits = 0;
        }
        Ok(())
    }

    /// The RBSP stop bit, then byte alignment.
    fn end(&mut self) -> Result<(), CodecError> {
        self.bit(true)?;
        self.flush()
    }

    fn u(&mut self, value: u32, size: i32) -> Result<(), CodecError> {
        self.bits(value as i32, size)
    }

    fn ue(&mut self, value: u32) -> Result<(), CodecError> {
        let size = 32 - value.wrapping_add(1).leading_zeros() as i32;
        self.bits(1, size)?;
        let value = value.wrapping_sub((1u32.wrapping_shl((size - 1) as u32)).wrapping_sub(1));
        self.bits(value as i32, size - 1)
    }

    fn se(&mut self, value: i32) -> Result<(), CodecError> {
        let sign = (value > 0) as i32;
        let magnitude = if value < 0 {
            value.wrapping_neg()
        } else {
            value
        };
        self.ue((magnitude.wrapping_shl(1)).wrapping_sub(sign) as u32)
    }
}

/// Zigzag scans from libavcodec.
const ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
const ZIGZAG_SCAN: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

fn scaling_list(writer: &mut BitWriter, list: &[u8], scan: &[u8]) -> Result<(), CodecError> {
    let mut last = 8;
    for &position in scan {
        let value = i32::from(list[usize::from(position)]);
        writer.se(value - last)?;
        last = value;
    }
    Ok(())
}

/// Annex B SPS and PPS for `info`: High profile, level 3.1, 8-bit,
/// 16 reference frames, no cropping or VUI.
pub(crate) fn parameter_sets(info: &H264PictureInfo) -> Result<Vec<u8>, CodecError> {
    let mut w = BitWriter::new();

    // Sequence parameter set.
    w.u(1, 24)?;
    w.u(0, 1)?;
    w.u(3, 2)?;
    w.u(7, 5)?;
    w.u(100, 8)?; // profile_idc
    w.u(0, 8)?; // constraint flags
    w.u(31, 8)?; // level_idc
    w.ue(0)?; // seq_parameter_set_id
    w.ue(u32::from(info.chroma_format_idc))?;
    if info.chroma_format_idc == 3 {
        w.bit(false)?; // separate_colour_plane_flag
    }
    w.ue(0)?; // bit_depth_luma_minus8
    w.ue(0)?; // bit_depth_chroma_minus8
    w.bit(info.qpprime_y_zero_transform_bypass_flag)?;
    w.bit(false)?; // seq_scaling_matrix_present_flag
    w.ue(info.log2_max_frame_num_minus4)?;
    w.ue(info.pic_order_cnt_type)?;
    if info.pic_order_cnt_type == 0 {
        w.ue(info.log2_max_pic_order_cnt_lsb_minus4)?;
    } else if info.pic_order_cnt_type == 1 {
        w.bit(info.delta_pic_order_always_zero_flag)?;
        w.se(0)?; // offset_for_non_ref_pic
        w.se(0)?; // offset_for_top_to_bottom_field
        w.ue(0)?; // num_ref_frames_in_pic_order_cnt_cycle
    }
    w.ue(16)?; // max_num_ref_frames
    w.bit(false)?; // gaps_in_frame_num_value_allowed_flag
    w.ue(info.pic_width_in_mbs_minus1)?;
    w.ue(info.pic_height_in_map_units_minus1)?;
    w.bit(info.frame_mbs_only_flag)?;
    if !info.frame_mbs_only_flag {
        w.bit(info.mb_adaptive_frame_field_flag)?;
    }
    w.bit(info.direct_8x8_inference_flag)?;
    w.bit(false)?; // frame_cropping_flag
    w.bit(false)?; // vui_parameters_present_flag
    w.end()?;

    // Picture parameter set.
    w.u(1, 24)?;
    w.u(0, 1)?;
    w.u(3, 2)?;
    w.u(8, 5)?;
    w.ue(0)?; // pic_parameter_set_id
    w.ue(0)?; // seq_parameter_set_id
    w.bit(info.entropy_coding_mode_flag)?;
    w.bit(info.pic_order_present_flag)?;
    w.ue(0)?; // num_slice_groups_minus1
    w.ue(info.num_ref_idx_l0_active_minus1)?;
    w.ue(info.num_ref_idx_l1_active_minus1)?;
    w.bit(info.weighted_pred_flag)?;
    w.u(info.weighted_bipred_idc, 2)?;
    w.se(info.pic_init_qp_minus26)?;
    w.se(0)?; // pic_init_qs_minus26
    w.se(info.chroma_qp_index_offset)?;
    w.bit(info.deblocking_filter_control_present_flag)?;
    w.bit(info.constrained_intra_pred_flag)?;
    w.bit(info.redundant_pic_cnt_present_flag)?;
    w.bit(info.transform_8x8_mode_flag)?;
    w.bit(info.scaling_matrix_present)?;
    if info.scaling_matrix_present {
        for list in &info.scaling_lists_4x4 {
            w.bit(true)?;
            scaling_list(&mut w, list, &ZIGZAG_SCAN)?;
        }
        if info.transform_8x8_mode_flag {
            for list in &info.scaling_lists_8x8 {
                w.bit(true)?;
                scaling_list(&mut w, list, &ZIGZAG_DIRECT)?;
            }
        }
    }
    w.se(info.second_chroma_qp_index_offset)?;
    w.end()?;

    Ok(w.buffer[..w.offset].to_vec())
}

/// One FFmpeg H.264 context, reopened whenever the requested output size
/// changes.
#[derive(Default)]
pub struct H264Decoder {
    context: Option<Context>,
    requested_size: (i32, i32),
}

impl H264Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Name of the FFmpeg decoder in use (`h264` for the native one), once a
    /// decode has opened it.
    pub fn decoder_name(&self) -> Option<&str> {
        self.context.as_ref().map(Context::decoder_name)
    }

    /// Decodes one picture into `output`. `Ok(true)` when a frame was
    /// produced; `Ok(false)` when FFmpeg returned no frame or an error. `Err`
    /// when FFmpeg or its H.264 decoder is unavailable, the parameter sets
    /// overflow the work buffer or the frame has an unsupported layout.
    pub fn decode(
        &mut self,
        info: &H264PictureInfo,
        output: &mut Surface,
        bitstream: &[u8],
    ) -> Result<bool, CodecError> {
        let packet = self.prepare(
            info,
            (output.requested_width(), output.requested_height()),
            bitstream,
        )?;
        let context = match &mut self.context {
            Some(context) => context,
            empty => empty.insert(Context::open(Codec::H264)?),
        };
        Ok(context.decode_frame(output, &packet)? == 0)
    }

    /// Resets the context on a size change and builds the packet: the
    /// parameter sets followed by the guest bitstream.
    fn prepare(
        &mut self,
        info: &H264PictureInfo,
        requested_size: (i32, i32),
        bitstream: &[u8],
    ) -> Result<Vec<u8>, CodecError> {
        if requested_size != self.requested_size {
            self.context = None;
            self.requested_size = requested_size;
        }
        let mut packet = parameter_sets(info)?;
        packet.extend_from_slice(bitstream);
        Ok(packet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixture::{guest_bytes, packet_summary, records, seeded};

    #[test]
    fn guest_size_matches_the_recording() {
        let sizes = records().next().unwrap();
        assert_eq!(sizes["h264"], H264GuestPictureInfo::SIZE as u64);
    }

    #[test]
    fn packets_match_the_recording() {
        let mut steps = 0;
        for record in records().filter(|r| r["codec"] == "h264") {
            let id = record["id"].as_str().unwrap();
            let mut decoder = H264Decoder::new();
            let mut reopened_expected = Vec::new();
            let mut reopened = Vec::new();
            for (index, step) in record["steps"].as_array().unwrap().iter().enumerate() {
                let bytes = guest_bytes::<{ H264GuestPictureInfo::SIZE }>(step);
                let guest = H264GuestPictureInfo::from_bytes(&bytes);
                let fields: Vec<u64> = [
                    guest.bitstream_size,
                    guest.pic_width_in_mbs,
                    guest.pic_height_in_mbs,
                    guest.output_surface_index(),
                    guest.luma_frame_offset,
                    guest.luma_top_field_offset,
                    guest.luma_bottom_field_offset,
                    guest.chroma_frame_offset,
                    guest.chroma_top_field_offset,
                    guest.chroma_bottom_field_offset,
                ]
                .map(u64::from)
                .to_vec();
                let expected: Vec<u64> = step["fields"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                assert_eq!(fields, expected, "{id}/{index} fields");

                let info = guest.convert();
                let headers = match parameter_sets(&info) {
                    Ok(bytes) => bytes.iter().map(|b| format!("{b:02x}")).collect(),
                    Err(CodecError::ParameterSetOverflow) => {
                        "fault:IndexOutOfRangeException".to_string()
                    }
                    Err(other) => panic!("{id}/{index}: {other}"),
                };
                assert_eq!(headers, step["headers"].as_str().unwrap(), "{id}/{index}");

                let bitstream = seeded(
                    step["bitstream_seed"].as_u64().unwrap(),
                    step["bitstream_len"].as_u64().unwrap() as usize,
                );
                let size = (
                    step["width"].as_i64().unwrap() as i32,
                    step["height"].as_i64().unwrap() as i32,
                );
                let before = decoder.requested_size;
                let packet = match decoder.prepare(&info, size, &bitstream) {
                    Ok(packet) => packet_summary(&packet),
                    Err(_) => "fault:IndexOutOfRangeException".to_string(),
                };
                assert_eq!(packet, step["packet"].as_str().unwrap(), "{id}/{index}");
                reopened.push(before != decoder.requested_size);
                reopened_expected.push(step["reopened"].as_bool().unwrap());
                steps += 1;
            }
            assert_eq!(reopened, reopened_expected, "{id} context resets");
        }
        assert_eq!(steps, 80);
    }
}
