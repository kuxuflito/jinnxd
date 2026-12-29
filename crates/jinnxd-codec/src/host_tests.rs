//! Decoding through the host's FFmpeg libraries, checked against the `ffmpeg`
//! command-line tool. Ignored by default: they need FFmpeg 5-9 libraries and
//! the CLI with the libvpx and libopenh264 encoders.

use crate::{
    CodecError, FrameCodec, FrameDecoder, FrameField, H264Decoder, H264PictureInfo, Received, Sent,
    Surface, Vp8Decoder, Vp8PictureInfo,
};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

fn sample_dir() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/codec-samples");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn ffmpeg(args: &[&str]) {
    let status = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error"])
        .args(args)
        .status()
        .expect("ffmpeg CLI");
    assert!(status.success(), "ffmpeg {args:?}");
}

/// A VP8 clip with hidden alternate reference frames, its IVF frames and the
/// CLI's decoded 4:2:0 output.
pub(crate) fn vp8_sample() -> (Vec<Vec<u8>>, Vec<u8>, (usize, usize)) {
    two_pass_sample("libvpx", "vp8")
}

/// A clip from the two-pass encoder `encoder` (libvpx or libaom) with hidden
/// alternate reference frames, its IVF frames and the CLI's decoded 4:2:0
/// output.
fn two_pass_sample(encoder: &str, name: &str) -> (Vec<Vec<u8>>, Vec<u8>, (usize, usize)) {
    let dir = sample_dir();
    let ivf = dir.join(format!("{name}.ivf"));
    let yuv = dir.join(format!("{name}.yuv"));
    let size = (90, 62);
    // Alternate reference frames need libvpx's two-pass mode.
    let log = dir.join(format!("{name}-pass"));
    for (pass, output) in [("1", "-"), ("2", ivf.to_str().unwrap())] {
        let format = if pass == "1" { "null" } else { "ivf" };
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=90x62:rate=10",
            "-frames:v",
            "16",
            "-c:v",
            encoder,
            "-auto-alt-ref",
            "1",
            "-lag-in-frames",
            "8",
            "-g",
            "8",
            "-b:v",
            "300k",
            "-pass",
            pass,
            "-passlogfile",
            log.to_str().unwrap(),
            "-f",
            format,
            output,
        ]);
    }
    ffmpeg(&[
        "-i",
        ivf.to_str().unwrap(),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        yuv.to_str().unwrap(),
    ]);
    let data = std::fs::read(&ivf).unwrap();
    let header = usize::from(u16::from_le_bytes([data[6], data[7]]));
    let mut frames = Vec::new();
    let mut offset = header;
    while offset + 12 <= data.len() {
        let length = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
        frames.push(data[offset + 12..offset + 12 + length].to_vec());
        offset += 12 + length;
    }
    (frames, std::fs::read(&yuv).unwrap(), size)
}

/// An all-intra H.264 clip from the libopenh264 encoder, split into access
/// units without the encoder's parameter sets, and the CLI's decoded output.
/// The stream's SPS and PPS correspond to [`h264_sample_info`].
pub(crate) fn h264_sample() -> (Vec<Vec<u8>>, Vec<u8>, (usize, usize)) {
    let dir = sample_dir();
    let stream = dir.join("intra.h264");
    let yuv = dir.join("intra.yuv");
    let size = (96, 64);
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=96x64:rate=10",
        "-frames:v",
        "6",
        "-c:v",
        "libopenh264",
        "-g",
        "1",
        "-threads",
        "1",
        "-f",
        "h264",
        stream.to_str().unwrap(),
    ]);
    ffmpeg(&[
        "-i",
        stream.to_str().unwrap(),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        yuv.to_str().unwrap(),
    ]);
    (
        access_units(&std::fs::read(&stream).unwrap()),
        std::fs::read(&yuv).unwrap(),
        size,
    )
}

/// A libx264 clip with B-frames (decode order differs from display order),
/// split into access units without the encoder's parameter sets, and the
/// guest parameters matching them. Needs an FFmpeg build with libx264.
pub(crate) fn x264_sample() -> (Vec<Vec<u8>>, H264PictureInfo) {
    let stream = sample_dir().join("bframes.h264");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=96x64:rate=10",
        "-frames:v",
        "12",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-bf",
        "2",
        "-refs",
        "2",
        "-g",
        "12",
        "-x264-params",
        "cabac=1:weightp=0:8x8dct=1:scenecut=0:b-pyramid=0",
        "-threads",
        "1",
        "-f",
        "h264",
        stream.to_str().unwrap(),
    ]);
    let info = H264PictureInfo {
        log2_max_frame_num_minus4: 0,
        pic_order_cnt_type: 0,
        log2_max_pic_order_cnt_lsb_minus4: 1,
        direct_8x8_inference_flag: true,
        entropy_coding_mode_flag: true,
        num_ref_idx_l0_active_minus1: 1,
        weighted_bipred_idc: 2,
        pic_init_qp_minus26: -3,
        chroma_qp_index_offset: -2,
        second_chroma_qp_index_offset: -2,
        transform_8x8_mode_flag: true,
        ..h264_sample_info()
    };
    (access_units(&std::fs::read(&stream).unwrap()), info)
}

/// Splits an Annex B stream before each slice that starts a picture
/// (`first_mb_in_slice` 0), keeping the parameter sets with the next picture.
fn access_units(stream: &[u8]) -> Vec<Vec<u8>> {
    let starts: Vec<usize> = (0..stream.len().saturating_sub(3))
        .filter(|&i| stream[i..i + 3] == [0, 0, 1])
        .map(|i| {
            if i > 0 && stream[i - 1] == 0 {
                i - 1
            } else {
                i
            }
        })
        .collect();
    let mut units: Vec<Vec<u8>> = Vec::new();
    let mut pending = Vec::new();
    let mut has_slice = false;
    for (index, &start) in starts.iter().enumerate() {
        let end = starts.get(index + 1).copied().unwrap_or(stream.len());
        let nal = &stream[start..end];
        let header = nal.iter().position(|&b| b == 1).unwrap() + 1;
        let kind = nal[header] & 0x1f;
        let first_slice = matches!(kind, 1 | 5) && nal[header + 1] & 0x80 != 0;
        if first_slice && has_slice {
            units.push(std::mem::take(&mut pending));
            has_slice = false;
        }
        if !matches!(kind, 7 | 8) {
            pending.extend_from_slice(nal);
        }
        has_slice |= matches!(kind, 1 | 5);
    }
    units.push(pending);
    units
}

/// The visible part of the planes, as the CLI writes them.
pub(crate) fn cropped(surface: &Surface) -> Vec<u8> {
    let mut out = Vec::new();
    let (w, h, s) = (
        surface.width() as usize,
        surface.height() as usize,
        surface.stride() as usize,
    );
    for row in 0..h {
        out.extend_from_slice(&surface.y_plane()[row * s..][..w]);
    }
    let (uw, uh, us) = (
        surface.uv_width() as usize,
        surface.uv_height() as usize,
        surface.uv_stride() as usize,
    );
    for plane in [surface.u_plane(), surface.v_plane()] {
        for row in 0..uh {
            out.extend_from_slice(&plane[row * us..][..uw]);
        }
    }
    out
}

/// The VP8 frame tag and key frame header, as NVDEC parses them for the guest.
pub(crate) fn vp8_split(frame: &[u8]) -> (Vp8PictureInfo, bool, &[u8]) {
    let key_frame = frame[0] & 1 == 0;
    let tag = u32::from(frame[0]) | u32::from(frame[1]) << 8 | u32::from(frame[2]) << 16;
    let (width, height) = if key_frame {
        (
            u16::from_le_bytes([frame[6], frame[7]]) & 0x3fff,
            u16::from_le_bytes([frame[8], frame[9]]) & 0x3fff,
        )
    } else {
        (0, 0)
    };
    let info = Vp8PictureInfo {
        key_frame,
        first_part_size: tag >> 5,
        version: u32::from(frame[0] >> 1) & 7,
        frame_width: width,
        frame_height: height,
    };
    let shown = frame[0] & 0x10 != 0;
    (info, shown, &frame[if key_frame { 10 } else { 3 }..])
}

/// The parameters of the libopenh264 sample, as a guest would set them
/// (the guest conversion always marks a scaling matrix present; flat lists
/// equal none).
pub(crate) fn h264_sample_info() -> H264PictureInfo {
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

#[test]
#[ignore = "needs the host's FFmpeg libraries and ffmpeg CLI"]
fn vp8_frames_match_the_cli() {
    log::set_logger(&ERRORS).expect("one logger per test process");
    log::set_max_level(log::LevelFilter::Error);
    let (frames, reference, (width, height)) = vp8_sample();
    let frame_size = width * height + 2 * width.div_ceil(2) * height.div_ceil(2);
    let mut decoder = Vp8Decoder::new();
    let mut surface = Surface::new(width as i32, height as i32);
    let mut shown_frames = 0;
    let mut hidden_frames = 0;
    for frame in &frames {
        let (mut info, shown, bitstream) = vp8_split(frame);
        if !info.key_frame {
            info.frame_width = width as u16;
            info.frame_height = height as u16;
        }
        // The rebuilt header marks every frame shown, so hidden ones decode to
        // a picture too.
        assert_eq!(decoder.decode(&info, &mut surface, bitstream), Ok(true));
        assert_eq!(
            (surface.width(), surface.height()),
            (width as i32, height as i32)
        );
        assert_eq!(surface.field(), FrameField::Progressive);
        if shown {
            let expected = &reference[shown_frames * frame_size..][..frame_size];
            assert!(cropped(&surface) == expected, "frame {shown_frames}");
            shown_frames += 1;
        } else {
            hidden_frames += 1;
        }
    }
    assert_eq!(decoder.decoder_name(), Some("vp8"));
    assert_eq!(shown_frames * frame_size, reference.len());
    assert!(hidden_frames > 0, "the sample has no hidden frames");

    // A key frame whose first partition is missing: FFmpeg's error is no frame.
    let info = Vp8PictureInfo {
        key_frame: true,
        first_part_size: 100,
        version: 0,
        frame_width: 64,
        frame_height: 64,
    };
    assert_eq!(decoder.decode(&info, &mut surface, &[]), Ok(false));
    assert!(surface.y_plane().is_empty());
    assert_eq!(surface.width(), 0);
    assert!(*ERRORS.0.lock().unwrap() > 0, "FFmpeg errors reach the log");
}

/// Counts error events of FFmpeg's log class.
struct ErrorCount(Mutex<usize>);

static ERRORS: ErrorCount = ErrorCount(Mutex::new(0));

impl log::Log for ErrorCount {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.target() == "FFmpeg" && metadata.level() == log::Level::Error
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            *self.0.lock().unwrap() += 1;
        }
    }

    fn flush(&self) {}
}

/// Each IVF frame is a whole frame: for VP9 possibly a superframe that
/// packs a hidden alternate reference before the shown frame, for AV1 a
/// temporal unit. Decoding ahead gives the CLI's pictures in order, each with
/// the timestamp of the frame that showed it; the end of the stream drains
/// the pictures held back, a reset drops them, and a single frame's picture
/// is taken without more input.
#[test]
#[ignore = "needs the host's FFmpeg libraries with libdav1d and ffmpeg CLI with libaom"]
fn whole_frames_decode_ahead_like_the_cli() {
    for (codec, encoder, name) in [
        (FrameCodec::Vp8, "libvpx", "vp8-whole"),
        (FrameCodec::Vp9, "libvpx-vp9", "vp9"),
        (FrameCodec::Av1, "libaom-av1", "av1"),
    ] {
        let (frames, reference, (width, height)) = two_pass_sample(encoder, name);
        let frame_size = width * height + 2 * width.div_ceil(2) * height.div_ceil(2);
        let timestamp = |index: usize| 1000 + 7 * index as i64;
        // A VP8 frame without the show bit is hidden; the other codecs show
        // one picture per frame.
        let expected: Vec<i64> = (0..frames.len())
            .filter(|&index| codec != FrameCodec::Vp8 || frames[index][0] & 0x10 != 0)
            .map(timestamp)
            .collect();
        assert_eq!(expected.len() * frame_size, reference.len(), "{codec:?}");
        let mut decoder = FrameDecoder::open(codec).unwrap();
        let mut pictures = Pictures {
            surface: Surface::new(width as i32, height as i32),
            shown: Vec::new(),
            reference: &reference,
            frame_size,
        };
        // A reset after three frames drops the pictures held back.
        for (index, frame) in frames.iter().enumerate().take(3) {
            pictures.send(&mut decoder, frame, timestamp(index));
        }
        decoder.reset();
        pictures.shown.clear();
        let held = decoder.receive_held(&mut pictures.surface);
        assert_eq!(held, Ok(Received::NeedsInput), "{codec:?}");
        for (index, frame) in frames.iter().enumerate() {
            pictures.send(&mut decoder, frame, timestamp(index));
        }
        decoder.end_stream().unwrap();
        assert_eq!(pictures.drain(&mut decoder), Received::Ended);
        assert_eq!(pictures.shown, expected, "{codec:?}");
        // After the end, a new stream's first frame shows its picture
        // without another frame or the end of the stream.
        pictures.shown.clear();
        pictures.send(&mut decoder, &frames[0], timestamp(0));
        if pictures.shown.is_empty() {
            let held = decoder.receive_held(&mut pictures.surface).unwrap();
            pictures.check(held);
        }
        assert_eq!(pictures.shown, [timestamp(0)], "{codec:?}");
        decoder.end_stream().unwrap();
        assert_eq!(pictures.drain(&mut decoder), Received::Ended);
    }
}

/// The pictures of a whole-frame stream, checked against the CLI's.
struct Pictures<'a> {
    surface: Surface,
    /// The timestamps of the pictures received, in order.
    shown: Vec<i64>,
    reference: &'a [u8],
    frame_size: usize,
}

impl Pictures<'_> {
    /// Checks a received picture against the CLI's next one.
    fn check(&mut self, received: Received) {
        if let Received::Picture(time) = received {
            let index = self.shown.len();
            let expected = &self.reference[index * self.frame_size..][..self.frame_size];
            assert!(cropped(&self.surface) == expected, "picture {index}");
            self.shown.push(time.expect("timestamp"));
        }
    }

    /// One receive, as the decoder takes after each frame sent.
    fn receive(&mut self, decoder: &mut FrameDecoder) -> Received {
        let received = decoder.receive(&mut self.surface).unwrap();
        self.check(received);
        received
    }

    /// Receives after the end of the stream until the decoder has ended.
    fn drain(&mut self, decoder: &mut FrameDecoder) -> Received {
        loop {
            match self.receive(decoder) {
                Received::Picture(_) => {}
                other => return other,
            }
        }
    }

    /// Sends a frame, receiving whatever the decoder holds first, then
    /// receives once.
    fn send(&mut self, decoder: &mut FrameDecoder, frame: &[u8], timestamp: i64) {
        while decoder.send(frame, timestamp).unwrap() == Sent::Full {
            self.receive(decoder);
        }
        let received = self.receive(decoder);
        assert!(
            matches!(received, Received::Picture(_) | Received::NeedsInput),
            "{received:?}"
        );
    }
}

#[test]
#[ignore = "needs the host's FFmpeg libraries and ffmpeg CLI"]
fn h264_frames_match_the_cli() {
    let (units, reference, (width, height)) = h264_sample();
    let frame_size = width * height * 3 / 2;
    let info = h264_sample_info();
    let mut decoder = H264Decoder::new();
    let mut surface = Surface::new(width as i32, height as i32);
    let mut decoded = 0;
    // The units carry slices only, as from a guest: the decoder supplies the
    // parameter sets.
    for unit in &units {
        match decoder.decode(&info, &mut surface, unit) {
            Ok(true) => {
                let expected = &reference[decoded * frame_size..][..frame_size];
                assert!(cropped(&surface) == expected, "frame {decoded}");
                decoded += 1;
            }
            Ok(false) => {}
            Err(CodecError::DecoderUnavailable(_)) => {
                eprintln!("no H.264 decoder in this FFmpeg build");
                return;
            }
            Err(other) => panic!("{other}"),
        }
    }
    eprintln!("H.264 decoder: {:?}", decoder.decoder_name());
    assert_eq!(decoded * frame_size, reference.len());
}
