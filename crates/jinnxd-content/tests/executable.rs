use std::mem::discriminant;

use ruzstd::decoding::errors::FrameDecoderError;

use jinnxd_content::{
    ContentError,
    SegmentKind::{Data, Ro, Text},
    ZbicError, parse_nro, parse_nso,
};

fn word(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn nro() -> Vec<u8> {
    let mut bytes = vec![0xee; 0xb0];
    bytes[0x10..0x14].copy_from_slice(b"NRO0");
    word(&mut bytes, 4, 0x84);
    word(&mut bytes, 0x18, 0xb0);
    for (header, offset, size) in [(0x20, 0x80, 4), (0x28, 0x90, 3), (0x30, 0xa0, 2)] {
        word(&mut bytes, header, offset);
        word(&mut bytes, header + 4, size);
    }
    word(&mut bytes, 0x38, 6);
    bytes[0x40..0x60].fill(0x42);
    bytes[0x80..0x84].copy_from_slice(b"TEXT");
    bytes[0x90..0x93].copy_from_slice(b"RO!");
    bytes[0xa0..0xa2].copy_from_slice(b"RW");
    bytes
}
fn nso() -> Vec<u8> {
    let mut bytes = vec![0; 0x109];
    bytes[..4].copy_from_slice(b"NSO0");
    for (header, file, memory, size) in [
        (0x10, 0x100, 0x10, 4),
        (0x20, 0x104, 0x20, 3),
        (0x30, 0x107, 0x30, 2),
    ] {
        word(&mut bytes, header, file);
        word(&mut bytes, header + 4, memory);
        word(&mut bytes, header + 8, size);
    }
    word(&mut bytes, 0x3c, 6);
    bytes[0x40..0x60].fill(0x42);
    // Uncompressed NSOs do not use these sizes.
    bytes[0x60..0x6c].fill(0xff);
    bytes[0x100..].copy_from_slice(b"TEXTRO!RW");
    bytes
}
#[test]
fn nro_preserves_segments_metadata_and_zero_filled_gaps() {
    let mut image = parse_nro(&nro(), 0xb0).unwrap();
    assert_eq!(image.segment(Text).memory_offset, 0x80);
    assert_eq!(image.segment(Text).data, b"TEXT");
    assert_eq!(image.segment(Ro).data, b"RO!");
    assert_eq!(image.segment(Data).data, b"RW");
    assert_eq!(image.program().len(), 0xb0);
    assert!(image.program()[..0x80].iter().all(|&b| b == 0));
    assert!(image.program()[0xa2..].iter().all(|&b| b == 0));
    assert_eq!(image.bss_range(), 0xa2..0xa8);
    assert_eq!(image.build_id(), &[0x42; 32]);
    assert_eq!(image.mod0_offset(), Some(0x84));
    image.program_mut()[0x80] = b'B';
    assert_eq!(image.segment(Text).data, b"BEXT");
}

#[test]
fn nro_reader_limits_reads_to_headers_and_segments() {
    use jinnxd_content::{NroAssetType, NroReader, xci::FileRange};
    use std::io::{self, Cursor, Read, Seek, SeekFrom};
    struct Observed {
        source: Cursor<Vec<u8>>,
        reads: Vec<std::ops::Range<u64>>,
    }
    impl Read for Observed {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            let start = self.source.position();
            let count = self.source.read(bytes)?;
            self.reads.push(start..start + count as u64);
            Ok(count)
        }
    }
    impl Seek for Observed {
        fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
            self.source.seek(from)
        }
    }
    let mut bytes = nro();
    let mut aset = [0; 0x38];
    aset[..4].copy_from_slice(b"ASET");
    aset[0x28..0x30].copy_from_slice(&0x38u64.to_le_bytes());
    aset[0x30..0x38].copy_from_slice(&4u64.to_le_bytes());
    bytes.extend(aset);
    bytes.extend(b"ROM!");
    let length = bytes.len() as u64;
    let mut envelope = vec![0xdd; 23];
    envelope.extend(bytes);
    envelope.extend([0xdd; 7]);
    let mut observed = Observed {
        source: Cursor::new(envelope),
        reads: Vec::new(),
    };
    {
        let source = FileRange::new(&mut observed, 23, length).unwrap();
        let mut reader = NroReader::open(source).unwrap();
        let image = reader.read_image(0xb0).unwrap();
        assert_eq!(image.segment(Text).data, b"TEXT");
        assert_eq!(image.segment(Ro).data, b"RO!");
        assert_eq!(image.segment(Data).data, b"RW");
        assert_eq!(image.bss_range(), 0xa2..0xa8);
        assert!(image.program()[..0x80].iter().all(|b| *b == 0));
        let assets = reader.assets().unwrap().unwrap();
        assert_eq!(assets.section(NroAssetType::RomFs), 0xe8..0xec);
    }
    assert_eq!(
        observed.reads,
        [23..151, 151..155, 167..170, 183..185, 199..255]
    );
}

#[test]
fn nro_reader_checks_layout_before_allocation_and_assets() {
    use jinnxd_content::{NroReadError, NroReader};
    use std::io::Cursor;
    for (field, value, error) in [
        (0x18, 0xb1, ContentError::Truncated),
        (0x20, 0xaf, ContentError::InvalidLayout),
        (0x20, u32::MAX, ContentError::SizeOverflow),
        (0x38, u32::MAX, ContentError::SizeOverflow),
        (0x28, 0x81, ContentError::InvalidLayout),
    ] {
        let mut bytes = nro();
        word(&mut bytes, field, value);
        let result = NroReader::open(Cursor::new(bytes)).and_then(|mut r| r.read_image(1));
        assert!(
            matches!(result, Err(NroReadError::Content(found)) if discriminant(&found) == discriminant(&error))
        );
    }
    let mut bytes = nro();
    bytes.extend([0; 0x38]);
    let mut reader = NroReader::open(Cursor::new(bytes)).unwrap();
    assert!(reader.read_image(0xb0).is_ok());
    assert!(matches!(
        reader.assets(),
        Err(NroReadError::Content(ContentError::InvalidMagic))
    ));
    assert!(matches!(
        reader.read_image(1),
        Err(NroReadError::Content(ContentError::ImageTooLarge))
    ));
}

#[test]
fn nro_reader_preserves_fragmented_reads_and_source_errors() {
    use jinnxd_content::{NroReadError, NroReader};
    use std::io::{self, Cursor, Read, Seek, SeekFrom};
    struct Fragmented {
        source: Cursor<Vec<u8>>,
        fail_at: Option<u64>,
        interrupt: bool,
    }
    impl Read for Fragmented {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            if self.interrupt {
                self.interrupt = false;
                return Err(io::ErrorKind::Interrupted.into());
            }
            if self.fail_at == Some(self.source.position()) {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            let length = bytes.len().min(3);
            self.source.read(&mut bytes[..length])
        }
    }
    impl Seek for Fragmented {
        fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
            self.source.seek(from)
        }
    }
    let source = || Fragmented {
        source: Cursor::new(nro()),
        fail_at: None,
        interrupt: true,
    };
    let mut reader = NroReader::open(source()).unwrap();
    assert_eq!(reader.read_image(0xb0).unwrap().segment(Text).data, b"TEXT");
    let mut reader = NroReader::open(Fragmented {
        fail_at: Some(0x90),
        ..source()
    })
    .unwrap();
    assert!(
        matches!(reader.read_image(0xb0), Err(NroReadError::Io(e)) if e.kind() == io::ErrorKind::PermissionDenied)
    );
    let mut source = source();
    source.source.get_mut().truncate(0xa1);
    // A declared prefix longer than the source wins before any allocation.
    assert!(matches!(
        NroReader::open(source),
        Err(NroReadError::Content(ContentError::Truncated))
    ));
}
#[test]
fn nso_uses_memory_offsets_and_uncompressed_sizes() {
    let image = parse_nso(&nso(), 0x32).unwrap();
    assert_eq!(image.segment(Text).memory_offset, 0x10);
    assert_eq!(image.segment(Text).data, b"TEXT");
    assert_eq!(image.segment(Ro).memory_offset, 0x20);
    assert_eq!(image.segment(Ro).data, b"RO!");
    assert_eq!(image.segment(Data).memory_offset, 0x30);
    assert_eq!(image.segment(Data).data, b"RW");
    assert_eq!(image.program().len(), 0x32);
    assert!(image.program()[..0x10].iter().all(|&b| b == 0));
    assert_eq!(image.bss_range(), 0x32..0x38);
    assert_eq!(image.build_id(), &[0x42; 32]);
    assert_eq!(image.mod0_offset(), None);
}
#[test]
fn header_truncations_and_bad_magic_are_errors() {
    for length in 0..0x80 {
        assert!(parse_nro(&nro()[..length], 1024).is_err());
    }
    for length in 0..0x100 {
        assert!(parse_nso(&nso()[..length], 1024).is_err());
    }
    let mut a = nro();
    a[0x10] = 0;
    assert!(matches!(
        parse_nro(&a, 1024).unwrap_err(),
        ContentError::InvalidMagic
    ));
    let mut b = nso();
    b[0] = 0;
    assert!(matches!(
        parse_nso(&b, 1024).unwrap_err(),
        ContentError::InvalidMagic
    ));
}
#[test]
fn rejects_out_of_bounds_and_overflowing_ranges() {
    for (field, value, error) in [
        (0x18, 0xb1, ContentError::Truncated),
        (0x18, 0x7f, ContentError::InvalidLayout),
        (0x20, 0xaf, ContentError::InvalidLayout),
        (0x20, u32::MAX, ContentError::SizeOverflow),
        (0x38, u32::MAX, ContentError::SizeOverflow),
        (0x28, 0x81, ContentError::InvalidLayout),
    ] {
        let mut bytes = nro();
        word(&mut bytes, field, value);
        assert_eq!(
            discriminant(&parse_nro(&bytes, 1024).unwrap_err()),
            discriminant(&error),
            "field {field:x}"
        );
    }
    for (field, value, error) in [
        (0x10, 0x108, ContentError::Truncated),
        (0x10, u32::MAX, ContentError::SizeOverflow),
        (0x14, u32::MAX, ContentError::SizeOverflow),
        (0x3c, u32::MAX, ContentError::SizeOverflow),
        (0x14, 0x31, ContentError::InvalidLayout),
        (0x24, 0x11, ContentError::InvalidLayout),
    ] {
        let mut bytes = nso();
        word(&mut bytes, field, value);
        assert_eq!(
            discriminant(&parse_nso(&bytes, 1024).unwrap_err()),
            discriminant(&error),
            "field {field:x}"
        );
    }
}
#[test]
fn allocation_limit_is_independent_of_bss() {
    assert!(matches!(
        parse_nro(&nro(), 0xaf).unwrap_err(),
        ContentError::ImageTooLarge
    ));
    assert!(matches!(
        parse_nso(&nso(), 0x31).unwrap_err(),
        ContentError::ImageTooLarge
    ));
    let mut bytes = nso();
    word(&mut bytes, 0x3c, 0x100000);
    assert_eq!(parse_nso(&bytes, 0x32).unwrap().bss_range(), 0x32..0x100032);
    word(&mut bytes, 0x34, 0x7ffff000);
    assert!(matches!(
        parse_nso(&bytes, 1024).unwrap_err(),
        ContentError::ImageTooLarge
    ));
}
#[test]
fn empty_segments_and_nro_trailers_do_not_change_image() {
    let mut bytes = nro();
    bytes.extend_from_slice(b"unparsed container trailer");
    assert_eq!(parse_nro(&bytes, 1024).unwrap().program().len(), 0xb0);
    for (mut bytes, parser, sizes) in [
        (
            nro(),
            parse_nro as fn(&[u8], u32) -> Result<jinnxd_content::ExecutableImage, ContentError>,
            [0x24, 0x2c, 0x34],
        ),
        (
            nso(),
            parse_nso as fn(&[u8], u32) -> Result<jinnxd_content::ExecutableImage, ContentError>,
            [0x18, 0x28, 0x38],
        ),
    ] {
        for size in sizes {
            word(&mut bytes, size, 0);
        }
        let image = parser(&bytes, 1024).unwrap();
        for kind in [Text, Ro, Data] {
            assert!(image.segment(kind).data.is_empty());
        }
    }
}

const BLOCK: &[u8] = &[0x1f, b'A', 1, 0, 0, 0x50, b'B', b'C', b'D', b'E', b'F'];
const DECODED: &[u8] = b"AAAAAAAAAAAAAAAAAAAABCDEF";
fn compressed_nso(compression: u32, hashes: u32) -> Vec<u8> {
    nso_with_compressed_segments(compression, hashes, BLOCK)
}
fn nso_with_compressed_segments(compression: u32, hashes: u32, compressed: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(b"NSO0");
    word(&mut bytes, 0x0c, compression | hashes << 3);
    for i in 0..3 {
        let payload = if compression & (1 << i) != 0 {
            compressed
        } else {
            DECODED
        };
        let file_offset = bytes.len() as u32;
        word(&mut bytes, 0x10 + i * 0x10, file_offset);
        word(&mut bytes, 0x14 + i * 0x10, i as u32 * 0x40);
        word(&mut bytes, 0x18 + i * 0x10, 25);
        word(&mut bytes, 0x60 + i * 4, payload.len() as u32);
        bytes.extend_from_slice(payload);
    }
    bytes
}
#[test]
fn raw_lz4_overlap_decodes_with_independent_segment_flags() {
    for mask in 0..8 {
        let image = parse_nso(&compressed_nso(mask, 0), 1024).unwrap();
        for kind in [Text, Ro, Data] {
            assert_eq!(image.segment(kind).data, DECODED);
        }
    }
}
/// Flag that selects ZBIC instead of LZ4 for the compressed segments.
const ZBIC: u32 = 0x80;
/// A ZBIC frame holding one RLE block: single segment, content size 25, the
/// block repeats `A` 25 times.
const ZBIC_FRAME: &[u8] = &[b'Z', b'B', b'I', b'C', 0x20, 25, 0xcb, 0, 0, b'A'];
#[test]
fn zbic_segments_decode_and_report_frame_errors() {
    let image = parse_nso(&nso_with_compressed_segments(ZBIC | 5, 0, ZBIC_FRAME), 1024).unwrap();
    assert_eq!(image.segment(Text).data, [b'A'; 25]);
    assert_eq!(image.segment(Ro).data, DECODED);
    assert_eq!(image.segment(Data).data, [b'A'; 25]);
    let zbic_error =
        |frame: &[u8]| match parse_nso(&nso_with_compressed_segments(ZBIC | 1, 0, frame), 1024) {
            Err(ContentError::Zbic(Text, error)) => error,
            other => panic!("expected a text segment ZBIC error, got {other:?}"),
        };
    let mut short = ZBIC_FRAME.to_vec();
    short[5] = 24;
    assert!(matches!(
        zbic_error(&short),
        ZbicError::ContentSize {
            declared: 24,
            segment: 25
        }
    ));
    let mut zstd_magic = ZBIC_FRAME.to_vec();
    zstd_magic[..4].copy_from_slice(&[0x28, 0xb5, 0x2f, 0xfd]);
    assert!(matches!(zbic_error(&zstd_magic), ZbicError::Frame(_)));
    let mut trailing = ZBIC_FRAME.to_vec();
    trailing.push(0);
    assert!(matches!(
        zbic_error(&trailing),
        ZbicError::TrailingInput { bytes: 1 }
    ));
    let mut with_dictionary = ZBIC_FRAME.to_vec();
    with_dictionary[4] |= 0x01;
    with_dictionary.insert(5, 7);
    assert!(matches!(
        zbic_error(&with_dictionary),
        ZbicError::Frame(FrameDecoderError::UnsupportedDictionary { dict_id: 7 })
    ));
    // The same frame with the checksum flag and a stored checksum of zero.
    let mut checksummed = ZBIC_FRAME.to_vec();
    checksummed[4] |= 0x04;
    checksummed.extend([0; 4]);
    assert!(matches!(
        zbic_error(&checksummed),
        ZbicError::Checksum { stored: 0, .. }
    ));
}
#[test]
fn hashes_are_checked_only_when_flagged_and_after_decompression() {
    // SHA-256 known vector computed independently with Python hashlib.
    let hash = hex("fb9cef8038f165a4e19f6247c25b44a199f6b7ce7d26630f256708be166fe17d");
    for compressed in [0, 7] {
        for mask in 0..8 {
            let mut bytes = compressed_nso(compressed, mask);
            for i in 0..3 {
                bytes[0xa0 + i * 32..0xc0 + i * 32].copy_from_slice(&hash);
            }
            assert!(parse_nso(&bytes, 1024).is_ok());
            for (i, kind) in [Text, Ro, Data].into_iter().enumerate() {
                bytes[0xa0 + i * 32] ^= 1;
                let result = parse_nso(&bytes, 1024);
                if mask & (1 << i) != 0 {
                    assert!(
                        matches!(result, Err(ContentError::HashMismatch(found)) if found == kind)
                    );
                } else {
                    assert!(result.is_ok());
                }
                bytes[0xa0 + i * 32] ^= 1;
            }
        }
    }
}
fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}
#[test]
fn malformed_compressed_input_and_decoded_size_are_errors() {
    for payload in [
        &[0xf0][..],                  // missing literal length extension
        &[0, 0, 0][..],               // invalid zero match distance
        &[0, 1, 0][..],               // match before start of output
        &[0x10, b'A'][..],            // only one byte of the declared 25
        &[0x1f, b'A', 1, 0, 100][..], // match exceeds destination
    ] {
        let mut bytes = compressed_nso(1, 0);
        word(&mut bytes, 0x60, payload.len() as u32);
        bytes[0x100..0x100 + payload.len()].copy_from_slice(payload);
        assert!(matches!(
            parse_nso(&bytes, 1024).unwrap_err(),
            ContentError::InvalidCompression
        ));
    }
    let mut bytes = compressed_nso(1, 0);
    word(&mut bytes, 0x60, 26);
    assert!(matches!(
        parse_nso(&bytes, 1024).unwrap_err(),
        ContentError::InvalidCompression
    ));
    let mut bytes = compressed_nso(4, 0);
    bytes.pop();
    assert!(matches!(
        parse_nso(&bytes, 1024).unwrap_err(),
        ContentError::Truncated
    ));
}

#[test]
fn nro_text_accepts_headers_and_nso_accepts_reordered_segments() {
    let mut bytes = nro();
    word(&mut bytes, 0x20, 0);
    word(&mut bytes, 0x24, 0x84);
    let image = parse_nro(&bytes, 1024).unwrap();
    assert_eq!(&image.segment(Text).data[0x10..0x14], b"NRO0");
    assert_eq!(&image.segment(Text).data[0x80..], b"TEXT");
    let mut bytes = nso();
    word(&mut bytes, 0x14, 0x20);
    word(&mut bytes, 0x24, 0x10);
    let image = parse_nso(&bytes, 1024).unwrap();
    assert_eq!(image.segment(Text).data, b"TEXT");
    assert_eq!(image.segment(Ro).data, b"RO!");
}
