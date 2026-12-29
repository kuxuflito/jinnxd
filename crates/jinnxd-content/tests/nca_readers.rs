#[path = "support/nca_stream.rs"]
mod stream;
use jinnxd_content::nca::*;
use sha2::{Digest, Sha256};
use std::io::Cursor;
use stream::read_range;

fn put32(b: &mut [u8], offset: usize, value: u32) {
    b[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put64(b: &mut [u8], offset: usize, value: u64) {
    b[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
fn fs_hash(b: &mut [u8]) {
    let hash = Sha256::digest(&b[0x400..0x600]);
    b[0x280..0x2a0].copy_from_slice(&hash);
}
fn fixture(ivfc: bool, depth: usize) -> (Vec<u8>, Vec<u8>, Vec<usize>) {
    fixture_size(ivfc, depth, 1053)
}
fn fixture_size(ivfc: bool, depth: usize, size: usize) -> (Vec<u8>, Vec<u8>, Vec<usize>) {
    fixture_blocks(ivfc, &vec![512; depth], size)
}
fn fixture_blocks(ivfc: bool, blocks: &[usize], size: usize) -> (Vec<u8>, Vec<u8>, Vec<usize>) {
    let depth = blocks.len();
    let payload: Vec<u8> = (0..size)
        .map(|i| (i as u8).wrapping_mul(13).wrapping_add(9))
        .collect();
    let mut levels = vec![payload.clone()];
    for i in (1..depth).rev() {
        let block = blocks[i];
        let hashes = levels
            .last()
            .unwrap()
            .chunks(block)
            .flat_map(|chunk| {
                let mut padded = vec![0; block];
                padded[..chunk.len()].copy_from_slice(chunk);
                Sha256::digest(if ivfc { &padded[..] } else { chunk }).to_vec()
            })
            .collect();
        levels.push(hashes);
    }
    levels.reverse();
    let mut b = vec![0; 0xc00];
    b[0x200..0x204].copy_from_slice(b"NCA3");
    put32(&mut b, 0x240, 6);
    put32(&mut b, 0x400, if ivfc { 0x03000002 } else { 0x02010002 });
    b[0x404] = 1;
    let mut offsets = Vec::new();
    for (i, level) in levels.iter().enumerate() {
        let offset = b.len() - 0xc00;
        offsets.push(b.len());
        b.extend_from_slice(level);
        b.resize(b.len().div_ceil(512) * 512, 0);
        let desc = if ivfc { 0x418 + i * 24 } else { 0x430 + i * 16 };
        put64(&mut b, desc, offset as u64);
        put64(&mut b, desc + 8, level.len() as u64);
        if ivfc {
            put32(&mut b, desc + 16, blocks[i].trailing_zeros());
        }
    }
    if ivfc {
        b[0x408..0x40c].copy_from_slice(b"IVFC");
        put32(&mut b, 0x40c, 0x20000);
        put32(&mut b, 0x410, 32);
        put32(&mut b, 0x414, (depth + 1) as u32);
    } else {
        put32(&mut b, 0x428, 512);
        put32(&mut b, 0x42c, 2);
    }
    let mut padded = vec![0; blocks[0]];
    padded[..levels[0].len()].copy_from_slice(&levels[0]);
    let master = Sha256::digest(if ivfc { &padded[..] } else { &levels[0] });
    let root = if ivfc { 0x4c8 } else { 0x408 };
    b[root..root + 32].copy_from_slice(&master);
    let len = b.len();
    put64(&mut b, 0x208, len as u64);
    put32(&mut b, 0x244, (len / 512) as u32);
    fs_hash(&mut b);
    (b, payload, offsets)
}
fn archive(b: Vec<u8>) -> NcaArchive<Cursor<Vec<u8>>> {
    NcaArchive::open(
        Cursor::new(b),
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap()
}
#[test]
fn sha_and_ivfc_verify_short_blocks_at_maximum_depth() {
    for (ivfc, depth) in [(false, 2), (true, 2), (true, 6)] {
        let (b, expected, _) = fixture(ivfc, depth);
        let nca = archive(b);
        let mut r = nca
            .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
            .unwrap();
        drop(nca);
        assert_eq!(r.len(), expected.len() as u64);
        assert_eq!(
            r.format(),
            if ivfc {
                NcaSectionFormat::RomFs
            } else {
                NcaSectionFormat::Pfs0
            }
        );
        let mut actual = vec![0; expected.len()];
        read_range(&mut r, 0, &mut actual).unwrap();
        assert_eq!(actual, expected);
        let mut tail = [0; 19];
        read_range(&mut r, 1034, &mut tail).unwrap();
        assert_eq!(tail, expected[1034..]);
    }
}
#[test]
fn sha_corruption_rejects_master_and_keeps_verified_prefix() {
    let (mut b, expected, offsets) = fixture(false, 2);
    b[offsets[0]] ^= 1;
    assert!(matches!(
        archive(b).open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify),
        Err(NcaError::IntegrityMismatch { level: 0, .. })
    ));
    let (mut b, _, offsets) = fixture(false, 2);
    b[offsets[1] + 513] ^= 1;
    let mut r = archive(b.clone())
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut actual = [0xcc; 1053];
    assert!(matches!(
        read_range(&mut r, 0, &mut actual),
        Err(NcaError::IntegrityMismatch {
            level: 1,
            block: 1,
            ..
        })
    ));
    assert_eq!(actual[..512], expected[..512]);
    assert_eq!(actual[512..], [0xcc; 541]);
    let mut r = archive(b)
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Unchecked)
        .unwrap();
    read_range(&mut r, 0, &mut actual).unwrap();
    assert_ne!(actual[..], expected);
    assert_eq!(actual[513], expected[513] ^ 1);
}
#[test]
fn ivfc_corruption_preserves_failed_destination() {
    for damaged in 0..6 {
        let (mut b, _, offsets) = fixture(true, 6);
        b[offsets[damaged]] ^= 1;
        let mut r = archive(b)
            .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
            .unwrap();
        let mut actual = [0xcc; 1];
        assert!(
            matches!(read_range(&mut r, 0, &mut actual),Err(NcaError::IntegrityMismatch{level,..}) if level==damaged+1)
        );
        assert_eq!(actual, [0xcc]);
    }
}
#[test]
fn unchecked_still_rejects_bad_fs_hash_and_malformed_layout() {
    let (mut b, _, _) = fixture(false, 2);
    b[0x406] ^= 1;
    assert!(matches!(
        archive(b).open_section(0, NcaSectionKeys::None, IntegrityPolicy::Unchecked),
        Err(NcaError::FsHeaderHashMismatch(0))
    ));
    for (offset, value) in [(0x42c, 3), (0x428, 513), (0x438, 31)] {
        let (mut b, _, _) = fixture(false, 2);
        put32(&mut b, offset, value);
        fs_hash(&mut b);
        assert!(matches!(
            archive(b).open_section(0, NcaSectionKeys::None, IntegrityPolicy::Unchecked),
            Err(NcaError::InvalidLayout)
        ));
    }
    for (offset, value) in [
        (0x40c, 1),
        (0x410, 64),
        (0x414, 8),
        (0x428, 64),
        (0x428, u32::MAX),
    ] {
        let (mut b, _, _) = fixture(true, 2);
        put32(&mut b, offset, value);
        fs_hash(&mut b);
        assert!(matches!(
            archive(b).open_section(0, NcaSectionKeys::None, IntegrityPolicy::Unchecked),
            Err(NcaError::InvalidLayout)
        ));
    }
}

use std::{
    cell::RefCell,
    io::{self, Read, Seek, SeekFrom},
    rc::Rc,
};
#[derive(Default)]
struct Backing {
    bytes: Vec<u8>,
    fail_at: Option<u64>,
    fail_read_at: Option<u64>,
    reads: usize,
    mutate_after_read: Option<usize>,
}
struct MutableSource {
    backing: Rc<RefCell<Backing>>,
    position: u64,
}
impl Read for MutableSource {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let mut b = self.backing.borrow_mut();
        b.reads += 1;
        if b.fail_at.is_some_and(|at| self.position >= at) || b.fail_read_at == Some(self.position)
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "injected late read",
            ));
        }
        let start = self.position as usize;
        if start >= b.bytes.len() {
            return Ok(0);
        }
        let mut count = destination.len().min(b.bytes.len().saturating_sub(start));
        if let Some(at) = b.fail_at {
            count = count.min(at.saturating_sub(self.position) as usize);
        }
        destination[..count].copy_from_slice(&b.bytes[start..start + count]);
        self.position += count as u64;
        if let Some(at) = b.mutate_after_read.take() {
            b.bytes[at] ^= 1;
        }
        Ok(count)
    }
}
impl Seek for MutableSource {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.position = match from {
            SeekFrom::Start(p) => p,
            SeekFrom::End(p) => (self.backing.borrow().bytes.len() as i64 + p) as u64,
            SeekFrom::Current(p) => (self.position as i64 + p) as u64,
        };
        Ok(self.position)
    }
}
fn mutable_archive(bytes: Vec<u8>) -> (NcaArchive<MutableSource>, Rc<RefCell<Backing>>) {
    let backing = Rc::new(RefCell::new(Backing {
        bytes,
        ..Default::default()
    }));
    let nca = NcaArchive::open(
        MutableSource {
            backing: backing.clone(),
            position: 0,
        },
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap();
    (nca, backing)
}
#[test]
fn readers_retain_snapshots_and_recheck_mutations_on_open() {
    for ivfc in [false, true] {
        let (b, expected, offsets) = fixture(ivfc, 2);
        let (nca, backing) = mutable_archive(b);
        let mut r = nca
            .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
            .unwrap();
        let mut byte = [0];
        read_range(&mut r, 0, &mut byte).unwrap();
        backing.borrow_mut().bytes[offsets[1]] ^= 1;
        let before = backing.borrow().reads;
        read_range(&mut r, 0, &mut byte).unwrap();
        assert_eq!(byte, [expected[0]]);
        assert_eq!(backing.borrow().reads, before);
        let mut fresh = nca
            .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
            .unwrap();
        byte = [0xcc];
        assert!(matches!(
            read_range(&mut fresh, 0, &mut byte),
            Err(NcaError::IntegrityMismatch { .. })
        ));
        assert_eq!(byte, [0xcc]);
        backing.borrow_mut().bytes[offsets[1]] ^= 1;
        backing.borrow_mut().bytes[offsets[0]] ^= 1;
        // Parent bytes and the SHA table are both retained rooted snapshots.
        read_range(&mut r, 512, &mut byte).unwrap();
        assert_eq!(byte, [expected[512]]);
    }
}

#[test]
fn returned_bytes_match_hashes_despite_backing_mutation() {
    for ivfc in [false, true] {
        let (b, expected, offsets) = fixture(ivfc, 2);
        let (nca, backing) = mutable_archive(b);
        let mut r = nca
            .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
            .unwrap();
        backing.borrow_mut().mutate_after_read = Some(offsets[1]);
        let mut byte = [0];
        read_range(&mut r, 0, &mut byte).unwrap();
        assert_eq!(byte, [expected[0]]);
        let before = backing.borrow().reads;
        read_range(&mut r, 0, &mut byte).unwrap();
        assert_eq!(byte, [expected[0]]);
        assert_eq!(backing.borrow().reads, before);
        let mut fresh = nca
            .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
            .unwrap();
        assert!(matches!(
            read_range(&mut fresh, 0, &mut byte),
            Err(NcaError::IntegrityMismatch { .. })
        ));
    }
}
#[test]
fn late_io_errors_preserve_failed_block_and_allow_retry() {
    for (ivfc, policy) in [
        (false, IntegrityPolicy::Verify),
        (true, IntegrityPolicy::Verify),
        (true, IntegrityPolicy::Unchecked),
    ] {
        let (b, expected, offsets) = fixture(ivfc, 2);
        let (nca, backing) = mutable_archive(b);
        let mut r = nca.open_section(0, NcaSectionKeys::None, policy).unwrap();
        backing.borrow_mut().fail_at = Some((offsets[1] + 700) as u64);
        let mut actual = [0xcc; 1053];
        assert!(matches!(
            read_range(&mut r, 0, &mut actual),
            Err(NcaError::Io(_))
        ));
        assert_eq!(actual[..512], expected[..512]);
        assert_eq!(actual[512..], [0xcc; 541]);
        backing.borrow_mut().fail_at = None;
        read_range(&mut r, 512, &mut actual[512..]).unwrap();
        assert_eq!(actual[..], expected);
    }
    let (b, _, offsets) = fixture(true, 2);
    let (nca, backing) = mutable_archive(b);
    let mut r = nca
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    backing.borrow_mut().fail_read_at = Some(offsets[0] as u64);
    let mut byte = [0xcc];
    assert!(matches!(
        read_range(&mut r, 0, &mut byte),
        Err(NcaError::Io(_))
    ));
    assert_eq!(byte, [0xcc]);
}
#[test]
fn limits_and_bad_ranges_fail_before_body_io() {
    for limits in [
        NcaLimits {
            max_hash_table_bytes: 95,
            ..NcaLimits::default()
        },
        NcaLimits {
            max_integrity_block_bytes: 511,
            ..NcaLimits::default()
        },
        NcaLimits {
            max_working_bytes: 16_000,
            ..NcaLimits::default()
        },
    ] {
        let (mut b, _, _) = fixture(false, 2);
        if limits.max_working_bytes == 16_000 {
            put32(&mut b, 0x428, 65536);
            fs_hash(&mut b);
        }
        let backing = Rc::new(RefCell::new(Backing {
            bytes: b,
            ..Default::default()
        }));
        let nca = NcaArchive::open(
            MutableSource {
                backing: backing.clone(),
                position: 0,
            },
            NcaEncoding::Decrypted,
            None,
            limits,
        )
        .unwrap();
        let before = backing.borrow().reads;
        assert!(matches!(
            nca.open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify),
            Err(NcaError::ResourceLimit)
        ));
        assert_eq!(backing.borrow().reads, before);
    }
    for ivfc in [false, true] {
        for value in [u64::MAX, i64::MAX as u64] {
            let (mut b, _, _) = fixture(ivfc, 2);
            put64(&mut b, if ivfc { 0x418 } else { 0x430 }, value);
            fs_hash(&mut b);
            let (nca, backing) = mutable_archive(b);
            let before = backing.borrow().reads;
            assert!(matches!(
                nca.open_section(0, NcaSectionKeys::None, IntegrityPolicy::Unchecked),
                Err(NcaError::InvalidLayout)
            ));
            assert_eq!(backing.borrow().reads, before);
        }
    }
}

#[test]
fn ivfc_minimum_depth_and_corrupt_root_are_checked() {
    let (mut b, _, offsets) = fixture(true, 2);
    let expected = b[offsets[0]..offsets[0] + 96].to_vec();
    put32(&mut b, 0x414, 2);
    fs_hash(&mut b);
    let mut reader = archive(b.clone())
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    assert_eq!(reader.len(), 96);
    let mut actual = [0; 96];
    read_range(&mut reader, 0, &mut actual).unwrap();
    assert_eq!(actual[..], expected);
    b[0x4c8] ^= 1;
    fs_hash(&mut b);
    let mut reader = archive(b)
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut byte = [0xcc];
    assert!(matches!(
        read_range(&mut reader, 0, &mut byte),
        Err(NcaError::IntegrityMismatch {
            level: 1,
            block: 0,
            ..
        })
    ));
    assert_eq!(byte, [0xcc]);
}
#[test]
fn ivfc_late_leaf_corruption_keeps_only_verified_prefix() {
    let (mut b, expected, offsets) = fixture(true, 6);
    b[offsets[5] + 700] ^= 1;
    let mut reader = archive(b)
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut actual = [0xcc; 1053];
    assert!(matches!(
        read_range(&mut reader, 0, &mut actual),
        Err(NcaError::IntegrityMismatch {
            level: 6,
            block: 1,
            ..
        })
    ));
    assert_eq!(actual[..512], expected[..512]);
    assert_eq!(actual[512..], [0xcc; 541]);
}
#[test]
fn invalid_level_overlap_and_parent_coverage_are_rejected() {
    for (ivfc, at, value) in [
        (false, 0x440, 0),
        (false, 0x438, 95),
        (true, 0x430, 0),
        (true, 0x420, 95),
        (true, 0x420, 513),
    ] {
        let (mut b, _, _) = fixture(ivfc, 2);
        put64(&mut b, at, value);
        fs_hash(&mut b);
        for policy in [IntegrityPolicy::Verify, IntegrityPolicy::Unchecked] {
            assert!(matches!(
                archive(b.clone()).open_section(0, NcaSectionKeys::None, policy),
                Err(NcaError::InvalidLayout)
            ));
        }
    }
}

#[test]
fn hash_table_io_errors_and_later_truncation_are_propagated() {
    let (b, _, offsets) = fixture(false, 2);
    let (nca, backing) = mutable_archive(b);
    backing.borrow_mut().fail_read_at = Some(offsets[0] as u64);
    assert!(matches!(
        nca.open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify),
        Err(NcaError::Io(_))
    ));
    backing.borrow_mut().fail_read_at = None;
    let mut reader = nca
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    backing.borrow_mut().bytes.truncate(offsets[1] + 600);
    let mut actual = [0xcc; 10];
    assert!(matches!(
        read_range(&mut reader, 700, &mut actual),
        Err(NcaError::Truncated)
    ));
    assert_eq!(actual, [0xcc; 10]);
}

#[test]
fn streams_clip_reads_at_verified_blocks_and_eof() {
    for (ivfc, policy) in [
        (false, IntegrityPolicy::Verify),
        (true, IntegrityPolicy::Verify),
        (false, IntegrityPolicy::Unchecked),
    ] {
        let (bytes, expected, _) = fixture(ivfc, 2);
        let mut reader = archive(bytes)
            .open_section(0, NcaSectionKeys::None, policy)
            .unwrap();
        assert_eq!(reader.seek(SeekFrom::Start(500)).unwrap(), 500);
        let mut output = [0xcc; 600];
        let count = reader.read(&mut output).unwrap();
        let want = if policy == IntegrityPolicy::Verify {
            12
        } else {
            expected.len() - 500
        };
        assert_eq!(count, want);
        assert_eq!(output[..count], expected[500..500 + count]);
        assert_eq!(output[count..], vec![0xcc; 600 - count]);
        reader.seek(SeekFrom::End(-3)).unwrap();
        assert_eq!(reader.read(&mut output).unwrap(), 3);
        assert_eq!(&output[..3], &expected[1050..]);
        assert_eq!(reader.read(&mut output).unwrap(), 0);
        reader.seek(SeekFrom::End(9)).unwrap();
        assert_eq!(reader.read(&mut output).unwrap(), 0);
        assert_eq!(reader.read(&mut []).unwrap(), 0);
        reader.rewind().unwrap();
        reader.read_exact(&mut output).unwrap();
        assert_eq!(&output[..], &expected[..600]);
        assert_eq!(reader.stream_position().unwrap(), 600);
    }
}

#[test]
fn invalid_signed_stream_seeks_preserve_position() {
    let mut reader = archive(fixture(false, 2).0)
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    reader.seek(SeekFrom::Start(7)).unwrap();
    for from in [
        SeekFrom::Start(u64::MAX),
        SeekFrom::Start(i64::MAX as u64 + 1),
        SeekFrom::Current(-8),
        SeekFrom::Current(i64::MIN),
        SeekFrom::End(-1054),
        SeekFrom::End(i64::MAX),
    ] {
        assert_eq!(
            reader.seek(from).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(reader.stream_position().unwrap(), 7);
    }
    assert_eq!(
        reader.seek(SeekFrom::Start(i64::MAX as u64)).unwrap(),
        i64::MAX as u64
    );
    assert_eq!(
        reader.seek(SeekFrom::Current(1)).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(reader.stream_position().unwrap(), i64::MAX as u64);
}

#[test]
fn stream_errors_keep_destination_cursor_and_typed_cause() {
    for ivfc in [false, true] {
        for policy in [IntegrityPolicy::Verify, IntegrityPolicy::Unchecked] {
            let (bytes, expected, offsets) = fixture(ivfc, 2);
            let (nca, backing) = mutable_archive(bytes);
            let mut reader = nca.open_section(0, NcaSectionKeys::None, policy).unwrap();
            reader.seek(SeekFrom::Start(600)).unwrap();
            backing.borrow_mut().fail_at = Some((offsets[1] + 700) as u64);
            let mut output = [0xcc; 400];
            let error = reader.read(&mut output).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
            assert!(matches!(
                error.get_ref().unwrap().downcast_ref::<NcaError>(),
                Some(NcaError::Io(_))
            ));
            assert_eq!(output, [0xcc; 400]);
            assert_eq!(reader.stream_position().unwrap(), 600);
            backing.borrow_mut().fail_at = None;
            if policy == IntegrityPolicy::Verify {
                backing.borrow_mut().bytes[offsets[1] + 610] ^= 1;
                let error = reader.read(&mut output).unwrap_err();
                assert!(matches!(
                    error.get_ref().unwrap().downcast_ref::<NcaError>(),
                    Some(NcaError::IntegrityMismatch { .. })
                ));
                assert_eq!(output, [0xcc; 400]);
                assert_eq!(reader.stream_position().unwrap(), 600);
                backing.borrow_mut().bytes[offsets[1] + 610] ^= 1;
            }
            assert_eq!(reader.read(&mut output).unwrap(), 400);
            assert_eq!(&output[..], &expected[600..1000]);
        }
    }
}

fn two_sections() -> (Vec<u8>, Vec<u8>) {
    let (mut bytes, expected, _) = fixture(false, 2);
    let (second, _, _) = fixture(true, 2);
    let start = bytes.len();
    bytes[0x600..0x800].copy_from_slice(&second[0x400..0x600]);
    bytes[0x2a0..0x2c0].copy_from_slice(&second[0x280..0x2a0]);
    bytes.extend_from_slice(&second[0xc00..]);
    let len = bytes.len();
    put32(&mut bytes, 0x250, (start / 512) as u32);
    put32(&mut bytes, 0x254, (len / 512) as u32);
    put64(&mut bytes, 0x208, len as u64);
    (bytes, expected)
}

#[test]
fn borrowed_streams_keep_independent_positions() {
    let (bytes, expected) = two_sections();
    let backing = Rc::new(RefCell::new(Backing {
        bytes,
        ..Default::default()
    }));
    let mut source = MutableSource {
        backing: backing.clone(),
        position: 0,
    };
    let nca = NcaArchive::open(
        &mut source,
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap();
    let mut code = nca
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut data = nca
        .open_section(1, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    drop(nca);
    code.seek(SeekFrom::Start(501)).unwrap();
    data.seek(SeekFrom::End(-19)).unwrap();
    let mut output = [0; 19];
    data.read_exact(&mut output).unwrap();
    assert_eq!(&output[..], &expected[1034..]);
    code.read_exact(&mut output).unwrap();
    assert_eq!(&output[..], &expected[501..520]);
    drop(code);
    data.rewind().unwrap();
    data.read_exact(&mut output).unwrap();
    assert_eq!(&output[..], &expected[..19]);
    drop(data);
    assert!(source.position > 0);
}

#[test]
fn file_sections_outlive_openers_and_move_to_threads() {
    use std::{
        fs::{File, OpenOptions},
        io::Write,
        sync::{Arc, Barrier},
    };
    let (bytes, expected) = two_sections();
    let path = std::env::temp_dir().join(format!("jinnxd-nca-streams-{}.nca", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&bytes).unwrap();
    drop(file);
    let nca = NcaArchive::open(
        File::open(&path).unwrap(),
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap();
    let code = nca
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let data = nca
        .open_section(1, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    drop(nca);
    let barrier = Arc::new(Barrier::new(2));
    let handles: Vec<_> = [code, data]
        .into_iter()
        .map(|mut reader| {
            let barrier = barrier.clone();
            let expected = expected.clone();
            std::thread::spawn(move || {
                barrier.wait();
                for offset in [900, 1, 507, 41, 700] {
                    reader.seek(SeekFrom::Start(offset)).unwrap();
                    let mut output = [0; 129];
                    reader.read_exact(&mut output).unwrap();
                    assert_eq!(
                        &output[..],
                        &expected[offset as usize..offset as usize + 129]
                    );
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().unwrap();
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn poisoned_source_fails_all_live_readers_without_copying_bytes() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let (nca, backing) = mutable_archive(two_sections().0);
    let mut code = nca
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut data = nca
        .open_section(1, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    // A reentrant borrow makes this test source panic while the source lock is held.
    let borrow = backing.borrow_mut();
    assert!(catch_unwind(AssertUnwindSafe(|| code.read(&mut [0]))).is_err());
    drop(borrow);
    drop(nca);
    let mut output = [0xcc; 4];
    let error = data.read(&mut output).unwrap_err();
    assert!(matches!(
        error.get_ref().unwrap().downcast_ref::<NcaError>(),
        Some(NcaError::PoisonedSource)
    ));
    assert_eq!(error.kind(), io::ErrorKind::Other);
    assert_eq!(output, [0xcc; 4]);
    assert_eq!(data.stream_position().unwrap(), 0);
}

#[test]
fn shared_source_is_released_only_after_last_owned_section() {
    let (nca, backing) = mutable_archive(two_sections().0);
    let weak = Rc::downgrade(&backing);
    drop(backing);
    let code = nca
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut data = nca
        .open_section(1, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    drop(nca);
    drop(code);
    assert!(weak.upgrade().is_some());
    let mut output = [0; 3];
    data.read_exact(&mut output).unwrap();
    assert_eq!(output, [9, 22, 35]);
    drop(data);
    assert!(weak.upgrade().is_none());
}

#[test]
fn stream_truncation_keeps_typed_error_and_exact_read_prefix() {
    let (bytes, expected, offsets) = fixture(false, 2);
    let (nca, backing) = mutable_archive(bytes);
    let mut reader = nca
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    backing.borrow_mut().bytes.truncate(offsets[1] + 600);
    let mut output = [0xcc; 700];
    let error = reader.read_exact(&mut output).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert!(matches!(
        error.get_ref().unwrap().downcast_ref::<NcaError>(),
        Some(NcaError::Truncated)
    ));
    assert_eq!(&output[..512], &expected[..512]);
    assert_eq!(&output[512..], &[0xcc; 188]);
    assert_eq!(reader.stream_position().unwrap(), 512);
}

#[test]
fn unchecked_bulk_reads_keep_bounded_failure_prefixes() {
    let (bytes, expected, offsets) = fixture_size(true, 6, 1 << 20);
    let (nca, backing) = mutable_archive(bytes);
    let mut reader = nca
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Unchecked)
        .unwrap();
    let before = backing.borrow().reads;
    let mut output = vec![0xcc; expected.len()];
    read_range(&mut reader, 0, &mut output).unwrap();
    assert_eq!(output, expected);
    assert_eq!(backing.borrow().reads - before, 16);
    for start in [0, 37] {
        reader.seek(SeekFrom::Start(start)).unwrap();
        backing.borrow_mut().fail_at = Some(offsets[5] as u64 + start + 700);
        let mut output = [0xcc; 1053];
        assert_eq!(reader.read(&mut output).unwrap(), 512);
        assert_eq!(
            &output[..512],
            &expected[start as usize..start as usize + 512]
        );
        assert_eq!(&output[512..], &[0xcc; 541]);
        assert_eq!(reader.stream_position().unwrap(), start + 512);
        let error = reader.read(&mut output[512..]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(&output[512..], &[0xcc; 541]);
        backing.borrow_mut().fail_at = None;
        assert_eq!(reader.read(&mut output[512..]).unwrap(), 541);
        assert_eq!(
            &output[..],
            &expected[start as usize..start as usize + 1053]
        );
    }
}
