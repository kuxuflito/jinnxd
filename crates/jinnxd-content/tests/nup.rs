use jinnxd_content::nup::{NupArchive, NupError, NupKind};
use sha2::{Digest, Sha256};
use std::io::Cursor;

const BUNDLE: &[u8] = include_bytes!("data/nup-bundle.nup");
fn open(bytes: Vec<u8>) -> Result<NupArchive<Cursor<Vec<u8>>>, NupError> {
    NupArchive::open(Cursor::new(bytes))
}
fn word(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
}
fn wide(bytes: &[u8], at: usize) -> usize {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize
}
fn authenticate(bytes: &mut [u8]) {
    let start = wide(bytes, 8);
    let end = start + wide(bytes, 0x10);
    let digest = Sha256::digest(&bytes[start..end]);
    bytes[0x18..0x38].copy_from_slice(&digest);
}

#[test]
fn reference_package_decodes_raw_compressed_and_shared_files() {
    let mut archive = open(BUNDLE.to_vec()).unwrap();
    assert_eq!(archive.packages().len(), 5);
    assert_eq!(archive.packages()[0].kind, NupKind::Base);
    let root = archive.packages()[0].romfs.unwrap();
    let nodes = archive.children(root).unwrap().to_vec();
    let plain = nodes
        .iter()
        .copied()
        .find(|&id| archive.entry(id).unwrap().name == "plain")
        .unwrap();
    let duplicate = nodes
        .iter()
        .copied()
        .find(|&id| archive.entry(id).unwrap().name == "duplicate")
        .unwrap();
    let zero = nodes
        .iter()
        .copied()
        .find(|&id| archive.entry(id).unwrap().name == "zero")
        .unwrap();
    let mut bytes = Vec::new();
    archive.copy_file(plain, &mut bytes).unwrap();
    assert_eq!(bytes, b"raw");
    bytes.clear();
    archive.copy_file(duplicate, &mut bytes).unwrap();
    assert_eq!(bytes, vec![b'A'; 4096]);
    bytes.clear();
    archive.copy_file(zero, &mut bytes).unwrap();
    assert!(bytes.is_empty());
}

#[test]
fn authenticated_invalid_trees_and_overlapping_extents_fail() {
    let toc = wide(BUNDLE, 8);
    let dirs = toc + 0x30 + word(BUNDLE, toc + 4) * 0x40;
    let files = dirs + wide(BUNDLE, toc + 8) * 0x18;
    let children = files + wide(BUNDLE, toc + 0x10) * 0x50;
    let mut cycle = BUNDLE.to_vec();
    cycle[children..children + 4].copy_from_slice(&0u32.to_le_bytes());
    authenticate(&mut cycle);
    assert!(matches!(open(cycle), Err(NupError::InvalidTable)));
    let mut overlap = BUNDLE.to_vec();
    let first = overlap[files + 0x10..files + 0x18].to_vec();
    overlap[files + 0x50 + 0x10..files + 0x50 + 0x18].copy_from_slice(&first);
    authenticate(&mut overlap);
    assert!(matches!(open(overlap), Err(NupError::InvalidTable)));
    let mut untrusted = BUNDLE.to_vec();
    untrusted[toc + 8..toc + 16].fill(0xff);
    assert!(matches!(open(untrusted), Err(NupError::HashMismatch)));
    let mut packages = BUNDLE.to_vec();
    let count = (1u32 << 16) + 1;
    packages[0x48..0x4c].copy_from_slice(&count.to_le_bytes());
    packages[toc + 4..toc + 8].copy_from_slice(&count.to_le_bytes());
    authenticate(&mut packages);
    assert!(matches!(open(packages), Err(NupError::ResourceLimit)));
}

#[test]
fn compressed_frame_must_match_declared_size_and_extent() {
    let toc = wide(BUNDLE, 8);
    let files = toc + 0x30 + word(BUNDLE, toc + 4) * 0x40 + wide(BUNDLE, toc + 8) * 0x18;
    assert_eq!(BUNDLE[files + 0x40], 1);
    let node = wide(BUNDLE, toc + 8) as u32;
    let mut wrong_size = BUNDLE.to_vec();
    let size = wide(&wrong_size, files + 8) as u64 + 1;
    wrong_size[files + 8..files + 16].copy_from_slice(&size.to_le_bytes());
    authenticate(&mut wrong_size);
    let mut archive = open(wrong_size).unwrap();
    assert!(matches!(
        archive.copy_file(node, &mut Vec::new()),
        Err(NupError::InvalidCompression)
    ));
    let mut trailing = BUNDLE.to_vec();
    let stored = wide(&trailing, files + 0x18) as u64 + 1;
    trailing[files + 0x18..files + 0x20].copy_from_slice(&stored.to_le_bytes());
    authenticate(&mut trailing);
    let mut archive = open(trailing).unwrap();
    assert!(matches!(
        archive.copy_file(node, &mut Vec::new()),
        Err(NupError::InvalidCompression)
    ));
}

#[test]
fn compressed_frame_without_content_size_decodes() {
    use std::io::Write;
    let toc = wide(BUNDLE, 8);
    let files = toc + 0x30 + word(BUNDLE, toc + 4) * 0x40 + wide(BUNDLE, toc + 8) * 0x18;
    let node = wide(BUNDLE, toc + 8) as u32;
    let mut expected = Vec::new();
    open(BUNDLE.to_vec())
        .unwrap()
        .copy_file(node, &mut expected)
        .unwrap();
    // A streaming compressor that is not told the size up front leaves the
    // frame content size out of the header.
    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 19).unwrap();
    encoder.include_contentsize(false).unwrap();
    encoder.write_all(&expected).unwrap();
    let frame = encoder.finish().unwrap();
    assert_eq!(
        zstd::zstd_safe::get_frame_content_size(&frame).unwrap(),
        None
    );
    let stored = wide(BUNDLE, files + 0x18);
    assert!(frame.len() <= stored);
    let mut bytes = BUNDLE.to_vec();
    let extent = wide(&bytes, files + 0x10);
    bytes[extent..extent + frame.len()].copy_from_slice(&frame);
    bytes[files + 0x18..files + 0x20].copy_from_slice(&(frame.len() as u64).to_le_bytes());
    authenticate(&mut bytes);
    let mut decoded = Vec::new();
    open(bytes.clone())
        .unwrap()
        .copy_file(node, &mut decoded)
        .unwrap();
    assert_eq!(decoded, expected);
    // Without a declared size, the decoded length is the only size check.
    for size in [expected.len() + 1, expected.len() - 1] {
        let mut wrong = bytes.clone();
        wrong[files + 8..files + 16].copy_from_slice(&(size as u64).to_le_bytes());
        authenticate(&mut wrong);
        assert!(matches!(
            open(wrong).unwrap().copy_file(node, &mut Vec::new()),
            Err(NupError::InvalidCompression)
        ));
    }
}

#[test]
fn metadata_bounds_and_unknown_tlvs_preserve_tree_access() {
    let toc = wide(BUNDLE, 8);
    let package = toc + 0x30;
    let meta = wide(BUNDLE, package + 0x20);
    let mut unknown = BUNDLE.to_vec();
    unknown[meta..meta + 2].copy_from_slice(&0x8000u16.to_le_bytes());
    let archive = open(unknown).unwrap();
    assert!(
        archive
            .children(archive.packages()[0].exefs.unwrap())
            .is_some()
    );
    let mut truncated = BUNDLE.to_vec();
    truncated[meta + 4..meta + 8].fill(0xff);
    assert!(matches!(open(truncated), Err(NupError::InvalidMetadata)));
    let mut unknown_codec = BUNDLE.to_vec();
    let files = toc + 0x30 + word(BUNDLE, toc + 4) * 0x40 + wide(BUNDLE, toc + 8) * 0x18;
    unknown_codec[files + 0x40] = 7;
    authenticate(&mut unknown_codec);
    assert!(matches!(
        open(unknown_codec),
        Err(NupError::UnsupportedCodec(7))
    ));
}

#[test]
fn metadata_between_table_and_blob_opens() {
    // Moves the first package's metadata block to the end of the table and shifts the blob
    // past it; the format does not fix where metadata lies.
    let toc = wide(BUNDLE, 8);
    let toc_end = toc + wide(BUNDLE, 0x10);
    let package_count = word(BUNDLE, toc + 4);
    let blob = wide(BUNDLE, 0x38);
    let meta = wide(BUNDLE, toc + 0x30 + 0x20);
    let meta_size = word(BUNDLE, toc + 0x30 + 0x28);
    let shift = (toc_end + meta_size)
        .saturating_sub(blob)
        .next_multiple_of(16);
    let mut bytes = BUNDLE[..toc_end].to_vec();
    bytes.extend_from_slice(&BUNDLE[meta..meta + meta_size]);
    bytes.resize(blob + shift, 0);
    bytes.extend_from_slice(&BUNDLE[blob..]);
    let moved = |value: usize| (value as u64 + shift as u64).to_le_bytes();
    bytes[0x38..0x40].copy_from_slice(&moved(blob));
    let length = bytes.len() as u64;
    bytes[0x40..0x48].copy_from_slice(&length.to_le_bytes());
    let files = toc + 0x30 + package_count * 0x40 + wide(BUNDLE, toc + 8) * 0x18;
    let package_meta = (0..package_count).map(|package| toc + 0x30 + package * 0x40 + 0x20);
    let file_starts = (0..wide(BUNDLE, toc + 0x10)).map(|file| files + file * 0x50 + 0x10);
    for field in package_meta.chain(file_starts) {
        let offset = wide(&bytes, field);
        if offset != 0 {
            bytes[field..field + 8].copy_from_slice(&moved(offset));
        }
    }
    let first_meta = toc + 0x30 + 0x20;
    bytes[first_meta..first_meta + 8].copy_from_slice(&(toc_end as u64).to_le_bytes());
    authenticate(&mut bytes);

    let expected = open(BUNDLE.to_vec()).unwrap();
    let archive = open(bytes.clone()).unwrap();
    assert_eq!(
        archive.packages()[0].metadata.name,
        expected.packages()[0].metadata.name
    );

    let mut inside_table = bytes;
    inside_table[first_meta..first_meta + 8].copy_from_slice(&(toc_end as u64 - 1).to_le_bytes());
    authenticate(&mut inside_table);
    assert!(matches!(open(inside_table), Err(NupError::InvalidTable)));
}
