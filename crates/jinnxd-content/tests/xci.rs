use jinnxd_content::{
    partition::{PartitionArchive, PartitionError, PartitionLimits},
    xci::{FileRange, XciArchive, XciError, XciPartition},
};
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read, Seek, SeekFrom};
fn limits() -> PartitionLimits {
    PartitionLimits {
        max_metadata_bytes: 1 << 20,
        max_entries: 100,
    }
}
fn p32(b: &mut [u8], a: usize, n: u32) {
    b[a..a + 4].copy_from_slice(&n.to_le_bytes());
}
fn p64(b: &mut [u8], a: usize, n: u64) {
    b[a..a + 8].copy_from_slice(&n.to_le_bytes());
}
fn hfs(name: &[u8], data: &[u8]) -> Vec<u8> {
    let mut b = vec![0; 16 + 64 + name.len() + 1];
    b[..4].copy_from_slice(b"HFS0");
    p32(&mut b, 4, 1);
    p32(&mut b, 8, (name.len() + 1) as u32);
    p64(&mut b, 24, data.len() as u64);
    p32(&mut b, 36, data.len() as u32);
    b[48..80].copy_from_slice(&Sha256::digest(data));
    b[80..80 + name.len()].copy_from_slice(name);
    b.extend_from_slice(data);
    b
}
fn xci(initial: bool) -> Vec<u8> {
    let secure = hfs(b"game.nca", b"content bytes");
    let root = hfs(b"secure", &secure);
    let mut b = vec![0; 0x1000];
    b[0x100..0x104].copy_from_slice(b"HEAD");
    p64(&mut b, 0x110, 0x11223344);
    p64(&mut b, 0x130, 0x1000);
    p64(&mut b, 0x138, 87);
    b[0x140..0x160].copy_from_slice(&Sha256::digest(&root[..87]));
    b.extend_from_slice(&root);
    if initial {
        let mut prefix = vec![0; 0x1000];
        prefix.extend_from_slice(&b);
        prefix
    } else {
        b
    }
}
#[test]
fn card_envelopes_verify_nested_secure_partition_hashes() {
    for initial in [false, true] {
        let mut archive = XciArchive::open(Cursor::new(xci(initial)), limits()).unwrap();
        assert_eq!(archive.info().has_initial_data, initial);
        assert_eq!(archive.info().package_id, 0x11223344);
        assert!(archive.info().root_header_hash_matches);
        assert!(archive.has_partition(XciPartition::Secure));
        assert!(!archive.has_partition(XciPartition::Update));
        let mut secure = archive.partition(XciPartition::Secure, limits()).unwrap();
        let mut data = Vec::new();
        secure.reader(0).unwrap().read_to_end(&mut data).unwrap();
        assert_eq!(data, b"content bytes");
    }
}
#[test]
fn card_header_hash_reports_do_not_change_load_policy() {
    let mut b = xci(false);
    b[0x140] ^= 1;
    let archive = XciArchive::open(Cursor::new(b), limits()).unwrap();
    assert!(!archive.info().root_header_hash_matches);
    let mut b = xci(false);
    p64(&mut b, 0x138, u64::MAX);
    assert!(matches!(
        XciArchive::open(Cursor::new(b), limits()),
        Err(XciError::ResourceLimit)
    ));
}
#[test]
fn range_reader_bounds_reads_and_preserves_failed_seek_cursor() {
    let mut range = FileRange::new(Cursor::new(b"xxPAYLOADyy".to_vec()), 2, 7).unwrap();
    let mut data = Vec::new();
    range.read_to_end(&mut data).unwrap();
    assert_eq!(data, b"PAYLOAD");
    range.seek(SeekFrom::End(-3)).unwrap();
    assert!(range.seek(SeekFrom::Current(-100)).is_err());
    let mut data = Vec::new();
    range.read_to_end(&mut data).unwrap();
    assert_eq!(data, b"OAD");
    range.seek(SeekFrom::Start(100)).unwrap();
    assert_eq!(range.read(&mut [0; 1]).unwrap(), 0);
}

// The card's root entry includes padding after the nested archive's last file.
fn trimmed_card() -> Vec<u8> {
    fn aligned_hfs(name: &[u8], data: &[u8]) -> Vec<u8> {
        let mut bytes = hfs(name, data);
        let metadata_size = 80 + name.len() + 1;
        bytes.splice(metadata_size..metadata_size, vec![0; 0x200 - metadata_size]);
        p32(&mut bytes, 8, 0x200 - 80);
        bytes
    }
    let secure = aligned_hfs(b"game.nca", &[0x5a; 0x400]);
    let mut root = aligned_hfs(b"secure", &secure);
    p64(&mut root, 24, secure.len() as u64 + 0x200);
    p32(&mut root, 36, 0x200);
    root[48..80].copy_from_slice(&Sha256::digest(&secure[..0x200]));
    let mut bytes = vec![0; 0x1000];
    bytes[0x100..0x104].copy_from_slice(b"HEAD");
    p64(&mut bytes, 0x130, 0x1000);
    p64(&mut bytes, 0x138, 0x200);
    bytes[0x140..0x160].copy_from_slice(&Sha256::digest(&root[..0x200]));
    bytes.extend_from_slice(&root);
    bytes
}

#[test]
fn trimmed_card_padding_preserves_complete_files() {
    let bytes = trimmed_card();
    // Standalone archives require every declared file byte to be present.
    assert!(matches!(
        PartitionArchive::open(Cursor::new(&bytes[0x1000..]), limits()),
        Err(PartitionError::InvalidLayout)
    ));
    let mut card = XciArchive::open(Cursor::new(bytes), limits()).unwrap();
    assert!(card.info().root_header_hash_matches);
    assert_eq!(card.root().entries().next().unwrap().size, 0x600);
    let mut secure = card.partition(XciPartition::Secure, limits()).unwrap();
    let mut data = Vec::new();
    secure.reader(0).unwrap().read_to_end(&mut data).unwrap();
    assert_eq!(data, vec![0x5a; 0x400]);
}

#[test]
fn trimmed_card_rejects_missing_file_bytes() {
    let mut bytes = trimmed_card();
    bytes.pop();
    let mut card = XciArchive::open(Cursor::new(bytes), limits()).unwrap();
    assert!(matches!(
        card.partition(XciPartition::Secure, limits()),
        Err(XciError::Partition(PartitionError::InvalidLayout))
    ));
}

#[test]
fn trimmed_card_keeps_partition_hash_verification() {
    let mut bytes = trimmed_card();
    bytes[0x1400] ^= 1;
    let mut card = XciArchive::open(Cursor::new(bytes), limits()).unwrap();
    let mut secure = card.partition(XciPartition::Secure, limits()).unwrap();
    let mut data = [0xcc; 0x400];
    assert!(matches!(
        secure.read(0, 0, &mut data),
        Err(PartitionError::HashMismatch)
    ));
    assert_eq!(data, [0; 0x400]);
}

#[test]
fn trimmed_card_rejects_invalid_root_ranges() {
    for (field, value) in [(16, 0x801), (24, i64::MAX as u64)] {
        let mut bytes = trimmed_card();
        p64(&mut bytes, 0x1000 + field, value);
        assert!(matches!(
            XciArchive::open(Cursor::new(bytes), limits()),
            Err(XciError::Partition(PartitionError::InvalidLayout))
        ));
    }
}
