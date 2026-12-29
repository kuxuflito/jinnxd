use jinnxd_content::{
    SegmentKind,
    nca::*,
    npdm::parse_npdm,
    parse_nso,
    partition::{PartitionArchive, PartitionLimits},
    romfs::{RomFsArchive, RomFsLimits},
};
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read, Seek, SeekFrom};

const PARTITION_LIMITS: PartitionLimits = PartitionLimits {
    max_metadata_bytes: 4096,
    max_entries: 32,
};
fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn put64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}
fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}
fn corpus<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    text.lines()
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .find(|row| row[0] == name)
        .unwrap()
}
fn pfs(entries: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut bytes = vec![0; 16 + 24 * entries.len()];
    bytes[..4].copy_from_slice(b"PFS0");
    put32(&mut bytes, 4, entries.len() as u32);
    let mut names = Vec::new();
    let mut payload = Vec::new();
    for (i, (name, data)) in entries.iter().enumerate() {
        let at = 16 + i * 24;
        put64(&mut bytes, at, payload.len() as u64);
        put64(&mut bytes, at + 8, data.len() as u64);
        put32(&mut bytes, at + 16, names.len() as u32);
        names.extend_from_slice(name);
        names.push(0);
        payload.extend_from_slice(data);
    }
    put32(&mut bytes, 8, names.len() as u32);
    bytes.extend(names);
    bytes.extend(payload);
    bytes
}
fn hash_block(bytes: &[u8], padded: bool) -> Vec<u8> {
    if padded {
        let mut block = [0; 512];
        block[..bytes.len()].copy_from_slice(bytes);
        Sha256::digest(block).to_vec()
    } else {
        Sha256::digest(bytes).to_vec()
    }
}
fn fs_digest(bytes: &mut [u8], index: usize) {
    let at = 0x400 + index * 512;
    let digest = Sha256::digest(&bytes[at..at + 512]);
    bytes[0x280 + index * 32..0x2a0 + index * 32].copy_from_slice(&digest);
}
fn nca(code: &[u8], data: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 0xc00];
    bytes[0x200..0x204].copy_from_slice(b"NCA3");
    for (index, payload) in [code, data].into_iter().enumerate() {
        let ivfc = index == 1;
        let hashes: Vec<u8> = payload
            .chunks(512)
            .flat_map(|b| hash_block(b, ivfc))
            .collect();
        let start = bytes.len();
        let fs = 0x400 + index * 512;
        put32(&mut bytes, fs, if ivfc { 0x03000002 } else { 0x02010002 });
        bytes[fs + 4] = 1;
        if ivfc {
            bytes[fs + 8..fs + 12].copy_from_slice(b"IVFC");
            put32(&mut bytes, fs + 12, 0x20000);
            put32(&mut bytes, fs + 16, 32);
            put32(&mut bytes, fs + 20, 3);
        } else {
            put32(&mut bytes, fs + 0x28, 512);
            put32(&mut bytes, fs + 0x2c, 2);
        }
        for (level, part) in [&hashes[..], payload].into_iter().enumerate() {
            let at = fs
                + if ivfc {
                    0x18 + level * 24
                } else {
                    0x30 + level * 16
                };
            let offset = bytes.len() - start;
            put64(&mut bytes, at, offset as u64);
            put64(&mut bytes, at + 8, part.len() as u64);
            if ivfc {
                put32(&mut bytes, at + 16, 9);
            }
            bytes.extend_from_slice(part);
            bytes.resize(bytes.len().div_ceil(512) * 512, 0);
        }
        let master = fs + if ivfc { 0xc8 } else { 8 };
        bytes[master..master + 32].copy_from_slice(&hash_block(&hashes, ivfc));
        let end = bytes.len();
        put32(&mut bytes, 0x240 + index * 16, (start / 512) as u32);
        put32(&mut bytes, 0x244 + index * 16, (end / 512) as u32);
        fs_digest(&mut bytes, index);
    }
    let len = bytes.len();
    put64(&mut bytes, 0x208, len as u64);
    bytes
}

#[test]
fn nsp_entry_retains_direct_exefs_npdm_and_nested_romfs_streams() {
    let module_record = corpus(include_str!("data/content.tsv"), "nso-mask-7");
    let module = hex(module_record[2]);
    let metadata_record = corpus(include_str!("data/metadata.tsv"), "rich");
    let metadata = hex(metadata_record[1]);
    let romfs_record = corpus(include_str!("data/romfs.tsv"), "nested");
    let romfs = hex(romfs_record[1]);
    let code = pfs(&[
        (b"sdk", &module),
        (b"main.npdm", &metadata),
        (b"subsdk2", &module),
        (b"main", &module),
        (b"rtld", &module),
    ]);
    let bytes = nca(&code, &romfs);
    // Prefix and suffix entries catch accidental use of container-absolute offsets.
    let nsp = pfs(&[
        (b"prefix", b"prefix bytes"),
        (b"program.nca", &bytes),
        (b"suffix", b"not section data"),
    ]);
    let mut package =
        PartitionArchive::open(Cursor::new(nsp.as_slice()), PARTITION_LIMITS).unwrap();
    let index = package.find(b"program.nca").unwrap();
    let archive = NcaArchive::open(
        package.reader(index).unwrap(),
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap();
    let code = archive
        .open_section(
            archive.section_index(NcaSectionRole::Code).unwrap(),
            NcaSectionKeys::None,
            IntegrityPolicy::Verify,
        )
        .unwrap();
    let data = archive
        .open_section(
            archive.section_index(NcaSectionRole::Data).unwrap(),
            NcaSectionKeys::None,
            IntegrityPolicy::Verify,
        )
        .unwrap();
    drop(archive);
    let mut exefs = PartitionArchive::open(code, PARTITION_LIMITS).unwrap();
    let mut romfs = RomFsArchive::open(
        data,
        RomFsLimits {
            max_metadata_bytes: 4096,
            max_entries: 64,
        },
    )
    .unwrap();
    let modules: Vec<_> = ["rtld", "main", "subsdk2", "sdk"]
        .map(|name| exefs.find(name.as_bytes()).unwrap())
        .to_vec();
    let file_id = romfs.find_file(&hex(romfs_record[3])).unwrap().unwrap();
    let mut file = romfs.reader(file_id).unwrap();
    for index in modules {
        let mut encoded = Vec::new();
        exefs
            .reader(index)
            .unwrap()
            .read_to_end(&mut encoded)
            .unwrap();
        let image = parse_nso(&encoded, 1024).unwrap();
        for (i, kind) in [SegmentKind::Text, SegmentKind::Ro, SegmentKind::Data]
            .into_iter()
            .enumerate()
        {
            assert_eq!(image.segment(kind).data, hex(module_record[10 + i * 2]));
            assert_eq!(
                image.segment(kind).memory_offset,
                module_record[9 + i * 2].parse::<u32>().unwrap()
            );
        }
        file.seek(SeekFrom::Start(2)).unwrap();
        let mut output = [0xcc; 30];
        assert_eq!(file.read(&mut output).unwrap(), 11);
        assert_eq!(output.as_slice(), hex(romfs_record[9]));
    }
    let mut metadata = Vec::new();
    exefs
        .reader(exefs.find(b"main.npdm").unwrap())
        .unwrap()
        .read_to_end(&mut metadata)
        .unwrap();
    let parsed = parse_npdm(&metadata).unwrap();
    assert_eq!(parsed.program_id(), 0x0100000000001234);
    assert_eq!(parsed.program_name(), b"NP\xffDM");
    assert_eq!(parsed.main_thread_priority(), 44);
    drop(exefs);
    file.rewind().unwrap();
    let mut output = Vec::new();
    file.read_to_end(&mut output).unwrap();
    assert_eq!(output, b"nested-shader");
    drop(romfs);
    let mut suffix = Vec::new();
    package.reader(2).unwrap().read_to_end(&mut suffix).unwrap();
    assert_eq!(suffix, b"not section data");
}

#[test]
fn unsupported_sections_return_errors_instead_of_absence() {
    let base = nca(b"base code", b"base data");
    for (offset, feature) in [
        (0x402, NcaUnsupportedFeature::Format(9)),
        (0x403, NcaUnsupportedFeature::Hash(9)),
        (0x404, NcaUnsupportedFeature::Encryption(9)),
    ] {
        let mut bytes = base.clone();
        bytes[offset] = 9;
        fs_digest(&mut bytes, 0);
        let archive = NcaArchive::open(
            Cursor::new(bytes),
            NcaEncoding::Decrypted,
            None,
            NcaLimits::default(),
        )
        .unwrap();
        assert_eq!(archive.section_index(NcaSectionRole::Code), Some(0));
        assert_eq!(archive.section_index(NcaSectionRole::Logo), None);
        assert!(matches!(
            archive.open_section(2, NcaSectionKeys::None, IntegrityPolicy::Verify),
            Err(NcaError::AbsentSection(2))
        ));
        for policy in [IntegrityPolicy::Verify, IntegrityPolicy::Unchecked] {
            assert!(
                matches!(archive.open_section(0, NcaSectionKeys::None, policy), Err(NcaError::UnsupportedFeature(actual)) if actual == feature)
            );
            let mut data = archive
                .open_section(1, NcaSectionKeys::None, policy)
                .unwrap();
            let mut output = Vec::new();
            data.read_to_end(&mut output).unwrap();
            assert_eq!(output, b"base data");
        }
    }
    let archive = NcaArchive::open(
        Cursor::new(base),
        NcaEncoding::Decrypted,
        None,
        NcaLimits::default(),
    )
    .unwrap();
    let mut code = archive
        .open_section(0, NcaSectionKeys::None, IntegrityPolicy::Verify)
        .unwrap();
    let mut output = Vec::new();
    code.read_to_end(&mut output).unwrap();
    assert_eq!(output, b"base code");
}
