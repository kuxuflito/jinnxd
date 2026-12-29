//! Independent public synthetic archive, layer and backing-source writers.
use aes::{
    Aes128,
    cipher::{Array, BlockCipherEncrypt, KeyInit, KeyIvInit, StreamCipher, StreamCipherSeek},
};
use jinnxd_content::nca::*;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read, Seek, SeekFrom};
use xts_mode::Xts128;
pub(super) const HEADER: [u8; 32] = [0x11; 32];

pub(super) const AREA: [u8; 16] = [0x22; 16];

pub(super) const CONTENT: [u8; 16] = [0x33; 16];

pub(super) const UPPER: u64 = 0x12345678_9abcdef0;

pub(super) fn p32(b: &mut [u8], a: usize, n: u32) {
    b[a..a + 4].copy_from_slice(&n.to_le_bytes());
}

pub(super) fn p64(b: &mut [u8], a: usize, n: u64) {
    b[a..a + 8].copy_from_slice(&n.to_le_bytes());
}

pub(super) fn ecb(k: &[u8; 16], b: &[u8; 16]) -> [u8; 16] {
    let mut b = Array(*b);
    Aes128::new(k.into()).encrypt_block(&mut b);
    b.into()
}

pub(super) fn ctr(data: &mut [u8], absolute: u64, upper: u64) {
    let mut iv = [0; 16];
    iv[..8].copy_from_slice(&upper.to_be_bytes());
    let mut cipher = ctr::Ctr64BE::<Aes128>::new((&CONTENT).into(), (&iv).into());
    cipher.seek(absolute);
    cipher.apply_keystream(data);
}

pub(super) fn hash_header(nca: &mut [u8]) {
    let digest = Sha256::digest(&nca[0x400..0x600]);
    nca[0x280..0x2a0].copy_from_slice(&digest);
}

pub(super) fn sha(data: &[u8]) -> ([u8; 512], Vec<u8>) {
    let mut fs = [0; 512];
    fs[..2].copy_from_slice(&2u16.to_le_bytes());
    fs[2] = 1;
    fs[3] = 2;
    fs[4] = 1;
    let mut hashes = Vec::new();
    for block in data.chunks(512) {
        hashes.extend_from_slice(&Sha256::digest(block));
    }
    fs[8..40].copy_from_slice(&Sha256::digest(&hashes));
    p32(&mut fs, 40, 512);
    p32(&mut fs, 44, 2);
    let data_offset = hashes.len().div_ceil(512) * 512;
    p64(&mut fs, 0x38, hashes.len() as u64);
    p64(&mut fs, 0x40, data_offset as u64);
    p64(&mut fs, 0x48, data.len() as u64);
    p64(&mut fs, 0x140, UPPER);
    let mut raw = hashes;
    raw.resize(data_offset, 0);
    raw.extend_from_slice(data);
    (fs, raw)
}

pub(super) fn tree(
    header: &mut [u8],
    size: usize,
    entries: &[(u64, u64, u32, u32)],
    end: u64,
) -> Vec<u8> {
    header[..4].copy_from_slice(b"BKTR");
    p32(header, 4, 1);
    p32(header, 8, entries.len() as u32);
    let capacity = (0x4000 - 16) / size;
    let sets = entries.len().div_ceil(capacity);
    assert!(sets <= 2046);
    let mut table = vec![0; (sets + 1) * 0x4000];
    p32(&mut table, 4, sets as u32);
    p64(&mut table, 8, end);
    for (set, chunk) in entries.chunks(capacity).enumerate() {
        p64(&mut table, 16 + set * 8, chunk[0].0);
        let begin = (set + 1) * 0x4000;
        p32(&mut table, begin, set as u32);
        p32(&mut table, begin + 4, chunk.len() as u32);
        let set_end = entries.get((set + 1) * capacity).map_or(end, |e| e.0);
        p64(&mut table, begin + 8, set_end);
        for (i, (start, physical, kind, physical_size)) in chunk.iter().enumerate() {
            let at = begin + 16 + i * size;
            p64(&mut table, at, *start);
            if size == 16 {
                p32(&mut table, at + 12, *kind);
            } else {
                p64(&mut table, at + 8, *physical);
                if size == 20 {
                    p32(&mut table, at + 16, *kind);
                } else {
                    table[at + 16] = *kind as u8;
                    p32(&mut table, at + 20, *physical_size);
                }
            }
        }
    }
    table
}

pub(super) fn archive(fs: &[u8; 512], mut body: Vec<u8>, encrypted: bool) -> Vec<u8> {
    body.resize(body.len().div_ceil(512) * 512, 0);
    let mut nca = vec![0; 0xc00];
    nca[0x200..0x204].copy_from_slice(b"NCA3");
    let length = 0xc00 + body.len();
    p64(&mut nca, 0x208, length as u64);
    p64(&mut nca, 0x210, 0x53594e5448455449);
    p32(&mut nca, 0x240, 6);
    p32(&mut nca, 0x244, (length / 512) as u32);
    nca[0x400..0x600].copy_from_slice(fs);
    for (i, key) in [[0x44; 16], [0x55; 16], CONTENT].iter().enumerate() {
        nca[0x300 + i * 16..0x310 + i * 16].copy_from_slice(&ecb(&AREA, key));
    }
    hash_header(&mut nca);
    nca.extend_from_slice(&body);
    if encrypted {
        let cipher = Xts128::new(
            Aes128::new((&HEADER[..16]).try_into().map(<&[u8; 16]>::into).unwrap()),
            Aes128::new((&HEADER[16..]).try_into().map(<&[u8; 16]>::into).unwrap()),
        );
        for (i, sector) in nca[..0xc00].chunks_exact_mut(512).enumerate() {
            cipher.encrypt_sector(sector, Array((i as u128).to_be_bytes()));
        }
    }
    nca
}

pub(super) fn open(data: Vec<u8>, encrypted: bool) -> NcaArchive<Cursor<Vec<u8>>> {
    NcaArchive::open(
        Cursor::new(data),
        if encrypted {
            NcaEncoding::Encrypted
        } else {
            NcaEncoding::Decrypted
        },
        Some(&HEADER),
        NcaLimits::default(),
    )
    .unwrap()
}

pub(super) fn patch_fixture(encrypted: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let base_data: Vec<_> = (0..1500).map(|i| (i * 17) as u8).collect();
    let mut updated = base_data.clone();
    updated[..512].fill(0xa5);
    updated[1024..].fill(0x5a);
    let (fs, mut base) = sha(&base_data);
    let mut bfs = fs;
    bfs[4] = if encrypted { 3 } else { 1 };
    if encrypted {
        ctr(&mut base, 0xc00, UPPER);
    }
    let base = archive(&bfs, base, encrypted);
    let (mut fs, mut patch) = sha(&updated);
    fs[4] = 4;
    patch.resize(0x1000, 0);
    let reloc = tree(
        &mut fs[0x110..0x120],
        20,
        &[(0, 0, 1, 0), (1024, 1024, 0, 0), (1536, 1536, 1, 0)],
        2012,
    );
    p64(&mut fs, 0x100, 0x1000);
    p64(&mut fs, 0x108, reloc.len() as u64);
    patch.extend_from_slice(&reloc);
    let counter = tree(
        &mut fs[0x130..0x140],
        16,
        &[(0, 0, 1, 0), (1024, 0, 2, 0)],
        0x1000,
    );
    p64(&mut fs, 0x120, patch.len() as u64);
    p64(&mut fs, 0x128, counter.len() as u64);
    patch.extend_from_slice(&counter);
    if encrypted {
        ctr(&mut patch[..1024], 0xc00, (UPPER & 0xffffffff00000000) | 1);
        ctr(
            &mut patch[1024..0x1000],
            0x1000,
            (UPPER & 0xffffffff00000000) | 2,
        );
        ctr(&mut patch[0x1000..], 0x1c00, UPPER);
    }
    (base, archive(&fs, patch, encrypted), updated)
}

pub(super) fn compression_fixture() -> (Vec<u8>, Vec<u8>) {
    let decoded: Vec<_> = (0..1200).map(|i| (i % 19) as u8).collect();
    let encoded = lz4_flex::block::compress(&decoded);
    let mut physical = encoded.clone();
    physical.resize(0x1000, 0);
    physical[512..518].copy_from_slice(b"suffix");
    let (mut placeholder, _) = sha(&[]);
    let table = tree(
        &mut placeholder[0x188..0x198],
        24,
        &[
            (0, 0, 3, encoded.len() as u32),
            (1200, 0, 1, 0),
            (1216, 512, 0, 0),
        ],
        1222,
    );
    physical.extend_from_slice(&table);
    let (mut fs, raw) = sha(&physical);
    fs[0x188..0x198].copy_from_slice(&placeholder[0x188..0x198]);
    p64(&mut fs, 0x178, 0x1000);
    p64(&mut fs, 0x180, table.len() as u64);
    let mut expected = decoded;
    expected.extend_from_slice(&[0; 16]);
    expected.extend_from_slice(b"suffix");
    (archive(&fs, raw, false), expected)
}

pub(super) fn sparse_fixture(encrypted: bool) -> (Vec<u8>, Vec<u8>) {
    let mut expected = vec![0x5b; 1500];
    expected[512..1024].fill(0);
    let (mut fs, logical) = sha(&expected);
    fs[4] = if encrypted { 3 } else { 1 };
    let mut physical = logical.clone();
    physical.resize(0x1000, 0);
    if encrypted {
        ctr(&mut physical, 0xc00, UPPER);
    }
    let table = tree(
        &mut fs[0x158..0x168],
        20,
        &[(0, 0, 0, 0), (1024, 0, 1, 0), (1536, 1536, 0, 0)],
        0x2000,
    );
    let meta_offset = 0x1000;
    p64(&mut fs, 0x148, meta_offset);
    p64(&mut fs, 0x150, table.len() as u64);
    p64(&mut fs, 0x168, 0xc00);
    fs[0x170..0x172].copy_from_slice(&3u16.to_le_bytes());
    let mut table = table;
    ctr(&mut table, 0x1c00, (UPPER & 0xffffffff00000000) | (3 << 16));
    physical.extend_from_slice(&table);
    let mut nca = archive(&fs, physical, false);
    p32(&mut nca, 0x244, (6 + 0x2000 / 512) as u32);
    hash_header(&mut nca);
    if encrypted {
        let cipher = Xts128::new(
            Aes128::new_from_slice(&HEADER[..16]).unwrap(),
            Aes128::new_from_slice(&HEADER[16..]).unwrap(),
        );
        for (i, sector) in nca[..0xc00].chunks_exact_mut(512).enumerate() {
            cipher.encrypt_sector(sector, Array((i as u128).to_be_bytes()));
        }
        let mut hole = vec![0; 512];
        ctr(&mut hole, 0x1000, UPPER);
        expected[512..1024].copy_from_slice(&hole);
    }
    (nca, expected)
}

pub(super) fn nca0(encrypted: bool, romfs: bool) -> (Vec<u8>, Vec<u8>) {
    let expected: Vec<_> = (0..700).map(|i| (i * 13) as u8).collect();
    let (mut fs, raw) = if !romfs {
        let (mut fs, raw) = sha(&expected);
        p64(&mut fs, 0x30, 512);
        p64(&mut fs, 0x40, 1024);
        (fs, raw)
    } else {
        let mut leaf = expected.clone();
        leaf.resize(1024, 0);
        let hashes: Vec<_> = leaf.chunks(512).flat_map(Sha256::digest).collect();
        let mut hash_block = [0; 512];
        hash_block[..hashes.len()].copy_from_slice(&hashes);
        let mut fs = [0; 512];
        fs[2] = 0;
        fs[3] = 3;
        fs[4] = 1;
        fs[8..12].copy_from_slice(b"IVFC");
        p32(&mut fs, 12, 0x20000);
        p32(&mut fs, 16, 32);
        p32(&mut fs, 20, 3);
        p64(&mut fs, 0x20, hashes.len() as u64);
        p32(&mut fs, 0x28, 9);
        p64(&mut fs, 0x30, 512);
        p64(&mut fs, 0x38, expected.len() as u64);
        p32(&mut fs, 0x40, 9);
        fs[0xc8..0xe8].copy_from_slice(&Sha256::digest(hash_block));
        let mut raw = hash_block.to_vec();
        raw.extend_from_slice(&expected);
        (fs, raw)
    };
    fs[..2].copy_from_slice(&0u16.to_le_bytes());
    let mut body = fs.to_vec();
    body.extend_from_slice(&raw);
    let mut nca = archive(&fs, body, false);
    nca[0x203] = b'0';
    nca[0x400..0xc00].fill(0);
    if encrypted {
        let body_cipher = Xts128::new(
            Aes128::new_from_slice(&[0x44; 16]).unwrap(),
            Aes128::new_from_slice(&[0x55; 16]).unwrap(),
        );
        for (i, sector) in nca[0x400..].chunks_exact_mut(512).enumerate() {
            body_cipher.encrypt_sector(sector, Array((i as u128).to_be_bytes()));
        }
        let header_cipher = Xts128::new(
            Aes128::new_from_slice(&HEADER[..16]).unwrap(),
            Aes128::new_from_slice(&HEADER[16..]).unwrap(),
        );
        for (i, sector) in nca[..0x400].chunks_exact_mut(512).enumerate() {
            header_cipher.encrypt_sector(sector, Array((i as u128).to_be_bytes()));
        }
    }
    (nca, expected)
}

pub(super) fn many_patch_tables() -> (Vec<u8>, Vec<u8>) {
    let (bfs, base_body) = sha(&[1; 1500]);
    let base = archive(&bfs, base_body, false);
    let (mut fs, mut body) = sha(&[1; 1500]);
    fs[4] = 4;
    body.resize(0x1000, 0);
    let entries: Vec<_> = (0..1000).map(|i| (i, i, 1, 0)).collect();
    let relocation = tree(&mut fs[0x110..0x120], 20, &entries, 2012);
    p64(&mut fs, 0x100, 0x1000);
    p64(&mut fs, 0x108, relocation.len() as u64);
    body.extend_from_slice(&relocation);
    let entries: Vec<_> = (0..1000).map(|i| (i, 0, UPPER as u32, 0)).collect();
    let counters = tree(&mut fs[0x130..0x140], 16, &entries, 0x1000);
    p64(&mut fs, 0x120, body.len() as u64);
    p64(&mut fs, 0x128, counters.len() as u64);
    body.extend_from_slice(&counters);
    ctr(&mut body, 0xc00, UPPER);
    (base, archive(&fs, body, true))
}

pub(super) fn compression_storage(
    mut physical: Vec<u8>,
    entries: &[(u64, u64, u32, u32)],
    end: u64,
) -> Vec<u8> {
    let offset = physical.len().max(0x1000).div_ceil(512) * 512;
    physical.resize(offset, 0);
    let mut header = [0; 512];
    let table = tree(&mut header[0x188..0x198], 24, entries, end);
    physical.extend_from_slice(&table);
    let (mut fs, raw) = sha(&physical);
    fs[0x188..0x198].copy_from_slice(&header[0x188..0x198]);
    p64(&mut fs, 0x178, offset as u64);
    p64(&mut fs, 0x180, table.len() as u64);
    archive(&fs, raw, false)
}

pub(super) type ObservedArchive = (
    NcaArchive<ObservedSource>,
    std::rc::Rc<std::cell::Cell<usize>>,
    std::rc::Rc<std::cell::Cell<Option<u64>>>,
);

pub(super) fn observed(data: Vec<u8>, limits: NcaLimits) -> ObservedArchive {
    observed_encoding(data, NcaEncoding::Decrypted, limits)
}

pub(super) fn observed_encoding(
    data: Vec<u8>,
    encoding: NcaEncoding,
    limits: NcaLimits,
) -> ObservedArchive {
    let reads = std::rc::Rc::new(std::cell::Cell::new(0));
    let fail = std::rc::Rc::new(std::cell::Cell::new(None));
    let source = ObservedSource {
        data: Cursor::new(data),
        reads: reads.clone(),
        fail_at: fail.clone(),
    };
    (
        NcaArchive::open(source, encoding, Some(&HEADER), limits).unwrap(),
        reads,
        fail,
    )
}

pub(super) fn romfs_payload(data: &[u8]) -> Vec<u8> {
    // One root directory and one file, with single-bucket directory/file hash tables.
    let mut bytes = vec![0; 176];
    for (at, value) in [
        (0, 80),
        (8, 80),
        (16, 4),
        (24, 84),
        (32, 24),
        (40, 108),
        (48, 4),
        (56, 112),
        (64, 40),
        (72, 176),
    ] {
        p64(&mut bytes, at, value);
    }
    for at in [88, 92, 100, 116, 136] {
        p32(&mut bytes, at, u32::MAX);
    }
    p64(&mut bytes, 128, data.len() as u64);
    p32(&mut bytes, 140, 7);
    bytes[144..151].copy_from_slice(b"payload");
    bytes.extend_from_slice(data);
    bytes
}

pub(super) fn ivfc(data: &[u8]) -> ([u8; 512], Vec<u8>) {
    let mut padded = data.to_vec();
    padded.resize(padded.len().div_ceil(512) * 512, 0);
    let hashes: Vec<_> = padded.chunks(512).flat_map(Sha256::digest).collect();
    assert!(hashes.len() <= 512);
    let mut hash_block = [0; 512];
    hash_block[..hashes.len()].copy_from_slice(&hashes);
    let mut fs = [0; 512];
    fs[..2].copy_from_slice(&2u16.to_le_bytes());
    fs[2] = 0;
    fs[3] = 3;
    fs[4] = 1;
    fs[8..12].copy_from_slice(b"IVFC");
    p32(&mut fs, 12, 0x20000);
    p32(&mut fs, 16, 32);
    p32(&mut fs, 20, 3);
    p64(&mut fs, 0x20, hashes.len() as u64);
    p32(&mut fs, 0x28, 9);
    p64(&mut fs, 0x30, 512);
    p64(&mut fs, 0x38, data.len() as u64);
    p32(&mut fs, 0x40, 9);
    fs[0xc8..0xe8].copy_from_slice(&Sha256::digest(hash_block));
    p64(&mut fs, 0x140, UPPER);
    let mut raw = hash_block.to_vec();
    raw.extend_from_slice(data);
    (fs, raw)
}

pub(super) fn relocation_body(
    fs: &mut [u8; 512],
    mut raw: Vec<u8>,
    encrypted: bool,
    entries: &[(u64, u64, u32, u32)],
    end: u64,
) -> Vec<u8> {
    fs[4] = 4;
    let offset = raw.len().max(0x1000).div_ceil(512) * 512;
    raw.resize(offset, 0);
    let table = tree(&mut fs[0x110..0x120], 20, entries, end);
    p64(fs, 0x100, offset as u64);
    p64(fs, 0x108, table.len() as u64);
    raw.extend_from_slice(&table);
    let counters = tree(
        &mut fs[0x130..0x140],
        16,
        &[(0, 0, 1, 0), (512, 0, 2, 0)],
        offset as u64,
    );
    p64(fs, 0x120, raw.len() as u64);
    p64(fs, 0x128, counters.len() as u64);
    raw.extend_from_slice(&counters);
    if encrypted {
        ctr(&mut raw[..512], 0xc00, (UPPER & 0xffffffff00000000) | 1);
        ctr(
            &mut raw[512..offset],
            0xe00,
            (UPPER & 0xffffffff00000000) | 2,
        );
        ctr(&mut raw[offset..], 0xc00 + offset as u64, UPPER);
    }
    raw
}

pub(super) fn romfs_update_fixture(encrypted: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let original: Vec<_> = (0..1500).map(|i| (i * 17) as u8).collect();
    let mut changed = original.clone();
    changed[..512].fill(0xa5);
    changed[1024..].fill(0x5a);
    let base_image = romfs_payload(&original);
    let expected = romfs_payload(&changed);
    let (mut bfs, mut raw) = ivfc(&base_image);
    bfs[4] = if encrypted { 3 } else { 1 };
    if encrypted {
        ctr(&mut raw, 0xc00, UPPER);
    }
    let base = archive(&bfs, raw, encrypted);
    let (mut fs, raw) = ivfc(&expected);
    let end = raw.len() as u64;
    let patch = relocation_body(
        &mut fs,
        raw,
        encrypted,
        &[(0, 0, 1, 0), (1200, 1200, 0, 0), (1712, 1712, 1, 0)],
        end,
    );
    (base, archive(&fs, patch, encrypted), expected)
}

pub(super) fn combined_layers_fixture(encrypted: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let first = lz4_flex::block::compress(&vec![0x2a; 1200]);
    let changed = lz4_flex::block::compress(&vec![0x5b; 1200]);
    assert_eq!(first.len(), changed.len());
    let mut physical = first.clone();
    physical.resize(518, 0);
    physical[512..].copy_from_slice(b"suffix");
    let entries = [
        (0, 0, 3, first.len() as u32),
        (1200, 0, 1, 0),
        (1216, 512, 0, 0),
    ];
    let mut base = compression_storage(physical, &entries, 1222);
    let mut fs: [u8; 512] = base[0x400..0x600].try_into().unwrap();
    let data_offset = u64::from_le_bytes(fs[0x40..0x48].try_into().unwrap()) as usize;
    let mut raw = base[0xc00..].to_vec();
    raw[data_offset..data_offset + changed.len()].copy_from_slice(&changed);
    // Rebuild the SHA hierarchy for changed compressed bytes, retaining the original compression table.
    let physical = raw[data_offset..].to_vec();
    let (mut updated_fs, updated) = sha(&physical);
    updated_fs[0x178..0x198].copy_from_slice(&fs[0x178..0x198]);
    fs[4] = if encrypted { 3 } else { 1 };
    base[0x400..0x600].copy_from_slice(&fs);
    hash_header(&mut base);
    if encrypted {
        ctr(&mut base[0xc00..], 0xc00, UPPER);
        encrypt_test_header(&mut base);
    }
    let begin = data_offset as u64 + 512;
    let end = begin + 512;
    let composite_end = updated.len() as u64;
    let mut body = relocation_body(
        &mut updated_fs,
        updated,
        encrypted,
        &[(0, 0, 1, 0), (begin, begin, 0, 0), (end, end, 1, 0)],
        composite_end,
    );
    // Swap two physical blocks to exercise sparse resolution before CTREx and relocation.
    let virtual_size = body.len();
    for index in 0..512 {
        body.swap(index, index + 512);
    }
    let sparse = tree(
        &mut updated_fs[0x158..0x168],
        20,
        &[(0, 512, 0, 0), (512, 0, 0, 0), (1024, 1024, 0, 0)],
        virtual_size as u64,
    );
    p64(&mut updated_fs, 0x148, virtual_size as u64);
    p64(&mut updated_fs, 0x150, sparse.len() as u64);
    p64(&mut updated_fs, 0x168, 0xc00);
    updated_fs[0x170..0x172].copy_from_slice(&3u16.to_le_bytes());
    let mut sparse = sparse;
    ctr(
        &mut sparse,
        0xc00 + virtual_size as u64,
        (UPPER & 0xffffffff00000000) | (3 << 16),
    );
    body.extend_from_slice(&sparse);
    let mut patch = archive(&updated_fs, body, false);
    p32(&mut patch, 0x244, 6 + (virtual_size / 512) as u32);
    hash_header(&mut patch);
    if encrypted {
        encrypt_test_header(&mut patch);
    }
    let mut expected = vec![0x5b; 1200];
    expected.extend_from_slice(&[0; 16]);
    expected.extend_from_slice(b"suffix");
    (base, patch, expected)
}

pub(super) fn encrypt_test_header(bytes: &mut [u8]) {
    let cipher = Xts128::new(
        Aes128::new_from_slice(&HEADER[..16]).unwrap(),
        Aes128::new_from_slice(&HEADER[16..]).unwrap(),
    );
    for (index, sector) in bytes[..0xc00].chunks_exact_mut(512).enumerate() {
        cipher.encrypt_sector(sector, Array((index as u128).to_be_bytes()));
    }
}

pub(super) fn many_sparse_base() -> Vec<u8> {
    let (mut fs, mut physical) = sha(&[1; 1500]);
    physical.resize(physical.len().div_ceil(512) * 512, 0);
    let virtual_size = physical.len();
    let entries: Vec<_> = (0..1000).map(|i| (i, i, 0, 0)).collect();
    let mut table = tree(&mut fs[0x158..0x168], 20, &entries, virtual_size as u64);
    p64(&mut fs, 0x148, virtual_size as u64);
    p64(&mut fs, 0x150, table.len() as u64);
    p64(&mut fs, 0x168, 0xc00);
    fs[0x170..0x172].copy_from_slice(&3u16.to_le_bytes());
    ctr(
        &mut table,
        0xc00 + virtual_size as u64,
        (UPPER & 0xffffffff00000000) | (3 << 16),
    );
    physical.extend_from_slice(&table);
    let mut bytes = archive(&fs, physical, false);
    p32(&mut bytes, 0x244, 6 + (virtual_size / 512) as u32);
    hash_header(&mut bytes);
    bytes
}

pub(super) struct ObservedSource {
    data: Cursor<Vec<u8>>,
    reads: std::rc::Rc<std::cell::Cell<usize>>,
    fail_at: std::rc::Rc<std::cell::Cell<Option<u64>>>,
}

impl Read for ObservedSource {
    fn read(&mut self, data: &mut [u8]) -> std::io::Result<usize> {
        self.reads.set(self.reads.get() + 1);
        if self.fail_at.get().is_some_and(|at| {
            self.data.position() <= at && at < self.data.position() + data.len() as u64
        }) {
            if !data.is_empty() {
                data[0] = 0x12;
            }
            return Err(std::io::Error::other("synthetic backing failure"));
        }
        self.data.read(data)
    }
}

impl Seek for ObservedSource {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        self.data.seek(from)
    }
}
