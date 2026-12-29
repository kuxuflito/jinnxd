//! Synthetic NCZ files built from a synthetic NCA. No game data or key material.
use aes::{
    Aes128,
    cipher::{KeyIvInit, StreamCipher, StreamCipherSeek},
};
use jinnxd_content::ncz::{NCA_HEADER_LENGTH, NczHeader};
use sha2::{Digest, Sha256};
use std::io::Cursor;

const KEY: [u8; 16] = [0x5a; 16];
const UPPER: u64 = 0x0000_0002_0000_0001;
/// An unencrypted range followed by an AES-CTR section; the CTR section ends
/// inside the last block so the block form has a short final block.
const PLAIN_LENGTH: usize = 0x1_2000;
/// The start of the unencrypted range that compressors leave out of the
/// section table when the NCA's first section starts after the header.
const LEADING_LENGTH: u64 = 0x1000;
const CTR_LENGTH: usize = 0x2_3450;
const BLOCK_EXPONENT: u8 = 14;
const LEVEL: i32 = 3;

/// Bytes that alternate between zero runs, which compress, and noise, which
/// does not, so the block form has compressed and stored blocks.
fn bytes(length: usize, mut seed: u64) -> Vec<u8> {
    (0..length)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            if (i >> 15) % 2 == 0 { seed as u8 } else { 0 }
        })
        .collect()
}

/// The NCA body after its header, decrypted, and the whole original NCA.
fn synthetic_nca() -> (Vec<u8>, Vec<u8>) {
    let ctr_offset = NCA_HEADER_LENGTH as usize + PLAIN_LENGTH;
    let mut body = bytes(PLAIN_LENGTH, 2);
    body.extend(bytes(CTR_LENGTH, 3));
    let mut nca = bytes(NCA_HEADER_LENGTH as usize, 1);
    nca.extend(&body);
    let mut iv = [0; 16];
    iv[..8].copy_from_slice(&UPPER.to_be_bytes());
    let mut cipher = ctr::Ctr64BE::<Aes128>::new(&KEY.into(), &iv.into());
    cipher.seek(ctr_offset as u64);
    cipher.apply_keystream(&mut nca[ctr_offset..]);
    (body, nca)
}

/// Section table rows: offset, size, encryption type, key, counter upper half.
type Sections = [(u64, u64, u64, [u8; 16], u64); 2];
const CTR_SECTION: (u64, u64, u64, [u8; 16], u64) = (
    NCA_HEADER_LENGTH + PLAIN_LENGTH as u64,
    CTR_LENGTH as u64,
    3,
    KEY,
    UPPER,
);
/// Every byte after the header is in a section.
const FULL_TABLE: Sections = [
    (NCA_HEADER_LENGTH, PLAIN_LENGTH as u64, 1, [0; 16], 0),
    CTR_SECTION,
];
/// The first section starts after the header; the bytes before it have no entry.
const LATE_FIRST_SECTION: Sections = [
    (
        NCA_HEADER_LENGTH + LEADING_LENGTH,
        PLAIN_LENGTH as u64 - LEADING_LENGTH,
        1,
        [0; 16],
        0,
    ),
    CTR_SECTION,
];

/// The NCA header region and section table that every NCZ form starts with.
fn ncz_head(nca: &[u8], sections: &Sections) -> Vec<u8> {
    let mut ncz = nca[..NCA_HEADER_LENGTH as usize].to_vec();
    ncz.extend(b"NCZSECTN");
    ncz.extend((sections.len() as u64).to_le_bytes());
    for &(offset, size, encryption, key, upper) in sections {
        ncz.extend(offset.to_le_bytes());
        ncz.extend(size.to_le_bytes());
        ncz.extend(encryption.to_le_bytes());
        ncz.extend([0; 8]);
        ncz.extend(key);
        ncz.extend(upper.to_be_bytes());
        ncz.extend([0; 8]);
    }
    ncz
}

fn solid_ncz(body: &[u8], nca: &[u8], sections: &Sections) -> Vec<u8> {
    let mut ncz = ncz_head(nca, sections);
    ncz.extend(zstd::encode_all(body, LEVEL).unwrap());
    ncz
}

fn block_ncz(body: &[u8], nca: &[u8], sections: &Sections) -> Vec<u8> {
    let blocks: Vec<Vec<u8>> = body
        .chunks(1 << BLOCK_EXPONENT)
        .map(|block| {
            let compressed = zstd::bulk::compress(block, LEVEL).unwrap();
            if compressed.len() < block.len() {
                compressed
            } else {
                block.to_vec()
            }
        })
        .collect();
    assert!(
        blocks
            .iter()
            .any(|block| block.len() == 1 << BLOCK_EXPONENT)
    );
    let mut ncz = ncz_head(nca, sections);
    ncz.extend(b"NCZBLOCK");
    ncz.extend([2, 1, 0, BLOCK_EXPONENT]);
    ncz.extend((blocks.len() as u32).to_le_bytes());
    ncz.extend((body.len() as u64).to_le_bytes());
    for block in &blocks {
        ncz.extend((block.len() as u32).to_le_bytes());
    }
    ncz.extend(blocks.concat());
    ncz
}

#[test]
fn solid_and_block_ncz_decompress_to_the_original_nca() {
    let (body, nca) = synthetic_nca();
    let forms = [FULL_TABLE, LATE_FIRST_SECTION]
        .iter()
        .flat_map(|sections| {
            [
                solid_ncz(&body, &nca, sections),
                block_ncz(&body, &nca, sections),
            ]
        });
    for ncz in forms {
        let header = NczHeader::read(&mut Cursor::new(&ncz)).unwrap();
        assert_eq!(header.nca_size(), nca.len() as u64);
        let mut output = Vec::new();
        let digest = header.decompress(Cursor::new(&ncz), &mut output).unwrap();
        assert!(output == nca, "decompressed NCZ differs from the NCA");
        assert_eq!(digest, Sha256::digest(&nca)[..]);
    }
}
