//! Independent synthetic archive writer; no production NCA encoding helpers.
use aes::{
    Aes128,
    cipher::{Array, BlockCipherEncrypt, KeyInit},
};
use sha2::{Digest, Sha256};
use xts_mode::Xts128;

pub const HEADER: [u8; 32] = [0x41; 32];
pub const AREA: [u8; 16] = [0x52; 16];
pub const TITLE: [u8; 16] = [0x63; 16];
pub const KEK: [u8; 16] = [0x74; 16];
pub const MARKER: u64 = 0x53594e5448455449;
const COUNTER: u64 = 0x193857abcd987621;
pub fn payload() -> Vec<u8> {
    (0..1099)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
        .collect()
}
fn u32at(b: &mut [u8], at: usize, n: u32) {
    b[at..at + 4].copy_from_slice(&n.to_le_bytes());
}
fn u64at(b: &mut [u8], at: usize, n: u64) {
    b[at..at + 8].copy_from_slice(&n.to_le_bytes());
}
pub fn ecb(key: &[u8; 16], bytes: &[u8; 16]) -> [u8; 16] {
    let mut block = Array(*bytes);
    Aes128::new_from_slice(key)
        .unwrap()
        .encrypt_block(&mut block);
    block.into()
}
fn hash(b: &[u8], padded: bool) -> Vec<u8> {
    if padded {
        let mut p = [0; 512];
        p[..b.len()].copy_from_slice(b);
        Sha256::digest(p).to_vec()
    } else {
        Sha256::digest(b).to_vec()
    }
}
fn filesystem(romfs: bool) -> Vec<u8> {
    let data = payload();
    if !romfs {
        let mut b = vec![0; 48];
        b[..4].copy_from_slice(b"PFS0");
        u32at(&mut b, 4, 1);
        u32at(&mut b, 8, 8);
        u64at(&mut b, 24, data.len() as u64);
        b[40..48].copy_from_slice(b"payload\0");
        b.extend(data);
        return b;
    }
    // One root directory, one named file, and single-bucket hash tables.
    let mut b = vec![0; 176];
    for (at, n) in [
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
        u64at(&mut b, at, n);
    }
    for at in [88, 92, 100, 116, 136] {
        u32at(&mut b, at, u32::MAX);
    }
    u64at(&mut b, 128, data.len() as u64);
    u32at(&mut b, 140, 7);
    b[144..151].copy_from_slice(b"payload");
    b.extend(data);
    b
}
// version, encryption (1/2/3), decrypted, category, generation, title mode,
// stored IVFC levels (2..6), damage (0/1 master/2 payload/3 IVFC parent).
pub fn cases() -> Vec<[u8; 8]> {
    let mut cases = Vec::new();
    for version in [2, 3] {
        for crypto in [1, 2, 3] {
            for decrypted in [0, 1] {
                cases.push([version, crypto, decrypted, 1, 3, 0, 2, 0]);
            }
        }
    }
    for category in 0..3 {
        for generation in 0..=32 {
            cases.push([3, 3, 0, category, generation, 0, 2, 0]);
        }
    }
    for version in [2, 3] {
        for title in [1, 2] {
            cases.push([version, 3, 0, 0, 3, title, 6, 0]);
        }
    }
    for damage in 0..=3 {
        cases.push([3, 3, 0, 2, 3, 0, 6, damage]);
    }
    cases
}
pub fn build(spec: [u8; 8]) -> (Vec<u8>, [Vec<u8>; 2]) {
    let [
        version,
        crypto,
        decrypted,
        category,
        generation,
        rights,
        depth,
        damage,
    ] = spec;
    let plains = [filesystem(false), filesystem(true)];
    let mut b = vec![0; 0xc00];
    b[0x200..0x204].copy_from_slice(b"NCA3");
    b[0x203] = b'0' + version;
    b[0x206] = generation.min(2);
    b[0x220] = generation;
    b[0x207] = category;
    u64at(&mut b, 0x210, MARKER);
    if rights != 0 {
        b[0x230..0x240].fill(0x35);
    }
    for (i, key) in [[0x85; 16], [0x96; 16], TITLE].iter().enumerate() {
        b[0x300 + i * 16..0x310 + i * 16].copy_from_slice(&ecb(&AREA, key));
    }
    for (index, plain) in plains.iter().enumerate() {
        let ivfc = index == 1;
        let fs = 0x400 + index * 512;
        u32at(&mut b, fs, if ivfc { 0x03000002 } else { 0x02010002 });
        b[fs + 4] = crypto;
        u64at(&mut b, fs + 0x140, COUNTER);
        let mut levels = vec![plain.clone()];
        for _ in 1..if ivfc { depth } else { 2 } {
            levels.push(
                levels
                    .last()
                    .unwrap()
                    .chunks(512)
                    .flat_map(|c| hash(c, ivfc))
                    .collect(),
            );
        }
        levels.reverse();
        let master = hash(&levels[0], ivfc);
        if ivfc {
            b[fs + 8..fs + 12].copy_from_slice(b"IVFC");
            u32at(&mut b, fs + 12, 0x20000);
            u32at(&mut b, fs + 16, 32);
            u32at(&mut b, fs + 20, depth as u32 + 1);
            b[fs + 0xc8..fs + 0xe8].copy_from_slice(&master);
        } else {
            b[fs + 8..fs + 40].copy_from_slice(&master);
            u32at(&mut b, fs + 40, 512);
            u32at(&mut b, fs + 44, 2);
        }
        if damage == 1 {
            b[fs + if ivfc { 0xc8 } else { 8 }] ^= 1;
        }
        let start = b.len();
        for (i, level) in levels.iter().enumerate() {
            let at = fs + if ivfc { 0x18 + i * 24 } else { 0x30 + i * 16 };
            let offset = b.len() - start;
            u64at(&mut b, at, offset as u64);
            u64at(&mut b, at + 8, level.len() as u64);
            if ivfc {
                u32at(&mut b, at + 16, 9);
            }
            let pos = b.len();
            b.extend_from_slice(level);
            if damage == 2 && i == levels.len() - 1 {
                b[pos + 513] ^= 1;
            }
            if damage == 3 && ivfc && i == 2 {
                b[pos] ^= 1;
            }
            b.resize(b.len().div_ceil(512) * 512, 0);
        }
        let end = b.len();
        u32at(&mut b, 0x240 + index * 16, (start / 512) as u32);
        u32at(&mut b, 0x244 + index * 16, (end / 512) as u32);
        let digest = Sha256::digest(&b[fs..fs + 512]);
        b[0x280 + index * 32..0x2a0 + index * 32].copy_from_slice(&digest);
        if decrypted == 0 {
            if crypto == 2 {
                let xts = Xts128::new(
                    Aes128::new_from_slice(&[0x85; 16]).unwrap(),
                    Aes128::new_from_slice(&[0x96; 16]).unwrap(),
                );
                for (i, sector) in b[start..].chunks_exact_mut(512).enumerate() {
                    xts.encrypt_sector(sector, Array((i as u128).to_be_bytes()));
                }
            } else if crypto == 3 {
                for (i, block) in b[start..].chunks_exact_mut(16).enumerate() {
                    let mut counter = [0; 16];
                    counter[..8].copy_from_slice(&COUNTER.to_be_bytes());
                    counter[8..].copy_from_slice(&((start / 16 + i) as u64).to_be_bytes());
                    for (byte, mask) in block.iter_mut().zip(ecb(&TITLE, &counter)) {
                        *byte ^= mask;
                    }
                }
            }
        }
    }
    let len = b.len();
    u64at(&mut b, 0x208, len as u64);
    if decrypted == 0 {
        let xts = Xts128::new(
            Aes128::new_from_slice(&HEADER[..16]).unwrap(),
            Aes128::new_from_slice(&HEADER[16..]).unwrap(),
        );
        for (i, sector) in b[..0xc00].chunks_exact_mut(512).enumerate() {
            let tweak = if version == 2 && i >= 2 { 0 } else { i };
            xts.encrypt_sector(sector, Array((tweak as u128).to_be_bytes()));
        }
    }
    (b, plains)
}
