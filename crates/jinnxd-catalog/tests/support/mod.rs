#![expect(
    dead_code,
    reason = "discovery, firmware, installed, launch, reference and runtime tests each use part of the fixture module"
)]
use aes::{
    Aes128,
    cipher::{Array, KeyInit},
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};
use xts_mode::Xts128;
pub const HEADER: [u8; 32] = [0x41; 32];
pub const APP: u64 = 0x0100000012340000;
static NEXT: AtomicUsize = AtomicUsize::new(0);
/// The updates of a title with only `update` selected.
pub fn selecting(update: &Path) -> jinnxd_catalog::TitleUpdates {
    let mut updates = jinnxd_catalog::TitleUpdates::default();
    updates.select(update.to_str().unwrap().into());
    updates
}
pub struct Temp(pub PathBuf);
impl Temp {
    pub fn new() -> Self {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp")
            .join(format!(
                "selection-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}
pub fn put32(b: &mut [u8], at: usize, n: u32) {
    b[at..at + 4].copy_from_slice(&n.to_le_bytes());
}
pub fn put64(b: &mut [u8], at: usize, n: u64) {
    b[at..at + 8].copy_from_slice(&n.to_le_bytes());
}
pub fn pfs(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut b = vec![0; 16 + entries.len() * 24];
    b[..4].copy_from_slice(b"PFS0");
    put32(&mut b, 4, entries.len() as u32);
    let mut names = Vec::new();
    let mut payload = Vec::new();
    for (i, (name, data)) in entries.iter().enumerate() {
        let at = 16 + i * 24;
        put64(&mut b, at, payload.len() as u64);
        put64(&mut b, at + 8, data.len() as u64);
        put32(&mut b, at + 16, names.len() as u32);
        names.extend(name.bytes());
        names.push(0);
        payload.extend_from_slice(data);
    }
    put32(&mut b, 8, names.len() as u32);
    b.extend(names);
    b.extend(payload);
    b
}
pub fn rom(name: &str, data: &[u8]) -> Vec<u8> {
    let meta = (32 + name.len()).div_ceil(4) * 4;
    let mut b = vec![0; 112 + meta];
    for (at, n) in [
        (0, 80),
        (8, 80),
        (16, 4),
        (24, 84),
        (32, 24),
        (40, 108),
        (48, 4),
        (56, 112),
        (64, meta as u64),
        (72, (112 + meta) as u64),
    ] {
        put64(&mut b, at, n);
    }
    for at in [88, 92, 100, 116, 136] {
        put32(&mut b, at, u32::MAX);
    }
    put64(&mut b, 128, data.len() as u64);
    put32(&mut b, 140, name.len() as u32);
    b[144..144 + name.len()].copy_from_slice(name.as_bytes());
    b.extend(data);
    b
}
pub fn nso(marker: u8) -> Vec<u8> {
    let mut b = vec![0; 0x10c];
    b[..4].copy_from_slice(b"NSO0");
    for (at, file, mem) in [(0x10, 0x100, 0), (0x20, 0x104, 0x10), (0x30, 0x108, 0x20)] {
        put32(&mut b, at, file);
        put32(&mut b, at + 4, mem);
        put32(&mut b, at + 8, 4);
    }
    b[0x40..0x60].fill(marker);
    b[0x100..].fill(marker);
    b
}
pub fn nacp(version: &str) -> Vec<u8> {
    let mut b = vec![0; 0x4000];
    b[..4].copy_from_slice(b"Game");
    b[0x200..0x204].copy_from_slice(b"Team");
    b[0x3060..0x3060 + version.len()].copy_from_slice(version.as_bytes());
    b
}
pub fn nca(title: u64, kind: u8, sections: &[(usize, bool, Vec<u8>)]) -> Vec<u8> {
    let mut b = vec![0; 0xc00];
    b[0x200..0x204].copy_from_slice(b"NCA3");
    b[0x205] = kind;
    put64(&mut b, 0x210, title);
    for (index, is_rom, data) in sections {
        let fs = 0x400 + index * 512;
        put32(&mut b, fs, if *is_rom { 0x03000002 } else { 0x02010002 });
        b[fs + 4] = 1;
        let hash_part = |part: &[u8]| {
            if *is_rom {
                let mut padded = [0; 4096];
                padded[..part.len()].copy_from_slice(part);
                Sha256::digest(padded).to_vec()
            } else {
                Sha256::digest(part).to_vec()
            }
        };
        let hashes: Vec<u8> = data.chunks(4096).flat_map(hash_part).collect();
        let start = b.len();
        if *is_rom {
            b[fs + 8..fs + 12].copy_from_slice(b"IVFC");
            put32(&mut b, fs + 12, 0x20000);
            put32(&mut b, fs + 16, 32);
            put32(&mut b, fs + 20, 3);
        } else {
            put32(&mut b, fs + 0x28, 4096);
            put32(&mut b, fs + 0x2c, 2);
        }
        for (level, part) in [hashes.as_slice(), data.as_slice()].into_iter().enumerate() {
            let at = fs
                + if *is_rom {
                    0x18 + level * 24
                } else {
                    0x30 + level * 16
                };
            let offset = b.len() - start;
            put64(&mut b, at, offset as u64);
            put64(&mut b, at + 8, part.len() as u64);
            if *is_rom {
                put32(&mut b, at + 16, 12);
            }
            b.extend_from_slice(part);
            b.resize(b.len().div_ceil(512) * 512, 0);
        }
        let master = fs + if *is_rom { 0xc8 } else { 8 };
        b[master..master + 32].copy_from_slice(&hash_part(&hashes));
        let end = b.len();
        put32(&mut b, 0x240 + index * 16, (start / 512) as u32);
        put32(&mut b, 0x244 + index * 16, (end / 512) as u32);
        let hash = Sha256::digest(&b[fs..fs + 512]);
        b[0x280 + index * 32..0x2a0 + index * 32].copy_from_slice(&hash);
    }
    let size = b.len();
    put64(&mut b, 0x208, size as u64);
    let cipher = Xts128::new(
        Aes128::new_from_slice(&HEADER[..16]).unwrap(),
        Aes128::new_from_slice(&HEADER[16..]).unwrap(),
    );
    for (i, sector) in b[..0xc00].chunks_exact_mut(512).enumerate() {
        cipher.encrypt_sector(sector, Array((i as u128).to_be_bytes()));
    }
    b
}
pub fn hex(id: u8) -> String {
    format!("{:032x}", id as u128)
}
pub fn set_section_encryption(mut bytes: Vec<u8>, index: usize, encryption: u8) -> Vec<u8> {
    let cipher = Xts128::new(
        Aes128::new_from_slice(&HEADER[..16]).unwrap(),
        Aes128::new_from_slice(&HEADER[16..]).unwrap(),
    );
    for (i, sector) in bytes[..0xc00].chunks_exact_mut(512).enumerate() {
        cipher.decrypt_sector(sector, Array((i as u128).to_be_bytes()));
    }
    let start = 0x400 + index * 512;
    bytes[start + 4] = encryption;
    let hash = Sha256::digest(&bytes[start..start + 512]);
    bytes[0x280 + index * 32..0x2a0 + index * 32].copy_from_slice(&hash);
    for (i, sector) in bytes[..0xc00].chunks_exact_mut(512).enumerate() {
        cipher.encrypt_sector(sector, Array((i as u128).to_be_bytes()));
    }
    bytes
}
pub fn nro(control: &[u8], romfs: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 0x90];
    bytes[0x10..0x14].copy_from_slice(b"NRO0");
    put32(&mut bytes, 0x18, 0x90);
    for (at, start, len) in [(0x20, 0, 0x80), (0x28, 0x80, 8), (0x30, 0x88, 8)] {
        put32(&mut bytes, at, start);
        put32(&mut bytes, at + 4, len);
    }
    let mut aset = vec![0; 0x38];
    aset[..4].copy_from_slice(b"ASET");
    put64(&mut aset, 0x18, 0x38);
    put64(&mut aset, 0x20, control.len() as u64);
    put64(&mut aset, 0x28, (0x38 + control.len()) as u64);
    put64(&mut aset, 0x30, romfs.len() as u64);
    bytes.extend(aset);
    bytes.extend(control);
    bytes.extend(romfs);
    bytes
}
pub fn cnmt(
    title: u64,
    kind: u8,
    app: u64,
    version: u32,
    contents: &[(u8, u8, u8, [u8; 32])],
    metas: &[u64],
) -> Vec<u8> {
    let extra = if kind == 0x80 || kind == 0x81 || kind == 0x82 {
        16
    } else {
        0
    };
    let mut b = vec![
        0;
        0x20 + extra
            + contents.len() * 0x38
            + metas.len() * 16
            + if kind == 0x81 { 0x1c } else { 0 }
            + 32
    ];
    put64(&mut b, 0, title);
    put32(&mut b, 8, version);
    b[0xc] = kind;
    b[0xe..0x10].copy_from_slice(&(extra as u16).to_le_bytes());
    b[0x10..0x12].copy_from_slice(&(contents.len() as u16).to_le_bytes());
    b[0x12..0x14].copy_from_slice(&(metas.len() as u16).to_le_bytes());
    if extra != 0 {
        put64(&mut b, 0x20, if kind == 0x80 { title + 0x800 } else { app });
    }
    for (i, (id, ct, index, hash)) in contents.iter().enumerate() {
        let at = 0x20 + extra + i * 0x38;
        b[at..at + 32].copy_from_slice(hash);
        b[at + 47] = *id;
        b[at + 54] = *ct;
        b[at + 55] = *index;
    }
    for (i, title) in metas.iter().enumerate() {
        put64(
            &mut b,
            0x20 + extra + contents.len() * 0x38 + i * 16,
            *title,
        );
    }
    b
}
pub fn meta_nca(title: u64, kind: u8, cnmt: Vec<u8>) -> Vec<u8> {
    let label = match kind {
        0x80 => "Application",
        0x81 => "Patch",
        0x82 => "AddOnContent",
        3 => "SystemUpdate",
        _ => "SystemData",
    };
    nca(
        title,
        1,
        &[(
            0,
            false,
            pfs(&[(format!("{label}_{title:016x}.cnmt"), cnmt)]),
        )],
    )
}
pub fn app_package(app: u64, index: u8, marker: u8, version: &str) -> Vec<u8> {
    let program = nca(
        app + index as u64,
        0,
        &[
            (0, false, pfs(&[("main".into(), nso(marker))])),
            (1, true, rom("payload", &[marker; 5])),
        ],
    );
    let control = nca(
        app + index as u64,
        2,
        &[(0, true, rom("control.nacp", &nacp(version)))],
    );
    let meta = meta_nca(
        app,
        0x80,
        cnmt(
            app,
            0x80,
            app,
            1,
            &[(1, 1, 99, [0; 32]), (2, 3, 99, [0; 32])],
            &[],
        ),
    );
    pfs(&[
        (format!("{}.cnmt.nca", hex(3)), meta),
        (format!("{}.nca", hex(1)), program),
        (format!("{}.nca", hex(2)), control),
    ])
}
pub fn patch_package(app: u64, index: u8, marker: u8, version: &str, code: bool) -> Vec<u8> {
    pfs(&patch_entries(app, index, marker, (2, version), code, 4))
}
pub fn patch_entries(
    app: u64,
    index: u8,
    marker: u8,
    (version, display_version): (u32, &str),
    code: bool,
    first_id: u8,
) -> [(String, Vec<u8>); 3] {
    let mut sections = vec![(1, true, rom("payload", &[marker; 5]))];
    if code {
        sections.insert(0, (0, false, pfs(&[("main".into(), nso(marker))])));
    }
    let program = nca(app + 0x800 + index as u64, 0, &sections);
    let control = nca(
        app + 0x800 + index as u64,
        2,
        &[(0, true, rom("control.nacp", &nacp(display_version)))],
    );
    let meta = meta_nca(
        app + 0x800,
        0x81,
        cnmt(
            app + 0x800,
            0x81,
            app,
            version,
            &[(first_id, 1, 99, [0; 32]), (first_id + 1, 3, 99, [0; 32])],
            &[],
        ),
    );
    [
        (format!("{}.cnmt.nca", hex(first_id + 2)), meta),
        (format!("{}.nca", hex(first_id)), program),
        (format!("{}.nca", hex(first_id + 1)), control),
    ]
}
pub fn keys() -> jinnxd_content::keys::KeySet {
    let mut k = jinnxd_content::keys::KeySet::default();
    k.insert("header_key", &HEADER).unwrap();
    k
}
pub fn firmware_entries() -> Vec<(String, Vec<u8>)> {
    let version_id = 0x0100000000000809;
    let update_id = 0x0100000000000816;
    let mut version = vec![0; 256];
    version[0] = 19;
    version[1] = 2;
    version[4] = 1;
    version[8..13].copy_from_slice(b"NX\0\0\0");
    version[0x68..0x6e].copy_from_slice(b"19.2.0");
    let data = nca(version_id, 4, &[(0, true, rom("file", &version))]);
    let digest = Sha256::digest(&data).into();
    let meta = meta_nca(
        version_id,
        2,
        cnmt(version_id, 2, 0, 1, &[(1, 2, 0, digest)], &[]),
    );
    let system = meta_nca(
        update_id,
        3,
        cnmt(update_id, 3, 0, 1, &[], &[version_id, 0x0100000000000899]),
    );
    vec![
        (format!("{}.nca", hex(1)), data),
        (format!("{}.cnmt.nca", hex(2)), meta),
        (format!("{}.cnmt.nca", hex(3)), system),
    ]
}
pub fn hfs(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut b = vec![0; 16 + entries.len() * 64];
    b[..4].copy_from_slice(b"HFS0");
    put32(&mut b, 4, entries.len() as u32);
    let mut names = Vec::new();
    let mut payload = Vec::new();
    for (i, (name, data)) in entries.iter().enumerate() {
        let at = 16 + i * 64;
        put64(&mut b, at, payload.len() as u64);
        put64(&mut b, at + 8, data.len() as u64);
        put32(&mut b, at + 16, names.len() as u32);
        names.extend(name.bytes());
        names.push(0);
        payload.extend_from_slice(data);
    }
    put32(&mut b, 8, names.len() as u32);
    b.extend(names);
    b.extend(payload);
    b
}
pub fn xci(partitions: &[(String, Vec<u8>)]) -> Vec<u8> {
    let root = hfs(partitions);
    let root_header = 16
        + partitions.len() * 64
        + partitions
            .iter()
            .map(|(name, _)| name.len() + 1)
            .sum::<usize>();
    let mut b = vec![0; 0x200];
    b[0x100..0x104].copy_from_slice(b"HEAD");
    put64(&mut b, 0x130, 0x200);
    put64(&mut b, 0x138, root_header as u64);
    b[0x140..0x160].copy_from_slice(&Sha256::digest(&root[..root_header]));
    b.extend(root);
    b
}
pub fn ticket(rights: [u8; 16], title: [u8; 16]) -> Vec<u8> {
    let mut b = vec![0; 0x2c0];
    put32(&mut b, 0, 0x10004);
    b[0x180..0x190].copy_from_slice(&title);
    b[0x2a0..0x2b0].copy_from_slice(&rights);
    b
}

pub fn application_files(
    app: u64,
    index: u8,
    first_id: u8,
    control: Option<&str>,
) -> Vec<(String, Vec<u8>)> {
    let mut entries = vec![(
        format!("{}.nca", hex(first_id)),
        nca(
            app + u64::from(index),
            0,
            &[(0, false, pfs(&[("main".into(), runtime_nso(first_id))]))],
        ),
    )];
    let mut contents = vec![(first_id, 1, index, [0; 32])];
    if let Some(version) = control {
        entries.push((
            format!("{}.nca", hex(first_id + 1)),
            nca(
                app + u64::from(index),
                2,
                &[(0, true, rom("control.nacp", &nacp(version)))],
            ),
        ));
        contents.push((first_id + 1, 3, index, [0; 32]));
    }
    entries.push((
        format!("{}.cnmt.nca", hex(first_id + 2)),
        meta_nca(app, 0x80, cnmt(app, 0x80, app, 1, &contents, &[])),
    ));
    entries
}

/// Places executable sections on separate guest pages for process creation.
pub fn runtime_nso(marker: u8) -> Vec<u8> {
    let mut bytes = nso(marker);
    put32(&mut bytes, 0x24, 0x1000);
    put32(&mut bytes, 0x34, 0x2000);
    bytes
}

/// Synthetic metadata with the larger ACID signature/key region.
pub fn nx2_npdm(program_id: u64) -> Vec<u8> {
    let mut bytes = include_bytes!("../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
    let word = |bytes: &[u8], at| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let acid = word(&bytes, 0x78) as usize;
    let aci = word(&bytes, 0x70) as usize;
    bytes[aci + 0x10..aci + 0x18].copy_from_slice(&program_id.to_le_bytes());
    let acid_size = word(&bytes, 0x7c);
    bytes.splice(acid + 0x200..acid + 0x200, [0; 0x100]);
    put32(&mut bytes, 0x70, (aci + 0x100) as u32);
    put32(&mut bytes, 0x7c, acid_size + 0x100);
    for field in [0x320, 0x328, 0x330] {
        let offset = word(&bytes, acid + field);
        put32(&mut bytes, acid + field, offset + 0x100);
    }
    bytes
}
