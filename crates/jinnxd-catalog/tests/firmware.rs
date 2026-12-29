mod support;
use jinnxd_catalog::{CatalogError, FirmwareManager, InstalledCatalog};
use std::{
    fs,
    io::{Cursor, Write},
};
use support::*;
const VERSION: u64 = 0x0100000000000809;
fn directory(t: &Temp) -> std::path::PathBuf {
    let src = t.0.join("firmware");
    fs::create_dir_all(&src).unwrap();
    for (name, data) in firmware_entries() {
        fs::write(src.join(name), data).unwrap();
    }
    src
}
fn manager(t: &Temp) -> FirmwareManager {
    FirmwareManager::new(
        InstalledCatalog::new(&t.0.join("data")).unwrap(),
        t.0.join("scratch"),
    )
}
#[test]
fn firmware_directory_install_survives_restart() {
    let t = Temp::new();
    let source = directory(&t);
    let mut m = manager(&t);
    let version = m
        .verify_with_keys(&source, &keys(), Default::default())
        .unwrap()
        .unwrap();
    assert_eq!(version.major, 19);
    assert_eq!(version.version_string, "19.2.0");
    m.install(&source, &keys(), Default::default(), &mut |_, _| {})
        .unwrap();
    assert!(
        t.0.join(format!(
            "data/bis/system/Contents/registered/{}.nca/00",
            hex(1)
        ))
        .exists()
    );
    assert!(!t.0.join("data/bis/system/Contents/temp").exists());
    assert_eq!(
        m.current_version(&keys(), Default::default())
            .unwrap()
            .unwrap()
            .minor,
        2
    );
    drop(m);
    let mut m = manager(&t);
    assert_eq!(
        m.current_version(&keys(), Default::default())
            .unwrap()
            .unwrap()
            .data[4],
        1
    );
}
#[test]
fn firmware_verification_accepts_listed_meta_only_titles() {
    let t = Temp::new();
    let source = directory(&t);
    let m = manager(&t);
    let extra = source.join(format!("{}.nca", hex(4)));
    fs::write(&extra, nca(0x0100000000000899, 1, &[])).unwrap();
    assert!(
        m.verify_with_keys(&source, &keys(), Default::default())
            .is_ok()
    );
    fs::remove_file(extra).unwrap();
    let data = source.join(format!("{}.nca", hex(1)));
    let mut bytes = fs::read(&data).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    fs::write(&data, &bytes).unwrap();
    assert!(matches!(
        m.verify_with_keys(&source, &keys(), Default::default()),
        Err(CatalogError::UnrelatedFirmware(_))
    ));
}
#[test]
fn firmware_header_checks_precede_source_existence() {
    let t = Temp::new();
    let m = manager(&t);
    assert!(matches!(
        m.verify_with_keys(
            &t.0.join("absent.zip"),
            &Default::default(),
            Default::default()
        ),
        Err(CatalogError::MissingHeaderKey)
    ));
    fs::write(t.0.join("unknown.bin"), b"invalid").unwrap();
    assert!(
        m.verify_with_keys(&t.0.join("unknown.bin"), &keys(), Default::default())
            .unwrap()
            .is_none()
    );
}
#[test]
fn fragmented_zip_install_preserves_archive_bytes() {
    let t = Temp::new();
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in firmware_entries() {
        writer
            .start_file(
                format!("dump/{name}/00"),
                zip::write::SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Deflated),
            )
            .unwrap();
        writer.write_all(&data).unwrap();
    }
    writer
        .start_file(
            "dump/not-content.txt",
            zip::write::SimpleFileOptions::default(),
        )
        .unwrap();
    writer.write_all(b"ignored").unwrap();
    let bytes = writer.finish().unwrap().into_inner();
    let source = t.0.join("firmware.zip");
    fs::write(&source, bytes).unwrap();
    let mut m = manager(&t);
    assert_eq!(
        m.verify_with_keys(&source, &keys(), Default::default())
            .unwrap()
            .unwrap()
            .major,
        19
    );
    assert_eq!(fs::read_dir(t.0.join("scratch")).unwrap().count(), 0);
    m.install(&source, &keys(), Default::default(), &mut |_, _| {})
        .unwrap();
    assert_eq!(
        m.current_version(&keys(), Default::default())
            .unwrap()
            .unwrap()
            .major,
        19
    );
    let raw = fs::read(t.0.join(format!(
        "data/bis/system/Contents/registered/{}.nca/00",
        hex(1)
    )))
    .unwrap();
    let nca = jinnxd_content::nca::NcaArchive::open(
        Cursor::new(raw),
        jinnxd_content::nca::NcaEncoding::Encrypted,
        Some(&HEADER),
        Default::default(),
    )
    .unwrap();
    assert_eq!(nca.info().program_id, VERSION);
}
#[test]
fn failed_install_retains_registered_until_finish() {
    let t = Temp::new();
    let source = directory(&t);
    let mut m = manager(&t);
    m.install(&source, &keys(), Default::default(), &mut |_, _| {})
        .unwrap();
    let root = t.0.join("data/bis/system/Contents");
    fs::create_dir_all(root.join("temp/stale.nca")).unwrap();
    fs::write(source.join("bad.nca"), b"bad").unwrap();
    assert!(
        m.install(&source, &keys(), Default::default(), &mut |_, _| {})
            .is_err()
    );
    assert!(!root.join("temp/stale.nca").exists());
    assert!(root.join("registered").exists());
}
#[test]
fn xci_update_partition_verifies_and_installs() {
    let t = Temp::new();
    let cart = t.0.join("firmware.xci");
    fs::write(&cart, xci(&[("update".into(), hfs(&firmware_entries()))])).unwrap();
    let mut m = manager(&t);
    assert_eq!(
        m.verify_with_keys(&cart, &keys(), Default::default())
            .unwrap()
            .unwrap()
            .major,
        19
    );
    m.install(&cart, &keys(), Default::default(), &mut |_, _| {})
        .unwrap();
    assert_eq!(
        m.current_version(&keys(), Default::default())
            .unwrap()
            .unwrap()
            .major,
        19
    );
    let missing = t.0.join("missing.xci");
    fs::write(&missing, xci(&[("secure".into(), hfs(&[]))])).unwrap();
    assert!(matches!(
        m.verify_with_keys(&missing, &keys(), Default::default()),
        Err(CatalogError::InvalidFirmware(_))
    ));
}

#[test]
fn duplicate_zip_names_cannot_replace_installed_content() {
    let t = Temp::new();
    let source = directory(&t);
    let mut manager = manager(&t);
    manager
        .install(&source, &keys(), Default::default(), &mut |_, _| {})
        .unwrap();
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for name in ["a.nca", "b.nca"] {
        writer
            .start_file(
                name,
                zip::write::SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Stored),
            )
            .unwrap();
        writer.write_all(b"data").unwrap();
    }
    let mut bytes = writer.finish().unwrap().into_inner();
    for offset in 0..bytes.len() - 4 {
        if &bytes[offset..offset + 5] == b"b.nca" {
            bytes[offset] = b'a';
        }
    }
    let zip = t.0.join("duplicate.zip");
    fs::write(&zip, bytes).unwrap();
    assert!(matches!(
        manager.verify_with_keys(&zip, &keys(), Default::default()),
        Err(CatalogError::InvalidFirmware(
            "duplicate ZIP entry names are unsupported"
        ))
    ));
    assert!(matches!(
        manager.install(&zip, &keys(), Default::default(), &mut |_, _| {}),
        Err(CatalogError::InvalidFirmware(
            "duplicate ZIP entry names are unsupported"
        ))
    ));
    assert_eq!(
        manager
            .current_version(&keys(), Default::default())
            .unwrap()
            .unwrap()
            .major,
        19
    );
}

#[test]
fn empty_zip_install_keeps_finish_failure() {
    let t = Temp::new();
    let source = directory(&t);
    let mut manager = manager(&t);
    manager
        .install(&source, &keys(), Default::default(), &mut |_, _| {})
        .unwrap();
    let zip = t.0.join("empty.zip");
    fs::write(
        &zip,
        zip::ZipWriter::new(Cursor::new(Vec::new()))
            .finish()
            .unwrap()
            .into_inner(),
    )
    .unwrap();
    assert!(matches!(
        manager.verify_with_keys(&zip, &keys(), Default::default()),
        Err(CatalogError::MissingSystemUpdate)
    ));
    assert!(matches!(
        manager.install(&zip, &keys(), Default::default(), &mut |_, _| {}),
        Err(CatalogError::Io(_))
    ));
    assert!(!t.0.join("data/bis/system/Contents/registered").exists());
    assert!(
        manager
            .current_version(&keys(), Default::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn nested_firmware_archives_install_and_reopen() {
    let t = Temp::new();
    let source = t.0.join("nested-firmware");
    let nested = source.join("one/two");
    fs::create_dir_all(&nested).unwrap();
    for (index, (name, data)) in firmware_entries().into_iter().enumerate() {
        if index == 0 {
            fs::create_dir_all(nested.join(&name)).unwrap();
            fs::write(nested.join(name).join("00"), data).unwrap();
        } else {
            fs::write(nested.join(name), data).unwrap();
        }
    }
    let mut m = manager(&t);
    assert_eq!(
        m.verify_with_keys(&source, &keys(), Default::default())
            .unwrap()
            .unwrap()
            .version_string,
        "19.2.0"
    );
    m.install(&source, &keys(), Default::default(), &mut |_, _| {})
        .unwrap();
    drop(m);
    let mut reopened = manager(&t);
    assert_eq!(
        reopened
            .current_version(&keys(), Default::default())
            .unwrap()
            .unwrap()
            .major,
        19
    );
}
