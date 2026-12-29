use jinnxd_filesystem::{BisPartition, EmulatedStorage, FileStorage, FsError, OpenMode, Storage};
mod support;
use std::sync::Arc;
use support::Temp;
#[test]
fn bis_sd_mounts_and_encryption_identity() {
    let t = Temp::new();
    let host = EmulatedStorage::new(&t.0).unwrap();
    let bis = host.bis(BisPartition::User).unwrap();
    bis.create_file("/data", 4).unwrap();
    let sd = host.sd_card().unwrap();
    sd.create_file("/plain", 0).unwrap();
    assert!(t.0.join("sdcard/plain").exists());
    assert!(matches!(
        host.encrypted(sd.clone(), 3),
        Err(FsError::INVALID_ARGUMENT)
    ));
    assert!(Arc::ptr_eq(&sd, &host.encrypted(sd.clone(), 0).unwrap()));
}
#[test]
fn storage_requires_exact_ranges_without_file_eof_clipping() {
    let t = Temp::new();
    let host = EmulatedStorage::new(&t.0).unwrap();
    let fs = host.bis(BisPartition::System).unwrap();
    fs.create_file("/data", 4).unwrap();
    let st = FileStorage::new(fs.open_file("/data", OpenMode::READ_WRITE).unwrap());
    st.write(0, b"test").unwrap();
    let mut b = [9; 5];
    assert_eq!(st.read(0, &mut b), Err(FsError::OUT_OF_RANGE));
    assert_eq!(b, [9; 5]);
    st.read(1, &mut b[..3]).unwrap();
    assert_eq!(&b[..3], b"est");
}
#[test]
fn file_storage_keeps_size_and_short_reads_after_resize() {
    let t = Temp::new();
    let host = EmulatedStorage::new(&t.0).unwrap();
    let fs = host.bis(BisPartition::System).unwrap();
    fs.create_file("/data", 4).unwrap();
    let file = fs.open_file("/data", OpenMode::READ_WRITE).unwrap();
    file.write(0, b"test", false).unwrap();
    let st = FileStorage::new(file.clone());
    assert_eq!(st.size().unwrap(), 4);
    file.set_size(2).unwrap();
    assert_eq!(st.size().unwrap(), 4);
    let mut data = [9; 4];
    st.read(0, &mut data).unwrap();
    assert_eq!(data, [b't', b'e', 9, 9]);
    assert!(st.read(-1, &mut []).is_ok());
    st.set_size(3).unwrap();
    assert_eq!(st.size().unwrap(), 3);
}

#[test]
fn content_mounts_use_contents_roots() {
    use jinnxd_filesystem::{ContentStorage, CustomStorage};
    let t = Temp::new();
    let storage = EmulatedStorage::new(&t.0).unwrap();
    let fs = storage.content(ContentStorage::User).unwrap();
    fs.create_file("/test.nca", 0).unwrap();
    assert!(t.0.join("bis/user/Contents/test.nca").exists());
    storage
        .content(ContentStorage::SdCard)
        .unwrap()
        .create_directory("/registered")
        .unwrap();
    assert!(t.0.join("sdcard/Nintendo/Contents/registered").exists());
    storage
        .custom(CustomStorage::System)
        .unwrap()
        .create_file("/f", 0)
        .unwrap();
    storage
        .custom(CustomStorage::SdCard)
        .unwrap()
        .create_file("/f", 0)
        .unwrap();
    assert!(t.0.join("bis/user/CustomStorage0/f").exists());
    assert!(t.0.join("sdcard/Nintendo/CustomStorage0/f").exists());
}
