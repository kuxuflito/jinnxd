use jinnxd_content::{
    partition::{PartitionArchive, PartitionLimits},
    romfs::{RomFsArchive, RomFsLimits},
};
use jinnxd_filesystem::{
    DirectoryEntry, DirectoryMode, EntryType, FileSystem, FsError, OpenMode, PartitionFileSystem,
    RomFileSystem,
};
use std::io::Cursor;
#[test]
fn archive_mount_keeps_owned_payload_alive_after_mount_drop() {
    let mut b = vec![0; 42];
    b[..4].copy_from_slice(b"PFS0");
    b[4..8].copy_from_slice(&1u32.to_le_bytes());
    b[8..12].copy_from_slice(&2u32.to_le_bytes());
    b[24..32].copy_from_slice(&3u64.to_le_bytes());
    b[40] = b'f';
    b.extend(b"yes");
    let archive = PartitionArchive::open(
        Cursor::new(b),
        PartitionLimits {
            max_entries: 8,
            max_metadata_bytes: 1024,
        },
    )
    .unwrap();
    let fs = PartitionFileSystem::new(archive);
    let f = fs.open_file("/f", OpenMode::READ).unwrap();
    for path in ["/a/../f", "/./f", r"/a\..\f"] {
        assert!(matches!(
            fs.open_file(path, OpenMode::READ),
            Err(FsError::PATH_NOT_FOUND)
        ));
    }
    assert!(fs.open_file("xf", OpenMode::READ).is_ok());
    assert!(matches!(
        fs.open_file("/f/", OpenMode::READ),
        Err(FsError::PATH_NOT_FOUND)
    ));
    let writable = fs.open_file("/f", OpenMode::WRITE).unwrap();
    assert_eq!(
        writable.write(0, b"x", false),
        Err(FsError::READ_ONLY_STREAM)
    );
    assert_eq!(
        fs.open_directory("/", DirectoryMode::ALL)
            .unwrap()
            .count()
            .unwrap(),
        1
    );
    assert_eq!(fs.create_file("/x", 0), Err(FsError::fs(6374)));
    drop(fs);
    let mut data = [9; 5];
    assert_eq!(f.read(0, &mut data).unwrap(), 3);
    assert_eq!(&data[..3], b"yes");
    assert_eq!(f.write(0, b"x", false), Err(FsError::WRITE_UNPERMITTED));
}
fn romfs_fixture() -> Vec<u8> {
    let data = include_str!("../../jinnxd-content/tests/data/romfs.tsv")
        .lines()
        .next()
        .unwrap()
        .split('\t')
        .nth(1)
        .unwrap();
    data.as_bytes()
        .chunks_exact(2)
        .map(|x| u8::from_str_radix(std::str::from_utf8(x).unwrap(), 16).unwrap())
        .collect()
}

fn romfs_mount(bytes: Vec<u8>) -> RomFileSystem<Cursor<Vec<u8>>> {
    let archive = RomFsArchive::open(
        Cursor::new(bytes),
        RomFsLimits {
            max_entries: 64,
            max_metadata_bytes: 4096,
        },
    )
    .unwrap();
    RomFileSystem::new(archive)
}

#[test]
fn romfs_mount_uses_archive_paths_and_owned_backing() {
    let fs = romfs_mount(romfs_fixture());
    assert!(
        fs.open_directory("/zdir", DirectoryMode::ALL)
            .unwrap()
            .count()
            .unwrap()
            > 0
    );
    for path in ["/zdir/../main", "/./main", r"/a\..\main"] {
        assert!(matches!(
            fs.open_file(path, OpenMode::READ),
            Err(FsError::PATH_NOT_FOUND)
        ));
    }
    for path in ["/main/", "//main"] {
        assert!(fs.open_file(path, OpenMode::READ).is_ok());
    }
    for path in ["main", ""] {
        assert!(matches!(
            fs.open_file(path, OpenMode::READ),
            Err(FsError::HostFailure(_))
        ));
    }
    let f = fs.open_file("/main", OpenMode::READ).unwrap();
    drop(fs);
    assert!(f.size().unwrap() > 0);
    assert_eq!(f.set_size(0), Err(FsError::fs(6367)));
}

#[test]
fn romfs_batches_keep_order_modes_counts_and_positions() {
    use EntryType::{Directory, File};
    let expected: Vec<_> = [
        (b"zdir".as_slice(), Directory, 0),
        (b"empty", Directory, 0),
        (b"same", Directory, 0),
        (b"main", File, 5),
        (b"main", File, 4),
        (b"Main", File, 4),
        (b"alias", File, 3),
        (b"same", File, 9),
    ]
    .into_iter()
    .map(|(name, kind, size)| DirectoryEntry {
        name: name.to_vec(),
        attributes: None,
        kind,
        size,
    })
    .collect();
    let fs = romfs_mount(romfs_fixture());
    for mode in [
        DirectoryMode::ALL,
        DirectoryMode::FILES,
        DirectoryMode::DIRECTORIES,
        DirectoryMode::ALL | DirectoryMode::NO_FILE_SIZE,
    ] {
        let accepted: Vec<_> = expected
            .iter()
            .filter(|entry| mode.accepts(entry.kind))
            .cloned()
            .collect();
        for batch in [1, 2, 3, 4, usize::MAX] {
            let mut directory = fs.open_directory("/", mode).unwrap();
            assert!(directory.read(0).unwrap().is_empty());
            let mut observed = Vec::new();
            while observed.len() < accepted.len() {
                assert_eq!(directory.count().unwrap(), accepted.len());
                assert!(directory.read(0).unwrap().is_empty());
                let rows = directory.read(batch).unwrap();
                assert_eq!(rows.len(), batch.min(accepted.len() - observed.len()));
                observed.extend(rows);
            }
            assert_eq!(observed, accepted);
            assert_eq!(directory.count().unwrap(), accepted.len());
            for _ in 0..3 {
                assert!(directory.read(batch).unwrap().is_empty());
            }
        }
    }
    let mut first = fs.open_directory("/", DirectoryMode::ALL).unwrap();
    let mut second = fs.open_directory("/", DirectoryMode::ALL).unwrap();
    assert_eq!(first.read(3).unwrap(), expected[..3]);
    assert_eq!(second.read(1).unwrap(), expected[..1]);
    drop(fs);
    assert_eq!(first.read(usize::MAX).unwrap(), expected[3..]);
    assert_eq!(second.count().unwrap(), expected.len());
    assert_eq!(second.read(usize::MAX).unwrap(), expected[1..]);
}

#[test]
fn romfs_batches_keep_empty_nested_and_lossy_names() {
    let fs = romfs_mount(romfs_fixture());
    for mode in [
        DirectoryMode::ALL,
        DirectoryMode::FILES,
        DirectoryMode::DIRECTORIES,
    ] {
        let mut empty = fs.open_directory("/empty", mode).unwrap();
        assert_eq!(empty.count().unwrap(), 0);
        for max in [0, 1, usize::MAX, 1] {
            assert!(empty.read(max).unwrap().is_empty());
        }
    }
    let mut nested = fs.open_directory("/zdir/deep", DirectoryMode::ALL).unwrap();
    let entries = nested.read(1).unwrap();
    assert_eq!(entries[0].name, "café.bnsh".as_bytes());
    assert_eq!(entries[0].size, 13);
    assert!(nested.read(1).unwrap().is_empty());

    let mut bytes = romfs_fixture();
    let files = u64::from_le_bytes(bytes[0x38..0x40].try_into().unwrap()) as usize;
    bytes[files + 32..files + 36].copy_from_slice(b"a\\\xffx");
    let fs = romfs_mount(bytes);
    let mut files = fs.open_directory("/", DirectoryMode::FILES).unwrap();
    assert_eq!(files.read(1).unwrap()[0].name, b"a\\\xef\xbf\xbdx");
    assert_eq!(files.count().unwrap(), 5);
    assert_eq!(files.read(1).unwrap()[0].name, b"main");
    for (path, mode, error) in [
        ("/", DirectoryMode(0), FsError::INVALID_OPEN_MODE),
        ("/", DirectoryMode(4), FsError::INVALID_OPEN_MODE),
        ("/main", DirectoryMode::ALL, FsError::PATH_NOT_FOUND),
        ("/missing", DirectoryMode::ALL, FsError::PATH_NOT_FOUND),
    ] {
        assert!(matches!(fs.open_directory(path, mode), Err(actual) if actual == error));
    }
}
