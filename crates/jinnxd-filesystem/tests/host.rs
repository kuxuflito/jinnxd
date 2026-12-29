use jinnxd_filesystem::{DirectoryMode, FileSystem, FsError, HostFileSystem, OpenMode};
mod support;
use support::Temp;

#[test]
fn file_permissions_ranges_and_shared_writer_lifetime() {
    let t = Temp::new();
    let fs = HostFileSystem::open(&t.0, true).unwrap();
    fs.create_file("/f", 4).unwrap();
    let f = fs.open_file("/f", OpenMode::READ_WRITE).unwrap();
    assert_eq!(f.write(3, b"AB", false), Err(FsError::APPEND_REQUIRED));
    f.write(1, b"xy", true).unwrap();
    #[cfg(windows)]
    assert!(matches!(
        fs.open_file("/f", OpenMode::WRITE),
        Err(FsError::TARGET_LOCKED)
    ));
    #[cfg(unix)]
    assert!(fs.open_file("/f", OpenMode::WRITE).is_ok());
    let r = fs.open_file("/f", OpenMode::READ).unwrap();
    assert_eq!(r.write(0, b"X", false), Err(FsError::WRITE_UNPERMITTED));
    let mut b = [9; 8];
    assert_eq!(r.read(2, &mut b).unwrap(), 2);
    assert_eq!(&b[..3], &[b'y', 0, 9]);
    assert_eq!(r.read(5, &mut b), Err(FsError::OUT_OF_RANGE));
    drop(f);
    fs.open_file("/f", OpenMode::WRITE | OpenMode::ALLOW_APPEND)
        .unwrap()
        .write(4, b"!", false)
        .unwrap();
    assert_eq!(r.size().unwrap(), 5);
}

#[test]
fn normalized_paths_directory_cursor_and_type_errors() {
    let t = Temp::new();
    let fs = HostFileSystem::open(&t.0, true).unwrap();
    fs.create_directory("/a").unwrap();
    #[cfg(unix)]
    assert_eq!(fs.create_file("/a", 0), Err(FsError::DIRECTORY_COLLISION));
    #[cfg(windows)]
    assert_eq!(fs.create_file("/a", 0), Err(FsError::TARGET_LOCKED));
    fs.create_file("/a/f", 3).unwrap();
    fs.create_file("/a/g", 0).unwrap();
    assert_eq!(fs.create_file("/a/f", 0), Err(FsError::PATH_EXISTS));
    assert_eq!(
        fs.delete_directory("/a", false),
        Err(FsError::DIRECTORY_NOT_EMPTY)
    );
    let mut d = fs.open_directory("/a/./", DirectoryMode::FILES).unwrap();
    assert_eq!(d.count().unwrap(), 2);
    assert_eq!(d.read(1).unwrap().len(), 1);
    assert_eq!(d.count().unwrap(), 2);
    assert_eq!(d.read(2).unwrap().len(), 1);
    assert!(d.read(1).unwrap().is_empty());
    fs.rename("/a/f", "/a/h", false).unwrap();
    assert_eq!(fs.entry_type("/a/f"), Err(FsError::PATH_NOT_FOUND));
    assert!(fs.entry_type("/a/../a/h").is_ok());
    assert!(fs.entry_type("/../../escape").is_err());
    fs.clean_directory("/a").unwrap();
    assert_eq!(
        fs.open_directory("/a", DirectoryMode::ALL)
            .unwrap()
            .count()
            .unwrap(),
        0
    );
}
#[test]
fn directory_count_tracks_changes_and_reports_host_size() {
    let t = Temp::new();
    let fs = HostFileSystem::open(&t.0, true).unwrap();
    let mut d = fs
        .open_directory("/", DirectoryMode::ALL | DirectoryMode::NO_FILE_SIZE)
        .unwrap();
    assert_eq!(d.count().unwrap(), 0);
    fs.create_file("/f", 3).unwrap();
    assert_eq!(d.count().unwrap(), 1);
    assert_eq!(d.read(1).unwrap()[0].size, 3);
}
#[test]
fn timestamps_space_and_attributes_use_host_values() {
    let t = Temp::new();
    let fs = HostFileSystem::open(&t.0, true).unwrap();
    fs.create_file("/f", 1).unwrap();
    let stamp = fs.timestamp("/f").unwrap();
    assert!(stamp.modified > 1_600_000_000);
    let (free, total) = fs.space("/").unwrap();
    assert!(free <= total && total > 0);
    let a = fs.attributes().unwrap();
    assert_eq!(a.utf16_file_name_max, Some(255));
    assert_eq!(
        a.utf16_file_path_max,
        Some(
            259 - fs
                .root()
                .as_os_str()
                .to_string_lossy()
                .encode_utf16()
                .count() as i32
        )
    );
}

#[cfg(unix)]
#[test]
fn mount_keeps_lexical_root_and_follows_host_symlinks() {
    use std::os::unix::fs::symlink;
    let t = Temp::new();
    let outside = Temp::new();
    std::fs::write(outside.0.join("f"), b"outside").unwrap();
    symlink(&outside.0, t.0.join("link")).unwrap();
    let fs = HostFileSystem::open(&t.0, true).unwrap();
    assert_eq!(
        fs.open_file("/link/f", OpenMode::READ)
            .unwrap()
            .size()
            .unwrap(),
        7
    );
    let alias = t.0.join("alias");
    symlink(&outside.0, &alias).unwrap();
    let fs = HostFileSystem::open(&alias, false).unwrap();
    assert_eq!(fs.root(), alias);
    assert_eq!(
        fs.entry_type("/f").unwrap(),
        jinnxd_filesystem::EntryType::File
    );
    assert_eq!(fs.rename("/missing", "/missing", false), Ok(()));
}

#[test]
fn host_mutations_normalize_separators_and_reject_bad_names() {
    let t = Temp::new();
    let fs = HostFileSystem::open(&t.0, true).unwrap();
    fs.create_file("/f", 1).unwrap();
    assert_eq!(fs.create_file(r"/a\..\f", 0), Err(FsError::PATH_EXISTS));
    assert_eq!(fs.entry_type(r"/a\..\f"), fs.entry_type("/f"));
    assert_eq!(fs.rename(r"/a\..\f", "/f", false), Ok(()));
    assert_eq!(fs.create_file(r"/a\b", 0), Err(FsError::PATH_NOT_FOUND));
    fs.create_directory("/a").unwrap();
    fs.create_file(r"/a\b", 2).unwrap();
    assert_eq!(
        fs.open_file("/a/b", OpenMode::READ)
            .unwrap()
            .size()
            .unwrap(),
        2
    );
    for character in ['?', '*', '|', '<', '>'] {
        assert_eq!(
            fs.create_file(&format!("/bad{character}"), 0),
            Err(FsError::fs(6004))
        );
    }
}

#[cfg(unix)]
#[test]
fn host_collisions_preserve_operation_specific_failures() {
    let t = Temp::new();
    let fs = HostFileSystem::open(&t.0, true).unwrap();
    fs.create_file("/f", 1).unwrap();
    fs.create_directory("/d").unwrap();
    assert!(matches!(
        fs.create_directory("/f"),
        Err(FsError::HostFailure(_))
    ));
    assert_eq!(
        fs.rename("/f", "/d", false),
        Err(FsError::DIRECTORY_COLLISION)
    );
    assert_eq!(fs.rename("/d", "/f", true), Err(FsError::TARGET_LOCKED));
    assert!(matches!(
        fs.total_space("/missing"),
        Err(FsError::HostFailure(_))
    ));
    assert!(fs.total_space("/f").unwrap() > 0);
    assert!(fs.entry_type("/f").is_ok());
    assert!(fs.entry_type("/d").is_ok());
}

#[cfg(unix)]
#[test]
fn directory_read_reports_link_length() {
    use std::os::unix::fs::symlink;
    let t = Temp::new();
    std::fs::create_dir(t.0.join("listing")).unwrap();
    std::fs::write(t.0.join("target"), [0; 31]).unwrap();
    symlink("../target", t.0.join("listing/link")).unwrap();
    let fs = HostFileSystem::open(&t.0, false).unwrap();
    let mut directory = fs.open_directory("/listing", DirectoryMode::FILES).unwrap();
    assert_eq!(directory.count().unwrap(), 1);
    let rows = directory.read(2).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, b"link");
    assert_eq!(rows[0].kind, jinnxd_filesystem::EntryType::File);
    assert_eq!(rows[0].size, b"../target".len() as u64);
    assert_eq!(rows[0].attributes, Some(0));
}

#[cfg(unix)]
#[test]
fn directory_count_and_read_accept_broken_file_links() {
    use std::os::unix::fs::symlink;
    let t = Temp::new();
    symlink("missing-target", t.0.join("link")).unwrap();
    let fs = HostFileSystem::open(&t.0, false).unwrap();
    let mut directory = fs.open_directory("/", DirectoryMode::FILES).unwrap();
    assert_eq!(directory.count().unwrap(), 1);
    let rows = directory.read(1).unwrap();
    assert_eq!(rows[0].size, b"missing-target".len() as u64);
    assert_eq!(rows[0].kind, jinnxd_filesystem::EntryType::File);
    assert_eq!(rows[0].attributes, Some(0));
    assert!(directory.read(1).unwrap().is_empty());
    assert_eq!(directory.count().unwrap(), 1);
    assert_eq!(
        fs.open_directory("/", DirectoryMode::DIRECTORIES)
            .unwrap()
            .count()
            .unwrap(),
        0
    );
}

#[cfg(unix)]
#[test]
fn directory_links_use_target_kind_and_broken_links_are_files() {
    use std::os::unix::fs::symlink;
    let t = Temp::new();
    std::fs::create_dir(t.0.join("listing")).unwrap();
    std::fs::create_dir(t.0.join("target")).unwrap();
    symlink("../target", t.0.join("listing/live")).unwrap();
    symlink("../missing", t.0.join("listing/broken")).unwrap();
    let fs = HostFileSystem::open(&t.0, false).unwrap();
    let mut directories = fs
        .open_directory("/listing", DirectoryMode::DIRECTORIES)
        .unwrap();
    assert_eq!(directories.count().unwrap(), 1);
    let rows = directories.read(2).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, b"live");
    assert_eq!(rows[0].kind, jinnxd_filesystem::EntryType::Directory);
    assert_eq!(rows[0].size, 0);
    assert_eq!(rows[0].attributes, Some(1));
    let mut files = fs.open_directory("/listing", DirectoryMode::FILES).unwrap();
    assert_eq!(files.count().unwrap(), 1);
    let rows = files.read(2).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, b"broken");
    assert_eq!(rows[0].size, b"../missing".len() as u64);
    assert_eq!(rows[0].kind, jinnxd_filesystem::EntryType::File);
    assert_eq!(rows[0].attributes, Some(0));
}

mod short_reads {
    use super::*;
    use jinnxd_filesystem::{ReadBuffer, ReadTarget};
    use std::{
        fs::File,
        io::{self, Read, Seek},
    };

    struct Output {
        bytes: [u8; 8],
        cap: usize,
        shrink: bool,
        interrupt: bool,
        calls: usize,
        cursor: Option<File>,
    }
    impl Output {
        fn new(cap: usize) -> Self {
            Self {
                bytes: [0xee; 8],
                cap,
                shrink: false,
                interrupt: false,
                calls: 0,
                cursor: None,
            }
        }
    }
    impl ReadTarget for Output {
        fn len(&self) -> usize {
            self.bytes.len()
        }
        fn read(&self, offset: usize, bytes: &mut [u8]) -> io::Result<()> {
            bytes.copy_from_slice(&self.bytes[offset..offset + bytes.len()]);
            Ok(())
        }
        fn write(&mut self, offset: usize, bytes: &[u8]) -> io::Result<()> {
            self.bytes[offset..offset + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }
        fn fill(&mut self, offset: usize, length: usize, value: u8) -> io::Result<()> {
            self.bytes[offset..offset + length].fill(value);
            Ok(())
        }
        fn read_file(
            &mut self,
            offset: usize,
            length: usize,
            file: &mut File,
        ) -> io::Result<usize> {
            self.calls += 1;
            if self.interrupt {
                self.interrupt = false;
                return Err(io::ErrorKind::Interrupted.into());
            }
            if self.shrink {
                self.shrink = false;
                file.set_len(2)?;
            }
            self.cursor = Some(file.try_clone()?);
            let count = length.min(self.cap);
            file.read(&mut self.bytes[offset..offset + count])
        }
    }
    #[test]
    fn host_file_short_read_keeps_count_cursor_and_unwritten_suffix() {
        for interrupted in [false, true] {
            let temp = Temp::new();
            std::fs::write(temp.0.join("f"), b"abcdefgh").unwrap();
            let fs = HostFileSystem::open(&temp.0, false).unwrap();
            let file = fs.open_file("/f", OpenMode::READ).unwrap();
            let mut output = Output::new(2);
            output.interrupt = interrupted;
            assert_eq!(file.read_into(0, ReadBuffer::new(&mut output)).unwrap(), 2);
            assert_eq!(output.calls, if interrupted { 2 } else { 1 });
            assert_eq!(
                output.cursor.as_mut().unwrap().stream_position().unwrap(),
                2
            );
            assert_eq!(&output.bytes[..2], b"ab");
            assert_eq!(&output.bytes[2..], &[0xee; 6]);
        }
    }
    #[test]
    fn host_file_shrink_after_metadata_is_a_successful_short_read() {
        let temp = Temp::new();
        std::fs::write(temp.0.join("f"), b"abcdefgh").unwrap();
        let fs = HostFileSystem::open(&temp.0, false).unwrap();
        let file = fs.open_file("/f", OpenMode::READ_WRITE).unwrap();
        let mut output = Output::new(usize::MAX);
        output.shrink = true;
        assert_eq!(file.read_into(0, ReadBuffer::new(&mut output)).unwrap(), 2);
        assert_eq!(output.calls, 1);
        assert_eq!(
            output.cursor.as_mut().unwrap().stream_position().unwrap(),
            2
        );
        assert_eq!(&output.bytes[..2], b"ab");
        assert_eq!(&output.bytes[2..], &[0xee; 6]);
    }
    #[test]
    fn host_file_read_at_eof_preserves_the_stream_cursor() {
        let temp = Temp::new();
        std::fs::write(temp.0.join("f"), b"abcdefgh").unwrap();
        let fs = HostFileSystem::open(&temp.0, false).unwrap();
        let file = fs.open_file("/f", OpenMode::READ).unwrap();
        let mut output = Output::new(1);
        assert_eq!(
            file.read_into(0, ReadBuffer::new(&mut output).slice(..1))
                .unwrap(),
            1
        );
        assert_eq!(
            output.cursor.as_mut().unwrap().stream_position().unwrap(),
            1
        );
        let mut empty_read = [0xee];
        assert_eq!(file.read(8, &mut empty_read).unwrap(), 0);
        assert_eq!(empty_read, [0xee]);
        assert_eq!(
            output.cursor.as_mut().unwrap().stream_position().unwrap(),
            1
        );
    }
}
