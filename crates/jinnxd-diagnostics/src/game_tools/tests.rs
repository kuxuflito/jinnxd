use super::*;
use crate::test_support::Directory;
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
    path::Path,
};

fn cartridge(path: &Path, size: u64) {
    let mut bytes = vec![0xff; 0x8000];
    bytes[0x100..0x104].copy_from_slice(b"HEAD");
    bytes[0x10d] = 0xfa;
    bytes[0x118..0x11c].copy_from_slice(&63u32.to_le_bytes());
    fs::write(path, bytes).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(size)
        .unwrap();
}

#[test]
fn invalid_header_measurement_preserves_the_known_file_size() {
    let directory = Directory::new();
    let path = directory.0.join("invalid.xci");
    for length in [0x1000, 0x8000] {
        fs::write(&path, vec![0; length]).unwrap();
        let info = inspect(&path).unwrap();
        assert!(!info.can_trim && !info.can_untrim);
        assert_eq!(info.bytes_freed, 0);
        assert_eq!(info.file_size, length as u64);
    }
}

#[test]
fn trim_verifies_padding_and_preserves_read_only_files() {
    let directory = Directory::new();
    let path = directory.0.join("game.XCI");
    cartridge(&path, 0x8200);
    let info = inspect(&path).unwrap();
    assert!(info.can_trim && info.can_untrim);
    assert_eq!(info.bytes_freed, 0x200);
    let result = run(&path, TrimAction::Trim, &mut |_| {});
    assert_eq!(result.outcome, Some(XciOutcome::FreeSpaceCheckFailed));
    assert!(!result.changed);
    let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.seek(SeekFrom::Start(0x8000)).unwrap();
    file.write_all(&[0xff; 0x200]).unwrap();
    drop(file);
    let permissions = fs::metadata(&path).unwrap().permissions();
    let mut protected = permissions.clone();
    protected.set_readonly(true);
    fs::set_permissions(&path, protected).unwrap();
    assert!(inspect(&path).unwrap().read_only);
    assert_eq!(
        run(&path, TrimAction::Trim, &mut |_| {}).status,
        TrimStatus::ReadOnly
    );
    assert_eq!(fs::metadata(&path).unwrap().len(), 0x8200);
    assert!(fs::metadata(&path).unwrap().permissions().readonly());
    fs::set_permissions(&path, permissions).unwrap();
    let mut progress = Vec::new();
    let result = run(&path, TrimAction::Trim, &mut |value| progress.push(value));
    assert_eq!(result.status, TrimStatus::Done);
    assert!(result.changed);
    assert_eq!(fs::metadata(&path).unwrap().len(), 0x8000);
    assert_eq!(progress.last(), Some(&1.0));
    assert!(progress.windows(2).all(|pair| pair[0] <= pair[1]));
}

#[cfg(unix)]
#[test]
fn trim_follows_the_dump_target_and_keeps_its_link() {
    let directory = Directory::new();
    let target = directory.0.join("target.bin");
    cartridge(&target, 0x8200);
    let mut file = fs::OpenOptions::new().write(true).open(&target).unwrap();
    file.seek(SeekFrom::Start(0x8000)).unwrap();
    file.write_all(&[0xff; 0x200]).unwrap();
    drop(file);
    let link = directory.0.join("game.xci");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert_eq!(inspect(&link).unwrap().bytes_freed, 0x200);
    assert_eq!(
        run(&link, TrimAction::Trim, &mut |_| {}).status,
        TrimStatus::Done
    );
    assert!(fs::symlink_metadata(link).unwrap().file_type().is_symlink());
    assert_eq!(fs::metadata(target).unwrap().len(), 0x8000);
}

#[test]
fn cache_listing_includes_unknown_contents_and_title_folders() {
    let directory = Directory::new();
    let title = 0x0100_0000_1234_abcd;
    let lower = directory.0.join(format!("{title:016x}/cache"));
    let upper = directory.0.join(format!("{title:016X}/cache"));
    fs::create_dir_all(lower.join("cpu/0/nested")).unwrap();
    fs::create_dir_all(lower.join("shader")).unwrap();
    fs::create_dir_all(upper.join("cpu/1")).unwrap();
    fs::write(lower.join("cpu/0/nested/unrecognized"), [1; 3]).unwrap();
    fs::write(lower.join("cpu/0/profile.info"), [2; 5]).unwrap();
    fs::write(upper.join("cpu/1/profile.journal.tmp"), [3; 7]).unwrap();
    fs::write(lower.join("shader/prewarm.unknown"), [4; 11]).unwrap();
    fs::write(lower.join("prepared.json"), b"{}").unwrap();
    let distinct = lower != upper && !lower.join("cpu/1/profile.journal.tmp").exists();
    let sizes = cache_sizes(&directory.0, title);
    assert_eq!(sizes.cpu, 15);
    assert_eq!(sizes.shader, 11);
    clear_cache(&directory.0, title, CachePart::Cpu).unwrap();
    assert_eq!(cache_sizes(&directory.0, title).cpu, 0);
    assert!(lower.join("prepared.json").exists());
    assert!(lower.join("shader/prewarm.unknown").exists());
    assert!(lower.join("cpu").is_dir());
    if distinct {
        assert!(upper.join("cpu").is_dir());
    }
    clear_cache(&directory.0, title, CachePart::Shader).unwrap();
    assert_eq!(cache_sizes(&directory.0, title).shader, 0);
}

#[cfg(unix)]
#[test]
fn cache_clear_continues_past_blocked_roots() {
    let directory = Directory::new();
    let outside = directory.0.join("outside");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("keep"), [1; 9]).unwrap();
    let title = 0x0100_0000_1234_abcd;
    let lower = directory.0.join(format!("{title:016x}"));
    let upper = directory.0.join(format!("{title:016X}"));
    fs::create_dir_all(lower.join("cache/cpu")).unwrap();
    fs::create_dir_all(&upper).unwrap();
    std::os::unix::fs::symlink("cache", upper.join("cache")).unwrap();
    std::os::unix::fs::symlink(&outside, lower.join("cache/cpu/link")).unwrap();
    fs::write(lower.join("cache/cpu/delete"), [2; 5]).unwrap();
    assert!(clear_cache(&directory.0, title, CachePart::Cpu).is_err());
    assert!(outside.join("keep").exists());
    assert!(!lower.join("cache/cpu/link").exists());
    assert!(!lower.join("cache/cpu/delete").exists());
    assert!(
        upper
            .join("cache")
            .symlink_metadata()
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[cfg(unix)]
#[test]
fn linked_cache_roots_clear_without_unlinking() {
    for linked_root in ["title", "cache", "cpu", "shader"] {
        let directory = Directory::new();
        let games = directory.0.join("games");
        let title = 0x0100_0000_1234_abcd;
        let folder = games.join(format!("{title:016x}"));
        let cache = folder.join("cache");
        let link = match linked_root {
            "title" => folder,
            "cache" => cache.clone(),
            part => cache.join(part),
        };
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        let target = directory.0.join("target");
        fs::create_dir(&target).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        fs::create_dir_all(cache.join("cpu/nested")).unwrap();
        fs::create_dir_all(cache.join("shader/nested")).unwrap();
        fs::write(cache.join("cpu/nested/data"), [1; 7]).unwrap();
        fs::write(cache.join("shader/nested/data"), [2; 11]).unwrap();
        fs::write(cache.join("prepared.json"), b"{}").unwrap();
        let outside = directory.0.join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("keep"), [3; 13]).unwrap();
        std::os::unix::fs::symlink(&outside, cache.join("cpu/nested/link")).unwrap();
        std::os::unix::fs::symlink(&outside, cache.join("shader/nested/link")).unwrap();

        let sizes = cache_sizes(&games, title);
        assert_eq!((sizes.cpu, sizes.shader), (7, 11), "{linked_root}");
        clear_cache(&games, title, CachePart::Cpu).unwrap();
        let sizes = cache_sizes(&games, title);
        assert_eq!((sizes.cpu, sizes.shader), (0, 11), "{linked_root}");
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        clear_cache(&games, title, CachePart::Shader).unwrap();
        let sizes = cache_sizes(&games, title);
        assert_eq!((sizes.cpu, sizes.shader), (0, 0), "{linked_root}");
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(cache.join("cpu").is_dir() && cache.join("shader").is_dir());
        assert!(cache.join("prepared.json").exists());
        assert!(outside.join("keep").exists());
        assert!(!cache.join("cpu/nested").exists());
        assert!(!cache.join("shader/nested").exists());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn failed_untrim_rolls_back_padding_and_keeps_foreign_tail_data() {
    const CHILD: &str = "JINNXD_UNTRIM_FAILURE_CHILD";
    const CART: u64 = 952 * 1024 * 1024;
    const ORIGINAL: u64 = CART - (16 << 20);
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new("prlimit")
            .arg(format!("--fsize={}", CART - (4 << 20)))
            .args(["--", "sh", "-c", "trap '' XFSZ; exec \"$@\"", "sh"])
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "game_tools::tests::failed_untrim_rolls_back_padding_and_keeps_foreign_tail_data",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let directory = Directory::new();
    for foreign in [false, true] {
        let path = directory.0.join(format!("{foreign}.xci"));
        cartridge(&path, ORIGINAL);
        let mut injected = false;
        let result = run(&path, TrimAction::Untrim, &mut |_| {
            if foreign && !injected {
                injected = true;
                let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
                file.seek(SeekFrom::Start(ORIGINAL + 1)).unwrap();
                file.write_all(&[0x7e]).unwrap();
            }
        });
        assert_eq!(result.status, TrimStatus::Failed);
        assert_eq!(result.outcome, Some(XciOutcome::FileIoWriteError));
        assert_eq!(result.changed, foreign);
        if foreign {
            assert!(fs::metadata(&path).unwrap().len() > ORIGINAL);
            use std::io::Read;
            let mut file = fs::File::open(path).unwrap();
            file.seek(SeekFrom::Start(ORIGINAL + 1)).unwrap();
            let mut byte = [0];
            file.read_exact(&mut byte).unwrap();
            assert_eq!(byte, [0x7e]);
        } else {
            assert_eq!(fs::metadata(path).unwrap().len(), ORIGINAL);
        }
    }
}
