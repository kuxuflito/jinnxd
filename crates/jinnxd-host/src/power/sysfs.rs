//! Reads of the figures the kernel reports as files.
use std::{fs, io, path::Path, thread, time::Duration};

/// How often a file is tried while its driver has the hardware busy, and the
/// pause between.
const TRIES: u32 = 5;
const PAUSE: Duration = Duration::from_millis(2);

/// The content of `path`, which a driver refuses for a moment while its
/// firmware is busy.
pub(super) fn read(path: &Path) -> io::Result<Vec<u8>> {
    let mut tries = 1;
    loop {
        match fs::read(path) {
            Err(error) if error.kind() == io::ErrorKind::ResourceBusy && tries < TRIES => {
                tries += 1;
                thread::sleep(PAUSE);
            }
            result => return result,
        }
    }
}

/// The number in `path`, none when it cannot be read.
pub(super) fn read_number(path: &Path) -> Option<u64> {
    String::from_utf8(read(path).ok()?)
        .ok()?
        .trim()
        .parse()
        .ok()
}
