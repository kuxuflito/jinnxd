//! IPS and IPS32 binary patches.

use crate::LOG_TARGET;
use crate::mem_patch::MemPatch;

/// A parsed `.ips` file. A file that is truncated or has an unknown header
/// contributes no patches and logs nothing.
#[derive(Clone, Debug)]
pub struct IpsPatcher {
    patches: Option<MemPatch>,
}

impl IpsPatcher {
    /// Parses the file contents; logs a success message when it is valid.
    pub fn new(data: &[u8]) -> Self {
        let patches = parse(data);
        if patches.is_some() {
            log::info!(target: LOG_TARGET, ".ctor: IPS patch loaded successfully");
        }
        Self { patches }
    }

    /// Adds this file's patches to `patches`, replacing patches at the same offsets.
    pub fn add_patches(&self, patches: &mut MemPatch) {
        if let Some(own) = &self.patches {
            patches.add_from(own);
        }
    }
}

/// Removes and returns the next `count` bytes, or `None` when fewer remain.
fn take<'a>(rest: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
    if rest.len() < count {
        return None;
    }
    let (head, tail) = rest.split_at(count);
    *rest = tail;
    Some(head)
}

fn parse(mut rest: &[u8]) -> Option<MemPatch> {
    // The end marker is as long as an offset: 24 bits for IPS, 32 for IPS32.
    let tail: &[u8] = match take(&mut rest, 5)? {
        b"PATCH" => b"EOF",
        b"IPS32" => b"EEOF",
        _ => return None,
    };

    let mut patches = MemPatch::new();
    loop {
        // An offset equal to the end marker ends the file, as in the IPS format.
        let offset = take(&mut rest, tail.len())?;
        if offset == tail {
            return Some(patches);
        }
        let offset = offset
            .iter()
            .fold(0u32, |value, &byte| value << 8 | u32::from(byte));

        let size = take(&mut rest, 2)?;
        let size = usize::from(u16::from_be_bytes([size[0], size[1]]));
        if size == 0 {
            let length = take(&mut rest, 2)?;
            let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
            let filler = take(&mut rest, 1)?[0];
            patches.add_fill(offset, length, filler);
        } else {
            patches.add(offset, take(&mut rest, size)?.to_vec());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::capture_logs;

    #[test]
    fn records_and_run_lengths_end_at_the_marker() {
        let file = b"PATCH\x00\x00\x10\x00\x02\xAA\xBB\x00\x00\x20\x00\x00\x00\x03\xCCEOF";
        let (patcher, logs) = capture_logs(|| IpsPatcher::new(file));
        assert_eq!(logs.len(), 1);
        let mut set = MemPatch::new();
        patcher.add_patches(&mut set);
        let entries: Vec<_> = set.entries().collect();
        assert_eq!(
            entries,
            [
                (0x10, Some(&[0xAA, 0xBB][..])),
                (0x20, Some(&[0xCC; 3][..]))
            ]
        );
    }

    #[test]
    fn truncated_file_adds_nothing_silently() {
        let (patcher, logs) =
            capture_logs(|| IpsPatcher::new(b"IPS32\x00\x00\x00\x10\x00\x02\xAA"));
        assert!(logs.is_empty());
        let mut set = MemPatch::new();
        patcher.add_patches(&mut set);
        assert!(set.is_empty());
    }
}
