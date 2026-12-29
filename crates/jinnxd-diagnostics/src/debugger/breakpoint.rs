use super::DebugTarget;
use std::{collections::BTreeMap, io, sync::Arc};

/// Originals remain owned until restoration succeeds, including disconnect.
pub(super) struct BreakpointManager {
    target: Arc<dyn DebugTarget>,
    originals: BTreeMap<u64, Vec<u8>>,
}
impl BreakpointManager {
    pub(super) fn new(target: Arc<dyn DebugTarget>) -> Self {
        Self {
            target,
            originals: BTreeMap::new(),
        }
    }
    pub(super) fn set(&mut self, address: u64, length: usize) -> io::Result<()> {
        if self.originals.contains_key(&address) {
            return Err(io::ErrorKind::AlreadyExists.into());
        }
        let instruction: &[u8] = match (self.target.is_32_bit(), length) {
            (false, 4) => &[0x00, 0x00, 0x20, 0xd4],
            (true, 4) => &[0xfe, 0xde, 0xff, 0xe7],
            (true, 2) => &[0x80, 0xb6],
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unsupported software breakpoint size",
                ));
            }
        };
        let mut original = vec![0; length];
        self.target.read_memory(address, &mut original)?;
        self.target.write_memory(address, instruction)?;
        self.originals.insert(address, original);
        Ok(())
    }
    pub(super) fn clear(&mut self, address: u64) -> io::Result<()> {
        let bytes = self
            .originals
            .get(&address)
            .ok_or(io::ErrorKind::NotFound)?;
        self.target.write_memory(address, bytes)?;
        self.originals.remove(&address);
        Ok(())
    }
    pub(super) fn clear_all(&mut self) -> io::Result<()> {
        let addresses = self.originals.keys().copied().collect::<Vec<_>>();
        let mut failure = None;
        for address in addresses {
            if let Err(error) = self.clear(address) {
                failure.get_or_insert(error);
            }
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Drop for BreakpointManager {
    fn drop(&mut self) {
        // Explicit detach restores breakpoints with errors; Drop cannot return them.
        drop(self.clear_all());
    }
}
