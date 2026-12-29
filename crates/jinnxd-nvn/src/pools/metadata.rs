//! Words the executor reads from buffers in command order: texture handles in uniform buffers.
//! Reads of updated words use the `UpdateUniformBuffer` bytes until the pool's storage holds
//! them. Other words come from pool storage.
use super::{HostPools, PoolSpan};
use crate::stage_queries::AccessError;

impl HostPools {
    /// The uniform bytes at a GPU address, including inline updates in command order.
    pub(crate) fn read_metadata<const N: usize>(
        &self,
        address: u64,
    ) -> Result<[u8; N], AccessError> {
        let view = self.memory.device_view();
        let mut bytes = [0; N];
        if !crate::virtual_pools::WINDOW.contains(&address) {
            self.sync_resident_read(address, N as u64)
                .map_err(AccessError::Readback)?;
            view.read_untracked(address, &mut bytes)
                .map_err(|error| AccessError::Memory { address, error })?;
            self.pages.uniforms.overlay(address, &mut bytes);
            return Ok(bytes);
        }
        let span = PoolSpan {
            id: None,
            start: address,
            size: N as u64,
        };
        let mut cursor = 0;
        while let Some(segment) = self.next_buffer_segment(span, &mut cursor) {
            let start = (cursor - segment.size) as usize;
            let bytes = &mut bytes[start..cursor as usize];
            self.sync_resident_read(segment.start, segment.size)
                .map_err(AccessError::Readback)?;
            view.read_untracked(segment.start, bytes)
                .map_err(|error| AccessError::Memory {
                    address: segment.start,
                    error,
                })?;
            self.pages.uniforms.overlay(segment.start, bytes);
        }
        Ok(bytes)
    }
}
