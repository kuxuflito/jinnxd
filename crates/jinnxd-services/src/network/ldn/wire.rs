//! Shared LDN wire value passed between guest handlers and native transports.
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NetworkInfo(pub [u8; 0x480]);

impl Default for NetworkInfo {
    fn default() -> Self {
        Self([0; 0x480])
    }
}

impl NetworkInfo {
    pub(crate) fn node(&self, index: usize) -> &[u8; 64] {
        assert!(index < 8);
        self.0[0x68 + index * 64..0x68 + (index + 1) * 64]
            .try_into()
            .unwrap()
    }

    pub(crate) fn node_mut(&mut self, index: usize) -> &mut [u8; 64] {
        assert!(index < 8);
        (&mut self.0[0x68 + index * 64..0x68 + (index + 1) * 64])
            .try_into()
            .unwrap()
    }

    pub(crate) fn node_count(&self) -> u8 {
        self.0[0x67]
    }

    pub(crate) fn set_node_count(&mut self, count: u8) {
        self.0[0x67] = count;
    }
}

pub(crate) type NetworkChange = Arc<dyn Fn(NetworkInfo, bool, u32) + Send + Sync>;
