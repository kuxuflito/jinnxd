//! Where a GPU sits on the PCI bus.
use std::fmt;

/// A GPU's PCI address (`VK_EXT_pci_bus_info`), written as the operating
/// system and vendor libraries name the GPU: `0000:03:00.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciAddress {
    pub(crate) domain: u32,
    pub(crate) bus: u32,
    pub(crate) device: u32,
    pub(crate) function: u32,
}

impl PciAddress {
    /// Whether the GPU sits on the root bus, as a GPU inside a processor
    /// from Intel does; cards sit behind a bridge.
    pub fn on_root_bus(self) -> bool {
        self.bus == 0
    }
}

impl fmt::Display for PciAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            domain,
            bus,
            device,
            function,
        } = self;
        write!(f, "{domain:04x}:{bus:02x}:{device:02x}.{function:x}")
    }
}
