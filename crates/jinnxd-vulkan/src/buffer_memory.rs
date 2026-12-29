use ash::vk;

/// Native allocation preference and bounded recovery order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferMemoryClass {
    HostMappedNoCache,
    HostMapped,
    DeviceLocal,
    DeviceLocalMapped,
}
impl BufferMemoryClass {
    pub(crate) fn flags(self) -> vk::MemoryPropertyFlags {
        use vk::MemoryPropertyFlags as F;
        match self {
            Self::HostMappedNoCache => F::HOST_VISIBLE | F::HOST_COHERENT,
            Self::HostMapped => F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
            Self::DeviceLocal => F::DEVICE_LOCAL,
            Self::DeviceLocalMapped => F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
        }
    }
    pub(crate) fn mapped(self) -> bool {
        self.flags().contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
    }
    pub(crate) fn previous(self) -> Option<Self> {
        match self {
            Self::DeviceLocalMapped => Some(Self::DeviceLocal),
            Self::DeviceLocal => Some(Self::HostMapped),
            Self::HostMapped => Some(Self::HostMappedNoCache),
            Self::HostMappedNoCache => None,
        }
    }
}
