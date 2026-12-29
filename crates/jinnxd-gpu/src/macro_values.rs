//! The macro value buffer: each channel's GPU homes of the Turing macro
//! values its front has not read, and the copies between them and guest
//! memory.
use crate::buffers::BufferStage;
use crate::compute::{LOAD_INLINE_DATA, LOAD_INLINE_QMD_DATA};
use crate::compute_qmd::{FIRST_GROUP_COUNT_WORD, GROUP_COUNT_WORDS};
use crate::guest_resources::GuestResources;
use crate::{MacroSymbol, ThreedError};
use jinnxd_memory::MultiRange;
use jinnxd_vulkan::gal::{BufferAccess, BufferRange, GalProducer, OwnedBuffer};

/// Words of the Turing data RAM, each with a home.
const DATA_RAM_WORDS: i32 = 0xc00;
/// The compute class registers that keep a symbolic value, by slot: the
/// inline QMD's group count words, then `LOAD_INLINE_DATA`. A symbolic
/// value written to any other method is read first.
const SYMBOLIC_REGISTERS: [u32; GROUP_COUNT_WORDS + 1] = {
    let mut registers = [LOAD_INLINE_DATA; GROUP_COUNT_WORDS + 1];
    let mut word = 0;
    while word < GROUP_COUNT_WORDS {
        registers[word] = LOAD_INLINE_QMD_DATA + ((FIRST_GROUP_COUNT_WORD + word) * 4) as u32;
        word += 1;
    }
    registers
};
/// Slots of the registers that keep a symbolic value.
pub(crate) const REGISTER_SLOTS: usize = SYMBOLIC_REGISTERS.len();
/// The buffer's words: data RAM homes, register homes, shadow RAM homes of
/// the registers, and the dispatch argument slot.
const REGISTERS: i32 = DATA_RAM_WORDS;
const SHADOWS: i32 = REGISTERS + REGISTER_SLOTS as i32;
const DISPATCH_ARGUMENTS: i32 = SHADOWS + REGISTER_SLOTS as i32;
const WORDS: i32 = DISPATCH_ARGUMENTS + GROUP_COUNT_WORDS as i32;

/// A word of the macro value buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Home {
    /// A data RAM word's value.
    DataRam(u16),
    /// The value of a compute class register, by `register_slot`.
    Register(u8),
    /// The shadow RAM entry of a compute class register, by
    /// `register_slot`.
    Shadow(u8),
}
impl Home {
    fn word(self) -> i32 {
        match self {
            Self::DataRam(word) => i32::from(word),
            Self::Register(slot) => REGISTERS + i32::from(slot),
            Self::Shadow(slot) => SHADOWS + i32::from(slot),
        }
    }
    /// The home `count` words on, which the same kind of home holds when
    /// `count` stays within it.
    pub(crate) fn offset(self, count: u8) -> Self {
        match self {
            Self::DataRam(word) => Self::DataRam(word + u16::from(count)),
            Self::Register(slot) => Self::Register(slot + count),
            Self::Shadow(slot) => Self::Shadow(slot + count),
        }
    }
}

/// The slot of a compute class method that keeps a symbolic value; the
/// group count words' slots are their order in the QMD.
pub(crate) fn register_slot(offset: u32) -> Option<u8> {
    SYMBOLIC_REGISTERS
        .iter()
        .position(|&register| register == offset)
        .map(|slot| slot as u8)
}

/// A channel's macro value buffer, created when a symbolic value first
/// reaches the back.
pub(crate) struct MacroValues {
    buffer: OwnedBuffer,
}
impl MacroValues {
    pub(crate) fn new(resources: &GuestResources) -> Result<Self, ThreedError> {
        let buffer = resources
            .renderer_resources
            .gal
            .create_owned_buffer(WORDS * 4, BufferAccess::DEVICE_MEMORY)
            .map_err(ThreedError::backend)?;
        Ok(Self { buffer })
    }
    /// The `count` words from `home`.
    pub(crate) fn range(&self, home: Home, count: i32) -> BufferRange {
        BufferRange::new(*self.buffer, home.word() * 4, count * 4)
    }
    /// The three words an indirect dispatch reads its group counts from.
    pub(crate) fn dispatch_arguments(&self) -> BufferRange {
        BufferRange::new(*self.buffer, DISPATCH_ARGUMENTS * 4, 12)
    }
    /// The bytes of `symbol`: its command word in guest memory, or its data
    /// RAM home.
    pub(crate) fn source(
        &self,
        resources: &mut GuestResources,
        symbol: MacroSymbol,
    ) -> Result<BufferRange, ThreedError> {
        match symbol {
            MacroSymbol::Command(address) => guest_range(resources, address, 4, false),
            MacroSymbol::DataRam(word) => Ok(self.range(Home::DataRam(word), 1)),
        }
    }
    /// The value in `home`, once the GPU wrote it.
    pub(crate) fn read(&self, gal: &GalProducer, home: Home) -> Result<u32, ThreedError> {
        let mut bytes = [0; 4];
        gal.get_buffer_data(&self.buffer, (home.word() * 4) as u64, &mut bytes)
            .map_err(ThreedError::backend)?;
        Ok(u32::from_le_bytes(bytes))
    }
    /// The value of `symbol`: a tracked read of its command word, or its
    /// data RAM home read back.
    pub(crate) fn read_symbol(
        &self,
        resources: &GuestResources,
        symbol: MacroSymbol,
    ) -> Result<u32, ThreedError> {
        match symbol {
            MacroSymbol::Command(address) => read_tracked(resources, address),
            MacroSymbol::DataRam(word) => {
                self.read(&resources.renderer_resources.gal, Home::DataRam(word))
            }
        }
    }
}

/// A tracked read of the guest word at GPU address `address`, which waits
/// for the GPU writes before it.
fn read_tracked(resources: &GuestResources, address: u64) -> Result<u32, ThreedError> {
    let mut bytes = [0; 4];
    resources
        .maps
        .read_tracked(&resources.channel.memory.device_view(), address, &mut bytes)
        .map_err(ThreedError::gpu_access("macro value read"))?;
    Ok(u32::from_le_bytes(bytes))
}

/// The buffer range of `size` guest bytes at GPU address `address`, with
/// its guest writes synchronized; `write` records the GPU write a copy into
/// it makes, so guest reads flush it.
pub(crate) fn guest_range(
    resources: &mut GuestResources,
    address: u64,
    size: u64,
    write: bool,
) -> Result<BufferRange, ThreedError> {
    GuestRange::create(resources, address, size, write)?.get(resources)
}

/// A guest range whose buffers exist. Creating another range can replace
/// those buffers, so a copy between two guest ranges creates both before it
/// takes either's buffer range.
pub(crate) struct GuestRange {
    range: MultiRange,
    write: bool,
}
impl GuestRange {
    /// Creates the buffers of `size` guest bytes at GPU address `address`,
    /// as `guest_range` takes them.
    pub(crate) fn create(
        resources: &mut GuestResources,
        address: u64,
        size: u64,
        write: bool,
    ) -> Result<Self, ThreedError> {
        if write {
            resources.maps.back_for_write(address, size);
        }
        let range = resources
            .buffers
            .translate_and_create_multi_buffers(
                &mut resources.renderer_resources.gal,
                resources.maps,
                address,
                size,
                BufferStage::default(),
            )
            .map_err(ThreedError::backend)?;
        if range.is_unmapped() {
            return Err(ThreedError::Invalid("macro value copy of unmapped memory"));
        }
        Ok(Self { range, write })
    }
    /// The range's buffer range, with its guest writes synchronized.
    pub(crate) fn get(&self, resources: &mut GuestResources) -> Result<BufferRange, ThreedError> {
        resources
            .buffers
            .get_buffer_range(
                &mut resources.renderer_resources.gal,
                &self.range,
                BufferStage::default(),
                self.write,
            )
            .map_err(ThreedError::backend)
    }
}

/// Copies `source` to `destination` on the GPU, in stream order.
pub(crate) fn copy(
    resources: &GuestResources,
    source: BufferRange,
    destination: BufferRange,
) -> Result<(), ThreedError> {
    resources
        .renderer_resources
        .gal
        .pipeline()
        .copy_buffer(source, destination)
        .map_err(ThreedError::backend)
}
