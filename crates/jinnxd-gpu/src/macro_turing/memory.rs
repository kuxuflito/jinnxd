//! The Turing macro method expander's memory: the data RAM that DREAD and
//! DWRITE address, the load FIFO that `MME_DMA_READ_FIFOED` fills, and the
//! class methods at 0x550 to 0x574 and 0xdec that move words between them
//! and guest memory. The 3D (C797) and compute (C7C0) classes share these
//! methods and one copy of this state per channel.
//!
//! Guest memory is read and written through the macro device, which lets
//! the work before the method take effect first; each DMA method completes
//! before the next method runs, so `MME_DMA_SYNC`, `MME_DMA_SYSMEMBAR`,
//! `MME_DMA_WRITE_METHOD_BARRIER` and the load barrier find nothing in
//! flight.
use crate::macro_engine::{MacroDevice, MacroError, MacroSymbol};

/// Words of the macro data RAM that DREAD and DWRITE address.
pub(super) const DATA_RAM_WORDS: usize = 0xc00;
/// Words in a load FIFO of the largest size `SET_MME_DATA_FIFO_CONFIG`
/// selects, 16 KiB, which is also the size a channel starts with: Switch 2
/// software reads into the FIFO without configuring it.
const FIFO_WORDS: usize = 0x1000;
/// Words per FIFO size step: the sizes are 0, 4, 8, 12 and 16 KiB.
const FIFO_SIZE_STEP_WORDS: usize = 0x400;
/// `SET_MME_DATA_FIFO_CONFIG` FIFO_SIZE (bits 2:0): values 0 to 4 are
/// defined.
const FIFO_SIZE_FIELD: u32 = 7;
const FIFO_SIZE_LARGEST: u32 = 4;
/// `SET_MME_MEM_ADDRESS_A` UPPER (bits 16:0).
const ADDRESS_UPPER_FIELD: u32 = 0x1_ffff;

/// `MME_DMA_REDUCTION`'s byte offset.
const REDUCTION: u32 = 0x568;

/// A class method of the macro memory, by byte offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryMethod {
    /// `SET_MME_MEM_ADDRESS_A`: the guest address's upper bits.
    AddressUpper,
    /// `SET_MME_MEM_ADDRESS_B`: the guest address's lower word.
    AddressLower,
    /// `SET_MME_DATA_RAM_ADDRESS`: the data RAM word the DMA methods start at.
    DataRamAddress,
    /// `MME_DMA_READ`: copies guest words into the data RAM.
    Read,
    /// `MME_DMA_READ_FIFOED`: queues guest words for the load barrier.
    ReadFifoed,
    /// `MME_DMA_WRITE`: copies data RAM words to guest memory.
    Write,
    /// `MME_DMA_REDUCTION`: the header names its fields but not the
    /// operation it applies them to.
    Reduction,
    /// `MME_DMA_SYSMEMBAR`: orders the DMA writes for system memory.
    Sysmembar,
    /// `MME_DMA_SYNC`: writes its value to the data RAM once the DMA before
    /// it completed.
    Sync,
    /// `SET_MME_DATA_FIFO_CONFIG`: the load FIFO's size.
    FifoConfig,
    /// `MME_DMA_WRITE_METHOD_BARRIER`: orders the DMA writes before later
    /// methods.
    WriteMethodBarrier,
}

impl MemoryMethod {
    pub(crate) const fn decode(offset: u32) -> Option<Self> {
        Some(match offset {
            0x550 => Self::AddressUpper,
            0x554 => Self::AddressLower,
            0x558 => Self::DataRamAddress,
            0x55c => Self::Read,
            0x560 => Self::ReadFifoed,
            0x564 => Self::Write,
            REDUCTION => Self::Reduction,
            0x56c => Self::Sysmembar,
            0x570 => Self::Sync,
            0x574 => Self::FifoConfig,
            0xdec => Self::WriteMethodBarrier,
            _ => return None,
        })
    }
}

/// The load FIFO: words `start..start + loadable` reached a load barrier
/// and feed loads; the `queued` words after them wait for the next one.
struct LoadFifo {
    words: Box<[u32; FIFO_WORDS]>,
    start: usize,
    loadable: usize,
    queued: usize,
    /// The configured size in words.
    capacity: usize,
}

impl LoadFifo {
    fn len(&self) -> usize {
        self.loadable + self.queued
    }
    /// Room for `count` more words at the end, contiguous after the
    /// words kept.
    fn reserve(&mut self, count: usize) -> Result<&mut [u32], MacroError> {
        if self.len() + count > self.capacity {
            return Err(MacroError::LoadFifoOverflow {
                queued: self.len() as u32,
                requested: count as u32,
                capacity: self.capacity as u32,
            });
        }
        let kept = self.len();
        if self.start + kept + count > FIFO_WORDS {
            self.words.copy_within(self.start..self.start + kept, 0);
            self.start = 0;
        }
        let end = self.start + kept;
        Ok(&mut self.words[end..end + count])
    }
}

/// The macro memory of one channel.
pub(crate) struct MacroMemory {
    data: Box<[u32; DATA_RAM_WORDS]>,
    /// The guest GPU address the DMA methods read and write.
    address: u64,
    /// The data RAM word `MME_DMA_READ`, `MME_DMA_WRITE` and `MME_DMA_SYNC`
    /// start at.
    data_address: u32,
    fifo: LoadFifo,
    /// A bit per data RAM word whose value is symbolic: its home in the
    /// channel's macro value buffer holds it, and the word here is zero.
    symbolic: Box<[u64; DATA_RAM_WORDS / 64]>,
    symbolic_words: u32,
}

/// Byte offsets in `MacroMemory` that native code reads: the data RAM's
/// pointer, and the count of loadable FIFO words, which a load takes before
/// the parameters.
pub(super) const DATA_OFFSET: usize = std::mem::offset_of!(MacroMemory, data);
pub(super) const LOADABLE_OFFSET: usize =
    std::mem::offset_of!(MacroMemory, fifo) + std::mem::offset_of!(LoadFifo, loadable);

impl MacroMemory {
    pub(crate) fn new() -> Self {
        Self {
            data: Box::new([0; DATA_RAM_WORDS]),
            address: 0,
            data_address: 0,
            fifo: LoadFifo {
                words: Box::new([0; FIFO_WORDS]),
                start: 0,
                loadable: 0,
                queued: 0,
                capacity: FIFO_WORDS,
            },
            symbolic: Box::new([0; DATA_RAM_WORDS / 64]),
            symbolic_words: 0,
        }
    }

    /// The data RAM word at `index`, which DREAD and DWRITE address.
    fn data_word(&mut self, index: u32) -> Result<&mut u32, MacroError> {
        self.data
            .get_mut(index as usize)
            .ok_or(MacroError::DataRamRange {
                word: index,
                count: 1,
            })
    }

    /// The data RAM word at `index`: zero when it is symbolic.
    pub(super) fn read_data(&mut self, index: u32) -> Result<u32, MacroError> {
        self.data_word(index).copied()
    }

    /// Writes a concrete value to the data RAM word at `index`.
    pub(super) fn write_data(&mut self, index: u32, value: u32) -> Result<(), MacroError> {
        *self.data_word(index)? = value;
        self.clear_symbolic(index as usize, 1);
        Ok(())
    }

    /// Whether any data RAM word is symbolic.
    pub(crate) fn has_symbolic(&self) -> bool {
        self.symbolic_words != 0
    }

    /// The symbol of the data RAM word at `index` when it is symbolic.
    pub(super) fn symbol(&self, index: u32) -> Option<MacroSymbol> {
        let index = index as usize;
        (index < DATA_RAM_WORDS && self.symbolic[index / 64] & 1 << (index % 64) != 0)
            .then_some(MacroSymbol::DataRam(index as u16))
    }

    /// Makes the data RAM word at `index`, inside the RAM, symbolic: its
    /// home holds its value.
    pub(super) fn set_symbolic(&mut self, index: u32) {
        let index = index as usize;
        self.data[index] = 0;
        let bit = 1 << (index % 64);
        if self.symbolic[index / 64] & bit == 0 {
            self.symbolic[index / 64] |= bit;
            self.symbolic_words += 1;
        }
    }

    /// Gives the data RAM word at `index` the value read from its home,
    /// when it is still symbolic.
    pub(super) fn settle(&mut self, index: u32, value: u32) {
        if self.symbol(index).is_some() {
            self.data[index as usize] = value;
            self.clear_symbolic(index as usize, 1);
        }
    }

    /// Makes `count` data RAM words from `start` concrete, for a write
    /// that replaces them.
    fn clear_symbolic(&mut self, start: usize, count: usize) {
        if self.symbolic_words == 0 {
            return;
        }
        for index in start..(start + count).min(DATA_RAM_WORDS) {
            let bit = 1 << (index % 64);
            if self.symbolic[index / 64] & bit != 0 {
                self.symbolic[index / 64] &= !bit;
                self.symbolic_words -= 1;
            }
        }
    }

    /// Reads the symbolic words among `count` data RAM words from `start`,
    /// for a method that copies them out.
    fn settle_range<D: MacroDevice>(
        &mut self,
        start: u32,
        count: u32,
        device: &mut D,
    ) -> Result<(), D::Error> {
        if self.symbolic_words == 0 {
            return Ok(());
        }
        for index in start..start.saturating_add(count) {
            if self.symbol(index).is_some() {
                let value = device.read_data_ram(index as u16)?;
                self.settle(index, value);
            }
        }
        Ok(())
    }

    /// Fills consecutive DWRITE destinations, retaining the valid prefix
    /// and reporting the first invalid one as a single-word access.
    pub(super) fn fill_data(
        &mut self,
        start: u32,
        count: u32,
        value: u32,
    ) -> Result<(), MacroError> {
        if count == 0 {
            return Ok(());
        }
        self.data_word(start)?;
        let start = start as usize;
        let written = (count as usize).min(DATA_RAM_WORDS - start);
        self.data[start..start + written].fill(value);
        self.clear_symbolic(start, written);
        if written < count as usize {
            return Err(MacroError::DataRamRange {
                word: DATA_RAM_WORDS as u32,
                count: 1,
            });
        }
        Ok(())
    }

    /// The next loadable word without consuming it, for an HLE runtime
    /// precondition checked before execution can fall back to the code.
    pub(super) fn first_fifo(&self) -> Option<u32> {
        (self.fifo.loadable != 0).then(|| self.fifo.words[self.fifo.start])
    }

    /// The `count` data RAM words from `SET_MME_DATA_RAM_ADDRESS`.
    fn data_words(&mut self, count: u32) -> Result<&mut [u32], MacroError> {
        let range = MacroError::DataRamRange {
            word: self.data_address,
            count,
        };
        let start = self.data_address as usize;
        let end = start.checked_add(count as usize).ok_or(range)?;
        self.data.get_mut(start..end).ok_or(range)
    }

    /// The next loadable FIFO word, which a load takes before the macro's
    /// parameters.
    pub(crate) fn pop_fifo(&mut self) -> Option<u32> {
        if self.fifo.loadable == 0 {
            return None;
        }
        let word = self.fifo.words[self.fifo.start];
        self.fifo.start += 1;
        self.fifo.loadable -= 1;
        Some(word)
    }

    /// Drops the loadable words a macro left unread when it ends, as its
    /// parameters are; the words still waiting for a barrier stay queued.
    pub(crate) fn drop_loadable(&mut self) {
        self.fifo.start += self.fifo.loadable;
        self.fifo.loadable = 0;
    }

    /// The `EXTENDED` load barrier: the FIFOed reads before it become
    /// loadable.
    pub(crate) fn barrier(&mut self) {
        self.fifo.loadable += self.fifo.queued;
        self.fifo.queued = 0;
    }

    fn dma_address(&self) -> Result<u64, MacroError> {
        if !self.address.is_multiple_of(4) {
            return Err(MacroError::DmaAlignment(self.address));
        }
        Ok(self.address)
    }

    /// Runs `method` with `value`, reaching guest memory through `device`.
    pub(crate) fn method<D: MacroDevice>(
        &mut self,
        method: MemoryMethod,
        value: u32,
        device: &mut D,
    ) -> Result<(), D::Error> {
        match method {
            MemoryMethod::AddressUpper => {
                self.address =
                    u64::from(self.address as u32) | u64::from(value & ADDRESS_UPPER_FIELD) << 32;
            }
            MemoryMethod::AddressLower => {
                self.address = self.address & !u64::from(u32::MAX) | u64::from(value);
            }
            MemoryMethod::DataRamAddress => self.data_address = value,
            MemoryMethod::Read if value != 0 => {
                let address = self.dma_address()?;
                device.dma_read(address, self.data_words(value)?)?;
                self.clear_symbolic(self.data_address as usize, value as usize);
            }
            MemoryMethod::ReadFifoed if value != 0 => {
                let address = self.dma_address()?;
                let words = self.fifo.reserve(value as usize)?;
                device.dma_read(address, words)?;
                self.fifo.queued += value as usize;
            }
            MemoryMethod::Write if value != 0 => {
                let address = self.dma_address()?;
                self.data_words(value)?;
                self.settle_range(self.data_address, value, device)?;
                device.dma_write(address, self.data_words(value)?)?;
            }
            MemoryMethod::Read | MemoryMethod::ReadFifoed | MemoryMethod::Write => {}
            MemoryMethod::Reduction => {
                return Err(MacroError::UnsupportedMethod {
                    offset: REDUCTION,
                    value,
                }
                .into());
            }
            MemoryMethod::Sync => self.write_data(self.data_address, value)?,
            MemoryMethod::FifoConfig => {
                let size = value & FIFO_SIZE_FIELD;
                if size > FIFO_SIZE_LARGEST {
                    return Err(MacroError::LoadFifoSize(size).into());
                }
                let capacity = size as usize * FIFO_SIZE_STEP_WORDS;
                if self.fifo.len() > capacity {
                    return Err(MacroError::LoadFifoOverflow {
                        queued: self.fifo.len() as u32,
                        requested: 0,
                        capacity: capacity as u32,
                    }
                    .into());
                }
                self.fifo.capacity = capacity;
            }
            MemoryMethod::Sysmembar | MemoryMethod::WriteMethodBarrier => {}
        }
        Ok(())
    }
}
