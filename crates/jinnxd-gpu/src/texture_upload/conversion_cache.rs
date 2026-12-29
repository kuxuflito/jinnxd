//! Converted texture data by content: the result of an ASTC conversion,
//! found again by a hash of everything that determines it, so a texture
//! created again over unchanged guest bytes is not converted again. Owned by
//! the GPU thread's texture cache; least recently used results leave first
//! once the stored bytes exceed the budget.
use super::{Conversion, PlaneData};
use ash::vk;
use jinnxd_texture::{MemoryLayout, TextureLayout};
use jinnxd_vulkan::{
    gal::{BufferRange, OwnedBuffer, UploadBytes},
    graphics::{AstcFallback, AstcSource, ResultProgress, ResultState},
};
use std::collections::HashMap;

const MIB: u64 = 1024 * 1024;
/// The share of the texture cache's memory budget results may use.
const TEXTURE_BUDGET_SHARE: u64 = 8;
const MIN_BUDGET: u64 = 64 * MIB;
const MAX_BUDGET: u64 = 256 * MIB;
/// A result larger than this share of the budget is not stored, so one
/// texture cannot push out most of the others.
const RESULT_BUDGET_SHARE: u64 = 8;
/// Changes whenever the key's encoding or a converter's output changes, so
/// keys stay comparable across sessions.
const KEY_VERSION: u32 = 3;

/// A 128-bit xxh3 hash of a conversion's inputs: the key version, the
/// conversion, the host format, the layout descriptor and the guest bytes,
/// in a fixed little-endian encoding.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ConversionKey(u128);

impl ConversionKey {
    /// The key of converting `guest`, laid out by `layout`, with
    /// `conversion` into `format`. None for conversions the cache does not
    /// keep.
    pub(crate) fn new(
        layout: &TextureLayout,
        conversion: Conversion,
        format: vk::Format,
        guest: &[u8],
    ) -> Option<Self> {
        let (target, astc) = match conversion {
            Conversion::Astc(astc) => (1u32, astc),
            Conversion::AstcBc7(astc) => (2, astc),
            _ => return None,
        };
        let d = layout.descriptor();
        let (memory_layout, [a, b, c], layer_stride) = match d.memory_layout {
            MemoryLayout::Pitch { stride } => (0u32, [stride, 0, 0], 0u64),
            MemoryLayout::BlockLinear {
                gob_blocks_y,
                gob_blocks_z,
                gob_blocks_x,
                layer_stride,
                gob,
            } => {
                let code = match gob {
                    jinnxd_texture::GobArrangement::Tegra => 1,
                    jinnxd_texture::GobArrangement::Turing => 2,
                };
                (
                    code,
                    [gob_blocks_y, gob_blocks_z, gob_blocks_x],
                    layer_stride,
                )
            }
        };
        let words = [
            KEY_VERSION,
            target,
            astc.block_width(),
            astc.block_height(),
            format.as_raw() as u32,
            d.width,
            d.height,
            d.depth,
            d.levels,
            d.layers,
            d.block_width,
            d.block_height,
            d.bytes_per_block,
            memory_layout,
            a,
            b,
            c,
        ];
        let mut hasher = xxhash_rust::xxh3::Xxh3Default::new();
        for word in words {
            hasher.update(&word.to_le_bytes());
        }
        hasher.update(&layer_stride.to_le_bytes());
        hasher.update(&(guest.len() as u64).to_le_bytes());
        hasher.update(guest);
        Some(Self(hasher.digest128()))
    }
}

/// A stored conversion result: the bytes of every level of the texture,
/// as its upload writes them into the level views.
pub(crate) enum Converted {
    /// Host bytes, shared with the uploads that sent them.
    Host(Vec<UploadBytes>),
    /// Device memory the GPU conversion writes, one range per level.
    /// Until a cache call sees the result written, `unwritten` holds its
    /// state and each level its blocks, so that an upload taken before then
    /// converts them if the result was not written.
    Device {
        buffer: OwnedBuffer,
        levels: Vec<DeviceLevel>,
        unwritten: Option<ResultState>,
    },
}

/// One level of a device result.
pub(crate) struct DeviceLevel {
    pub(crate) range: BufferRange,
    /// The blocks the level converts from, while the result is unwritten.
    pub(crate) source: Option<AstcSource>,
}

impl Converted {
    pub(super) fn level_count(&self) -> usize {
        match self {
            Self::Host(levels) => levels.len(),
            Self::Device { levels, .. } => levels.len(),
        }
    }

    /// What the upload of `level` writes into its level view.
    pub(super) fn level(&self, level: usize) -> PlaneData {
        match self {
            Self::Host(levels) => PlaneData::Host {
                bytes: levels[level].clone(),
                region: None,
            },
            Self::Device {
                levels, unwritten, ..
            } => PlaneData::Device {
                source: BufferRange {
                    write: false,
                    ..levels[level].range
                },
                fallback: unwritten
                    .clone()
                    .zip(levels[level].source.clone())
                    .map(|(state, source)| AstcFallback { state, source }),
            },
        }
    }

    /// Bytes the result holds: host bytes, or the device buffer and the
    /// blocks an unwritten result keeps.
    fn bytes(&self) -> u64 {
        match self {
            Self::Host(levels) => levels.iter().map(|level| level.len() as u64).sum(),
            Self::Device { buffer, .. } => buffer.size() as u64 + self.unwritten_bytes(),
        }
    }

    /// The blocks an unwritten device result keeps, which its levels share.
    fn unwritten_bytes(&self) -> u64 {
        match self {
            Self::Device {
                levels,
                unwritten: Some(_),
                ..
            } => levels
                .first()
                .and_then(|level| level.source.as_ref())
                .map_or(0, |source| source.blocks.len() as u64),
            _ => 0,
        }
    }

    /// Where an unwritten device result stands; `None` for other results.
    fn unwritten_progress(&self) -> Option<ResultProgress> {
        match self {
            Self::Device {
                unwritten: Some(state),
                ..
            } => Some(state.progress()),
            _ => None,
        }
    }

    /// Drops the state and blocks a written result no longer needs.
    fn release_unwritten(&mut self) {
        if let Self::Device {
            levels, unwritten, ..
        } = self
        {
            *unwritten = None;
            levels.iter_mut().for_each(|level| level.source = None);
        }
    }
}

struct Slot {
    key: ConversionKey,
    converted: Converted,
    bytes: u64,
    newer: Option<usize>,
    older: Option<usize>,
}

pub(crate) struct ConversionCache {
    budget: u64,
    resident: u64,
    slots: Vec<Option<Slot>>,
    free: Vec<usize>,
    index: HashMap<ConversionKey, usize>,
    newest: Option<usize>,
    oldest: Option<usize>,
    /// Keys of device results not yet seen written, resolved on every
    /// cache call.
    unwritten: Vec<ConversionKey>,
}

impl ConversionCache {
    /// A cache whose budget is a share of `texture_budget`, the texture
    /// cache's memory budget.
    pub(crate) fn new(texture_budget: u64) -> Self {
        Self {
            budget: (texture_budget / TEXTURE_BUDGET_SHARE).clamp(MIN_BUDGET, MAX_BUDGET),
            resident: 0,
            slots: Vec::new(),
            free: Vec::new(),
            index: HashMap::new(),
            newest: None,
            oldest: None,
            unwritten: Vec::new(),
        }
    }

    /// Returns the result under `key` and makes it the most recently used.
    pub(crate) fn get(&mut self, key: ConversionKey) -> Option<&Converted> {
        self.resolve_unwritten();
        let slot = *self.index.get(&key)?;
        self.unlink(slot);
        self.link_newest(slot);
        self.slots[slot].as_ref().map(|slot| &slot.converted)
    }

    /// Whether a result of `bytes` would be stored.
    pub(crate) fn admits(&self, bytes: u64) -> bool {
        bytes <= self.budget / RESULT_BUDGET_SHARE
    }

    /// Stores `converted` under `key` as the most recently used result,
    /// first removing the least recently used ones it does not fit beside.
    /// A result the cache does not admit is dropped.
    pub(crate) fn insert(&mut self, key: ConversionKey, converted: Converted) {
        self.resolve_unwritten();
        let bytes = converted.bytes();
        if !self.admits(bytes) {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            self.remove(slot);
        }
        while self.resident + bytes > self.budget
            && let Some(oldest) = self.oldest
        {
            self.remove(oldest);
        }
        if converted.unwritten_progress().is_some() {
            self.unwritten.push(key);
        }
        let entry = Slot {
            key,
            converted,
            bytes,
            newer: None,
            older: None,
        };
        let slot = match self.free.pop() {
            Some(slot) => {
                self.slots[slot] = Some(entry);
                slot
            }
            None => {
                self.slots.push(Some(entry));
                self.slots.len() - 1
            }
        };
        self.link_newest(slot);
        self.index.insert(key, slot);
        self.resident += bytes;
    }

    /// Settles the device results not yet seen written: a written one drops
    /// the blocks it kept, and one that failed holds nothing and leaves.
    fn resolve_unwritten(&mut self) {
        let mut index = 0;
        while let Some(&key) = self.unwritten.get(index) {
            let slot = self.index.get(&key).copied();
            let progress = slot.and_then(|slot| {
                let entry = self.slots[slot].as_ref()?;
                entry.converted.unwritten_progress()
            });
            match (slot, progress) {
                (_, Some(ResultProgress::Queued)) => {
                    index += 1;
                    continue;
                }
                (Some(slot), Some(ResultProgress::Written)) => {
                    let entry = self.slot_mut(slot);
                    let held = entry.converted.unwritten_bytes();
                    entry.converted.release_unwritten();
                    entry.bytes -= held;
                    self.resident -= held;
                }
                (Some(slot), Some(ResultProgress::Failed)) => self.remove(slot),
                _ => {}
            }
            self.unwritten.swap_remove(index);
        }
    }

    fn remove(&mut self, slot: usize) {
        self.unlink(slot);
        if let Some(entry) = self.slots[slot].take() {
            self.index.remove(&entry.key);
            self.resident -= entry.bytes;
        }
        self.free.push(slot);
    }

    fn unlink(&mut self, slot: usize) {
        let Some(entry) = self.slots[slot].as_mut() else {
            return;
        };
        let (newer, older) = (entry.newer.take(), entry.older.take());
        match newer {
            Some(newer) => self.slot_mut(newer).older = older,
            None => self.newest = older,
        }
        match older {
            Some(older) => self.slot_mut(older).newer = newer,
            None => self.oldest = newer,
        }
    }

    fn link_newest(&mut self, slot: usize) {
        let previous = self.newest.replace(slot);
        self.slot_mut(slot).older = previous;
        match previous {
            Some(previous) => self.slot_mut(previous).newer = Some(slot),
            None => self.oldest = Some(slot),
        }
    }

    fn slot_mut(&mut self, slot: usize) -> &mut Slot {
        self.slots[slot]
            .as_mut()
            .expect("linked conversion cache slots are occupied")
    }
}

#[cfg(test)]
mod tests;
