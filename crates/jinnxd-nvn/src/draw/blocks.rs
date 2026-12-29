//! What the executor holds of each stage's block and texture bindings for the recorder, and what
//! changed since it sent them. A program's tables say, once per translation, which word of a
//! stage's block each bank slot, storage buffer and handle fills, and which banks the stage's
//! texture handles come from. A command that changes bind state marks the parts of the stages it
//! reaches; a draw resolves the marked parts of its program's stages and sends the stages whose
//! words changed (`resources`).
use super::{COMPUTE, GRAPHICS, STAGES, programs};
use crate::{pools::AttentionStamp, release::family::Family, stage_queries};
use jinnxd_shader::{
    BankReads, BufferDescriptor, PoolTextureHandle, PoolTextureReads, Stage, StorageAddress,
    TextureDescriptor,
    blocks::{BlockWord, COMPUTED_BANK_WORDS, PUSHED_STAGES, window_range},
    spirv::{INDIRECT_DRAW_PARAMETERS_SLOT, ShaderMetadata},
};
use jinnxd_vulkan::{
    compute::{LinkedProgram, StageReplacements},
    driver::{DriverBinding, DriverDescriptor, DriverRange, DriverWord},
};
use rustc_hash::{FxHashMap, FxHasher};
use std::{
    hash::{Hash, Hasher},
    ops::Range,
    sync::{Arc, Weak},
};

/// The constant bank slots a block word can name: the guest banks, the indirect draw parameters
/// and the root tables.
const BANK_SLOTS: usize = jinnxd_shader::ROOT_TABLE_BANKS.end as usize;
/// A bank slot's word in a stage that does not read the bank.
const NO_WORD: u16 = u16::MAX;

/// Parts of a stage's block and bindings: bank words by slot, the storage words, the handle words
/// and the texture bindings.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Dirty {
    pub(super) banks: u32,
    pub(super) parts: u8,
}
impl Dirty {
    pub(super) const STORAGE: u8 = 1;
    pub(super) const HANDLES: u8 = 2;
    pub(super) const TEXTURES: u8 = 4;
    pub(super) const NONE: Self = Self { banks: 0, parts: 0 };
    pub(super) const ALL: Self = Self {
        banks: u32::MAX,
        parts: u8::MAX,
    };
    /// The word of bank slot `slot`; none for a slot past the bank slots.
    pub(super) fn bank(slot: usize) -> Self {
        Self {
            banks: 1u32.checked_shl(slot as u32).unwrap_or(0),
            parts: 0,
        }
    }
    pub(super) fn part(part: u8) -> Self {
        Self {
            banks: 0,
            parts: part,
        }
    }
    pub(super) fn is_empty(self) -> bool {
        self == Self::NONE
    }
    pub(super) fn has(self, part: u8) -> bool {
        self.parts & part != 0
    }
    pub(super) fn has_bank(self, slot: usize) -> bool {
        self.banks & Self::bank(slot).banks != 0
    }
    #[must_use]
    pub(super) fn union(self, other: Self) -> Self {
        Self {
            banks: self.banks | other.banks,
            parts: self.parts | other.parts,
        }
    }
    #[must_use]
    pub(super) fn without(self, other: Self) -> Self {
        Self {
            banks: self.banks & !other.banks,
            parts: self.parts & !other.parts,
        }
    }
    #[must_use]
    pub(super) fn within(self, mask: Self) -> Self {
        Self {
            banks: self.banks & mask.banks,
            parts: self.parts & mask.parts,
        }
    }
    /// The bank slots marked, in increasing order.
    pub(super) fn bank_slots(self) -> impl Iterator<Item = usize> {
        let mut banks = self.banks;
        std::iter::from_fn(move || {
            (banks != 0).then(|| {
                let slot = banks.trailing_zeros() as usize;
                banks &= banks - 1;
                slot
            })
        })
    }
}

/// Where one stage of a program reads its bindings, built once per translation.
#[derive(PartialEq)]
pub(super) struct StageTable {
    pub(super) stage: Stage,
    /// The stage's index in the pushed block.
    pub(super) block: usize,
    /// The block word of each bank slot the stage reads.
    bank_words: [u16; BANK_SLOTS],
    /// The reads the stage makes of each bank slot. A slot without a descriptor counts as read
    /// whole.
    bank_reads: [BankReads; BANK_SLOTS],
    /// The first of the block words through which the stage reads each bank slot at computed
    /// offsets ([`BlockWord::ComputedBank`]).
    computed_words: [u16; BANK_SLOTS],
    /// Whether the banks the stage reads at computed offsets can have update windows. A mod's
    /// module in place of the stage reads them whole at their own words.
    takes_windows: bool,
    /// The parts the stage has: the bank slots it reads, storage, handles and textures.
    pub(super) reads: Dirty,
    pub(super) storage: Range<usize>,
    /// The bank slots, other than the driver's constants, that hold the addresses of the
    /// storage buffers the stage loads through addresses.
    pub(super) address_banks: u32,
    pub(super) handles: Range<usize>,
    /// The number of words in the stage's block.
    words: usize,
    /// The words of the stage's handle bank that its handle words hold.
    pub(super) handle_words: Vec<u32>,
    /// The bank slots the stage's texture handles are read from.
    pub(super) texture_banks: u32,
    /// The parts resolved at every draw or dispatch: storage the stage writes or finds at an
    /// address in memory, storage images, whose writes each draw records, and all of a compute
    /// stage.
    pub(super) every_draw: Dirty,
    /// Whether a direct draw's base vertex and first instance reach the driver's constants.
    pub(super) reads_draw_parameter_words: bool,
    /// Whether an indirect dispatch's group counts reach the driver's constants.
    pub(super) reads_group_counts: bool,
    /// The declarations the texture bindings follow, by which a stage of another program keeps
    /// its bindings.
    textures: Vec<TextureDescriptor>,
    images: Vec<TextureDescriptor>,
    pool_texture_reads: Vec<PoolTextureReads>,
    storage_buffers: Vec<BufferDescriptor>,
    storage_addresses: Vec<StorageAddress>,
    comparisons: Vec<Option<bool>>,
}
/// Where a stage's block holds the words of its banks.
struct BlockPositions {
    /// The number of bank words, which come first.
    banks: usize,
    bank_words: [u16; BANK_SLOTS],
    computed_words: [u16; BANK_SLOTS],
    /// The words of the handle bank that the handle words hold, in block order.
    handle_words: Vec<u32>,
}
impl BlockPositions {
    fn of(block: &[BlockWord]) -> Self {
        let mut positions = Self {
            banks: 0,
            bank_words: [NO_WORD; BANK_SLOTS],
            computed_words: [NO_WORD; BANK_SLOTS],
            handle_words: Vec::new(),
        };
        for (index, &word) in block.iter().enumerate() {
            let (words, slot) = match word {
                BlockWord::Bank(slot) => (&mut positions.bank_words, slot),
                BlockWord::DrawParameters => {
                    (&mut positions.bank_words, INDIRECT_DRAW_PARAMETERS_SLOT)
                }
                BlockWord::ComputedBank(slot) => (&mut positions.computed_words, slot),
                BlockWord::Storage(_)
                | BlockWord::UpdateWindow(_)
                | BlockWord::UpdateWindowRange(_) => continue,
                BlockWord::Handle(word) => {
                    positions.handle_words.push(word);
                    continue;
                }
            };
            if let Some(at) = words.get_mut(usize::from(slot)) {
                *at = index as u16;
            }
            if !matches!(word, BlockWord::ComputedBank(_)) {
                positions.banks += 1;
            }
        }
        positions
    }
}
impl StageTable {
    fn new(
        stage: Stage,
        metadata: &ShaderMetadata,
        (program, replacements): (&LinkedProgram, &StageReplacements),
        family: &Family,
    ) -> Self {
        let BlockPositions {
            banks,
            bank_words,
            computed_words,
            handle_words,
        } = BlockPositions::of(&metadata.block);
        let mut reads = (0..BANK_SLOTS)
            .filter(|&slot| bank_words[slot] != NO_WORD)
            .fold(Dirty::NONE, |reads, slot| reads.union(Dirty::bank(slot)));
        let mut bank_reads = [BankReads {
            known_extent: 0,
            computed: true,
        }; BANK_SLOTS];
        // The first descriptor of a slot gives its reads.
        for descriptor in metadata.constant_buffers.iter().rev() {
            if let Some(reads) = bank_reads.get_mut(usize::from(descriptor.slot)) {
                *reads = descriptor.reads;
            }
        }
        let storage = banks..banks + metadata.storage_buffers.len();
        let handles = storage.end..storage.end + handle_words.len();
        let driver_slot = family.constants.slot;
        let address_banks = metadata
            .storage_addresses
            .iter()
            .filter(|address| u16::from(address.constant_buffer_slot) != driver_slot)
            .fold(0, |banks, address| {
                banks | Dirty::bank(usize::from(address.constant_buffer_slot)).banks
            });
        for (part, present) in [
            (
                Dirty::STORAGE,
                !storage.is_empty() || !metadata.storage_addresses.is_empty(),
            ),
            (Dirty::HANDLES, !handles.is_empty()),
            (
                Dirty::TEXTURES,
                !metadata.textures.is_empty() || !metadata.images.is_empty(),
            ),
        ] {
            if present {
                reads = reads.union(Dirty::part(part));
            }
        }
        let mut every_draw = Dirty::NONE;
        if metadata
            .storage_buffers
            .iter()
            .any(|d| d.write || u16::from(d.constant_buffer_slot) != driver_slot)
        {
            every_draw = every_draw.union(Dirty::part(Dirty::STORAGE));
        }
        if metadata.images.iter().any(|image| {
            image.usage.image_store
                || image.usage.image_atomic
                || image
                    .shape
                    .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::DimBuffer)
        }) {
            every_draw = every_draw.union(Dirty::part(Dirty::TEXTURES));
        }
        if stage == Stage::Compute {
            // A dispatch's driver constants hold its group counts, and the packed compute bank
            // its uniform and storage records. Storage the shader resolves follows its binds.
            every_draw = every_draw.union(Dirty::bank(usize::from(driver_slot)));
            if !metadata.storage_buffers.is_empty() {
                every_draw = every_draw.union(Dirty::part(Dirty::STORAGE));
            }
        }
        let comparisons = metadata
            .textures
            .iter()
            .map(|descriptor| {
                descriptor
                    .shape
                    .is_none()
                    .then(|| program.metadata().sampler_comparison(descriptor.binding))
                    .flatten()
            })
            .collect();
        Self {
            stage,
            block: jinnxd_shader::stage_index(stage) as usize,
            bank_words,
            bank_reads,
            computed_words,
            takes_windows: !replacements.names_module(stage),
            reads,
            storage,
            address_banks,
            handles,
            words: metadata.block.len(),
            handle_words,
            texture_banks: texture_banks(metadata, family),
            every_draw,
            reads_draw_parameter_words: metadata.reads_draw_parameter_words,
            reads_group_counts: metadata.reads_group_counts,
            textures: metadata.textures.clone(),
            images: metadata.images.clone(),
            pool_texture_reads: metadata.pool_texture_reads.clone(),
            storage_buffers: metadata.storage_buffers.clone(),
            storage_addresses: metadata.storage_addresses.clone(),
            comparisons,
        }
    }
    /// The block word of bank slot `slot`.
    pub(super) fn bank_word(&self, slot: usize) -> usize {
        usize::from(self.bank_words[slot])
    }
    pub(super) fn extent(&self, slot: usize) -> Option<u32> {
        self.bank_reads[slot].extent()
    }
    /// The bytes the stage reads of bank slot `slot` at fixed offsets.
    pub(super) fn known_extent(&self, slot: usize) -> u32 {
        self.bank_reads[slot].known_extent
    }
    /// The first of the block words through which the stage reads bank slot `slot` at computed
    /// offsets (`BankWords::computed`); none for a slot without them.
    pub(super) fn computed_words(&self, slot: usize) -> Option<usize> {
        let at = self.computed_words[slot];
        (at != NO_WORD).then_some(usize::from(at))
    }
    /// Whether bank slot `slot` can have an update window.
    pub(super) fn takes_window(&self, slot: usize) -> bool {
        self.takes_windows && self.computed_words(slot).is_some()
    }
    /// The comparison mode the program samples with the separate sampler of the stage's texture
    /// `texture`, by its index in the stage's textures; none for a combined texture or a sampler
    /// without one mode.
    pub(super) fn sampler_comparison(&self, texture: usize) -> Option<bool> {
        self.comparisons[texture]
    }
    /// The number of words in the stage's block.
    pub(super) fn words(&self) -> usize {
        self.words
    }
    fn same_storage(&self, other: &Self) -> bool {
        self.storage_buffers == other.storage_buffers
            && self.storage_addresses == other.storage_addresses
    }
    fn same_textures(&self, other: &Self) -> bool {
        self.textures == other.textures
            && self.images == other.images
            && self.pool_texture_reads == other.pool_texture_reads
            && self.comparisons == other.comparisons
    }
    /// A hash of the table's fixed-size fields and its lists' lengths, which equal tables share.
    fn fingerprint(&self) -> u64 {
        let mut hasher = FxHasher::default();
        self.stage.hash(&mut hasher);
        self.block.hash(&mut hasher);
        self.bank_words.hash(&mut hasher);
        self.bank_reads.hash(&mut hasher);
        self.computed_words.hash(&mut hasher);
        self.takes_windows.hash(&mut hasher);
        self.words.hash(&mut hasher);
        (self.reads.banks, self.reads.parts).hash(&mut hasher);
        self.storage.hash(&mut hasher);
        self.address_banks.hash(&mut hasher);
        self.handles.hash(&mut hasher);
        self.handle_words.hash(&mut hasher);
        self.texture_banks.hash(&mut hasher);
        (self.every_draw.banks, self.every_draw.parts).hash(&mut hasher);
        self.reads_draw_parameter_words.hash(&mut hasher);
        self.reads_group_counts.hash(&mut hasher);
        self.comparisons.hash(&mut hasher);
        [
            self.textures.len(),
            self.images.len(),
            self.pool_texture_reads.len(),
            self.storage_buffers.len(),
            self.storage_addresses.len(),
        ]
        .hash(&mut hasher);
        hasher.finish()
    }
}

/// The stage tables of live programs, by fingerprint. Equal live tables share one allocation,
/// so a program change compares a stage's tables by identity (`BlockShadows::follow`).
#[derive(Default)]
pub(super) struct StageTables(FxHashMap<u64, Vec<Weak<StageTable>>>);
impl StageTables {
    /// Forgets the tables of dropped programs.
    fn prune(&mut self) {
        self.0.retain(|_, tables| {
            tables.retain(|kept| kept.strong_count() != 0);
            !tables.is_empty()
        });
    }
    /// The live table equal to `table`, or `table` kept as the one for its contents.
    fn intern(&mut self, table: StageTable) -> Arc<StageTable> {
        let tables = self.0.entry(table.fingerprint()).or_default();
        if let Some(kept) = tables
            .iter()
            .filter_map(Weak::upgrade)
            .find(|kept| **kept == table)
        {
            return kept;
        }
        let table = Arc::new(table);
        tables.push(Arc::downgrade(&table));
        table
    }
}

/// The bank slots the texture handles of `metadata` are read from; every slot where a handle's
/// banks are not known.
fn texture_banks(metadata: &ShaderMetadata, family: &Family) -> u32 {
    let mut banks = 0u32;
    let mut add = |slot: u16| banks |= Dirty::bank(usize::from(slot)).banks;
    for descriptor in metadata.textures.iter().chain(&metadata.images) {
        if programs::pool_indexed(descriptor.key) {
            // Computed handles leave the heap's array eager: every slot stays materialized,
            // whatever a bank holds.
            let Some(reads) = metadata
                .pool_texture_reads
                .iter()
                .find(|reads| reads.binding == descriptor.binding)
                .and_then(|reads| reads.handles.as_deref())
            else {
                continue;
            };
            for word in reads.iter().flat_map(PoolTextureHandle::words) {
                add(u16::from(word.slot));
            }
            continue;
        }
        let read = stage_queries::texture_ids(descriptor.key, family.handles, |slot, _| {
            add(slot);
            Ok(0)
        });
        if read.is_err() {
            return u32::MAX;
        }
    }
    banks
}

/// The tables of each NVN stage of one translation.
pub(super) struct ProgramTables {
    stages: [Option<Arc<StageTable>>; STAGES],
    /// An address access of a stage reaches memory through an address no storage buffer
    /// bounds, which can be any memory.
    pub(super) unbound_addresses: bool,
}
impl ProgramTables {
    pub(super) fn new(
        (program, replacements): (&LinkedProgram, &StageReplacements),
        family: &Family,
        tables: &mut StageTables,
    ) -> Self {
        tables.prune();
        let mut stages: [Option<Arc<StageTable>>; STAGES] = Default::default();
        let mut unbound_addresses = false;
        for &(nvn, stage) in GRAPHICS.iter().chain(&[(COMPUTE, Stage::Compute)]) {
            if let Some(metadata) = program.guest_metadata(stage) {
                stages[nvn] = Some(tables.intern(StageTable::new(
                    stage,
                    metadata,
                    (program, replacements),
                    family,
                )));
                unbound_addresses |= metadata.unbound_addresses;
            }
        }
        Self {
            stages,
            unbound_addresses,
        }
    }
    pub(super) fn stage(&self, nvn: usize) -> Option<&StageTable> {
        self.stages[nvn].as_deref()
    }
}

/// How a bank slot's word stays current once a draw resolved it; a bank read through a scratch
/// copy, which each draw gathers again, has none.
#[derive(Clone, Copy)]
pub(super) enum BankRetention {
    /// Until a command or a change of the observed counters (`Observed`) marks it.
    Marked,
    /// Until the uniform version generation changes, or a command marks it.
    Versioned,
    /// Also until attention is set on a unit of its address segment range `(address, size)`
    /// after the stage read it.
    Segment((u64, u64)),
    /// Until either ends it: the bank is read from its address segment range around an update
    /// window, which is a version.
    VersionedSegment((u64, u64)),
}

/// The block words of a bank.
#[derive(Clone, Copy)]
pub(super) struct BankWords {
    pub(super) word: DriverWord,
    /// The bytes from the bank's start that `word` covers, or none when it covers the whole
    /// bound bank.
    extent: Option<u32>,
    /// The words of the loads at computed offsets, for a bank with an update window.
    window: Option<[DriverWord; COMPUTED_BANK_WORDS]>,
}
impl BankWords {
    /// A bank at `range`, which holds its first `extent` bytes, or all of them for none.
    pub(super) fn new(range: DriverRange, extent: Option<u32>) -> Self {
        Self {
            word: DriverWord::address(range),
            extent,
            window: None,
        }
    }
    /// A bank whose first `known_extent` bytes are at `known`, whose vectors from `first` are
    /// in the update window `window`, and whose other bytes are at `bank`.
    pub(super) fn windowed(
        (known, known_extent): (DriverRange, u32),
        (window, first, vectors): (DriverRange, u32, u32),
        bank: DriverRange,
    ) -> Self {
        Self {
            word: DriverWord::address(known),
            extent: Some(known_extent),
            window: Some([
                DriverWord::address(bank),
                DriverWord::address(window),
                DriverWord::Value(window_range(first, vectors)),
            ]),
        }
    }
    /// The words of the loads at computed offsets: `BlockWord::ComputedBank`, `UpdateWindow` and
    /// `UpdateWindowRange`. A bank without a window is read whole at its word.
    pub(super) fn computed(&self) -> [DriverWord; COMPUTED_BANK_WORDS] {
        self.window
            .unwrap_or([self.word, self.word, DriverWord::Value(0)])
    }
    /// Whether the words serve what `table` reads of bank slot `slot`.
    fn cover(&self, table: &StageTable, slot: usize) -> bool {
        let need = match self.window {
            Some(_) if !table.takes_windows => return false,
            Some(_) => Some(table.known_extent(slot)),
            None => table.extent(slot),
        };
        match (self.extent, need) {
            (None, _) => true,
            (Some(have), Some(need)) => have >= need,
            (Some(_), None) => false,
        }
    }
}

/// A bank slot's resolved words, kept by logical slot independent of any stage table's packed
/// word layout.
#[derive(Clone, Copy)]
pub(super) struct ResolvedBank {
    pub(super) words: BankWords,
    pub(super) retention: BankRetention,
}

/// Forgets that a stage block of a bind point holds NVN stage `nvn`'s words or bindings.
fn forget_sent(sent: &mut [Option<usize>; PUSHED_STAGES], nvn: usize) {
    for held in sent {
        if *held == Some(nvn) {
            *held = None;
        }
    }
}

/// What the recorder was last sent of one NVN stage's block and texture bindings, what a
/// command changed since, and the address segment ranges its words name, which attention set
/// over them changes.
#[derive(Default)]
pub(super) struct StageShadow {
    pub(super) words: Vec<DriverWord>,
    pub(super) descriptors: Vec<DriverDescriptor>,
    /// The elements of the descriptors' arrays; an array's `first` counts from the stage's first.
    pub(super) elements: Vec<DriverBinding>,
    /// Resolved bank words indexed by logical bank slot, retained across stage-table switches.
    resolved_banks: [Option<ResolvedBank>; BANK_SLOTS],
    /// Non-bank parts (`Dirty::STORAGE | Dirty::HANDLES | Dirty::TEXTURES`) whose shadow state
    /// matches the current binds for the followed stage table.
    valid_parts: u8,
    /// Bank slots changed since `texture_changes` last advanced.
    changed_banks_since_texture_change: u32,
    /// The parts a command changed since the last draw resolved them.
    dirty: Dirty,
    /// The parts the last resolution read through a scratch copy that each draw gathers again,
    /// or a texel buffer whose pool bytes each draw tracks.
    pub(super) redo: Dirty,
    /// The base vertex and first instance in the driver's constants.
    pub(super) draw_words: Option<[u32; 2]>,
    /// The pool storage each storage word reads, which an update over it changes.
    pub(super) storage_reads: Vec<(u64, u64)>,
    /// Counts the changes of the stage's texture inputs, which the pool heaps compare.
    pub(super) texture_changes: u64,
    /// The bank slots whose words are address segment ranges, one bit each, and those ranges as
    /// `(address, size)`.
    segment_banks: u32,
    /// The subset of `segment_banks` whose ranges lie in the virtual window.
    virtual_segment_banks: u32,
    /// The bank slots whose words hold a uniform version, invalidated on version generation
    /// changes.
    versioned_banks: u32,
    bank_ranges: [(u64, u64); BANK_SLOTS],
    /// The address segment ranges of the storage words, as `(address, size)`.
    pub(super) storage_ranges: Vec<(u64, u64)>,
    /// The attention events when the stage last checked its segment ranges: each range it
    /// keeps was read at this stamp or later.
    attention: AttentionStamp,
    /// Last recorder epoch in which the stage's cached segment ranges were marked read.
    pub(super) read_epoch: u64,
}
impl StageShadow {
    /// Stores `bank` for logical bank slot `slot` and records how its word stays current.
    pub(super) fn keep_bank(&mut self, slot: usize, bank: ResolvedBank) {
        let bit = Dirty::bank(slot).banks;
        self.resolved_banks[slot] = Some(bank);
        let versioned = matches!(
            bank.retention,
            BankRetention::Versioned | BankRetention::VersionedSegment(_)
        );
        if versioned {
            self.versioned_banks |= bit;
        } else {
            self.versioned_banks &= !bit;
        }
        match bank.retention {
            BankRetention::Segment(range) | BankRetention::VersionedSegment(range) => {
                self.segment_banks |= bit;
                if crate::virtual_pools::WINDOW.contains(&range.0) {
                    self.virtual_segment_banks |= bit;
                } else {
                    self.virtual_segment_banks &= !bit;
                }
                self.bank_ranges[slot] = range;
            }
            BankRetention::Versioned | BankRetention::Marked => {
                self.segment_banks &= !bit;
                self.virtual_segment_banks &= !bit;
            }
        }
    }
    /// Drops any cached word and retention tracking for the bank slots in `banks`.
    pub(super) fn invalidate_banks(&mut self, banks: u32) {
        if banks == 0 {
            return;
        }
        if banks == u32::MAX {
            self.resolved_banks = [None; BANK_SLOTS];
            self.segment_banks = 0;
            self.virtual_segment_banks = 0;
            self.versioned_banks = 0;
            return;
        }
        self.segment_banks &= !banks;
        self.virtual_segment_banks &= !banks;
        self.versioned_banks &= !banks;
        let mut bits = banks;
        while bits != 0 {
            let slot = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if slot < BANK_SLOTS {
                self.resolved_banks[slot] = None;
            }
        }
    }
    /// Drops the cached word and retention tracking for logical bank slot `slot`.
    pub(super) fn invalidate_bank(&mut self, slot: usize) {
        self.invalidate_banks(Dirty::bank(slot).banks);
    }
    /// Marks non-bank part `part` valid for the followed stage table.
    pub(super) fn mark_valid(&mut self, part: u8) {
        self.valid_parts |= part;
    }
    /// Clears validity of non-bank part `part`.
    pub(super) fn clear_valid(&mut self, part: u8) {
        self.valid_parts &= !part;
    }
    /// Drops the banks and storage whose segment ranges had attention set on them since the
    /// stage read them (`attended`), for every table the stage may follow: the textures whose
    /// handles `texture_banks` holds are marked, and a change of another bank is remembered for
    /// a later table that reads handles from it.
    pub(super) fn note_attended(
        &mut self,
        attended: Dirty,
        texture_banks: u32,
        address_banks: u32,
    ) {
        if attended.banks != 0 {
            self.invalidate_banks(attended.banks);
            if attended.banks & texture_banks != 0 {
                self.mark(Dirty::part(Dirty::TEXTURES));
            } else {
                self.changed_banks_since_texture_change |= attended.banks;
            }
            if attended.banks & address_banks != 0 {
                self.valid_parts &= !Dirty::STORAGE;
            }
        }
        if attended.has(Dirty::STORAGE) {
            self.valid_parts &= !Dirty::STORAGE;
        }
    }
    /// Records `now` as the stamp the stage's segment ranges stand at, and returns the stamp
    /// they were read at when attention was set since in a window the stage keeps ranges in.
    pub(super) fn attention_since(&mut self, now: AttentionStamp) -> Option<AttentionStamp> {
        let since = std::mem::replace(&mut self.attention, now);
        if since == now || (self.segment_banks == 0 && self.storage_ranges.is_empty()) {
            return None;
        }
        let (physical, virtual_window) = self.range_windows();
        let moved = (physical && since.physical != now.physical)
            || (virtual_window && since.virtual_window != now.virtual_window);
        moved.then_some(since)
    }
    /// Whether the stage keeps segment ranges in the physical and in the virtual window.
    fn range_windows(&self) -> (bool, bool) {
        let mut physical = (self.segment_banks & !self.virtual_segment_banks) != 0;
        let mut virtual_window = self.virtual_segment_banks != 0;
        for &(address, _) in &self.storage_ranges {
            if physical && virtual_window {
                break;
            }
            if crate::virtual_pools::WINDOW.contains(&address) {
                virtual_window = true;
            } else {
                physical = true;
            }
        }
        (physical, virtual_window)
    }
    /// Visits every cached address segment range kept by this stage.
    pub(super) fn for_each_segment_range(&self, mut visit: impl FnMut((u64, u64))) {
        let banks = Dirty {
            banks: self.segment_banks,
            parts: 0,
        };
        for slot in banks.bank_slots() {
            visit(self.bank_ranges[slot]);
        }
        for &range in &self.storage_ranges {
            visit(range);
        }
    }
    /// The bank words and storage whose segment ranges `changed` holds for.
    pub(super) fn attended(&self, changed: impl Fn((u64, u64)) -> bool) -> Dirty {
        let banks = Dirty {
            banks: self.segment_banks,
            parts: 0,
        };
        let mut dirty = Dirty::NONE;
        for slot in banks.bank_slots() {
            if changed(self.bank_ranges[slot]) {
                dirty = dirty.union(Dirty::bank(slot));
            }
        }
        if self.storage_ranges.iter().any(|&range| changed(range)) {
            dirty = dirty.union(Dirty::part(Dirty::STORAGE));
        }
        dirty
    }
    /// The stage leaves the program: it reads nothing.
    fn leave_table(&mut self) {
        self.words.clear();
        self.valid_parts = 0;
        self.storage_reads.clear();
        self.storage_ranges.clear();
    }
    /// Clears the stage's texture bindings; returns whether it held any.
    fn clear_bindings(&mut self) -> bool {
        if self.descriptors.is_empty() && self.elements.is_empty() {
            return false;
        }
        self.descriptors.clear();
        self.elements.clear();
        true
    }
    /// Lays the stage's words out for `table`, which follows `previous` (`BlockShadows::follow`):
    /// the resolved banks that cover the table's extents, and the storage and handle words where
    /// `previous` has the same layout and they are valid. Marks the parts that need resolving
    /// and returns whether the words changed. `spare` holds the words built for the new layout,
    /// and takes the previous ones when they change.
    fn follow_words(
        &mut self,
        previous: Option<&StageTable>,
        table: &StageTable,
        spare: &mut Vec<DriverWord>,
    ) -> bool {
        let mut missing = Dirty::NONE;
        spare.clear();
        spare.resize(table.words(), DriverWord::Value(0));
        for slot in table.reads.bank_slots() {
            if !self.dirty.has_bank(slot)
                && let Some(resolved) = self.resolved_banks[slot]
                && resolved.words.cover(table, slot)
            {
                spare[table.bank_word(slot)] = resolved.words.word;
                if let Some(at) = table.computed_words(slot) {
                    spare[at..at + COMPUTED_BANK_WORDS].copy_from_slice(&resolved.words.computed());
                }
            } else {
                missing = missing.union(Dirty::bank(slot));
            }
        }
        let same_storage = previous.is_some_and(|previous| previous.same_storage(table));
        let same_handles =
            previous.is_some_and(|previous| previous.handle_words == table.handle_words);
        for (part, same, words) in [
            (
                Dirty::STORAGE,
                same_storage,
                previous.map(|previous| (previous.storage.clone(), table.storage.clone())),
            ),
            (
                Dirty::HANDLES,
                same_handles,
                previous.map(|previous| (previous.handles.clone(), table.handles.clone())),
            ),
        ] {
            if !table.reads.has(part) {
                self.valid_parts &= !part;
                continue;
            }
            match words {
                Some((from, to)) if same && self.part_reusable(part) => {
                    spare[to].copy_from_slice(&self.words[from]);
                }
                _ => {
                    missing.parts |= part;
                    self.valid_parts &= !part;
                }
            }
        }
        if !table.reads.has(Dirty::STORAGE) {
            self.storage_reads.clear();
            self.storage_ranges.clear();
        }
        self.dirty = self.dirty.union(missing);
        if self.words == *spare {
            return false;
        }
        std::mem::swap(&mut self.words, spare);
        true
    }
    /// Keeps the stage's texture bindings for `table`, which follows `previous`, where the
    /// declarations they follow are the same and they are valid, and marks them otherwise.
    /// Returns whether the bindings were cleared, for a table without textures.
    fn follow_textures(&mut self, previous: Option<&StageTable>, table: &StageTable) -> bool {
        if self.changed_banks_since_texture_change & table.texture_banks != 0 {
            self.mark(Dirty::part(Dirty::TEXTURES));
        }
        if !table.reads.has(Dirty::TEXTURES) {
            self.valid_parts &= !Dirty::TEXTURES;
            return self.clear_bindings();
        }
        let same = previous.is_some_and(|previous| previous.same_textures(table));
        if !(same && self.part_reusable(Dirty::TEXTURES)) {
            // The descriptors resolve again for the new layout without advancing
            // `texture_changes`, which keeps the pool arrays' materialization stamps.
            self.dirty.parts |= Dirty::TEXTURES;
            self.valid_parts &= !Dirty::TEXTURES;
        }
        false
    }
    /// Whether non-bank part `part` is valid and no command marked it.
    fn part_reusable(&self, part: u8) -> bool {
        self.valid_parts & part != 0 && !self.dirty.has(part)
    }
    pub(super) fn mark(&mut self, dirty: Dirty) {
        self.dirty = self.dirty.union(dirty);
        self.invalidate_banks(dirty.banks);
        self.valid_parts &= !dirty.parts;
        if dirty.banks == u32::MAX {
            self.draw_words = None;
        }
        if dirty.has(Dirty::TEXTURES) {
            self.texture_changes = self.texture_changes.wrapping_add(1);
            self.changed_banks_since_texture_change = 0;
        } else {
            self.changed_banks_since_texture_change |= dirty.banks;
        }
    }
    /// Marks texture bindings for a sampled alias refresh without advancing `texture_changes`,
    /// preserving materialized pool-array stamps while allowing stale aliases to be sampled.
    pub(super) fn mark_alias_refresh(&mut self) {
        self.dirty = self.dirty.union(Dirty::part(Dirty::TEXTURES));
        self.valid_parts &= !Dirty::TEXTURES;
    }
    /// The parts marked since the last call.
    pub(super) fn take_dirty(&mut self) -> Dirty {
        std::mem::take(&mut self.dirty)
    }
}

/// The counters of the changes no bind command makes, as the last draw saw them: the recorder's
/// epoch, whose end drops every upload; the pool generation; the uniform version generation; the
/// resident sync generation, which rises where CPU writes may follow; and the sampled alias
/// refresh.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Observed {
    pub(super) epoch: u64,
    pub(super) pools: u64,
    pub(super) versions: u64,
    pub(super) syncs: u64,
    pub(super) alias_refresh: Option<u64>,
}

/// The block shadows of every NVN stage, the program each bind point's shadows follow, and what
/// the recorder holds in each bind point's pushed block.
#[derive(Default)]
pub(super) struct BlockShadows {
    pub(super) stages: [StageShadow; STAGES],
    tables: [Option<Arc<ProgramTables>>; 2],
    /// The NVN stage whose words each stage block of each bind point holds.
    sent: [[Option<usize>; PUSHED_STAGES]; 2],
    /// The NVN stage whose texture bindings each stage of each bind point holds.
    sent_bindings: [[Option<usize>; PUSHED_STAGES]; 2],
    /// The support bytes each bind point's pushed block names.
    pub(super) support: [Option<DriverRange>; 2],
    observed: Observed,
    /// The words a stage's block takes at a program change, exchanged with the stage's words
    /// when they differ, so that following a program allocates nothing once it has grown.
    spare_words: Vec<DriverWord>,
}
impl BlockShadows {
    /// Marks every part of every stage, for the recorder to be sent all of it again.
    pub(super) fn mark_all(&mut self) {
        for stage in &mut self.stages {
            stage.mark(Dirty::ALL);
        }
        self.sent = Default::default();
        self.sent_bindings = Default::default();
        self.support = [None; 2];
    }
    /// Bank slot `slot` of NVN stage `nvn` changed, and with it the textures whose handles the
    /// stage reads there.
    pub(super) fn bank_changed(&mut self, nvn: usize, slot: usize) {
        let mut dirty = Dirty::bank(slot);
        let texture_banks = self.tables[usize::from(nvn == COMPUTE)]
            .as_ref()
            .and_then(|tables| tables.stage(nvn))
            .map_or(0, |table| table.texture_banks);
        if texture_banks & dirty.banks != 0 {
            dirty.parts |= Dirty::TEXTURES;
        }
        self.stages[nvn].mark(dirty);
    }
    /// Marks `dirty` in every stage.
    pub(super) fn mark_every(&mut self, dirty: Dirty) {
        for stage in &mut self.stages {
            stage.mark(dirty);
        }
    }
    /// The uniform version generation the current draw started under.
    pub(super) fn observed_versions(&self) -> u64 {
        self.observed.versions
    }
    /// Takes the counters a draw sees and marks only the domains affected by each counter:
    /// an epoch change sends every block again, pool or sync changes invalidate every stage,
    /// version changes invalidate only bank slots holding uniform versions, and a non-empty
    /// alias refresh marks texture bindings without advancing `texture_changes`.
    pub(super) fn observe(&mut self, observed: Observed) {
        if self.observed == observed {
            return;
        }
        if self.observed.epoch != observed.epoch {
            self.mark_all();
        } else if self.observed.pools != observed.pools || self.observed.syncs != observed.syncs {
            self.mark_every(Dirty::ALL);
        } else {
            if self.observed.versions != observed.versions {
                for (nvn, stage) in self.stages.iter_mut().enumerate() {
                    let banks = stage.versioned_banks;
                    if banks != 0 {
                        let texture_banks = self.tables[usize::from(nvn == COMPUTE)]
                            .as_ref()
                            .and_then(|tables| tables.stage(nvn))
                            .map_or(0, |table| table.texture_banks);
                        let parts = if banks & texture_banks != 0 {
                            Dirty::TEXTURES
                        } else {
                            0
                        };
                        stage.mark(Dirty { banks, parts });
                    }
                }
            }
            if observed.alias_refresh.is_some()
                && self.observed.alias_refresh != observed.alias_refresh
            {
                for stage in &mut self.stages {
                    stage.mark_alias_refresh();
                }
            }
        }
        self.observed = observed;
    }
    /// Follows the program of `tables` at bind point `point`. Each stage whose table changed
    /// keeps the resolved bank words that cover the new table and the storage, handle and
    /// texture parts whose layout it shares with the previous table, and marks the rest
    /// (`StageShadow::follow_words`, `StageShadow::follow_textures`); `texture_changes`
    /// advances only when a bank supplying texture handles to the new table changed.
    pub(super) fn follow(&mut self, point: usize, tables: &Arc<ProgramTables>) {
        if self.tables[point]
            .as_ref()
            .is_some_and(|followed| Arc::ptr_eq(followed, tables))
        {
            return;
        }
        let previous = self.tables[point].replace(Arc::clone(tables));
        for (nvn, shadow) in self.stages.iter_mut().enumerate() {
            let previous_table = previous
                .as_ref()
                .and_then(|previous| previous.stages[nvn].as_ref());
            let table = tables.stages[nvn].as_ref();
            let same = match (previous_table, table) {
                (None, None) => true,
                (Some(previous_table), Some(table)) => Arc::ptr_eq(previous_table, table),
                _ => false,
            };
            if same {
                continue;
            }
            let Some(table) = table.map(Arc::as_ref) else {
                shadow.leave_table();
                forget_sent(&mut self.sent[point], nvn);
                if shadow.clear_bindings() {
                    forget_sent(&mut self.sent_bindings[point], nvn);
                }
                continue;
            };
            let previous_table = previous_table.map(Arc::as_ref);
            if shadow.follow_words(previous_table, table, &mut self.spare_words)
                && self.sent[point][table.block] == Some(nvn)
            {
                self.sent[point][table.block] = None;
            }
            if shadow.follow_textures(previous_table, table) {
                forget_sent(&mut self.sent_bindings[point], nvn);
            }
        }
    }
    /// Whether stage block `block` of bind point `point` holds NVN stage `nvn`'s words.
    pub(super) fn holds(&self, point: usize, block: usize, nvn: usize) -> bool {
        self.sent[point][block] == Some(nvn)
    }
    /// Records that stage block `block` of bind point `point` holds NVN stage `nvn`'s words.
    pub(super) fn mark_sent(&mut self, point: usize, block: usize, nvn: usize) {
        self.sent[point][block] = Some(nvn);
    }
    /// Whether stage `block` of bind point `point` holds NVN stage `nvn`'s texture bindings.
    pub(super) fn holds_bindings(&self, point: usize, block: usize, nvn: usize) -> bool {
        self.sent_bindings[point][block] == Some(nvn)
    }
    /// Records that stage `block` of bind point `point` holds NVN stage `nvn`'s texture bindings.
    pub(super) fn mark_bindings_sent(&mut self, point: usize, block: usize, nvn: usize) {
        self.sent_bindings[point][block] = Some(nvn);
    }
}
