//! The front's copy of the 3D and 2D registers. Macros run on the front
//! ahead of the engines and read this copy, which applies the writes and the
//! register changes the engines make (`threed_registers`) in stream order,
//! and the front drops the 3D method writes that it shows would change
//! nothing on the back.
//!
//! The mirror follows the registers it knows: a 2D or 3D register a macro
//! read, whose value the first read takes from the back, and a 3D register a
//! method or macro wrote while the write set its value and shadow RAM entry
//! outright. From then on every write that changes it is applied.
use crate::registers::RegisterDifference;
use crate::threed_callbacks::{WriteCallback, register_callback};
use crate::threed_registers::{self, UNIFORM_BUFFER_OFFSET};
use crate::{Engine, GpuArchitecture, RegisterError, RegisterState};
use std::fmt;

/// Macros read zero at and above this register offset and drop writes there.
pub(super) const MACRO_REGISTER_BYTES: u32 = 0x3800;
/// The 3D shadow RAM control, which selects how 3D writes use the shadow RAM.
const SHADOW_CONTROL: u32 = 0x124;

pub(super) struct RegisterMirror {
    threed: RegisterState,
    twod: RegisterState,
    /// 3D registers whose mirror values follow the engine.
    threed_known: Registers,
    /// 3D registers whose writes change a known register: the known ones
    /// and the ones whose callbacks change a known register.
    threed_tracked: Registers,
    /// Known 3D registers whose writes only store their value, so that a
    /// write leaving the register and its shadow RAM entry as they are need
    /// not reach the back.
    threed_store_only: Registers,
    twod_known: Registers,
    /// The 3D class whose methods may act although they have no Maxwell
    /// callback.
    architecture: GpuArchitecture,
}

impl RegisterMirror {
    /// A mirror of a channel's engines as they start. The shadow RAM
    /// control, which the mirror reads itself, is known from the start.
    pub(super) fn new(architecture: GpuArchitecture) -> Self {
        let mut mirror = Self {
            threed: threed_registers::initialized(),
            twod: crate::TwodEngine::initial_registers(),
            threed_known: Registers::new(MACRO_REGISTER_BYTES),
            threed_tracked: Registers::new(MACRO_REGISTER_BYTES),
            threed_store_only: Registers::new(MACRO_REGISTER_BYTES),
            twod_known: Registers::new(MACRO_REGISTER_BYTES),
            architecture,
        };
        mirror.know_threed(SHADOW_CONTROL);
        mirror
    }
    /// The architecture of the channel's classes.
    pub(super) fn architecture(&self) -> GpuArchitecture {
        self.architecture
    }
    /// Whether the mirror follows 2D register `offset`.
    #[inline(always)]
    pub(super) fn knows_twod(&self, offset: u32) -> bool {
        self.twod_known.contains(offset)
    }
    /// Stores a 3D register write from a method or macro; false when it would
    /// leave the back's engine as it is, so that the back need not receive
    /// it: the register has no callback and takes any value, and neither its
    /// value nor its shadow RAM entry changes. A write that sets the register
    /// outright teaches the mirror the register.
    #[inline(always)]
    pub(super) fn write_threed(&mut self, offset: u32, value: u32) -> Result<bool, RegisterError> {
        if self.threed_store_only.contains(offset) && !self.threed.write_changes(offset, value)? {
            return Ok(false);
        }
        if !self.threed_tracked.contains(offset) {
            if !self.threed.write_determines(offset) {
                return Ok(true);
            }
            debug_assert!(
                offset < MACRO_REGISTER_BYTES,
                "the decoder sends 3D register writes below the macro methods"
            );
            self.know_threed(offset);
        }
        self.write_tracked_threed(offset, value)?;
        Ok(true)
    }
    /// Whether a 3D write to `offset` only stores its value, under the
    /// Maxwell callbacks and, on Switch 2, the Ampere class's admission.
    pub(super) fn stores_only(&self, offset: u32) -> bool {
        crate::ThreedEngine::stores_only(offset)
            && (self.architecture == GpuArchitecture::Maxwell
                || crate::threed_ampere::stores_only(offset))
    }
    #[inline(never)]
    fn write_tracked_threed(&mut self, offset: u32, value: u32) -> Result<(), RegisterError> {
        self.threed.write(offset, value)?;
        match register_callback(offset) {
            Some(WriteCallback::UniformBufferUpdate) => {
                threed_registers::advance_uniform_offset(&mut self.threed, 4)
            }
            Some(WriteCallback::SetFalcon04) => threed_registers::set_falcon(&mut self.threed),
            _ => Ok(()),
        }
    }
    #[inline]
    pub(super) fn write_twod(&mut self, offset: u32, value: u32) -> Result<(), RegisterError> {
        if !self.twod_known.contains(offset) {
            return Ok(());
        }
        self.twod.write(offset, value).map(drop)
    }
    /// The FIFO's shadow RAM control (method 0x124), which selects how 3D
    /// writes use the shadow RAM.
    pub(super) fn set_shadow_control(&mut self, value: u32) {
        self.threed.set_shadow_control(value);
    }
    /// Advances the uniform buffer offset past `words` uniform words.
    #[inline]
    pub(super) fn uniform_data(&mut self, words: usize) -> Result<(), RegisterError> {
        if !self.threed_known.contains(UNIFORM_BUFFER_OFFSET) {
            return Ok(());
        }
        let bytes = u32::try_from(words * 4).expect("a packet holds at most 0x1fff words");
        threed_registers::advance_uniform_offset(&mut self.threed, bytes)
    }
    /// Stores a macro's register write on `target`, returning false for a
    /// write beyond the engine's registers or an unchanged store-only 3D
    /// write. Compute registers are not followed, so their writes only go
    /// to the back.
    pub(super) fn macro_write(
        &mut self,
        target: Engine,
        offset: u32,
        value: u32,
    ) -> Result<bool, RegisterError> {
        if offset >= MACRO_REGISTER_BYTES {
            return Ok(false);
        }
        match target {
            Engine::Twod => self.write_twod(offset, value)?,
            Engine::Compute => {}
            _ => return self.write_threed(offset, value),
        }
        Ok(true)
    }
    /// Whether a macro on `target` reading `offset` needs the back's value:
    /// the register is not known yet.
    #[inline]
    pub(super) fn needs_back(&self, target: Engine, offset: u32) -> bool {
        if offset >= MACRO_REGISTER_BYTES {
            return false;
        }
        match target {
            Engine::Twod => !self.twod_known.contains(offset),
            _ => !self.threed_known.contains(offset),
        }
    }
    /// Takes the register a macro on `target` reads at `offset` from the
    /// back's engine registers and follows it from then on.
    #[cold]
    pub(super) fn take(
        &mut self,
        target: Engine,
        offset: u32,
        threed: &RegisterState,
        twod: &RegisterState,
    ) -> Result<(), RegisterError> {
        match target {
            Engine::Twod => {
                self.twod.copy_register(twod, offset)?;
                self.twod_known.insert(offset);
            }
            _ => {
                self.threed.copy_register(threed, offset)?;
                self.know_threed(offset);
            }
        }
        Ok(())
    }
    /// The value a macro on `target` reads at `offset`, which needs nothing
    /// from the back.
    #[inline]
    pub(super) fn macro_read(&self, target: Engine, offset: u32) -> Result<u32, RegisterError> {
        debug_assert!(!self.needs_back(target, offset));
        if offset >= MACRO_REGISTER_BYTES {
            return Ok(0);
        }
        match target {
            Engine::Twod => self.twod.read(offset),
            _ => threed_registers::read(&self.threed, offset),
        }
    }
    /// Stores the 3D register writes of a recognized macro's operation.
    pub(super) fn write_threed_registers(
        &mut self,
        writes: impl IntoIterator<Item = (u32, u32)>,
    ) -> Result<(), RegisterError> {
        for (offset, value) in writes {
            if self.threed_known.contains(offset) {
                self.threed.write(offset, value)?;
            }
        }
        Ok(())
    }
    /// Stores a recognized macro's color masks, which the shadow RAM's
    /// replay mode keeps.
    pub(super) fn set_color_masks(&mut self, values: [u32; 8]) -> Result<(), RegisterError> {
        match threed_registers::color_mask_writes(&self.threed, values) {
            Some(writes) => self.write_threed_registers(writes),
            None => Ok(()),
        }
    }
    /// The first known register where the mirror differs from the engines'
    /// 3D and 2D registers.
    pub(super) fn difference(
        &self,
        threed: &RegisterState,
        twod: &RegisterState,
    ) -> Option<MirrorDifference> {
        let difference = |engine, mirror: &RegisterState, known: &Registers, registers| {
            known.offsets().find_map(|offset| {
                mirror
                    .register_difference(registers, offset)
                    .map(|difference| MirrorDifference { engine, difference })
            })
        };
        difference(Engine::Threed, &self.threed, &self.threed_known, threed)
            .or_else(|| difference(Engine::Twod, &self.twod, &self.twod_known, twod))
    }
    /// Follows the 3D register at `offset`, and the writes that change it.
    #[cold]
    fn know_threed(&mut self, offset: u32) {
        self.threed_known.insert(offset);
        self.threed_tracked.insert(offset);
        if self.stores_only(offset) {
            self.threed_store_only.insert(offset);
        }
        for register in threed_registers::changed_by_writes_to(offset) {
            self.threed_tracked.insert(register);
        }
    }
}

/// A set of register offsets below `MACRO_REGISTER_BYTES`, one bit per
/// register.
struct Registers(Box<[u64]>);

impl Registers {
    fn new(bytes: u32) -> Self {
        Self(vec![0; (bytes as usize / 4).div_ceil(64)].into_boxed_slice())
    }
    /// Whether the set holds `offset`; an offset outside the registers is
    /// not held.
    #[inline(always)]
    fn contains(&self, offset: u32) -> bool {
        let index = offset as usize / 4;
        self.0
            .get(index / 64)
            .is_some_and(|word| word >> (index % 64) & 1 != 0)
    }
    fn insert(&mut self, offset: u32) {
        let index = offset as usize / 4;
        self.0[index / 64] |= 1 << (index % 64);
    }
    fn offsets(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().enumerate().flat_map(|(word_index, &word)| {
            (0..64)
                .filter(move |bit| word >> bit & 1 != 0)
                .map(move |bit| ((word_index * 64 + bit) * 4) as u32)
        })
    }
}

/// A register where the mirror differs from its engine.
#[derive(Debug)]
pub(super) struct MirrorDifference {
    engine: Engine,
    difference: RegisterDifference,
}
impl fmt::Display for MirrorDifference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let RegisterDifference {
            offset,
            shadow,
            left,
            right,
        } = self.difference;
        let place = if shadow { "shadow RAM" } else { "register" };
        write!(
            f,
            "the register mirror differs from the {:?} engine at {place} {offset:#x}: \
             {left:#x} in the mirror, {right:#x} in the engine",
            self.engine
        )
    }
}
