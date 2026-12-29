use std::fmt;

/// What a register write stores, by offset and shadow RAM control.
#[derive(Clone, Copy)]
pub(crate) enum ShadowWrite {
    /// Below 0x200, where writes bypass the shadow RAM: the value.
    Unshadowed,
    /// Passthrough mode (2): the value; the shadow entry keeps its own.
    Passthrough,
    /// Track modes (0 and 1): the value, into the shadow entry as well.
    Track,
    /// Replay mode (3): the shadow entry, whatever the written value.
    Replay,
}

/// Byte-addressed engine registers and MME shadow RAM. Callbacks run even when
/// the resolved value is unchanged; only state invalidation uses `changed`.
#[derive(Clone, Debug)]
pub struct RegisterState {
    values: Box<[u32]>,
    shadow: Box<[u32]>,
    control_offset: Option<u32>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterWrite {
    pub value: u32,
    pub changed: bool,
}
/// A register, or shadow RAM entry, whose values differ between two
/// register states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RegisterDifference {
    pub(crate) offset: u32,
    pub(crate) shadow: bool,
    pub(crate) left: u32,
    pub(crate) right: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterError(pub u32);
impl fmt::Display for RegisterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid engine register byte offset {:#x}", self.0)
    }
}
impl std::error::Error for RegisterError {}
impl RegisterState {
    pub fn new(byte_size: usize, control_offset: u32) -> Self {
        assert!(byte_size.is_multiple_of(4));
        assert!((control_offset as usize) < byte_size && control_offset.is_multiple_of(4));
        Self {
            values: vec![0; byte_size / 4].into(),
            shadow: vec![0; byte_size / 4].into(),
            control_offset: Some(control_offset),
        }
    }
    pub fn new_unshadowed(byte_size: usize) -> Self {
        assert!(byte_size.is_multiple_of(4));
        Self {
            values: vec![0; byte_size / 4].into(),
            shadow: Box::new([]),
            control_offset: None,
        }
    }
    fn index(&self, offset: u32) -> Result<usize, RegisterError> {
        if !offset.is_multiple_of(4) || offset as usize / 4 >= self.values.len() {
            return Err(RegisterError(offset));
        }
        Ok(offset as usize / 4)
    }
    pub fn read(&self, offset: u32) -> Result<u32, RegisterError> {
        Ok(self.values[self.index(offset)?])
    }
    pub fn shadow_control(&self) -> u32 {
        self.control_offset
            .map_or(2, |offset| self.values[offset as usize / 4] & 3)
    }
    pub fn set_shadow_control(&mut self, value: u32) {
        if let Some(offset) = self.control_offset {
            self.values[offset as usize / 4] = value;
        }
    }
    /// Reset values and internal callback updates bypass shadow recording.
    pub fn set_internal(&mut self, offset: u32, value: u32) -> Result<(), RegisterError> {
        let index = self.index(offset)?;
        self.values[index] = value;
        Ok(())
    }
    /// Stores a write of `value` at `offset` through the shadow RAM control
    /// and reports the value stored and whether it changed the register.
    /// Inlined into the engines' and the mirror's write paths, which run
    /// for every register write.
    #[inline(always)]
    pub fn write(&mut self, offset: u32, value: u32) -> Result<RegisterWrite, RegisterError> {
        let index = self.index(offset)?;
        let (value, shadow) = self.stored(index, offset, value);
        if let Some(shadow) = shadow {
            self.shadow[index] = shadow;
        }
        let changed = self.values[index] != value;
        self.values[index] = value;
        Ok(RegisterWrite { value, changed })
    }
    /// What a write at `offset` stores under the shadow RAM control. Inlined
    /// into `write` and `write_changes`, whose cost per register write it is.
    #[inline(always)]
    pub(crate) fn shadow_write(&self, offset: u32) -> ShadowWrite {
        if offset < 0x200 {
            return ShadowWrite::Unshadowed;
        }
        match self.shadow_control() {
            0 | 1 => ShadowWrite::Track,
            2 => ShadowWrite::Passthrough,
            _ => ShadowWrite::Replay,
        }
    }
    /// The value and, when the write sets it, the shadow RAM entry that a
    /// write of `value` at `offset` (index `index`) stores. Inlined into
    /// `write` and `write_changes`, whose cost per register write it is.
    #[inline(always)]
    fn stored(&self, index: usize, offset: u32, value: u32) -> (u32, Option<u32>) {
        match self.shadow_write(offset) {
            ShadowWrite::Unshadowed | ShadowWrite::Passthrough => (value, None),
            ShadowWrite::Track => (value, Some(value)),
            ShadowWrite::Replay => (self.shadow[index], None),
        }
    }
    /// Whether a write of `value` at `offset` would change the register or
    /// its shadow RAM entry.
    #[inline]
    pub(crate) fn write_changes(&self, offset: u32, value: u32) -> Result<bool, RegisterError> {
        let index = self.index(offset)?;
        let (stored, shadow) = self.stored(index, offset, value);
        Ok(self.values[index] != stored
            || shadow.is_some_and(|shadow| self.shadow[index] != shadow))
    }
    /// Whether a write at `offset` sets the register, and its shadow RAM
    /// entry where it has one, to values that do not depend on what they
    /// held.
    #[inline]
    pub(crate) fn write_determines(&self, offset: u32) -> bool {
        matches!(
            self.shadow_write(offset),
            ShadowWrite::Unshadowed | ShadowWrite::Track
        )
    }
    /// Takes the value and shadow RAM entry of the register at `offset`
    /// from `other`, a state of the same engine.
    pub(crate) fn copy_register(&mut self, other: &Self, offset: u32) -> Result<(), RegisterError> {
        let index = self.index(offset)?;
        self.values[index] = other.values[index];
        if let Some(shadow) = self.shadow.get_mut(index) {
            *shadow = other.shadow[index];
        }
        Ok(())
    }
    /// Takes every value and shadow RAM entry from `other`, a state of the
    /// same engine.
    pub(crate) fn copy_from(&mut self, other: &Self) {
        self.values.copy_from_slice(&other.values);
        self.shadow.copy_from_slice(&other.shadow);
    }
    /// How the register at `offset`, or its shadow RAM entry, differs from
    /// `other`'s, a state of the same engine.
    pub(crate) fn register_difference(
        &self,
        other: &Self,
        offset: u32,
    ) -> Option<RegisterDifference> {
        let index = offset as usize / 4;
        let difference = |shadow, left: &[u32], right: &[u32]| {
            (left.get(index) != right.get(index)).then(|| RegisterDifference {
                offset,
                shadow,
                left: left[index],
                right: right[index],
            })
        };
        difference(false, &self.values, &other.values)
            .or_else(|| difference(true, &self.shadow, &other.shadow))
    }
    pub fn address(&self, offset: u32) -> Result<u64, RegisterError> {
        Ok((u64::from(self.read(offset)?) << 32) | u64::from(self.read(offset + 4)?))
    }
    pub fn float(&self, offset: u32) -> Result<f32, RegisterError> {
        Ok(f32::from_bits(self.read(offset)?))
    }
}
