//! Loads, stores and address arithmetic on the support tables the translation reads.
use super::*;

impl Emitter {
    /// The 32-bit word at the read-only table device address `address`.
    pub(super) fn load_readonly_word(&mut self, address: u32) -> u32 {
        let DeviceAddresses {
            word_pointer,
            readonly_word_pointer,
            ..
        } = *self.addresses();
        let zero = self.constant(0);
        let block = self
            .b
            .convert_u_to_ptr(readonly_word_pointer, None, address)
            .unwrap();
        let pointer = self
            .b
            .access_chain(word_pointer, None, block, [zero])
            .unwrap();
        self.load_aligned(self.uint, pointer, 4)
    }

    /// The 64-bit word at the read-only table device address `address`.
    pub(super) fn load_address(&mut self, address: u32) -> u32 {
        let DeviceAddresses {
            ulong,
            entry_pointer,
            readonly_entry_pointer,
            ..
        } = *self.addresses();
        let zero = self.constant(0);
        let block = self
            .b
            .convert_u_to_ptr(readonly_entry_pointer, None, address)
            .unwrap();
        let pointer = self
            .b
            .access_chain(entry_pointer, None, block, [zero])
            .unwrap();
        self.load_aligned(ulong, pointer, 8)
    }

    /// The 128-bit `uvec4` at the read-only table device address `address`.
    pub(super) fn load_readonly_vec4(&mut self, address: u32) -> u32 {
        let DeviceAddresses {
            uvec4,
            vec4_pointer,
            readonly_vec4_pointer,
            ..
        } = *self.addresses();
        let zero = self.constant(0);
        let block = self
            .b
            .convert_u_to_ptr(readonly_vec4_pointer, None, address)
            .unwrap();
        let pointer = self
            .b
            .access_chain(vec4_pointer, None, block, [zero])
            .unwrap();
        self.load_aligned(uvec4, pointer, 16)
    }

    /// Sets bit `index` of the bitmap at the device address `base`, and emits `newly_set`
    /// after setting it where it was clear (see [`Self::set_bits`]).
    pub(super) fn set_bit(&mut self, base: u32, index: u32, newly_set: impl FnOnce(&mut Self)) {
        let one = self.constant(1);
        self.set_bits(base, index, one, newly_set);
    }

    /// Sets the bits `mask << (index & 31)` of the bitmap at the device address `base`, and
    /// emits `newly_set` after setting them where they were not all set.
    ///
    /// The word is read first, so already-set bits cost no atomic operation on host memory,
    /// where every write would otherwise contend for the summary word. The read is a plain
    /// load: while shaders run, bits only go from clear to set, and the back clears them only
    /// between commands, once no command that sets them is in flight. A
    /// stale or merged read that finds a bit clear costs one redundant atomic OR; a read that
    /// finds a bit set saw the OR of an invocation that goes on to emit `newly_set` itself.
    /// Being plain, the reads of repeated marks of one word may be merged by the driver.
    pub(super) fn set_bits(
        &mut self,
        base: u32,
        index: u32,
        mask: u32,
        newly_set: impl FnOnce(&mut Self),
    ) {
        let shift = self.constant(5);
        let word = self
            .b
            .shift_right_logical(self.uint, None, index, shift)
            .unwrap();
        let address = self.table_element(base, 0, word, 4);
        let pointer = self
            .b
            .convert_u_to_ptr(self.addresses().word_pointer, None, address)
            .unwrap();
        let position = self.mask(index, 31);
        let bits = self
            .b
            .shift_left_logical(self.uint, None, mask, position)
            .unwrap();
        let current = self.load_aligned(self.uint, pointer, 4);
        let held = self.b.bitwise_and(self.uint, None, current, bits).unwrap();
        let missing = self.b.i_not_equal(self.boolean, None, held, bits).unwrap();
        let [set, end] = [(); 2].map(|()| self.b.id());
        self.b
            .selection_merge(end, spv::SelectionControl::NONE)
            .unwrap();
        self.b.branch_conditional(missing, set, end, []).unwrap();
        self.begin(set);
        self.atomic_word(
            ir::AtomicOperation::Or,
            pointer,
            spv::Scope::Device,
            spv::MemorySemantics::empty(),
            bits,
        );
        newly_set(self);
        self.b.branch(end).unwrap();
        self.begin(end);
    }

    /// The 64-bit device address at byte `offset` of the support buffer.
    pub(super) fn support_address(&mut self, offset: u32) -> u32 {
        let ulong = self.addresses().ulong;
        let low = self.constant(offset / 4);
        let low = self.support_word(low);
        let high = self.constant(offset / 4 + 1);
        let high = self.support_word(high);
        let low = self.b.u_convert(ulong, None, low).unwrap();
        let high = self.b.u_convert(ulong, None, high).unwrap();
        let shift = self.constant(32);
        let high = self.b.shift_left_logical(ulong, None, high, shift).unwrap();
        self.b.bitwise_or(ulong, None, high, low).unwrap()
    }

    /// The address of element `index` of `stride` bytes in the array at
    /// byte `offset` from the device address `base`.
    pub(super) fn table_element(&mut self, base: u32, offset: u64, index: u32, stride: u64) -> u32 {
        let ulong = self.addresses().ulong;
        let index = self.b.u_convert(ulong, None, index).unwrap();
        let stride = self.constant_bits64(ulong, stride);
        let scaled = self.b.i_mul(ulong, None, index, stride).unwrap();
        let start = if offset == 0 {
            base
        } else {
            let offset = self.constant_bits64(ulong, offset);
            self.b.i_add(ulong, None, base, offset).unwrap()
        };
        self.b.i_add(ulong, None, start, scaled).unwrap()
    }

    /// The 64-bit entry `index` of the table at `table`.
    pub(super) fn load_entry(&mut self, table: u32, index: u32) -> u32 {
        let address = self.table_element(table, 0, index, 8);
        self.load_address(address)
    }

    pub(super) fn entry_equals(&mut self, entry: u32, value: u64) -> u32 {
        let value = self.constant_bits64(self.addresses().ulong, value);
        self.b.i_equal(self.boolean, None, entry, value).unwrap()
    }

    pub(super) fn word_equals(&mut self, word: u32, value: u32) -> u32 {
        let value = self.constant(value);
        self.b.i_equal(self.boolean, None, word, value).unwrap()
    }

    pub(super) fn mask(&mut self, word: u32, mask: u32) -> u32 {
        let mask = self.constant(mask);
        self.b.bitwise_and(self.uint, None, word, mask).unwrap()
    }

    /// Loads a value of `ty` through a physical pointer aligned to
    /// `alignment` bytes.
    pub(in crate::spirv) fn load_aligned(&mut self, ty: u32, pointer: u32, alignment: u32) -> u32 {
        self.b
            .load(
                ty,
                None,
                pointer,
                Some(spv::MemoryAccess::ALIGNED),
                [Operand::LiteralBit32(alignment)],
            )
            .unwrap()
    }

    /// Loads a guest word or word vector of `ty` at `pointer` as `volatility`
    /// says, with the alignment in bytes a physical pointer needs.
    pub(in crate::spirv) fn load_guest(
        &mut self,
        ty: u32,
        pointer: u32,
        alignment: Option<u32>,
        volatility: Volatility,
    ) -> u32 {
        let (access, operands) = guest_memory_access(volatility, alignment);
        self.b.load(ty, None, pointer, access, operands).unwrap()
    }

    /// Stores a guest word or word vector at `pointer` as `volatility` says,
    /// with the alignment in bytes a physical pointer needs.
    pub(in crate::spirv) fn store_guest(
        &mut self,
        pointer: u32,
        value: u32,
        alignment: Option<u32>,
        volatility: Volatility,
    ) {
        let (access, operands) = guest_memory_access(volatility, alignment);
        self.b.store(pointer, value, access, operands).unwrap();
    }

    /// Stores a value through a physical pointer aligned to `alignment` bytes.
    pub(in crate::spirv) fn store_aligned(&mut self, pointer: u32, value: u32, alignment: u32) {
        self.b
            .store(
                pointer,
                value,
                Some(spv::MemoryAccess::ALIGNED),
                [Operand::LiteralBit32(alignment)],
            )
            .unwrap();
    }
}

/// The memory operands of a guest access: `Volatile` as `volatility` says and
/// `Aligned` with its literal where `alignment` is given; none for a plain
/// access without alignment.
fn guest_memory_access(
    volatility: Volatility,
    alignment: Option<u32>,
) -> (Option<spv::MemoryAccess>, Vec<Operand>) {
    let mut access = match volatility {
        Volatility::Plain => spv::MemoryAccess::NONE,
        Volatility::Volatile => spv::MemoryAccess::VOLATILE,
    };
    let operands = match alignment {
        Some(alignment) => {
            access |= spv::MemoryAccess::ALIGNED;
            vec![Operand::LiteralBit32(alignment)]
        }
        None => Vec::new(),
    };
    ((!access.is_empty()).then_some(access), operands)
}
