//! Byte access to memory that other threads may access at the same time:
//! guest memory, which generated code and host threads change, and the host
//! mappings of GPU buffers, which one thread writes while another reads
//! them.
//!
//! On the supported x86-64 hosts all byte accesses here use assembly,
//! without Rust references, pointer-copy intrinsics or Rust atomic accesses
//! to those bytes. Assembly retains its default compiler-visible memory
//! effects: concurrent contents are not invariant, even for a load. Rust
//! atomics remain suitable for metadata, which does not overlap these bytes.
//!
//! This is a platform/compiler boundary, not a Rust atomic-memory protocol.
//! Plain copies can tear, and callers still supply synchronization and
//! mapping lifetime. Locked operations provide x86 atomicity across aliases.
//! The existing software fallback for other host architectures is outside
//! the x86-64 runtime contract.
//!
//! Copies between disjoint ranges follow the vector paths of glibc's
//! `memmove` (`memmove-vec-unaligned-erms`), so they cost what that
//! `memmove` does: short copies move a first and a last piece that may overlap,
//! longer ones align the destination and loop over 128-byte blocks (with
//! AVX, else SSE2), backward when forward loads would alias earlier stores,
//! and with non-temporal stores from glibc's threshold on. glibc's
//! `rep movsb` range between its thresholds is not taken; the loop covers
//! it. Within one copy, a byte that two overlapping pieces write gets the
//! same value both times unless another thread changes the source
//! meanwhile; the later piece's value then remains, as in any racing copy.
//!
//! Every function requires that its whole range stays mapped, with the
//! needed access, for the duration of the call, and that host buffers passed
//! in do not overlap the memory accessed through pointers.

#[cfg(target_arch = "x86_64")]
/// Clears the upper halves of the vector registers, as glibc leaves them
/// after AVX: later SSE code would otherwise wait on them.
macro_rules! vzeroupper {
    () => {
        // SAFETY: changes only vector registers, which it declares clobbered.
        unsafe {
            std::arch::asm!(
                "vzeroupper",
                clobber_abi("C"),
                options(nostack, preserves_flags)
            )
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod compare;
#[cfg(target_arch = "x86_64")]
mod vector;

use crate::GuestMemoryError;

/// A source that completely initializes a destination of its reported size.
///
/// # Safety
/// `byte_len` is the exact initialization length. `initialize` must return an
/// error for any other destination length and may return Ok only after writing
/// every byte. Error or unwind may leave partial bytes, but no initialized
/// reference or owner may escape for those bytes.
pub unsafe trait ByteSource {
    fn byte_len(&self) -> usize;
    fn initialize(self, output: &mut [std::mem::MaybeUninit<u8>]) -> Result<(), GuestMemoryError>;
}

/// Bytes read only through this module's copies: a host slice, or memory
/// other threads may change at the same time.
#[derive(Clone, Copy)]
pub struct SharedBytes<'a> {
    pointer: *const u8,
    len: usize,
    _bytes: std::marker::PhantomData<&'a [u8]>,
}
impl<'a> SharedBytes<'a> {
    /// # Safety
    /// `pointer..pointer + len` stays readable for `'a`, and other threads
    /// change those bytes only through this module or guest code.
    pub unsafe fn new(pointer: *const u8, len: usize) -> Self {
        Self {
            pointer,
            len,
            _bytes: std::marker::PhantomData,
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The little-endian word at byte `offset`, read once. Panics unless
    /// the word lies inside the bytes.
    #[inline]
    pub fn read_u32(&self, offset: usize) -> u32 {
        assert!(offset < self.len && self.len - offset >= 4);
        // SAFETY: `new`'s readable range contains the word.
        unsafe { platform::read_u32(self.pointer.add(offset)) }
    }
    /// The bytes at `range`. Panics unless `range` lies inside the bytes.
    pub fn slice(self, range: std::ops::Range<usize>) -> Self {
        assert!(range.start <= range.end && range.end <= self.len);
        Self {
            // SAFETY: the start lies inside the range `new` keeps readable.
            pointer: unsafe { self.pointer.add(range.start) },
            len: range.end - range.start,
            _bytes: std::marker::PhantomData,
        }
    }
    /// Copies the bytes to `output`, which has their length. Panics
    /// otherwise.
    pub fn read_into(self, output: &mut [u8]) {
        assert_eq!(output.len(), self.len);
        // SAFETY: a host buffer of this length, separate from these bytes,
        // which `new` keeps readable.
        unsafe { self.copy_to(output.as_mut_ptr()) }
    }
    /// Copies the bytes to `destination`.
    ///
    /// # Safety
    /// `destination..destination + self.len()` is writable for the call and
    /// does not overlap these bytes.
    pub(crate) unsafe fn copy_to(self, destination: *mut u8) {
        // SAFETY: the caller's and `new`'s contracts.
        unsafe { platform::copy_disjoint(self.pointer, destination, self.len) }
    }
}
impl<'a> From<&'a [u8]> for SharedBytes<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        // SAFETY: a host slice is readable for its lifetime and unchanged.
        unsafe { Self::new(bytes.as_ptr(), bytes.len()) }
    }
}

/// Copies shared bytes into a host buffer.
///
/// # Safety
/// `source..source + output.len()` is mapped readable for the call.
pub unsafe fn read(source: *const u8, output: &mut [u8]) {
    // SAFETY: delegated range contract; `output` is a host buffer.
    unsafe { read_to(source, output.as_mut_ptr(), output.len()) }
}

/// # Safety
/// Source and destination cover `length` readable/writable disjoint bytes.
pub(crate) unsafe fn read_to(source: *const u8, output: *mut u8, length: usize) {
    // SAFETY: delegated source/destination extent and disjointness.
    unsafe { platform::copy_disjoint(source, output, length) }
}

/// Compares guest bytes with a separate host snapshot without copying them.
///
/// # Safety
/// `source..source + expected.len()` remains mapped readable for the call.
pub(crate) unsafe fn matches(source: *const u8, expected: &[u8]) -> bool {
    // SAFETY: delegated mapping contract; expected contains host-owned bytes.
    unsafe { platform::matches(source, expected.as_ptr(), expected.len()) }
}

/// Loads one little-endian word without a locked operation or writeback.
/// Aligned x86-64 reads are indivisible; unaligned reads may tear.
///
/// # Safety
/// `source..source + 4` is mapped readable for the call, at any alignment.
#[inline]
pub(crate) unsafe fn read_u32(source: *const u8) -> u32 {
    // SAFETY: delegated four-byte readable range.
    unsafe { platform::read_u32(source) }
}

/// Copies a host buffer into shared bytes.
///
/// # Safety
/// `destination..destination + input.len()` is mapped writable for the call.
pub unsafe fn write(destination: *mut u8, input: &[u8]) {
    // SAFETY: delegated range contract; `input` is a host buffer.
    unsafe { platform::copy_disjoint(input.as_ptr(), destination, input.len()) }
}

/// Copies between guest ranges with memmove semantics. Overlapping physical
/// ranges must use the same view, so virtual address order also orders overlap.
///
/// # Safety
/// Both ranges are mapped for `size` bytes, the destination writable.
pub(crate) unsafe fn copy(source: *const u8, destination: *mut u8, size: usize) {
    let (from, to) = (source as usize, destination as usize);
    if to > from && to - from < size {
        // SAFETY: reverse order preserves a source overwritten by a later byte.
        unsafe { platform::copy_backward(source, destination, size) }
    } else if from >= to && from - to < size {
        // SAFETY: forward order preserves a source overwritten by an earlier
        // byte.
        unsafe { platform::copy_forward(source, destination, size) }
    } else {
        // SAFETY: the ranges are disjoint.
        unsafe { platform::copy_disjoint(source, destination, size) }
    }
}

/// Sets every byte of a range.
///
/// # Safety
/// `destination..destination + size` is mapped writable for the call.
pub unsafe fn fill(destination: *mut u8, size: usize, value: u8) {
    // SAFETY: delegated range contract.
    unsafe { platform::fill(destination, size, value) }
}

/// Repeats a little-endian word over a guest range whose size is a multiple
/// of four bytes.
///
/// # Safety
/// `destination..destination + size` is mapped writable for the call.
pub(crate) unsafe fn fill_u32(destination: *mut u8, size: usize, value: u32) {
    // SAFETY: the caller checked the range and its word-multiple size.
    unsafe { platform::fill_u32(destination, size, value) }
}

/// Atomically loads 1, 2, 4, 8 or 16 little-endian bytes. A 16-byte load must
/// be 16-byte aligned; narrower loads may be unaligned and may then cross a
/// page, which costs a bus lock.
///
/// # Safety
/// The range is mapped readable and writable for the call: unaligned and
/// 16-byte loads use a locked compare-exchange that writes back the value
/// it read.
pub(crate) unsafe fn load(address: *mut u8, bytes: u8) -> Result<u128, GuestMemoryError> {
    // SAFETY: delegated range contract, including the writable atomic-load view.
    unsafe { platform::load(address, bytes) }
}

/// Atomically stores `value` when the current little-endian contents equal
/// `expected`, returning the contents observed. Widths and alignment are as
/// for [`load`].
///
/// # Safety
/// The range is mapped readable and writable for the call.
pub(crate) unsafe fn compare_exchange(
    address: *mut u8,
    bytes: u8,
    expected: u128,
    value: u128,
) -> Result<u128, GuestMemoryError> {
    // SAFETY: delegated range contract.
    unsafe { platform::compare_exchange(address, bytes, expected, value) }
}

#[cfg(target_arch = "x86_64")]
mod platform {
    use crate::GuestMemoryError;
    use std::arch::asm;

    #[inline]
    pub(super) unsafe fn matches(source: *const u8, expected: *const u8, size: usize) -> bool {
        // SAFETY: delegated range contract.
        unsafe { super::compare::matches(source, expected, size) }
    }

    #[inline]
    pub(super) unsafe fn read_u32(source: *const u8) -> u32 {
        let value: u32;
        // SAFETY: MOV accepts unaligned addresses; the caller retains all four
        // readable bytes. Default memory effects preserve externally changed data.
        unsafe {
            asm!("mov {value:e}, dword ptr [{source}]",
                value = out(reg) value, source = in(reg) source,
                options(nostack));
        }
        value
    }

    pub(super) unsafe fn copy_disjoint(source: *const u8, destination: *mut u8, size: usize) {
        // SAFETY: delegated range contract.
        unsafe { super::vector::copy(source, destination, size) }
    }

    // Explicit inout registers describe REP's pointer/count changes. The compiler
    // preserves RSI/RDI when its ABI makes them nonvolatile (Windows). Neither
    // direction changes DF; the ABI's cleared direction flag remains cleared.
    pub(super) unsafe fn copy_forward(source: *const u8, destination: *mut u8, size: usize) {
        // SAFETY: the caller keeps both complete ranges accessible. Default asm
        // memory effects cover both ranges, including externally changed bytes.
        unsafe {
            asm!(
                "rep movsb",
                inout("rsi") source => _,
                inout("rdi") destination => _,
                inout("rcx") size => _,
                options(nostack),
            );
        }
    }

    pub(super) unsafe fn copy_backward(source: *const u8, destination: *mut u8, size: usize) {
        if size == 0 {
            return;
        }
        // SAFETY: descending bytes stay in the delegated ranges; AL is scratch.
        unsafe {
            asm!(
                "2:",
                "dec {count}",
                "mov al, byte ptr [{source} + {count}]",
                "mov byte ptr [{destination} + {count}], al",
                "test {count}, {count}",
                "jnz 2b",
                source = in(reg) source,
                destination = in(reg) destination,
                count = inout(reg) size => _,
                out("al") _,
                options(nostack),
            );
        }
    }

    pub(super) unsafe fn fill(destination: *mut u8, size: usize, value: u8) {
        // SAFETY: the caller keeps the complete destination writable.
        unsafe {
            asm!(
                "rep stosb",
                inout("rdi") destination => _,
                inout("rcx") size => _,
                in("al") value,
                options(nostack),
            );
        }
    }

    pub(super) unsafe fn fill_u32(destination: *mut u8, size: usize, value: u32) {
        debug_assert!(size.is_multiple_of(4));
        // SAFETY: the caller checked a word-multiple size; STOSD writes the
        // little-endian pattern without touching adjacent bytes.
        unsafe {
            asm!(
                "rep stosd",
                inout("rdi") destination => _,
                inout("rcx") size / 4 => _,
                in("eax") value,
                options(nostack),
            );
        }
    }

    pub(super) unsafe fn load(address: *mut u8, bytes: u8) -> Result<u128, GuestMemoryError> {
        if !matches!(bytes, 1 | 2 | 4 | 8 | 16) {
            return Err(GuestMemoryError::InvalidAtomicWidth(bytes));
        }
        if !(address as usize).is_multiple_of(usize::from(bytes)) || bytes == 16 {
            // Equal zero operands preserve the contents; locked CMPXCHG handles
            // unaligned scalar loads and the aligned 128-bit load.
            return unsafe { compare_exchange(address, bytes, 0, 0) };
        }
        let value: u64;
        // SAFETY: aligned scalar MOV is atomic on x86. Default memory effects
        // prevent compiler motion through synchronization or folding repeated
        // loads; the instruction itself uses x86's load ordering.
        unsafe {
            match bytes {
                1 => asm!("movzx {value:e}, byte ptr [{address}]", value = out(reg) value,
                    address = in(reg) address, options(nostack)),
                2 => asm!("movzx {value:e}, word ptr [{address}]", value = out(reg) value,
                    address = in(reg) address, options(nostack)),
                4 => asm!("mov {value:e}, dword ptr [{address}]", value = out(reg) value,
                    address = in(reg) address, options(nostack)),
                8 => asm!("mov {value}, qword ptr [{address}]", value = out(reg) value,
                    address = in(reg) address, options(nostack)),
                _ => unreachable!(),
            }
        }
        Ok(value.into())
    }

    // Locked CMPXCHG is atomic at any alignment; a 16-byte exchange needs
    // CMPXCHG16B, which requires 16-byte alignment.
    pub(super) unsafe fn compare_exchange(
        address: *mut u8,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        let observed: u128;
        // SAFETY: the caller keeps the range mapped readable and writable.
        unsafe {
            match bytes {
                1 => {
                    let mut current = expected as u8;
                    asm!(
                        "lock cmpxchg byte ptr [{address}], {value}",
                        address = in(reg) address,
                        value = in(reg_byte) value as u8,
                        inout("al") current,
                        options(nostack),
                    );
                    observed = current.into();
                }
                2 => {
                    let mut current = expected as u16;
                    asm!(
                        "lock cmpxchg word ptr [{address}], {value:x}",
                        address = in(reg) address,
                        value = in(reg) value as u16,
                        inout("ax") current,
                        options(nostack),
                    );
                    observed = current.into();
                }
                4 => {
                    let mut current = expected as u32;
                    asm!(
                        "lock cmpxchg dword ptr [{address}], {value:e}",
                        address = in(reg) address,
                        value = in(reg) value as u32,
                        inout("eax") current,
                        options(nostack),
                    );
                    observed = current.into();
                }
                8 => {
                    let mut current = expected as u64;
                    asm!(
                        "lock cmpxchg qword ptr [{address}], {value}",
                        address = in(reg) address,
                        value = in(reg) value as u64,
                        inout("rax") current,
                        options(nostack),
                    );
                    observed = current.into();
                }
                16 => {
                    if !(address as usize).is_multiple_of(16) {
                        return Err(GuestMemoryError::UnsupportedAccess);
                    }
                    let mut low = expected as u64;
                    let mut high = (expected >> 64) as u64;
                    // RBX may be reserved by LLVM, so save it through RSI.
                    // Explicit live operands cannot themselves occupy RBX while
                    // the swap changes it; their ABI preservation is declared.
                    asm!(
                        "xchg rsi, rbx",
                        "lock cmpxchg16b xmmword ptr [rdi]",
                        "mov rbx, rsi",
                        in("rdi") address,
                        inout("rsi") value as u64 => _,
                        in("rcx") (value >> 64) as u64,
                        inout("rax") low,
                        inout("rdx") high,
                        options(nostack),
                    );
                    observed = u128::from(low) | (u128::from(high) << 64);
                }
                _ => return Err(GuestMemoryError::InvalidAtomicWidth(bytes)),
            }
        }
        Ok(observed)
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod platform {
    use crate::GuestMemoryError;
    use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering::SeqCst};

    pub(super) unsafe fn matches(source: *const u8, expected: *const u8, size: usize) -> bool {
        for offset in 0..size {
            if unsafe { source.add(offset).read() != expected.add(offset).read() } {
                return false;
            }
        }
        true
    }

    pub(super) unsafe fn read_u32(source: *const u8) -> u32 {
        // SAFETY: delegated readable range; the fallback permits unaligned input.
        u32::from_le(unsafe { std::ptr::read_unaligned(source.cast()) })
    }

    pub(super) unsafe fn copy_disjoint(source: *const u8, destination: *mut u8, size: usize) {
        unsafe { std::ptr::copy_nonoverlapping(source, destination, size) };
    }

    pub(super) unsafe fn copy_forward(source: *const u8, destination: *mut u8, size: usize) {
        unsafe { std::ptr::copy(source, destination, size) };
    }

    pub(super) unsafe fn copy_backward(source: *const u8, destination: *mut u8, size: usize) {
        unsafe { std::ptr::copy(source, destination, size) };
    }

    pub(super) unsafe fn fill(destination: *mut u8, size: usize, value: u8) {
        unsafe { std::ptr::write_bytes(destination, value, size) };
    }

    pub(super) unsafe fn fill_u32(destination: *mut u8, size: usize, value: u32) {
        let mut pattern = [0; 256];
        for word in pattern.chunks_exact_mut(4) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        let mut offset = 0;
        while offset < size {
            let count = (size - offset).min(pattern.len());
            unsafe { copy_disjoint(pattern.as_ptr(), destination.add(offset), count) };
            offset += count;
        }
    }

    pub(super) unsafe fn load(address: *mut u8, bytes: u8) -> Result<u128, GuestMemoryError> {
        let aligned = (address as usize).is_multiple_of(usize::from(bytes));
        unsafe {
            Ok(match bytes {
                1 => AtomicU8::from_ptr(address).load(SeqCst).into(),
                2 if aligned => AtomicU16::from_ptr(address.cast()).load(SeqCst).into(),
                4 if aligned => AtomicU32::from_ptr(address.cast()).load(SeqCst).into(),
                8 if aligned => AtomicU64::from_ptr(address.cast()).load(SeqCst).into(),
                _ => compare_exchange(address, bytes, 0, 0)?,
            })
        }
    }

    // Other hosts support only naturally aligned widths up to eight bytes.
    pub(super) unsafe fn compare_exchange(
        address: *mut u8,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return Err(if bytes == 16 {
                GuestMemoryError::UnsupportedAccess
            } else {
                GuestMemoryError::InvalidAtomicWidth(bytes)
            });
        }
        if !(address as usize).is_multiple_of(usize::from(bytes)) {
            return Err(GuestMemoryError::UnsupportedAccess);
        }
        let result = |result: Result<_, _>| match result {
            Ok(value) | Err(value) => value,
        };
        // SAFETY: aligned range of the matching width, delegated mapping contract.
        unsafe {
            Ok(match bytes {
                1 => result(AtomicU8::from_ptr(address).compare_exchange(
                    expected as u8,
                    value as u8,
                    SeqCst,
                    SeqCst,
                ))
                .into(),
                2 => result(AtomicU16::from_ptr(address.cast()).compare_exchange(
                    expected as u16,
                    value as u16,
                    SeqCst,
                    SeqCst,
                ))
                .into(),
                4 => result(AtomicU32::from_ptr(address.cast()).compare_exchange(
                    expected as u32,
                    value as u32,
                    SeqCst,
                    SeqCst,
                ))
                .into(),
                _ => result(AtomicU64::from_ptr(address.cast()).compare_exchange(
                    expected as u64,
                    value as u64,
                    SeqCst,
                    SeqCst,
                ))
                .into(),
            })
        }
    }
}
