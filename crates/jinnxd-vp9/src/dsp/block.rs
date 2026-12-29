//! Exclusive access to one rectangle of 8-bit samples.

use std::marker::PhantomData;
use std::ptr::NonNull;

/// A `width` × `height` rectangle of samples whose rows are `stride` bytes
/// apart. Only the rectangle's own samples are reachable: the bytes between
/// rows belong to someone else (another tile column, or nothing), so no slice
/// spanning several rows is ever formed.
///
/// Invariant: for every `y < height`, the `width` bytes at
/// `ptr + y * stride` are valid and exclusively borrowed for `'a`.
pub(crate) struct BlockMut<'a> {
    ptr: NonNull<u8>,
    stride: usize,
    width: usize,
    height: usize,
    _borrow: PhantomData<&'a mut [u8]>,
}

impl<'a> BlockMut<'a> {
    /// The rectangle at `data[origin]`. Panics if a row leaves `data`.
    pub(crate) fn new(
        data: &'a mut [u8],
        origin: usize,
        stride: usize,
        width: usize,
        height: usize,
    ) -> Self {
        if height > 0 {
            let end = (height - 1)
                .checked_mul(stride)
                .and_then(|rows| rows.checked_add(origin))
                .and_then(|last| last.checked_add(width));
            assert!(
                end.is_some_and(|end| end <= data.len()),
                "sample rectangle outside its buffer"
            );
        }
        // SAFETY: every row lies inside `data` (checked above, or there are
        // no rows), and `data` stays exclusively borrowed for `'a`.
        unsafe {
            Self::from_raw(
                data.as_mut_ptr().wrapping_add(origin),
                stride,
                width,
                height,
            )
        }
    }

    /// # Safety
    ///
    /// For every `y < height`, the `width` bytes at `ptr + y * stride` must be
    /// valid and not accessed through any other path for `'a`.
    pub(crate) unsafe fn from_raw(
        ptr: *mut u8,
        stride: usize,
        width: usize,
        height: usize,
    ) -> Self {
        Self {
            ptr: NonNull::new(ptr).unwrap_or(NonNull::dangling()),
            stride,
            width,
            height,
            _borrow: PhantomData,
        }
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn height(&self) -> usize {
        self.height
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn stride(&self) -> usize {
        self.stride
    }

    /// Row `y`, `width` samples long.
    pub(crate) fn row(&mut self, y: usize) -> &mut [u8] {
        assert!(y < self.height, "row outside the sample rectangle");
        // SAFETY: row `y` is inside the rectangle, so the type's invariant
        // makes its `width` bytes valid and exclusively ours; `&mut self`
        // keeps this the only live reference into the rectangle.
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(y * self.stride), self.width)
        }
    }

    /// The sample at column `x` of row `y`.
    pub(crate) fn get(&self, x: usize, y: usize) -> u8 {
        assert!(
            x < self.width && y < self.height,
            "sample outside the rectangle"
        );
        // SAFETY: (x, y) is inside the rectangle; see the type's invariant.
        unsafe { *self.ptr.as_ptr().add(y * self.stride + x) }
    }

    pub(crate) fn set(&mut self, x: usize, y: usize, value: u8) {
        assert!(
            x < self.width && y < self.height,
            "sample outside the rectangle"
        );
        // SAFETY: (x, y) is inside the rectangle; see the type's invariant.
        unsafe { *self.ptr.as_ptr().add(y * self.stride + x) = value }
    }

    /// The first sample, for vector kernels that address the rectangle
    /// through `stride`. Writes must stay inside the rectangle.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}
