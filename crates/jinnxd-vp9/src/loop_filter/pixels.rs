//! Byte access restricted to synchronized filter rectangles.

/// The filter keeps ownership of the allocation until scoped workers join.
/// Access is deliberately byte-oriented: no shared or mutable whole-frame
/// slice is constructed while workers are active.
pub(super) struct FilterBytes<'a> {
    cells: &'a [std::cell::UnsafeCell<u8>],
}

// SAFETY: the only pixel operations below are unsafe. The loop-filter caller
// must exclude concurrent access to their exact read/write rectangles using
// the row wavefront. The wrapper never exposes references to pixel storage.
unsafe impl Sync for FilterBytes<'_> {}

impl<'a> FilterBytes<'a> {
    pub(super) fn new(data: &'a mut [u8]) -> Self {
        // SAFETY: UnsafeCell is transparent, and the unique input borrow lasts
        // until this view and every scoped worker reference have been dropped.
        let cells = unsafe { std::slice::from_raw_parts(data.as_mut_ptr().cast(), data.len()) };
        Self { cells }
    }
    pub(super) fn len(&self) -> usize {
        self.cells.len()
    }

    /// The allocation's first byte, for kernels whose caller holds the
    /// wavefront lease of every sample they touch.
    pub(super) fn as_mut_ptr(&self) -> *mut u8 {
        std::cell::UnsafeCell::raw_get(self.cells.as_ptr())
    }

    /// Caller owns this rectangle throughout gather, kernel and scatter.
    pub(super) unsafe fn gather(
        &self,
        origin: usize,
        stride: usize,
        width: usize,
        height: usize,
        out: &mut [u8],
    ) {
        assert!(out.len() >= width * height);
        for row in 0..height {
            let start = origin
                .checked_add(row.checked_mul(stride).unwrap())
                .unwrap();
            assert!(start.checked_add(width).unwrap() <= self.cells.len());
            // SAFETY: bounds were checked; the caller's wavefront lease
            // prevents writes to this exact row span until scatter finishes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.cells.as_ptr().cast::<u8>().add(start),
                    out.as_mut_ptr().add(row * width),
                    width,
                );
            }
        }
    }

    /// Caller owns this rectangle, which contains only samples the kernel
    /// can modify. Read-only p/q halo samples must never be written back.
    pub(super) unsafe fn scatter(
        &self,
        origin: usize,
        stride: usize,
        width: usize,
        height: usize,
        input: &[u8],
        input_stride: usize,
    ) {
        for row in 0..height {
            let start = origin
                .checked_add(row.checked_mul(stride).unwrap())
                .unwrap();
            assert!(start.checked_add(width).unwrap() <= self.cells.len());
            assert!(row * input_stride + width <= input.len());
            // SAFETY: checked bounds and the caller's exclusive wavefront
            // lease cover only the samples written by this kernel.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    input.as_ptr().add(row * input_stride),
                    self.cells.as_ptr().cast::<u8>().cast_mut().add(start),
                    width,
                );
            }
        }
    }
}
