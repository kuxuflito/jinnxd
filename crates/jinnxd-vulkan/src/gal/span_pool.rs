//! The GPU thread copies variable-length arguments into the ring's arena;
//! the render thread releases them in command order. Arguments that do not fit
//! or arrive from another thread live in a block owned by their command.
use super::ring::Padded;
use std::{
    cell::{Cell, UnsafeCell},
    marker::PhantomData,
    mem::{MaybeUninit, align_of, size_of},
    sync::atomic::{AtomicUsize, Ordering},
};

/// Bytes of the ring's span arena.
pub(super) const SPAN_POOL_BYTES: usize = 8 * 1024 * 1024;
/// The largest alignment a span element may need.
const BLOCK: usize = 16;

#[repr(align(16))]
#[derive(Clone, Copy)]
struct Block {
    _bytes: [MaybeUninit<u8>; BLOCK],
}
const _: () = assert!(align_of::<Block>() == BLOCK && size_of::<Block>() == BLOCK);

/// `T` values at `offset` in their command's span storage: the arena for a
/// command in the ring, or the command's own block.
pub(super) struct SpanRef<T> {
    offset: u32,
    bytes: u32,
    values: PhantomData<fn() -> T>,
}
impl<T> Clone for SpanRef<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SpanRef<T> {}
impl<T> SpanRef<T> {
    /// The end of the arena region this span occupies, which its release
    /// returns to the producer; an empty span occupies none.
    pub(super) fn arena_end(self) -> Option<usize> {
        (self.bytes != 0).then(|| self.offset as usize + self.bytes as usize)
    }
}

/// The ring's arena. Its live region runs from the consumer mark up to the
/// producer cursor, circularly.
///
/// SAFETY invariant: only the ring's producer writes the arena, and only bytes
/// outside the live region; a span becomes live when the producer advances its
/// cursor past it before publishing the command that names it, and stays live
/// until the consumer stores a mark past it after executing that command. The
/// consumer only reads the spans of published, unreleased commands. The
/// producer judges free space by the mark it last loaded: the mark only
/// moves forward, toward the cursor, so an older mark only hides freed space.
pub(super) struct Arena {
    blocks: Box<[UnsafeCell<Block>]>,
    /// The consumer mark, stored after each command with a span.
    consumer: Padded<AtomicUsize>,
}
/// The producer's place in the arena: the end of its last span and the
/// consumer mark it last loaded.
#[derive(Default)]
pub(super) struct ArenaCursor {
    end: Cell<usize>,
    mark: Cell<usize>,
}
// SAFETY: see the invariant at `Arena`; writes and reads never overlap.
unsafe impl Sync for Arena {}
impl Arena {
    pub(super) fn new(bytes: usize) -> Self {
        assert!(bytes >= 2 * BLOCK && bytes.is_multiple_of(BLOCK));
        Self {
            blocks: (0..bytes / BLOCK)
                .map(|_| {
                    UnsafeCell::new(Block {
                        _bytes: [MaybeUninit::uninit(); BLOCK],
                    })
                })
                .collect(),
            consumer: Padded(AtomicUsize::new(0)),
        }
    }
    fn capacity(&self) -> usize {
        self.blocks.len() * BLOCK
    }
    fn base(&self) -> *mut u8 {
        UnsafeCell::raw_get(self.blocks.as_ptr()).cast()
    }
    /// Releases the arena up to `end` after the consumer executed the
    /// command whose span ends there.
    pub(super) fn release(&self, end: usize) {
        self.consumer.0.store(end, Ordering::Release);
    }
    pub(super) fn spans(&self) -> Spans<'_> {
        Spans {
            base: self.base(),
            bytes: self.capacity(),
            storage: PhantomData,
        }
    }
    /// A free region of `bytes` bytes at `alignment` after the producer's
    /// `cursor`, or none when the arena has no such region. Only the ring's
    /// producer calls this. The consumer mark is loaded again only when the
    /// one the cursor holds refuses the region.
    #[inline(never)]
    pub(super) fn reserve(
        &self,
        cursor: &ArenaCursor,
        bytes: usize,
        alignment: usize,
    ) -> Option<Region> {
        let capacity = self.capacity();
        if bytes == 0 || !alignment.is_power_of_two() || alignment > BLOCK || bytes >= capacity {
            return None;
        }
        let before = cursor.end.get();
        // A mask, not a division: the alignment is a power of two.
        let aligned = (before + alignment - 1) & !(alignment - 1);
        let wrap = aligned.checked_add(bytes).is_none_or(|end| end >= capacity);
        let offset = if wrap { 0 } else { aligned };
        // Live spans occupy the circular interval from the consumer mark up to
        // `before`. Equal marks mean an empty arena, so a write never ends on
        // the consumer mark.
        let fits = |mark: usize| {
            if before < mark {
                !wrap && offset + bytes < mark
            } else {
                !wrap || bytes < mark
            }
        };
        if !fits(cursor.mark.get()) && !fits(self.load_mark(cursor)) {
            return None;
        }
        Some(Region {
            // SAFETY: `offset + bytes` is inside the arena, and the region is
            // free: outside the live interval, so no published span names it.
            start: unsafe { self.base().add(offset) },
            offset,
            bytes,
        })
    }
    /// Loads the consumer mark into `cursor`.
    #[cold]
    fn load_mark(&self, cursor: &ArenaCursor) -> usize {
        let mark = self.consumer.0.load(Ordering::Acquire);
        cursor.mark.set(mark);
        mark
    }
}

/// A region the producer writes before naming it in a command.
pub(super) struct Region {
    start: *mut u8,
    offset: usize,
    bytes: usize,
}

/// A span stored with its own command.
pub(super) struct SpanBlock(Box<[MaybeUninit<Block>]>);
// SAFETY: the block owns plain bytes written once before it is sent.
unsafe impl Send for SpanBlock {}
impl SpanBlock {
    fn new(bytes: usize) -> Self {
        Self(Box::new_uninit_slice(bytes.div_ceil(BLOCK)))
    }
    fn region(&mut self, bytes: usize) -> Region {
        Region {
            start: self.0.as_mut_ptr().cast(),
            offset: 0,
            bytes,
        }
    }
    pub(super) fn spans(&self) -> Spans<'_> {
        Spans {
            base: self.0.as_ptr().cast_mut().cast(),
            bytes: self.0.len() * BLOCK,
            storage: PhantomData,
        }
    }
}

/// Where the producer writes a span: nowhere for no values, an arena region,
/// or a block that travels with the command.
pub(super) struct SpanTarget<'a, T> {
    place: Place<'a>,
    values: PhantomData<fn() -> T>,
}
enum Place<'a> {
    Empty,
    Arena(Region, &'a ArenaCursor),
    Block(SpanBlock, Region),
}
impl<'a, T> SpanTarget<'a, T> {
    /// The arena region when `arena` is the producer's and the values fit,
    /// otherwise a new block.
    pub(super) fn new(arena: Option<(&Arena, &'a ArenaCursor)>, count: usize) -> Self {
        const { assert!(size_of::<T>() != 0) };
        let bytes = size_of::<T>().checked_mul(count).expect("GAL span length");
        let place = if bytes == 0 {
            Place::Empty
        } else if let Some((arena, cursor)) = arena
            && let Some(region) = arena.reserve(cursor, bytes, align_of::<T>())
        {
            Place::Arena(region, cursor)
        } else {
            let mut block = SpanBlock::new(bytes);
            let region = block.region(bytes);
            Place::Block(block, region)
        };
        Self {
            place,
            values: PhantomData,
        }
    }
    /// The uninitialized values the producer fills.
    pub(super) fn values(&mut self) -> &mut [MaybeUninit<T>] {
        let (Place::Arena(region, _) | Place::Block(_, region)) = &mut self.place else {
            return &mut [];
        };
        // SAFETY: the region is `bytes` writable bytes aligned for `T` that
        // only this target writes: a free arena region (see `Arena`) or a
        // block this target owns.
        unsafe {
            std::slice::from_raw_parts_mut(region.start.cast(), region.bytes / size_of::<T>())
        }
    }
    /// The span of the filled values, with the block that holds them when
    /// they are not in the arena. An arena region becomes live: the
    /// producer's cursor moves past it.
    pub(super) fn finish(self) -> (SpanRef<T>, Option<SpanBlock>) {
        let (region, block) = match self.place {
            Place::Empty => {
                let span = SpanRef {
                    offset: 0,
                    bytes: 0,
                    values: PhantomData,
                };
                return (span, None);
            }
            Place::Arena(region, cursor) => {
                cursor.end.set(region.offset + region.bytes);
                (region, None)
            }
            Place::Block(block, region) => (region, Some(block)),
        };
        let span = SpanRef {
            offset: region.offset as u32,
            bytes: u32::try_from(region.bytes).expect("GAL span length"),
            values: PhantomData,
        };
        (span, block)
    }
}

/// The span storage of a command being executed.
#[derive(Clone, Copy)]
pub(super) struct Spans<'a> {
    base: *mut u8,
    bytes: usize,
    storage: PhantomData<&'a [u8]>,
}
impl<'a> Spans<'a> {
    /// Storage for commands without spans.
    pub(super) const NONE: Spans<'static> = Spans {
        base: std::ptr::NonNull::dangling().as_ptr(),
        bytes: 0,
        storage: PhantomData,
    };
    /// The values of `span`.
    pub(super) fn get<T: Copy>(self, span: SpanRef<T>) -> &'a [T] {
        if span.bytes == 0 {
            return &[];
        }
        let (offset, bytes) = (span.offset as usize, span.bytes as usize);
        assert!(offset + bytes <= self.bytes, "GAL span outside its storage");
        // SAFETY: a `SpanRef<T>` names `bytes` bytes of initialized, aligned
        // `T` values that its producer wrote into this command's storage, and
        // they stay unchanged until the command is released (see `Arena`).
        unsafe { std::slice::from_raw_parts(self.base.add(offset).cast(), bytes / size_of::<T>()) }
    }
}
