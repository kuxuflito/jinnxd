//! NVDEC's surface cache: decoded pictures kept by
//! guest offsets so reference frames are not read back from guest memory.
//!
//! One cache serves every decoder of the device. Slots are ordered from most
//! to least recently used. A request first looks for a surface of the same
//! decoder, size and offsets, whatever its reference count; then reuses the
//! least recently used unreferenced surface of the same decoder and size,
//! reading it from guest memory; then replaces the last slot if it is
//! unreferenced. Reference counts are signed and unchecked: an unmatched
//! release takes a count below zero, and such a slot is never reused or
//! trimmed. The recorded cache sequences show this; decoders that release each
//! surface once never reach it.

use crate::error::NvdecError;
use crate::image::read_surface;
use crate::memory::DeviceMemory;
use crate::surface::PlanarSurfaceMut;

/// Number of slots: 16 H.264 references and the current frame.
const CACHE_SLOTS: usize = 17;

/// Identifies the decoder that owns a cached surface. The device assigns one
/// per decoder instance and never reuses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecoderId(pub u64);

/// What a decode asks the cache for: the decoder, the guest offsets (in
/// 256-byte units) and the frame size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceRequest {
    pub owner: DecoderId,
    pub luma_offset: u32,
    pub chroma_offset: u32,
    pub width: i32,
    pub height: i32,
}

/// A surface handed out by [`SurfaceCache::get`]; valid until the surface is
/// replaced or trimmed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SurfaceId(u64);

/// A cached surface and the decoder that created it.
struct Entry<S> {
    owner: DecoderId,
    id: SurfaceId,
    surface: S,
}

/// A cache slot. Cleared slots keep zero offsets and size, so they can match
/// no request but are free for replacement.
struct Slot<S> {
    reference_count: i32,
    luma_offset: u32,
    chroma_offset: u32,
    width: i32,
    height: i32,
    entry: Option<Entry<S>>,
}

impl<S> Default for Slot<S> {
    fn default() -> Self {
        Self {
            reference_count: 0,
            luma_offset: 0,
            chroma_offset: 0,
            width: 0,
            height: 0,
            entry: None,
        }
    }
}

impl<S> Slot<S> {
    /// Whether the slot holds a surface of `owner` at the requested size.
    fn matches(&self, owner: DecoderId, width: i32, height: i32) -> bool {
        self.entry.as_ref().is_some_and(|e| e.owner == owner)
            && self.width == width
            && self.height == height
    }

    fn id(&self) -> Option<SurfaceId> {
        self.entry.as_ref().map(|e| e.id)
    }
}

pub struct SurfaceCache<S> {
    slots: Vec<Slot<S>>,
    next_id: u64,
    /// Guest bytes of the plane being read into a surface.
    read_buffer: Vec<u8>,
}

impl<S> Default for SurfaceCache<S> {
    fn default() -> Self {
        Self {
            slots: (0..CACHE_SLOTS).map(|_| Slot::default()).collect(),
            next_id: 0,
            read_buffer: Vec::new(),
        }
    }
}

impl<S: PlanarSurfaceMut> SurfaceCache<S> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes a reference to the surface for `owner` at the given offsets and
    /// size. A reused or new surface is read from guest memory unless both
    /// offsets are zero; zero offsets keep a reused surface's previous pixels.
    /// `create` makes a new surface.
    ///
    /// On an error nothing is undone: a failed read of a reused
    /// surface leaves its slot referenced with the new offsets and its old
    /// position, and a failed read of a new surface drops it with the cache
    /// unchanged.
    pub fn get<M: DeviceMemory + ?Sized>(
        &mut self,
        memory: &M,
        request: SurfaceRequest,
        create: impl FnOnce() -> Result<S, NvdecError>,
    ) -> Result<SurfaceId, NvdecError> {
        let (luma_offset, chroma_offset) = (request.luma_offset, request.chroma_offset);
        self.take(request, create, |surface, buffer| {
            read_surface(memory, surface, luma_offset, chroma_offset, buffer)
        })
    }

    /// Takes a reference as [`get`](Self::get) does, but leaves the pixels of
    /// a reused or new surface unread. Returns whether they differ from the
    /// guest's: the caller reads them with [`read_surface`] before any use
    /// that depends on them, or overwrites every pixel.
    pub fn get_unread(
        &mut self,
        request: SurfaceRequest,
        create: impl FnOnce() -> Result<S, NvdecError>,
    ) -> Result<(SurfaceId, bool), NvdecError> {
        let mut unread = false;
        let id = self.take(request, create, |_, _| {
            unread = true;
            Ok(())
        })?;
        Ok((id, unread))
    }

    /// The slot search of [`get`](Self::get); `fill` loads a reused or new
    /// surface with nonzero offsets.
    fn take(
        &mut self,
        request: SurfaceRequest,
        create: impl FnOnce() -> Result<S, NvdecError>,
        mut fill: impl FnMut(&mut S, &mut Vec<u8>) -> Result<(), NvdecError>,
    ) -> Result<SurfaceId, NvdecError> {
        let SurfaceRequest {
            owner,
            luma_offset,
            chroma_offset,
            width,
            height,
        } = request;
        let found = self.slots.iter().position(|slot| {
            slot.luma_offset == luma_offset
                && slot.chroma_offset == chroma_offset
                && slot.matches(owner, width, height)
        });
        if let Some(index) = found {
            let slot = &mut self.slots[index];
            slot.reference_count = slot.reference_count.wrapping_add(1);
            let id = slot.id();
            self.move_to_front(index);
            if let Some(id) = id {
                return Ok(id);
            }
        }

        let free = self
            .slots
            .iter()
            .rposition(|slot| slot.reference_count == 0 && slot.matches(owner, width, height));
        if let Some(index) = free {
            let slot = &mut self.slots[index];
            slot.reference_count = 1;
            slot.luma_offset = luma_offset;
            slot.chroma_offset = chroma_offset;
            if let Some(entry) = &mut slot.entry {
                let id = entry.id;
                if luma_offset | chroma_offset != 0 {
                    fill(&mut entry.surface, &mut self.read_buffer)?;
                }
                self.move_to_front(index);
                return Ok(id);
            }
        }

        let last = CACHE_SLOTS - 1;
        if self.slots[last].reference_count != 0 {
            return Err(NvdecError::NoFreeSlot);
        }
        let mut surface = create()?;
        if luma_offset | chroma_offset != 0 {
            fill(&mut surface, &mut self.read_buffer)?;
        }
        let id = SurfaceId(self.next_id);
        self.next_id += 1;
        self.move_to_front(last);
        self.slots[0] = Slot {
            reference_count: 1,
            luma_offset,
            chroma_offset,
            width,
            height,
            entry: Some(Entry { owner, id, surface }),
        };
        Ok(id)
    }

    /// Clears the slot of `id`, dropping its surface and references, so no
    /// request finds its pixels. For a surface taken with
    /// [`get_unread`](Self::get_unread) whose pixels could not be loaded.
    /// Unknown surfaces are ignored.
    pub fn discard(&mut self, id: SurfaceId) {
        if let Some(slot) = self.slots.iter_mut().find(|slot| slot.id() == Some(id)) {
            *slot = Slot::default();
        }
    }

    /// Releases one reference. Unknown surfaces are ignored.
    pub fn put(&mut self, id: SurfaceId) {
        if let Some(slot) = self.slots.iter_mut().find(|slot| slot.id() == Some(id)) {
            slot.reference_count = slot.reference_count.wrapping_sub(1);
        }
    }

    /// Drops every unreferenced surface and clears its slot. Context
    /// destruction marks trimming pending; the device calls this on its
    /// subsequent decode.
    pub fn trim(&mut self) {
        for slot in &mut self.slots {
            if slot.reference_count == 0 {
                *slot = Slot::default();
            }
        }
    }

    pub fn surface(&self, id: SurfaceId) -> Option<&S> {
        self.slots
            .iter()
            .find_map(|slot| slot.entry.as_ref().filter(|e| e.id == id))
            .map(|e| &e.surface)
    }

    pub fn surface_mut(&mut self, id: SurfaceId) -> Option<&mut S> {
        self.slots
            .iter_mut()
            .find_map(|slot| slot.entry.as_mut().filter(|e| e.id == id))
            .map(|e| &mut e.surface)
    }

    /// Lends the output and selected references. `None` entries omit a
    /// reference so the decoder can represent a live output alias without
    /// borrowing it as a shared surface. An explicit output id is rejected.
    pub fn output_and_reference_options<const N: usize>(
        &mut self,
        output: SurfaceId,
        references: [Option<SurfaceId>; N],
    ) -> Option<(&mut S, [Option<&S>; N])> {
        if references.contains(&Some(output)) {
            return None;
        }
        let mut current = None;
        let mut found: [Option<&S>; N] = [None; N];
        for entry in self.slots.iter_mut().filter_map(|slot| slot.entry.as_mut()) {
            if entry.id == output {
                current = Some(&mut entry.surface);
            } else {
                for (wanted, out) in references.iter().zip(found.iter_mut()) {
                    if *wanted == Some(entry.id) {
                        *out = Some(&entry.surface);
                    }
                }
            }
        }
        if references
            .iter()
            .zip(&found)
            .any(|(wanted, found)| wanted.is_some() && found.is_none())
        {
            return None;
        }
        Some((current?, found))
    }

    fn move_to_front(&mut self, index: usize) {
        self.slots[..=index].rotate_right(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NvdecSurface, PlanarSurface};

    impl SurfaceId {
        /// Creation order of the surface, starting at 0.
        pub(crate) fn index(self) -> u64 {
            self.0
        }
    }

    impl<S> SurfaceCache<S> {
        /// Slot states from most to least recently used: reference count,
        /// offsets, size, owner and surface.
        pub(crate) fn slots(
            &self,
        ) -> impl Iterator<Item = (i32, u32, u32, i32, i32, Option<u64>, Option<SurfaceId>)> + '_
        {
            self.slots.iter().map(|slot| {
                (
                    slot.reference_count,
                    slot.luma_offset,
                    slot.chroma_offset,
                    slot.width,
                    slot.height,
                    slot.entry.as_ref().map(|e| e.owner.0),
                    slot.id(),
                )
            })
        }
    }

    struct NoMemory;

    impl DeviceMemory for NoMemory {
        fn read(&self, _: u64, data: &mut [u8]) {
            data.fill(0);
        }
        fn write(&mut self, _: u64, _: &[u8]) {}
    }

    #[test]
    fn decode_views_reject_an_output_used_as_reference() {
        let mut cache = SurfaceCache::new();
        let vp9 = DecoderId(0);
        let get = |cache: &mut SurfaceCache<NvdecSurface>, luma, width| {
            cache
                .get(
                    &NoMemory,
                    SurfaceRequest {
                        owner: vp9,
                        luma_offset: luma,
                        chroma_offset: 0,
                        width,
                        height: 8,
                    },
                    || NvdecSurface::vp9(width, 8),
                )
                .unwrap()
        };
        let last = get(&mut cache, 1, 16);
        let current = get(&mut cache, 2, 24);
        // The same offsets and size return the same surface twice.
        assert_eq!(get(&mut cache, 1, 16), last);

        let (output, [a, b]) = cache
            .output_and_reference_options(current, [Some(last), Some(last)])
            .unwrap();
        assert_eq!(
            (output.width(), a.unwrap().width(), b.unwrap().width()),
            (24, 16, 16)
        );
        assert!(
            cache
                .output_and_reference_options(current, [Some(last), Some(current)])
                .is_none()
        );
        let (output, [last, snapshot]) = cache
            .output_and_reference_options(current, [Some(last), None])
            .unwrap();
        assert_eq!((output.width(), last.unwrap().width()), (24, 16));
        assert!(snapshot.is_none());
    }

    #[test]
    fn vp9_surfaces_beyond_32_bit_sizes_are_rejected() {
        assert!(matches!(
            NvdecSurface::vp9(65535, 65535),
            Err(NvdecError::InvalidSurfaceSize)
        ));
        assert!(matches!(
            NvdecSurface::vp9(-1, 8),
            Err(NvdecError::InvalidSurfaceSize)
        ));
        assert!(NvdecSurface::vp9(1920, 1088).is_ok());
    }
}
