//! Unique access to buffer and image state owned by the main render queue.
use std::{
    cell::{Cell, UnsafeCell},
    marker::PhantomData,
};

/// The canonical main queue's unique capability for buffer and image state.
/// Device creation constructs it once; queue recording moves it between the
/// idle recording state and its open recorder. Background queues have none.
/// It moves between threads but cannot be shared or cloned.
pub(crate) struct RenderAccess {
    pub(crate) vertices: super::VertexBufferStates,
    _thread: PhantomData<Cell<()>>,
}
impl RenderAccess {
    /// # Safety
    /// Construct exactly once for a newly created device, before publishing its
    /// canonical main queue. All other queues of that device are native-only.
    pub(super) unsafe fn for_new_device() -> Self {
        Self {
            vertices: Default::default(),
            _thread: PhantomData,
        }
    }
}

/// The main queue lends its access to an open recorder and takes it back at
/// submission or abort. Native-only background recordings hold no access.
#[derive(Default)]
pub(crate) struct RenderLoopAccess {
    access: Option<RenderAccess>,
}
impl RenderLoopAccess {
    pub(super) fn main(access: RenderAccess) -> Self {
        Self {
            access: Some(access),
        }
    }
    pub(crate) fn empty_like(&self) -> Self {
        Self::default()
    }
    /// # Safety
    /// Only shader commands of a render-capable recording reach this accessor.
    /// Its canonical main queue holds the unique access. Background entry
    /// points emit native copies, uploads and readbacks, without shader history.
    pub(crate) unsafe fn shader(&mut self) -> &mut RenderAccess {
        // SAFETY: The caller establishes the render-capable recorder invariant.
        unsafe { self.access.as_mut().unwrap_unchecked() }
    }
    pub(crate) fn access(&mut self) -> Option<&mut RenderAccess> {
        self.access.as_mut()
    }
    pub(crate) fn dirty_guest_vertex_buffers(&mut self) {
        if let Some(access) = self.access() {
            access.vertices.dirty_all();
        }
    }
}

/// A value of the render thread that only its device's [`RenderAccess`]
/// reaches: `ro` lends it for a shared borrow of the access, `rw` for a
/// unique one, so the borrow checker keeps a written cell from being read
/// or written through any other path, with no runtime flag.
pub(crate) struct RenderCell<T>(UnsafeCell<T>);
// SAFETY: The value is reached only through `ro` and `rw`, each tied to a
// borrow of a `RenderAccess`. Device creation constructs its sole access;
// the access is `!Sync`, so every borrow of the value happens on the one thread
// holding it, and `rw`'s unique borrow of the access excludes every other
// borrow of any cell for its lifetime. Moving the access moves that
// thread, hence `T: Send`. Dropping the value takes `&mut self` and needs
// no access.
//
// A cell is reached only with its own device's access. Device creation
// publishes exactly one canonical main Queue; its RecordingState owns the
// capability. No public queue clone or access constructor exists. Internal
// QueueTarget.background constructs a native-only recording state. NativeCopy
// excludes shader operations from the background scaled-copy entry; its other
// entry points only upload or copy data. Shader fallbacks execute on the main
// consumer. Every GAL resource resolves for its own renderer (check_renderer),
// domains match the queue (Allocations::from_domains), native recording validates
// retained device identity, and presentation checks frame/queue device identity.
unsafe impl<T: Send> Sync for RenderCell<T> {}
impl<T: Default> Default for RenderCell<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}
impl<T> RenderCell<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self(UnsafeCell::new(value))
    }
    pub(crate) fn ro<'a>(&'a self, _access: &'a RenderAccess) -> &'a T {
        // SAFETY: see `Sync`: no unique borrow of the access, so no `rw`
        // borrow of any cell, lives while this one does.
        unsafe { &*self.0.get() }
    }
    pub(crate) fn rw<'a>(&'a self, _access: &'a mut RenderAccess) -> &'a mut T {
        // SAFETY: see `Sync`: the unique borrow of the access excludes any
        // other borrow of this cell for `'a`.
        unsafe { &mut *self.0.get() }
    }
    /// The cell and source vertex states occupy disjoint storage. The same
    /// exclusive device access excludes every other cell or vertex borrow.
    pub(crate) fn rw_with_vertices<'a>(
        &'a self,
        access: &'a mut RenderAccess,
    ) -> (&'a mut T, &'a mut super::VertexBufferStates) {
        // SAFETY: as in rw; vertices are an ordinary separate field of the
        // exclusive access, never stored in this independently owned cell.
        (unsafe { &mut *self.0.get() }, &mut access.vertices)
    }
}
