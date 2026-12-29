//! Linux guest-memory base at the outer execution boundary.
use super::NativeMemoryView;
use std::{io, marker::PhantomData, rc::Rc};

/// Restores the calling thread's GS base on every exit, including unwinding.
/// The scope cannot move to another thread and retains the mapping owner.
pub struct GuestMemoryScope {
    #[cfg(target_os = "linux")]
    previous: Option<usize>,
    _view: Option<NativeMemoryView>,
    _thread: PhantomData<Rc<()>>,
}
impl GuestMemoryScope {
    pub fn enter(view: Option<NativeMemoryView>) -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        let previous = if let Some(view) = &view {
            let mut previous = 0usize;
            arch_prctl(0x1004, &mut previous as *mut usize as usize)?;
            arch_prctl(0x1001, view.base())?;
            Some(previous)
        } else {
            None
        };
        Ok(Self {
            #[cfg(target_os = "linux")]
            previous,
            _view: view,
            _thread: PhantomData,
        })
    }
}
impl Drop for GuestMemoryScope {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(previous) = self.previous {
            // Continuing with another owner's segment base would make all later
            // generated accesses unsafe. Restore failure is unrecoverable.
            if arch_prctl(0x1001, previous).is_err() {
                std::process::abort();
            }
        }
    }
}
#[cfg(target_os = "linux")]
fn arch_prctl(operation: usize, value: usize) -> io::Result<()> {
    let result = unsafe { libc::syscall(libc::SYS_arch_prctl, operation, value) };
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::{FaultMapping, GuestAddressSpace, GuestBacking, MemoryTracker, PAGE_SIZE};
    use std::sync::Arc;
    fn view() -> NativeMemoryView {
        let mut space =
            GuestAddressSpace::with_base_view(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 12)
                .unwrap();
        let mirror = space.ensure_mirror().unwrap();
        let space = Arc::new(space);
        let base = space.base_view().unwrap();
        let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
        let mapping = Arc::new(
            // SAFETY: both guarded views are retained by this exact owner.
            unsafe { FaultMapping::new_guarded_with_mirror(tracker, base, mirror, space.clone()) }
                .unwrap(),
        );
        mapping.native_view().unwrap()
    }
    fn base() -> usize {
        let mut value = 0;
        arch_prctl(0x1004, &mut value as *mut usize as usize).unwrap();
        value
    }
    #[test]
    fn nested_execution_and_unwind_restore_the_previous_gs_base() {
        let original = base();
        let first = view();
        let second = view();
        let scope = GuestMemoryScope::enter(Some(first.clone())).unwrap();
        assert_eq!(base(), first.base());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _scope = GuestMemoryScope::enter(Some(second.clone())).unwrap();
            assert_eq!(base(), second.base());
            panic!("unwind guest scope");
        }));
        assert!(result.is_err());
        assert_eq!(base(), first.base());
        drop(scope);
        assert_eq!(base(), original);
    }
}
