#[path = "support/kernel.rs"]
mod test_kernel;
use jinnxd_kernel::{HandleTable, KernelError, Resource, ResourceLimit, RetirementContext};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Retained(Arc<AtomicUsize>);
impl Drop for Retained {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn duplicate_handles_and_transfers_retain_the_actual_object() {
    let dropped = Arc::new(AtomicUsize::new(0));
    let object = Arc::new(Retained(dropped.clone()));
    let mut source = HandleTable::new(2).unwrap();
    let mut destination = HandleTable::new(1).unwrap();
    let first = source.insert(object.clone()).unwrap();
    let second = source.insert(object.clone()).unwrap();
    assert_eq!((first, second), (0x8000, 0x10001));
    let foreign = destination.insert(source.get(first).unwrap()).unwrap();
    drop(object);
    for owner in source.drain() {
        assert!(matches!(
            owner.release(&RetirementContext::native()),
            Ok(())
        ));
    }
    assert_eq!(dropped.load(Ordering::SeqCst), 0);
    let borrowed = destination.get_typed::<Retained>(foreign).unwrap();
    assert!(matches!(
        destination
            .remove(foreign)
            .unwrap()
            .release(&RetirementContext::native()),
        Ok(())
    ));
    assert_eq!(dropped.load(Ordering::SeqCst), 0);
    drop(borrowed);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}

#[test]
fn reservation_rollback_and_wrong_types_keep_entries() {
    let mut table = HandleTable::new(1).unwrap();
    let reserved = table.reserve().unwrap();
    assert!(table.get(reserved).is_none());
    assert_eq!(table.reserve(), Err(KernelError::HandleTableFull));
    assert_eq!(table.cancel(reserved), Ok(()));
    assert_eq!(table.cancel(reserved), Err(KernelError::InvalidHandle));
    let next = table.insert(Arc::new(42u64)).unwrap();
    assert_eq!(next, 0x10000);
    assert!(table.remove(reserved).is_none());
    assert!(table.get_typed::<u32>(next).is_none());
    assert_eq!(*table.get_typed::<u64>(next).unwrap(), 42);
    for handle in [0, 0x8001, 0xc0010000, 0xffff8000, 0xffff8001] {
        assert!(table.get(handle).is_none());
        assert!(table.remove(handle).is_none());
    }
    assert!(matches!(
        table
            .remove(next)
            .unwrap()
            .release(&RetirementContext::native()),
        Ok(())
    ));
    assert!(table.remove(next).is_none());
    assert!(table.is_empty());
}

#[test]
fn generation_wraps_as_one_global_counter() {
    let mut table = HandleTable::new(1).unwrap();
    for generation in 1..=0x7fff {
        let handle = table.insert(Arc::new(generation)).unwrap();
        assert_eq!(handle, generation << 15);
        assert!(matches!(
            table
                .remove(handle)
                .unwrap()
                .release(&RetirementContext::native()),
            Ok(())
        ));
    }
    assert_eq!(table.insert(Arc::new(0u32)).unwrap(), 0x8000);
}

#[test]
fn exited_objects_release_admission_before_retained_usage() {
    let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
    limit.set_limit(Resource::Thread, 1).unwrap();
    let reservation = limit.reserve(Resource::Thread, 1).unwrap();
    assert!(matches!(
        limit.reserve(Resource::Thread, 0),
        Err(jinnxd_kernel::ProcessError::Kernel(
            KernelError::ResourceLimitExceeded
        ))
    ));
    reservation.release_available();
    reservation.release_available();
    let values = limit.values(Resource::Thread);
    assert_eq!(
        (values.current, values.available_current, values.peak),
        (1, 0, 1)
    );
    assert_eq!(
        limit.set_limit(Resource::Thread, 0),
        Err(KernelError::InvalidState)
    );
    drop(reservation);
    let replacement = limit.reserve(Resource::Thread, 1).unwrap();
    drop(replacement);
    assert_eq!(limit.values(Resource::Thread).current, 0);
    limit.set_limit(Resource::Thread, 2).unwrap();
    assert_eq!(limit.values(Resource::Thread).peak, 0);
}

#[test]
fn memory_shrink_frees_exact_charge_and_rollback_is_idempotent() {
    let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
    limit.set_limit(Resource::Memory, 0x8000).unwrap();
    let charge = limit.reserve(Resource::Memory, 0x5000).unwrap();
    charge.release_amount(0x2000).unwrap();
    assert_eq!(charge.amount(), 0x3000);
    assert_eq!(limit.values(Resource::Memory).current, 0x3000);
    assert_eq!(charge.release_amount(0x4000), Err(KernelError::InvalidSize));
    charge.release_available();
    charge.release_amount(0x1000).unwrap();
    assert_eq!(limit.values(Resource::Memory).available_current, 0);
    charge.release();
    charge.release();
    drop(charge);
    assert_eq!(limit.values(Resource::Memory).current, 0);
    assert_eq!(limit.values(Resource::Memory).peak, 0x5000);
}
