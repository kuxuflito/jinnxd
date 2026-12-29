//! Exclusive precise-resource notification capability for one memory tracker.
use super::{
    AccessEvent, MemoryTracker, MultiRegionQuery, PreciseCall, PreciseRegionSignal, RegionFlags,
    RegionHandle, RegionQuery, RegionTarget, adaptive::Shadow, region,
};
use crate::GuestMemoryError;
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, Mutex, Weak, atomic::Ordering},
};

struct Registration {
    region: Weak<region::RegionState>,
    action: Weak<dyn Fn(u64, u64, bool) -> bool + Send + Sync>,
}
#[derive(Default)]
struct Registry {
    next: u64,
    entries: HashMap<u64, Registration>,
}
/// Stored beside a region's precise callback, never cloned by signal dispatch.
pub(super) struct RegistrationGuard {
    registry: Arc<Mutex<Registry>>,
    id: u64,
}
impl Drop for RegistrationGuard {
    fn drop(&mut self) {
        let retired = self.registry.lock().unwrap().entries.remove(&self.id);
        drop(retired);
    }
}

/// Precise notifications run only through this nonclone owner. Ordinary tracker
/// views cannot select precise callbacks. Ownership may move with a closed
/// executor graph; the capability does not depend on an OS thread identity.
pub struct ResourceTrackingOwner {
    tracker: MemoryTracker,
    registrations: Arc<Mutex<Registry>>,
    /// Storage for the precise actions of one event, kept between events.
    precise_calls: RefCell<Vec<PreciseCall>>,
    _owner: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl MemoryTracker {
    pub fn claim_resource_tracking(&self) -> Result<ResourceTrackingOwner, GuestMemoryError> {
        self.0
            .resource_owner
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| GuestMemoryError::ResourceTrackingInUse)?;
        Ok(ResourceTrackingOwner {
            tracker: self.clone(),
            registrations: Arc::default(),
            precise_calls: RefCell::default(),
            _owner: std::marker::PhantomData,
        })
    }
}
impl ResourceTrackingOwner {
    /// Signals a write the resource owner makes; its precise actions run
    /// without the tracking monitor, since they take owner locks.
    pub fn virtual_memory_event(
        &self,
        event: AccessEvent,
        target: RegionTarget,
        exempt_id: Option<i32>,
    ) -> Result<bool, GuestMemoryError> {
        if self.tracker.0.offset(event.address, event.size).is_err() {
            return Ok(true);
        }
        let mut calls = self.precise_calls.take();
        let result = self
            .tracker
            .precise_event(event, target, exempt_id, &mut calls);
        calls.clear();
        self.precise_calls.replace(calls);
        result
    }
    /// Prepare query storage and the complete registration batch before tracking
    /// inheritance. The returned registration accepts only its callback.
    pub fn prepare_precise_tracking(
        &mut self,
        address: u64,
        size: u64,
        inherited: Vec<RegionHandle>,
        granularity: Option<u64>,
        id: i32,
        flags: RegionFlags,
    ) -> Result<(PreciseQuery, PreciseRegistration<'_>), GuestMemoryError> {
        for handle in &inherited {
            if !Arc::ptr_eq(&self.tracker.0, &handle.tracker.0) {
                return Err(GuestMemoryError::UnsupportedAccess);
            }
        }
        let memory = self.tracker.memory()?;
        let count = match granularity {
            Some(granularity) => self.tracker.granular_handle_count(size, granularity)?,
            None => 1,
        };
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(GuestMemoryError::Allocation)?;
        let first = {
            let mut registry = self.registrations.lock().unwrap();
            let first = registry.next;
            let next = first
                .checked_add(u64::try_from(count).map_err(|_| GuestMemoryError::OutOfRange)?)
                .ok_or(GuestMemoryError::ResourceRegistrationExhausted)?;
            registry
                .entries
                .try_reserve(count)
                .map_err(GuestMemoryError::Allocation)?;
            registry.next = next;
            first
        };
        let query = if let Some(granularity) = granularity {
            let handle = Arc::new(self.tracker.begin_granular_tracking(
                address,
                size,
                inherited,
                granularity,
                id,
                flags,
            )?);
            for handle in handle.handles() {
                entries.push(PreparedRegion {
                    handle: handle.clone(),
                    precise: None,
                });
            }
            PreciseQuery::Granular(MultiRegionQuery::with_memory(handle, memory))
        } else {
            let handle = self.tracker.begin_tracking(address, size, id, flags)?;
            if !inherited.is_empty() {
                handle.reprotect(false)?;
                for old in inherited {
                    if old.dirty() {
                        handle.reprotect(true)?;
                    }
                    old.dispose()?;
                }
            }
            entries.push(PreparedRegion {
                handle: handle.clone(),
                precise: None,
            });
            PreciseQuery::Single(RegionQuery {
                handle,
                memory,
                shadow: Shadow::new(),
            })
        };
        Ok((
            query,
            PreciseRegistration {
                registry: self.registrations.clone(),
                first,
                entries,
                _owner: std::marker::PhantomData,
            },
        ))
    }
}

/// Query state constructed with the precise writer's exact tracker and memory.
pub enum PreciseQuery {
    Single(RegionQuery),
    Granular(MultiRegionQuery),
}
struct PreparedRegion {
    handle: RegionHandle,
    precise: Option<region::PreciseAction>,
}
/// Unpublished callback handoff. All capacity and IDs are reserved; dropping
/// it publishes no callback. Its owner borrow excludes token retirement.
pub struct PreciseRegistration<'a> {
    registry: Arc<Mutex<Registry>>,
    first: u64,
    entries: Vec<PreparedRegion>,
    _owner: std::marker::PhantomData<&'a mut ResourceTrackingOwner>,
}
impl PreciseRegistration<'_> {
    pub fn commit(mut self, action: PreciseRegionSignal) {
        {
            let mut registry = self.registry.lock().unwrap();
            for (index, entry) in self.entries.iter_mut().enumerate() {
                // Preparation checks the entire ID range and reserves every slot.
                let id = self.first + index as u64;
                registry.entries.insert(
                    id,
                    Registration {
                        region: Arc::downgrade(&entry.handle.inner),
                        action: Arc::downgrade(&action),
                    },
                );
                entry.precise = Some(region::PreciseAction {
                    signal: action.clone(),
                    _registration: Some(RegistrationGuard {
                        registry: self.registry.clone(),
                        id,
                    }),
                });
            }
        }
        for entry in &mut self.entries {
            let mut slot = entry.handle.inner.precise.lock().unwrap();
            std::mem::swap(&mut *slot, &mut entry.precise);
        }
        // Retired callbacks and guards drop after every slot has been published,
        // with neither the registry nor a region slot locked.
    }
}

impl Drop for ResourceTrackingOwner {
    fn drop(&mut self) {
        let registrations = {
            let mut registry = self.registrations.lock().unwrap();
            std::mem::take(&mut registry.entries)
        };
        for registration in registrations.into_values() {
            if let (Some(region), Some(expected)) =
                (registration.region.upgrade(), registration.action.upgrade())
            {
                let retired = {
                    let mut slot = region.precise.lock().unwrap();
                    if slot
                        .as_ref()
                        .is_some_and(|action| Arc::ptr_eq(&action.signal, &expected))
                    {
                        slot.take()
                    } else {
                        None
                    }
                };
                drop(retired);
            }
        }
        self.tracker
            .0
            .resource_owner
            .store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AccessKind, PAGE_SIZE, UntrackedMemory};
    use std::sync::atomic::AtomicUsize;

    struct Memory;
    impl UntrackedMemory for Memory {
        fn read_untracked(&self, _: u64, _: &mut [u8]) -> Result<(), GuestMemoryError> {
            unreachable!()
        }
        fn matches_untracked(&self, _: u64, _: &[u8]) -> Result<bool, GuestMemoryError> {
            unreachable!()
        }
    }

    #[test]
    fn precise_retirement_and_region_churn_detach_registrations() {
        let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
        tracker.notify_map(0, PAGE_SIZE).unwrap();
        let memory: Arc<dyn UntrackedMemory> = Arc::new(Memory);
        tracker.bind_memory(Arc::downgrade(&memory)).unwrap();
        let mut owner = tracker.claim_resource_tracking().unwrap();
        assert!(matches!(
            tracker.claim_resource_tracking(),
            Err(GuestMemoryError::ResourceTrackingInUse)
        ));
        for _ in 0..64 {
            let (query, registration) = owner
                .prepare_precise_tracking(0, PAGE_SIZE, Vec::new(), None, 0, RegionFlags::NONE)
                .unwrap();
            registration.commit(Arc::new(|_, _, _| true));
            let PreciseQuery::Single(query) = query else {
                unreachable!()
            };
            query.handle().dispose().unwrap();
            assert!(owner.registrations.lock().unwrap().entries.is_empty());
        }
        let (query, registration) = owner
            .prepare_precise_tracking(0, PAGE_SIZE, Vec::new(), None, 0, RegionFlags::NONE)
            .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let expected = {
            let calls = calls.clone();
            let action: PreciseRegionSignal = Arc::new(move |_, _, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                true
            });
            let weak = Arc::downgrade(&action);
            registration.commit(action);
            weak
        };
        let (other, registration) = owner
            .prepare_precise_tracking(0, PAGE_SIZE, Vec::new(), None, 1, RegionFlags::NONE)
            .unwrap();
        registration.commit(Arc::new(|_, _, _| true));
        let ordinary = calls.clone();
        let PreciseQuery::Single(other_query) = &other else {
            unreachable!()
        };
        other_query
            .handle()
            .register_precise_action(Some(Arc::new(move |_, _, _| {
                ordinary.fetch_add(10, Ordering::Relaxed);
                true
            })));
        assert_eq!(owner.registrations.lock().unwrap().entries.len(), 1);
        let event = AccessEvent {
            address: 1,
            size: 1,
            access: AccessKind::Write,
        };
        owner
            .virtual_memory_event(event, RegionTarget::Managed, None)
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 11);
        drop(owner);
        assert!(expected.upgrade().is_none());
        let owner = tracker.claim_resource_tracking().unwrap();
        owner
            .virtual_memory_event(event, RegionTarget::Managed, None)
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 21);
        drop((query, other));
    }

    #[test]
    fn query_preparation_failure_preserves_inherited_tracking() {
        let tracker = MemoryTracker::new(0, 2 * PAGE_SIZE).unwrap();
        tracker.notify_map(0, 2 * PAGE_SIZE).unwrap();
        let inherited = tracker
            .begin_granular_tracking(
                0,
                2 * PAGE_SIZE,
                Vec::new(),
                PAGE_SIZE,
                0,
                RegionFlags::NONE,
            )
            .unwrap();
        inherited.query_modified(|_, _| {}).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        inherited
            .register_precise_action(
                0,
                2 * PAGE_SIZE,
                Some(Arc::new({
                    let calls = calls.clone();
                    move |_, _, _| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        true
                    }
                })),
            )
            .unwrap();
        let mut owner = tracker.claim_resource_tracking().unwrap();
        assert!(matches!(
            owner.prepare_precise_tracking(
                0,
                2 * PAGE_SIZE,
                inherited.handles().to_vec(),
                Some(PAGE_SIZE),
                0,
                RegionFlags::NONE,
            ),
            Err(GuestMemoryError::UnsupportedAccess)
        ));
        owner
            .virtual_memory_event(
                AccessEvent {
                    address: 1,
                    size: 1,
                    access: AccessKind::Write,
                },
                RegionTarget::Managed,
                None,
            )
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        tracker.signal_memory_tracking(PAGE_SIZE, 1, true).unwrap();
        let mut ranges = Vec::new();
        inherited
            .query_modified(|address, size| ranges.push(crate::MemoryRange { address, size }))
            .unwrap();
        assert_eq!(
            ranges,
            [crate::MemoryRange {
                address: PAGE_SIZE,
                size: PAGE_SIZE
            }]
        );
    }
}
