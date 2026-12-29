use super::{ServiceFault, ServiceObject, hipc, sf};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, Weak};

pub(super) struct DomainEntries {
    pub(super) free: VecDeque<u32>,
    pub(super) objects: BTreeMap<u32, (u64, SessionObject)>,
    registration_order: Vec<u32>,
    retired: BTreeSet<u32>,
    pub(super) domains: usize,
    pub(super) next_domain: u64,
    pub(super) hle: bool,
    pub(super) reserved: BTreeSet<u32>,
}
/// Horizon servers share an entry pool, so IDs and exhaustion cross sessions.
#[derive(Clone)]
pub struct DomainPool {
    entries: Arc<Mutex<DomainEntries>>,
    max_domains: usize,
}
impl DomainPool {
    pub fn new(entries: u32, max_domains: usize) -> Self {
        Self {
            entries: Arc::new(Mutex::new(DomainEntries {
                free: (1..=entries).collect(),
                objects: BTreeMap::new(),
                registration_order: Vec::new(),
                retired: BTreeSet::new(),
                domains: 0,
                next_domain: 1,
                hle: false,
                reserved: BTreeSet::new(),
            })),
            max_domains,
        }
    }
    pub(super) fn hle() -> Self {
        Self {
            entries: Arc::new(Mutex::new(DomainEntries {
                free: VecDeque::new(),
                objects: BTreeMap::new(),
                registration_order: Vec::new(),
                retired: BTreeSet::new(),
                domains: 0,
                next_domain: 1,
                hle: true,
                reserved: BTreeSet::new(),
            })),
            max_domains: usize::MAX,
        }
    }
    pub(super) fn allocate(&self, interface: &'static str) -> Result<Arc<Domain>, u32> {
        let mut entries = self.entries.lock().unwrap();
        if entries.domains == self.max_domains {
            return Err(hipc::OUT_OF_DOMAINS);
        }
        let owner = entries.next_domain;
        entries.next_domain += 1;
        entries.domains += 1;
        Ok(Arc::new(Domain {
            interface,
            pool: Arc::downgrade(&self.entries),
            owner,
            closed: Mutex::new(false),
            root_id: Mutex::new(0),
            hle_root: Mutex::new(None),
            _hle_pool: entries.hle.then(|| self.clone()),
        }))
    }
}
pub(super) struct Domain {
    // Control calls use the original interface after root retirement.
    interface: &'static str,
    pub(super) pool: Weak<Mutex<DomainEntries>>,
    pub(super) owner: u64,
    pub(super) closed: Mutex<bool>,
    pub(super) root_id: Mutex<u32>,
    pub(super) hle_root: Mutex<Option<ServiceObject>>,
    // HLE clones can precede conversion and share the root's object slot.
    // Their original pool field must not determine the new table's lifetime.
    _hle_pool: Option<DomainPool>,
}
impl Domain {
    pub(super) fn reserve(&self, count: usize) -> Result<Vec<u32>, u32> {
        let shared = self.pool.upgrade().unwrap();
        let mut entries = shared.lock().unwrap();
        let mut ids = Vec::with_capacity(count);
        if entries.hle {
            for _ in 0..count {
                let id = (1..i32::MAX as u32)
                    .find(|id| !entries.objects.contains_key(id) && !entries.reserved.contains(id))
                    .ok_or(sf::OUT_OF_DOMAIN_ENTRIES)?;
                entries.reserved.insert(id);
                ids.push(id);
            }
            return Ok(ids);
        }
        // Partial exhaustion leaves earlier reservations allocated.
        for _ in 0..count {
            ids.push(entries.free.pop_front().ok_or(sf::OUT_OF_DOMAIN_ENTRIES)?);
        }
        Ok(ids)
    }
    pub(super) fn unreserve(&self, ids: &[u32]) {
        let shared = self.pool.upgrade().unwrap();
        let mut entries = shared.lock().unwrap();
        for id in ids {
            if entries.hle {
                entries.reserved.remove(id);
            } else {
                entries.free.push_front(*id);
            }
        }
    }
    pub(super) fn register(&self, id: u32, object: SessionObject) {
        let shared = self.pool.upgrade().unwrap();
        let mut entries = shared.lock().unwrap();
        entries.reserved.remove(&id);
        entries.retired.remove(&id);
        entries.objects.insert(id, (self.owner, object));
        entries.registration_order.push(id);
    }
    pub(super) fn get(&self, id: u32) -> Option<SessionObject> {
        let shared = self.pool.upgrade().unwrap();
        let entries = shared.lock().unwrap();
        entries
            .objects
            .get(&id)
            .filter(|(owner, _)| *owner == self.owner && !entries.retired.contains(&id))
            .map(|(_, object)| object.clone())
    }
    pub(super) fn remove(&self, id: u32) -> Result<(), ServiceFault> {
        let shared = self.pool.upgrade().unwrap();
        let (object, hle) = {
            let mut entries = shared.lock().unwrap();
            if entries
                .objects
                .get(&id)
                .is_none_or(|(owner, _)| *owner != self.owner)
                || entries.retired.contains(&id)
            {
                return Ok(());
            }
            let hle = entries.hle;
            let object = if hle {
                let (_, object) = entries.objects.remove(&id).unwrap();
                entries.registration_order.retain(|entry| *entry != id);
                object
            } else {
                // Unregister retires the owner before disposal, retaining the
                // object and list entry when disposal faults.
                entries.retired.insert(id);
                entries.objects.get(&id).unwrap().1.clone()
            };
            (object, hle)
        };
        object.close()?;
        if !hle {
            let mut entries = shared.lock().unwrap();
            entries.objects.remove(&id);
            entries.registration_order.retain(|entry| *entry != id);
            entries.retired.remove(&id);
            entries.free.push_front(id);
        }
        Ok(())
    }
    pub(super) fn clear_hle_objects(&self) {
        let shared = self.pool.upgrade().unwrap();
        let mut entries = shared.lock().unwrap();
        let ids: BTreeSet<_> = entries
            .objects
            .iter()
            .filter_map(|(id, (owner, _))| (*owner == self.owner).then_some(*id))
            .collect();
        entries.objects.retain(|id, _| !ids.contains(id));
        entries.registration_order.retain(|id| !ids.contains(id));
    }
    /// Returns this domain's IDs to the pool and drops its objects, in registration order.
    fn release_entries(&self) {
        let Some(shared) = self.pool.upgrade() else {
            return;
        };
        let mut released = Vec::new();
        let mut entries = shared.lock().unwrap();
        let DomainEntries {
            free,
            objects,
            registration_order,
            retired,
            hle,
            ..
        } = &mut *entries;
        registration_order.retain(|id| {
            if objects
                .get(id)
                .is_none_or(|(owner, _)| *owner != self.owner)
            {
                return true;
            }
            released.extend(objects.remove(id));
            retired.remove(id);
            if !*hle {
                free.push_front(*id);
            }
            false
        });
        // Dropping a nested domain locks the pool.
        drop(entries);
        drop(released);
    }
    pub(super) fn close(&self) -> Result<(), ServiceFault> {
        let Some(shared) = self.pool.upgrade() else {
            return Ok(());
        };
        let objects: Vec<_> = {
            let entries = shared.lock().unwrap();
            // Dispose also visits objects whose owners were retired by a failed
            // unregister. Registered entries stay for the sessions that share
            // this domain, until the last one drops it.
            entries
                .registration_order
                .iter()
                .filter_map(|id| entries.objects.get(id))
                .filter(|(owner, _)| *owner == self.owner)
                .map(|(_, object)| object.clone())
                .collect()
        };
        for object in objects {
            object.close()?;
        }
        let mut closed = self.closed.lock().unwrap();
        if !*closed {
            shared.lock().unwrap().domains -= 1;
            *closed = true;
        }
        Ok(())
    }
}
impl Drop for Domain {
    fn drop(&mut self) {
        if self.hle_root.lock().unwrap().is_none() && !*self.closed.lock().unwrap() {
            // Drop cannot return a disposal fault; explicit paths propagate it.
            if let Err(fault) = self.close() {
                log::error!(target: "KernelIpc", "Domain object disposal failed: {fault:?}");
            }
        }
        self.release_entries();
    }
}

#[derive(Clone)]
pub(super) enum SessionObject {
    Object(ServiceObject),
    Domain(Arc<Domain>),
}
impl SessionObject {
    pub(super) fn diagnostic_name(&self) -> &'static str {
        match self {
            Self::Object(object) => object.diagnostic_name(),
            Self::Domain(domain) => domain.interface,
        }
    }
    pub(super) fn close(&self) -> Result<(), ServiceFault> {
        match self {
            Self::Object(object) => object.close(),
            Self::Domain(domain) => domain.close(),
        }
    }
    pub(super) fn service(&self) -> Option<ServiceObject> {
        match self {
            Self::Object(object) => Some(object.clone()),
            Self::Domain(_) => None,
        }
    }
}
