use super::InterfaceCache;
use jinnxd_ipc::ServiceFault;
use std::sync::{Arc, Mutex};
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "linux")]
use linux as native;
#[cfg(target_os = "windows")]
use windows as native;

#[derive(Default)]
pub(super) struct AddressMonitor {
    inner: Arc<Mutex<Subscribers>>,
}
#[derive(Default)]
struct Subscribers {
    generation: u64,
    caches: Vec<Arc<Mutex<InterfaceCache>>>,
    listener: Option<native::Listener>,
}
impl AddressMonitor {
    pub(super) fn subscribe(&self, cache: Arc<Mutex<InterfaceCache>>) -> Result<(), ServiceFault> {
        let mut inner = self.inner.lock().unwrap();
        if inner.listener.is_none() {
            inner.generation = inner.generation.wrapping_add(1);
            let generation = inner.generation;
            inner.listener = Some(native::Listener::create(
                Arc::downgrade(&self.inner),
                generation,
            )?);
        }
        inner.caches.push(cache);
        // Windows adds the subscriber before arming its existing native sockets.
        inner.listener.as_ref().unwrap().activate()?;
        Ok(())
    }
    pub(super) fn unsubscribe(&self, cache: &Arc<Mutex<InterfaceCache>>) {
        let listener = {
            let mut inner = self.inner.lock().unwrap();
            if let Some(index) = inner
                .caches
                .iter()
                .position(|entry| Arc::ptr_eq(entry, cache))
            {
                inner.caches.remove(index);
            }
            if inner.caches.is_empty() {
                if native::STOP_WHEN_EMPTY {
                    inner.listener.take()
                } else {
                    if let Some(listener) = &inner.listener {
                        listener.deactivate();
                    }
                    None
                }
            } else {
                None
            }
        };
        // Join outside the subscription lock, including any in-flight callback.
        drop(listener);
    }
}

impl Drop for AddressMonitor {
    fn drop(&mut self) {
        let listener = self.inner.lock().unwrap().listener.take();
        // Keep the owner's Arc alive until any upgraded callback has exited.
        drop(listener);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{NifmState, Service};
    use super::*;
    use std::sync::{
        RwLock,
        atomic::{AtomicBool, Ordering},
    };
    #[test]
    fn nifm_close_unsubscribes_before_bad_index_and_disposes_once() {
        let disable = Arc::new(AtomicBool::new(false));
        let state = Arc::new(NifmState::new(
            Arc::new(AtomicBool::new(false)),
            Arc::new(RwLock::new("0".into())),
            disable.clone(),
        ));
        let first = state.general().unwrap();
        disable.store(true, Ordering::SeqCst);
        let second = state.general().unwrap();
        assert_eq!(state.addresses.inner.lock().unwrap().caches.len(), 2);
        assert!(state.clients.lock().unwrap().accepted(first.id).unwrap());
        assert!(!state.clients.lock().unwrap().accepted(second.id).unwrap());
        first.close().unwrap();
        disable.store(false, Ordering::SeqCst);
        let third = state.general().unwrap();
        assert_eq!(third.id, second.id);
        assert!(!state.clients.lock().unwrap().accepted(third.id).unwrap());
        second.close().unwrap();
        assert_eq!(state.addresses.inner.lock().unwrap().caches.len(), 1);
        assert!(matches!(third.close(), Err(ServiceFault::Native(_))));
        let subscriptions = state.addresses.inner.lock().unwrap();
        assert!(subscriptions.caches.is_empty());
        if native::STOP_WHEN_EMPTY {
            assert!(subscriptions.listener.is_none());
        }
        drop(subscriptions);
        assert_eq!(state.clients.lock().unwrap().count(), 1);
        third.close().unwrap();
        assert_eq!(state.clients.lock().unwrap().count(), 1);
        let next = state.general().unwrap();
        assert!(!state.clients.lock().unwrap().accepted(next.id).unwrap());
        next.close().unwrap();
    }
}
