//! Authentication of an externally hosted Ryu proxy connection.
use super::{
    HostFaultSlot,
    proxy::{ActiveProxy, Proxy},
    ryu_protocol::{encode, fixed},
    ryu_stream::{LinkKind, TcpLink},
};
use jinnxd_ipc::ServiceFault;
use std::{
    net::SocketAddr,
    sync::{Arc, Condvar, Mutex, Weak},
    time::Duration,
};

pub(super) struct ExternalClient {
    link: Arc<TcpLink>,
    /// The session's LDN and BSD runtimes own the active proxy, and a registered
    /// proxy's send path owns this client. A strong reference here would form a
    /// cycle that keeps the proxy and this connection alive after the session.
    active: Weak<ActiveProxy>,
    state: Mutex<State>,
    changed: Condvar,
}

#[cfg(test)]
#[path = "ryu_external_tests.rs"]
mod tests;
#[derive(Default)]
struct State {
    connected: bool,
    ready: bool,
    config: [u8; 8],
    proxy: Weak<Proxy>,
}
impl ExternalClient {
    pub(super) fn new(
        target: SocketAddr,
        active: Weak<ActiveProxy>,
        faults: Arc<HostFaultSlot>,
    ) -> Arc<Self> {
        let client = Arc::new_cyclic(|weak: &Weak<Self>| {
            let packets = weak.clone();
            let connected = weak.clone();
            let disconnected = weak.clone();
            let link = TcpLink::new(
                target,
                LinkKind::Proxy,
                Arc::new(move |kind, bytes| {
                    if let Some(client) = packets.upgrade() {
                        client.packet(kind, bytes)
                    } else {
                        Ok(())
                    }
                }),
                Arc::new(move || {
                    if let Some(client) = connected.upgrade() {
                        client.state.lock().unwrap().connected = true;
                        client.changed.notify_all();
                    }
                }),
                Arc::new(move || {
                    if let Some(client) = disconnected.upgrade() {
                        if let Some(active) = client.active.upgrade() {
                            active.unregister();
                        }
                        client.state.lock().unwrap().connected = false;
                    }
                }),
                Arc::new(|| {}),
                faults,
            );
            Self {
                link,
                active,
                state: Mutex::default(),
                changed: Condvar::new(),
            }
        });
        client.link.connect();
        client
    }
    fn packet(self: &Arc<Self>, kind: u8, bytes: &[u8]) -> Result<(), ServiceFault> {
        if kind == 17 {
            let config = fixed::<8>(bytes)?;
            let owner = self.clone();
            let send = Arc::new(move |bytes| owner.link.send(bytes));
            let proxy = Proxy::new(
                u32::from_le_bytes(config[..4].try_into().unwrap()),
                u32::from_le_bytes(config[4..].try_into().unwrap()),
                send,
            );
            if let Some(active) = self.active.upgrade() {
                active.register(proxy.clone());
            }
            let mut state = self.state.lock().unwrap();
            state.config = config;
            state.proxy = Arc::downgrade(&proxy);
            state.ready = true;
            self.changed.notify_all();
        } else if matches!(kind, 18..=21) {
            let proxy = self.state.lock().unwrap().proxy.upgrade();
            if let Some(proxy) = proxy {
                proxy.handle(kind, bytes)?;
            }
        }
        Ok(())
    }
    pub(super) fn authenticate(&self, config: &[u8; 38]) -> bool {
        let state = self.state.lock().unwrap();
        let (state, _) = self
            .changed
            .wait_timeout_while(state, Duration::from_secs(4), |state| !state.connected)
            .unwrap();
        if !state.connected {
            return false;
        }
        drop(state);
        let _ = self.link.send(encode(4, config));
        true
    }
    pub(super) fn ready(&self) -> bool {
        let state = self.state.lock().unwrap();
        let (state, _) = self
            .changed
            .wait_timeout_while(state, Duration::from_secs(4), |state| !state.ready)
            .unwrap();
        state.ready
    }
    pub(super) fn config(&self) -> [u8; 8] {
        self.state.lock().unwrap().config
    }
    pub(super) fn dispose(&self) {
        self.link.dispose();
    }
}
