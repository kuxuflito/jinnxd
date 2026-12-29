//! Real loopback authentication used by BSD's proxy consumer tests, and a
//! deadline-bounded read for the transport progress tests.
use super::{proxy::ActiveProxy, ryu_external::ExternalClient};
use std::{
    io::{self, Read},
    net::{SocketAddr, TcpStream},
    sync::Arc,
    time::Instant,
};

/// Fills `bytes`, giving up at `deadline` rather than after a per-read timeout.
pub(crate) fn read_by(
    socket: &mut TcpStream,
    bytes: &mut [u8],
    deadline: Instant,
) -> io::Result<()> {
    let mut filled = 0;
    while filled < bytes.len() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        socket.set_read_timeout(Some(remaining))?;
        match socket.read(&mut bytes[filled..])? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            count => filled += count,
        }
    }
    Ok(())
}

pub(crate) struct ProxyPeer(Arc<ExternalClient>);
impl Drop for ProxyPeer {
    fn drop(&mut self) {
        self.0.dispose();
    }
}

pub(crate) fn authenticate(
    address: SocketAddr,
    config: &[u8; 38],
) -> (ProxyPeer, Arc<ActiveProxy>) {
    assert!(address.ip().is_loopback());
    let active = Arc::new(ActiveProxy::default());
    let client = ExternalClient::new(address, Arc::downgrade(&active), Arc::default());
    assert!(
        client.authenticate(config),
        "loopback proxy did not connect"
    );
    assert!(
        client.ready(),
        "loopback proxy did not publish configuration"
    );
    (ProxyPeer(client), active)
}
