//! Ownership of native sockets and local-wireless proxy sockets.
use super::{
    error::{BsdError, BsdResult},
    ldn::proxy::ProxySocket,
    native_socket::NativeSocket,
};
use std::{
    net::{Shutdown, SocketAddr},
    sync::Arc,
};

pub enum SocketOwner {
    Native(NativeSocket),
    Ldn(Arc<ProxySocket>),
}
impl SocketOwner {
    /// Resolve native sockets only in native-only callers, after preparing their inputs.
    pub(super) fn native(&self) -> BsdResult<&NativeSocket> {
        match self {
            Self::Native(socket) => Ok(socket),
            Self::Ldn(_) => Err(BsdError::Unsupported("LDN socket is not DefaultSocket")),
        }
    }
    pub fn is_closed(&self) -> bool {
        match self {
            Self::Native(socket) => socket.is_closed(),
            Self::Ldn(socket) => socket.is_closed(),
        }
    }
    pub fn blocking(&self) -> BsdResult<bool> {
        match self {
            Self::Native(socket) => socket.blocking(),
            Self::Ldn(socket) => socket.blocking(),
        }
    }
    pub fn set_blocking(&self, value: bool) -> BsdResult<()> {
        match self {
            Self::Native(socket) => socket.set_blocking(value),
            Self::Ldn(socket) => socket.set_blocking(value),
        }
    }
    /// Protocol name used in socket logs.
    pub(super) fn protocol_name(&self) -> String {
        super::sockets::protocol_type_name(match self {
            Self::Native(socket) => socket.protocol(),
            Self::Ldn(socket) => socket.protocol(),
        })
    }
    /// True only for the first blocking-receive warning on this socket.
    pub(super) fn take_blocking_warning(&self) -> bool {
        match self {
            Self::Native(socket) => socket.take_blocking_warning(),
            Self::Ldn(socket) => socket.take_blocking_warning(),
        }
    }
    pub(super) fn bind(&self, address: SocketAddr) -> BsdResult<()> {
        log::info!(
            target: "Msg::ServiceBsd",
            "Socket binding to: {}/{}",
            self.protocol_name(),
            address.port()
        );
        let result = match self {
            Self::Native(socket) => socket.bind(address),
            Self::Ldn(socket) => socket.bind(address),
        };
        super::error::log_socket_exception("Bind", &result);
        result
    }
    pub(super) fn listen(&self, backlog: i32) -> BsdResult<()> {
        let result = match self {
            Self::Native(socket) => socket.listen(backlog),
            Self::Ldn(socket) => socket.listen(backlog),
        };
        match &result {
            Ok(()) => {
                let port = self
                    .local_endpoint()
                    .ok()
                    .flatten()
                    .map_or(0, |address| address.port());
                log::info!(
                    target: "Msg::ServiceBsd",
                    "Socket listening: {}/{port}",
                    self.protocol_name()
                );
            }
            Err(_) => super::error::log_socket_exception("Listen", &result),
        }
        result
    }
    pub(super) fn shutdown(&self, how: Shutdown) -> BsdResult<()> {
        let result = match self {
            Self::Native(socket) => socket.shutdown(how),
            Self::Ldn(socket) => socket.shutdown(how),
        };
        super::error::log_socket_exception("Shutdown", &result);
        result
    }
    pub(super) fn disconnect_fresh(&self) -> BsdResult<()> {
        log::info!(target: "ServiceBsd", "Disconnect: Socket disconnecting");
        match self {
            Self::Native(socket) => socket.disconnect_fresh(),
            Self::Ldn(socket) => socket.disconnect(),
        }
    }
    pub(super) fn is_bound(&self) -> bool {
        match self {
            Self::Native(socket) => socket.is_bound(),
            Self::Ldn(socket) => socket.is_bound(),
        }
    }
    pub(super) fn local_addr(&self) -> BsdResult<SocketAddr> {
        match self {
            Self::Native(socket) => socket
                .socket()?
                .local_addr()
                .map_err(|error| socket.io_error(error))?
                .as_socket()
                .ok_or(97.into()),
            Self::Ldn(socket) => socket.local_addr(),
        }
    }
    pub(super) fn local_endpoint(&self) -> BsdResult<Option<SocketAddr>> {
        match self {
            Self::Native(_) => self.local_addr().map(Some),
            Self::Ldn(socket) => Ok(socket.local_endpoint()),
        }
    }
    pub(super) fn remote_endpoint(&self) -> BsdResult<Option<SocketAddr>> {
        match self {
            Self::Native(socket) => socket
                .socket()?
                .peer_addr()
                .map_err(|error| socket.io_error(error))?
                .as_socket()
                .map(Some)
                .ok_or(97.into()),
            Self::Ldn(socket) => Ok(socket.remote_endpoint()),
        }
    }
    pub fn close(&self) -> BsdResult<()> {
        log::info!(target: "ServiceBsd", "Dispose: Socket closed");
        match self {
            Self::Native(socket) => {
                socket.close();
                Ok(())
            }
            Self::Ldn(socket) => socket.close(),
        }
    }
    pub(super) fn ready(&self, readable: bool) -> BsdResult<bool> {
        match self {
            Self::Native(socket) => socket.ready(readable),
            Self::Ldn(socket) => Ok(if readable {
                socket.readable()
            } else {
                socket.writable()
            }),
        }
    }
}
