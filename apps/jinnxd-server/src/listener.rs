use axum::{
    Router,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header, uri::Authority},
    middleware::{self, Next},
    response::Response,
};
use std::{
    io,
    net::{IpAddr, SocketAddr},
};

pub(super) const HTTP_PORT: u16 = 80;
pub(super) const HTTPS_PORT: u16 = 443;

#[derive(Clone, Copy)]
struct LoopbackHost {
    listening_port: u16,
    default_port: u16,
}

pub(super) fn restrict_loopback_hosts(
    router: Router,
    address: SocketAddr,
    default_port: u16,
) -> Router {
    if address.ip().is_loopback() {
        router.layer(middleware::from_fn_with_state(
            LoopbackHost {
                listening_port: address.port(),
                default_port,
            },
            require_loopback_host,
        ))
    } else {
        router
    }
}

impl LoopbackHost {
    fn accepts(self, headers: &HeaderMap) -> bool {
        let mut hosts = headers.get_all(header::HOST).iter();
        let Some(authority) = hosts
            .next()
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.contains('@'))
            .and_then(|value| value.parse::<Authority>().ok())
        else {
            return false;
        };
        let host = authority.host();
        let port = if authority.as_str() == host {
            Some(self.default_port)
        } else {
            authority.port_u16()
        };
        if hosts.next().is_some() || port != Some(self.listening_port) {
            return false;
        }
        host.eq_ignore_ascii_case("localhost")
            || host
                .trim_matches(['[', ']'])
                .parse::<IpAddr>()
                .is_ok_and(|address| address.is_loopback())
    }
}

async fn require_loopback_host(
    State(host): State<LoopbackHost>,
    request: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    if !host.accepts(request.headers()) {
        return Err(StatusCode::BAD_REQUEST);
    }
    Ok(next.run(request).await)
}

pub(super) async fn shutdown_signal() {
    if let Err(error) = wait_for_shutdown().await {
        log::error!(target: "Server", "Couldn't listen for shutdown signals: {error}");
    }
}

async fn wait_for_shutdown() -> io::Result<()> {
    #[cfg(unix)]
    {
        use futures_util::future::{Either, select};
        use std::pin::pin;
        use tokio::signal::unix::{SignalKind, signal};

        let mut terminate = signal(SignalKind::terminate())?;
        match select(pin!(tokio::signal::ctrl_c()), pin!(terminate.recv())).await {
            Either::Left((result, _)) => result,
            Either::Right(_) => Ok(()),
        }
    }
    #[cfg(not(unix))]
    tokio::signal::ctrl_c().await
}
