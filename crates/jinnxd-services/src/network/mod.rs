//! Process-owned BSD socket descriptors and network service state.
pub mod bsd_service;
pub mod dns;
pub mod event;
pub mod http;
pub mod lan;
pub mod ldn;
pub mod lp2p;
pub mod nsd;
pub mod sockets;

mod descriptor_wait;
pub mod error;
mod mmsg;
mod native_select;
mod native_socket;
mod socket_owner;

mod socket_options;

pub mod resolver_service;

mod ssl_transport;

pub mod ssl_connection;

pub mod ssl_context;

pub mod bcat;
pub mod ntc;
pub mod ssl_service;
pub mod wlan;

pub mod nim;
pub mod registrations;

pub(crate) mod interfaces;
pub use interfaces::{NetworkAdapter, adapters};

pub mod nifm;
