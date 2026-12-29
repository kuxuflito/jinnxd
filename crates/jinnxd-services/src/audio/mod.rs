//! Audio output, silence input, virtual devices, recorder and hwopus interfaces.
pub mod direct;

mod contracts;
pub mod device_service;
pub(crate) mod devmgr;
mod event;
mod hwacod;
pub mod manager;
pub mod opus;
pub mod recorder;
pub mod renderer;
pub mod snoop;
pub(crate) mod stream;
pub(crate) mod sysmix;
pub(crate) mod user_client;
mod wire;
