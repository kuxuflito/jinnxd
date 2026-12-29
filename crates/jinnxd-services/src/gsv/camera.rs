//! The camera context session (gsv command 602), the server of `nn::camera`.
//!
//! jinnxd has no cameras. GameChat creates the context and polls it every
//! frame. Initializing gives camera id 0; the device connection event never
//! signals, as no camera ever connects; finalizing succeeds. Command 29
//! succeeds and changes nothing, although a success reports a camera as
//! connected: an exception to answering incompletely known commands as
//! unsupported, since Mario Kart World sends it every frame. Opening a camera
//! fails, as with none connected. Other commands are unsupported. The session
//! takes these commands over TIPC (Mario Kart World) and CMIF (Star Fox).
use crate::application::wire;
use crate::guest_event::GuestEvent;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::SchedulerWake;

/// The request `nn::camera::Initialize` sends.
const INITIALIZE: u32 = 3;
/// The request `nn::camera::Finalize` sends.
const FINALIZE: u32 = 4;
/// The request `nn::camera::GetDeviceConnectionChangedEvent` sends.
const CONNECTION_EVENT: u32 = 21;
/// The request `nn::camera::OpenCamera` sends first.
const OPEN_CAMERA: u32 = 25;
/// The request `nn::camera::QueryDeviceConnection` sends.
const QUERY_CONNECTION: u32 = 29;
/// The camera id `INITIALIZE` returns. The later requests pass it back.
const CAMERA_ID: u64 = 0;
/// `OPEN_CAMERA`'s result, 2452-0003: a stand-in, as the console's result
/// when no camera is connected is not known. `nn::camera::OpenCamera` returns
/// 2452-0003, -0004, -0006 and -0007 to the game and aborts on other
/// failures. After a success it reads the camera's information with command
/// 22, which jinnxd has no camera to answer.
const NO_CAMERA: u32 = 0x7c4;

pub(super) struct CameraContext {
    /// The device connection event, which no camera connection changes.
    connection_event: GuestEvent,
}

impl CameraContext {
    pub(super) fn new(wake: &SchedulerWake) -> Self {
        Self {
            connection_event: GuestEvent::new(wake),
        }
    }

    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            INITIALIZE => wire::data(CAMERA_ID.to_le_bytes()),
            FINALIZE | QUERY_CONNECTION => ServiceReply::default(),
            CONNECTION_EVENT => wire::copy_handle(
                self.connection_event
                    .handle(crate::receiving_host(c.host)?)?,
            ),
            OPEN_CAMERA => ServiceReply::error(NO_CAMERA),
            _ => unreachable!("camera context command {} is not admitted", c.command_id),
        })
    }
}

impl Service for CameraContext {
    /// The commands by the `nn::camera` function that sends them, in Star
    /// Fox's camera client:
    /// - `INITIALIZE`: the 16-byte camera name "Default"; the reply is the
    ///   u64 camera id.
    /// - `FINALIZE`: the u64 camera id; the reply is only the result, and
    ///   the client aborts the game on a failure.
    /// - `CONNECTION_EVENT`: the u64 camera id; the reply is a copy handle
    ///   to an event, which the client attaches as a system event.
    /// - `OPEN_CAMERA` and `QUERY_CONNECTION`: a 32-byte device request and
    ///   the u64 camera id; the reply is only the result. The request's
    ///   first word is 0x180 in Mario Kart World.
    ///
    /// No request is decoded: none changes the replies.
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        matches!(
            id,
            INITIALIZE | FINALIZE | CONNECTION_EVENT | OPEN_CAMERA | QUERY_CONNECTION
        )
        .then(CommandSpec::default)
    }
    /// No log line: Mario Kart World sends `QUERY_CONNECTION` every frame.
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.connection_event.close()
    }
}
