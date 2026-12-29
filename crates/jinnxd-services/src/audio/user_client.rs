//! `aud:u` (`nn::audio::IUserClientSession`), the Switch 2 entry to the audio
//! input, output and renderer managers.
//!
//! The Switch 2 SDK opens these managers through this session instead of
//! `audin:u`, `audout:u` and `audren:u`. Each command takes no input and
//! returns the same manager object those services serve.
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceObject, ServiceReply};

/// Command 0: the audio input manager.
const AUDIO_IN_MANAGER: u32 = 0;
/// Command 1: the audio output manager.
const AUDIO_OUT_MANAGER: u32 = 1;
/// Command 2: the audio renderer manager.
const AUDIO_RENDERER_MANAGER: u32 = 2;

/// The `aud:u` session root. Commands 3 (the spatial downmix output mode
/// manager) and 4 (the karaoke service) are not served.
pub(crate) struct UserClientSession {
    input: ServiceObject,
    output: ServiceObject,
    renderer: ServiceObject,
}

impl UserClientSession {
    pub(crate) fn new(
        input: ServiceObject,
        output: ServiceObject,
        renderer: ServiceObject,
    ) -> Self {
        Self {
            input,
            output,
            renderer,
        }
    }
}

impl Service for UserClientSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif
            && matches!(
                id,
                AUDIO_IN_MANAGER | AUDIO_OUT_MANAGER | AUDIO_RENDERER_MANAGER
            ))
        .then(|| super::contracts::spec(0, false, 0, 1, &[]))
    }

    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let manager = match c.command_id {
            AUDIO_IN_MANAGER => &self.input,
            AUDIO_OUT_MANAGER => &self.output,
            AUDIO_RENDERER_MANAGER => &self.renderer,
            id => unreachable!("aud:u command {id} has no specification"),
        };
        ServiceReply {
            objects: vec![Some(manager.clone())],
            ..ServiceReply::default()
        }
    }
}
