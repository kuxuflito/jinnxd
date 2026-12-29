//! hwopus manager and decoder commands.
use super::{hwacod, wire};
use jinnxd_audio::opus::{Check, Decoder, DecoderParameters, StreamLayout};
use jinnxd_content::GuestTarget;
use jinnxd_ipc::{
    BufferArgument, BufferTransport, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceReply,
};
use jinnxd_kernel::service_host::HostedServer;
use std::sync::{Arc, Mutex, Weak};

const OPEN_HWACOD_CLIENT_COMMAND: u32 = 100;

pub struct OpusManager {
    receiver: Weak<HostedServer>,
    target: GuestTarget,
}
impl OpusManager {
    pub fn new(receiver: Arc<HostedServer>, target: GuestTarget) -> Self {
        Self {
            receiver: Arc::downgrade(&receiver),
            target,
        }
    }
}
impl Service for OpusManager {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        if id == OPEN_HWACOD_CLIENT_COMMAND && self.target == GuestTarget::Nx2 {
            return Some(CommandSpec {
                input_size: Some(0),
                output_objects: 1,
                ..Default::default()
            });
        }
        if id > 9 {
            return None;
        }
        let multi = matches!(id, 2 | 3 | 6 | 7 | 9);
        let extended = id >= 4;
        let open = matches!(id, 0 | 2 | 4 | 6);
        Some(CommandSpec {
            input_size: Some(if multi {
                if open { 4 } else { 0 }
            } else {
                (if extended { 16 } else { 8 }) + if open { 4 } else { 0 }
            }),
            copy_handles: usize::from(open),
            output_objects: usize::from(open),
            buffers: if multi {
                vec![BufferArgument {
                    input: true,
                    transport: BufferTransport::Pointer {
                        fixed_size: Some(if extended { 0x118 } else { 0x110 }),
                    },
                }]
            } else {
                vec![]
            },
            ..Default::default()
        })
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        if context.command_id == OPEN_HWACOD_CLIENT_COMMAND {
            return ServiceReply {
                objects: vec![Some(Arc::new(hwacod::ClientSession::new(
                    self.receiver.clone(),
                )))],
                ..Default::default()
            };
        }
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), ServiceFault> {
            let id = context.command_id;
            let multi = matches!(id, 2 | 3 | 6 | 7 | 9);
            let extended = id >= 4;
            let open = matches!(id, 0 | 2 | 4 | 6);
            let parameters = if multi {
                let mut bytes = vec![0; if extended { 0x118 } else { 0x110 }];
                context
                    .read_buffer(0, 0, &mut bytes)
                    .map_err(ServiceFault::Host)?;
                parse_parameters(&bytes, true, extended)?
            } else {
                parse_parameters(context.data, false, extended)?
            };
            if open {
                let handle = context
                    .message
                    .copy_handles()
                    .next()
                    .ok_or_else(|| wire::native("missing Opus work handle"))?;
                let size_offset = if multi {
                    0
                } else if extended {
                    16
                } else {
                    8
                };
                let _work_size = context.u32(size_offset).map_err(ServiceFault::Host)?;
                let check = if id == 4 { Check::OpenEx } else { Check::Open };
                if let Err(code) = parameters.validate(check) {
                    self.receiver
                        .upgrade()
                        .ok_or_else(|| wire::native("Opus receiver retired"))?
                        .close_handle(handle)?;
                    reply.result = code;
                    reply.objects.push(None);
                } else {
                    // The copied work buffer is not mapped or size-checked.
                    let decoder = Decoder::new(&parameters).map_err(|code| {
                        wire::native_owned(format!("Opus decoder construction failed: {code}"))
                    })?;
                    reply.objects.push(Some(Arc::new(OpusDecoderService {
                        state: Mutex::new(DecoderState {
                            decoder,
                            staging: DecodeStaging::default(),
                        }),
                        work_handle: Mutex::new(Some(handle)),
                        receiver: self.receiver.clone(),
                    })));
                }
            } else {
                match parameters.work_buffer_size(id >= 8) {
                    Ok(size) => reply.data.extend(size.to_le_bytes()),
                    Err(code) => {
                        reply.result = code;
                        reply.data.extend(0i32.to_le_bytes());
                    }
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            reply.fault = Some(error);
        }
        reply
    }
}

fn parse_parameters(
    bytes: &[u8],
    multi: bool,
    extended: bool,
) -> Result<DecoderParameters, ServiceFault> {
    let i32_at = |offset| -> Result<i32, ServiceFault> {
        Ok(i32::from_le_bytes(
            bytes
                .get(offset..offset + 4)
                .ok_or_else(|| wire::native("truncated Opus parameters"))?
                .try_into()
                .unwrap(),
        ))
    };
    let flags_offset = if multi { 16 } else { 8 };
    Ok(DecoderParameters {
        sample_rate: i32_at(0)?,
        channels: i32_at(4)?,
        large_frame: extended && i32_at(flags_offset)? & 1 != 0,
        streams: if multi {
            let offset = if extended { 24 } else { 16 };
            Some(StreamLayout {
                streams: i32_at(8)?,
                coupled: i32_at(12)?,
                mapping: bytes
                    .get(offset..offset + 256)
                    .ok_or_else(|| wire::native("truncated Opus mappings"))?
                    .try_into()
                    .unwrap(),
            })
        } else {
            None
        },
    })
}

/// Closing any session releases the decoder's work-buffer handle once.
/// Other session clones can keep decoding with the retained history; the
/// native codec state lives until the last owner drops.
pub struct OpusDecoderService {
    state: Mutex<DecoderState>,
    work_handle: Mutex<Option<u32>>,
    receiver: Weak<HostedServer>,
}
struct DecoderState {
    decoder: Decoder,
    staging: DecodeStaging,
}
#[derive(Default)]
struct DecodeStaging {
    packet: Vec<u8>,
    pcm: Vec<i16>,
    output: Vec<u8>,
}
// Covers ordinary single/surround requests without retaining arbitrarily large
// declared guest buffers. Larger requests use temporary storage and still decode.
const RETAINED_PACKET_BYTES: usize = 16 * 1024;
const RETAINED_OUTPUT_BYTES: usize = 64 * 1024;
impl OpusDecoderService {
    fn release(&self) -> Result<(), ServiceFault> {
        if let Some(handle) = self.work_handle.lock().unwrap().take()
            && let Some(receiver) = self.receiver.upgrade()
        {
            receiver.close_handle(handle)?;
        }
        Ok(())
    }
}
impl Drop for OpusDecoderService {
    fn drop(&mut self) {
        let _ = self.release();
    }
}
impl Service for OpusDecoderService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif || id > 9 {
            return None;
        }
        if matches!(id, 1 | 3) {
            return Some(CommandSpec {
                input_size: Some(0),
                ..Default::default()
            });
        }
        Some(CommandSpec {
            input_size: Some(usize::from(id >= 6)),
            buffers: vec![
                BufferArgument {
                    input: false,
                    transport: BufferTransport::MapAlias {
                        mode: u8::from(id >= 4),
                    },
                },
                BufferArgument {
                    input: true,
                    transport: BufferTransport::MapAlias {
                        mode: u8::from(id >= 8),
                    },
                },
            ],
            ..Default::default()
        })
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), ServiceFault> {
            if matches!(context.command_id, 1 | 3) {
                // These context stubs do not read input buffers.
                if context.command_id == 1 {
                    crate::stub!(class "ServiceAudio", "SetContext");
                } else {
                    crate::stub!(class "ServiceAudio", "SetContextForMultiStream");
                }
                return Ok(());
            }
            let mut state = self.state.lock().unwrap();
            let output = context.buffers[0];
            let input = context.buffers[1];

            let size = usize::try_from(output.size)
                .map_err(|_| wire::native("Opus output cannot fit host memory"))?;
            let receiver = self
                .receiver
                .upgrade()
                .ok_or_else(|| wire::native("Opus receiver retired"))?;
            let mut region = receiver.acquire_writable_region(output.address, size)?;
            let decoded = (|| -> Result<_, ServiceFault> {
                let input_size = usize::try_from(input.size)
                    .map_err(|_| wire::native("buffer cannot fit host memory"))?;
                let DecoderState { decoder, staging } = &mut *state;
                let mut temporary = DecodeStaging::default();
                let DecodeStaging {
                    packet,
                    pcm,
                    output: output_bytes,
                } = if input_size <= RETAINED_PACKET_BYTES && size <= RETAINED_OUTPUT_BYTES {
                    staging
                } else {
                    &mut temporary
                };
                packet
                    .try_reserve_exact(input_size.saturating_sub(packet.len()))
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                packet.resize(input_size, 0);
                context
                    .read_buffer(1, 0, packet)
                    .map_err(ServiceFault::Host)?;
                pcm.clear();
                pcm.try_reserve_exact(size / 2)
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                output_bytes
                    .try_reserve_exact(size.saturating_sub(output_bytes.len()))
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                output_bytes.resize(size, 0);
                region.read(0, output_bytes)?;
                pcm.extend(
                    output_bytes
                        .chunks_exact(2)
                        .map(|pair| i16::from_le_bytes(pair.try_into().unwrap())),
                );
                let reset = context.command_id >= 6 && context.data[0] != 0;
                let outcome = decoder.decode(packet, pcm, reset);
                for (bytes, sample) in output_bytes.chunks_exact_mut(2).zip(pcm.iter()) {
                    bytes.copy_from_slice(&sample.to_le_bytes());
                }
                region.write(0, output_bytes)?;
                outcome.map_err(|error| ServiceFault::Native(Box::new(error)))
            })();
            // Commit the writable region even when decoding or allocation fails.
            region.commit()?;
            let outcome = decoded?;
            reply.result = outcome.result;
            // Sf orders output scalars by ascending alignment.
            reply.data.extend(outcome.consumed.to_le_bytes());
            reply.data.extend(outcome.samples.to_le_bytes());
            if context.command_id >= 4 {
                reply.data.extend(0i64.to_le_bytes());
            }
            Ok(())
        })();
        if let Err(error) = result {
            reply.fault = Some(error);
        }
        reply
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.release()
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.release()
    }
}
