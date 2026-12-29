use super::*;
use jinnxd_ipc::{
    BufferArgument, BufferTransport, CommandSpec, Protocol, RequestContext, Service, ServiceReply,
};
use std::sync::Mutex;
pub(crate) struct NgcService {
    filter: Mutex<ProfanityFilter>,
}
impl NgcService {
    pub(super) fn new(source: MountSystemDictionary) -> Result<Self, NgcError> {
        Ok(Self {
            filter: Mutex::new(ProfanityFilter::new(source)?),
        })
    }
    fn read_span(context: &mut RequestContext<'_>, index: usize) -> Result<Vec<u8>, NgcError> {
        let range = context.buffers[index];
        // Check the signed size conversion before acquiring memory.
        let length = Self::span_length(range.size)?;
        let address = range
            .subrange(0, length)
            .map_err(|code| NgcError::Host(ServiceFault::Host(code)))?;
        let mut bytes = vec![0; length];
        if length != 0 {
            context
                .host
                .read(address, &mut bytes)
                .map_err(|code| NgcError::Host(ServiceFault::Host(code)))?;
        }
        Ok(bytes)
    }
    fn span_length(size: u64) -> Result<usize, NgcError> {
        i32::try_from(size)
            .map(|size| size as usize)
            .map_err(|_| NgcError::native("SDK IPC span size overflows signed int"))
    }
    fn invoke(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, NgcError> {
        match context.command_id {
            0 => Ok(ServiceReply {
                data: self
                    .filter
                    .lock()
                    .unwrap()
                    .version()?
                    .to_le_bytes()
                    .to_vec(),
                ..ServiceReply::default()
            }),
            1 | 2 => {
                let value = |offset| context.u32(offset).map_err(NgcError::Result);
                let regions = value(0)?;
                let option = FilterOption {
                    skip_at_sign_check: value(4)?,
                    mask_mode: value(8)?,
                    flags: value(12)?,
                    system_region_mask: value(16)?,
                };
                value(20)?;
                // Acquire the writable output before the input span.
                // Preparing mapped memory must not perform a guest write.
                let mut output = if context.command_id == 2 {
                    Some(Self::read_span(context, 0)?)
                } else {
                    None
                };
                let input_index = usize::from(context.command_id == 2);
                let input = Self::read_span(context, input_index)?;
                let filter = self.filter.lock().unwrap();
                if context.command_id == 1 {
                    return Ok(ServiceReply {
                        data: filter
                            .check(&input, regions, option)?
                            .to_le_bytes()
                            .to_vec(),
                        ..ServiceReply::default()
                    });
                }
                let output = output.as_mut().unwrap();
                let length = input.len().min(output.len());
                output[..length].copy_from_slice(&input[..length]);
                let (result, count) = filter.mask(output, regions, option);
                if !output.is_empty() {
                    context
                        .host
                        .write(context.buffers[0].address, output)
                        .map_err(|code| NgcError::Host(ServiceFault::Host(code)))?;
                }
                let mut reply = match result {
                    Ok(()) => ServiceReply::default(),
                    Err(NgcError::Result(code)) => ServiceReply::error(code),
                    Err(error) => return Err(error),
                };
                reply.data = count.to_le_bytes().to_vec();
                Ok(reply)
            }
            3 => {
                self.filter.lock().unwrap().reload()?;
                Ok(ServiceReply::default())
            }
            _ => unreachable!(),
        }
    }
}
impl Service for NgcService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        let alias = |input| BufferArgument {
            input,
            transport: BufferTransport::MapAlias { mode: 0 },
        };
        Some(match id {
            0 | 3 => CommandSpec {
                input_size: Some(0),
                ..CommandSpec::default()
            },
            1 => CommandSpec {
                input_size: Some(24),
                buffers: vec![alias(true)],
                ..CommandSpec::default()
            },
            2 => CommandSpec {
                input_size: Some(24),
                buffers: vec![alias(false), alias(true)],
                ..CommandSpec::default()
            },
            _ => return None,
        })
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        match self.invoke(context) {
            Ok(reply) => reply,
            Err(NgcError::Result(code)) => ServiceReply::error(code),
            Err(NgcError::Host(fault)) => ServiceReply {
                fault: Some(fault),
                ..ServiceReply::default()
            },
        }
    }
}

#[cfg(test)]
mod size_tests {
    use super::*;
    #[test]
    fn signed_span_accepts_i32_max_without_allocating() {
        assert_eq!(
            NgcService::span_length(i32::MAX as u64).unwrap(),
            i32::MAX as usize
        );
        assert!(matches!(
            NgcService::span_length(i32::MAX as u64 + 1),
            Err(NgcError::Host(_))
        ));
    }
}
