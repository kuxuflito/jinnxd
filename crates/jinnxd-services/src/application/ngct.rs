use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply};
pub struct NgctService;
impl Service for NgctService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 1).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match self.handle(c) {
            Ok(r) => r,
            Err(e) => crate::fault_reply(e),
        }
    }
}
impl NgctService {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, jinnxd_ipc::ServiceFault> {
        use super::wire;
        let input = wire::pointer(c, 0)?;
        if c.command_id == 0 {
            let mut text = String::new();
            if input.size != 0 && input.size <= 1024 {
                text = crate::text::ascii(&wire::read(c, input)?);
            }
            let is_match = input.size > 1024;
            crate::stub!(
                class "ServiceNgct",
                "Match",
                "isMatch" = crate::log_bool(is_match),
                "text" = text,
            );
            return Ok(wire::data([u8::from(is_match)]));
        }
        let output = *c
            .receive_buffers
            .first()
            .ok_or_else(|| wire::native("Ngct output descriptor missing"))?;
        let mut text = String::new();
        if input.size != 0 && input.size <= 1024 {
            let bytes = wire::read(c, input)?;
            text = crate::text::ascii(&bytes);
            c.host
                .write(output.address, &bytes)
                .map_err(jinnxd_ipc::ServiceFault::Host)?;
        }
        crate::stub!(class "ServiceNgct", "Filter", "text" = text, "textFiltered" = text);
        Ok(ServiceReply::default())
    }
}
