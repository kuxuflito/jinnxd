use super::*;

struct DecodedRequest<'a> {
    object: SessionObject,
    target: ServiceObject,
    protocol: Protocol,
    command_type: u16,
    command_id: u32,
    data: &'a [u8],
    object_ids: Vec<u32>,
    domain_object: Option<u32>,
    is_domain: bool,
}

struct DomainTarget<'a> {
    target: ServiceObject,
    raw: &'a [u8],
    object_ids: Vec<u32>,
    object_id: Option<u32>,
}

/// What the domain headers of a CMIF request address.
enum DomainResolution<'a> {
    Target(DomainTarget<'a>),
    /// The request closed a domain object and needs no command handler.
    Closed,
}

/// Why a dispatch step ended a request before it produced a reply. It holds
/// only the outcomes such a step can return, so its `Result` stays small
/// where `DispatchOutcome` would carry a whole reply.
enum DispatchError {
    Rejected(u32),
    Fault(ServiceFault),
}
impl From<ServiceFault> for DispatchError {
    fn from(fault: ServiceFault) -> Self {
        Self::Fault(fault)
    }
}
impl From<DispatchError> for DispatchOutcome {
    fn from(error: DispatchError) -> Self {
        match error {
            DispatchError::Rejected(result) => Self::Rejected(result),
            DispatchError::Fault(fault) => Self::Fault(fault),
        }
    }
}

impl ServiceSession {
    pub fn new(
        object: ServiceObject,
        profile: ServiceProfile,
        pointer_buffer: BufferRange,
        domain_pool: DomainPool,
    ) -> Self {
        Self {
            object: Arc::new(Mutex::new(SessionObject::Object(object))),
            profile,
            pointer_buffer,
            ignore_missing: false,
            domain_pool,
            closed: false,
        }
    }
    pub fn close(&mut self) -> Result<(), ServiceFault> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let object = self.object.lock().unwrap().clone();
        match object {
            SessionObject::Object(object) => {
                object.close()?;
            }
            SessionObject::Domain(domain) if self.profile == ServiceProfile::Horizon => {
                domain.close()?;
            }
            SessionObject::Domain(domain) => {
                let root = domain.hle_root.lock().unwrap().clone();
                if let Some(root) = root {
                    root.close()?;
                }
            }
        }
        Ok(())
    }
    /// HLE server shutdown invokes DestroyAtExit on retained service objects.
    pub fn destroy_at_exit(&mut self) -> Result<(), ServiceFault> {
        let object = self.object.lock().unwrap().clone();
        match &object {
            SessionObject::Object(object) => object.destroy_at_exit()?,
            SessionObject::Domain(domain) => {
                let root = domain.hle_root.lock().unwrap().clone();
                if let Some(root) = root {
                    root.destroy_at_exit()?;
                }
            }
        }
        if let SessionObject::Domain(domain) = object
            && self.profile == ServiceProfile::Hle
        {
            let root = domain.hle_root.lock().unwrap().clone();
            let children: Vec<_> = {
                let shared = domain.pool.upgrade().unwrap();
                let entries = shared.lock().unwrap();
                entries
                    .objects
                    .values()
                    .filter(|(owner, _)| *owner == domain.owner)
                    .map(|(_, object)| object.clone())
                    .collect()
            };
            for child in children {
                if child
                    .service()
                    .as_ref()
                    .is_none_or(|child| root.as_ref().is_none_or(|root| !Arc::ptr_eq(root, child)))
                {
                    child.close()?;
                }
            }
            domain.clear_hle_objects();
        }
        Ok(())
    }
    fn response(
        &self,
        protocol: Protocol,
        command_type: u16,
        reply: ServiceReply,
        domain: bool,
    ) -> ServiceResponse {
        ServiceResponse {
            profile: self.profile,
            protocol,
            command_type,
            reply,
            domain_objects: domain.then(Vec::new),
            pointers: Vec::new(),
            domain_close: false,
            raw_reply: None,
            raw_domain_header: None,
            auto_receive: (self.profile == ServiceProfile::Hle).then_some(ReceiveEntry {
                address: self.pointer_buffer.address,
                size: self.pointer_buffer.size as u16,
            }),
        }
    }
    fn invalid(&self, result: u32) -> DispatchOutcome {
        DispatchOutcome::Rejected(result)
    }
    pub fn dispatch<'a>(
        &mut self,
        message: &'a Message<'a>,
        alignment: CmifAlignment,
        host: &mut dyn ServiceHost,
    ) -> DispatchOutcome {
        let prepared = if self.profile == ServiceProfile::Hle && !self.closed {
            match prepare_hle_receive(message, alignment, self.pointer_buffer.address) {
                Ok(prepared) => Some(prepared),
                Err(_) => return DispatchOutcome::Fault(ServiceFault::MalformedReceiveList),
            }
        } else {
            None
        };
        let receive_buffers = prepared
            .as_ref()
            .map(|prepared| prepared.ranges.clone())
            .unwrap_or_default();
        let mut outcome = self.dispatch_inner(message, alignment, host, receive_buffers);
        if let (Some(prepared), DispatchOutcome::Reply(response)) = (prepared, &mut outcome) {
            response.pointers = prepared.reply_pointers;
            for &(index, size) in &response.reply.pointer_sizes {
                let Some(pointer) = response.pointers.get_mut(index) else {
                    return DispatchOutcome::Fault(ServiceFault::MissingReplyPointer(index));
                };
                pointer.size = size;
            }
        }
        outcome
    }
    fn dispatch_inner<'a>(
        &mut self,
        message: &'a Message<'a>,
        alignment: CmifAlignment,
        host: &mut dyn ServiceHost,
        receive_buffers: Vec<BufferRange>,
    ) -> DispatchOutcome {
        if self.closed {
            return DispatchOutcome::Closed;
        }
        let object = self.object.lock().unwrap().clone();
        let command_type = message.command_type();
        if command_type == 2 || (command_type == 15 && self.profile == ServiceProfile::Hle) {
            return match self.close() {
                Ok(()) => DispatchOutcome::Closed,
                Err(fault) => DispatchOutcome::Fault(fault),
            };
        }
        let protocol = if command_type >= 16 {
            Protocol::Tipc
        } else {
            Protocol::Cmif
        };
        if protocol == Protocol::Tipc && self.profile == ServiceProfile::Horizon {
            return self.invalid(hipc::UNKNOWN_COMMAND_TYPE);
        }
        if self.profile == ServiceProfile::Horizon
            && matches!(command_type, 4..=7)
            && message.raw_data().len() < 16
        {
            return self.invalid(hipc::INVALID_REQUEST_SIZE);
        }
        if matches!(command_type, 5 | 7) {
            return self.dispatch_control(message, alignment, host, &receive_buffers);
        }
        if protocol == Protocol::Cmif && !matches!(command_type, 4 | 6) {
            return self.invalid(hipc::UNKNOWN_COMMAND_TYPE);
        }
        self.dispatch_request(message, alignment, host, receive_buffers, object, protocol)
    }

    fn dispatch_request<'a>(
        &mut self,
        message: &'a Message<'a>,
        alignment: CmifAlignment,
        host: &mut dyn ServiceHost,
        receive_buffers: Vec<BufferRange>,
        object: SessionObject,
        protocol: Protocol,
    ) -> DispatchOutcome {
        let command_type = message.command_type();
        let mut object_ids = Vec::new();
        let mut domain_object = None;
        let is_domain = protocol == Protocol::Cmif && matches!(object, SessionObject::Domain(_));
        let (target, command_id, data) = if protocol == Protocol::Tipc {
            let target = match &object {
                SessionObject::Object(target) => target.clone(),
                SessionObject::Domain(domain) => match domain.hle_root.lock().unwrap().clone() {
                    Some(target) => target,
                    None => return self.invalid(sf::TARGET_NOT_FOUND),
                },
            };
            (target, u32::from(command_type - 16), message.raw_data())
        } else {
            let raw = match message.cmif_data(alignment) {
                Ok(raw) => raw,
                Err(_) => return self.invalid(sf::INVALID_HEADER_SIZE),
            };
            let resolved = match self.resolve_domain(&object, raw) {
                Ok(DomainResolution::Target(resolved)) => resolved,
                Ok(DomainResolution::Closed) => return self.domain_close_reply(message),
                Err(error) => return error.into(),
            };
            object_ids = resolved.object_ids;
            domain_object = resolved.object_id;
            let target = resolved.target;
            let raw = resolved.raw;
            let request = match self.decode_cmif(raw) {
                Ok(request) => request,
                Err(error) => return error.into(),
            };
            (target, request.header.command_id, request.data)
        };
        self.invoke_request(
            message,
            host,
            receive_buffers,
            DecodedRequest {
                object,
                target,
                protocol,
                command_type,
                command_id,
                data,
                object_ids,
                domain_object,
                is_domain,
            },
        )
    }

    fn invoke_request<'a>(
        &mut self,
        message: &'a Message<'a>,
        host: &mut dyn ServiceHost,
        receive_buffers: Vec<BufferRange>,
        request: DecodedRequest<'a>,
    ) -> DispatchOutcome {
        let Some(spec) = request.target.command(request.protocol, request.command_id) else {
            return self.missing_command(message, &request, &receive_buffers);
        };
        let DecodedRequest {
            ref object,
            ref target,
            protocol,
            command_type,
            command_id,
            data,
            ref object_ids,
            domain_object: _,
            is_domain,
        } = request;
        let mut reserved = Vec::new();
        let mut objects = Vec::new();
        if let SessionObject::Domain(domain) = object
            && protocol == Protocol::Cmif
        {
            if self.profile == ServiceProfile::Horizon && spec.input_objects != object_ids.len() {
                return self.invalid(sf::INVALID_IN_OBJECTS_COUNT);
            }
            if spec.output_objects > 8 && self.profile == ServiceProfile::Horizon {
                return self.invalid(sf::INVALID_OUT_OBJECTS_COUNT);
            }
            if self.profile == ServiceProfile::Horizon {
                reserved = match domain.reserve(spec.output_objects) {
                    Ok(ids) => ids,
                    Err(result) => return self.invalid(result),
                };
            }
            objects = object_ids
                .iter()
                .map(|id| domain.get(*id).and_then(|object| object.service()))
                .collect();
        }
        let prepared = match spec.prepare(
            message,
            data.len(),
            self.pointer_buffer,
            protocol,
            is_domain,
            object_ids.len(),
        ) {
            Ok(prepared) => prepared,
            Err(result) => return self.invalid(result),
        };
        if !is_domain && spec.input_objects != 0 {
            return self.invalid(sf::NOT_SUPPORTED);
        }
        let mut context = RequestContext {
            protocol,
            command_id,
            data,
            message,
            objects,
            buffers: prepared.ranges,
            receive_buffers,
            host,
            publication: (self.profile == ServiceProfile::Hle && protocol == Protocol::Cmif).then(
                || HlePublication {
                    domain: match object {
                        SessionObject::Domain(domain) => Some(domain.clone()),
                        SessionObject::Object(_) => None,
                    },
                    pointer_buffer: self.pointer_buffer,
                    domain_pool: self.domain_pool.clone(),
                    ignore_missing: self.ignore_missing,
                },
            ),
        };
        if self.profile == ServiceProfile::Horizon && context.objects.iter().any(Option::is_none) {
            return self.invalid(sf::INVALID_IN_OBJECT);
        }
        let mut reply = target.dispatch(&mut context);
        if let Some(fault) = reply.fault {
            return DispatchOutcome::Fault(fault);
        }
        if !(reply.published_domain_objects.is_empty()
            || is_domain && self.profile == ServiceProfile::Hle)
        {
            return DispatchOutcome::Fault(ServiceFault::ObjectPublicationUnavailable);
        }
        if self.profile == ServiceProfile::Horizon
            && matches!(reply.result & 0x1ff, 10 | 11)
            && log::log_enabled!(target: "KernelIpc", log::Level::Warn)
        {
            log::warn!(target: "KernelIpc", "ProcessMessageImpl: command {command_id} returned error {}", crate::result::horizon_text(reply.result));
        }
        if reply.result != 0 && self.profile == ServiceProfile::Horizon {
            return self.finish_horizon_error(message, &request, reply.result, &reserved);
        }
        let mut response =
            self.response(protocol, command_type, ServiceReply::default(), is_domain);
        if self.profile == ServiceProfile::Horizon && reply.objects.len() != spec.output_objects {
            return self.invalid(sf::INVALID_OUT_OBJECTS_COUNT);
        }
        match self.publish_objects(object, protocol, &mut reply, reserved, host) {
            Ok(Some(ids)) => response.domain_objects = Some(ids),
            Ok(None) => {}
            Err(error) => return error.into(),
        }
        response.reply = reply;
        response.pointers = prepared.reply_pointers;
        if self.profile == ServiceProfile::Horizon {
            response = response.preserve_domain_header(message);
        }
        DispatchOutcome::Reply(response)
    }

    fn finish_horizon_error(
        &self,
        message: &Message<'_>,
        request: &DecodedRequest<'_>,
        result: u32,
        reserved: &[u32],
    ) -> DispatchOutcome {
        if let SessionObject::Domain(domain) = &request.object {
            domain.unreserve(reserved);
        }
        if sf::context_changed(result) {
            return DispatchOutcome::ContextChanged(result);
        }
        DispatchOutcome::Reply(
            self.response(
                request.protocol,
                request.command_type,
                ServiceReply::error(result),
                request.is_domain,
            )
            .preserve_domain_header(message),
        )
    }

    fn missing_command(
        &self,
        message: &Message<'_>,
        request: &DecodedRequest<'_>,
        receive_buffers: &[BufferRange],
    ) -> DispatchOutcome {
        let target = &request.target;
        let protocol = request.protocol;
        let command_id = request.command_id;
        if self.ignore_missing {
            match self.profile {
                ServiceProfile::Hle if log::log_enabled!(target: "KernelIpc", log::Level::Warn) => {
                    let caller = if protocol == Protocol::Tipc {
                        "CallTipcMethod"
                    } else {
                        "CallCmifMethod"
                    };
                    log::warn!(target: "KernelIpc", "{caller}: Missing service {}: {command_id} ignored", target.diagnostic_name());
                }
                ServiceProfile::Horizon if log::log_enabled!(target: "Service", log::Level::Warn) =>
                {
                    log::warn!(target: "Service", "ProcessMessageImpl: Missing service {} (command ID: {command_id}) ignored", target.diagnostic_name());
                }
                _ => {}
            }
            return DispatchOutcome::Reply(self.response(
                protocol,
                request.command_type,
                ServiceReply::default(),
                request.is_domain && self.profile == ServiceProfile::Hle,
            ));
        }
        DispatchOutcome::Unsupported {
            protocol,
            command_id,
            request: UnsupportedRequest::capture(
                target.diagnostic_name(),
                message,
                self.profile,
                request.domain_object,
                receive_buffers,
            ),
        }
    }

    fn publish_objects(
        &self,
        object: &SessionObject,
        protocol: Protocol,
        reply: &mut ServiceReply,
        mut reserved: Vec<u32>,
        host: &mut dyn ServiceHost,
    ) -> Result<Option<Vec<u32>>, DispatchError> {
        if let SessionObject::Domain(domain) = object {
            if protocol == Protocol::Cmif {
                if self.profile == ServiceProfile::Hle {
                    reserved = domain
                        .reserve(reply.objects.len())
                        .map_err(DispatchError::Rejected)?;
                }
                let mut ids = std::mem::take(&mut reply.published_domain_objects);
                ids.reserve(reserved.len());
                for (id, object) in reserved.iter().zip(reply.objects.drain(..)) {
                    if let Some(object) = object {
                        domain.register(*id, SessionObject::Object(object.clone()));
                        object.child_created();
                        ids.push(*id);
                    } else {
                        domain.unreserve(&[*id]);
                        ids.push(0);
                    }
                }
                return Ok(Some(ids));
            }
        } else {
            let mut handles = Vec::new();
            for object in reply.objects.drain(..) {
                let handle = if let Some(object) = object {
                    let mut session = Self::new(
                        object.clone(),
                        self.profile,
                        self.pointer_buffer,
                        self.domain_pool.clone(),
                    );
                    session.ignore_missing = self.ignore_missing;
                    let handle = host.export_session(session, SessionExport::Object)?;
                    object.child_created();
                    handle
                } else {
                    0
                };
                handles.push(handle);
            }
            handles.append(&mut reply.move_handles);
            reply.move_handles = handles;
        }
        Ok(None)
    }

    fn dispatch_control(
        &mut self,
        message: &Message<'_>,
        alignment: CmifAlignment,
        host: &mut dyn ServiceHost,
        receive_buffers: &[BufferRange],
    ) -> DispatchOutcome {
        let raw = match message.cmif_data(alignment) {
            Ok(raw) => raw,
            Err(_) => return self.invalid(sf::INVALID_HEADER_SIZE),
        };
        let request = match self.decode_cmif(raw) {
            Ok(request) => request,
            Err(error) => return error.into(),
        };
        if self.profile == ServiceProfile::Horizon && request.header.command_id <= 4 {
            let spec = CommandSpec {
                input_size: Some(if matches!(request.header.command_id, 1 | 4) {
                    4
                } else {
                    0
                }),
                ..CommandSpec::default()
            };
            if let Err(result) = spec.prepare(
                message,
                request.data.len(),
                self.pointer_buffer,
                Protocol::Cmif,
                false,
                0,
            ) {
                return self.invalid(result);
            }
        }
        self.control(
            request.header.command_id,
            request.data,
            message,
            receive_buffers,
            host,
        )
    }

    fn decode_cmif<'a>(&self, raw: &'a [u8]) -> Result<CmifRequest<'a>, DispatchError> {
        let request = CmifRequest::decode(raw).map_err(|_| {
            if self.profile == ServiceProfile::Horizon
                && log::log_enabled!(target: "KernelIpc", log::Level::Warn)
            {
                log::warn!(target: "KernelIpc", "ProcessMessageImpl: Request message size 0x{:X} is invalid", raw.len());
            }
            DispatchError::Rejected(sf::INVALID_HEADER_SIZE)
        })?;
        if self.profile == ServiceProfile::Horizon
            && (request.header.magic != 0x49434653 || request.header.version > 1)
        {
            if log::log_enabled!(target: "KernelIpc", log::Level::Warn) {
                log::warn!(target: "KernelIpc", "ProcessMessageImpl: Request message header magic value 0x{:X} is invalid", request.header.magic);
            }
            return Err(DispatchError::Rejected(sf::INVALID_IN_HEADER));
        }
        Ok(request)
    }

    fn resolve_domain<'a>(
        &self,
        object: &SessionObject,
        mut raw: &'a [u8],
    ) -> Result<DomainResolution<'a>, DispatchError> {
        let mut target = object.clone();
        let mut object_ids = Vec::new();
        let mut object_id = None;
        let mut domain_depth = 0;
        while let SessionObject::Domain(domain) = target.clone() {
            let header = DomainHeader::decode(raw)
                .map_err(|_| DispatchError::Rejected(sf::INVALID_HEADER_SIZE))?;
            if self.profile == ServiceProfile::Hle {
                object_ids.clear();
                if header.object_count != 0 {
                    let start = 16 + usize::from(header.data_size);
                    let bytes = raw
                        .get(start..start + usize::from(header.object_count) * 4)
                        .ok_or_else(|| DispatchError::Rejected(sf::INVALID_HEADER_SIZE))?;
                    object_ids.extend(
                        bytes
                            .chunks_exact(4)
                            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap())),
                    );
                }
            }
            if header.command == 2 {
                domain.remove(header.object_id)?;
                return Ok(DomainResolution::Closed);
            }
            if header.command != 1 {
                return Err(if self.profile == ServiceProfile::Hle {
                    DispatchError::Fault(ServiceFault::InvalidDomainCommand(header.command))
                } else {
                    DispatchError::Rejected(sf::INVALID_IN_HEADER)
                });
            }
            let next = domain.get(header.object_id).ok_or_else(|| {
                if self.profile == ServiceProfile::Hle {
                    DispatchError::Fault(ServiceFault::MissingDomainTarget(header.object_id))
                } else {
                    DispatchError::Rejected(sf::TARGET_NOT_FOUND)
                }
            })?;
            object_id = Some(header.object_id);
            raw = if self.profile == ServiceProfile::Horizon {
                let request = DomainRequest::decode(raw)
                    .map_err(|_| DispatchError::Rejected(sf::INVALID_HEADER_SIZE))?;
                if request.header.object_count > 8 {
                    return Err(DispatchError::Rejected(sf::INVALID_IN_OBJECTS_COUNT));
                }
                if domain_depth != 0 {
                    return Err(DispatchError::Fault(ServiceFault::NestedDomainDispatch));
                }
                domain_depth += 1;
                // Typed Horizon arguments reject zero IDs; wire IDs are not copied.
                object_ids = vec![0; usize::from(request.header.object_count)];
                request.data()
            } else {
                // HLE locates IDs by DataSize but passes the remaining stream.
                &raw[16..]
            };
            target = next;
        }
        let SessionObject::Object(target) = target else {
            unreachable!()
        };
        Ok(DomainResolution::Target(DomainTarget {
            target,
            raw,
            object_ids,
            object_id,
        }))
    }
    fn domain_close_reply(&self, message: &Message<'_>) -> DispatchOutcome {
        let mut response = self.response(
            Protocol::Cmif,
            message.command_type(),
            ServiceReply::default(),
            false,
        );
        if self.profile == ServiceProfile::Horizon {
            // Horizon leaves the request intact when closing a domain object.
            response.raw_reply = Some(message.wire_bytes().to_vec());
        } else {
            response.domain_close = true;
        }
        DispatchOutcome::Reply(response)
    }
    fn control(
        &mut self,
        id: u32,
        data: &[u8],
        message: &Message<'_>,
        receive_buffers: &[BufferRange],
        host: &mut dyn ServiceHost,
    ) -> DispatchOutcome {
        let object = self.object.lock().unwrap().clone();
        let mut reply = ServiceReply::default();
        match id {
            0 => {
                if self.profile == ServiceProfile::Hle {
                    if let SessionObject::Domain(domain) = &object {
                        reply.data = domain.root_id.lock().unwrap().to_le_bytes().to_vec();
                        return DispatchOutcome::Reply(self.response(
                            Protocol::Cmif,
                            0,
                            reply,
                            false,
                        ));
                    }
                    // HLE's IdDictionary belongs to the root object, unlike
                    // Horizon's fixed entry pool shared by its server manager.
                    self.domain_pool = DomainPool::hle();
                }
                let domain = match self.domain_pool.allocate(object.diagnostic_name()) {
                    Ok(domain) => domain,
                    Err(result) => {
                        return DispatchOutcome::Reply(self.response(
                            Protocol::Cmif,
                            0,
                            ServiceReply::error(result),
                            false,
                        ));
                    }
                };
                let ids = match domain.reserve(1) {
                    Ok(ids) => ids,
                    Err(result) => {
                        return DispatchOutcome::Reply(self.response(
                            Protocol::Cmif,
                            0,
                            ServiceReply::error(result),
                            false,
                        ));
                    }
                };
                domain.register(ids[0], object.clone());
                *domain.root_id.lock().unwrap() = ids[0];
                if self.profile == ServiceProfile::Hle {
                    *domain.hle_root.lock().unwrap() = object.service();
                }
                *self.object.lock().unwrap() = SessionObject::Domain(domain);
                reply.data = ids[0].to_le_bytes().to_vec();
            }
            1 if self.profile == ServiceProfile::Horizon => {
                let SessionObject::Domain(domain) = &object else {
                    return DispatchOutcome::Reply(self.response(
                        Protocol::Cmif,
                        0,
                        ServiceReply::error(hipc::TARGET_NOT_DOMAIN),
                        false,
                    ));
                };
                let Some(bytes) = data.get(..4) else {
                    return self.invalid(sf::INVALID_HEADER_SIZE);
                };
                let Some(object) = domain.get(u32::from_le_bytes(bytes.try_into().unwrap())) else {
                    return DispatchOutcome::Reply(self.response(
                        Protocol::Cmif,
                        0,
                        ServiceReply::error(hipc::DOMAIN_OBJECT_NOT_FOUND),
                        false,
                    ));
                };
                let mut session = self.clone();
                session.object = Arc::new(Mutex::new(object));
                match host.export_session(session, SessionExport::Object) {
                    Ok(handle) => reply.move_handles.push(handle),
                    Err(fault) => return DispatchOutcome::Fault(fault),
                }
            }
            2 | 4 => {
                if self.profile == ServiceProfile::Hle && data.len() < 4 {
                    return self.invalid(sf::INVALID_HEADER_SIZE);
                }
                if id == 4 && self.profile == ServiceProfile::Horizon {
                    let Some(bytes) = data.get(..4) else {
                        return self.invalid(sf::INVALID_HEADER_SIZE);
                    };
                    let _tag = u32::from_le_bytes(bytes.try_into().unwrap());
                    // Every tag routes to the current manager.
                }
                match host.export_session(self.clone(), SessionExport::Clone) {
                    Ok(handle) => reply.move_handles.push(handle),
                    Err(fault) => return DispatchOutcome::Fault(fault),
                }
            }
            3 => {
                reply.data = match self.profile {
                    ServiceProfile::Horizon => {
                        (self.pointer_buffer.size as u16).to_le_bytes().to_vec()
                    }
                    ServiceProfile::Hle => (self.pointer_buffer.size as u32).to_le_bytes().to_vec(),
                }
            }
            _ => {
                if self.profile == ServiceProfile::Horizon && self.ignore_missing {
                    if log::log_enabled!(target: "Service", log::Level::Warn) {
                        log::warn!(target: "Service", "ProcessMessageImpl: Missing service {} (command ID: {id}) ignored", object.diagnostic_name());
                    }
                    return DispatchOutcome::Reply(self.response(
                        Protocol::Cmif,
                        0,
                        ServiceReply::default(),
                        false,
                    ));
                }
                return DispatchOutcome::Unsupported {
                    protocol: Protocol::Cmif,
                    command_id: id,
                    request: UnsupportedRequest::capture(
                        object.diagnostic_name(),
                        message,
                        self.profile,
                        None,
                        receive_buffers,
                    ),
                };
            }
        }
        DispatchOutcome::Reply(self.response(Protocol::Cmif, 0, reply, false))
    }
}
