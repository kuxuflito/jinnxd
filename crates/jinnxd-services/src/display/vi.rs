use super::{
    DisplayManager, LayerState,
    parcel::{Reader, Writer, array_buffer, fault, span_buffer, word},
};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
/// Stable docked display identifier.
const DOCKED_DISPLAY_ID: [u8; 20] = [
    0x09, 0xa7, 0xf4, 0xfb, 0x40, 0x61, 0x59, 0xf3, 0x1a, 0xed, 0x7d, 0xf2, 0xb7, 0x11, 0x75, 0x94,
    0xfc, 0xa9, 0xbb, 0x55,
];
/// Stable handheld display identifier.
const HANDHELD_DISPLAY_ID: [u8; 20] = [
    0xc0, 0x3f, 0xcf, 0x89, 0x89, 0x7d, 0xdd, 0x9c, 0xfe, 0x01, 0xd9, 0xd4, 0x9c, 0x78, 0xc1, 0x5f,
    0xe4, 0x07, 0x7c, 0x56,
];
pub(super) const fn error(description: u32) -> u32 {
    description << 9 | 114
}
fn u64_at(bytes: &[u8], offset: usize) -> Result<u64, ServiceFault> {
    Ok(u64::from_le_bytes(
        bytes
            .get(offset..offset + 8)
            .ok_or_else(|| fault("VI request is truncated"))?
            .try_into()
            .unwrap(),
    ))
}
fn write_output(c: &mut RequestContext<'_>, bytes: &[u8]) -> Result<(), ServiceFault> {
    c.host
        .write(c.output_buffer(0).address, bytes)
        .map_err(ServiceFault::Host)
}
pub(super) struct Root {
    pub manager: Arc<DisplayManager>,
    pub kind: u32,
}
impl Service for Root {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif
            && id
                == match self.kind {
                    0 => 0,
                    1 => 2,
                    _ => 1,
                })
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match word(c.data, 0) {
            Ok(kind) if kind == self.kind => ServiceReply {
                objects: vec![Some(Arc::new(Application {
                    manager: self.manager.clone(),
                    kind,
                    displays: Mutex::default(),
                    vsync_handle: Mutex::default(),
                }))],
                ..Default::default()
            },
            Ok(_) => ServiceReply {
                result: error(5),
                ..Default::default()
            },
            Err(fault) => ServiceReply {
                fault: Some(fault),
                ..Default::default()
            },
        }
    }
}
struct Application {
    manager: Arc<DisplayManager>,
    kind: u32,
    displays: Mutex<BTreeMap<u64, u32>>,
    vsync_handle: Mutex<Option<u32>>,
}
impl Application {
    fn execute_inner(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut reply = ServiceReply::default();
        match c.command_id {
            100 | 103 => reply.objects.push(Some(Arc::new(Binder {
                manager: self.manager.clone(),
            }))),
            101 | 102 => reply.objects.push(Some(Arc::new(SubDisplay {
                manager: self.manager.clone(),
                system: c.command_id == 101,
            }))),
            1000 => {
                let mut data = [0; 96];
                data[..7].copy_from_slice(b"Default");
                data[64] = 1;
                data[72..80].copy_from_slice(&1u64.to_le_bytes());
                data[80..88].copy_from_slice(&1920u64.to_le_bytes());
                data[88..96].copy_from_slice(&1080u64.to_le_bytes());
                write_output(c, &data)?;
                reply.data.extend(1u64.to_le_bytes());
            }
            1010 | 1011 => {
                let name = if c.command_id == 1011 {
                    "Default".to_owned()
                } else {
                    c.data
                        .iter()
                        .take(8)
                        .copied()
                        .filter(|b| (0x20..0x7f).contains(b))
                        .map(char::from)
                        .collect()
                };
                let id = ["Default", "External", "Edid", "Internal", "Null"]
                    .iter()
                    .position(|&n| n == name);
                if let Some(id) = id {
                    let mut displays = self.displays.lock().unwrap();
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        displays.entry(id as u64)
                    {
                        entry.insert(0);
                        reply.data.extend((id as u64).to_le_bytes());
                    } else {
                        reply.result = error(9);
                    }
                } else {
                    reply.result = error(7);
                }
            }
            1020 => {
                if self
                    .displays
                    .lock()
                    .unwrap()
                    .remove(&u64_at(c.data, 0)?)
                    .is_none()
                {
                    reply.result = error(7);
                }
            }
            1101 | 2101 => {}
            1102 => {
                reply.data.extend(1280u64.to_le_bytes());
                reply.data.extend(720u64.to_le_bytes());
            }
            2020 => {
                let id = u64_at(c.data, 64)? as i64;
                u64_at(c.data, 72)?;
                match self.manager.open(id) {
                    Ok(binder) => {
                        let data = Writer::binder(binder);
                        write_output(c, &data)?;
                        reply.data.extend((data.len() as u64).to_le_bytes());
                    }
                    Err(result) => reply.result = result,
                }
            }
            2021 => reply.result = self.manager.close(u64_at(c.data, 0)? as i64),
            2030 => {
                reply = create_stray(&self.manager, c)?;
            }
            2031 => reply.result = self.manager.destroy(u64_at(c.data, 0)? as i64, true),
            2102 => {
                let mode = word(c.data, 0)?;
                if mode > 4 {
                    reply.result = error(1);
                } else if mode != 2 && mode != 4 {
                    reply.result = error(6);
                } else {
                    reply
                        .data
                        .extend((if mode == 2 { 1u64 } else { 4 }).to_le_bytes());
                }
            }
            2103 => {
                use sha1::{Digest, Sha1};
                let docked = self.manager.settings.read().unwrap().docked;
                reply
                    .data
                    .extend((if docked { 2u32 } else { 1 }).to_le_bytes());
                let mut id = if docked {
                    DOCKED_DISPLAY_ID
                } else {
                    HANDHELD_DISPLAY_ID
                }
                .to_vec();
                if docked
                    && let Some(identity) =
                        self.manager.host_display_identity.read().unwrap().as_ref()
                {
                    id.extend(identity);
                    id = Sha1::digest(&id).to_vec();
                }
                reply.data.extend(id);
            }
            2450 => {
                let width = u64_at(c.data, 0)?;
                let height = u64_at(c.data, 8)?;
                // The log retains the full signed 64-bit handle before table lookup.
                let layer_handle = u64_at(c.data, 16)? as i64;
                let handle = layer_handle as i32;
                let (_, pitch) = layer_size(width as i32, height as i32);
                let Some(source) = self.manager.indirect.get(handle) else {
                    log::error!(
                        target: "ServiceVi",
                        "GetIndirectLayerImageMap: Indirect layer handle {layer_handle} does not match any applet"
                    );
                    return Ok(reply);
                };
                let output = c.output_buffer(0);
                let size = u32::try_from(output.size)
                    .map_err(|_| fault("indirect layer size overflow"))?;
                let mut pixels = span_buffer(size as u64)?;
                c.host
                    .read(output.address, &mut pixels)
                    .map_err(ServiceFault::Host)?;
                let surface = crate::applet::layers::LayerSurface {
                    width: width as u32,
                    height: height as u32,
                    pitch: pitch as u32,
                    size,
                };
                if source.draw(&surface, &mut pixels) {
                    c.host
                        .write(output.address, &pixels)
                        .map_err(ServiceFault::Host)?;
                    reply.data.extend(width.to_le_bytes());
                    reply.data.extend(height.to_le_bytes());
                } else {
                    log::warn!(
                        target: "ServiceVi",
                        "GetIndirectLayerImageMap: Applet did not draw on indirect layer handle {layer_handle}"
                    );
                }
            }
            2460 => {
                let width = u64_at(c.data, 0)? as i32;
                let height = u64_at(c.data, 8)? as i32;
                if width < 0 || height < 0 {
                    reply.result = error(4);
                } else {
                    reply.data.extend(layer_size(width, height).0.to_le_bytes());
                    reply.data.extend(0x1000i32.to_le_bytes());
                }
            }
            5202 => {
                let id = u64_at(c.data, 0)?;
                let mut displays = self.displays.lock().unwrap();
                if let Some(count) = displays.get_mut(&id) {
                    if *count != 0 {
                        reply.result = error(5);
                    } else {
                        let mut handle = self.vsync_handle.lock().unwrap();
                        if handle.is_none() {
                            *handle = Some(
                                crate::receiving_host(c.host)?
                                    .export_readable_event(&self.manager.vsync_read)
                                    .map_err(|_| fault("service handle table is full"))?,
                            );
                        }
                        *count += 1;
                        reply.copy_handles.push(handle.unwrap());
                    }
                } else {
                    reply.result = error(7);
                }
            }
            _ => unreachable!(),
        }
        Ok(reply)
    }
}
impl Service for Application {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 100..=103 | 1000 | 1010 | 1011 | 1020 | 1101 | 1102 | 2020 | 2021 | 2030 | 2031 | 2101..=2103 | 2450 | 2460 | 5202)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let _ = self.kind;
        self.execute_inner(c).unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
}
fn layer_size(width: i32, height: i32) -> (u64, i32) {
    let bytes = width.wrapping_mul(32).wrapping_add(7) / 8;
    let pitch = bytes.wrapping_add(63) & !63;
    let height = height.wrapping_add(63) & !63;
    let size = pitch.wrapping_mul(height).wrapping_add(0xfff) & !0xfff;
    (
        (size as u64).wrapping_add(0x1ffff) / 0x20000 * 0x20000,
        pitch,
    )
}
fn create_stray(
    manager: &DisplayManager,
    c: &mut RequestContext<'_>,
) -> Result<ServiceReply, ServiceFault> {
    u64_at(c.data, 0)?;
    u64_at(c.data, 8)?;
    let (id, binder) = manager.create(0, LayerState::Stray)?;
    manager.set_render_layer(id);
    let bytes = Writer::binder(binder);
    write_output(c, &bytes)?;
    let mut reply = ServiceReply::default();
    reply.data.extend(id.to_le_bytes());
    reply.data.extend((bytes.len() as u64).to_le_bytes());
    Ok(reply)
}
struct SubDisplay {
    manager: Arc<DisplayManager>,
    system: bool,
}
impl Service for SubDisplay {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif
            && if self.system {
                matches!(id, 2205 | 2207 | 2312 | 3200)
            } else {
                matches!(id, 1102 | 2010..=2012 | 6000 | 6002)
            })
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let result = (|| -> Result<ServiceReply, ServiceFault> {
            let mut reply = ServiceReply::default();
            match c.command_id {
                1102 | 3200 => {
                    u64_at(c.data, 0)?;
                    let docked = self.manager.settings.read().unwrap().docked;
                    let (w, h) = if docked {
                        (1920u64, 1080u64)
                    } else {
                        (1280, 720)
                    };
                    if self.system {
                        reply.data.extend((w as u32).to_le_bytes());
                        reply.data.extend((h as u32).to_le_bytes());
                        reply.data.extend(60f32.to_le_bytes());
                        reply.data.extend(0u32.to_le_bytes());
                        crate::stub!(class "ServiceVi", "GetDisplayMode");
                    } else {
                        reply.data.extend(w.to_le_bytes());
                        reply.data.extend(h.to_le_bytes());
                    }
                }
                2010 => {
                    u64_at(c.data, 0)?;
                    u64_at(c.data, 8)?;
                    let aruid = u64_at(c.data, 16)? as i32;
                    let pid = self
                        .manager
                        .applets
                        .resource_user_process(aruid)
                        .unwrap_or(0);
                    let (id, _) = self.manager.create(pid, LayerState::Closed)?;
                    self.manager.set_render_layer(id);
                    reply.data.extend(id.to_le_bytes());
                }
                2011 => reply.result = self.manager.destroy(u64_at(c.data, 0)? as i64, false),
                2012 => return create_stray(&self.manager, c),
                2312 => {
                    crate::stub!(class "ServiceVi", "CreateStrayLayer");
                    return create_stray(&self.manager, c);
                }
                2205 => crate::stub!(class "ServiceVi", "SetLayerZ"),
                6000 => crate::stub!(class "ServiceVi", "AddToLayerStack"),
                2207 | 6002 => crate::stub!(class "ServiceVi", "SetLayerVisibility"),
                _ => {}
            }
            Ok(reply)
        })();
        result.unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
}
struct Binder {
    manager: Arc<DisplayManager>,
}
impl Service for Binder {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 3).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let result = (|| -> Result<ServiceReply, ServiceFault> {
            let mut reply = ServiceReply::default();
            let id = word(c.data, 0)? as i32;
            let queue = self.manager.binder(id);
            let invalid_binder = |caller: &str| {
                log::error!(target: "SurfaceFlinger", "{caller}: Invalid binder id {id}");
            };
            match c.command_id {
                1 => {
                    word(c.data, 4)?;
                    word(c.data, 8)?;
                    if queue.is_none() {
                        invalid_binder("AdjustRefcount");
                    }
                }
                2 => {
                    if queue.is_none() {
                        invalid_binder("GetNativeHandle");
                    }
                    if word(c.data, 4)? != 0xf {
                        return Err(fault("native buffer queue event type is not implemented"));
                    }
                    let queue = queue.ok_or_else(|| fault("invalid binder ID"))?;
                    let handle = crate::receiving_host(c.host)?
                        .export_readable_event(queue.free_event())
                        .map_err(|_| fault("service handle table is full"))?;
                    reply.move_handles.push(handle);
                }
                0 | 3 => {
                    let code = word(c.data, 4)?;
                    word(c.data, 8)?;
                    let output = c.output_buffer(0);
                    let mut bytes = array_buffer(output.size)?;
                    if let Some(queue) = queue {
                        let input = c.input_buffer(0);
                        let mut data = span_buffer(input.size)?;
                        c.host
                            .read(input.address, &mut data)
                            .map_err(ServiceFault::Host)?;
                        let mut reader = Reader::new(&data)?;
                        let token = reader.token()?;
                        if token != "android.gui.IGraphicBufferProducer" {
                            log::error!(
                                target: "SurfaceFlinger",
                                "OnTransact: Invalid interface token {token} (expected: android.gui.IGraphicBufferProducer)"
                            );
                        } else {
                            let mut writer = Writer::default();
                            queue.transact(
                                code,
                                &mut reader,
                                &mut writer,
                                self.manager.no_vsync_capability,
                            )?;
                            if code == super::queue::QUEUE_BUFFER {
                                self.manager.nv.runtime().interrupt();
                            }
                            let result = writer.finish();
                            bytes
                                .get_mut(..result.len())
                                .ok_or_else(|| fault("parcel reply is too small"))?
                                .copy_from_slice(&result);
                        }
                    } else {
                        invalid_binder("OnTransact");
                    }
                    c.host
                        .write(output.address, &bytes)
                        .map_err(ServiceFault::Host)?;
                }
                _ => unreachable!(),
            }
            Ok(reply)
        })();
        result.unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
}
