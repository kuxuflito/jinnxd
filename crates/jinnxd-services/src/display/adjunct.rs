//! Clock requests and VR backlight state have no native clock or brightness effect.
use super::parcel::word;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply};
use jinnxd_kernel::service_host::{HostedOptions, ServiceStorage, SessionFactory};
use std::sync::{Arc, Mutex};
#[derive(Default)]
pub struct Backlight {
    state: Mutex<(bool, f32)>,
}
impl crate::applet::seams::Backlight for Backlight {
    fn set_vr_mode(&self, enabled: bool) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.state.lock().unwrap().0 = enabled;
        Ok(())
    }
}
impl Service for Backlight {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p != Protocol::Cmif {
            return None;
        }
        let size = match id {
            17 => 8,
            18 => 4,
            19 | 21 => 12,
            20 | 22 | 25..=28 => 0,
            24 => 4,
            _ => return None,
        };
        Some(CommandSpec {
            input_size: Some(size),
            ..Default::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut r = ServiceReply::default();
        let mut state = self.state.lock().unwrap();
        match c.command_id {
            18 => r.data.extend(0f32.to_le_bytes()),
            20 | 22 => r.data.extend([0; 12]),
            24 => {
                let value = f32::from_bits(word(c.data, 0).unwrap());
                state.1 = if value.is_finite() { value } else { 0.0 };
            }
            25 => r.data.extend(state.1.to_le_bytes()),
            26 => state.0 = true,
            27 => state.0 = false,
            28 => r.data.push(u8::from(state.0)),
            _ => {}
        }
        r
    }
}
struct ClockRequest {
    id: u32,
    module: u32,
    rate: u32,
    _auto_clear: bool,
    _timeout: u32,
}
struct Requests {
    next: u32,
    entries: Vec<ClockRequest>,
}
impl Default for Requests {
    fn default() -> Self {
        Self {
            next: 1,
            entries: Vec::new(),
        }
    }
}
#[derive(Default)]
pub struct ClockRequests {
    requests: Mutex<Requests>,
}
impl Requests {
    fn add(&mut self, module: u32, auto_clear: bool) -> u32 {
        let id = self.next;
        self.next = self.next.wrapping_add(1);
        self.entries.push(ClockRequest {
            id,
            module,
            rate: 0,
            _auto_clear: auto_clear,
            _timeout: u32::MAX,
        });
        id
    }
    fn actual(&self, module: u32) -> u32 {
        self.entries
            .iter()
            .filter(|r| r.module == module)
            .map(|r| r.rate)
            .max()
            .unwrap_or(0)
    }
}
fn module_name(module: u32) -> String {
    const NAMES: [&str; 9] = [
        "Cpu", "Gpu", "Emc", "SysBus", "MSelect", "NvDec", "NvEnc", "NvJpg", "Test",
    ];
    NAMES
        .get(module as usize)
        .map_or_else(|| module.to_string(), |name| (*name).to_owned())
}
impl Service for ClockRequests {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        let size = match id {
            0 | 2 | 4 | 6 => 12,
            1 | 3 | 5 | 7 => 4,
            _ => return None,
        };
        (p == Protocol::Cmif).then_some(CommandSpec {
            input_size: Some(size),
            ..Default::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let key = word(c.data, 0).unwrap();
        let mut q = self.requests.lock().unwrap();
        let mut reply = ServiceReply::default();
        match c.command_id {
            0 | 4 => {
                let _priority = word(c.data, 4).unwrap();
                let auto_clear = word(c.data, 8).unwrap() != 0;
                let id = q.add(key, auto_clear);
                if c.command_id == 4 {
                    reply.data.extend(id.to_le_bytes());
                }
                crate::msg!(
                    log::Level::Info,
                    "ServiceMm",
                    "Initialized module={} requestId={id} autoClearEvent={}",
                    module_name(key),
                    crate::log_bool(auto_clear)
                );
            }
            1 | 5 => {
                if let Some(i) = q.entries.iter().position(|r| {
                    if c.command_id == 1 {
                        r.module == key
                    } else {
                        r.id == key
                    }
                }) {
                    q.entries.remove(i);
                }
                if c.command_id == 1 {
                    crate::msg!(
                        log::Level::Info,
                        "ServiceMm",
                        "Finalized module={}",
                        module_name(key)
                    );
                } else {
                    crate::msg!(log::Level::Info, "ServiceMm", "Finalized requestId={key}");
                }
            }
            2 | 6 => {
                let mut i = q.entries.iter().position(|r| {
                    if c.command_id == 2 {
                        r.module == key
                    } else {
                        r.id == key
                    }
                });
                if i.is_none() && c.command_id == 2 {
                    q.add(key, false);
                    i = Some(q.entries.len() - 1);
                }
                let rate = word(c.data, 4).unwrap();
                let timeout = word(c.data, 8).unwrap();
                let mut module = None;
                let mut actual = 0;
                if let Some(i) = i {
                    q.entries[i].rate = if (rate as i32) <= 0 { 0 } else { rate };
                    q.entries[i]._timeout = timeout;
                    module = Some(q.entries[i].module);
                    actual = q.actual(q.entries[i].module);
                }
                if c.command_id == 2 {
                    crate::msg!(
                        log::Level::Trace,
                        "ServiceMm",
                        "SetAndWait module={} requested={rate} actual={actual} timeout={timeout}",
                        module_name(key)
                    );
                } else {
                    crate::msg!(
                        log::Level::Trace,
                        "ServiceMm",
                        "SetAndWait requestId={key} module={} requested={rate} actual={actual} timeout={timeout}",
                        module.map_or_else(|| "<missing>".to_owned(), module_name)
                    );
                }
            }
            3 => {
                let actual = q.actual(key);
                reply.data.extend(actual.to_le_bytes());
                crate::msg!(
                    log::Level::Trace,
                    "ServiceMm",
                    "Get module={} actual={actual}",
                    module_name(key)
                );
            }
            7 => {
                let module = q.entries.iter().find(|r| r.id == key).map(|r| r.module);
                let actual = module.map(|module| q.actual(module)).unwrap_or(0);
                reply.data.extend(actual.to_le_bytes());
                crate::msg!(
                    log::Level::Trace,
                    "ServiceMm",
                    "Get requestId={key} module={} actual={actual}",
                    module.map_or_else(|| "<missing>".to_owned(), module_name)
                );
            }
            _ => unreachable!(),
        }
        reply
    }
}
pub fn horizon_registration(
    name: &str,
    pointer_address: u64,
    object: jinnxd_ipc::ServiceObject,
) -> (
    HostedOptions,
    Vec<(jinnxd_ipc::sm::ServiceName, i32, SessionFactory)>,
) {
    let sessions = if name == "lbl" { 5 } else { 40 };
    let options = HostedOptions {
        storage: ServiceStorage::Horizon {
            pointer_address,
            pointer_size: 0,
            max_sessions: sessions as usize,
        },
        domain_entries: 0,
        max_domains: 0,
        ignore_missing: false,
    };
    (
        options,
        vec![(
            jinnxd_ipc::sm::ServiceName::decode(name.as_bytes()).unwrap(),
            sessions,
            Arc::new(move || object.clone()),
        )],
    )
}
