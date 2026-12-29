//! Guest NFC interfaces and the retained tag owner used by host scans and AM.
mod crypto;
mod service;
mod storage;
#[cfg(test)]
mod tests;

use crate::{
    applet::{
        provider::Reply,
        seams::{AmiiboScan, AmiiboTags},
    },
    application::AccountStore,
};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::{ReadableEvent, WritableEvent};
pub use service::{MifareService, NfcService, NfpService, Permission, hle_factories};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, Weak, mpsc},
    thread,
    time::Duration,
};
use storage::TagStorage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DeviceState {
    Initialized = 0,
    SearchingForTag = 1,
    TagFound = 2,
    TagRemoved = 3,
    TagMounted = 4,
    Unavailable = 5,
    Finalized = 6,
}
struct Device {
    handle: u32,
    state: DeviceState,
    amiibo_id: String,
    random_uuid: bool,
    data: Option<Vec<u8>>,
    activate: Option<(ReadableEvent, WritableEvent)>,
    deactivate: Option<(ReadableEvent, WritableEvent)>,
}
impl Device {
    fn player_one(state: DeviceState) -> Self {
        Self {
            handle: 0,
            state,
            amiibo_id: String::new(),
            random_uuid: false,
            data: None,
            activate: None,
            deactivate: None,
        }
    }
}
struct Global {
    nfp: Vec<Device>,
    mifare: Vec<Device>,
    storage: TagStorage,
    cabinet: Option<Reply<AmiiboScan>>,
    watchers: Vec<Weak<Wake>>,
    settings: Option<(u64, Device)>,
    settings_serial: u64,
}
struct Inner {
    state: Mutex<Global>,
    accounts: Arc<AccountStore>,
    cabinet_completions: mpsc::Sender<(Reply<AmiiboScan>, Option<AmiiboScan>)>,
}
/// One boot-owned NFC state. All guest sessions, host scans and cabinet applets
/// must retain this owner instead of constructing separate device lists.
pub struct NfcState {
    inner: Arc<Inner>,
}
impl NfcState {
    /// Paths come from the runtime's existing application-data and key owners.
    pub fn new(
        base: &Path,
        retail_keys: PathBuf,
        accounts: Arc<AccountStore>,
    ) -> std::io::Result<Self> {
        let (cabinet_completions, receiver) =
            mpsc::channel::<(Reply<AmiiboScan>, Option<AmiiboScan>)>();
        thread::Builder::new()
            .name("nfc-cabinet".into())
            .spawn(move || {
                while let Ok((reply, scan)) = receiver.recv() {
                    if let Some(scan) = scan {
                        reply.send(scan);
                    } else {
                        drop(reply);
                    }
                }
            })?;
        Ok(Self {
            inner: Arc::new(Inner {
                state: Mutex::new(Global {
                    nfp: Vec::new(),
                    mifare: Vec::new(),
                    storage: TagStorage::new(base, retail_keys),
                    cabinet: None,
                    watchers: Vec::new(),
                    settings: None,
                    settings_serial: 0,
                }),
                accounts,
                cabinet_completions,
            }),
        })
    }
    pub fn has_amiibo_keys(&self) -> bool {
        self.inner.state.lock().unwrap().storage.has_keys()
    }
    pub fn validate_amiibo_file(path: &Path, key_path: &Path) -> std::io::Result<()> {
        let bytes = storage::read_figure(path)?;
        let keys = crypto::RetailKeys::from_bytes(&std::fs::read(key_path)?)?;
        keys.decrypt(&bytes)?;
        Ok(())
    }
    pub fn scan_settings(
        &self,
        target: u64,
        id: &str,
        file: Option<&Path>,
    ) -> Result<(), ServiceFault> {
        let mut state = self.inner.state.lock().unwrap();
        if state
            .settings
            .as_ref()
            .is_none_or(|(own, _)| *own != target)
        {
            return Err(native("Amiibo settings request ended"));
        }
        let figure = if let Some(path) = file {
            state.storage.read_bin(path).map_err(io_fault)?
        } else {
            if id.len() != 16 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return Err(native("Invalid Amiibo figure identifier"));
            }
            state.storage.input_bin = None;
            state.storage.application_bytes.clear();
            state.storage.nickname.clear();
            id.to_owned()
        };
        let (_, device) = state.settings.as_mut().expect("settings target");
        device.amiibo_id = figure;
        device.state = DeviceState::TagFound;
        Ok(())
    }
    pub fn settings_figure(&self, target: u64) -> Result<(String, String, bool), ServiceFault> {
        let state = self.inner.state.lock().unwrap();
        let (_, device) = state
            .settings
            .as_ref()
            .filter(|(own, device)| *own == target && device.state == DeviceState::TagFound)
            .ok_or_else(|| native("Amiibo settings has no figure"))?;
        let nickname = if state.storage.nickname.is_empty() {
            state
                .storage
                .nickname(&device.amiibo_id)
                .map_err(io_fault)?
        } else {
            state.storage.nickname.clone()
        };
        Ok((
            device.amiibo_id.clone(),
            nickname,
            state.storage.has_backup(&device.amiibo_id),
        ))
    }
    pub fn searching_for_amiibo(&self) -> Option<usize> {
        self.inner
            .state
            .lock()
            .unwrap()
            .nfp
            .iter()
            .position(|d| d.state == DeviceState::SearchingForTag)
    }
    pub fn searching_for_mifare(&self) -> Option<usize> {
        self.inner
            .state
            .lock()
            .unwrap()
            .mifare
            .iter()
            .position(|d| d.state == DeviceState::SearchingForTag)
    }
    pub fn scan_amiibo(
        &self,
        index: usize,
        id: &str,
        random_uuid: bool,
    ) -> Result<(), ServiceFault> {
        let found = {
            let mut state = self.inner.state.lock().unwrap();
            // Clear the bin path only when unread bin application bytes remain.
            if !state.storage.application_bytes.is_empty() {
                state.storage.application_bytes.clear();
                state.storage.input_bin = None;
            }
            let device = state
                .nfp
                .get_mut(index)
                .ok_or_else(|| native("NFP device index out of range"))?;
            if device.state != DeviceState::SearchingForTag {
                return Ok(());
            }
            device.state = DeviceState::TagFound;
            device.amiibo_id = id.to_owned();
            device.random_uuid = random_uuid;
            wake_watchers(&mut state);
            state.cabinet.take()
        };
        if let Some(found) = found {
            found.send(AmiiboScan::Found(id.to_owned()));
        }
        Ok(())
    }
    pub fn scan_amiibo_bin(&self, path: &Path) -> Result<(), ServiceFault> {
        let (id, found) = {
            let mut state = self.inner.state.lock().unwrap();
            let id = state.storage.read_bin(path).map_err(io_fault)?;
            if let Some(device) = state
                .nfp
                .iter_mut()
                .find(|d| d.state == DeviceState::SearchingForTag)
            {
                device.state = DeviceState::TagFound;
                device.amiibo_id = id.clone();
                device.random_uuid = false;
                wake_watchers(&mut state);
                (id, state.cabinet.take())
            } else {
                (id, None)
            }
        };
        if let Some(found) = found {
            found.send(AmiiboScan::Found(id));
        }
        Ok(())
    }
    pub fn scan_mifare(&self, index: usize, bytes: Vec<u8>) -> Result<(), ServiceFault> {
        let mut state = self.inner.state.lock().unwrap();
        let device = state
            .mifare
            .get_mut(index)
            .ok_or_else(|| native("Mifare device index out of range"))?;
        if device.state == DeviceState::SearchingForTag {
            device.state = DeviceState::TagFound;
            device.data = Some(bytes);
            wake_watchers(&mut state);
        }
        Ok(())
    }
}
impl AmiiboTags for NfcState {
    fn open_settings(&self) -> Result<u64, ServiceFault> {
        let mut state = self.inner.state.lock().unwrap();
        state.settings_serial += 1;
        let id = state.settings_serial;
        state.settings = Some((id, Device::player_one(DeviceState::SearchingForTag)));
        Ok(id)
    }
    fn complete_settings(
        &self,
        target: u64,
        operation: crate::applet::provider::AmiiboOperation,
        figure: &str,
        nickname: Option<&str>,
    ) -> Result<Vec<u8>, ServiceFault> {
        let mut state = self.inner.state.lock().unwrap();
        let (_, device) = state
            .settings
            .as_ref()
            .filter(|(own, device)| *own == target && device.state == DeviceState::TagFound)
            .ok_or_else(|| native("Amiibo settings has no figure"))?;
        let id = device.amiibo_id.clone();
        if id != figure {
            log::warn!(target: "ServiceNfp", "Amiibo settings answered for {figure}, target holds {id}");
        }
        let uuid = state.storage.uuid(&id, false).map_err(io_fault)?;
        let owner = self
            .inner
            .accounts
            .last_opened_name()
            .flatten()
            .unwrap_or_default();
        let nickname = nickname.map(crate::applet::provider::AmiiboSettingsRequest::clamp_nickname);
        state
            .storage
            .edit_settings(&id, operation, nickname.as_deref(), &owner)
            .map_err(io_fault)?;
        let mut output = vec![0; 0x188];
        output[0] = if operation == crate::applet::provider::AmiiboOperation::NicknameAndOwner {
            6
        } else {
            2
        };
        let copied = uuid.len().min(10);
        output[12..12 + copied].copy_from_slice(&uuid[..copied]);
        output[12 + 10] = uuid.len() as u8;
        output[12 + 32..12 + 36].copy_from_slice(&u32::MAX.to_le_bytes());
        output[12 + 36..12 + 40].copy_from_slice(&u32::MAX.to_le_bytes());
        if output[0] == 6 {
            let info = state.storage.register_info(&id, &owner).map_err(io_fault)?;
            output[12 + 0x58..12 + 0x158].copy_from_slice(&info);
        }
        Ok(output)
    }
    fn close_settings(&self, target: u64) {
        let mut state = self.inner.state.lock().unwrap();
        if state
            .settings
            .as_ref()
            .is_some_and(|(own, _)| *own == target)
        {
            state.settings = None;
        }
    }
    fn begin_search(&self, found: Reply<AmiiboScan>) -> Result<(), ServiceFault> {
        let (old, existing) = {
            let mut state = self.inner.state.lock().unwrap();
            state
                .nfp
                .push(Device::player_one(DeviceState::SearchingForTag));
            let old = state.cabinet.replace(found);
            let existing = state
                .nfp
                .iter()
                .rfind(|d| d.state == DeviceState::TagFound)
                .map(|d| d.amiibo_id.clone());
            let existing = existing.map(|id| (state.cabinet.take().unwrap(), id));
            (old, existing)
        };
        // AM holds its applet session lock during begin_search. Even replacing
        // an abandoned request must complete on another thread.
        if let Some(old) = old {
            self.inner
                .cabinet_completions
                .send((old, None))
                .map_err(|_| native("cabinet completion worker closed"))?;
        }
        if let Some((reply, id)) = existing {
            self.inner
                .cabinet_completions
                .send((reply, Some(AmiiboScan::Found(id))))
                .map_err(|_| native("cabinet completion worker closed"))?;
        }
        Ok(())
    }
    fn update_nickname(&self, id: &str, nickname: &str) -> Result<(), ServiceFault> {
        self.inner
            .state
            .lock()
            .unwrap()
            .storage
            .update_nickname(id, nickname)
            .map_err(io_fault)
    }
    fn end_search(&self) -> Result<(), ServiceFault> {
        let old = {
            let mut state = self.inner.state.lock().unwrap();
            if state.nfp.is_empty() {
                return Err(native("cabinet NFP device list is empty"));
            }
            state.nfp.remove(0);
            state.cabinet.take()
        };
        drop(old);
        Ok(())
    }
}
fn io_fault(error: std::io::Error) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
fn native(message: &str) -> ServiceFault {
    io_fault(std::io::Error::other(message.to_owned()))
}

#[derive(Default)]
struct WakeState {
    stopped: bool,
    notified: bool,
}
#[derive(Default)]
struct Wake {
    state: Mutex<WakeState>,
    changed: Condvar,
}
impl Wake {
    fn notify(&self) {
        self.state.lock().unwrap().notified = true;
        self.changed.notify_one();
    }
    fn wait(&self, timeout: Option<Duration>) -> bool {
        if let Some(timeout) = timeout {
            // Cancellation does not shorten the current scan delay.
            thread::sleep(timeout);
            return !self.state.lock().unwrap().stopped;
        }
        let mut state = self.state.lock().unwrap();
        state = self
            .changed
            .wait_while(state, |s| !s.stopped && !s.notified)
            .unwrap();
        state.notified = false;
        !state.stopped
    }
}
fn wake_watchers(state: &mut Global) {
    state.watchers.retain(|watcher| {
        if let Some(wake) = watcher.upgrade() {
            wake.notify();
            true
        } else {
            false
        }
    });
}
/// Wait for host scans and pulse events every 125 ms while a tag remains found.
struct DetectionTask {
    wake: Arc<Wake>,
}
impl DetectionTask {
    fn start(inner: &Arc<Inner>, mifare: bool) -> std::io::Result<Self> {
        let wake = Arc::new(Wake::default());
        inner
            .state
            .lock()
            .unwrap()
            .watchers
            .push(Arc::downgrade(&wake));
        let owner = Arc::downgrade(inner);
        let worker_wake = wake.clone();
        thread::Builder::new()
            .name("nfc-detection".into())
            .spawn(move || {
                loop {
                    if worker_wake.state.lock().unwrap().stopped {
                        break;
                    }
                    let Some(inner) = owner.upgrade() else {
                        break;
                    };
                    let index = {
                        let state = inner.state.lock().unwrap();
                        let devices = if mifare { &state.mifare } else { &state.nfp };
                        if let Some((index, device)) = devices
                            .iter()
                            .enumerate()
                            .find(|(_, d)| d.state == DeviceState::TagFound)
                        {
                            let Some((_, activate)) = &device.activate else {
                                break;
                            };
                            activate.signal();
                            Some(index)
                        } else {
                            None
                        }
                    };
                    drop(inner);
                    if let Some(index) = index {
                        let running = worker_wake.wait(Some(Duration::from_millis(125)));
                        if !mifare {
                            let Some(inner) = owner.upgrade() else {
                                break;
                            };
                            let state = inner.state.lock().unwrap();
                            let Some(event) =
                                state.nfp.get(index).and_then(|d| d.deactivate.as_ref())
                            else {
                                break;
                            };
                            event.1.signal();
                        }
                        if !running {
                            break;
                        }
                    } else if !worker_wake.wait(None) {
                        break;
                    }
                }
            })?;
        Ok(Self { wake })
    }
}
impl Drop for DetectionTask {
    fn drop(&mut self) {
        self.wake.state.lock().unwrap().stopped = true;
        self.wake.changed.notify_one();
    }
}
