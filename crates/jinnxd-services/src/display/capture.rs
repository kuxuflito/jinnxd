//! Guest album saves are independent of the host's screenshot command.
use super::parcel::{fault, span_buffer, word};
use crate::applet::seams::Capture;
use chrono::{Datelike, Timelike};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
const PIXEL_BYTES: usize = 1280 * 720 * 4;
const fn error(description: u32) -> u32 {
    description << 9 | 206
}
fn input64(c: &RequestContext<'_>, offset: usize) -> Result<u64, ServiceFault> {
    crate::application::wire::input_u64(c, offset)
}
pub struct AlbumManager {
    sd_card: PathBuf,
    shim_version: Mutex<u32>,
    save: Mutex<()>,
    programs: Arc<crate::filesystem::LoadedPrograms>,
    host_capture: Arc<dyn Capture>,
}
impl AlbumManager {
    pub fn new(
        sd_card: PathBuf,
        programs: Arc<crate::filesystem::LoadedPrograms>,
        host_capture: Arc<dyn Capture>,
    ) -> Arc<Self> {
        Arc::new(Self {
            sd_card,
            shim_version: Mutex::new(0),
            save: Mutex::new(()),
            programs,
            host_capture,
        })
    }
    fn shim(&self, version: u64) -> u32 {
        let mut current = self.shim_version.lock().unwrap();
        if version == 0 {
            error(8)
        } else if version == *current as u64 {
            0
        } else if *current != 0 {
            error(7)
        } else if version == 1 {
            *current = 1;
            0
        } else {
            error(8)
        }
    }
    fn save_at(
        &self,
        rgba: &[u8],
        title: u64,
        now: chrono::DateTime<chrono::Local>,
    ) -> Result<([u8; 32], PathBuf), ServiceFault> {
        let _save = self.save.lock().unwrap();
        let mut entry = [0; 32];
        entry[..8].copy_from_slice(&32u64.to_le_bytes());
        entry[8..16].copy_from_slice(&title.to_le_bytes());
        entry[16..18].copy_from_slice(&(now.year() as u16).to_le_bytes());
        entry[18..23].copy_from_slice(&[
            now.month() as u8,
            now.day() as u8,
            now.hour() as u8,
            now.minute() as u8,
            now.second() as u8,
        ]);
        entry[24] = 1;
        entry[31] = 1;
        let hash = Sha256::digest(title.to_le_bytes())[..16]
            .iter()
            .map(|b| format!("{b:02X}"))
            .collect::<String>();
        let directory = self
            .sd_card
            .join("Nintendo/Album")
            .join(format!("{:04}", now.year()))
            .join(format!("{:02}", now.month()))
            .join(format!("{:02}", now.day()));
        std::fs::create_dir_all(&directory).map_err(|e| ServiceFault::Native(Box::new(e)))?;
        let path = loop {
            let candidate = directory.join(format!(
                "{}{:02}-{hash}.jpg",
                now.format("%Y%m%d%H%M%S"),
                entry[23]
            ));
            if !candidate.exists() {
                break candidate;
            }
            entry[23] = entry[23].wrapping_add(1);
        };
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        jpeg_encoder::Encoder::new(file, 80)
            .encode(
                &rgba[..PIXEL_BYTES],
                1280,
                720,
                jpeg_encoder::ColorType::Rgba,
            )
            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        Ok((entry, path))
    }
    pub fn service(self: &Arc<Self>, kind: AlbumServiceKind) -> jinnxd_ipc::ServiceObject {
        Arc::new(AlbumService {
            manager: self.clone(),
            kind,
        })
    }
    pub fn sd_card_path(&self) -> &Path {
        &self.sd_card
    }
    pub fn registrations(
        self: &Arc<Self>,
    ) -> Vec<(
        jinnxd_ipc::sm::ServiceName,
        jinnxd_kernel::service_host::SmServiceFactory,
    )> {
        [
            ("caps:u", AlbumServiceKind::Application),
            ("caps:c", AlbumServiceKind::Control),
            ("caps:su", AlbumServiceKind::ScreenshotApplication),
            ("caps:a", AlbumServiceKind::Empty),
            ("caps:ss", AlbumServiceKind::Empty),
            ("caps:sc", AlbumServiceKind::Empty),
            ("grc:c", AlbumServiceKind::Empty),
            ("grc:d", AlbumServiceKind::Empty),
        ]
        .into_iter()
        .map(|(name, kind)| {
            let manager = self.clone();
            let factory: jinnxd_kernel::service_host::SmServiceFactory = Arc::new(move |_| {
                Ok(jinnxd_kernel::service_host::HostedService {
                    object: manager.service(kind),
                    server: None,
                })
            });
            (
                jinnxd_ipc::sm::ServiceName::decode(name.as_bytes()).unwrap(),
                factory,
            )
        })
        .collect()
    }
}
impl Capture for AlbumManager {
    fn take_screenshot(&self) -> Result<(), ServiceFault> {
        self.host_capture.take_screenshot()
    }
}
fn log_screenshot_size(size: u64) {
    crate::msg!(
        log::Level::Warn,
        "ServiceCaps",
        "Invalid screenshot buffer size 0x{size:X}; expected at least 0x{PIXEL_BYTES:X}."
    );
}
#[derive(Clone, Copy)]
pub enum AlbumServiceKind {
    Application,
    Control,
    ScreenshotApplication,
    Empty,
}
struct AlbumService {
    manager: Arc<AlbumManager>,
    kind: AlbumServiceKind,
}
impl Service for AlbumService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif
            && match self.kind {
                AlbumServiceKind::Application => matches!(id, 32 | 102 | 142),
                AlbumServiceKind::Control => id == 33,
                AlbumServiceKind::ScreenshotApplication => matches!(id, 32 | 203 | 205 | 210),
                AlbumServiceKind::Empty => false,
            })
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let result = (|| -> Result<ServiceReply, ServiceFault> {
            let mut reply = ServiceReply::default();
            match c.command_id {
                32 | 33 => {
                    let version = input64(c, 0)?;
                    input64(c, 8)?;
                    reply.result = self.manager.shim(version);
                }
                102 | 142 => {
                    let content = u16::from_le_bytes(crate::application::wire::input(c, 0)?) as u8;
                    let start_time = input64(c, 2)?;
                    let end_time = input64(c, 10)?;
                    crate::application::wire::input::<2>(c, 18)?;
                    let applet_resource_user_id = input64(c, 20)?;
                    let output = c.output_buffer(0);
                    crate::fill_with_zeros(c.host, output.address, output.size as i32)?;
                    if content > 3 || content == 2 {
                        reply.result = error(14);
                    }
                    let content_type = match content {
                        0 => "Screenshot".to_owned(),
                        1 => "Movie".to_owned(),
                        2 => "ExtraMovie".to_owned(),
                        3 => "Unknown".to_owned(),
                        other => other.to_string(),
                    };
                    crate::stub!(
                        class "ServiceCaps",
                        "GetAlbumFileList",
                        "contentType" = content_type,
                        "startTime" = start_time,
                        "endTime" = end_time,
                        "appletResourceUserId" = applet_resource_user_id,
                    );
                    reply.data.extend(0u64.to_le_bytes());
                }
                203 | 205 | 210 => {
                    crate::application::wire::input::<64>(c, 0)?;
                    word(c.data, 64)?;
                    let applet_resource_user_id = input64(c, 68)?;
                    if c.command_id != 210 {
                        input64(c, 76)?;
                    }
                    let extra = if c.command_id == 203 {
                        None
                    } else {
                        Some(c.input_buffer(0))
                    };
                    let screenshot = c.input_buffer(usize::from(extra.is_some()));
                    if let Some(extra) = extra
                        && extra.size != if c.command_id == 205 { 0x404 } else { 0x88 }
                    {
                        if c.command_id == 205 {
                            crate::msg!(
                                log::Level::Warn,
                                "ServiceCaps",
                                "Invalid ApplicationData size 0x{:X}; expected 0x404.",
                                extra.size
                            );
                        } else {
                            crate::msg!(
                                log::Level::Warn,
                                "ServiceCaps",
                                "Invalid UserIdList size 0x{:X}; expected 0x88.",
                                extra.size
                            );
                        }
                        reply.result = error(2);
                        return Ok(reply);
                    }
                    if screenshot.size < PIXEL_BYTES as u64 {
                        log_screenshot_size(screenshot.size);
                        reply.result = error(142);
                        return Ok(reply);
                    }
                    if let Some(extra) = extra {
                        let mut bytes = span_buffer(extra.size)?;
                        c.host
                            .read(extra.address, &mut bytes)
                            .map_err(ServiceFault::Host)?;
                    }
                    let mut rgba = span_buffer(screenshot.size)?;
                    crate::receiving_host(c.host)?.read_tracked(screenshot.address, &mut rgba)?;
                    let pid = c
                        .message
                        .pid()
                        .unwrap_or(crate::receiving_host(c.host)?.process_id());
                    // Resolve the title before logging the screenshot request.
                    if let Some(program) = self.manager.programs.get(pid) {
                        crate::stub!(
                            class "ServiceCaps",
                            "SaveScreenShot",
                            "appletResourceUserId" = applet_resource_user_id,
                            "titleId" = program.program_id,
                            "screenshotDataLength" = rgba.len(),
                        );
                    }
                    if rgba.len() < PIXEL_BYTES {
                        if !rgba.is_empty() {
                            log_screenshot_size(rgba.len() as u64);
                        }
                        reply.result = error(142);
                        reply.data.extend([0; 32]);
                        return Ok(reply);
                    }
                    let program = self
                        .manager
                        .programs
                        .get(pid)
                        .ok_or_else(|| fault("capture application metadata is unavailable"))?;
                    let (entry, _) =
                        self.manager
                            .save_at(&rgba, program.program_id, chrono::Local::now())?;
                    reply.data.extend(entry);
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
