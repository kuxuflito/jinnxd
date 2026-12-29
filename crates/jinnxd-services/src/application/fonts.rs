//! Shared fonts loaded lazily into the kernel's boot font memory.
use super::wire;
use crate::filesystem::ContentAccess;
use jinnxd_catalog::{StorageId, font_title};
use jinnxd_content::{GuestTarget, nca::NcaContentType};
use jinnxd_filesystem::{File, OpenMode};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{MemoryPages, Permission, SharedMemory};
use std::{
    borrow::Cow,
    sync::{Arc, Mutex},
};
/// The alignment of each font in the built-in font memory, and its smallest size: one page.
const BUILTIN_FONT_ALIGNMENT: u32 = 0x1000;
const NAMES: [&str; 6] = [
    "FontStandard",
    "FontChineseSimplified",
    "FontExtendedChineseSimplified",
    "FontChineseTraditional",
    "FontKorean",
    "FontNintendoExtended",
];
#[derive(Clone, Copy)]
struct FontInfo {
    offset: u32,
    size: u32,
}
#[derive(Clone)]
struct BuiltInFonts {
    memory: Arc<SharedMemory>,
    regions: [FontInfo; 6],
    size: u32,
}
pub struct FontStore {
    content: Arc<ContentAccess>,
    memory: Arc<SharedMemory>,
    data: Mutex<Option<[FontInfo; 6]>>,
    builtin: Mutex<Option<BuiltInFonts>>,
}
impl FontStore {
    pub fn new(content: Arc<ContentAccess>, memory: Arc<SharedMemory>) -> Self {
        Self {
            content,
            memory,
            data: Mutex::new(None),
            builtin: Mutex::new(None),
        }
    }
    fn ensure(&self) -> Result<(), ServiceFault> {
        let mut fonts = self.data.lock().unwrap();
        if fonts.is_some() {
            return Ok(());
        }
        self.memory
            .fill(0)
            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        let mut offset = 0u32;
        let mut info = Vec::with_capacity(6);
        for name in NAMES {
            let payload = self.payload(name)?;
            let size = payload.len() as u32;
            info.push(FontInfo { offset, size });
            let pages = &*self.memory;
            let capacity = pages.pages().size();
            pages
                .write(u64::from(offset), &0x18029a7fu32.to_le_bytes())
                .map_err(|e| ServiceFault::Native(Box::new(e)))?;
            pages
                .write(u64::from(offset) + 4, &(size ^ 0x49621806).to_be_bytes())
                .map_err(|e| ServiceFault::Native(Box::new(e)))?;
            offset = offset.wrapping_add(8);
            let start = u64::from(offset);
            if start + payload.len() as u64 > capacity {
                // Preserve the bytes stored before the first out-of-range byte.
                let prefix = capacity.saturating_sub(start) as usize;
                pages
                    .write(start, &payload[..prefix])
                    .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                pages
                    .write(start + prefix as u64, &payload[prefix..prefix + 1])
                    .map_err(|e| ServiceFault::Native(Box::new(e)))?;
            } else {
                pages
                    .write(start, &payload)
                    .map_err(|e| ServiceFault::Native(Box::new(e)))?;
            }
            offset = offset.wrapping_add(size);
        }
        *fonts = Some(info.try_into().unwrap_or_else(|_| unreachable!()));
        // Publish the dictionary before checking the aggregate font memory limit.
        if offset > 0x1100000 {
            return Err(wire::native("shared fonts exceed font memory limit"));
        }
        Ok(())
    }
    fn payload(&self, name: &str) -> Result<Cow<'static, [u8]>, ServiceFault> {
        let (title, filename) = font_title(name).unwrap();
        let filesystem =
            self.content
                .open_filesystem(title, StorageId::System, NcaContentType::Data)?;
        let Some(filesystem) = filesystem else {
            let payload: &'static [u8] = match name {
                "FontStandard" => include_bytes!("../../../../assets/fonts/standard.ttf"),
                "FontKorean" => include_bytes!("../../../../assets/fonts/korean.ttf"),
                "FontChineseSimplified" => {
                    include_bytes!("../../../../assets/fonts/chinese-simplified.ttf")
                }
                "FontExtendedChineseSimplified" => {
                    include_bytes!("../../../../assets/fonts/chinese-simplified-extended.ttf")
                }
                "FontChineseTraditional" => {
                    include_bytes!("../../../../assets/fonts/chinese-traditional.ttf")
                }
                "FontNintendoExtended" => include_bytes!("../../../../assets/fonts/extended.ttf"),
                _ => unreachable!("unknown shared font identity"),
            };
            return Ok(Cow::Borrowed(payload));
        };
        let file = filesystem
            .open_file(&format!("/{filename}"), OpenMode::READ)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        decrypt(file.as_ref()).map(Cow::Owned)
    }
    fn info(&self, index: u32) -> Result<FontInfo, ServiceFault> {
        self.ensure()?;
        self.data
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .get(index as usize)
            .copied()
            .ok_or_else(|| wire::native("shared font index missing"))
    }
    fn builtin(&self) -> Result<BuiltInFonts, ServiceFault> {
        let mut builtin = self.builtin.lock().unwrap();
        if let Some(existing) = builtin.as_ref() {
            return Ok(existing.clone());
        }
        self.ensure()?;
        let source = self.data.lock().unwrap().unwrap();
        let mut regions = [FontInfo { offset: 0, size: 0 }; 6];
        let mut offset = 0u32;
        for (dst, src) in regions.iter_mut().zip(source) {
            *dst = FontInfo {
                offset,
                size: src.size,
            };
            offset = offset
                .checked_add(src.size)
                .and_then(|end| end.checked_next_multiple_of(BUILTIN_FONT_ALIGNMENT))
                .ok_or_else(|| wire::native("built-in fonts exceed 32-bit size"))?;
        }
        let size = offset.max(BUILTIN_FONT_ALIGNMENT);
        let pages =
            MemoryPages::new(u64::from(size)).map_err(|e| ServiceFault::Native(Box::new(e)))?;
        let memory = Arc::new(SharedMemory::new(
            pages,
            0,
            Permission::None,
            Permission::Read,
        ));
        let mut buffer = Vec::new();
        for (dst, src) in regions.into_iter().zip(source) {
            if src.size == 0 {
                continue;
            }
            buffer.resize(src.size as usize, 0);
            self.memory
                .pages()
                .read(u64::from(src.offset) + 8, &mut buffer)
                .map_err(|e| ServiceFault::Native(Box::new(e)))?;
            memory
                .pages()
                .write(u64::from(dst.offset), &buffer)
                .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        }
        let built = BuiltInFonts {
            memory,
            regions,
            size,
        };
        *builtin = Some(built.clone());
        Ok(built)
    }
}
fn word(file: &dyn File, position: i64) -> Result<u32, ServiceFault> {
    let mut bytes = [0; 4];
    let read = file
        .read(position, &mut bytes)
        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
    if read != 4 {
        return Err(ServiceFault::Native(Box::new(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "truncated BFTTF word",
        ))));
    }
    Ok(u32::from_le_bytes(bytes))
}
fn decrypt(file: &dyn File) -> Result<Vec<u8>, ServiceFault> {
    if word(file, 0)? ^ 0x06186249 != 0x18029a7f {
        return Err(wire::native("invalid BFTTF magic"));
    }
    let size = i64::try_from(file.size().map_err(|e| ServiceFault::Native(Box::new(e)))?)
        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
    let words = (size - 8) / 4;
    let mut data = Vec::new();
    for index in 0..words {
        let word = word(file, 8 + index * 4)? ^ 0x06186249;
        data.try_reserve(4)
            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        data.extend(word.to_le_bytes());
    }
    Ok(data)
}
pub struct SharedFontService {
    store: Arc<FontStore>,
    target: GuestTarget,
    handle: Mutex<u32>,
    builtin_handle: Mutex<u32>,
}
impl SharedFontService {
    pub fn new(store: Arc<FontStore>, target: GuestTarget) -> Self {
        Self {
            store,
            target,
            handle: Mutex::new(0),
            builtin_handle: Mutex::new(0),
        }
    }
    fn cached_memory_handle(
        slot: &Mutex<u32>,
        host: &mut dyn jinnxd_ipc::ServiceHost,
        memory: Arc<SharedMemory>,
    ) -> Result<u32, ServiceFault> {
        let mut handle = slot.lock().unwrap();
        if *handle == 0 {
            *handle = crate::receiving_host(host)?
                .export_shared_memory(memory)
                .map_err(|_| wire::native("service handle table is full"))?;
        }
        Ok(*handle)
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 | 1 => {
                wire::input::<4>(c, 0)?;
                if c.command_id == 1 {
                    wire::data(1i32.to_le_bytes())
                } else {
                    ServiceReply::default()
                }
            }
            2 | 3 => {
                let index = u32::from_le_bytes(wire::input(c, 0)?);
                let info = self.store.info(index)?;
                wire::data(
                    if c.command_id == 2 {
                        info.size
                    } else {
                        info.offset + 8
                    }
                    .to_le_bytes(),
                )
            }
            4 => {
                self.store.ensure()?;
                let handle =
                    Self::cached_memory_handle(&self.handle, c.host, self.store.memory.clone())?;
                ServiceReply {
                    copy_handles: vec![handle],
                    ..ServiceReply::default()
                }
            }
            5 | 6 => {
                wire::input::<8>(c, 0)?;
                let mut count = 0u32;
                for index in 0..6u32 {
                    let types = wire::receive_alias(c, 0)?;
                    let offsets = wire::receive_alias(c, 1)?;
                    let sizes = wire::receive_alias(c, 2)?;
                    let offset = index * 4;
                    if [types, offsets, sizes]
                        .iter()
                        .any(|r| offset + 4 > r.size as u32)
                    {
                        break;
                    }
                    c.host
                        .write(types.address + u64::from(offset), &index.to_le_bytes())
                        .map_err(ServiceFault::Host)?;
                    let info = self.store.info(index)?;
                    c.host
                        .write(
                            offsets.address + u64::from(offset),
                            &(info.offset + 8).to_le_bytes(),
                        )
                        .map_err(ServiceFault::Host)?;
                    let info = self.store.info(index)?;
                    c.host
                        .write(sizes.address + u64::from(offset), &info.size.to_le_bytes())
                        .map_err(ServiceFault::Host)?;
                    count += 1;
                }
                let mut data = 1i32.to_le_bytes().to_vec();
                data.extend(count.to_le_bytes());
                wire::data(data)
            }
            2000 => {
                let builtin = self.store.builtin()?;
                let handle =
                    Self::cached_memory_handle(&self.builtin_handle, c.host, builtin.memory)?;
                ServiceReply {
                    data: builtin.size.to_le_bytes().to_vec(),
                    copy_handles: vec![handle],
                    ..ServiceReply::default()
                }
            }
            2010 => {
                // What the flag selects is not known; the reply does not depend on it.
                let [font_type, _flag] = wire::input::<2>(c, 0)?;
                let builtin = self.store.builtin()?;
                let mut data = [0u8; 16];
                // Which font each type names is not known; the types take the Switch 1
                // shared-font order.
                if let Some(info) = builtin.regions.get(usize::from(font_type)) {
                    // The client copies byte 4 and bit 0 of byte 5 into its font data unchecked;
                    // their meaning is not known, and bytes 4 to 7 hold zero.
                    data[..4].copy_from_slice(&1u32.to_le_bytes());
                    data[8..12].copy_from_slice(&info.offset.to_le_bytes());
                    data[12..16].copy_from_slice(&info.size.to_le_bytes());
                }
                wire::data(data)
            }
            _ => unreachable!(),
        })
    }
}
impl Service for SharedFontService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif
            && (id <= 6 || (self.target == GuestTarget::Nx2 && matches!(id, 2000 | 2010))))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
#[cfg(test)]
#[path = "fonts_tests.rs"]
mod tests;
