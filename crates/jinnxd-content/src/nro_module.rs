//! Bounded AArch64 dynamic symbols and relocations for an NRO module.
use crate::{ContentError, ExecutableImage, SegmentKind, parse_nro};
use std::{collections::BTreeMap, fmt};

#[derive(Debug)]
pub enum ModuleError {
    Content(ContentError),
    InvalidDynamic,
    UnsupportedDependency,
    UnsupportedInitialization,
    UndefinedSymbol(String),
    UnsupportedRelocation(u32),
}
impl fmt::Display for ModuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Content(error) => error.fmt(f),
            Self::InvalidDynamic => f.write_str("invalid NRO dynamic metadata"),
            Self::UnsupportedDependency => f.write_str("NRO dependencies are unsupported"),
            Self::UnsupportedInitialization => {
                f.write_str("NRO initializers and finalizers are unsupported")
            }
            Self::UndefinedSymbol(name) => write!(f, "unresolved NRO symbol {name}"),
            Self::UnsupportedRelocation(kind) => write!(f, "unsupported AArch64 relocation {kind}"),
        }
    }
}
impl std::error::Error for ModuleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Content(error) => Some(error),
            _ => None,
        }
    }
}
impl From<ContentError> for ModuleError {
    fn from(value: ContentError) -> Self {
        Self::Content(value)
    }
}
struct Relocation {
    offset: usize,
    value: u64,
    relative: bool,
}
pub struct NroModule {
    image: ExecutableImage,
    symbols: BTreeMap<String, u64>,
    relocations: Vec<Relocation>,
}
fn bytes(data: &[u8], offset: usize, size: usize) -> Result<&[u8], ModuleError> {
    data.get(
        offset
            ..offset
                .checked_add(size)
                .ok_or(ModuleError::InvalidDynamic)?,
    )
    .ok_or(ModuleError::InvalidDynamic)
}
fn u32_at(data: &[u8], at: usize) -> Result<u32, ModuleError> {
    Ok(u32::from_le_bytes(bytes(data, at, 4)?.try_into().unwrap()))
}
fn u64_at(data: &[u8], at: usize) -> Result<u64, ModuleError> {
    Ok(u64::from_le_bytes(bytes(data, at, 8)?.try_into().unwrap()))
}
impl NroModule {
    pub fn parse(data: &[u8], limit: u32) -> Result<Self, ModuleError> {
        let image = parse_nro(data, limit)?;
        if image.program().len() != data.len() || data.len() & 0xfff != 0 {
            return Err(ModuleError::InvalidDynamic);
        }
        let mut end = 0;
        for kind in [SegmentKind::Text, SegmentKind::Ro, SegmentKind::Data] {
            let segment = image.segment(kind);
            if segment.memory_offset != end || segment.data.len() & 0xfff != 0 {
                return Err(ModuleError::InvalidDynamic);
            }
            end += segment.data.len() as u32;
        }
        if end as usize != image.program().len() || image.bss_range().len() & 0xfff != 0 {
            return Err(ModuleError::InvalidDynamic);
        }
        if image.bss_range().end > limit || image.bss_range().end < image.program().len() as u32 {
            return Err(ModuleError::Content(ContentError::ImageTooLarge));
        }
        let data = &data[..image.program().len()];
        let module = u32_at(data, 4)? as usize;
        if bytes(data, module, 4)? != b"MOD0" {
            return Err(ModuleError::InvalidDynamic);
        }
        let dynamic = module
            .checked_add(u32_at(data, module + 4)? as usize)
            .ok_or(ModuleError::InvalidDynamic)?;
        let mut tags = BTreeMap::new();
        let mut cursor = dynamic;
        loop {
            let tag = u64_at(data, cursor)?;
            let value = u64_at(data, cursor + 8)?;
            cursor += 16;
            if tag == 0 {
                break;
            }
            if tag == 1 {
                return Err(ModuleError::UnsupportedDependency);
            }
            if tags.insert(tag, value).is_some() {
                return Err(ModuleError::InvalidDynamic);
            }
        }
        if [12, 13, 27, 28, 32, 33]
            .iter()
            .any(|tag| tags.get(tag).is_some_and(|value| *value != 0))
        {
            return Err(ModuleError::UnsupportedInitialization);
        }
        let table = SymbolTable::parse(data, &image, &tags)?;
        let relocations = parse_relocations(data, &image, &tags, &table.values)?;
        Ok(Self {
            image,
            symbols: table.exports,
            relocations,
        })
    }
    pub fn image(&self) -> &ExecutableImage {
        &self.image
    }
    pub fn symbol(&self, name: &str) -> Option<u64> {
        self.symbols.get(name).copied()
    }
    pub fn relocations(&self, base: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.relocations.iter().map(move |relocation| {
            (
                base + relocation.offset as u64,
                relocation
                    .value
                    .wrapping_add(if relocation.relative { base } else { 0 }),
            )
        })
    }
}

struct SymbolTable {
    exports: BTreeMap<String, u64>,
    values: Vec<Option<(u64, bool)>>,
}
impl SymbolTable {
    fn parse(
        data: &[u8],
        image: &ExecutableImage,
        tags: &BTreeMap<u64, u64>,
    ) -> Result<Self, ModuleError> {
        let strings_offset = u32_at(data, 0x70)? as usize;
        let strings_size = u32_at(data, 0x74)? as usize;
        let symbols_offset = u32_at(data, 0x78)? as usize;
        let symbols_size = u32_at(data, 0x7c)? as usize;
        if tags.get(&5) != Some(&(strings_offset as u64))
            || tags.get(&6) != Some(&(symbols_offset as u64))
            || tags.get(&10) != Some(&(strings_size as u64))
            || tags.get(&11) != Some(&24)
            || !symbols_size.is_multiple_of(24)
        {
            return Err(ModuleError::InvalidDynamic);
        }
        let strings = bytes(data, strings_offset, strings_size)?;
        let table = bytes(data, symbols_offset, symbols_size)?;
        let text = image.segment(SegmentKind::Text);
        let text_end = u64::from(text.memory_offset) + text.data.len() as u64;
        let mut symbols = BTreeMap::new();
        let mut values = Vec::with_capacity(table.len() / 24);
        // Shared string suffixes must not amplify scanning or owned export names.
        let mut name_bytes = data.len();
        for symbol in table.chunks_exact(24) {
            let name_offset = u32_at(symbol, 0)? as usize;
            let tail = strings
                .get(name_offset..)
                .ok_or(ModuleError::InvalidDynamic)?;
            let end = tail
                .iter()
                .take(name_bytes)
                .position(|byte| *byte == 0)
                .ok_or(ModuleError::InvalidDynamic)?;
            name_bytes -= end + 1;
            let name =
                std::str::from_utf8(&tail[..end]).map_err(|_| ModuleError::InvalidDynamic)?;
            let section = u16::from_le_bytes(symbol[6..8].try_into().unwrap());
            let binding = symbol[4] >> 4;
            let value = u64_at(symbol, 8)?;
            if section == 0 && !name.is_empty() && binding != 2 {
                return Err(ModuleError::UndefinedSymbol(name.into()));
            }
            if section != 0 && section != 0xfff1 && value > u64::from(image.bss_range().end) {
                return Err(ModuleError::InvalidDynamic);
            }
            values.push(if section == 0 {
                None
            } else {
                Some((value, section != 0xfff1))
            });
            if section != 0 && matches!(binding, 1 | 2) && symbol[4] & 15 == 2 {
                if section == 0xfff1
                    || value < u64::from(text.memory_offset)
                    || value >= text_end
                    || value & 3 != 0
                {
                    return Err(ModuleError::InvalidDynamic);
                }
                if symbols.insert(name.into(), value).is_some() {
                    return Err(ModuleError::InvalidDynamic);
                }
            }
        }
        Ok(Self {
            exports: symbols,
            values,
        })
    }
}
fn parse_relocations(
    data: &[u8],
    image: &ExecutableImage,
    tags: &BTreeMap<u64, u64>,
    values: &[Option<(u64, bool)>],
) -> Result<Vec<Relocation>, ModuleError> {
    if tags.contains_key(&17) || tags.contains_key(&35) {
        return Err(ModuleError::InvalidDynamic);
    }
    let mut relocations = Vec::new();
    for (address_tag, size_tag) in [(7, 8), (23, 2)] {
        let (Some(address), Some(size)) = (tags.get(&address_tag), tags.get(&size_tag)) else {
            if tags.contains_key(&address_tag) || tags.contains_key(&size_tag) {
                return Err(ModuleError::InvalidDynamic);
            }
            continue;
        };
        if !size.is_multiple_of(24)
            || (address_tag == 7 && tags.get(&9) != Some(&24))
            || (address_tag == 23 && tags.get(&20) != Some(&7))
        {
            return Err(ModuleError::InvalidDynamic);
        }
        let entries = bytes(
            data,
            usize::try_from(*address).map_err(|_| ModuleError::InvalidDynamic)?,
            usize::try_from(*size).map_err(|_| ModuleError::InvalidDynamic)?,
        )?;
        for entry in entries.chunks_exact(24) {
            let offset =
                usize::try_from(u64_at(entry, 0)?).map_err(|_| ModuleError::InvalidDynamic)?;
            if offset
                .checked_add(8)
                .is_none_or(|end| end > image.bss_range().end as usize)
            {
                return Err(ModuleError::InvalidDynamic);
            }
            let info = u64_at(entry, 8)?;
            let addend = u64_at(entry, 16)?;
            let kind = info as u32;
            let (value, relative) = match kind {
                1027 if info >> 32 == 0 => (addend, true),
                257 | 1025 | 1026 => match values
                    .get((info >> 32) as usize)
                    .ok_or(ModuleError::InvalidDynamic)?
                {
                    Some((value, relative)) => (value.wrapping_add(addend), *relative),
                    None => (addend, false),
                },
                0 => continue,
                _ => return Err(ModuleError::UnsupportedRelocation(kind)),
            };
            relocations.push(Relocation {
                offset,
                value,
                relative,
            });
        }
    }
    Ok(relocations)
}
