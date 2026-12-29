//! A loaded module as the host driver reads it at bind, before the module's own start code has
//! run: its exported symbols, read from guest memory, and for the driver's module its image,
//! with the relative relocations the module applies to itself only once it runs.
use jinnxd_kernel::{ModuleInfo, RetainedProcessMemory};
use std::ops::Range;

const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_RELRSZ: u64 = 35;
const DT_RELR: u64 = 36;
/// An `Elf64_Sym`: name, info, other, section index, value, size.
const SYMBOL_SIZE: u64 = 24;
/// The symbol type, in the low bits of a symbol's info byte, that names a function.
const STT_FUNC: u8 = 2;
const SYMBOL_TYPE_MASK: u8 = 0xf;
/// An `Elf64_Rela`: offset, info, addend.
const RELA_SIZE: usize = 24;
const R_AARCH64_RELATIVE: u64 = 1027;
/// The bytes a relocated pointer occupies.
const POINTER_BYTES: u64 = 8;
/// Bounds that keep a malformed module from making the reader walk or allocate without end:
/// every read lies within the module's extent, from its base to the end of its data, which is
/// at most `MAX_IMAGE`, and the dynamic section is walked for at most `MAX_DYNAMIC_ENTRIES`.
/// Relocation tables fit within the image: each RELA entry yields at most one relocation,
/// and each RELR entry yields at most 63.
const MAX_DYNAMIC_ENTRIES: usize = 4096;
const MAX_IMAGE: u64 = 256 << 20;

/// An exported, defined symbol of a module: its name, address, size in bytes and whether it
/// names a function.
pub(crate) struct Export {
    pub(crate) name: String,
    pub(crate) address: u64,
    pub(crate) size: u64,
    pub(crate) function: bool,
}

/// Why a module's image cannot be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImageError {
    /// Its bytes or its dynamic section cannot be read.
    Unreadable,
    /// Its relocation tables cannot be read.
    Relocations,
}

/// Reads the bytes at a range of module offsets.
type Reader<'a> = dyn Fn(Range<u64>) -> Option<Vec<u8>> + 'a;

fn u32_from(read: &Reader<'_>, at: u64) -> Option<u32> {
    Some(u32::from_le_bytes(
        read(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}
fn u64_from(read: &Reader<'_>, at: u64) -> Option<u64> {
    Some(u64::from_le_bytes(
        read(at..at.checked_add(8)?)?.try_into().ok()?,
    ))
}

/// The dynamic section's entries, found through MOD0.
fn dynamic(read: &Reader<'_>) -> Option<Vec<(u64, u64)>> {
    let mod0 = u64::from(u32_from(read, 4)?);
    if read(mod0..mod0.checked_add(4)?)? != b"MOD0" {
        return None;
    }
    let mut at = mod0.checked_add(u64::from(u32_from(read, mod0.checked_add(4)?)?))?;
    let mut entries = Vec::new();
    for _ in 0..MAX_DYNAMIC_ENTRIES {
        let (tag, value) = (u64_from(read, at)?, u64_from(read, at.checked_add(8)?)?);
        if tag == 0 {
            return Some(entries);
        }
        entries.push((tag, value));
        at = at.checked_add(16)?;
    }
    None
}
fn tag(dynamic: &[(u64, u64)], wanted: u64) -> Option<u64> {
    dynamic
        .iter()
        .find(|(tag, _)| *tag == wanted)
        .map(|&(_, value)| value)
}

/// The bytes from a module's base to the end of its data, or None past `MAX_IMAGE`.
fn extent(module: &ModuleInfo) -> Option<u64> {
    module
        .data
        .end
        .checked_sub(module.base_address)
        .filter(|&length| length <= MAX_IMAGE)
}

/// The module's defined exports, or None when its dynamic section cannot be read. Only the
/// dynamic section and the symbol and string tables are read, each table in one piece.
pub(crate) fn exports(memory: &RetainedProcessMemory, module: &ModuleInfo) -> Option<Vec<Export>> {
    let base = module.base_address;
    let extent = extent(module)?;
    let read = |range: Range<u64>| {
        if range.end > extent {
            return None;
        }
        let mut bytes = vec![0; usize::try_from(range.end.checked_sub(range.start)?).ok()?];
        memory
            .read_mapped(base.checked_add(range.start)?, &mut bytes)
            .ok()?;
        Some(bytes)
    };
    let dynamic = dynamic(&read)?;
    let (strtab, symtab, strsz) = (
        tag(&dynamic, DT_STRTAB)?,
        tag(&dynamic, DT_SYMTAB)?,
        tag(&dynamic, DT_STRSZ)?,
    );
    let entry_size = tag(&dynamic, DT_SYMENT).unwrap_or(SYMBOL_SIZE);
    if entry_size < SYMBOL_SIZE {
        return None;
    }
    // The hash table's chain count is the symbol count; without one the symbol table ends where
    // the string table starts, as the toolchain lays them out.
    let count = match tag(&dynamic, DT_HASH) {
        Some(hash) => u64::from(u32_from(&read, hash.checked_add(4)?)?),
        None => strtab.checked_sub(symtab)? / entry_size,
    };
    let symbols = read(symtab..symtab.checked_add(count.checked_mul(entry_size)?)?)?;
    let strings = read(strtab..strtab.checked_add(strsz)?)?;
    let mut exports = Vec::new();
    for symbol in symbols.chunks_exact(entry_size as usize) {
        let field = |at: usize| u64::from_le_bytes(symbol[at..at + 8].try_into().unwrap());
        let name = u32::from_le_bytes(symbol[..4].try_into().unwrap()) as usize;
        let function = symbol[4] & SYMBOL_TYPE_MASK == STT_FUNC;
        let section = u16::from_le_bytes(symbol[6..8].try_into().unwrap());
        let (address, size) = (field(8), field(16));
        if section == 0 || address == 0 {
            continue;
        }
        let Some(name) = strings
            .get(name..)
            .and_then(|tail| Some(&tail[..tail.iter().position(|&byte| byte == 0)?]))
            .and_then(|name| std::str::from_utf8(name).ok())
        else {
            continue;
        };
        exports.push(Export {
            name: name.to_owned(),
            address: base.checked_add(address)?,
            size,
            function,
        });
    }
    Some(exports)
}

/// A module's code, read-only data and data, with every offset relative to the module's base.
/// The data ends the image.
pub(crate) struct ModuleImage {
    bytes: Vec<u8>,
    text: Range<u64>,
    ro: Range<u64>,
    /// The target of each relative relocation, by the offset it relocates, sorted by offset.
    relocations: Vec<(u64, u64)>,
}

impl ModuleImage {
    /// The image of `module` in `memory`.
    pub(crate) fn read(
        memory: &RetainedProcessMemory,
        module: &ModuleInfo,
    ) -> Result<Self, ImageError> {
        let base = module.base_address;
        let length = extent(module).ok_or(ImageError::Unreadable)?;
        let mut bytes = vec![0; usize::try_from(length).map_err(|_| ImageError::Unreadable)?];
        memory
            .read_mapped(base, &mut bytes)
            .map_err(|_| ImageError::Unreadable)?;
        let offsets =
            |range: &Range<u64>| Some(range.start.checked_sub(base)?..range.end.checked_sub(base)?);
        let (Some(text), Some(ro)) = (offsets(&module.text), offsets(&module.ro)) else {
            return Err(ImageError::Unreadable);
        };
        Self::new(bytes, [text, ro])
    }

    /// The image of a module whose bytes from its base are `bytes`, with its text and read-only
    /// data segments.
    pub(crate) fn new(bytes: Vec<u8>, [text, ro]: [Range<u64>; 2]) -> Result<Self, ImageError> {
        let mut image = Self {
            bytes,
            text,
            ro,
            relocations: Vec::new(),
        };
        let read = |range: Range<u64>| image.bytes(range).map(<[u8]>::to_vec);
        let dynamic = dynamic(&read).ok_or(ImageError::Unreadable)?;
        image.relocations = image
            .relative_relocations(&dynamic)
            .ok_or(ImageError::Relocations)?;
        Ok(image)
    }

    pub(crate) fn text(&self) -> Range<u64> {
        self.text.clone()
    }
    pub(crate) fn read_only(&self) -> Range<u64> {
        self.ro.clone()
    }

    /// The bytes at `range`, if the image holds them.
    pub(crate) fn bytes(&self, range: Range<u64>) -> Option<&[u8]> {
        self.bytes
            .get(usize::try_from(range.start).ok()?..usize::try_from(range.end).ok()?)
    }
    pub(crate) fn u32_at(&self, offset: u64) -> Option<u32> {
        Some(u32::from_le_bytes(
            self.bytes(offset..offset.checked_add(4)?)?
                .try_into()
                .ok()?,
        ))
    }
    pub(crate) fn u64_at(&self, offset: u64) -> Option<u64> {
        Some(u64::from_le_bytes(
            self.bytes(offset..offset.checked_add(8)?)?
                .try_into()
                .ok()?,
        ))
    }
    /// The NUL-terminated string at `offset`, up to `limit` bytes before the NUL.
    pub(crate) fn string_at(&self, offset: u64, limit: usize) -> Option<&[u8]> {
        let tail = self.bytes.get(usize::try_from(offset).ok()?..)?;
        let length = tail.iter().take(limit + 1).position(|&byte| byte == 0)?;
        Some(&tail[..length])
    }

    /// The module offset the pointer at `offset` holds once the module has relocated itself.
    pub(crate) fn pointer_at(&self, offset: u64) -> Option<u64> {
        self.relocations
            .binary_search_by_key(&offset, |&(at, _)| at)
            .ok()
            .map(|index| self.relocations[index].1)
    }
    /// Whether any byte of `range` belongs to a pointer the module relocates: until the module
    /// runs, such bytes hold what the loader left there, not what the module reads.
    pub(crate) fn relocates_within(&self, range: Range<u64>) -> bool {
        let first = self
            .relocations
            .partition_point(|&(at, _)| at.saturating_add(POINTER_BYTES) <= range.start);
        self.relocations
            .get(first)
            .is_some_and(|&(at, _)| at < range.end)
    }
    /// Whether the bytes at `offset` stay as the module was loaded: code and read-only data.
    /// Data is the module's own state once it runs.
    pub(crate) fn is_fixed(&self, offset: u64, length: u64) -> bool {
        let Some(end) = offset.checked_add(length) else {
            return false;
        };
        let within = |range: &Range<u64>| range.start <= offset && end <= range.end;
        within(&self.text) || within(&self.ro)
    }

    /// Every `R_AARCH64_RELATIVE` relocation of the `DT_RELA` table and every relocation of
    /// the `DT_RELR` table, whose addends are the words they relocate.
    fn relative_relocations(&self, dynamic: &[(u64, u64)]) -> Option<Vec<(u64, u64)>> {
        let mut relocations = Vec::new();
        if let (Some(rela), Some(size)) = (tag(dynamic, DT_RELA), tag(dynamic, DT_RELASZ)) {
            for entry in self
                .bytes(rela..rela.checked_add(size)?)?
                .chunks_exact(RELA_SIZE)
            {
                let field = |at: usize| u64::from_le_bytes(entry[at..at + 8].try_into().unwrap());
                if field(8) & 0xffff_ffff == R_AARCH64_RELATIVE {
                    relocations.push((field(0), field(16)));
                }
            }
        }
        if let (Some(relr), Some(size)) = (tag(dynamic, DT_RELR), tag(dynamic, DT_RELRSZ)) {
            // An even entry relocates the word it names; an odd one is a bitmap over the 63
            // words after the last one relocated.
            let mut next = 0u64;
            for entry in self.bytes(relr..relr.checked_add(size)?)?.chunks_exact(8) {
                let entry = u64::from_le_bytes(entry.try_into().unwrap());
                if entry & 1 == 0 {
                    relocations.push((entry, self.u64_at(entry)?));
                    next = entry.checked_add(8)?;
                } else {
                    for bit in (0..63).filter(|bit| entry >> (bit + 1) & 1 != 0) {
                        let at = next.checked_add(8 * bit)?;
                        relocations.push((at, self.u64_at(at)?));
                    }
                    next = next.checked_add(63 * 8)?;
                }
            }
        }
        relocations.sort_unstable_by_key(|&(at, _)| at);
        Some(relocations)
    }
}
