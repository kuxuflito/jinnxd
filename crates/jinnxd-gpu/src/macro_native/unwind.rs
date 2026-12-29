//! Each immutable macro entry owns its platform unwind registration. Callback
//! panics are caught, but stackwalks inside callbacks still cross this frame.
use super::compiler::{FRAME, Image};
use crate::macro_engine::MacroError;
use dynasmrt::{AssemblyOffset, ExecutableBuffer};

pub(super) fn prepare(image: &mut Image) -> Result<(), MacroError> {
    #[cfg(target_os = "windows")]
    {
        while image.bytes.len() % 4 != 0 {
            image.bytes.push(0);
        }
        let count = 2 + image.saves.len() * 2;
        let end = image.saves.last().map_or(7, |save| save.end);
        let end = u8::try_from(end).map_err(|_| MacroError::NativeEncoding)?;
        image.bytes.extend_from_slice(&[1, end, count as u8, 0]);
        for save in image.saves.iter().rev() {
            image
                .bytes
                .extend_from_slice(&[save.end as u8, save.register << 4 | 4]);
            image
                .bytes
                .extend_from_slice(&((save.offset / 8) as u16).to_le_bytes());
        }
        image.bytes.extend_from_slice(&[7, 1]);
        image
            .bytes
            .extend_from_slice(&((FRAME / 8) as u16).to_le_bytes());
        if count % 2 != 0 {
            image.bytes.extend_from_slice(&[0, 0]);
        }
        u32::try_from(image.bytes.len()).map_err(|_| MacroError::NativeEncoding)?;
    }
    #[cfg(target_os = "linux")]
    let _ = image;
    Ok(())
}

#[cfg(target_os = "linux")]
pub(super) struct Registration {
    entries: Box<[u8]>,
}
#[cfg(target_os = "linux")]
#[link(name = "gcc_s")]
unsafe extern "C" {
    fn __register_frame(begin: *const u8);
    fn __deregister_frame(begin: *const u8);
}
#[cfg(target_os = "linux")]
fn uleb(bytes: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        bytes.push(byte | if value == 0 { 0 } else { 0x80 });
        if value == 0 {
            break;
        }
    }
}
#[cfg(target_os = "linux")]
impl Registration {
    pub(super) fn new(code: &ExecutableBuffer, image: &Image) -> Result<Self, MacroError> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0; 8]);
        // CIE: absolute FDE addresses; CFA=RSP+8; return RIP at CFA-8.
        bytes.extend_from_slice(&[1, 0, 1, 0x78, 16, 0x0c, 7, 8, 0x90, 1]);
        while bytes.len() % 8 != 0 {
            bytes.push(0);
        }
        let length = u32::try_from(bytes.len() - 4).map_err(|_| MacroError::NativeEncoding)?;
        bytes[..4].copy_from_slice(&length.to_le_bytes());
        let start = bytes.len();
        bytes.extend_from_slice(&[0; 4]);
        bytes.extend_from_slice(&((start + 4) as u32).to_le_bytes());
        bytes.extend_from_slice(&(code.ptr(AssemblyOffset(0)) as u64).to_le_bytes());
        bytes.extend_from_slice(&(image.length as u64).to_le_bytes());
        bytes.extend_from_slice(&[0x47, 0x0e]);
        uleb(&mut bytes, FRAME as u64 + 8);
        let mut position = 7;
        let dwarf = [0, 2, 1, 3, 7, 6, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15];
        for save in &image.saves {
            advance(&mut bytes, save.end - position);
            bytes.push(0x80 | dwarf[save.register as usize]);
            uleb(&mut bytes, (FRAME + 8 - save.offset) as u64 / 8);
            position = save.end;
        }
        advance(&mut bytes, image.restored - position);
        bytes.extend_from_slice(&[0x0e, 8]);
        for save in &image.saves {
            bytes.extend_from_slice(&[0x08, dwarf[save.register as usize]]);
        }
        while bytes.len() % 8 != 0 {
            bytes.push(0);
        }
        let length =
            u32::try_from(bytes.len() - start - 4).map_err(|_| MacroError::NativeEncoding)?;
        bytes[start..start + 4].copy_from_slice(&length.to_le_bytes());
        bytes.extend_from_slice(&[0; 4]);
        let result = Self {
            entries: bytes.into_boxed_slice(),
        };
        // SAFETY: Fully initialized stable CIE/FDE and live immutable code;
        // registration is removed before either backing allocation is dropped.
        unsafe {
            __register_frame(result.entries.as_ptr());
        }
        Ok(result)
    }
}
#[cfg(target_os = "linux")]
impl Drop for Registration {
    fn drop(&mut self) {
        // SAFETY: Exact live pointer passed to __register_frame.
        unsafe {
            __deregister_frame(self.entries.as_ptr());
        }
    }
}

#[cfg(target_os = "windows")]
pub(super) struct Registration {
    table: Box<windows_sys::Win32::System::Diagnostics::Debug::IMAGE_RUNTIME_FUNCTION_ENTRY>,
}
#[cfg(target_os = "windows")]
impl Registration {
    pub(super) fn new(code: &ExecutableBuffer, image: &Image) -> Result<Self, MacroError> {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0, RtlAddFunctionTable,
        };
        let end = u32::try_from(image.length).map_err(|_| MacroError::NativeEncoding)?;
        let unwind = end.checked_add(3).ok_or(MacroError::NativeEncoding)? & !3;
        let mut table = Box::new(IMAGE_RUNTIME_FUNCTION_ENTRY {
            BeginAddress: 0,
            EndAddress: end,
            Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 { UnwindData: unwind },
        });
        // SAFETY: Stable table and code-relative UNWIND_INFO live until Drop;
        // publication happens only after the OS accepts this owned registration.
        if !unsafe { RtlAddFunctionTable(&mut *table, 1, code.ptr(AssemblyOffset(0)) as u64) } {
            return Err(MacroError::NativeRegistration);
        }
        Ok(Self { table })
    }
}
#[cfg(target_os = "windows")]
impl Drop for Registration {
    fn drop(&mut self) {
        // SAFETY: The same registered table remains live, as does its mapping.
        unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::RtlDeleteFunctionTable(&*self.table);
        }
    }
}

#[cfg(target_os = "linux")]
fn advance(bytes: &mut Vec<u8>, mut distance: usize) {
    while distance != 0 {
        let chunk = distance.min(u32::MAX as usize) as u32;
        bytes.push(0x04); // DW_CFA_advance_loc4, repeated for long images.
        bytes.extend_from_slice(&chunk.to_le_bytes());
        distance -= chunk as usize;
    }
}
