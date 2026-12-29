//! Channel-owned x64 MME code. Only real device/FIFO operations cross into Rust;
//! arithmetic, assignments, delay slots and branches execute in host registers.
use crate::macro_engine::{MacroArgument, MacroDevice, MacroError, fetch_argument};
use dynasmrt::{AssemblyOffset, ExecutableBuffer};
use std::{
    any::Any,
    collections::VecDeque,
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};
mod compiler;
mod unwind;
pub(crate) use compiler::{FRAME, Image, Save};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Abi {
    SystemV,
    Windows,
}
impl Abi {
    pub(crate) fn host() -> Self {
        if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::SystemV
        }
    }
}

// This header is rebuilt for every call. Immutable code must not retain a
// device callback specialization, FIFO borrow or stack frame from a prior call.
#[repr(C)]
struct Callbacks {
    opaque: *mut c_void,
    read: usize,
    fetch: usize,
    send: usize,
}
struct CallFrame<'a, D: MacroDevice> {
    device: &'a mut D,
    arguments: &'a mut VecDeque<MacroArgument>,
    error: Option<D::Error>,
    panic: Option<Box<dyn Any + Send>>,
}
impl<D: MacroDevice> CallFrame<'_, D> {
    fn read(&mut self, offset: u32) -> u64 {
        match catch_unwind(AssertUnwindSafe(|| self.device.read(offset))) {
            Ok(Ok(value)) => u64::from(value),
            Ok(Err(error)) => {
                self.error = Some(error);
                2 << 32
            }
            Err(payload) => {
                self.panic = Some(payload);
                3 << 32
            }
        }
    }
    fn fetch(&mut self) -> u64 {
        match catch_unwind(AssertUnwindSafe(|| fetch_argument(self.arguments))) {
            Ok(value) => u64::from(value),
            Err(payload) => {
                self.panic = Some(payload);
                3 << 32
            }
        }
    }
    fn send(&mut self, offset: u32, value: u32) -> u64 {
        match catch_unwind(AssertUnwindSafe(|| self.device.write(offset, value))) {
            Ok(Ok(())) => 0,
            Ok(Err(error)) => {
                self.error = Some(error);
                2
            }
            Err(payload) => {
                self.panic = Some(payload);
                3
            }
        }
    }
}
macro_rules! bridges {
    ($read:ident, $fetch:ident, $send:ident, $abi:literal) => {
        unsafe extern $abi fn $read<D: MacroDevice>(opaque: *mut c_void, offset: u32) -> u64 {
            // SAFETY: The synchronous native entry receives this call's exclusive
            // frame; no pointer is retained after its common epilogue returns.
            unsafe { (&mut *opaque.cast::<CallFrame<'_, D>>()).read(offset) }
        }
        unsafe extern $abi fn $fetch<D: MacroDevice>(opaque: *mut c_void) -> u64 {
            // SAFETY: Same per-call frame contract as the read bridge.
            unsafe { (&mut *opaque.cast::<CallFrame<'_, D>>()).fetch() }
        }
        unsafe extern $abi fn $send<D: MacroDevice>(opaque: *mut c_void, offset: u32, value: u32) -> u64 {
            // SAFETY: Same per-call frame contract as the read bridge.
            unsafe { (&mut *opaque.cast::<CallFrame<'_, D>>()).send(offset, value) }
        }
    }
}
bridges!(read_sysv, fetch_sysv, send_sysv, "sysv64");
bridges!(read_win, fetch_win, send_win, "win64");

trait Publication {
    fn map(&mut self, bytes: &[u8]) -> Result<dynasmrt::mmap::MutableBuffer, MacroError>;
    fn protect(
        &mut self,
        writable: dynasmrt::mmap::MutableBuffer,
    ) -> Result<ExecutableBuffer, MacroError>;
    fn flush(&mut self, code: &ExecutableBuffer) -> Result<(), MacroError>;
    fn register(
        &mut self,
        code: &ExecutableBuffer,
        image: &compiler::Image,
    ) -> Result<unwind::Registration, MacroError>;
}

struct NativePublication;
impl Publication for NativePublication {
    fn map(&mut self, bytes: &[u8]) -> Result<dynasmrt::mmap::MutableBuffer, MacroError> {
        let mut writable = dynasmrt::mmap::MutableBuffer::new(bytes.len())
            .map_err(|_| MacroError::NativeMapping)?;
        writable.set_len(bytes.len());
        writable.copy_from_slice(bytes);
        Ok(writable)
    }
    fn protect(
        &mut self,
        writable: dynasmrt::mmap::MutableBuffer,
    ) -> Result<ExecutableBuffer, MacroError> {
        writable
            .make_exec()
            .map_err(|_| MacroError::NativeProtection)
    }
    fn flush(&mut self, _code: &ExecutableBuffer) -> Result<(), MacroError> {
        #[cfg(target_os = "windows")]
        {
            use windows_sys::Win32::System::{
                Diagnostics::Debug::FlushInstructionCache, Threading::GetCurrentProcess,
            };
            // SAFETY: Flush the newly initialized, live immutable mapping before
            // registering/publishing any entry into it.
            if unsafe {
                FlushInstructionCache(
                    GetCurrentProcess(),
                    _code.ptr(AssemblyOffset(0)).cast(),
                    _code.len(),
                )
            } == 0
            {
                return Err(MacroError::NativeCacheFlush);
            }
        }
        Ok(())
    }
    fn register(
        &mut self,
        code: &ExecutableBuffer,
        image: &compiler::Image,
    ) -> Result<unwind::Registration, MacroError> {
        unwind::Registration::new(code, image)
    }
}

/// An immutable code mapping and the unwind registration that describes it.
pub(crate) struct ExecutableCode {
    // Declaration order drops registration before its immutable code mapping.
    _unwind: unwind::Registration,
    code: ExecutableBuffer,
}
impl ExecutableCode {
    /// Publishes a compiler image without assigning an invocation convention.
    ///
    /// # Safety
    /// The image must contain valid generated code with matching instruction,
    /// frame and register-save offsets. Every code and unwind range must fit
    /// its mapping. Callers must use the entry convention its compiler emits.
    pub(crate) unsafe fn from_image(image: Image) -> Result<Self, MacroError> {
        Self::publish(image, &mut NativePublication)
    }
    fn publish(mut image: Image, publication: &mut impl Publication) -> Result<Self, MacroError> {
        unwind::prepare(&mut image)?;
        let writable = publication.map(&image.bytes)?;
        let code = publication.protect(writable)?;
        publication.flush(&code)?;
        let registration = publication.register(&code, &image)?;
        Ok(Self {
            _unwind: registration,
            code,
        })
    }
    pub(crate) fn entry(&self) -> *const u8 {
        self.code.ptr(AssemblyOffset(0))
    }
}

pub(super) struct NativeCode {
    executable: ExecutableCode,
    abi: Abi,
}
impl NativeCode {
    pub(super) fn compile(code: &[u32]) -> Result<Self, MacroError> {
        Self::compile_for_abi(code, Abi::host())
    }
    fn compile_for_abi(code: &[u32], abi: Abi) -> Result<Self, MacroError> {
        Self::compile_with_publication(code, abi, &mut NativePublication)
    }
    fn compile_with_publication(
        code: &[u32],
        abi: Abi,
        publication: &mut impl Publication,
    ) -> Result<Self, MacroError> {
        Ok(Self {
            executable: ExecutableCode::publish(compiler::compile(code, abi)?, publication)?,
            abi,
        })
    }
    pub(super) fn run<D: MacroDevice>(
        &mut self,
        argument: u32,
        arguments: &mut VecDeque<MacroArgument>,
        device: &mut D,
    ) -> Result<(), D::Error> {
        let mut frame = CallFrame {
            device,
            arguments,
            error: None,
            panic: None,
        };
        let mut callbacks = match self.abi {
            Abi::SystemV => Callbacks {
                opaque: (&mut frame as *mut CallFrame<'_, D>).cast(),
                read: read_sysv::<D> as *const () as usize,
                fetch: fetch_sysv::<D> as *const () as usize,
                send: send_sysv::<D> as *const () as usize,
            },
            Abi::Windows => Callbacks {
                opaque: (&mut frame as *mut CallFrame<'_, D>).cast(),
                read: read_win::<D> as *const () as usize,
                fetch: fetch_win::<D> as *const () as usize,
                send: send_win::<D> as *const () as usize,
            },
        };
        let entry = self.executable.entry();
        // SAFETY: Only this compiler creates the entry. Mapping/registered
        // metadata remain owned, the header is exclusive for the call, and
        // callback failures return through the native epilogue.
        unsafe {
            match self.abi {
                Abi::SystemV => {
                    let invoke: unsafe extern "sysv64" fn(u32, *mut Callbacks) -> u32 =
                        std::mem::transmute(entry);
                    invoke(argument, &mut callbacks)
                }
                Abi::Windows => {
                    let invoke: unsafe extern "win64" fn(u32, *mut Callbacks) -> u32 =
                        std::mem::transmute(entry);
                    invoke(argument, &mut callbacks)
                }
            }
        };
        if let Some(payload) = frame.panic {
            resume_unwind(payload);
        }
        if let Some(error) = frame.error {
            return Err(error);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
