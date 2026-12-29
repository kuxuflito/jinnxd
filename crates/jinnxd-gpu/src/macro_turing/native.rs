//! Cached x64 execution of channel-local Turing macro instruction RAM.
mod compiler;

use super::{GROUP_LIMIT, Group, Machine, MacroMemory};
use crate::{
    macro_engine::{MacroArgument, MacroDevice, MacroError},
    macro_native::{Abi, ExecutableCode},
};
use std::{
    any::Any,
    collections::VecDeque,
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};

/// The work of an ALU that native code leaves to Rust, and a fault the
/// compiler found, in the program's action table.
#[derive(Clone, Copy)]
enum Action {
    Alu(Group, usize),
    Fault(MacroError),
}

/// A bridge's result word above the value of a load or register read: the
/// call failed or panicked, and the frame holds why.
const STOPPED: u64 = 1 << 32;

/// Native code borrows this header and its machine only during the synchronous
/// entry, and reaches the data RAM and the loadable FIFO count through the
/// machine's memory reference. A callback exclusively borrows the frame while
/// native execution is suspended; no code or callback retains any of these
/// pointers.
#[repr(C)]
struct Header {
    machine: *mut c_void,
    opaque: *mut c_void,
    /// The bridges for parameter loads, `STATE` reads, method emits and the
    /// action table.
    load: usize,
    read: usize,
    write: usize,
    action: usize,
    base: *const u8,
    offsets: *const i32,
    /// The machine's parameter words, which native loads read from the
    /// machine's `next` on. They repeat the machine's `arguments` slice as
    /// a pointer and a length because the layout of a `&[T]` is
    /// unspecified, so native code cannot read that field.
    arguments: *const MacroArgument,
    argument_count: usize,
    /// The group the invocation starts at.
    pc: u32,
    /// Groups the invocation may still run.
    remaining: u32,
    /// The current group's predicate letters that hold: bit `i` enables
    /// ALU 0, ALU 1, output 0 or output 1.
    enabled: u32,
    /// The current group's ALU 0 control flow was taken.
    taken: u32,
    /// The current group's `LOOP` count.
    count: u32,
    operands: [[u32; 2]; 2],
    /// The active `LOOP`: its group, its last body group and the
    /// repetitions left.
    repeat_active: u32,
    repeat_start: u32,
    repeat_end: u32,
    repeat_remaining: u32,
}

struct CallFrame<'a, D: MacroDevice> {
    header: Header,
    machine: Machine<'a>,
    device: &'a mut D,
    actions: &'a [Action],
    error: Option<D::Error>,
    panic: Option<Box<dyn Any + Send>>,
}
impl<D: MacroDevice> CallFrame<'_, D> {
    /// Runs `work` for native code: true when it failed or panicked, which
    /// the frame then records.
    fn stops(&mut self, work: impl FnOnce(&mut Self) -> Result<(), D::Error>) -> bool {
        match catch_unwind(AssertUnwindSafe(|| work(self))) {
            Ok(Ok(())) => false,
            Ok(Err(error)) => {
                self.error = Some(error);
                true
            }
            Err(payload) => {
                self.panic = Some(payload);
                true
            }
        }
    }
    /// The result word of a bridge that produces a value.
    fn value(&mut self, work: impl FnOnce(&mut Self) -> Result<u32, D::Error>) -> u64 {
        let mut value = 0;
        if self.stops(|frame| work(frame).map(|word| value = word)) {
            return STOPPED;
        }
        u64::from(value)
    }
    fn load(&mut self) -> u64 {
        self.value(|frame| Ok(frame.machine.load()?))
    }
    fn read(&mut self, offset: u32) -> u64 {
        self.value(|frame| frame.device.read(offset))
    }
    fn write(&mut self, method: u32, value: u32) -> u32 {
        u32::from(self.stops(|frame| frame.machine.emit(method, value, frame.device)))
    }
    fn action(&mut self, index: u32) -> u32 {
        let action = self.actions[index as usize];
        u32::from(self.stops(|frame| {
            match action {
                Action::Alu(group, index) => frame
                    .machine
                    .alu(&group, index, frame.header.operands[index], frame.device)
                    .map(drop),
                Action::Fault(error) => Err(error.into()),
            }
        }))
    }
}
macro_rules! bridges {
    ($load:ident, $read:ident, $write:ident, $action:ident, $abi:literal) => {
        unsafe extern $abi fn $load<D: MacroDevice>(opaque: *mut c_void) -> u64 {
            // SAFETY: The entry owns the exclusive synchronous frame described
            // by Header; no pointer is retained after its common epilogue.
            unsafe { (&mut *opaque.cast::<CallFrame<'_, D>>()).load() }
        }
        unsafe extern $abi fn $read<D: MacroDevice>(opaque: *mut c_void, offset: u32) -> u64 {
            // SAFETY: Same per-call frame contract as the load bridge.
            unsafe { (&mut *opaque.cast::<CallFrame<'_, D>>()).read(offset) }
        }
        unsafe extern $abi fn $write<D: MacroDevice>(
            opaque: *mut c_void,
            method: u32,
            value: u32,
        ) -> u32 {
            // SAFETY: Same per-call frame contract as the load bridge.
            unsafe { (&mut *opaque.cast::<CallFrame<'_, D>>()).write(method, value) }
        }
        unsafe extern $abi fn $action<D: MacroDevice>(opaque: *mut c_void, action: u32) -> u32 {
            // SAFETY: Same per-call frame contract as the load bridge. The
            // compiler emits only indices in this program's actions.
            unsafe { (&mut *opaque.cast::<CallFrame<'_, D>>()).action(action) }
        }
    };
}
bridges!(load_sysv, read_sysv, write_sysv, action_sysv, "sysv64");
bridges!(load_win, read_win, write_win, action_win, "win64");

/// Whether the code reachable from group `start` may read or write data
/// RAM, which native code reaches directly.
pub(crate) fn uses_data_ram(words: &[u32], start: u32) -> bool {
    compiler::uses_data_ram(words, start)
}

pub(crate) struct Program {
    code: ExecutableCode,
    offsets: Box<[i32]>,
    actions: Box<[Action]>,
    abi: Abi,
}
impl Program {
    pub(crate) fn compile(words: &[u32], starts: &[u32]) -> Result<Self, MacroError> {
        Self::compile_for_abi(words, starts, Abi::host())
    }
    fn compile_for_abi(words: &[u32], starts: &[u32], abi: Abi) -> Result<Self, MacroError> {
        let compiler::Compilation {
            image,
            offsets,
            actions,
        } = compiler::compile(words, starts, abi)?;
        // SAFETY: The Turing compiler emits the selected Header ABI and the
        // shared stack-frame layout, bounds every entry offset, and supplies
        // its exact save/unwind offsets. Program::run uses that same ABI.
        let code = unsafe { ExecutableCode::from_image(image)? };
        Ok(Self {
            code,
            offsets,
            actions,
            abi,
        })
    }
    pub(crate) fn run<D: MacroDevice>(
        &self,
        start: u32,
        argument: u32,
        arguments: &mut VecDeque<MacroArgument>,
        memory: &mut MacroMemory,
        device: &mut D,
    ) -> Result<(), D::Error> {
        let [load, read, write, action] = match self.abi {
            Abi::SystemV => [
                load_sysv::<D> as *const () as usize,
                read_sysv::<D> as *const () as usize,
                write_sysv::<D> as *const () as usize,
                action_sysv::<D> as *const () as usize,
            ],
            Abi::Windows => [
                load_win::<D> as *const () as usize,
                read_win::<D> as *const () as usize,
                write_win::<D> as *const () as usize,
                action_win::<D> as *const () as usize,
            ],
        };
        let parameters = arguments.make_contiguous();
        let mut frame = CallFrame {
            header: Header {
                machine: std::ptr::null_mut(),
                opaque: std::ptr::null_mut(),
                load,
                read,
                write,
                action,
                base: self.code.entry(),
                offsets: self.offsets.as_ptr(),
                arguments: parameters.as_ptr(),
                argument_count: parameters.len(),
                pc: start,
                remaining: GROUP_LIMIT,
                enabled: 0,
                taken: 0,
                count: 0,
                operands: [[0; 2]; 2],
                repeat_active: 0,
                repeat_start: 0,
                repeat_end: 0,
                repeat_remaining: 0,
            },
            machine: Machine::new(argument, parameters, memory),
            device,
            actions: &self.actions,
            error: None,
            panic: None,
        };
        let frame_pointer = &raw mut frame;
        // SAFETY: The published entry and unwind registration remain owned by
        // self. Its compiler uses Header/Machine offsets and the selected ABI;
        // callbacks catch errors/panics and return through the common epilogue.
        // Derive the header and machine pointers from the same raw frame pointer:
        // callback reborrows end before native execution uses either field again.
        unsafe {
            (*frame_pointer).header.machine =
                std::ptr::addr_of_mut!((*frame_pointer).machine).cast();
            (*frame_pointer).header.opaque = frame_pointer.cast();
            let header = std::ptr::addr_of_mut!((*frame_pointer).header);
            match self.abi {
                Abi::SystemV => {
                    let entry: unsafe extern "sysv64" fn(*mut Header) =
                        std::mem::transmute(self.code.entry());
                    entry(header);
                }
                Abi::Windows => {
                    let entry: unsafe extern "win64" fn(*mut Header) =
                        std::mem::transmute(self.code.entry());
                    entry(header);
                }
            }
        }
        let CallFrame { panic, error, .. } = frame;
        if let Some(payload) = panic {
            resume_unwind(payload);
        }
        arguments.clear();
        memory.drop_loadable();
        error.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests;
