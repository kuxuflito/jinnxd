use super::{Recovery, landing::OutsideFault, recover};
use crate::tracking::Permission;
use std::{
    io, mem, ptr,
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

const SEGV_MAPERR: i32 = 1;
const SEGV_ACCERR: i32 = 2;
/// The code of a SIGSEGV the kernel raises for a general protection fault,
/// such as an access at a non-canonical address; it reports no address.
const SI_KERNEL: i32 = 0x80;

static PREVIOUS: OnceLock<libc::sigaction> = OnceLock::new();
static PREVIOUS_RESET: AtomicBool = AtomicBool::new(false);

pub(super) fn install() -> io::Result<()> {
    // REGISTRY serializes installation. The saved immutable action lives for
    // the process lifetime and is never reclaimed from beneath a handler.
    let mut current: libc::sigaction = unsafe { mem::zeroed() };
    if unsafe { libc::sigaction(libc::SIGSEGV, ptr::null(), &mut current) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if PREVIOUS.get().is_some() {
        if current.sa_sigaction == handler as *const () as usize {
            return Ok(());
        }
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "native fault handler was replaced",
        ));
    }
    PREVIOUS
        .set(current)
        .map_err(|_| io::Error::other("fault handler initialized twice"))?;
    let mut action: libc::sigaction = unsafe { mem::zeroed() };
    action.sa_sigaction = handler as *const () as usize;
    // Tracking actions use the interrupted thread's ordinary stack. A previous
    // stack-overflow handler's alternate stack cannot bound callback stack use.
    action.sa_flags = libc::SA_SIGINFO;
    // SAFETY: action owns an initialized writable sigset_t for this sigaction.
    unsafe { libc::sigemptyset(&mut action.sa_mask) };
    if unsafe { libc::sigaction(libc::SIGSEGV, &action, ptr::null_mut()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) unsafe fn protect(base: *mut u8, size: usize, permission: Permission) -> bool {
    let permission = match permission {
        Permission::None => libc::PROT_NONE,
        Permission::Read => libc::PROT_READ,
        Permission::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
    };
    let result: isize;
    // Direct syscall avoids changing the interrupted thread's libc errno and
    // performs no lazy symbol resolution or library synchronization.
    unsafe {
        std::arch::asm!("syscall", inlateout("rax") libc::SYS_mprotect as isize => result, in("rdi") base, in("rsi") size, in("rdx") permission, lateout("rcx") _, lateout("r11") _, options(nostack))
    };
    result == 0
}

unsafe extern "C" fn handler(signal: i32, info: *mut libc::siginfo_t, context: *mut libc::c_void) {
    // SAFETY: SA_SIGINFO supplies Linux x86-64 signal and machine contexts.
    let context = unsafe { &mut *context.cast::<libc::ucontext_t>() };
    let registers = &mut context.uc_mcontext.gregs;
    let address = unsafe { (*info).si_addr() } as usize;
    let write = registers[libc::REG_ERR as usize] & 2 != 0;
    let code = unsafe { (*info).si_code };
    let instruction = registers[libc::REG_RIP as usize] as usize;
    let landing = match code {
        // SAFETY: the OS frame supplies this address; recovery retains its registration.
        SEGV_ACCERR | SEGV_MAPERR => match unsafe { recover(address, write) } {
            Recovery::Retry { mapping, noticed } => {
                if noticed {
                    super::landing::notice(instruction, mapping);
                }
                return;
            }
            Recovery::Failed {
                mapping,
                address,
                error,
            } => super::landing::recover(instruction, mapping, address, error),
            Recovery::Unregistered => super::landing::recover_outside(
                instruction,
                OutsideFault::Page(address),
                &general_registers(registers),
            ),
            Recovery::Unhandled => None,
        },
        SI_KERNEL => super::landing::recover_outside(
            instruction,
            OutsideFault::GeneralProtection,
            &general_registers(registers),
        ),
        _ => None,
    };
    if let Some(landing) = landing {
        registers[libc::REG_RIP as usize] = landing as libc::greg_t;
        return;
    }
    let Some(previous) = PREVIOUS.get() else {
        unsafe { libc::_exit(128 + signal) };
    };
    if previous.sa_sigaction == libc::SIG_IGN && code <= 0 {
        return;
    }
    let reset =
        previous.sa_flags & libc::SA_RESETHAND != 0 && PREVIOUS_RESET.swap(true, Ordering::AcqRel);
    if !reset && previous.sa_sigaction != libc::SIG_DFL && previous.sa_sigaction != libc::SIG_IGN {
        if previous.sa_flags & libc::SA_SIGINFO != 0 {
            let callback: unsafe extern "C" fn(i32, *mut libc::siginfo_t, *mut libc::c_void) =
                unsafe { mem::transmute(previous.sa_sigaction) };
            unsafe { callback(signal, info, (context as *mut libc::ucontext_t).cast()) };
        } else {
            let callback: unsafe extern "C" fn(i32) =
                unsafe { mem::transmute(previous.sa_sigaction) };
            unsafe { callback(signal) };
        }
    } else {
        // A synchronous ignored fault cannot make progress. Restore default
        // delivery and queue the same signal for this thread before returning.
        let mut default: libc::sigaction = unsafe { mem::zeroed() };
        default.sa_sigaction = libc::SIG_DFL;
        unsafe {
            libc::sigaction(signal, &default, ptr::null_mut());
            libc::syscall(
                libc::SYS_tgkill,
                libc::getpid(),
                libc::syscall(libc::SYS_gettid),
                signal,
            );
        }
    }
}

/// The interrupted general registers in x86 encoding order.
fn general_registers(registers: &[libc::greg_t]) -> super::operand::Registers {
    [
        libc::REG_RAX,
        libc::REG_RCX,
        libc::REG_RDX,
        libc::REG_RBX,
        libc::REG_RSP,
        libc::REG_RBP,
        libc::REG_RSI,
        libc::REG_RDI,
        libc::REG_R8,
        libc::REG_R9,
        libc::REG_R10,
        libc::REG_R11,
        libc::REG_R12,
        libc::REG_R13,
        libc::REG_R14,
        libc::REG_R15,
    ]
    .map(|register| registers[register as usize] as u64)
}
