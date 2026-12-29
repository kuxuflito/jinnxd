use super::abi::{Arguments, ReturnKind, Signature, ValueKind};
use jinnxd_cpu::guest::GuestState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnknownSvc(pub(crate) u32);

macro_rules! calls {
    ($( $id:literal => $name:ident { $( $field:ident : $ty:ty = $read:ident($skip:literal) ),* } => $result:expr, [$($out:expr),*]; )*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum SvcCall {
            $( $name { $( $field: $ty ),* }, )*
        }
        impl SvcCall {
            pub(crate) fn signature(&self) -> Signature {
                match self {
                    $( Self::$name { .. } => Signature { result: $result, outputs: &[$($out),*] }, )*
                }
            }
        }
        pub(crate) fn decode(id: u32, state: &GuestState) -> Result<SvcCall, UnknownSvc> {
            let mut args = Arguments::new(state);
            match id {
                $( $id => Ok(SvcCall::$name { $( $field: args.$read($skip) ),* }), )*
                _ => Err(UnknownSvc(id)),
            }
        }
    }
}

// Each entry lists the SVC's arguments in register order, the type each register
// is read as, the return kind and the kinds of its output registers.
calls! {
    0x01 => SetHeapSize { size: u64 = pointer(1) } => ReturnKind::Result, [ValueKind::Pointer];
    0x02 => SetMemoryPermission { address: u64 = pointer(0), size: u64 = pointer(0), permission: u32 = u32(0) } => ReturnKind::Result, [];
    0x03 => SetMemoryAttribute { address: u64 = pointer(0), size: u64 = pointer(0), attribute_mask: u8 = u8(0), attribute_value: u8 = u8(0) } => ReturnKind::Result, [];
    0x04 => MapMemory { dst: u64 = pointer(0), src: u64 = pointer(0), size: u64 = pointer(0) } => ReturnKind::Result, [];
    0x05 => UnmapMemory { dst: u64 = pointer(0), src: u64 = pointer(0), size: u64 = pointer(0) } => ReturnKind::Result, [];
    0x06 => QueryMemory { info_ptr: u64 = pointer(0), address: u64 = pointer(1) } => ReturnKind::Result, [ValueKind::Pointer];
    0x07 => ExitProcess {  } => ReturnKind::Void, [];
    0x08 => CreateThread { entrypoint: u64 = pointer(1), args_ptr: u64 = pointer(0), stack_top: u64 = pointer(0), priority: i32 = i32(0), cpu_core: i32 = i32(0) } => ReturnKind::Result, [ValueKind::I32];
    0x09 => StartThread { handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x0a => ExitThread {  } => ReturnKind::Void, [];
    0x0b => SleepThread { timeout: i64 = i64(0) } => ReturnKind::Void, [];
    0x0c => GetThreadPriority { handle: i32 = i32(1) } => ReturnKind::Result, [ValueKind::I32];
    0x0d => SetThreadPriority { handle: i32 = i32(0), priority: i32 = i32(0) } => ReturnKind::Result, [];
    0x0e => GetThreadCoreMask { handle: i32 = i32(2) } => ReturnKind::Result, [ValueKind::I32, ValueKind::U64];
    0x0f => SetThreadCoreMask { handle: i32 = i32(0), preferred_core: i32 = i32(0), affinity_mask: u64 = u64(0) } => ReturnKind::Result, [];
    0x10 => GetCurrentProcessorNumber {  } => ReturnKind::Value(ValueKind::I32), [];
    0x11 => SignalEvent { handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x12 => ClearEvent { handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x13 => MapSharedMemory { handle: i32 = i32(0), address: u64 = pointer(0), size: u64 = pointer(0), permission: u32 = u32(0) } => ReturnKind::Result, [];
    0x14 => UnmapSharedMemory { handle: i32 = i32(0), address: u64 = pointer(0), size: u64 = pointer(0) } => ReturnKind::Result, [];
    0x15 => CreateTransferMemory { address: u64 = pointer(1), size: u64 = pointer(0), permission: u32 = u32(0) } => ReturnKind::Result, [ValueKind::I32];
    0x16 => CloseHandle { handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x17 => ResetSignal { handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x18 => WaitSynchronization { handles_ptr: u64 = pointer(1), handles_count: i32 = i32(0), timeout: i64 = i64(0) } => ReturnKind::Result, [ValueKind::I32];
    0x19 => CancelSynchronization { handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x1a => ArbitrateLock { owner_handle: i32 = i32(0), mutex_address: u64 = pointer(0), requester_handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x1b => ArbitrateUnlock { mutex_address: u64 = pointer(0) } => ReturnKind::Result, [];
    0x1c => WaitProcessWideKeyAtomic { mutex_address: u64 = pointer(0), cond_var_address: u64 = pointer(0), handle: i32 = i32(0), timeout: i64 = i64(0) } => ReturnKind::Result, [];
    0x1d => SignalProcessWideKey { address: u64 = pointer(0), count: i32 = i32(0) } => ReturnKind::Result, [];
    0x1e => GetSystemTick {  } => ReturnKind::Value(ValueKind::U64), [];
    0x1f => ConnectToNamedPort { name_ptr: u64 = pointer(1) } => ReturnKind::Result, [ValueKind::I32];
    0x21 => SendSyncRequest { handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x22 => SendSyncRequestWithUserBuffer { message_ptr: u64 = pointer(0), message_size: u64 = pointer(0), handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x23 => SendAsyncRequestWithUserBuffer { message_ptr: u64 = pointer(1), message_size: u64 = pointer(0), handle: i32 = i32(0) } => ReturnKind::Result, [ValueKind::I32];
    0x24 => GetProcessId { handle: i32 = i32(1) } => ReturnKind::Result, [ValueKind::U64];
    0x25 => GetThreadId { handle: i32 = i32(1) } => ReturnKind::Result, [ValueKind::U64];
    0x26 => Break { reason: u64 = u64(0) } => ReturnKind::Void, [];
    0x27 => OutputDebugString { str_ptr: u64 = pointer(0), size: u64 = pointer(0) } => ReturnKind::Void, [];
    0x29 => GetInfo { id: u32 = u32(1), handle: i32 = i32(0), sub_id: i64 = i64(0) } => ReturnKind::Result, [ValueKind::U64];
    0x2c => MapPhysicalMemory { address: u64 = pointer(0), size: u64 = pointer(0) } => ReturnKind::Result, [];
    0x2d => UnmapPhysicalMemory { address: u64 = pointer(0), size: u64 = pointer(0) } => ReturnKind::Result, [];
    0x30 => GetResourceLimitLimitValue { handle: i32 = i32(1), resource: u8 = u8(0) } => ReturnKind::Result, [ValueKind::I64];
    0x31 => GetResourceLimitCurrentValue { handle: i32 = i32(1), resource: u8 = u8(0) } => ReturnKind::Result, [ValueKind::I64];
    0x32 => SetThreadActivity { handle: i32 = i32(0), pause: bool = boolean(0) } => ReturnKind::Result, [];
    0x33 => GetThreadContext3 { address: u64 = pointer(0), handle: i32 = i32(0) } => ReturnKind::Result, [];
    // `value` is one natural-width register: `pointer` reads all 64 bits on
    // A64, where type 3 compares them, and the low 32 bits on A32.
    0x34 => WaitForAddress { address: u64 = pointer(0), kind: i32 = i32(0), value: u64 = pointer(0), timeout: i64 = i64(0) } => ReturnKind::Result, [];
    0x35 => SignalToAddress { address: u64 = pointer(0), kind: i32 = i32(0), value: i32 = i32(0), count: i32 = i32(0) } => ReturnKind::Result, [];
    0x36 => SynchronizePreemptionState {  } => ReturnKind::Result, [];
    0x37 => GetResourceLimitPeakValue { handle: i32 = i32(1), resource: u8 = u8(0) } => ReturnKind::Result, [ValueKind::I64];
    0x40 => CreateSession { is_light: bool = boolean(2), name_ptr: u64 = pointer(0) } => ReturnKind::Result, [ValueKind::I32, ValueKind::I32];
    0x41 => AcceptSession { port_handle: i32 = i32(1) } => ReturnKind::Result, [ValueKind::I32];
    0x43 => ReplyAndReceive { handles_ptr: u64 = pointer(1), handles_count: i32 = i32(0), reply_target_handle: i32 = i32(0), timeout: i64 = i64(0) } => ReturnKind::Result, [ValueKind::I32];
    0x44 => ReplyAndReceiveWithUserBuffer { message_ptr: u64 = pointer(1), message_size: u64 = pointer(0), handles_ptr: u64 = pointer(0), handles_count: i32 = i32(0), reply_target_handle: i32 = i32(0), timeout: i64 = i64(0) } => ReturnKind::Result, [ValueKind::I32];
    0x45 => CreateEvent {  } => ReturnKind::Result, [ValueKind::I32, ValueKind::I32];
    0x4b => CreateCodeMemory { address: u64 = pointer(1), size: u64 = pointer(0) } => ReturnKind::Result, [ValueKind::I32];
    0x4c => ControlCodeMemory { handle: i32 = i32(0), op: i32 = i32(0), address: u64 = u64(0), size: u64 = u64(0), permission: u32 = u32(0) } => ReturnKind::Result, [];
    0x51 => MapTransferMemory { handle: i32 = i32(0), address: u64 = pointer(0), size: u64 = pointer(0), permission: u32 = u32(0) } => ReturnKind::Result, [];
    0x52 => UnmapTransferMemory { handle: i32 = i32(0), address: u64 = pointer(0), size: u64 = pointer(0) } => ReturnKind::Result, [];
    0x5f => FlushProcessDataCache { process_handle: i32 = i32(0), address: u64 = u64(0), size: u64 = u64(0) } => ReturnKind::Result, [];
    0x65 => GetProcessList { address: u64 = pointer(1), max_count: i32 = i32(0) } => ReturnKind::Result, [ValueKind::I32];
    0x6f => GetSystemInfo { id: u32 = u32(1), handle: i32 = i32(0), sub_id: i64 = i64(0) } => ReturnKind::Result, [ValueKind::I64];
    0x70 => CreatePort { max_sessions: i32 = i32(2), is_light: bool = boolean(0), name_ptr: u64 = pointer(0) } => ReturnKind::Result, [ValueKind::I32, ValueKind::I32];
    0x71 => ManageNamedPort { name_ptr: u64 = pointer(1), max_sessions: i32 = i32(0) } => ReturnKind::Result, [ValueKind::I32];
    0x72 => ConnectToPort { client_port_handle: i32 = i32(1) } => ReturnKind::Result, [ValueKind::I32];
    0x73 => SetProcessMemoryPermission { handle: i32 = i32(0), src: u64 = u64(0), size: u64 = u64(0), permission: u32 = u32(0) } => ReturnKind::Result, [];
    0x74 => MapProcessMemory { dst: u64 = pointer(0), handle: i32 = i32(0), src: u64 = u64(0), size: u64 = pointer(0) } => ReturnKind::Result, [];
    0x75 => UnmapProcessMemory { dst: u64 = pointer(0), handle: i32 = i32(0), src: u64 = u64(0), size: u64 = pointer(0) } => ReturnKind::Result, [];
    0x77 => MapProcessCodeMemory { handle: i32 = i32(0), dst: u64 = u64(0), src: u64 = u64(0), size: u64 = u64(0) } => ReturnKind::Result, [];
    0x78 => UnmapProcessCodeMemory { handle: i32 = i32(0), dst: u64 = u64(0), src: u64 = u64(0), size: u64 = u64(0) } => ReturnKind::Result, [];
    0x7b => TerminateProcess { handle: i32 = i32(0) } => ReturnKind::Result, [];
    0x7d => CreateResourceLimit {  } => ReturnKind::Result, [ValueKind::I32];
    0x7e => SetResourceLimitLimitValue { handle: i32 = i32(0), resource: u8 = u8(0), limit_value: i64 = i64(0) } => ReturnKind::Result, [];
    0x80 => SetGpuMemoryAttribute { address: u64 = pointer(0), size: u64 = pointer(0), attribute_mask: u32 = u32(0), attribute_value: u32 = u32(0) } => ReturnKind::Result, [];
}

/// Whether a `target` process has SVC `id`: only the Switch 2 kernel has
/// SetGpuMemoryAttribute (0x80).
pub(crate) fn exists_for(target: jinnxd_content::GuestTarget, id: u32) -> bool {
    id != 0x80 || target == jinnxd_content::GuestTarget::Nx2
}
