//! Guest addresses outside the native view whose host address faults: every
//! kind of translated access and branch to one stops at the instruction with
//! a typed guest result. An address whose host address is mapped host memory
//! is outside that guarantee and has no case here.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]
use jinnxd_cpu as cpu;
use jinnxd_memory as memory_api;
#[path = "../../jinnxd-memory/tests/support/native_memory.rs"]
mod native_memory;
#[path = "support/raw_execution.rs"]
mod raw_execution;

use jinnxd_cpu::{
    dispatch::{
        lifecycle::{CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture},
        provider::{
            CaptureError, CapturedRequest, Compatibility, CompilationTier, CompileOrigin,
            CompileProvider, ExecutableTranslation, NativeBindings, TranslationError,
        },
    },
    guest::{
        ExecutionMode, GuestEvent, GuestFeatures, GuestState, SemanticFault, SemanticOptions,
        SystemRegisters,
    },
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestBacking, GuestMemory, GuestMemoryError, MemoryTracker};
use native_memory::NativeMemory;
use std::{
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// The guest address space of the A64 cases: small, so that addresses just
/// past its end and past the base view's guard are covered too.
const SPACE: u64 = 0x10000;
const CODE: u64 = 0x1000;
const DATA: u64 = 0x2000;
/// The space's last page is mapped, so that an access can start in the space
/// and continue into the guard.
const LAST: u64 = SPACE - 0x1000;
const SVC: u32 = 0xd4000001;

/// Where a case's base register points, outside the space: each host fault
/// that reaches the handler without a registration.
#[derive(Clone, Copy, Debug)]
enum Outside {
    /// A guest address, which past the guard lands in the view's upper
    /// guard, a small negative one in its lower guard, and a non-canonical
    /// host address raises a general protection fault without an address:
    /// the wild pointer seen in a game, and two addresses far past the space.
    Address(u64),
    /// An unmapped host page outside the view's reservation.
    UnmappedHostPage,
}

const OUTSIDE: [Outside; 6] = [
    Outside::Address(SPACE + 0x10000),
    Outside::Address(0xd65f_03c0_9101_445f),
    Outside::Address(0x8000_0000_0000_0000),
    Outside::Address(0x7fff_ffff_ffff_0000),
    Outside::Address(0xffff_ffff_ffff_ff00),
    Outside::UnmappedHostPage,
];

/// One base of each outcome: the upper and lower guards and a general
/// protection fault, for the forms that share the handler paths the first
/// rows cover with every base.
const REPRESENTATIVE: [Outside; 3] = [OUTSIDE[0], OUTSIDE[1], OUTSIDE[4]];

/// A host page that is unmapped, between two inaccessible pages that keep the
/// accesses of a case at a small offset from it unmapped too, for the rest
/// of the child process.
fn unmapped_host_page() -> usize {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        let page = PAGE_BYTES;
        // SAFETY: a fresh inaccessible anonymous reservation that nothing
        // else uses; its middle page is returned to the host.
        unsafe {
            let reservation = libc::mmap(
                std::ptr::null_mut(),
                3 * page,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            assert_ne!(reservation, libc::MAP_FAILED);
            let middle = reservation.cast::<u8>().add(page);
            assert_eq!(libc::munmap(middle.cast(), page), 0);
            middle as usize
        }
    })
}
const PAGE_BYTES: usize = 0x1000;

/// The alignment fault an access takes before any translation fault.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Alignment {
    None,
    /// An LSE access across a 16-byte region.
    Region,
    /// A 16-byte exclusive pair at an address that is not 16-byte aligned.
    Pair,
}

/// How a case leaves its first instruction.
#[derive(Clone, Copy, Debug)]
enum Outcome {
    /// The access of `bytes` (when given) at the base plus `offset` faults.
    Fault {
        offset: i64,
        bytes: Option<u8>,
        write: bool,
        alignment: Alignment,
    },
    /// The instruction completes without accessing memory.
    Completes,
    /// A branch to the base: the fetch there fails.
    Branch,
}

/// Where a case's base register points.
#[derive(Clone, Copy, Debug)]
enum Base {
    /// Each of `OUTSIDE`.
    Every,
    /// Each of `REPRESENTATIVE`.
    Outside,
    /// Below the space's end by this many bytes, with the faulting byte past it.
    Below(u64),
}

struct Case {
    name: &'static str,
    word: u32,
    base: Base,
    outcome: Outcome,
}

const fn fault(name: &'static str, word: u32, offset: i64, bytes: u8, write: bool) -> Case {
    Case {
        name,
        word,
        base: Base::Outside,
        outcome: Outcome::Fault {
            offset,
            bytes: Some(bytes),
            write,
            alignment: Alignment::None,
        },
    }
}

const fn aligned(
    name: &'static str,
    word: u32,
    bytes: u8,
    write: bool,
    alignment: Alignment,
) -> Case {
    Case {
        name,
        word,
        base: Base::Outside,
        outcome: Outcome::Fault {
            offset: 0,
            bytes: Some(bytes),
            write,
            alignment,
        },
    }
}

/// An access that starts `below` bytes before the space's end and faults at
/// the base plus `offset`, past the end, in the view's registered guard.
const fn across(
    name: &'static str,
    word: u32,
    below: u64,
    offset: i64,
    bytes: Option<u8>,
    write: bool,
) -> Case {
    Case {
        name,
        word,
        base: Base::Below(below),
        outcome: Outcome::Fault {
            offset,
            bytes,
            write,
            alignment: Alignment::None,
        },
    }
}

/// `case` at every base of `OUTSIDE`.
const fn every(case: Case) -> Case {
    Case {
        base: Base::Every,
        ..case
    }
}

const fn other(name: &'static str, word: u32, outcome: Outcome) -> Case {
    Case {
        name,
        word,
        base: Base::Outside,
        outcome,
    }
}

/// A64 instructions whose base register is X1, or SP, eight bytes below it;
/// X2 holds 1.
const A64: &[Case] = &[
    every(fault("LDR X0,[X1]", 0xf9400020, 0, 8, false)),
    every(fault("STR X0,[X1]", 0xf9000020, 0, 8, true)),
    fault("STR W0,[X1,#4092]", 0xb90ffc20, 4092, 4, true),
    fault("LDUR X0,[X1,#-8]", 0xf85f8020, -8, 8, false),
    fault("LDR X0,[X1,X2,LSL#3]", 0xf8627820, 8, 8, false),
    fault("LDR X0,[X1],#16", 0xf8410420, 0, 8, false),
    fault("LDR X0,[X1,#16]!", 0xf8410c20, 16, 8, false),
    fault("LDR X0,[SP,#8]", 0xf94007e0, 0, 8, false),
    fault("LDP X2,X3,[X1]", 0xa9400c22, 0, 8, false),
    fault("STP X2,X3,[X1,#-16]!", 0xa9bf0c22, -16, 8, true),
    fault("LDR Q0,[X1]", 0x3dc00020, 0, 16, false),
    fault("STP Q0,Q1,[X1]", 0xad000420, 0, 16, true),
    other(
        "LD1 {V0.16B,V1.16B},[X1]",
        0x4c40a020,
        Outcome::Fault {
            offset: 0,
            bytes: None,
            write: false,
            alignment: Alignment::None,
        },
    ),
    aligned("LDXR X0,[X1]", 0xc85f7c20, 8, false, Alignment::None),
    aligned("LDXP X2,X3,[X1]", 0xc87f0c22, 16, false, Alignment::Pair),
    aligned("LDAR X0,[X1]", 0xc8dffc20, 8, false, Alignment::None),
    aligned("STLR X0,[X1]", 0xc89ffc20, 8, true, Alignment::None),
    aligned("LDADD X0,X2,[X1]", 0xf8200022, 8, true, Alignment::Region),
    aligned("SWP X0,X2,[X1]", 0xf8208022, 8, true, Alignment::Region),
    aligned("CAS X0,X2,[X1]", 0xc8a07c22, 8, true, Alignment::Region),
    // Without a reservation the store accesses no memory and fails.
    other("STXR W2,X0,[X1]", 0xc8027c20, Outcome::Completes),
    // A prefetch never faults.
    other("PRFM PLDL1KEEP,[X1]", 0xf9800020, Outcome::Completes),
    other("BR X1", 0xd61f0020, Outcome::Branch),
    other("BLR X1", 0xd63f0020, Outcome::Branch),
    other("RET X1", 0xd65f0020, Outcome::Branch),
    // A base in the space whose displacement, second element or width
    // reaches past its end faults in the guard at the exact address.
    across(
        "STR W0,[X1,#4092] across",
        0xb90ffc20,
        8,
        4092,
        Some(4),
        true,
    ),
    across("LDP X2,X3,[X1] across", 0xa9400c22, 8, 8, Some(8), false),
    across(
        "LD1 {V0.16B,V1.16B},[X1] across",
        0x4c40a020,
        16,
        16,
        None,
        false,
    ),
    across("LDR X0,[X1] across", 0xf9400020, 4, 4, Some(8), false),
];

/// Compiles every unit at one tier.
struct Tier(OptimizingProvider, CompilationTier);
impl CompileProvider for Tier {
    fn compatibility(&self) -> Compatibility {
        self.0.compatibility()
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max_instructions: u32,
        _: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        self.0
            .capture_for_tier(memory, entry, mode, max_instructions, self.1)
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        _: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.0.compile(captured, self.1)
    }
    fn compile_bound(
        &self,
        captured: &CapturedRequest,
        _: CompilationTier,
        bindings: &NativeBindings,
        origin: CompileOrigin,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.0.compile_bound(captured, self.1, bindings, origin)
    }
}

/// A space of `size` bytes with `code` at `CODE`, data after it and, for an
/// A64 space, its last page mapped.
fn memory(size: u64, code: &[u32]) -> (Arc<NativeMemory>, GuestBacking) {
    let backing = GuestBacking::new(0x3000).unwrap();
    for (index, word) in code.iter().enumerate() {
        backing
            .write(index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    let mut space = native_memory::space(backing.clone(), size as usize).unwrap();
    space.map(CODE, 0, 0x2000).unwrap();
    let tracker = MemoryTracker::new(0, size).unwrap();
    tracker.notify_map(CODE, 0x2000).unwrap();
    if size == SPACE {
        space.map(LAST, 0x2000, 0x1000).unwrap();
        tracker.notify_map(LAST, 0x1000).unwrap();
    }
    let memory =
        // SAFETY: the fixture retains the owner without replacing its storage.
        unsafe { NativeMemory::register(tracker, Arc::new(Mutex::new(space))) }.unwrap();
    (Arc::new(memory), backing)
}

fn engine(memory: &Arc<NativeMemory>, mode: ExecutionMode, tier: CompilationTier) -> CpuEngine {
    let architecture = if mode == ExecutionMode::A64 {
        ProcessArchitecture::Aarch64
    } else {
        ProcessArchitecture::Aarch32
    };
    // The Switch 2's features include the LSE atomics.
    let options = SemanticOptions {
        guest_features: GuestFeatures::nx2(),
        ..SemanticOptions::host()
    };
    CpuEngine::new(
        memory.clone(),
        Arc::new(Tier(OptimizingProvider::with_options(options), tier)),
        architecture,
        CpuOptions {
            guest_features: options.guest_features,
            workers: 0,
            ..Default::default()
        },
    )
}

/// The mapped data: the page after the code and the space's last page.
fn data(backing: &GuestBacking) -> Vec<u8> {
    let mut bytes = vec![0; 0x2000];
    backing.read(DATA - CODE, &mut bytes).unwrap();
    bytes
}

/// Whether `alignment` faults an access of `bytes` at `address`.
fn misaligned(alignment: Alignment, address: u64, bytes: u8) -> bool {
    match alignment {
        Alignment::None => false,
        Alignment::Region => address % 16 + u64::from(bytes) > 16,
        Alignment::Pair => !address.is_multiple_of(16),
    }
}

/// Runs `case` with its base at `target` and checks its outcome.
fn run_a64(case: &Case, target: Outside, tier: CompilationTier) {
    let (memory, backing) = memory(SPACE, &[case.word, SVC]);
    let address = match target {
        Outside::Address(address) => address,
        Outside::UnmappedHostPage => {
            let base = memory.native_view().unwrap().base();
            (unmapped_host_page() as u64).wrapping_sub(base as u64)
        }
    };
    let engine = engine(&memory, ExecutionMode::A64, tier);
    let mut initial = GuestState {
        pc: CODE,
        mode: ExecutionMode::A64,
        ..Default::default()
    };
    initial.registers.x[0] = 0x1111;
    initial.registers.x[1] = address;
    initial.registers.x[2] = 1;
    initial.registers.x[3] = 0x3333;
    initial.registers.sp = address.wrapping_sub(8);
    let before = data(&backing);
    let mut context = ExecutionContext::with_control(Default::default(), initial.clone());
    let system = SystemRegisters::default();
    let exit = raw_execution::run_native(&engine, &mut context, &*memory, &system);
    let state = &context.state;
    let label = format!("{} at {address:#x}, {tier:?}: {exit:?}", case.name);
    match case.outcome {
        Outcome::Fault {
            offset,
            bytes,
            write,
            alignment,
        } => {
            let expected = address.wrapping_add_signed(offset);
            let width = bytes.unwrap_or(16);
            if misaligned(alignment, expected, width) {
                assert!(
                    matches!(
                        &exit,
                        ExecutionExit::Fault(SemanticFault::UnsupportedAtomicAlignment {
                            pc: CODE,
                            address: faulting,
                            ..
                        }) if *faulting == expected
                    ),
                    "{label}"
                );
            } else {
                // An address that wraps past zero lands below the space's
                // first mapping; the tracker reports the page it lies in.
                let error = |reported: &GuestMemoryError| match reported {
                    GuestMemoryError::Unmapped { address } => {
                        expected < SPACE && *address == expected & !(PAGE_BYTES as u64 - 1)
                    }
                    GuestMemoryError::OutOfRange => expected >= SPACE,
                    _ => false,
                };
                assert!(
                    matches!(
                        &exit,
                        ExecutionExit::Fault(SemanticFault::MemoryAccess {
                            address: faulting,
                            bytes: accessed,
                            write: written,
                            error: reported,
                        }) if *faulting == expected
                            && error(reported)
                            && bytes.is_none_or(|bytes| bytes == *accessed)
                            && *written == write
                    ),
                    "{label}"
                );
            }
            // The access stops its instruction: no register or base update.
            assert_eq!(state.pc, CODE, "{label}");
            assert_eq!(
                &state.registers.x[..4],
                &initial.registers.x[..4],
                "{label}"
            );
            assert_eq!(state.registers.sp, initial.registers.sp, "{label}");
        }
        Outcome::Completes => {
            assert!(
                matches!(
                    exit,
                    ExecutionExit::Event(GuestEvent::SupervisorCall {
                        address: 0x1004,
                        ..
                    })
                ),
                "{label}"
            );
        }
        Outcome::Branch => {
            let unaligned = !address.is_multiple_of(4);
            assert!(
                matches!(exit, ExecutionExit::MisalignedPc(pc) if unaligned && pc == address)
                    || matches!(exit, ExecutionExit::Fetch { address: fetched, .. }
                        if !unaligned && fetched == address),
                "{label}"
            );
            assert_eq!(state.pc, address, "{label}");
        }
    }
    assert_eq!(data(&backing), before, "{label}");
}

/// A32 addresses are 32 bits in a 32-bit address space: an access at its
/// end, across its end, or wrapping past it faults inside the view.
fn run_a32(tier: CompilationTier) {
    // (instruction, R1, expected faulting address), each at an unmapped
    // address inside the space.
    let cases = [
        ("LDR R0,[R1]", 0xe5910000, 0xffff_fffcu32, 0xffff_fffcu64),
        ("LDRD R2,R3,[R1]", 0xe1c120d0, 0xffff_fffc, 0xffff_fffc),
        ("LDR R0,[R1,#8]", 0xe5910008, 0xffff_fffc, 4),
        ("VLDR D0,[R1]", 0xed910b00, 0xffff_fffc, 0xffff_fffc),
    ];
    for (name, word, base, expected) in cases {
        // The instruction, SVC and BX LR, which ends the block's fill.
        let (memory, _) = memory(1 << 32, &[word, 0xef000000, 0xe12fff1e]);
        let engine = engine(&memory, ExecutionMode::Arm, tier);
        let mut initial = GuestState {
            pc: CODE,
            mode: ExecutionMode::Arm,
            ..Default::default()
        };
        initial.registers.x[1] = u64::from(base);
        let mut context = ExecutionContext::with_control(Default::default(), initial);
        let system = SystemRegisters::default();
        let exit = raw_execution::run_native(&engine, &mut context, &*memory, &system);
        assert!(
            matches!(
                &exit,
                ExecutionExit::Fault(SemanticFault::MemoryAccess {
                    address,
                    error: GuestMemoryError::Unmapped { .. },
                    ..
                }) if *address == expected
            ),
            "{name}, {tier:?}: {exit:?}"
        );
        assert_eq!(context.state.pc, CODE, "{name}, {tier:?}");
    }
}

/// Before the fault handler attributed host faults outside the view's
/// registration to their guest access, such accesses reached host memory
/// below the view or raised a fault the handler passed to the host crash
/// path, which ended the process. The cases run in a child, so a fatal fault
/// or a hang fails this test instead of the test binary.
#[test]
fn out_of_view_accesses_fault_at_their_instruction() {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "guest_address_range_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("JINNXD_GUEST_ADDRESS_RANGE_CHILD", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // The output is read while the child runs: a pipe can hold as little as
    // one page when the user's pipe buffers are at their limit, and a full
    // pipe would block the child.
    let mut output = child.stderr.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        std::io::Read::read_to_string(&mut output, &mut text).map(|_| text)
    });
    let deadline = Instant::now() + Duration::from_secs(120);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            child.kill().unwrap();
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let status = child.wait().unwrap();
    let stderr = reader.join().unwrap().unwrap();
    assert!(
        status.success() && stderr.contains("all guest address range cases ran"),
        "{status}\n{stderr}"
    );
}

#[test]
fn guest_address_range_child() {
    if std::env::var_os("JINNXD_GUEST_ADDRESS_RANGE_CHILD").is_none() {
        return;
    }
    for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
        for case in A64 {
            let targets = match case.base {
                Base::Every => OUTSIDE.to_vec(),
                Base::Outside => REPRESENTATIVE.to_vec(),
                Base::Below(below) => vec![Outside::Address(SPACE - below)],
            };
            for target in targets {
                eprintln!("case {} at {target:?}, {tier:?}", case.name);
                run_a64(case, target, tier);
            }
        }
        eprintln!("A32 cases, {tier:?}");
        run_a32(tier);
    }
    eprintln!("all guest address range cases ran");
}
