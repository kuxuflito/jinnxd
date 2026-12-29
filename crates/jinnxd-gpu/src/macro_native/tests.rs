use super::*;
fn imm(assignment: u32, dst: u32, source: u32, value: i32) -> u32 {
    1 | assignment << 4 | dst << 8 | source << 11 | (value as u32) << 14
}
fn reg(op: u32, assignment: u32, dst: u32, a: u32, b: u32) -> u32 {
    op << 17 | b << 14 | a << 11 | dst << 8 | assignment << 4
}
#[derive(Default)]
struct Device {
    reads: Vec<u32>,
    writes: Vec<(u32, u32)>,
}
impl MacroDevice for Device {
    type Error = MacroError;
    fn read(&mut self, offset: u32) -> Result<u32, MacroError> {
        self.reads.push(offset);
        Ok(offset ^ 0xa5a5)
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), MacroError> {
        self.writes.push((offset, value));
        Ok(())
    }
}
fn execute(abi: Abi, code: &[u32], a: u32, arguments: &[u32]) -> Device {
    let words = code.len();
    let mut code = NativeCode::compile_for_abi(code, abi).unwrap();
    if let Some(directory) = std::env::var_os("JINNXD_MME_DUMP") {
        let path = std::path::PathBuf::from(directory).join(format!("{abi:?}-{words}.bin"));
        std::fs::write(path, &*code.executable.code).unwrap();
    }
    let mut fifo = arguments
        .iter()
        .enumerate()
        .map(|(i, &value)| MacroArgument {
            address: i as u64 * 4,
            value,
            unread: false,
        })
        .collect();
    let mut device = Device::default();
    code.run(a, &mut fifo, &mut device).unwrap();
    assert!(fifo.is_empty());
    device
}
#[test]
fn native_alu_carry_and_borrow_work_on_both_abis() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for (op, a, b, expected, carry) in [
            (0, 0xffffffff, 2, 1, 1),
            (1, 0xffffffff, 2, 2, 1),
            (2, 0, 1, 0xffffffff, 0),
            (3, 0, 1, 0xfffffffe, 0),
            (8, 0x76543210, 0xff00ff00, 0x8954cd10, 0),
            (9, 0x76543210, 0xff00ff00, 0xff54ff10, 0),
            (10, 0x76543210, 0xff00ff00, 0x76003200, 0),
            (11, 0x76543210, 0xff00ff00, 0x00540010, 0),
            (12, 0x76543210, 0xff00ff00, 0x89ffcdff, 0),
        ] {
            // Initialize carry=1 only for addition with carry. Writing R0 must
            // update carry; inspect it with an add-with-carry of two zeros.
            let pre = if op == 1 {
                reg(0, 1, 0, 1, 1)
            } else {
                imm(1, 0, 0, 0)
            };
            let code = [
                imm(2, 7, 0, 0x1060),
                imm(0, 2, 0, 0),
                pre,
                reg(op, 4, 3, 1, 2),
                reg(1, 4, 0, 0, 0) | 0x80,
                imm(1, 0, 0, 0),
            ];
            let result = execute(abi, &code, a, &[b]);
            assert_eq!(
                result.writes,
                [(0x180, expected), (0x184, carry)],
                "{abi:?} op{op}"
            );
        }
        let a = 35u32;
        let b = 0x76543210u32;
        for (op, extra, expected) in [
            (1, ((-7i32) as u32) << 14, 28),
            (
                2,
                4 << 17 | 7 << 22 | 20 << 27,
                (a & !(127 << 20)) | (((b >> 4) & 127) << 20),
            ),
            (
                3,
                4 << 17 | 7 << 22 | 20 << 27,
                ((b >> (a & 31)) & 127) << 20,
            ),
            (
                4,
                4 << 17 | 7 << 22 | 20 << 27,
                ((b >> 4) & 127) << (a & 31),
            ),
            (5, 3 << 14, ((a + 3) * 4) ^ 0xa5a5),
        ] {
            let word = op
                | 4 << 4
                | 3 << 8
                | 1 << 11
                | if matches!(op, 2..=4) { 2 << 14 } else { 0 }
                | extra;
            let code = [
                imm(2, 7, 0, 0x1060),
                imm(0, 2, 0, 0),
                word | 0x80,
                imm(1, 0, 0, 0),
            ];
            assert_eq!(
                execute(abi, &code, a, &[b]).writes,
                [(0x180, expected)],
                "{abi:?} ALU{op}"
            );
        }
    }
}

#[test]
fn native_assignments_preserve_fetch_send_order_and_r0() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for assignment in 0..8 {
            for dst in [0, 3] {
                let read = 5 | assignment << 4 | dst << 8 | 1 << 11 | 3 << 14;
                let code = [
                    imm(2, 7, 0, 0x1060),
                    read,
                    imm(4, 0, dst, 0) | 0x80,
                    imm(1, 0, 0, 0),
                ];
                let needs_fetch = matches!(assignment, 0 | 3 | 5 | 6);
                let arguments = if needs_fetch { &[77][..] } else { &[][..] };
                let device = execute(abi, &code, 0x42, arguments);
                let result = ((0x42 + 3) * 4) ^ 0xa5a5;
                let set_method = matches!(assignment, 2 | 5..=7);
                let method = if set_method { result & 0xfff } else { 0x60 };
                let increment = if set_method { (result >> 12) & 63 } else { 1 };
                let mut expected = Vec::new();
                if let Some(value) = match assignment {
                    3 | 4 => Some(result),
                    6 => Some(77),
                    7 => Some((result >> 12) & 63),
                    _ => None,
                } {
                    expected.push((method * 4, value));
                }
                let value = if dst == 0 {
                    0
                } else if matches!(assignment, 0 | 3 | 5) {
                    77
                } else {
                    result
                };
                expected.push((
                    (method + if expected.is_empty() { 0 } else { increment }) * 4,
                    value,
                ));
                assert_eq!(device.reads, [(0x42 + 3) * 4]);
                assert_eq!(
                    device.writes, expected,
                    "{abi:?} assignment{assignment} dst{dst}"
                );
            }
        }
    }
}

#[test]
fn native_branches_route_delay_slots_and_nested_targets() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for no_delay in [false, true] {
            let code = [
                imm(2, 7, 0, 0x1060),
                7 | 0x10 | 1 << 11 | 3 << 14 | if no_delay { 0x20 } else { 0 },
                imm(4, 0, 0, 17) | 0x80,
                imm(4, 0, 0, 99),
                imm(4, 0, 0, 23) | 0x80,
                imm(4, 0, 0, 29),
            ];
            for a in [0, 1] {
                let expected = if a == 0 {
                    vec![17, 99]
                } else if no_delay {
                    vec![23, 29]
                } else {
                    vec![17, 23, 29]
                };
                let device = execute(abi, &code, a, &[]);
                assert_eq!(
                    device.writes.iter().map(|v| v.1).collect::<Vec<_>>(),
                    expected
                );
            }
        }
        // The inner taken branch exits the emitted outer delay body. Its target
        // is defined by the label collection pass.
        let code = [
            imm(2, 7, 0, 0x1060),
            7 | 0x10 | 1 << 11 | 4 << 14,
            7 | 0x10 | 1 << 11 | 4 << 14,
            imm(4, 0, 0, 17),
            imm(4, 0, 0, 99),
            imm(4, 0, 0, 23),
            imm(4, 0, 0, 29) | 0x80,
            imm(4, 0, 0, 31),
        ];
        let device = execute(abi, &code, 1, &[]);
        assert_eq!(device.writes, [(0x180, 17), (0x184, 29), (0x188, 31)]);
    }
}

#[cfg(target_os = "linux")]
mod stackwalk {
    use super::*;
    #[link(name = "gcc_s")]
    unsafe extern "C" {
        fn _Unwind_Backtrace(
            callback: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
            argument: *mut c_void,
        ) -> i32;
        fn _Unwind_GetIP(context: *mut c_void) -> usize;
        fn _Unwind_GetRegionStart(context: *mut c_void) -> usize;
    }
    unsafe extern "C" fn capture(context: *mut c_void, argument: *mut c_void) -> i32 {
        // SAFETY: Synchronous unwind callback receives this exclusive live Vec.
        unsafe {
            (&mut *argument.cast::<Vec<(usize, usize)>>())
                .push((_Unwind_GetIP(context), _Unwind_GetRegionStart(context)));
        }
        0
    }
    struct Walker {
        frames: Vec<(usize, usize)>,
        panic: bool,
    }
    impl MacroDevice for Walker {
        type Error = MacroError;
        fn read(&mut self, _: u32) -> Result<u32, MacroError> {
            Ok(0)
        }
        fn write(&mut self, _: u32, _: u32) -> Result<(), MacroError> {
            // SAFETY: Capture uses only the live exclusive Vec for this walk.
            unsafe {
                _Unwind_Backtrace(
                    capture,
                    (&mut self.frames as *mut Vec<(usize, usize)>).cast(),
                );
            }
            if self.panic {
                std::panic::panic_any(0x4d4d45u32);
            }
            Ok(())
        }
    }
    #[inline(never)]
    fn known_native_caller(code: &mut NativeCode, device: &mut Walker) -> Result<(), MacroError> {
        let result = code.run(42, &mut VecDeque::new(), device);
        std::hint::black_box(device.frames.len());
        result
    }
    #[test]
    fn callbacks_unwind_and_catch_panics_across_both_abis() {
        for abi in [Abi::SystemV, Abi::Windows] {
            let mut code = NativeCode::compile_for_abi(
                &[
                    imm(2, 7, 0, 0x1060),
                    imm(4, 0, 1, 0) | 0x80,
                    imm(1, 0, 0, 0),
                ],
                abi,
            )
            .unwrap();
            let base = code.executable.code.ptr(AssemblyOffset(0)) as usize;
            let range = base..base + code.executable.code.len();
            for panic in [false, true] {
                let mut device = Walker {
                    frames: Vec::new(),
                    panic,
                };
                let result = catch_unwind(AssertUnwindSafe(|| {
                    known_native_caller(&mut code, &mut device)
                }));
                if panic {
                    assert_eq!(result.unwrap_err().downcast_ref::<u32>(), Some(&0x4d4d45));
                } else {
                    assert_eq!(result.unwrap(), Ok(()));
                }
                let native = device
                    .frames
                    .iter()
                    .position(|(ip, region)| range.contains(ip) && *region == base)
                    .expect("generated frame absent");
                let caller = known_native_caller as *const () as usize;
                assert!(
                    device.frames[native + 1..]
                        .iter()
                        .any(|(_, region)| *region == caller),
                    "known caller absent: {:x?}",
                    device.frames
                );
            }
        }
    }
}

#[test]
fn native_all_seven_registers_survive_read_and_send_calls() {
    for abi in [Abi::SystemV, Abi::Windows] {
        let mut words = vec![imm(2, 0, 0, 0x3ffff)];
        for dst in 2..8 {
            words.push(imm(0, dst, 0, 0));
        }
        words.push(5 | 1 << 4 | 1 << 11); // Read whose result is discarded by R0.
        for source in 1..8 {
            words.push(imm(4, 0, source, 0) | if source == 7 { 0x80 } else { 0 });
        }
        words.push(imm(1, 0, 0, 0));
        let device = execute(abi, &words, 7, &[10, 20, 30, 40, 50, 60]);
        assert_eq!(device.reads, [28]);
        assert_eq!(
            device.writes,
            [7, 10, 20, 30, 40, 50, 60]
                .into_iter()
                .enumerate()
                .map(|(i, v)| ((0xfff + i as u32 * 63) * 4, v))
                .collect::<Vec<_>>()
        );
    }
}

struct FailingPublication {
    failure: MacroError,
    reached: Vec<MacroError>,
    real: NativePublication,
}
impl FailingPublication {
    fn reach(&mut self, stage: MacroError) -> Result<(), MacroError> {
        self.reached.push(stage);
        if self.failure == stage {
            Err(stage)
        } else {
            Ok(())
        }
    }
}
impl Publication for FailingPublication {
    fn map(&mut self, bytes: &[u8]) -> Result<dynasmrt::mmap::MutableBuffer, MacroError> {
        self.reach(MacroError::NativeMapping)?;
        self.real.map(bytes)
    }
    fn protect(
        &mut self,
        writable: dynasmrt::mmap::MutableBuffer,
    ) -> Result<ExecutableBuffer, MacroError> {
        self.reach(MacroError::NativeProtection)?;
        self.real.protect(writable)
    }
    fn flush(&mut self, code: &ExecutableBuffer) -> Result<(), MacroError> {
        self.reach(MacroError::NativeCacheFlush)?;
        self.real.flush(code)
    }
    fn register(
        &mut self,
        code: &ExecutableBuffer,
        image: &compiler::Image,
    ) -> Result<unwind::Registration, MacroError> {
        self.reach(MacroError::NativeRegistration)?;
        self.real.register(code, image)
    }
}

#[test]
fn failed_native_publication_retries_after_new_start() {
    let stages = [
        MacroError::NativeMapping,
        MacroError::NativeProtection,
        MacroError::NativeCacheFlush,
        MacroError::NativeRegistration,
    ];
    for (stage, failure) in stages.into_iter().enumerate() {
        let mut engine = crate::MacroEngine::new(crate::GpuArchitecture::Maxwell);
        engine.set_hle_enabled(false, false);
        engine.write_upload(0x114, 0).unwrap();
        for word in [
            imm(2, 0, 0, 0x1060),
            imm(4, 0, 1, 0) | 0x80,
            imm(1, 0, 0, 0),
        ] {
            engine.write_upload(0x118, word).unwrap();
        }
        engine.write_upload(0x11c, 0).unwrap();
        engine.write_upload(0x120, 0).unwrap();
        engine.start(0, 17).unwrap();
        let mut publication = FailingPublication {
            failure,
            reached: Vec::new(),
            real: NativePublication,
        };
        let mut device = Device::default();
        assert_eq!(
            engine.execute_with_native(0, &mut device, |code| {
                NativeCode::compile_with_publication(code, Abi::host(), &mut publication)
            }),
            Err(failure)
        );
        assert_eq!(publication.reached, stages[..=stage]);
        assert!(device.writes.is_empty());
        assert_eq!(
            engine.execute_with_native(0, &mut device, |_| {
                panic!("execution without a new start must remain inert")
            }),
            Ok(())
        );
        assert!(device.writes.is_empty());
        engine.start(0, 23).unwrap();
        let mut attempts = 0;
        assert_eq!(
            engine.execute_with_native(0, &mut device, |code| {
                attempts += 1;
                NativeCode::compile(code)
            }),
            Ok(())
        );
        assert_eq!(attempts, 1);
        assert_eq!(device.writes, [(0x180, 23)]);
    }
}

#[test]
fn native_compile_rejects_invalid_code_and_branch_targets() {
    for abi in [Abi::SystemV, Abi::Windows] {
        // Unreachable instructions inside the emitted range are validated too.
        let code = [
            7 | 0x20 | 2 << 14,
            6,
            imm(1, 0, 0, 0) | 0x80,
            imm(1, 0, 0, 0),
        ];
        assert!(matches!(
            NativeCode::compile_for_abi(&code, abi),
            Err(MacroError::InvalidInstruction(6))
        ));
        assert!(matches!(
            NativeCode::compile_for_abi(&[7 | 0x20 | (0x3ffff << 14)], abi),
            Err(MacroError::NativeEncoding)
        ));
        assert!(matches!(
            NativeCode::compile_for_abi(&[0x80], abi),
            Err(MacroError::InvalidCodeAddress)
        ));
    }
}

#[cfg(target_os = "windows")]
mod windows_os {
    use super::*;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        CONTEXT, RtlCaptureContext, RtlLookupFunctionEntry, RtlVirtualUnwind,
    };
    struct Walker {
        frames: Vec<(u64, u64)>,
        panic: bool,
    }
    impl MacroDevice for Walker {
        type Error = MacroError;
        fn read(&mut self, _: u32) -> Result<u32, MacroError> {
            Ok(0)
        }
        fn write(&mut self, _: u32, _: u32) -> Result<(), MacroError> {
            let mut context = CONTEXT::default();
            // SAFETY: Capture current context on this thread, then walk only
            // registered live frames while the synchronous caller owns them.
            unsafe {
                RtlCaptureContext(&mut context);
                for _ in 0..128 {
                    if context.Rip == 0 {
                        break;
                    }
                    let mut base = 0;
                    let entry =
                        RtlLookupFunctionEntry(context.Rip, &mut base, std::ptr::null_mut());
                    self.frames.push((
                        context.Rip,
                        if entry.is_null() {
                            0
                        } else {
                            base + (*entry).BeginAddress as u64
                        },
                    ));
                    if entry.is_null() {
                        context.Rip = *(context.Rsp as *const u64);
                        context.Rsp += 8;
                    } else {
                        let mut data = std::ptr::null_mut();
                        let mut frame = 0;
                        RtlVirtualUnwind(
                            0,
                            base,
                            context.Rip,
                            entry,
                            &mut context,
                            &mut data,
                            &mut frame,
                            std::ptr::null_mut(),
                        );
                    }
                }
            }
            if self.panic {
                std::panic::panic_any(0x4d4d45u32);
            }
            Ok(())
        }
    }
    #[inline(never)]
    fn known_windows_caller(code: &mut NativeCode, device: &mut Walker) -> Result<(), MacroError> {
        let result = code.run(17, &mut VecDeque::new(), device);
        std::hint::black_box(device.frames.len());
        result
    }
    #[test]
    fn windows_unwind_registration_survives_panic_until_retirement() {
        for abi in [Abi::SystemV, Abi::Windows] {
            let mut code = NativeCode::compile_for_abi(
                &[
                    imm(2, 7, 0, 0x1060),
                    imm(4, 0, 1, 0) | 0x80,
                    imm(1, 0, 0, 0),
                ],
                abi,
            )
            .unwrap();
            let start = code.executable.code.ptr(AssemblyOffset(0)) as u64;
            let range = start..start + code.executable.code.len() as u64;
            let mut base = 0;
            // SAFETY: Query registration for the owned live image.
            assert!(
                !unsafe { RtlLookupFunctionEntry(start, &mut base, std::ptr::null_mut()) }
                    .is_null()
            );
            assert_eq!(base, start);
            for panic in [false, true] {
                let mut device = Walker {
                    frames: Vec::new(),
                    panic,
                };
                let result = catch_unwind(AssertUnwindSafe(|| {
                    known_windows_caller(&mut code, &mut device)
                }));
                if panic {
                    assert_eq!(result.unwrap_err().downcast_ref::<u32>(), Some(&0x4d4d45));
                } else {
                    assert_eq!(result.unwrap(), Ok(()));
                }
                let native = device
                    .frames
                    .iter()
                    .position(|(ip, region)| range.contains(ip) && *region == start)
                    .expect("Windows generated frame absent");
                let caller = known_windows_caller as *const () as u64;
                assert!(
                    device.frames[native + 1..]
                        .iter()
                        .any(|(_, region)| *region == caller),
                    "Windows caller absent: {:x?}",
                    device.frames
                );
            }
            drop(code);
            // SAFETY: Lookup searches registration metadata by numeric PC; it
            // does not dereference the retired code address.
            assert!(
                unsafe { RtlLookupFunctionEntry(start, &mut base, std::ptr::null_mut()) }.is_null()
            );
        }
    }
}

#[test]
fn native_read_failures_preserve_fifo_and_code_reuse() {
    struct Reader {
        inner: Device,
        fault: Option<bool>,
    }
    impl MacroDevice for Reader {
        type Error = MacroError;
        fn read(&mut self, offset: u32) -> Result<u32, MacroError> {
            match self.fault {
                Some(false) => Err(MacroError::InvalidInstruction(0xfeed)),
                Some(true) => std::panic::panic_any(0x4d4d45u32),
                None => self.inner.read(offset),
            }
        }
        fn write(&mut self, offset: u32, value: u32) -> Result<(), MacroError> {
            self.inner.write(offset, value)
        }
    }
    for abi in [Abi::SystemV, Abi::Windows] {
        for panic in [false, true] {
            let words = [
                imm(2, 0, 0, 0x1060),
                5 | 3 << 4 | 2 << 8 | 1 << 11,
                imm(4, 0, 2, 0) | 0x80,
                imm(1, 0, 0, 0),
            ];
            let mut code = NativeCode::compile_for_abi(&words, abi).unwrap();
            let mut fifo = VecDeque::from([MacroArgument {
                address: 4096,
                value: 7,
                unread: false,
            }]);
            let mut device = Reader {
                inner: Device::default(),
                fault: Some(panic),
            };
            let result = catch_unwind(AssertUnwindSafe(|| code.run(5, &mut fifo, &mut device)));
            if panic {
                assert_eq!(result.unwrap_err().downcast_ref::<u32>(), Some(&0x4d4d45));
            } else {
                assert_eq!(result.unwrap(), Err(MacroError::InvalidInstruction(0xfeed)));
            }
            assert_eq!(fifo.front().unwrap().value, 7);
            assert!(device.inner.writes.is_empty());
            device.fault = None;
            assert_eq!(code.run(11, &mut fifo, &mut device), Ok(()));
            assert_eq!(device.inner.reads, [44]);
            assert_eq!(device.inner.writes, [(384, 44 ^ 0xa5a5), (388, 7)]);
            assert!(fifo.is_empty());
        }
    }
}

#[test]
fn native_nested_branch_keeps_delay_tail_past_exit() {
    let words = [
        7 | 0x10 | 0x20 | 1 << 11 | 2 << 14,
        imm(1, 0, 0, 0),
        imm(2, 0, 0, 0x1060),
        imm(1, 0, 0, 0) | 0x80,
        7 | 0x10 | 1 << 11 | (-2i32 as u32) << 14,
        7 | 0x10 | 1 << 11 | (-3i32 as u32) << 14,
        imm(4, 1, 0, 0),
    ];
    // The main scan ends at index3, but its delay branches recursively emit
    // indices4..6. The final send clears R1 so the backward target terminates.
    for abi in [Abi::SystemV, Abi::Windows] {
        assert_eq!(execute(abi, &words, 1, &[]).writes, [(0x180, 0)]);
    }
}
