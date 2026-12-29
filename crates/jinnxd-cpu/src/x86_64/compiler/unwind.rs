use super::super::ExecutableCode;
use std::io;

pub(in crate::x86_64) fn image(bytes: &[u8], frame: u32) -> Vec<u8> {
    image_with_saves(bytes, frame, &[])
}
pub(super) fn image_with_saves(bytes: &[u8], frame: u32, saves: &[super::frame::Save]) -> Vec<u8> {
    #[cfg(target_os = "windows")]
    {
        let mut image = bytes.to_vec();
        while image.len() % 4 != 0 {
            image.push(0);
        }
        image.extend_from_slice(&windows_info(frame, saves));
        image
    }
    #[cfg(target_os = "linux")]
    {
        let _ = (frame, saves);
        bytes.to_vec()
    }
}

#[cfg(any(target_os = "windows", test))]
fn windows_info(frame: u32, saves: &[super::frame::Save]) -> Vec<u8> {
    if frame == 0 {
        return vec![1, 0, 0, 0];
    }
    let allocation = u8::try_from(super::frame::allocation_end(frame))
        .expect("bounded frame allocation prologue");
    let end = u8::try_from(
        saves
            .last()
            .map_or(usize::from(allocation), |save| save.end),
    )
    .expect("bounded native register save prologue");
    let slots = if frame <= 128 {
        1
    } else if frame / 8 <= u32::from(u16::MAX) {
        2
    } else {
        3
    };
    let count = u8::try_from(slots + saves.len() * 2).expect("bounded native unwind codes");
    let mut info = vec![1, end, count, 0];
    for save in saves.iter().rev() {
        info.extend_from_slice(&[
            u8::try_from(save.end).expect("bounded native register save offset"),
            save.register << 4 | if save.vector { 8 } else { 4 },
        ]);
        info.extend_from_slice(
            &u16::try_from(save.offset / if save.vector { 16 } else { 8 })
                .expect("bounded native register save slot")
                .to_le_bytes(),
        );
    }
    if frame <= 128 {
        assert!(frame.is_multiple_of(8));
        info.extend_from_slice(&[allocation, (((frame - 8) / 8) as u8) << 4 | 2]);
    } else if frame / 8 <= u32::from(u16::MAX) {
        assert!(frame.is_multiple_of(8));
        info.extend_from_slice(&[allocation, 1]);
        info.extend_from_slice(&((frame / 8) as u16).to_le_bytes());
    } else {
        info.extend_from_slice(&[allocation, 0x11]);
        info.extend_from_slice(&frame.to_le_bytes());
    }
    if count % 2 != 0 {
        info.extend_from_slice(&[0; 2]);
    }
    info
}

/// `[restored, end)` begins immediately after ADD RSP and covers the final
/// transfer instruction. Later linear body code resumes the allocated-frame
/// rule at `end`. Ranges are ordered, nonempty and nonoverlapping.
#[derive(Clone, Copy, Debug)]
pub(in crate::x86_64) struct Epilogue {
    pub restored: usize,
    pub end: usize,
}

fn validate_epilogues(length: usize, frame: u32, epilogues: &[Epilogue]) -> io::Result<()> {
    if length == 0
        || length > u32::MAX as usize
        || (frame != 0 && length < super::frame::allocation_end(frame))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid native code range",
        ));
    }
    let mut end = super::frame::allocation_end(frame);
    for epilogue in epilogues {
        if epilogue.restored < end || epilogue.restored >= epilogue.end || epilogue.end > length {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid native epilogue range",
            ));
        }
        end = epilogue.end;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(in crate::x86_64) struct Registration {
    entries: Box<[u8]>,
}
impl std::fmt::Debug for Registration {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Registration")
            .finish_non_exhaustive()
    }
}
#[cfg(target_os = "linux")]
#[link(name = "gcc_s")]
unsafe extern "C" {
    fn __register_frame(begin: *const u8);
    fn __deregister_frame(begin: *const u8);
}
#[cfg(target_os = "linux")]
impl Registration {
    pub(super) fn new_with_saves(
        code: &ExecutableCode,
        length: usize,
        frame: u32,
        saves: &[super::frame::Save],
    ) -> io::Result<Self> {
        let epilogues = if frame == 0 {
            vec![]
        } else {
            vec![Epilogue {
                restored: length.checked_sub(1).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "empty native code range")
                })?,
                end: length,
            }]
        };
        Self::new_with_epilogues_and_saves(code, length, frame, &epilogues, saves)
    }
    #[cfg(test)]
    pub fn new_with_epilogues(
        code: &ExecutableCode,
        length: usize,
        frame: u32,
        epilogues: &[Epilogue],
    ) -> io::Result<Self> {
        Self::new_with_epilogues_and_saves(code, length, frame, epilogues, &[])
    }
    pub(super) fn new_with_epilogues_and_saves(
        code: &ExecutableCode,
        length: usize,
        frame: u32,
        epilogues: &[Epilogue],
        saves: &[super::frame::Save],
    ) -> io::Result<Self> {
        Self::new_range_with_epilogues_and_saves(code, 0, length, frame, epilogues, saves)
    }
    pub(super) fn new_range_with_epilogues_and_saves(
        code: &ExecutableCode,
        offset: usize,
        length: usize,
        frame: u32,
        epilogues: &[Epilogue],
        saves: &[super::frame::Save],
    ) -> io::Result<Self> {
        validate_epilogues(length, frame, epilogues)?;
        if offset
            .checked_add(length)
            .is_none_or(|end| end > code.len())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "native unwind range exceeds its owner",
            ));
        }
        let mut bytes = Vec::new();
        // DWARF CIE: absolute addresses, CFA=RSP+8, saved RIP at CFA-8.
        bytes.extend_from_slice(&[0; 4]);
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&[1, 0, 1, 0x78, 16, 0x0c, 7, 8, 0x90, 1]);
        while bytes.len() % 8 != 0 {
            bytes.push(0);
        }
        let cie_length = (bytes.len() - 4) as u32;
        bytes[..4].copy_from_slice(&cie_length.to_le_bytes());
        let start = bytes.len();
        bytes.extend_from_slice(&[0; 4]);
        bytes.extend_from_slice(&((start + 4) as u32).to_le_bytes());
        bytes.extend_from_slice(&(code.ptr(dynasmrt::AssemblyOffset(offset)) as u64).to_le_bytes());
        bytes.extend_from_slice(&(length as u64).to_le_bytes());
        if frame != 0 {
            let mut position = super::frame::allocation_end(frame);
            bytes.push(0x04); // advance_loc4 through the frame allocation.
            bytes.extend_from_slice(&(position as u32).to_le_bytes());
            bytes.push(0x0e); // def_cfa_offset
            uleb(&mut bytes, u64::from(frame) + 8);
            for save in saves {
                bytes.push(0x04);
                bytes.extend_from_slice(&((save.end - position) as u32).to_le_bytes());
                saved_rule(&mut bytes, frame, save);
                position = save.end;
            }
            for epilogue in epilogues {
                bytes.push(0x04); // advance_loc4
                bytes.extend_from_slice(&((epilogue.restored - position) as u32).to_le_bytes());
                bytes.extend_from_slice(&[0x0e, 8]);
                for save in saves {
                    bytes.extend_from_slice(&[0x08, dwarf_register(save)]);
                }
                position = epilogue.restored;
                if epilogue.end < length {
                    bytes.push(0x04);
                    bytes.extend_from_slice(&((epilogue.end - position) as u32).to_le_bytes());
                    bytes.push(0x0e);
                    uleb(&mut bytes, u64::from(frame) + 8);
                    for save in saves {
                        saved_rule(&mut bytes, frame, save);
                    }
                }
                position = epilogue.end;
            }
        }
        while bytes.len() % 8 != 0 {
            bytes.push(0);
        }
        let fde_length = (bytes.len() - start - 4) as u32;
        bytes[start..start + 4].copy_from_slice(&fde_length.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        let result = Self {
            entries: bytes.into_boxed_slice(),
        };
        // SAFETY: The complete CIE/FDE uses live immutable code addresses, and
        // the Box retains its stable storage through deregistration in Drop.
        unsafe {
            __register_frame(result.entries.as_ptr());
        }
        Ok(result)
    }
}
#[cfg(target_os = "linux")]
impl Drop for Registration {
    fn drop(&mut self) {
        // SAFETY: This exact pointer was registered and remains live. The
        // containing executable owner drops this registration before its code.
        unsafe {
            __deregister_frame(self.entries.as_ptr());
        }
    }
}
#[cfg(target_os = "linux")]
fn dwarf_register(save: &super::frame::Save) -> u8 {
    if save.vector {
        17 + save.register
    } else {
        [0, 2, 1, 3, 7, 6, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15][save.register as usize]
    }
}
#[cfg(target_os = "linux")]
fn saved_rule(bytes: &mut Vec<u8>, frame: u32, save: &super::frame::Save) {
    bytes.push(0x80 | dwarf_register(save));
    uleb(bytes, u64::from(frame + 8 - save.offset) / 8);
}
#[cfg(target_os = "linux")]
fn uleb(bytes: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = value as u8 & 0x7f;
        value >>= 7;
        bytes.push(byte | if value == 0 { 0 } else { 0x80 });
        if value == 0 {
            break;
        }
    }
}

#[cfg(target_os = "windows")]
pub(in crate::x86_64) struct Registration {
    _membership: super::super::windows::Membership,
}
#[cfg(target_os = "windows")]
impl Registration {
    #[cfg(test)]
    pub fn new_with_epilogues(
        code: &ExecutableCode,
        length: usize,
        frame: u32,
        epilogues: &[Epilogue],
    ) -> io::Result<Self> {
        Self::new_with_epilogues_and_saves(code, length, frame, epilogues, &[])
    }
    pub(super) fn new_with_epilogues_and_saves(
        code: &ExecutableCode,
        length: usize,
        frame: u32,
        epilogues: &[Epilogue],
        saves: &[super::frame::Save],
    ) -> io::Result<Self> {
        validate_epilogues(length, frame, epilogues)?;
        let _ = saves;
        // Windows recognizes each legal ADD RSP; indirect-memory JMP/RET
        // epilogue from its instructions; the prologue record is shared.
        Self::new(code, length, frame)
    }
    pub(super) fn new_with_saves(
        code: &ExecutableCode,
        length: usize,
        frame: u32,
        _: &[super::frame::Save],
    ) -> io::Result<Self> {
        Self::new(code, length, frame)
    }
    pub fn new(code: &ExecutableCode, length: usize, _: u32) -> io::Result<Self> {
        validate_epilogues(length, 0, &[])?;
        let membership = code.register_unwind(length)?;
        Ok(Self {
            _membership: membership,
        })
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::x86_64::{Abi, NativeAssembler};
    use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};
    use std::{ffi::c_void, sync::Arc};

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
        // SAFETY: Backtrace supplies a live context; argument is the exclusive
        // Vec passed by the synchronous helper and does not escape this walk.
        unsafe {
            let output = &mut *argument.cast::<Vec<(usize, usize)>>();
            output.push((_Unwind_GetIP(context), _Unwind_GetRegionStart(context)));
        }
        0
    }
    extern "sysv64" fn system_v_helper(output: *mut Vec<(usize, usize)>) {
        // SAFETY: The generated call forwards its caller's exclusive live Vec.
        unsafe {
            _Unwind_Backtrace(capture, output.cast());
        }
    }
    extern "win64" fn windows_helper(output: *mut Vec<(usize, usize)>) {
        // SAFETY: The generated call forwards its caller's exclusive live Vec.
        unsafe {
            _Unwind_Backtrace(capture, output.cast());
        }
    }
    struct OwnedFrame {
        _unwind: Registration,
        code: ExecutableCode,
        length: usize,
        abi: Abi,
    }
    impl OwnedFrame {
        fn new(abi: Abi) -> Self {
            Self::with_size(abi, if matches!(abi, Abi::Windows) { 40 } else { 24 })
        }
        fn with_size(abi: Abi, frame: i32) -> Self {
            let mut asm = NativeAssembler::new(0);
            // Both frames align the stack for a call; Windows reserves its
            // 32-byte shadow space. No nonvolatile register is changed.
            let helper = match abi {
                Abi::SystemV => system_v_helper as *const () as usize,
                Abi::Windows => windows_helper as *const () as usize,
            };
            super::super::frame::allocate(&mut asm, frame as u32);
            dynasm!(asm; .arch x64; mov rax, QWORD helper as i64
                ; call rax; add rsp, DWORD frame; ret);
            let bytes = asm.finalize().unwrap();
            let code = crate::x86_64::CodeStorage::new()
                .publish(&image(&bytes, frame as u32))
                .unwrap();
            let unwind =
                Registration::new_with_saves(&code, bytes.len(), frame as u32, &[]).unwrap();
            Self {
                _unwind: unwind,
                code,
                length: bytes.len(),
                abi,
            }
        }
    }
    #[inline(never)]
    fn known_rust_caller(code: &OwnedFrame, output: &mut Vec<(usize, usize)>) {
        let pointer = code.code.ptr(dynasmrt::AssemblyOffset(0));
        // SAFETY: OwnedFrame retains immutable code and its registered frame;
        // the selected ABI forwards a live, exclusive Vec to a typed helper.
        unsafe {
            match code.abi {
                Abi::SystemV => {
                    let function: unsafe extern "sysv64" fn(*mut Vec<(usize, usize)>) =
                        std::mem::transmute(pointer);
                    function(output);
                }
                Abi::Windows => {
                    let function: unsafe extern "win64" fn(*mut Vec<(usize, usize)>) =
                        std::mem::transmute(pointer);
                    function(output);
                }
            }
        }
        // Keep this frame live after the call, including in optimized builds.
        std::hint::black_box(output.len());
    }
    #[test]
    fn stackwalk_crosses_generated_frames_and_retained_owners() {
        for abi in [Abi::SystemV, Abi::Windows] {
            for _ in 0..4 {
                let published = Arc::new(OwnedFrame::new(abi));
                let retained = Arc::clone(&published);
                let weak = Arc::downgrade(&published);
                let start = published.code.ptr(dynasmrt::AssemblyOffset(0)) as usize;
                let end = start + published.length;
                drop(published);
                assert!(weak.upgrade().is_some());
                let mut frames = Vec::new();
                known_rust_caller(&retained, &mut frames);
                let generated = frames
                    .iter()
                    .position(|(ip, region)| *ip >= start && *ip < end && *region == start)
                    .expect("registered generated frame absent");
                let caller = known_rust_caller as *const () as usize;
                assert!(
                    frames[generated + 1..]
                        .iter()
                        .any(|(_, region)| *region == caller),
                    "walk did not reach the known Rust caller: {frames:x?}"
                );
                drop(retained);
                assert!(weak.upgrade().is_none());
            }
        }
    }
    #[test]
    fn actual_stackwalk_crosses_probed_large_frames() {
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                for abi in [Abi::SystemV, Abi::Windows] {
                    let code = OwnedFrame::with_size(abi, 65544);
                    let start = code.code.ptr(dynasmrt::AssemblyOffset(0)) as usize;
                    let mut frames = Vec::new();
                    known_rust_caller(&code, &mut frames);
                    assert!(frames.iter().any(|(ip, region)| *ip >= start
                        && *ip < start + code.length
                        && *region == start));
                    assert!(frames.len() > 3);
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }
    #[test]
    fn overlapping_epilogue_ranges_are_rejected() {
        let code = OwnedFrame::new(Abi::SystemV);
        let ranges = [
            Epilogue {
                restored: code.length - 2,
                end: code.length,
            },
            Epilogue {
                restored: code.length - 1,
                end: code.length,
            },
        ];
        let error =
            Registration::new_with_epilogues(&code.code, code.length, 24, &ranges).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    struct OwnedTransfers {
        _unwind: Registration,
        code: ExecutableCode,
        _target_pointer: Box<usize>,
        target: Arc<OwnedFrame>,
        length: usize,
        abi: Abi,
    }
    impl OwnedTransfers {
        fn new(abi: Abi, target: Arc<OwnedFrame>) -> Self {
            let target_pointer = Box::new(target.code.ptr(dynasmrt::AssemblyOffset(0)) as usize);
            let pointer = &*target_pointer as *const usize as usize;
            let mut asm = NativeAssembler::new(0);
            let labels = std::array::from_fn::<_, 3, _>(|_| asm.new_dynamic_label());
            let frame = if matches!(abi, Abi::Windows) { 40 } else { 24 };
            let saved = if matches!(abi, Abi::Windows) { 32 } else { 8 };
            let helper = match abi {
                Abi::SystemV => system_v_helper as *const () as usize,
                Abi::Windows => windows_helper as *const () as usize,
            };
            dynasm!(asm; .arch x64; sub rsp, DWORD frame);
            match abi {
                Abi::SystemV => {
                    dynasm!(asm; .arch x64; mov [rsp + saved], rdi; cmp esi, 0; je =>labels[0]; cmp esi, 1; je =>labels[1])
                }
                Abi::Windows => {
                    dynasm!(asm; .arch x64; mov [rsp + saved], rcx; cmp edx, 0; je =>labels[0]; cmp edx, 1; je =>labels[1])
                }
            }
            dynasm!(asm; .arch x64; jmp =>labels[2]);
            let mut epilogues = Vec::new();
            for (index, label) in labels.into_iter().enumerate() {
                dynasm!(asm; .arch x64; =>label; mov rax, QWORD helper as i64; call rax);
                if index != 2 {
                    match abi {
                        Abi::SystemV => dynasm!(asm; .arch x64; mov rdi, [rsp + saved]),
                        Abi::Windows => dynasm!(asm; .arch x64; mov rcx, [rsp + saved]),
                    }
                    dynasm!(asm; .arch x64; mov rax, QWORD pointer as i64; add rsp, DWORD frame);
                    let restored = asm.offset().0;
                    dynasm!(asm; .arch x64; jmp QWORD [rax]);
                    epilogues.push(Epilogue {
                        restored,
                        end: asm.offset().0,
                    });
                } else {
                    dynasm!(asm; .arch x64; add rsp, DWORD frame);
                    let restored = asm.offset().0;
                    dynasm!(asm; .arch x64; ret);
                    epilogues.push(Epilogue {
                        restored,
                        end: asm.offset().0,
                    });
                }
            }
            let bytes = asm.finalize().unwrap();
            let code = crate::x86_64::CodeStorage::new()
                .publish(&image(&bytes, frame as u32))
                .unwrap();
            let unwind =
                Registration::new_with_epilogues(&code, bytes.len(), frame as u32, &epilogues)
                    .unwrap();
            Self {
                _unwind: unwind,
                code,
                _target_pointer: target_pointer,
                target,
                length: bytes.len(),
                abi,
            }
        }
    }
    #[inline(never)]
    fn known_transfer_caller(code: &OwnedTransfers, output: &mut Vec<(usize, usize)>, path: u32) {
        let pointer = code.code.ptr(dynasmrt::AssemblyOffset(0));
        // SAFETY: `code` owns its registered code and target pointer;
        // both typed ABIs pass a live Vec and return through this caller's frame.
        unsafe {
            match code.abi {
                Abi::SystemV => {
                    let function: unsafe extern "sysv64" fn(*mut Vec<(usize, usize)>, u32) =
                        std::mem::transmute(pointer);
                    function(output, path);
                }
                Abi::Windows => {
                    let function: unsafe extern "win64" fn(*mut Vec<(usize, usize)>, u32) =
                        std::mem::transmute(pointer);
                    function(output, path);
                }
            }
        }
        std::hint::black_box(output.len());
    }
    #[test]
    fn stackwalk_crosses_later_bodies_and_multiple_tail_epilogues() {
        for abi in [Abi::SystemV, Abi::Windows] {
            let target = Arc::new(OwnedFrame::new(abi));
            let weak_target = Arc::downgrade(&target);
            let published = Arc::new(OwnedTransfers::new(abi, target));
            let retained = published.clone();
            let weak_source = Arc::downgrade(&published);
            let source = published.code.ptr(dynasmrt::AssemblyOffset(0)) as usize;
            let target = published.target.code.ptr(dynasmrt::AssemblyOffset(0)) as usize;
            let source_end = source + published.length;
            let target_end = target + published.target.length;
            drop(published);
            for path in 0..3 {
                let mut frames = Vec::new();
                known_transfer_caller(&retained, &mut frames, path);
                assert_eq!(
                    frames
                        .iter()
                        .filter(|(ip, region)| *ip >= source
                            && *ip < source_end
                            && *region == source)
                        .count(),
                    1,
                    "source frame missing or survived its tail exit: {frames:x?}"
                );
                assert_eq!(
                    frames
                        .iter()
                        .filter(|(ip, region)| *ip >= target
                            && *ip < target_end
                            && *region == target)
                        .count(),
                    usize::from(path != 2),
                    "target frame mismatch: {frames:x?}"
                );
                let caller = known_transfer_caller as *const () as usize;
                assert_eq!(
                    frames
                        .iter()
                        .filter(|(_, region)| *region == caller)
                        .count(),
                    if path == 2 { 1 } else { 2 },
                    "walk failed to reach the known Rust caller: {frames:x?}"
                );
            }
            drop(retained);
            assert!(weak_source.upgrade().is_none());
            assert!(weak_target.upgrade().is_none());
        }
    }

    thread_local! { static HELPER_FRAMES: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) }; }
    fn inspect_software_helper() {
        HELPER_FRAMES.with(|frames| {
            let mut frames = frames.borrow_mut();
            // SAFETY: This synchronous walk borrows the live Vec exclusively.
            unsafe {
                _Unwind_Backtrace(capture, (&mut *frames as *mut Vec<(usize, usize)>).cast());
            }
        });
    }
    #[inline(never)]
    fn known_graph_helper_caller(
        code: &super::super::CompiledGraph,
        state: &mut crate::guest::GuestState,
    ) {
        std::hint::black_box(code.execute(state).unwrap());
    }

    #[test]
    fn production_graph_helper_walks_spilled_frame_after_retirement() {
        use super::super::{CompiledGraph, Optimization};
        use crate::guest::{ExecutionMode, GuestState, SemanticOptions};
        struct RestoreInspector;
        impl Drop for RestoreInspector {
            fn drop(&mut self) {
                crate::x86_64::compiler::tests_helpers::INSPECTOR.with(|hook| hook.set(None));
            }
        }
        let _restore = RestoreInspector;
        crate::x86_64::compiler::tests_helpers::INSPECTOR
            .with(|hook| hook.set(Some(inspect_software_helper)));
        let words: Vec<u32> = (0..31)
            .map(|index| 0x91000400 | (index << 5) | index)
            .chain([0x4e284883, 0x1e222820, 0x5ea1d820, 0x5ea2fc20, 0xd4200020])
            .collect();
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        // Keep the AES fallback live on AES-NI hosts so this checks the call frame.
        let features = super::super::simd_features::Features {
            aes: false,
            ..super::super::simd_features::Features::host()
        };
        super::super::simd_features::with_features(features, || {
            for abi in [Abi::SystemV, Abi::Windows] {
                let original = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    SemanticOptions {
                        fast_fp: false,
                        ..SemanticOptions::SSE2_FAST_FP
                    },
                    Optimization::Optimized,
                    abi,
                )
                .unwrap();
                let published =
                    Arc::new(super::super::graph::tests_helpers::observed(&original).unwrap());
                drop(original);
                let range = published.code_range();
                let retained = Arc::clone(&published);
                let weak = Arc::downgrade(&published);
                drop(published);
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                for (index, register) in state.registers.x.iter_mut().enumerate() {
                    *register = index as u64 * 17;
                }
                state.registers.v[1][0] = 0x3f800000;
                state.registers.v[2][0] = 0x40000000;
                HELPER_FRAMES.with(|frames| frames.borrow_mut().clear());
                known_graph_helper_caller(&retained, &mut state);
                assert_eq!(state.registers.v[0], [0x3f000000, 0]);
                assert_eq!(state.registers.v[3], [0x6363636363636363; 2]);
                for (index, register) in state.registers.x.iter().enumerate() {
                    assert_eq!(*register, index as u64 * 17 + 1);
                }
                HELPER_FRAMES.with(|frames| {
                    let frames = frames.borrow();
                    // The native call prefix and the body register separate
                    // unwind ranges inside the graph's code.
                    assert_eq!(
                        frames
                            .iter()
                            .filter(|(ip, region)| range.contains(ip) && range.contains(region))
                            .count(),
                        4,
                        "each software helper must walk the retained graph frame"
                    );
                    let generated = frames
                        .iter()
                        .position(|(ip, region)| range.contains(ip) && range.contains(region))
                        .expect("graph helper native frame absent");
                    let caller = known_graph_helper_caller as *const () as usize;
                    assert!(
                        frames[generated + 1..]
                            .iter()
                            .any(|(_, region)| *region == caller),
                        "known caller absent: {frames:x?}"
                    );
                });
                drop(retained);
                assert!(weak.upgrade().is_none());
            }
        });
    }
}

#[cfg(test)]
mod probe_encoding_tests {
    use super::*;
    use crate::x86_64::Abi;

    #[test]
    fn windows_stack_allocations_decode_small_large16_and_large32() {
        for frame in [
            8,
            128,
            136,
            4112,
            8192,
            65536,
            524280,
            524288,
            super::super::frame::MAX_FRAME,
        ] {
            let info = windows_info(frame, &[]);
            assert_eq!(info[0], 1);
            assert_eq!(
                usize::from(info[1]),
                super::super::frame::allocation_end(frame)
            );
            assert_eq!(info[4], info[1]);
            let decoded = match (info[5] & 15, info[5] >> 4) {
                (2, count) => u32::from(count) * 8 + 8,
                (1, 0) => u32::from(u16::from_le_bytes(info[6..8].try_into().unwrap())) * 8,
                (1, 1) => u32::from_le_bytes(info[6..10].try_into().unwrap()),
                other => panic!("invalid allocation code {other:?}"),
            };
            assert_eq!(decoded, frame);
            assert_eq!(info.len() % 4, 0);
            assert_eq!(
                info[2],
                if frame <= 128 {
                    1
                } else if frame < 524288 {
                    2
                } else {
                    3
                }
            );
        }
        // Check the largest prologue, including all ABI-preserved saves, without
        // executing a cap-sized frame on a small host stack.
        let frame = super::super::frame::MAX_FRAME;
        let saves = super::super::frame::description(Abi::Windows, 40, u32::MAX, frame);
        let info = windows_info(frame, &saves);
        assert_eq!(usize::from(info[1]), saves.last().unwrap().end);
        assert_eq!(usize::from(info[2]), saves.len() * 2 + 3);
        for (index, save) in saves.iter().rev().enumerate() {
            assert_eq!(usize::from(info[4 + index * 4]), save.end);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
pub(super) mod callback_fixture {
    use std::{cell::Cell, ffi::c_void};

    #[derive(Clone, Copy)]
    struct Frames {
        addresses: [usize; 64],
        count: usize,
    }

    #[link(name = "gcc_s")]
    unsafe extern "C" {
        fn _Unwind_Backtrace(
            callback: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
            argument: *mut c_void,
        ) -> i32;
        fn _Unwind_GetIP(context: *mut c_void) -> usize;
    }
    unsafe extern "C" fn capture(context: *mut c_void, argument: *mut c_void) -> i32 {
        // SAFETY: The synchronous unwinder supplies its live frame context and
        // the callback's exclusive output; neither pointer escapes this walk.
        unsafe {
            let frames = &mut *argument.cast::<Frames>();
            if frames.count < frames.addresses.len() {
                frames.addresses[frames.count] = _Unwind_GetIP(context);
                frames.count += 1;
            }
        }
        0
    }
    pub(crate) struct Counter(Cell<Frames>);
    impl Default for Counter {
        fn default() -> Self {
            Self(Cell::new(Frames {
                addresses: [0; 64],
                count: 0,
            }))
        }
    }
    impl Counter {
        pub(crate) fn captured_addresses(&self) -> Vec<usize> {
            let frames = self.0.get();
            frames.addresses[..frames.count].to_vec()
        }
    }
    impl crate::guest::SystemRegisterSource for Counter {
        fn counter(&self) -> u64 {
            let mut frames = self.0.get();
            // SAFETY: The stack-local output remains live until the walk returns.
            unsafe { _Unwind_Backtrace(capture, (&mut frames as *mut Frames).cast()) };
            self.0.set(frames);
            100
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
        fn native_source(&self) -> Option<crate::guest::NativeSystemRegisters<'_>> {
            Some(crate::guest::NativeSystemRegisters::new(self))
        }
    }
    // SAFETY: Capture uses bounded integer writes and no panicking Rust calls.
    // Backtrace returns normally through the C ABI, preserving FP control; it
    // calls only capture, and neither function retains a borrowed pointer.
    unsafe impl crate::guest::NativeSystemRegisterSource for Counter {}
}
