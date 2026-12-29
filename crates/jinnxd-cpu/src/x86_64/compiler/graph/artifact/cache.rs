//! Production cache payloads retain executable metadata, not allocated graphs.
use super::*;
use crate::x86_64::compiler::{artifact::symbols::Symbol, frame::Save, unwind::Epilogue};

const MAGIC: &[u8; 8] = b"JNCODP09";

fn binding_identity(bindings: Option<&crate::dispatch::provider::NativeBindings>) -> Vec<u8> {
    let Some(bindings) = bindings else {
        return vec![0];
    };
    let layout = bindings.layout();
    let mut identity = vec![layout.levels.len() as u8];
    identity.extend_from_slice(&layout.mask.to_le_bytes());
    for level in layout.levels {
        identity.extend_from_slice(&level.shift.to_le_bytes());
        identity.extend_from_slice(&level.bits.to_le_bytes());
    }
    identity
}

struct ParsedNative {
    bindings: Option<crate::dispatch::provider::NativeBindings>,
    entry: u64,
    mode: ExecutionMode,
    abi: Abi,
    source: super::super::Source,
    host_entry: Arc<super::super::super::fp_mode::chain::Entry>,
    native_memory: Option<jinnxd_memory::NativeMemoryView>,
    checked_memory: bool,
    accesses: Vec<jinnxd_memory::NativeMemoryAccess>,
    frame: u32,
    layout: super::super::frame::Frame,
    static_limit: u32,
    context_homes: bool,
    polls: super::super::ir::PollPublication,
    call_flags: crate::dispatch::call_flags::Emission,
    targets: Vec<(u64, ExecutionMode)>,
    events: Vec<GuestEvent>,
    saves: Vec<Save>,
    epilogues: Vec<Epilogue>,
    relocations: Vec<(u32, Symbol)>,
    canonical: Vec<u8>,
}

struct SourceIdentity {
    pub base: u64,
    pub length: u32,
    pub hash: u128,
    pub options: SemanticOptions,
}
impl SourceIdentity {
    pub fn matches(&self, base: u64, bytes: &[u8], options: SemanticOptions) -> bool {
        self.base == base
            && self.length as usize == bytes.len()
            && self.hash == xxhash_rust::xxh3::xxh3_128(bytes)
            && self.options == options
    }
}
fn abi_byte(abi: Abi) -> u8 {
    u8::from(matches!(abi, Abi::Windows))
}
fn read_mode(reader: &mut Reader<'_>) -> Result<ExecutionMode, CompileError> {
    match reader.byte()? {
        0 => Ok(ExecutionMode::A64),
        1 => Ok(ExecutionMode::Arm),
        2 => Ok(ExecutionMode::Thumb),
        _ => Err(invalid()),
    }
}
#[expect(
    clippy::too_many_arguments,
    reason = "the shared wire writer consumes retained native publication metadata"
)]
fn write_native(
    out: &mut Vec<u8>,
    entry: u64,
    mode: ExecutionMode,
    abi: Abi,
    source: &super::super::Source,
    plan: &Plan,
    events: &[GuestEvent],
    saves: &[Save],
    relocations: &[(u32, Symbol)],
    body_len: usize,
    append_body: impl FnOnce(&mut Vec<u8>),
) {
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[
        abi_byte(abi),
        mode_byte(mode),
        u8::from(plan.native_memory.is_some()),
        u8::from(plan.checked_memory),
        super::super::super::memory::addressing_tag(
            plan.native_memory.is_some() && !plan.checked_memory,
            abi,
        ),
    ]);
    out.extend_from_slice(&binding_identity(plan.bindings.as_ref()));
    u64_out(out, entry);
    u32_out(out, plan.static_limit);
    out.push(options_byte(source.options));
    out.push(source.options.guest_features.bits());
    out.push(u8::from(plan.context_homes));
    out.push(u8::from(plan.fast(abi)));
    out.push(u8::from(
        super::super::super::call_convention::CONVENTION.poll_stub(abi),
    ));
    out.push(plan.layout as u8);
    out.push(plan.call_flags.policy as u8);
    u64_out(out, plan.call_flags.digest);
    u32_out(out, plan.frame);
    u64_out(out, source.base);
    count(out, source.bytes.len());
    out.extend_from_slice(&xxhash_rust::xxh3::xxh3_128(&source.bytes).to_le_bytes());
    count(out, plan.targets.len());
    for (pc, mode) in &plan.targets {
        u64_out(out, *pc);
        out.push(mode_byte(*mode));
    }
    count(out, events.len());
    for event in events {
        let (kind, address, value) = match *event {
            GuestEvent::SupervisorCall { address, immediate } => (0, address, immediate),
            GuestEvent::Breakpoint { address, immediate } => (1, address, immediate),
            GuestEvent::Undefined { address, word } => (2, address, word),
            GuestEvent::InvalidateCacheLine { .. } => {
                unreachable!("dynamic event is not a trap tag")
            }
        };
        out.push(kind);
        u64_out(out, address);
        u32_out(out, value);
    }
    count(out, saves.len());
    for save in saves {
        out.extend_from_slice(&[save.register, u8::from(save.vector)]);
        u32_out(out, save.offset);
        count(out, save.end);
    }
    count(out, plan.epilogues.len());
    for epilogue in &plan.epilogues {
        count(out, epilogue.restored);
        count(out, epilogue.end);
    }
    count(out, plan.accesses.len());
    for access in &plan.accesses {
        u32_out(out, access.start);
        u32_out(out, access.end);
        u32_out(out, access.landing);
        u64_out(out, access.pc);
        out.push(access.bytes);
        out.push(u8::from(access.write));
    }
    count(out, relocations.len());
    for (relocation, symbol) in relocations {
        u32_out(out, *relocation);
        out.extend_from_slice(&symbol.encode());
    }
    count(out, body_len);
    append_body(out);
    out.extend_from_slice(&xxhash_rust::xxh3::xxh3_128(out).to_le_bytes());
}
impl super::super::EncodedGraph {
    pub(in crate::x86_64::compiler) fn export_native(
        &self,
        source: &super::super::Source,
        out: &mut Vec<u8>,
    ) -> crate::dispatch::call_flags::Emission {
        write_native(
            out,
            self.entry,
            self.mode,
            self.abi,
            source,
            &self.plan,
            &self.events,
            &self.plan.saves(self.abi),
            &self.image.relocations,
            self.image.canonical.len(),
            |out| out.extend_from_slice(&self.image.canonical),
        );
        self.plan.call_flags
    }
}
impl CompiledGraph {
    pub(in crate::x86_64::compiler) fn export_native(&self, out: &mut Vec<u8>) {
        assert!(self.is_production());
        let source = self.source.as_ref().expect("production source owner");
        write_native(
            out,
            self.entry,
            self.mode,
            self.abi,
            source,
            &self.plan,
            &self.events,
            &self.unwind_saves,
            &self.image.relocations,
            self.body_len,
            |out| self.append_canonical(out),
        );
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "cache admission compares serialized identity with current guest source and native bindings"
    )]
    pub(in crate::x86_64::compiler) fn import_native(
        bytes: &[u8],
        body_offset: usize,
        entry: u64,
        mode: ExecutionMode,
        abi: Abi,
        expected_source: super::super::Source,
        expected_limit: u32,
        host_entry: Arc<super::super::super::fp_mode::chain::Entry>,
        native_memory: Option<jinnxd_memory::NativeMemoryView>,
        bindings: Option<crate::dispatch::provider::NativeBindings>,
        access: super::super::super::memory::AccessStrategy,
    ) -> Result<Self, CompileError> {
        Self::import_native_with_restore(
            bytes,
            body_offset,
            entry,
            mode,
            abi,
            expected_source,
            expected_limit,
            host_entry,
            native_memory,
            bindings,
            access,
            Self::restore_native,
        )
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "cache validation combines expected source and binding identity with a fallible restoration callback"
    )]
    fn import_native_with_restore(
        bytes: &[u8],
        body_offset: usize,
        entry: u64,
        mode: ExecutionMode,
        abi: Abi,
        expected_source: super::super::Source,
        expected_limit: u32,
        host_entry: Arc<super::super::super::fp_mode::chain::Entry>,
        native_memory: Option<jinnxd_memory::NativeMemoryView>,
        bindings: Option<crate::dispatch::provider::NativeBindings>,
        access: super::super::super::memory::AccessStrategy,
        restore: impl FnOnce(ParsedNative) -> Result<Self, CompileError>,
    ) -> Result<Self, CompileError> {
        let options = expected_source.options;
        let checksum_start = bytes.len().checked_sub(16).ok_or_else(invalid)?;
        let checksum = u128::from_le_bytes(bytes[checksum_start..].try_into().unwrap());
        if xxhash_rust::xxh3::xxh3_128(&bytes[..checksum_start]) != checksum {
            return Err(invalid());
        }
        let bytes = bytes.get(body_offset..checksum_start).ok_or_else(invalid)?;
        let mut reader = Reader { bytes, position: 0 };
        let binding = binding_identity(bindings.as_ref());
        if reader.take(8)? != MAGIC
            || reader.byte()? != abi_byte(abi)
            || read_mode(&mut reader)? != mode
            || reader.boolean()? != native_memory.is_some()
        {
            return Err(invalid());
        }
        let checked_memory = reader.boolean()?;
        if checked_memory && native_memory.is_none()
            || reader.byte()?
                != super::super::super::memory::addressing_tag(
                    native_memory.is_some() && !checked_memory,
                    abi,
                )
            || reader.take(binding.len())? != binding
            || reader.u64()? != entry
        {
            return Err(invalid());
        }
        if native_memory.is_some()
            && !checked_memory
            && access == super::super::super::memory::AccessStrategy::Checked
        {
            return Err(CompileError::NativeLandingUnavailable);
        }
        let static_limit = reader.u32()?;
        if !(1..=crate::dispatch::provider::MAX_INSTRUCTIONS_PER_FUNCTION).contains(&static_limit)
            || static_limit != expected_limit
            || parse_options(reader.byte()?, reader.byte()?)? != options
        {
            return Err(invalid());
        }
        let context_homes = reader.boolean()?;
        let fast = super::super::emit::fast(context_homes, abi);
        if reader.boolean()? != fast {
            return Err(invalid());
        }
        if reader.boolean()? != super::super::super::call_convention::CONVENTION.poll_stub(abi) {
            return Err(invalid());
        }
        // Debugger code is never persisted, so the stored poll publication is the one selected
        // outside debugger mode.
        let polls = super::super::ir::PollPublication::select(super::super::ir::Debugging::Off);
        let layout = super::super::frame::Frame::parse(reader.byte()?).ok_or_else(invalid)?;
        if layout == super::super::frame::Frame::Compact
            && (!fast || !super::super::super::call_convention::CONVENTION.poll_stub(abi))
        {
            return Err(invalid());
        }
        let call_flags = crate::dispatch::call_flags::Emission {
            policy: crate::dispatch::call_flags::BoundaryPolicy::parse(reader.byte()?)
                .ok_or_else(invalid)?,
            digest: reader.u64()?,
        };
        if !call_flags.admitted() || call_flags.tagged() && mode != ExecutionMode::A64 {
            return Err(invalid());
        }
        if context_homes && (!matches!(abi, Abi::SystemV) || mode != ExecutionMode::A64) {
            return Err(invalid());
        }
        let frame = reader.u32()?;
        if !(layout.area()..=super::super::super::frame::MAX_FRAME).contains(&frame)
            || !(frame - layout.area()).is_multiple_of(16)
        {
            return Err(invalid());
        }
        let source = SourceIdentity {
            base: reader.u64()?,
            length: reader.u32()?,
            hash: u128::from_le_bytes(reader.take(16)?.try_into().unwrap()),
            options,
        };
        // Admit source before resolving addresses or publishing executable metadata.
        if !source.matches(expected_source.base, &expected_source.bytes, options)
            || source.length == 0
            || source.base.checked_add(u64::from(source.length)).is_none()
        {
            return Err(invalid());
        }
        let source_end = source.base + u64::from(source.length);
        let aligned = |pc: u64, mode: ExecutionMode| {
            pc.is_multiple_of(if mode == ExecutionMode::Thumb { 2 } else { 4 })
        };
        let source_pc = |pc: u64| (source.base..source_end).contains(&pc) && aligned(pc, mode);
        if !source_pc(entry)
            || !aligned(source.base, mode)
            || !aligned(u64::from(source.length), mode)
        {
            return Err(invalid());
        }
        let target_count = reader.count(9)?;
        let mut targets = Vec::with_capacity(target_count);
        for _ in 0..target_count {
            let key = (reader.u64()?, read_mode(&mut reader)?);
            if !aligned(key.0, key.1)
                || targets
                    .last()
                    .is_some_and(|&(pc, mode)| (pc, mode as u8) >= (key.0, key.1 as u8))
            {
                return Err(invalid());
            }
            targets.push(key);
        }
        let event_count = reader.count(13)?;
        if event_count > static_limit as usize {
            return Err(invalid());
        }
        let mut events = Vec::with_capacity(event_count);
        for _ in 0..event_count {
            let kind = reader.byte()?;
            let address = reader.u64()?;
            if !source_pc(address) {
                return Err(invalid());
            }
            let value = reader.u32()?;
            events.push(match kind {
                0 => GuestEvent::SupervisorCall {
                    address,
                    immediate: value,
                },
                1 => GuestEvent::Breakpoint {
                    address,
                    immediate: value,
                },
                2 => GuestEvent::Undefined {
                    address,
                    word: value,
                },
                _ => return Err(invalid()),
            });
        }
        let save_count = reader.count(10)?;
        let mut saves = Vec::with_capacity(save_count);
        let mut used = 0_u32;
        let mut previous_end = super::super::super::frame::allocation_end(frame);
        let mut previous_slot = 0;
        for _ in 0..save_count {
            let register = reader.byte()?;
            let vector = reader.boolean()?;
            let offset = reader.u32()?;
            let end = reader.u32()? as usize;
            let width = if vector { 16 } else { 8 };
            let valid_register = if vector {
                matches!(abi, Abi::Windows) && (6..16).contains(&register)
            } else {
                matches!(register, 3 | 5 | 12 | 13 | 14 | 15)
                    || matches!(abi, Abi::Windows) && matches!(register, 6 | 7)
            };
            if !valid_register
                || !offset.is_multiple_of(width)
                || offset < previous_slot
                || offset.checked_add(width).is_none_or(|end| end > frame)
                || end <= previous_end
                || end > 255
            {
                return Err(invalid());
            }
            let bit = 1_u32 << (register + if vector { 16 } else { 0 });
            if used & bit != 0 {
                return Err(invalid());
            }
            used |= bit;
            previous_end = end;
            previous_slot = offset + width;
            saves.push(Save {
                register,
                vector,
                offset,
                end,
            });
        }
        let epilogue_count = reader.count(8)?;
        let mut epilogues = Vec::with_capacity(epilogue_count);
        for _ in 0..epilogue_count {
            epilogues.push(Epilogue {
                restored: reader.u32()? as usize,
                end: reader.u32()? as usize,
            });
        }
        if epilogues
            .first()
            .is_some_and(|epilogue| epilogue.restored < previous_end)
        {
            return Err(invalid());
        }
        let access_count = reader.count(22)?;
        if access_count != 0 && (checked_memory || native_memory.is_none()) {
            return Err(invalid());
        }
        let mut accesses = Vec::with_capacity(access_count);
        let mut previous_access = 0;
        for _ in 0..access_count {
            let access = jinnxd_memory::NativeMemoryAccess {
                start: reader.u32()?,
                end: reader.u32()?,
                landing: reader.u32()?,
                pc: reader.u64()?,
                bytes: reader.byte()?,
                write: reader.boolean()?,
            };
            if access.start < previous_access
                || access.start >= access.end
                || !matches!(access.bytes, 1 | 2 | 4 | 8 | 16)
                || access.pc < expected_source.base
                || access.pc - expected_source.base >= expected_source.bytes.len() as u64
            {
                return Err(invalid());
            }
            previous_access = access.end;
            accesses.push(access);
        }
        let relocation_count = reader.count(12)?;
        let mut relocations = Vec::with_capacity(relocation_count);
        let mut previous_offset = 0;
        for _ in 0..relocation_count {
            let offset = reader.u32()?;
            let symbol = Symbol::parse(reader.take(8)?.try_into().unwrap()).ok_or_else(invalid)?;
            if offset < 2 || offset < previous_offset {
                return Err(invalid());
            }
            previous_offset = offset.checked_add(8).ok_or_else(invalid)?;
            relocations.push((offset, symbol));
        }
        let code_count = reader.count(1)?;
        let canonical = reader.take(code_count)?.to_vec();
        let allocation = super::super::super::frame::allocation_bytes(frame)?;
        if reader.position != bytes.len()
            || !canonical.starts_with(&allocation)
            || previous_end > canonical.len()
            || accesses.iter().any(|access| {
                access.end as usize > canonical.len() || access.landing as usize >= canonical.len()
            })
        {
            return Err(invalid());
        }
        restore(ParsedNative {
            bindings,
            entry,
            mode,
            abi,
            source: expected_source,
            host_entry,
            native_memory,
            checked_memory,
            accesses,
            frame,
            layout,
            static_limit,
            context_homes,
            polls,
            call_flags,
            targets,
            events,
            saves,
            epilogues,
            relocations,
            canonical,
        })
    }
    fn restore_native(parsed: ParsedNative) -> Result<Self, CompileError> {
        let ParsedNative {
            bindings,
            entry,
            mode,
            abi,
            source,
            host_entry,
            native_memory,
            checked_memory,
            accesses,
            frame,
            layout,
            static_limit,
            context_homes,
            polls,
            call_flags,
            targets,
            events,
            saves,
            epilogues,
            relocations,
            canonical,
        } = parsed;
        let mut code = canonical.clone();
        for (relocation, symbol) in &relocations {
            let offset = *relocation as usize;
            // Check the entire patch span before inspecting ANY prefix byte.
            if canonical.get(offset..offset + 8) != Some(&[0; 8]) {
                return Err(invalid());
            }
            let encoding_valid = matches!(canonical[offset - 2], 0x48 | 0x49)
                && (0xb8..=0xbf).contains(&canonical[offset - 1]);
            if !encoding_valid {
                return Err(invalid());
            }
            let resolved = symbol
                .resolve_bound(abi, native_memory.as_ref(), bindings.as_ref())
                .ok_or_else(invalid)?;
            code[offset..offset + 8].copy_from_slice(&(resolved as u64).to_le_bytes());
        }
        let plan = Plan {
            bindings,
            entry,
            frame,
            layout,
            native_memory,
            checked_memory,
            accesses,
            successors: Vec::new(),
            blocks: Vec::new(),
            targets,
            linked: true,
            bounded: false,
            polls,
            context_homes,
            call_flags,
            static_limit,
            epilogues,
        };
        let image = artifact::NativeImage {
            code,
            canonical,
            relocations,
        };
        let mut result = Self::publish_with_metadata(
            entry,
            mode,
            abi,
            events,
            plan,
            image,
            Some(host_entry),
            saves,
        )?;
        result.source = Some(source);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86_64::compiler::tests_helpers::native_memory::{self, NativeMemory};
    use crate::x86_64::compiler::{Optimization, frame, graph::tests_stack_probing::padded_graph};

    fn graph(words: &[u32]) -> CompiledGraph {
        let bytes: Arc<[u8]> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        CompiledGraph::compile_linked(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            bytes,
            SemanticOptions::SSE2_FAST_FP,
            Optimization::Baseline,
            words.len() as u32,
        )
        .unwrap()
    }
    fn restore(graph: &CompiledGraph, bytes: &[u8]) -> Result<CompiledGraph, CompileError> {
        restore_with(graph, bytes, CompiledGraph::restore_native)
    }
    fn restore_with(
        graph: &CompiledGraph,
        bytes: &[u8],
        restore: impl FnOnce(ParsedNative) -> Result<CompiledGraph, CompileError>,
    ) -> Result<CompiledGraph, CompileError> {
        CompiledGraph::import_native_with_restore(
            bytes,
            0,
            graph.entry,
            graph.mode,
            graph.abi,
            graph.source.as_ref().unwrap().clone(),
            graph.plan.static_limit,
            graph.host_entry.clone(),
            None,
            None,
            super::super::super::super::memory::AccessStrategy::select(),
            restore,
        )
    }
    fn repair_checksum(bytes: &mut [u8]) {
        let end = bytes.len() - 16;
        let checksum = xxhash_rust::xxh3::xxh3_128(&bytes[..end]);
        bytes[end..].copy_from_slice(&checksum.to_le_bytes());
    }
    #[test]
    fn explicit_frames_round_trip_cache_and_reject_missing_probes() {
        use crate::guest::{DecodedInstruction, GuestState, SystemRegisters};
        use jinnxd_memory::{GuestAddressSpace, GuestBacking};
        let words = [0xb1000400u32, 0xf9000200, 0x9a020021, 0xd4000021];
        let memory = || {
            let mut memory =
                GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
            memory.map(0x4000, 0, 0x1000).unwrap();
            memory.write(0x4000, &[0xa5; 0x1000]).unwrap();
            memory
        };
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.x[0] = u64::MAX;
        initial.registers.x[1] = 15;
        initial.registers.x[2] = 27;
        initial.registers.x[16] = 0x4000;
        let expected_memory = memory();
        let mut expected = initial.clone();
        let mut expected_event = None;
        for word in &words {
            expected_event = DecodedInstruction::decode(ExecutionMode::A64, *word)
                .unwrap()
                .execute(&mut expected, &expected_memory, SystemRegisters::default())
                .unwrap()
                .event;
        }
        assert!(matches!(
            expected_event,
            Some(GuestEvent::SupervisorCall { immediate: 1, .. })
        ));
        let mut expected_bytes = [0; 0x1000];
        expected_memory.read(0x4000, &mut expected_bytes).unwrap();
        assert_eq!(&expected_bytes[..8], &[0; 8]);
        for abi in [Abi::SystemV, Abi::Windows] {
            let source: Arc<[u8]> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let compiled = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                source,
                SemanticOptions::SSE2_FAST_FP,
                Optimization::Baseline,
                words.len() as u32,
                abi,
                false,
                None,
                None,
            )
            .unwrap();
            let original = padded_graph(&compiled, 8192);
            assert!(original.is_production());
            assert!(original.plan.frame >= 8192);
            let mut artifact = Vec::new();
            original.export_native(&mut artifact);
            let imported = restore(&original, &artifact).unwrap();
            assert_eq!(imported.plan.frame, original.plan.frame);
            let allocation = frame::allocation_bytes(original.plan.frame).unwrap();
            let code_start = artifact
                .windows(allocation.len())
                .position(|bytes| bytes == allocation)
                .unwrap();
            let mut missing_page = artifact.clone();
            let count = u32::from_le_bytes(
                missing_page[code_start + 4..code_start + 8]
                    .try_into()
                    .unwrap(),
            );
            missing_page[code_start + 4..code_start + 8]
                .copy_from_slice(&(count - 1).to_le_bytes());
            repair_checksum(&mut missing_page);
            assert!(
                restore(&original, &missing_page).is_err(),
                "missing stack probe admitted"
            );
            for graph in [&original, &imported] {
                let actual_memory = memory();
                let mut actual = initial.clone();
                let run = graph
                    .execute_with_memory_and_system(
                        &mut actual,
                        &actual_memory,
                        crate::guest::SystemRegisters::default(),
                    )
                    .unwrap();
                assert_eq!(run.event, expected_event);
                assert_eq!(actual, expected, "{abi:?}");
                let mut actual_bytes = [0; 0x1000];
                actual_memory.read(0x4000, &mut actual_bytes).unwrap();
                assert_eq!(actual_bytes, expected_bytes);
            }
        }
    }
    #[test]
    fn compact_import_owns_runtime_metadata_and_source() {
        let original = graph(&[0x91000400, 0xd4000021]);
        let mut bytes = Vec::new();
        original.export_native(&mut bytes);
        let imported = restore(&original, &bytes).unwrap();
        assert!(imported.plan.blocks.is_empty());
        assert!(imported.plan.successors.is_empty());
        assert_eq!(imported.events, original.events);
        assert!(Arc::ptr_eq(
            &imported.source.as_ref().unwrap().bytes,
            &original.source.as_ref().unwrap().bytes,
        ));
        let mut again = Vec::new();
        imported.export_native(&mut again);
        assert!(restore(&original, &again).is_ok());
        bytes.pop();
        assert!(restore(&original, &bytes).is_err());
    }
    #[test]
    fn cache_import_rejects_source_before_native_restore() {
        let original = graph(&[0xf9400000]);
        assert!(!original.image.relocations.is_empty());
        let mut bytes = Vec::new();
        original.export_native(&mut bytes);
        let restorations = std::cell::Cell::new(0);
        let restore_counted = |parsed| {
            restorations.set(restorations.get() + 1);
            CompiledGraph::restore_native(parsed)
        };
        // Change each admitted request field while preserving payload integrity.
        let binding_bytes = binding_identity(original.plan.bindings.as_ref()).len();
        for (field, offset, replacement) in [
            ("static limit", 21, 2_u32.to_le_bytes().to_vec()),
            (
                "options",
                25,
                vec![options_byte(SemanticOptions {
                    fast_fp: false,
                    ..SemanticOptions::SSE2_FAST_FP
                })],
            ),
            ("guest features", 26, vec![GuestFeatures::nx2().bits()]),
            ("unknown guest features", 26, vec![128]),
            ("source base", 44, 0x1004_u64.to_le_bytes().to_vec()),
            ("source length", 52, 8_u32.to_le_bytes().to_vec()),
            ("source hash", 56, vec![bytes[56 + binding_bytes] ^ 1]),
        ] {
            let mut changed = bytes.clone();
            let offset = offset + binding_bytes;
            changed[offset..offset + replacement.len()].copy_from_slice(&replacement);
            repair_checksum(&mut changed);
            assert!(
                restore_with(&original, &changed, restore_counted).is_err(),
                "{field}"
            );
            assert_eq!(restorations.get(), 0, "{field}");
        }
        let imported = restore_with(&original, &bytes, restore_counted).unwrap();
        assert_eq!(restorations.get(), 1);
        assert!(Arc::ptr_eq(
            &imported.source.as_ref().unwrap().bytes,
            &original.source.as_ref().unwrap().bytes,
        ));
    }
    #[test]
    fn compact_import_rejects_epilogue_before_prologue_save() {
        let compiled = CompiledGraph::compile_linked_owned(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            Arc::from(0xd4000021_u32.to_le_bytes()),
            SemanticOptions::SSE2_FAST_FP,
            Optimization::Baseline,
            1,
            Abi::Windows,
            false,
            None,
            None,
        )
        .unwrap();
        let mut original = compiled.with_entry_nonvolatile_writes(8, 6, 0x100);
        original.source = compiled.source.clone();
        let final_save = original
            .unwind_saves
            .last()
            .expect("fixture saves a register");
        assert!(final_save.end > 7);
        assert!(!original.plan.epilogues.is_empty());
        let mut bytes = Vec::new();
        original.export_native(&mut bytes);
        assert!(restore(&original, &bytes).is_ok());
        // Walk backward over the length-prefixed native and relocation data.
        let epilogues_start = bytes.len()
            - 16
            - (4 + original.body_len)
            - (4 + 12 * original.image.relocations.len())
            - (4 + 22 * original.plan.accesses.len())
            - 8 * original.plan.epilogues.len();
        bytes[epilogues_start..epilogues_start + 4].copy_from_slice(&7_u32.to_le_bytes());
        repair_checksum(&mut bytes);
        let restorations = std::cell::Cell::new(0);
        let restore_counted = |parsed| {
            restorations.set(restorations.get() + 1);
            CompiledGraph::restore_native(parsed)
        };
        assert!(restore_with(&original, &bytes, restore_counted).is_err());
        assert_eq!(restorations.get(), 0);
    }
    #[test]
    fn cache_import_rejects_unknown_symbols_and_bad_patch_sites() {
        let original = graph(&[0xf9400000]);
        assert!(!original.image.relocations.is_empty());
        let mut bytes = Vec::new();
        original.export_native(&mut bytes);
        // Read the serialized lengths, not a retained image body: export may
        // reconstruct/discard its canonical bytes after executable publication.
        let mut layout = Reader {
            bytes: &bytes[..bytes.len() - 16],
            position: 72 + binding_identity(original.plan.bindings.as_ref()).len(),
        };
        // Targets, events, unwind saves, epilogues and memory access landings.
        for width in [9, 13, 10, 8, 22] {
            let count = layout.count(width).unwrap();
            layout.take(count * width).unwrap();
        }
        let relocation_count = layout.count(12).unwrap();
        let first = layout.position;
        layout.take(relocation_count * 12).unwrap();
        let body_len = layout.u32().unwrap();
        let code_start = layout.position;
        assert_eq!(code_start + body_len as usize, bytes.len() - 16);
        let last = first + (relocation_count - 1) * 12;
        let mut unknown = bytes.clone();
        unknown[first + 4] = 255;
        repair_checksum(&mut unknown);
        assert!(restore(&original, &unknown).is_err());
        for offset in [0, 1, u32::MAX, original.image.relocations[0].0 + 1] {
            let mut invalid = bytes.clone();
            invalid[first..first + 4].copy_from_slice(&offset.to_le_bytes());
            repair_checksum(&mut invalid);
            assert!(restore(&original, &invalid).is_err());
        }
        // Keep offsets sorted and representable, so no earlier parser check
        // masks the actual body-boundary admission responsibility.
        for offset in [body_len + 8, body_len + 16] {
            let mut outside_body = bytes.clone();
            outside_body[last..last + 4].copy_from_slice(&offset.to_le_bytes());
            repair_checksum(&mut outside_body);
            assert!(
                restore(&original, &outside_body).is_err(),
                "finite offset {offset} beyond encoded body {body_len}"
            );
        }
        let mut corrupt = bytes;
        corrupt[code_start] ^= 1;
        assert!(restore(&original, &corrupt).is_err());
    }
    #[test]
    fn compact_import_executes_typed_helpers_with_both_native_abis() {
        for abi in [Abi::SystemV, Abi::Windows] {
            let options = SemanticOptions {
                fast_fp: false,
                ..SemanticOptions::SSE2_FAST_FP
            };
            let source: Arc<[u8]> = [0x1e222820_u32, 0xd4000021]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            let original = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                source.clone(),
                options,
                Optimization::Baseline,
                2,
                abi,
                false,
                None,
                None,
            )
            .unwrap();
            let mut bytes = Vec::new();
            original.export_native(&mut bytes);
            let imported = restore(&original, &bytes).unwrap();
            drop(original);
            let mut state = crate::guest::GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.v[1][0] = u64::from(1_f32.to_bits());
            state.registers.v[2][0] = u64::from(2_f32.to_bits());
            let result = imported
                .execute_with_system(&mut state, crate::guest::SystemRegisters::default())
                .unwrap();
            assert_eq!(
                result.event,
                Some(GuestEvent::SupervisorCall {
                    address: 0x1004,
                    immediate: 1
                })
            );
            assert_eq!(state.registers.v[0][0] as u32, 3_f32.to_bits());
        }
    }
    fn native_memory(value: u64) -> Arc<NativeMemory> {
        use jinnxd_memory::{GuestBacking, MemoryTracker};
        let backing = GuestBacking::new(0x1000).unwrap();
        backing.write(0, &value.to_le_bytes()).unwrap();
        let mut space = native_memory::space(backing, 0x10000).unwrap();
        space.map(0x4000, 0, 0x1000).unwrap();
        let tracker = MemoryTracker::new(0, 0x10000).unwrap();
        tracker.notify_map(0x4000, 0x1000).unwrap();
        Arc::new(
            // SAFETY: this fixture retains the owner without replacing its storage;
            // mapping transitions use the registration until all native views retire.
            unsafe { NativeMemory::register(tracker, Arc::new(std::sync::Mutex::new(space))) }
                .unwrap(),
        )
    }
    #[test]
    fn canonical_lifetime_bounded_published_graph_payload_census() {
        crate::test_support::in_child_process(
            module_path!(),
            "canonical_lifetime_bounded_published_graph_payload_census",
            &[],
            canonical_payload_census,
        );
    }
    fn canonical_payload_census() {
        let memory = native_memory(19);
        let source: Arc<[u8]> = 0xf9400020_u32.to_le_bytes().into();
        let mut graphs = Vec::<CompiledGraph>::with_capacity(256);
        for _ in 0..256 {
            let owner = graphs.first().map(|graph| graph.host_entry.clone());
            graphs.push(
                CompiledGraph::compile_linked_owned(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    source.clone(),
                    SemanticOptions::SSE2_FAST_FP,
                    Optimization::Baseline,
                    1,
                    Abi::SystemV,
                    false,
                    owner,
                    memory.native_view(),
                )
                .unwrap(),
            );
        }
        let native_bytes: usize = graphs.iter().map(|graph| graph.code.len()).sum();
        let body_bytes: usize = graphs.iter().map(|graph| graph.body_len).sum();
        let canonical_capacity: usize = graphs
            .iter()
            .map(|graph| graph.image.canonical.capacity())
            .sum();
        assert_eq!(graphs.len(), 256);
        assert_eq!(canonical_capacity, 0);
        let started = std::time::Instant::now();
        let mut artifact_bytes = 0;
        let mut largest_output_capacity = 0;
        for graph in &graphs {
            let mut output = Vec::new();
            graph.export_native(&mut output);
            artifact_bytes += output.len();
            largest_output_capacity = largest_output_capacity.max(output.capacity());
        }
        eprintln!(
            "CANONICAL_PAYLOAD published_graphs={} native_bytes={native_bytes} body_bytes={body_bytes} canonical_capacity={canonical_capacity} artifact_bytes={artifact_bytes} max_single_export_output_capacity={largest_output_capacity} export_pass_us={} application_table_units=unmeasured allocation_peak=unmeasured",
            graphs.len(),
            started.elapsed().as_micros()
        );
        let mut state = crate::guest::GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[1] = 0x4000;
        graphs
            .last()
            .unwrap()
            .execute_with_memory_and_system(
                &mut state,
                &*memory,
                crate::guest::SystemRegisters::default(),
            )
            .unwrap();
        assert_eq!(state.registers.x[0], 19);
        drop(graphs);
    }
    #[test]
    fn canonical_export_preserves_literal_and_live_native_bindings() {
        let first = native_memory(7);
        let second = native_memory(19);
        assert_ne!(
            first.native_view().unwrap().base(),
            second.native_view().unwrap().base()
        );
        // LDR X0,[X1]; MOVZ/MOVK X3 = 0xdef09abc56781234.
        let source: Arc<[u8]> = [
            0xf9400020_u32,
            0xd2824683,
            0xf2aacf03,
            0xf2d35783,
            0xf2fbde03,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        let original = CompiledGraph::compile_linked_owned(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            source,
            SemanticOptions::SSE2_FAST_FP,
            Optimization::Baseline,
            5,
            Abi::SystemV,
            false,
            None,
            first.native_view(),
        )
        .unwrap();
        assert!(!original.image.relocations.is_empty());
        let mut bytes = Vec::new();
        original.export_native(&mut bytes);
        let mut state = crate::guest::GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[1] = 0x4000;
        original
            .execute_with_memory_and_system(
                &mut state,
                &*first,
                crate::guest::SystemRegisters::default(),
            )
            .unwrap();
        assert_eq!(state.registers.x[0], 7);
        assert_eq!(state.registers.x[3], 0xdef09abc56781234);
        let imported = CompiledGraph::import_native(
            &bytes,
            0,
            0x1000,
            ExecutionMode::A64,
            Abi::SystemV,
            original.source.as_ref().unwrap().clone(),
            5,
            original.host_entry.clone(),
            second.native_view(),
            None,
            crate::x86_64::compiler::memory::AccessStrategy::select(),
        )
        .unwrap();
        state.pc = 0x1000;
        state.registers.x[0] = 0;
        state.registers.x[3] = 0;
        imported
            .execute_with_memory_and_system(
                &mut state,
                &*second,
                crate::guest::SystemRegisters::default(),
            )
            .unwrap();
        assert_eq!(state.registers.x[0], 19);
        assert_eq!(state.registers.x[3], 0xdef09abc56781234);
    }
    #[test]
    fn compact_import_rebinds_inline_memory_with_both_native_abis() {
        for abi in [Abi::SystemV, Abi::Windows] {
            let first = native_memory(7);
            let second = native_memory(19);
            let source: Arc<[u8]> = 0xf9400020_u32.to_le_bytes().into();
            let options = SemanticOptions::SSE2_FAST_FP;
            let original = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                source.clone(),
                options,
                Optimization::Baseline,
                1,
                abi,
                false,
                None,
                first.native_view(),
            )
            .unwrap();
            let mut bytes = Vec::new();
            original.export_native(&mut bytes);
            let imported = CompiledGraph::import_native(
                &bytes,
                0,
                0x1000,
                ExecutionMode::A64,
                abi,
                original.source.as_ref().unwrap().clone(),
                1,
                original.host_entry.clone(),
                second.native_view(),
                None,
                crate::x86_64::compiler::memory::AccessStrategy::select(),
            )
            .unwrap();
            let original_canonical_capacity = original.image.canonical.capacity();
            let native_bytes = original.code.len();
            drop(original);
            drop(first);
            let mut state = crate::guest::GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x[1] = 0x4000;
            imported
                .execute_with_memory_and_system(
                    &mut state,
                    &*second,
                    crate::guest::SystemRegisters::default(),
                )
                .unwrap();
            assert_eq!(state.registers.x[0], 19);
            // Export remains available after the original graph and native
            // mapping owner are gone, and after the imported body executed.
            let mut late_bytes = Vec::new();
            imported.export_native(&mut late_bytes);
            assert_eq!(late_bytes, bytes);
            let late = CompiledGraph::import_native(
                &late_bytes,
                0,
                0x1000,
                ExecutionMode::A64,
                abi,
                imported.source.as_ref().unwrap().clone(),
                1,
                imported.host_entry.clone(),
                second.native_view(),
                None,
                crate::x86_64::compiler::memory::AccessStrategy::select(),
            )
            .unwrap();
            state.pc = 0x1000;
            state.registers.x[0] = 0;
            late.execute_with_memory_and_system(
                &mut state,
                &*second,
                crate::guest::SystemRegisters::default(),
            )
            .unwrap();
            assert_eq!(state.registers.x[0], 19);
            eprintln!(
                "CANONICAL_LIFETIME abi={abi:?} native_bytes={native_bytes} artifact_bytes={} original_capacity={original_canonical_capacity} imported_capacity={} late_capacity={}",
                bytes.len(),
                imported.image.canonical.capacity(),
                late.image.canonical.capacity()
            );
            assert_eq!(
                original_canonical_capacity, 0,
                "published original retains canonical allocation"
            );
            assert_eq!(
                imported.image.canonical.capacity(),
                0,
                "imported graph retains canonical allocation"
            );
            assert_eq!(
                late.image.canonical.capacity(),
                0,
                "late imported graph retains canonical allocation"
            );
        }
    }
}
