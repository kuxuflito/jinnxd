use super::cfg::{GraphError, Terminator};
use super::ir::{Attribute, MemorySpace, Opcode, Register, Value};
use super::spirv::ShaderError;
use super::{
    BindingAllocator, CaptureError, DiscoveredProgram, Encoding, HostCapabilities,
    InstructionContext, ResourceCapture, ResourceRegistry, StageCapture, StageParameters,
    lower_instruction_with_context,
};
use crate::context::AssembledFunction;
use std::collections::BTreeSet;

pub(crate) fn reserve_resources(
    program: &DiscoveredProgram,
    context: &InstructionContext<'_>,
    capture: &dyn super::queries::ResourceQueries,
    host: &HostCapabilities,
    pool_handles: Option<u8>,
    registry: &mut ResourceRegistry,
    allocator: &mut BindingAllocator,
) -> Result<(), ShaderError> {
    let recognition = super::function_match::recognize(program);
    let mut functions: Vec<_> = program
        .functions
        .iter()
        .filter(|function| {
            recognition.kind(function.address) == super::function_match::FunctionKind::Ordinary
        })
        .collect();
    functions.sort_by_key(|function| function.address);
    let mut missing = Vec::new();
    for instruction in functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
    {
        if !matches!(
            instruction.encoding,
            Encoding::Ldc
                | Encoding::Tex
                | Encoding::TexB
                | Encoding::Tld
                | Encoding::TldB
                | Encoding::Texs
                | Encoding::Tlds
                | Encoding::TexsF16
                | Encoding::TldsF16
                | Encoding::Tld4
                | Encoding::Tld4B
                | Encoding::Tld4s
                | Encoding::Tld4sF16
                | Encoding::Tmml
                | Encoding::TmmlB
                | Encoding::Txd
                | Encoding::TxdB
                | Encoding::Txq
                | Encoding::TxqB
                | Encoding::Suld
                | Encoding::SuldB
                | Encoding::SuldD
                | Encoding::SuldDB
                | Encoding::Sust
                | Encoding::SustB
                | Encoding::SustD
                | Encoding::SustDB
                | Encoding::Suatom
                | Encoding::SuatomB
                | Encoding::SuatomB2
                | Encoding::SuatomCas
                | Encoding::SuatomCasB
        ) {
            continue;
        }
        let body = lower_instruction_with_context(*instruction, context)
            .map_err(|error| ShaderError::Assembly(super::AssemblyError::Lowering(error)))?;
        // Reserve emitted resources before later SSA cleanup.
        for operation in body.operations {
            match operation.opcode {
                Opcode::LoadConstantBuffer { slot } => {
                    registry
                        .constant_buffer(allocator, u32::from(slot))
                        .map_err(ShaderError::Resource)?;
                }
                Opcode::Texture(texture) => {
                    match super::texture::reserve_direct(
                        texture,
                        registry,
                        allocator,
                        capture,
                        host,
                        pool_handles,
                    ) {
                        Err(ShaderError::Capture(CaptureError::RequiredTextureWord {
                            stage,
                            key,
                            slot,
                            offset,
                        })) => {
                            let word = (stage, key, slot, offset);
                            if !missing.contains(&word) {
                                missing.push(word);
                            }
                        }
                        Err(ShaderError::Capture(CaptureError::RequiredTextureWords(words))) => {
                            for word in words {
                                if !missing.contains(&word) {
                                    missing.push(word);
                                }
                            }
                        }
                        result => result?,
                    }
                }
                _ => {}
            }
        }
    }
    if !missing.is_empty() {
        return Err(ShaderError::Capture(CaptureError::RequiredTextureWords(
            missing,
        )));
    }
    Ok(())
}

pub(crate) fn resources(
    a: &StageCapture,
    b: &StageCapture,
) -> Result<ResourceCapture, CaptureError> {
    let (
        StageParameters::Graphics { state: a_state, .. },
        StageParameters::Graphics { state: b_state, .. },
    ) = (a.parameters(), b.parameters())
    else {
        return Err(CaptureError::InvalidStageGroup);
    };
    if a_state != b_state {
        return Err(CaptureError::ConflictingVertexState("graphics state"));
    }
    b.resources().combine_vertex(a.resources())
}

pub(crate) fn set_local_memory(functions: &mut [AssembledFunction], id: Option<u32>) {
    for operation in functions
        .iter_mut()
        .flat_map(|f| &mut f.graph.blocks)
        .flat_map(|b| &mut b.operations)
    {
        let space = match &mut operation.opcode {
            Opcode::LoadMemory { space }
            | Opcode::StoreMemory { space, .. }
            | Opcode::AtomicMemory { space, .. } => space,
            _ => continue,
        };
        if matches!(space, MemorySpace::Local(_)) {
            *space = MemorySpace::Local(id.unwrap_or(0));
        }
    }
}

pub(crate) fn combine(
    mut a: Vec<AssembledFunction>,
    mut b: Vec<AssembledFunction>,
) -> Result<Vec<AssembledFunction>, GraphError> {
    if a.is_empty() || b.is_empty() {
        return Err(GraphError::Empty);
    }
    let components: BTreeSet<_> = a[0]
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|operation| match operation.opcode {
            Opcode::StoreAttribute {
                attribute: Attribute::User(location),
                component,
            } => Some(location * 4 + component),
            _ => None,
        })
        .collect();
    let offset = a[0].graph.blocks.len();
    let local_offset = a[0]
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .flat_map(|op| op.sources.iter().chain(op.destinations.iter()))
        .filter_map(|value| match value {
            Value::Local(id) => Some(*id),
            _ => None,
        })
        .max()
        .map_or(Ok(0), |id| id.checked_add(1).ok_or(GraphError::ValueLimit))?;
    for block in &mut a[0].graph.blocks {
        for operation in &mut block.operations {
            if let Opcode::StoreAttribute {
                attribute: Attribute::User(location),
                component,
            } = operation.opcode
            {
                operation.opcode = Opcode::Copy;
                operation.destinations = Box::new([Value::Register(Register::VertexOutput(
                    location * 4 + component,
                ))]);
            }
        }
        if block.terminator == Terminator::Return {
            block.terminator = Terminator::Jump(offset);
        }
    }
    let relocate = |value: &mut Value| -> Result<(), GraphError> {
        if let Value::Local(id) = value {
            *id = id.checked_add(local_offset).ok_or(GraphError::ValueLimit)?;
        }
        Ok(())
    };
    for block in &mut b[0].graph.blocks {
        for operation in &mut block.operations {
            for value in operation
                .sources
                .iter_mut()
                .chain(operation.destinations.iter_mut())
            {
                relocate(value)?;
            }
            if let Opcode::LoadAttribute {
                attribute: Attribute::User(location),
                component,
                ..
            } = operation.opcode
                && components.contains(&(location * 4 + component))
            {
                // Loads of forwarded outputs become copies too; only the main functions are
                // rewritten.
                operation.opcode = Opcode::Copy;
                operation.sources = Box::new([Value::Register(Register::VertexOutput(
                    location * 4 + component,
                ))]);
            }
        }
        match &mut block.terminator {
            Terminator::Jump(target) => {
                *target = target.checked_add(offset).ok_or(GraphError::ValueLimit)?
            }
            Terminator::Branch {
                condition,
                when_true,
                when_false,
            } => {
                relocate(condition)?;
                *when_true = when_true
                    .checked_add(offset)
                    .ok_or(GraphError::ValueLimit)?;
                *when_false = when_false
                    .checked_add(offset)
                    .ok_or(GraphError::ValueLimit)?;
            }
            _ => {}
        }
    }
    let mut main = a.remove(0);
    let b_main = b.remove(0);
    main.graph.blocks.extend(b_main.graph.blocks);
    main.warnings.extend(b_main.warnings);
    // Call IDs are not renumbered: the combined list is the merged main, then the first
    // program's functions, then the second's, so a call in the second program reaches the
    // first program's function with the same number. Where that forms a cycle the pair is
    // rejected as recursive. This matches the recorded pairs, where the reference output for
    // such a pair is invalid.
    let mut functions = Vec::with_capacity(1 + a.len() + b.len());
    functions.push(main);
    functions.extend(a);
    functions.extend(b);
    Ok(functions)
}
