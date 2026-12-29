use super::{Native, OptimizingProvider, error};
use crate::{
    dispatch::provider::{
        CompilationTier, ExecutableTranslation, Successor, SuccessorKind, TranslationError,
        TranslationRequest,
    },
    guest::ExecutionMode,
    x86_64::{Abi, compiler::CompiledGraph},
};
use std::sync::Arc;
impl OptimizingProvider {
    pub(super) fn import_artifact(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
        artifact: &[u8],
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.import_artifact_bound(request, tier, artifact, None)
    }
    pub(super) fn import_artifact_bound(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
        artifact: &[u8],
        bindings: Option<crate::dispatch::provider::NativeBindings>,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.validate(request, tier)?;
        let tag_offset = 17;
        let tag = *artifact
            .get(tag_offset)
            .ok_or_else(|| TranslationError("truncated provider artifact".into()))?;
        let header = artifact_header(request, tier, tag);
        if artifact.get(..header.len()) != Some(header.as_slice()) {
            return Err(TranslationError(
                "incompatible provider artifact identity".into(),
            ));
        }
        let mut tail = &artifact[header.len()..];
        let successor_count = take_u32(&mut tail)? as usize;
        if successor_count > tail.len() / 9 {
            return Err(TranslationError("truncated artifact successors".into()));
        }
        let mut restored_successors = Vec::with_capacity(successor_count);
        for _ in 0..successor_count {
            let address = u64::from_le_bytes(tail[..8].try_into().unwrap());
            let kind = match tail[8] {
                0 => SuccessorKind::Callee,
                1 => SuccessorKind::Continuation,
                _ => return Err(TranslationError("invalid artifact successor kind".into())),
            };
            let width = if request.mode == ExecutionMode::Thumb {
                2
            } else {
                4
            };
            if !address.is_multiple_of(width)
                || restored_successors
                    .last()
                    .is_some_and(|previous: &Successor| {
                        (previous.address, previous.kind as u8) >= (address, kind as u8)
                    })
            {
                return Err(TranslationError("invalid artifact successors".into()));
            }
            tail = &tail[9..];
            restored_successors.push(Successor { address, kind });
        }
        let body_offset = artifact.len() - tail.len();
        let host_abi = if cfg!(target_os = "windows") {
            Abi::Windows
        } else {
            Abi::SystemV
        };
        if tag != 0 {
            return Err(TranslationError("artifact native entry ABI differs".into()));
        }
        let code = CompiledGraph::import_native(
            artifact,
            body_offset,
            request.entry,
            request.mode,
            host_abi,
            super::super::graph::Source {
                base: request.coverage_start,
                bytes: request.bytes.clone(),
                options: self.options,
            },
            request.instruction_count,
            self.host_entry.clone(),
            request.native_memory.clone(),
            bindings,
            crate::x86_64::compiler::memory::AccessStrategy::select(),
        )
        .map_err(error)?;
        if !code.is_production() {
            return Err(TranslationError(
                "diagnostic artifact cannot enter production table".into(),
            ));
        }
        Ok(Arc::new(Native {
            step: false,
            code,
            request: request.clone(),
            tier,
            successors: restored_successors,
        }))
    }
}
impl Native {
    pub(super) fn export_artifact(&self) -> Option<Vec<u8>> {
        if !self.code.is_linked() {
            return None;
        }
        let mut bytes = prefix(&self.request, self.tier, &self.successors);
        self.code.export_native(&mut bytes);
        Some(bytes)
    }
}
pub(super) fn prefix(
    request: &TranslationRequest,
    tier: CompilationTier,
    successors: &[Successor],
) -> Vec<u8> {
    let mut bytes = artifact_header(request, tier, 0);
    bytes.extend_from_slice(&(successors.len() as u32).to_le_bytes());
    for successor in successors {
        bytes.extend_from_slice(&successor.address.to_le_bytes());
        bytes.push(match successor.kind {
            SuccessorKind::Callee => 0,
            SuccessorKind::Continuation => 1,
        });
    }
    bytes
}
fn tier_byte(tier: CompilationTier) -> u8 {
    match tier {
        CompilationTier::Baseline => 0,
        CompilationTier::Optimized => 1,
    }
}
/// The envelope binds profile and code generation identity. The native payload
/// binds captured source and checks integrity before restoring typed relocations.
fn artifact_header(request: &TranslationRequest, tier: CompilationTier, tag: u8) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"JNPROV51");
    out.push(tier_byte(tier));
    out.extend_from_slice(&request.entry.to_le_bytes());
    out.push(tag);
    out.push(match request.mode {
        ExecutionMode::A64 => 0,
        ExecutionMode::Arm => 1,
        ExecutionMode::Thumb => 2,
    });
    out.extend_from_slice(&request.coverage_start.to_le_bytes());
    out.extend_from_slice(&request.instruction_count.to_le_bytes());
    out.extend_from_slice(&request.compatibility.schema.to_le_bytes());
    out.extend_from_slice(&request.compatibility.host_features.to_le_bytes());
    for value in [
        &request.compatibility.host_abi,
        &request.compatibility.compiler,
    ] {
        out.extend_from_slice(&(value.len() as u32).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }
    out
}

fn take_u32(input: &mut &[u8]) -> Result<u32, TranslationError> {
    let raw = input
        .get(..4)
        .ok_or_else(|| TranslationError("truncated provider artifact".into()))?;
    let value = u32::from_le_bytes(raw.try_into().unwrap());
    *input = &input[4..];
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::provider::CompileProvider;

    #[test]
    fn native_integrity_covers_successors_outside_the_code_payload() {
        let provider = OptimizingProvider::default();
        let captured = super::super::test_words::captured_words(
            &provider,
            0x1000,
            ExecutionMode::A64,
            &super::super::test_words::CALL_ADD_RETURN,
            3,
        );
        let request = &captured.request;
        let tier = CompilationTier::Baseline;
        let code = provider.compile(&captured, tier).unwrap();
        let mut bytes = code.export().unwrap();
        let first_successor = artifact_header(request, tier, 0).len() + 4;
        // Change the first continuation to another aligned, sorted address.
        bytes[first_successor] ^= 4;
        assert!(provider.import(request, tier, &bytes).is_err());
    }
}
