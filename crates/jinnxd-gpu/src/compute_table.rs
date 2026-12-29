//! The back's view of the renderer's compute binding table: what this
//! channel's launches last sent there, so a launch sends only what changed.
use super::*;
use crate::shader_textures::{BindingPools, RetainedBindings, TextureStates};
use jinnxd_vulkan::gal::{Binding, DescriptorBinding, GalProducer};

/// The compute table as this channel's launches left it. Only guest compute
/// launches write the table, so it holds what was sent until another
/// channel's launches run.
#[derive(Default)]
pub(super) struct ComputeTable {
    /// Scalar texture and image bindings and the pools they came from.
    texture_states: TextureStates,
    pools: Option<BindingPools>,
    /// Storage and constant buffer bindings, by set and binding.
    buffers: Vec<DescriptorBinding>,
    /// The buffer cache's replacement count when `buffers` was sent: a
    /// replacement changes host buffer handles, and a handle can be reused.
    buffers_modified: u64,
    /// The program of the last launch, against whose texture specialization
    /// every texture binding it left was checked.
    program: Option<Arc<CachedComputeProgram>>,
}
impl ComputeTable {
    pub(super) fn program(&self) -> Option<Arc<CachedComputeProgram>> {
        self.program.clone()
    }
    /// Whether the last launch ran `program`.
    pub(super) fn ran(&self, program: Option<&Arc<CachedComputeProgram>>) -> bool {
        matches!((&self.program, program), (Some(last), Some(program)) if Arc::ptr_eq(last, program))
    }
    pub(super) fn set_program(&mut self, program: Option<Arc<CachedComputeProgram>>) {
        self.program = program;
    }
    pub(super) fn retained_textures(&mut self) -> RetainedBindings<'_> {
        RetainedBindings {
            states: &mut self.texture_states,
            pools: &mut self.pools,
        }
    }
    /// Gives the retained scalar bindings the view types a new program
    /// declares, sending those whose view changed.
    pub(super) fn set_view_targets(
        &mut self,
        metadata: &jinnxd_vulkan::graphics::ProgramMetadata,
        resources: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        let gal = &resources.renderer_resources.gal;
        crate::shader_textures::set_view_targets(
            metadata,
            Stage::Compute,
            (&mut self.texture_states, &mut *resources.textures),
            |binding| {
                gal.pipeline()
                    .update_binding(binding)
                    .map_err(ThreedError::backend)
            },
        )
    }
    /// Forgets the sent buffer bindings after the cache replaced buffers.
    pub(super) fn check_buffers(&mut self, buffers_modified: u64) {
        if self.buffers_modified != buffers_modified {
            self.buffers_modified = buffers_modified;
            self.buffers.clear();
        }
    }
    /// Sends the buffer bindings of `bindings` that differ from what the
    /// table holds, and every binding of a buffer the program writes: the
    /// renderer invalidates converted copies of a buffer when a writing
    /// binding arrives. Leaves `bindings` empty.
    pub(super) fn send_changed(
        &mut self,
        bindings: &mut Vec<DescriptorBinding>,
        gal: &GalProducer,
    ) -> Result<(), ThreedError> {
        let held = &mut self.buffers;
        bindings.retain(|binding| {
            let writes = binding.elements.iter().any(|element| {
                matches!(
                    element,
                    Binding::Buffer(range) if range.write
                ) || matches!(element, Binding::EmptyBuffer { write: true, .. })
            });
            match held
                .iter_mut()
                .find(|held| held.set == binding.set && held.binding == binding.binding)
            {
                Some(held) if held.elements == binding.elements => writes,
                Some(held) => {
                    held.elements.clone_from(&binding.elements);
                    true
                }
                None => {
                    held.push(binding.clone());
                    true
                }
            }
        });
        if bindings.is_empty() {
            return Ok(());
        }
        gal.pipeline().update_bindings(bindings)?;
        Ok(())
    }
}
