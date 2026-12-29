//! The retained queue of buffer texture selections and deferred commits.
use super::*;
use crate::buffers::BufferStage;
use crate::texture_array_cache::GuestTexelArray;
use jinnxd_vulkan::graphics::DescriptorDeclaration;

#[derive(Default)]
pub(crate) struct PendingTexels {
    entries: Vec<Work>,
}
enum Work {
    Slot {
        selected: Option<crate::GuestTexelSelection>,
        store: bool,
        stage: BufferStage,
        commit: usize,
        element: usize,
    },
    Commit {
        capture: GuestTexelArray,
        declaration: DescriptorDeclaration,
    },
    /// A scalar texel buffer binding resolved during the deferred buffer commit.
    Texel {
        selected: Option<crate::GuestTexelSelection>,
        store: bool,
        stage: BufferStage,
        declaration: DescriptorDeclaration,
    },
    Empty,
}
impl PendingTexels {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }
    pub(crate) fn reserve_binding(
        &mut self,
        count: usize,
    ) -> Result<usize, crate::TextureCacheError> {
        self.entries.try_reserve(
            count
                .checked_add(1)
                .ok_or(crate::TextureCacheError::HostLimit)?,
        )?;
        Ok(self.entries.len() + count)
    }
    pub(crate) fn slot(
        &mut self,
        selected: Option<crate::GuestTexelSelection>,
        store: bool,
        stage: BufferStage,
        commit: usize,
        element: usize,
    ) {
        self.entries.push(Work::Slot {
            selected,
            store,
            stage,
            commit,
            element,
        });
    }
    pub(super) fn texel(
        &mut self,
        selected: Option<crate::GuestTexelSelection>,
        store: bool,
        stage: BufferStage,
        declaration: DescriptorDeclaration,
    ) -> Result<(), crate::TextureCacheError> {
        self.entries.try_reserve(1)?;
        self.entries.push(Work::Texel {
            selected,
            store,
            stage,
            declaration,
        });
        Ok(())
    }
    pub(super) fn commit(&mut self, capture: GuestTexelArray, declaration: DescriptorDeclaration) {
        self.entries.push(Work::Commit {
            capture,
            declaration,
        });
    }
    /// Sends queued texel bindings to the renderer after the shader buffers.
    pub(crate) fn resolve_renderer(
        &mut self,
        resources: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        for index in 0..self.entries.len() {
            match std::mem::replace(&mut self.entries[index], Work::Empty) {
                Work::Slot {
                    selected,
                    store,
                    stage,
                    commit,
                    element,
                } => {
                    let native = match selected {
                        Some(selected) => selected
                            .bind(
                                resources.buffers,
                                &mut resources.renderer_resources.gal,
                                stage,
                                store,
                            )
                            .map_err(ThreedError::backend)?,
                        None => None,
                    };
                    let Work::Commit { capture, .. } = &mut self.entries[commit] else {
                        unreachable!("pending texel commit");
                    };
                    std::sync::Arc::make_mut(&mut capture.elements)[element] = native;
                }
                Work::Commit {
                    capture,
                    declaration,
                } => {
                    crate::texture_array_cache::set_slot_elements(
                        resources.textures,
                        capture.array.as_ref(),
                        &capture.elements,
                    )
                    .map_err(ThreedError::backend)?;
                    let binding = capture
                        .materialize(&declaration)
                        .map_err(ThreedError::backend)?;
                    resources
                        .renderer_resources
                        .gal
                        .pipeline()
                        .update_binding(binding)
                        .map_err(ThreedError::backend)?;
                }
                Work::Texel {
                    selected,
                    store,
                    stage,
                    declaration,
                } => {
                    let native = match selected {
                        Some(selected) => selected
                            .bind(
                                resources.buffers,
                                &mut resources.renderer_resources.gal,
                                stage,
                                store,
                            )
                            .map_err(ThreedError::backend)?,
                        None => None,
                    };
                    resources
                        .renderer_resources
                        .gal
                        .pipeline()
                        .update_binding(super::scalar::texel_binding(&declaration, native.as_ref()))
                        .map_err(ThreedError::backend)?;
                }
                Work::Empty => unreachable!("pending texel work consumed once"),
            }
        }
        self.clear();
        Ok(())
    }
}
