use crate::buffers::BufferStage;
use crate::report_semaphore::{
    Operation, ReportSemaphore, SemaphoreClass, Source, Structure, reset_counter,
};
use crate::shader_buffers::BufferBindingMode;
use crate::threed_buffers::FeedbackCommit;
use crate::threed_state::{
    RenderStateInputs, STATE_AFTER_INDEX_BUFFER, STATE_BEFORE_INDEX_BUFFER, clear_state, feedback,
    graphics_state, pools,
};
use crate::*;
use ash::vk;
use jinnxd_shader::{CompilationInput, CompileOptions, Stage};
use jinnxd_vulkan::{
    compute::{ComputeCompiler, ProgramCompileTicket, ProgramSource},
    gal::{BufferRange, Draw, VertexBuffer as VertexBinding},
    graphics::*,
};
use std::sync::Arc;
#[path = "threed_preparation.rs"]
mod preparation;
use preparation::PreparedProgram;

type VertexBindings =
    smallvec::SmallVec<[VertexBinding; crate::threed_buffers::ZERO_VERTEX_BINDING as usize + 1]>;

fn buffer_program(program: &ProgramMetadata, stage: Stage) -> (&ProgramMetadata, Stage) {
    let transformed = match stage {
        Stage::Vertex => program.vertex_as_compute(),
        Stage::Geometry => program.geometry_as_compute(),
        _ => None,
    };
    transformed.map_or((program, stage), |program| {
        (program.as_ref(), Stage::Compute)
    })
}

pub(crate) trait ThreedEffects {
    type CounterView: jinnxd_vulkan::gal::CounterView;
    /// Publishes host syncs left pending by a FIFO idle wait before draw updates.
    fn create_pending_syncs(&mut self, _resources: &mut GuestResources) -> Result<(), ThreedError> {
        Ok(())
    }
    fn end_conditional(&mut self, _resources: &mut GuestResources) {}
    fn method(
        &mut self,
        offset: u32,
        value: u32,
        state: &RegisterState,
        resources: &mut GuestResources,
    ) -> Result<(), ThreedError>;
    fn conditional(
        &mut self,
        address: u64,
        condition: u32,
        resources: &mut GuestResources,
    ) -> Result<bool, ThreedError>;
    fn counter_report(
        &mut self,
        kind: CounterKind,
        address: u64,
        structure: Structure,
        timestamp: u64,
        divisor: f32,
    ) -> Result<jinnxd_vulkan::gal::CounterEvent<Self::CounterView>, ThreedError>;
    fn timestamp(&self) -> u64;
    /// The GPU whose 3D class receives the methods.
    fn architecture(&self) -> crate::GpuArchitecture;
}
/// Transform feedback buffers selected for `generation`, with each
/// misaligned start in words. `created` records whether the buffers have
/// been materialized in the cache.
pub(super) struct FeedbackSelection {
    pub(super) generation: u64,
    pub(super) buffers: [Option<BufferBounds>; 4],
    pub(super) offsets: [u32; 4],
    pub(super) created: bool,
}
struct NativeFeedbackSelection {
    enabled: bool,
    /// The ranges to bind, when the feedback buffers bind again.
    ranges: Option<[Option<BufferRange>; 4]>,
}
#[path = "threed_selection.rs"]
mod selection;
use selection::ShaderAddresses;
pub(crate) use selection::{GraphicsPrograms, ShaderCacheHashTable};
/// Whether a skipped draw already ran its texture commit, which ages the
/// texture and sampler pool caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextureCommit {
    Pending,
    Done,
}
/// The inputs every stage of one texture commit shares.
struct TextureCommitInputs<'a> {
    maps: &'a GpuAddressSpace,
    config: PoolConfig,
    render_target_size: Option<[u32; 2]>,
}
/// The stage of each bank from vertex B through fragment, the order of the
/// captured uniform slots, for `program`.
fn slot_stages(program: &ProgramMetadata) -> [Stage; 5] {
    preparation::BankLayout::of_program(program).slot_stages()
}
/// Texture commit result consumed by the buffer commit.
enum CommittedBindings {
    /// The current program (`last_program`) committed its textures.
    Ready,
    Failed(TextureCommit),
}

pub(crate) struct ThreedExecutor {
    preparation: preparation::GraphicsPreparation,
    selection: Option<selection::ShaderSelection>,
    render_state: crate::threed_state::RenderStateUpdater,
    program: Option<ProgramCompileTicket>,
    source: Option<ProgramSource>,
    unaligned: bool,
    feedback: Option<FeedbackSelection>,
    /// The linked program used by a draw, lent through `with_program`.
    last_program: Option<Arc<jinnxd_vulkan::compute::LinkedProgram>>,
    images: ThreedImages,
    ordinary_buffers: crate::threed_buffers::OrdinaryBuffers,
    buffer_bindings: crate::threed_buffers::GraphicsBufferState,
    vtg: crate::threed_compute_draw::VtgContext,
    target_selection: crate::threed_targets::TargetSelection,
    inline_indices: crate::inline_indices::InlineIndexStreamer,
    last_draw_enabled: bool,
    render_target_scale: f32,
    /// Fragment scale count last given to the support buffer.
    last_fragment_scales: usize,
    bound_targets: [Option<crate::image::TextureId>; 9],
    targets_bound: [bool; 9],
    /// Pools used by the last graphics texture commit.
    binding_pools: Option<crate::shader_textures::BindingPools>,
    /// Retained graphics texture binding state.
    texture_states: crate::shader_textures::TextureStates,
    /// Scratch storage or uniform bindings sent through the GAL span arena;
    /// the vector retains capacity across commits.
    buffer_ranges: Vec<jinnxd_vulkan::gal::DescriptorBinding>,
    pending_texels: crate::shader_textures::PendingTexels,
    /// Prepared state consumed when the draw is submitted.
    committed_draw: Option<CommittedDraw>,
    /// Whether the selected vertex stage reads the instance index.
    vs_uses_instance_id: bool,
    /// Whether an indirect mesh draw has been skipped, which is logged once.
    skipped_indirect_mesh: bool,
}
impl Default for ThreedExecutor {
    fn default() -> Self {
        Self {
            preparation: preparation::GraphicsPreparation::default(),
            selection: None,
            render_state: Default::default(),
            program: None,
            source: None,
            unaligned: false,
            feedback: None,
            last_program: None,
            images: ThreedImages::default(),
            ordinary_buffers: crate::threed_buffers::OrdinaryBuffers::default(),
            buffer_bindings: Default::default(),
            vtg: Default::default(),
            target_selection: crate::threed_targets::TargetSelection::default(),
            inline_indices: Default::default(),
            last_draw_enabled: true,
            render_target_scale: 1.0,
            last_fragment_scales: 0,
            bound_targets: std::array::from_fn(|_| None),
            targets_bound: [false; 9],
            binding_pools: None,
            texture_states: Default::default(),
            buffer_ranges: Vec::new(),
            pending_texels: Default::default(),
            committed_draw: None,
            vs_uses_instance_id: false,
            skipped_indirect_mesh: false,
        }
    }
}
/// Outcome of draw preparation.
enum CommittedDraw {
    /// Conditional rendering disabled the draw.
    Disabled,
    /// The program did not link; the backend draws nothing.
    Failed,
    /// The pipeline state is published; the draw follows.
    Graphics,
    /// A vertex-as-compute program.
    Vtg,
}
/// Signals texture modification and creates a host sync if the group needs one.
fn signal_modifying(
    resources: &mut GuestResources,
    texture: crate::image::TextureId,
    bound: bool,
) -> Result<(), ThreedError> {
    if resources
        .textures
        .signal_modifying(texture, bound, &resources.channel.sync)
        .map_err(ThreedError::backend)?
    {
        resources.create_host_sync_if_needed(HostSyncFlags::FORCE)?;
    }
    Ok(())
}
pub(crate) struct NativeThreed<'a, E: ThreedEffects> {
    executor: &'a mut ThreedExecutor,
    resources: GuestResources<'a>,

    compiler: &'a ComputeCompiler,
    effects: &'a mut E,
}
impl ThreedExecutor {
    /// Signals the current targets as unbound once. The next target update
    /// binds and signals them again.
    pub(crate) fn refresh_modified_textures(
        &mut self,
        resources: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        for index in 0..9 {
            if !self.targets_bound[index] {
                continue;
            }
            if let Some(texture) = self.bound_targets[index] {
                signal_modifying(resources, texture, false)?;
            }
            self.targets_bound[index] = false;
        }
        Ok(())
    }
    /// Signals bound targets and rebuilds attachments whose host texture changed.
    /// Returns whether a changed target's scale differs from the render-target scale.
    fn update_render_targets(
        &mut self,
        resources: &mut GuestResources,
    ) -> Result<bool, ThreedError> {
        for index in 0..9 {
            if !self.targets_bound[index]
                && let Some(texture) = self.bound_targets[index]
            {
                signal_modifying(resources, texture, true)?;
                self.targets_bound[index] = true;
            }
        }
        let selection = &mut self.target_selection;
        let textures = &mut *resources.textures;
        let changed: [bool; 9] = std::array::from_fn(|index| {
            let published = selection.hosts[index].as_ref();
            match self.bound_targets[index] {
                Some(texture) => textures
                    .get(texture)
                    .is_none_or(|texture| texture.host_texture() != published),
                None => published.is_some(),
            }
        });
        let mut scale_mismatch = false;
        if changed.contains(&true) {
            selection.attachments = crate::threed_targets::render_targets(
                &resources.renderer_resources.gal,
                textures,
                &self.bound_targets,
            )?;
            for (index, texture) in self.bound_targets.iter().enumerate() {
                if !changed[index] {
                    continue;
                }
                let texture = texture.and_then(|texture| textures.get(texture));
                selection.hosts[index] =
                    texture.and_then(|texture| texture.host_texture().cloned());
                scale_mismatch |= texture
                    .is_some_and(|texture| texture.scale_factor() != self.render_target_scale);
            }
            selection.publish_pending = true;
        }
        Ok(scale_mismatch)
    }
    fn bind_target(
        &mut self,
        resources: &mut GuestResources,
        index: usize,
        texture: Option<crate::image::TextureId>,
    ) -> Result<(), ThreedError> {
        let unchanged = self.bound_targets[index] == texture;
        if !unchanged && self.targets_bound[index] {
            if let Some(old) = self.bound_targets[index] {
                signal_modifying(resources, old, false)?;
            }
            self.targets_bound[index] = false;
        }
        if !unchanged && let Some(texture) = texture {
            signal_modifying(resources, texture, true)?;
            self.targets_bound[index] = true;
        }
        self.bound_targets[index] = texture;
        Ok(())
    }
    /// Invalidates shader selection and buffer bindings after an operation
    /// that can overwrite graphics bindings.
    fn force_shader_update(&mut self) {
        self.buffer_bindings.rebind();
        self.selection = None;
        // Layer metadata remains current until the dirty shader state is updated.
    }
    /// The current program of a draw whose program linked.
    fn current_program(&self) -> Result<&Arc<jinnxd_vulkan::compute::LinkedProgram>, ThreedError> {
        self.last_program
            .as_ref()
            .ok_or_else(|| ThreedError::Invalid("draw without a linked program"))
    }
    /// Forces texture bindings and render targets to be bound again.
    fn rebind_textures(&mut self) {
        self.texture_states.rebind();
        self.target_selection.rebind();
    }
    /// Invalidates shader, render, buffer and texture state for the next update.
    pub(crate) fn force_state_update(&mut self) {
        self.force_shader_update();
        self.render_state.invalidate();
        self.feedback = None;
        self.ordinary_buffers.force_update();
        self.target_selection.force_update();
        self.rebind_textures();
    }
    pub(crate) fn backend<'a, E: ThreedEffects>(
        &'a mut self,
        resources: GuestResources<'a>,

        compiler: &'a ComputeCompiler,
        effects: &'a mut E,
    ) -> NativeThreed<'a, E> {
        NativeThreed {
            executor: self,
            resources,

            compiler,
            effects,
        }
    }
}
impl<'a, E: ThreedEffects> NativeThreed<'a, E> {
    /// Moves the current program out for `use_program`, avoiding an `Arc` clone.
    /// Restores it even on error, unless the call selected a replacement.
    fn with_program<R>(
        &mut self,
        use_program: impl FnOnce(
            &mut Self,
            &Arc<jinnxd_vulkan::compute::LinkedProgram>,
        ) -> Result<R, ThreedError>,
    ) -> Result<R, ThreedError> {
        let program = self
            .executor
            .last_program
            .take()
            .ok_or_else(|| ThreedError::Invalid("draw without a linked program"))?;
        let result = use_program(self, &program);
        self.executor.last_program.get_or_insert(program);
        result
    }
    /// Renderer and draw inputs for render-state updates, with advanced blend
    /// enabled only when the host supports it.
    fn render_inputs(&self, state: &ThreedSnapshot, indexed: bool) -> RenderStateInputs {
        let device = self.resources.renderer_resources.gal.device();
        let features = device.enabled_features();
        RenderStateInputs {
            advanced_blend: state
                .advanced_blend
                .filter(|_| device.capabilities().advanced_blend.is_some()),
            render_scale: self.executor.render_target_scale,
            viewport_limit: if features.multi_viewport {
                device.limits().max_viewports
            } else {
                1
            },
            indexed,
        }
    }

    /// Select the shader program only. This does not evaluate conditional
    /// rendering, report counters, or submit a guest draw.
    fn prepare_shader_only(
        &mut self,
        state: &ThreedSnapshot,
    ) -> Result<PreparedProgram, ThreedError> {
        self.executor
            .prepare_shader_only(&mut self.resources, self.compiler, state)
    }
    /// Updates vertex buffers, render state, the index buffer and multisampling
    /// before shader selection.
    fn update_state(
        &mut self,
        state: &ThreedSnapshot,
        draw: BufferDrawState,
    ) -> Result<(), ThreedError> {
        let maps = self.resources.maps;
        {
            let gal = &mut self.resources.renderer_resources.gal;
            let ordinary = &mut self.executor.ordinary_buffers;
            let vertices =
                ordinary.update_vertices(self.resources.buffers, gal, maps, state, draw)?;
            self.executor.buffer_bindings.vertex_dirty |= vertices;
            ordinary.update_attributes(gal, state)?;
        }
        let inputs = self.render_inputs(state, draw.indexed);
        self.executor.render_state.update(
            state,
            inputs,
            STATE_BEFORE_INDEX_BUFFER,
            self.resources.renderer_resources.gal.pipeline(),
            &mut self.resources.renderer_resources.support_buffer,
        )?;
        let index = self.executor.ordinary_buffers.update_index(
            self.resources.buffers,
            &mut self.resources.renderer_resources.gal,
            maps,
            state,
        )?;
        self.executor.buffer_bindings.index_dirty |= index;
        self.executor.render_state.update(
            state,
            inputs,
            STATE_AFTER_INDEX_BUFFER,
            self.resources.renderer_resources.gal.pipeline(),
            &mut self.resources.renderer_resources.support_buffer,
        )
    }
    /// Applies draw-dependent invalidations and state updates, then selects the
    /// shader program and publishes its fragment-coordinate and binding state.
    fn prepare_draw_program(
        &mut self,
        state: &ThreedSnapshot,
    ) -> Result<PreparedProgram, ThreedError> {
        if self.executor.ordinary_buffers.force_draw_changes(state)? {
            self.executor
                .render_state
                .draw_kind_changed(state.registers)?;
        }
        self.end_transform_feedback(state)?;
        self.update_state(state, state.buffer_draw)?;
        let result = self.prepare_shader_only(state)?;
        self.executor.vs_uses_instance_id = match result {
            PreparedProgram::Ready => {
                let program = self.executor.current_program()?;
                program
                    .guest_metadata(Stage::Vertex)
                    .is_some_and(|metadata| metadata.uses_instance_id)
                    || program
                        .vertex_as_compute()
                        .and_then(|child| child.guest_metadata(Stage::Compute))
                        .is_some_and(|metadata| metadata.uses_instance_id)
            }
            // Translation metadata, when the failure came later, still says
            // whether the vertex stage reads the instance index.
            PreparedProgram::Failed => self
                .executor
                .program
                .as_ref()
                .and_then(|ticket| ticket.prepared_metadata())
                .is_some_and(|info| {
                    info.stage_metadata(Stage::Vertex)
                        .is_some_and(|metadata| metadata.uses_instance_id)
                }),
        };
        self.materialize_source_bindings(state)?;
        if !self.executor.preparation.reused_selection {
            self.select_fragment_coordinate(state, &result)?;
        }
        // A fresh selection publishes the program even when the cache returns
        // the same host program.
        if result == PreparedProgram::Ready && !self.executor.preparation.reused_selection {
            self.set_program()?;
        }
        Ok(result)
    }
    /// Dirties shader buffers, updates texture view targets and publishes the program.
    fn set_program(&mut self) -> Result<(), ThreedError> {
        self.executor.buffer_bindings.storage_dirty = true;
        self.executor.buffer_bindings.uniform_dirty = true;
        let program = self
            .executor
            .last_program
            .as_ref()
            .ok_or_else(|| ThreedError::Invalid("draw without a linked program"))?;
        let gal = &mut self.resources.renderer_resources.gal;
        for stage in slot_stages(program.metadata()) {
            let (metadata, declared_stage) = buffer_program(program.metadata(), stage);
            crate::shader_textures::set_view_targets(
                metadata,
                declared_stage,
                (
                    &mut self.executor.texture_states,
                    &mut *self.resources.textures,
                ),
                |binding| {
                    gal.pipeline()
                        .update_binding(binding)
                        .map_err(ThreedError::backend)
                },
            )?;
        }
        gal.pipeline().set_program(program.program())?;
        Ok(())
    }
    /// Ends active native transform feedback when it becomes disabled.
    fn end_transform_feedback(&mut self, state: &ThreedSnapshot) -> Result<(), ThreedError> {
        if self.resources.renderer_resources.feedback_enabled
            && !self.transform_feedback_enabled(state)?
        {
            let pipeline = self.resources.renderer_resources.gal.pipeline();
            pipeline.end_transform_feedback()?;
            self.resources.renderer_resources.feedback_enabled = false;
        }
        Ok(())
    }
    /// Whether the guest enables transform feedback and the host supports it.
    fn transform_feedback_enabled(&self, state: &ThreedSnapshot) -> Result<bool, ThreedError> {
        let supported = self
            .resources
            .renderer_resources
            .gal
            .device()
            .capabilities()
            .transform_feedback;
        Ok(supported && state.registers.read(0x744)? & 1 != 0)
    }
    fn clear_preparation(&mut self) {
        self.executor.program = None;
        self.executor.preparation.ready = None;
        self.executor.preparation.reused_selection = false;
        self.executor.source = None;
    }
    /// Selects color and depth-stencil targets, updates their scale and clip
    /// region, and refreshes blend state for formats without an alpha channel.
    /// A control-based policy reuses targets until their register generation changes.
    fn update_render_target_state(
        &mut self,
        state: &ThreedSnapshot,
        policy: crate::threed_targets::TargetPolicy,
    ) -> Result<(), ThreedError> {
        if !self
            .executor
            .target_selection
            .needs_update(state.render_target_generation, policy)
        {
            return Ok(());
        }
        let r = &state.registers;
        let control = r.read(0x121c)?;
        let count = if policy.use_control {
            (control & 15).min(8)
        } else {
            8
        };
        let samples = crate::threed_targets::samples(r, state.architecture)?;
        self.resources
            .renderer_resources
            .support_buffer
            .set_alpha_to_coverage_samples(samples[0] * samples[1]);
        let hint = crate::threed_targets::size_hint(r, samples)?;
        let maps = self.resources.maps;
        let host_bgra = self
            .resources
            .renderer_resources
            .gal
            .device()
            .capabilities()
            .shader_host()
            .bgra_formats;
        let mut no_alpha_targets = 0u32;
        for slot in 0..9 {
            // A disabled color slot clears its conversion; a failed lookup retains it.
            let mut disabled = false;
            let texture = if slot == 8 {
                if policy.depth_stencil && r.read(0x1538)? & 1 != 0 {
                    let info = crate::threed_targets::target_info(
                        r,
                        0xfe0,
                        samples,
                        true,
                        policy.layered,
                        hint,
                        state.architecture.gob_arrangement(),
                    )?;
                    self.lookup_target(maps, info, policy.discard_clip, hint)?
                } else {
                    None
                }
            } else if slot < count as usize
                && policy
                    .single_color
                    .is_none_or(|color| color == Some(slot as u32))
            {
                let index = if policy.use_control {
                    (control >> (4 + slot as u32 * 3)) & 7
                } else {
                    slot as u32
                };
                let offset = 0x800 + index * 64;
                if r.read(offset + 16)? == 0 || r.read(offset + 8)? == 0 {
                    disabled = true;
                    None
                } else {
                    if crate::threed_state::no_alpha(r.read(offset + 16)?) {
                        no_alpha_targets |= 1 << slot;
                    }
                    let info = crate::threed_targets::target_info(
                        r,
                        offset,
                        samples,
                        false,
                        policy.layered,
                        hint,
                        state.architecture.gob_arrangement(),
                    )?;
                    let texture = self.lookup_target(maps, info, policy.discard_clip, hint)?;
                    if let Some(texture) = texture {
                        // Shader color conversion follows the target format.
                        let format = self
                            .resources
                            .textures
                            .texture(texture)
                            .map_err(ThreedError::backend)?
                            .info()
                            .format
                            .format;
                        let support = &mut self.resources.renderer_resources.support_buffer;
                        if !host_bgra {
                            support.set_render_target_is_bgra(
                                slot,
                                crate::support_buffer::is_bgr(format),
                            );
                        }
                        support.set_render_target_unorm_bits(slot, Some(format));
                    }
                    texture
                }
            } else {
                disabled = true;
                None
            };
            if disabled {
                self.resources
                    .renderer_resources
                    .support_buffer
                    .set_render_target_unorm_bits(slot, None);
            }
            // Bind each target before creating the next slot.
            self.executor
                .bind_target(&mut self.resources, slot, texture)?;
        }
        self.executor.target_selection.generation =
            policy.use_control.then_some(state.render_target_generation);
        self.render_targets_bound(state, policy.use_control, no_alpha_targets)
    }
    /// Reconciles target scale, clip region and destination-alpha blend state
    /// after binding targets.
    fn render_targets_bound(
        &mut self,
        state: &ThreedSnapshot,
        use_control: bool,
        no_alpha_targets: u32,
    ) -> Result<(), ThreedError> {
        let scale = self.executor.render_target_scale;
        self.update_render_target_scale()?;
        let render_scale = self.executor.render_target_scale;
        if render_scale != scale {
            let inputs = self.render_inputs(state, false);
            let pipeline = self.resources.renderer_resources.gal.pipeline();
            let support = &mut self.resources.renderer_resources.support_buffer;
            support.set_render_target_scale(render_scale);
            self.executor
                .render_state
                .update_render_target_scale(state, inputs, pipeline, support)?;
        }
        if use_control {
            let inputs = self.render_inputs(state, false);
            let pipeline = self.resources.renderer_resources.gal.pipeline();
            let support = &mut self.resources.renderer_resources.support_buffer;
            self.executor.render_state.update_no_alpha_targets(
                no_alpha_targets,
                state,
                inputs,
                pipeline,
                support,
            )?;
        }
        Ok(())
    }
    /// Propagates scale blacklisting or a common scale through bound targets.
    /// Keeps the current scale when no targets are bound.
    fn update_render_target_scale(&mut self) -> Result<(), ThreedError> {
        let targets = &self.executor.bound_targets;
        let textures = &mut *self.resources.textures;
        let (scale, mismatch, blacklist) = crate::threed_targets::scale_policy(
            textures.res_scale(),
            targets
                .iter()
                .flatten()
                .filter_map(|texture| textures.get(*texture))
                .map(|texture| (texture.scale_factor(), texture.scale_mode())),
        );
        if mismatch {
            for &texture in targets.iter().flatten() {
                if blacklist {
                    textures
                        .blacklist_scale(texture)
                        .map_err(ThreedError::backend)?;
                } else {
                    textures
                        .set_scale(texture, scale)
                        .map_err(ThreedError::backend)?;
                }
            }
        }
        if targets.iter().any(Option::is_some) {
            self.executor.render_target_scale = scale;
        }
        Ok(())
    }
    /// The bound targets and scale of a clear or texture draw. The renderer
    /// receives the attachments with that operation if they changed.
    fn image_targets(
        selection: &mut crate::threed_targets::TargetSelection,
        render_scale: f32,
    ) -> ThreedImageTargets<'_> {
        let publish = std::mem::take(&mut selection.publish_pending);
        ThreedImageTargets {
            publication: publish.then_some(&selection.attachments),
            render_scale,
        }
    }
    /// Finds or creates a render-target texture and synchronizes its memory.
    fn lookup_target(
        &mut self,
        maps: &GpuAddressSpace,
        info: TextureInfo,
        discard: bool,
        hint: [u32; 2],
    ) -> Result<Option<crate::image::TextureId>, ThreedError> {
        let mut flags = crate::image::TextureSearchFlags::WITH_UPSCALE;
        if discard {
            flags |= crate::image::TextureSearchFlags::DISCARD_DATA;
        }
        let texture = self
            .resources
            .textures
            .find_or_create_texture(
                Some(maps),
                flags,
                info,
                Some([hint[0] as i32, hint[1] as i32]),
                None,
                &self.resources.channel.sync,
            )
            .map_err(ThreedError::backend)?;
        if let Some(texture) = texture {
            self.resources
                .textures
                .synchronize_memory(texture, &self.resources.channel.sync)
                .map_err(ThreedError::backend)?;
        }
        Ok(texture)
    }
    /// Binds a dirty index buffer or synchronizes a clean one. An unmapped
    /// range leaves the renderer's index binding unchanged.
    fn commit_index_buffer(&mut self) -> Result<Option<(BufferRange, vk::IndexType)>, ThreedError> {
        let Some(selected) = self.executor.ordinary_buffers.index() else {
            return Ok(None);
        };
        let buffers = &mut *self.resources.buffers;
        let gal = &mut self.resources.renderer_resources.gal;
        if !self.executor.buffer_bindings.index_dirty {
            if !selected.bounds.is_unmapped() {
                buffers
                    .synchronize_selected_buffer_range(
                        gal,
                        &selected.bounds.range,
                        Some(&mut selected.selection),
                    )
                    .map_err(ThreedError::backend)?;
            }
            return Ok(None);
        }
        if selected.bounds.is_unmapped() {
            return Ok(None);
        }
        let range = buffers
            .get_selected_buffer_range(
                gal,
                &selected.bounds.range,
                BufferStage::INDEX_BUFFER,
                false,
                Some(&mut selected.selection),
            )
            .map_err(ThreedError::backend)?;
        Ok(Some((range, selected.index_type)))
    }
    /// Binds dirty vertex buffers, or all of them when `rebind`, together
    /// with the zero buffer for constant attributes; otherwise synchronizes
    /// each mapped buffer. Instance-rate streams start at the element guest
    /// instance `first_instance_id` fetches, so that instance can be the
    /// host draw's first instance at the guest's base instance
    /// `base_instance`. A stream whose first fetched element is past its end
    /// binds the zero buffer instead, so its instances read zeros.
    fn commit_vertex_buffers(
        &mut self,
        first_instance_id: u32,
        base_instance: u32,
        rebind: bool,
    ) -> Result<Option<VertexBindings>, ThreedError> {
        let mut bindings =
            (rebind || self.executor.buffer_bindings.vertex_dirty).then(smallvec::SmallVec::new);
        let zero = bindings
            .is_some()
            .then(|| self.resources.renderer_resources.zero_vertex_buffer())
            .transpose()?;
        let buffers = &mut *self.resources.buffers;
        let gal = &mut self.resources.renderer_resources.gal;
        let device = (first_instance_id != 0).then(|| gal.device().clone());
        for (index, selected) in self
            .executor
            .ordinary_buffers
            .vertices()
            .iter_mut()
            .enumerate()
        {
            let Some(selected) = selected
                .as_mut()
                .filter(|selected| !selected.bounds.is_unmapped())
            else {
                continue;
            };
            let (Some(bindings), Some(zero)) = (&mut bindings, zero) else {
                buffers
                    .synchronize_selected_buffer_range(
                        gal,
                        &selected.bounds.range,
                        Some(&mut selected.selection),
                    )
                    .map_err(ThreedError::backend)?;
                continue;
            };
            let mut range = buffers
                .get_selected_buffer_range(
                    gal,
                    &selected.bounds.range,
                    BufferStage::VERTEX_BUFFER,
                    false,
                    Some(&mut selected.selection),
                )
                .map_err(ThreedError::backend)?;
            let mut stride = selected.stride;
            if let Some(device) = &device
                && selected.divisor != 0
            {
                let element = first_instance_id / device.host_vertex_divisor(selected.divisor);
                let shift = u64::from(element) * u64::from(stride);
                // The host adds the base instance's elements to the shift.
                if shift + u64::from(base_instance) * u64::from(stride) < range.size as u64 {
                    range.offset += shift as i32;
                    range.size -= shift as i32;
                } else {
                    range = BufferRange::new(zero, 0, 16);
                    stride = 0;
                }
            }
            bindings.push(VertexBinding {
                binding: index as u32,
                range,
                stride,
                rate: if selected.divisor == 0 {
                    vk::VertexInputRate::VERTEX
                } else {
                    vk::VertexInputRate::INSTANCE
                },
                divisor: selected.divisor.max(1),
            });
        }
        if let Some((bindings, zero)) = bindings.as_mut().zip(zero) {
            bindings.push(VertexBinding {
                binding: crate::threed_buffers::ZERO_VERTEX_BINDING,
                range: BufferRange::new(zero, 0, 16),
                stride: 0,
                rate: vk::VertexInputRate::VERTEX,
                divisor: 1,
            });
        }
        Ok(bindings)
    }
    /// Builds a draw command using the current index binding.
    fn command(&mut self, state: &ThreedSnapshot, draw: &GuestDraw) -> Result<Draw, ThreedError> {
        Ok(match draw {
            GuestDraw::Direct {
                count,
                instances,
                first,
                vertex_offset,
                first_instance,
                indexed,
                ..
            } => {
                if *indexed && *count != 0 {
                    Draw::Indexed {
                        count: *count,
                        instances: *instances,
                        first_index: *first,
                        vertex_offset: *vertex_offset,
                        first_instance: *first_instance,
                    }
                } else {
                    Draw::Direct {
                        vertices: if *indexed { 0 } else { *count },
                        instances: *instances,
                        first_vertex: if *indexed { 0 } else { *first },
                        first_instance: *first_instance,
                    }
                }
            }
            GuestDraw::Indirect {
                max_count,
                stride,
                indexed,
                ..
            } => {
                let captured = state.indirect.as_ref().ok_or_else(|| {
                    ThreedError::Invalid("indirect draw was not captured before shader preparation")
                })?;
                let commands = captured
                    .commands
                    .bounds
                    .buffer_range(
                        self.resources.buffers,
                        &mut self.resources.renderer_resources.gal,
                        BufferStage::default(),
                        false,
                    )
                    .map_err(ThreedError::backend)?
                    .ok_or_else(|| ThreedError::Invalid("unmapped indirect draw buffer"))?;
                let count = match &captured.count {
                    Some(count) => Some(
                        count
                            .bounds
                            .buffer_range(
                                self.resources.buffers,
                                &mut self.resources.renderer_resources.gal,
                                BufferStage::default(),
                                false,
                            )
                            .map_err(ThreedError::backend)?
                            .ok_or_else(|| ThreedError::Invalid("unmapped indirect count"))?,
                    ),
                    None => None,
                };
                match count {
                    Some(count) => Draw::IndirectCount {
                        commands,
                        count,
                        max_count: *max_count,
                        stride: *stride,
                        indexed: *indexed,
                    },
                    None => Draw::Indirect {
                        commands,
                        count: *max_count,
                        stride: *stride,
                        indexed: *indexed,
                    },
                }
            }
        })
    }
    fn draw(&mut self, state: &ThreedSnapshot, draw: &GuestDraw) -> Result<(), ThreedError> {
        let committed = self.update_draw_state(state)?;
        self.draw_impl(state, draw, committed)
    }
    /// Updates storage-buffer selections from translated metadata, including
    /// metadata retained after host link failure. A rejected translation has none.
    fn commit_shader_storage(
        &mut self,
        state: &ThreedSnapshot,
        prepared: PreparedProgram,
    ) -> Result<PreparedProgram, ThreedError> {
        match prepared {
            PreparedProgram::Ready => self.with_program(|this, program| {
                this.update_shader_storage(state, program.metadata())
            })?,
            PreparedProgram::Failed => {
                let Some(planned) = self
                    .executor
                    .program
                    .as_ref()
                    .and_then(ProgramCompileTicket::planned_program)
                else {
                    return Ok(prepared);
                };
                self.update_shader_storage(state, planned.metadata())?;
            }
        }
        Ok(prepared)
    }
    /// Reselects the shader after a texture-specialization mismatch without
    /// recomputing the storage-buffer selections.
    fn reselect_for_textures(
        &mut self,
        state: &ThreedSnapshot,
    ) -> Result<PreparedProgram, ThreedError> {
        self.executor.discard_selection();
        let selected = self.prepare_shader_only(state)?;
        self.select_fragment_coordinate(state, &selected)?;
        if selected == PreparedProgram::Ready {
            self.set_program()?;
        }
        Ok(selected)
    }
    /// Updates fragment-coordinate support from translated metadata, including
    /// metadata retained after host link failure.
    fn select_fragment_coordinate(
        &mut self,
        state: &ThreedSnapshot,
        program: &PreparedProgram,
    ) -> Result<(), ThreedError> {
        let reads = |metadata: Option<&jinnxd_shader::spirv::ShaderMetadata>| {
            metadata.is_some_and(|metadata| metadata.uses_frag_coord)
        };
        let reads = match program {
            PreparedProgram::Ready => reads(
                self.executor
                    .current_program()?
                    .guest_metadata(Stage::Fragment),
            ),
            PreparedProgram::Failed => self
                .executor
                .program
                .as_ref()
                .and_then(ProgramCompileTicket::prepared_metadata)
                .is_some_and(|info| reads(info.stage_metadata(Stage::Fragment))),
        };
        self.executor.render_state.select_fragment_coordinate(
            reads,
            state,
            &mut self.resources.renderer_resources.support_buffer,
        )
    }
    fn texture_commit_inputs(
        &self,
        state: &ThreedSnapshot,
    ) -> Result<TextureCommitInputs<'a>, ThreedError> {
        Ok(TextureCommitInputs {
            maps: self.resources.maps,
            config: pools(state.registers)?,
            render_target_size: self.executor.bound_targets[0]
                .or(self.executor.bound_targets[8])
                .and_then(|texture| self.resources.textures.get(texture))
                .map(|texture| {
                    let info = texture.info();
                    [
                        info.width as u32 / info.samples_in_x,
                        info.height as u32 / info.samples_in_y,
                    ]
                }),
        })
    }
    /// Commits graphics and graphics-as-compute textures, checking each against
    /// the program's specialization. A mismatch does not stop the commit.
    /// Returns whether every binding matches, including children of zero-count draws.
    fn commit_shader_textures(
        &mut self,
        state: &ThreedSnapshot,
        program: &Arc<jinnxd_vulkan::compute::LinkedProgram>,
    ) -> Result<bool, ThreedError> {
        let inputs = self.texture_commit_inputs(state)?;
        let matches = commit_graphics_texture_bindings(
            self.executor,
            &mut self.resources,
            state,
            &inputs,
            program,
        )?;
        self.commit_render_scale(program.metadata());
        Ok(matches)
    }
    /// Vertex texture scales follow fragment scales in the support buffer, so
    /// a changed fragment count moves the vertex entries.
    fn commit_render_scale(&mut self, program: &ProgramMetadata) {
        let (vertex, vertex_stage) = buffer_program(program, Stage::Vertex);
        let Some(metadata) = vertex.guest_metadata(vertex_stage) else {
            return;
        };
        let total = metadata.textures.len() + metadata.images.len();
        let fragment = crate::guest_resources::texture_scale_count(program, Stage::Fragment);
        let vertex_requires_scale = vertex.requires_render_scale(vertex_stage);
        if total != 0 && fragment != self.executor.last_fragment_scales && vertex_requires_scale {
            self.executor.last_fragment_scales = fragment;
            self.resources
                .renderer_resources
                .support_buffer
                .update_render_scale_fragment_count(total + fragment, fragment);
        }
    }
    /// Evaluates conditional rendering, prepares the program and commits
    /// render targets and graphics bindings before the draw.
    fn update_draw_state(&mut self, state: &ThreedSnapshot) -> Result<CommittedDraw, ThreedError> {
        let enabled = match state.render_enabled {
            Some(enabled) => enabled,
            None => self.effects.conditional(
                state.registers.address(0x1550)?,
                crate::threed_registers::effective_render_condition(state.registers)?,
                &mut self.resources,
            )?,
        };
        self.executor.last_draw_enabled = enabled;
        if !enabled {
            self.clear_preparation();
            return Ok(CommittedDraw::Disabled);
        }
        // Publish pending syncs before shader and binding updates.
        self.effects.create_pending_syncs(&mut self.resources)?;
        let prepared = self.prepare_draw_program(state)?;
        match self.commit_bindings(state, prepared)? {
            CommittedBindings::Ready => {}
            CommittedBindings::Failed(commit) => return self.skip_failed_draw(state, commit),
        };
        let committed =
            self.with_program(|this, program| this.commit_graphics_bindings(state, Some(program)))?;
        self.clear_preparation();
        Ok(committed)
    }
    /// Commits storage selections, targets and textures, reselecting the shader
    /// on specialization mismatch and repeating target updates on scale mismatch.
    fn commit_bindings(
        &mut self,
        state: &ThreedSnapshot,
        prepared: PreparedProgram,
    ) -> Result<CommittedBindings, ThreedError> {
        if self.commit_shader_storage(state, prepared)? == PreparedProgram::Failed {
            return Ok(CommittedBindings::Failed(TextureCommit::Pending));
        }
        let unaligned = self.resources.channel.has_unaligned_storage_buffers();
        let mut unaligned_changed = unaligned != self.executor.unaligned;
        self.executor.unaligned = unaligned;
        let layered = writes_layer(self.executor.current_program()?.metadata());
        self.update_render_target_state(state, crate::threed_targets::TargetPolicy::draw(layered))?;
        loop {
            self.resources.channel.tick_texture_bindings();
            let specialized =
                self.with_program(|this, program| this.commit_shader_textures(state, program))?;
            let scale_mismatch = self.executor.update_render_targets(&mut self.resources)?;
            self.publish_targets()?;
            if !specialized || unaligned_changed {
                if self.reselect_for_textures(state)? == PreparedProgram::Failed {
                    return Ok(CommittedBindings::Failed(TextureCommit::Done));
                }
                unaligned_changed = false;
            }
            if !scale_mismatch {
                return Ok(CommittedBindings::Ready);
            }
            let layered = writes_layer(self.executor.current_program()?.metadata());
            self.executor.target_selection.force_update();
            self.update_render_target_state(
                state,
                crate::threed_targets::TargetPolicy::draw(layered),
            )?;
        }
    }
    /// Publishes rebuilt render-target attachments.
    fn publish_targets(&mut self) -> Result<(), ThreedError> {
        if let Some(targets) = self.executor.target_selection.publication() {
            self.resources
                .submit(|renderer| targets.publish(renderer))?;
        }
        self.executor.target_selection.publish_pending = false;
        Ok(())
    }
    /// Commits index, vertex, feedback, shader and support buffers, then begins
    /// native transform feedback if enabled. Shader buffers and emulated feedback
    /// require a linked program with binding metadata.
    fn commit_graphics_bindings(
        &mut self,
        state: &ThreedSnapshot,
        program: Option<&Arc<jinnxd_vulkan::compute::LinkedProgram>>,
    ) -> Result<CommittedDraw, ThreedError> {
        self.executor
            .buffer_bindings
            .update_rebind(self.resources.buffers.buffers_modified());
        let index_buffer = if state.buffer_draw.indexed {
            self.commit_index_buffer()?
        } else {
            None
        };
        let vertex_buffers = self.commit_vertex_buffers(0, 0, false)?;
        if index_buffer.is_some() || vertex_buffers.is_some() {
            self.resources.submit(|renderer| {
                let pipeline = renderer.pipeline();
                if let Some((range, kind)) = index_buffer {
                    pipeline.set_index_buffer(range, kind)?;
                }
                if let Some(vertex_buffers) = vertex_buffers {
                    pipeline.set_vertex_buffers(&vertex_buffers)?;
                }
                Ok(())
            })?;
        }
        if let Some(program) = program
            && !self.native_transform_feedback()
        {
            let outputs = program.metadata().has_transform_feedback_outputs();
            if outputs != self.executor.buffer_bindings.feedback_outputs {
                self.executor.buffer_bindings.feedback_dirty = true;
                self.executor.buffer_bindings.storage_dirty = true;
                self.executor.buffer_bindings.feedback_outputs = outputs;
            }
        }
        let NativeFeedbackSelection {
            enabled: feedback_enabled,
            ranges: feedback_ranges,
        } = self.select_native_feedback(state, program.is_some())?;
        if let Some(ranges) = feedback_ranges {
            self.resources
                .submit(|renderer| renderer.pipeline().set_transform_feedback_buffers(ranges))?;
        }
        let Some(program) = program else {
            self.executor
                .pending_texels
                .resolve_renderer(&mut self.resources)?;
            self.commit_support_buffer()?;
            self.begin_transform_feedback(state, feedback_enabled)?;
            self.commit_buffer_bindings(state, false);
            return Ok(CommittedDraw::Failed);
        };
        let vtg = program.vertex_as_compute().is_some();
        let feedback_mode = self.executor.buffer_bindings.feedback_mode();
        self.set_feedback_offsets(feedback_mode);
        self.resources.commit_feedback_bindings(
            program.metadata(),
            &self.executor.feedback.as_ref().unwrap().buffers,
            feedback_mode,
            &mut self.executor.buffer_bindings.emulated_feedback,
        )?;
        if feedback_mode == BufferBindingMode::Bind {
            let ranges = &mut self.executor.buffer_ranges;
            ranges.extend(
                self.executor
                    .buffer_bindings
                    .emulated_feedback
                    .iter()
                    .cloned(),
            );
            if !ranges.is_empty() {
                self.resources
                    .renderer_resources
                    .gal
                    .pipeline()
                    .update_bindings(ranges)?;
            }
        }
        self.commit_shader_buffers(state, program)?;
        self.executor
            .pending_texels
            .resolve_renderer(&mut self.resources)?;
        if program.metadata().global_addresses()
            != jinnxd_shader::device_address::GlobalAddressUse::None
        {
            self.resources
                .prepare_address_accesses(jinnxd_vulkan::gal::BindPoint::Graphics)?;
        }
        self.commit_support_buffer()?;
        self.begin_transform_feedback(state, feedback_enabled)?;
        self.commit_buffer_bindings(state, true);
        Ok(if vtg {
            CommittedDraw::Vtg
        } else {
            CommittedDraw::Graphics
        })
    }
    /// Binds dirty storage and uniform groups, synchronizing clean groups.
    /// Graphics-as-compute stages retain their assignments for dispatch.
    fn commit_shader_buffers(
        &mut self,
        state: &ThreedSnapshot,
        program: &Arc<jinnxd_vulkan::compute::LinkedProgram>,
    ) -> Result<(), ThreedError> {
        let groups = [
            self.executor.buffer_bindings.storage_dirty,
            self.executor.buffer_bindings.uniform_dirty,
        ];
        let buffers = &*self.resources.buffers;
        let renderer = &mut *self.resources.renderer_resources;
        // Root tables are Ampere 3D state; Maxwell programs read no such bank.
        let mut root_tables = if state.architecture == crate::GpuArchitecture::Ampere {
            Some(crate::root_table_buffer::DrawRootTables::new(
                &mut renderer.root_tables,
                state.root_tables,
            ))
        } else {
            None
        };
        let gal = &mut renderer.gal;
        for (group, bind) in groups.into_iter().enumerate() {
            let ranges = &mut self.executor.buffer_ranges;
            for (index, stage) in slot_stages(program.metadata()).into_iter().enumerate() {
                let (buffer_program, buffer_stage) = buffer_program(program.metadata(), stage);
                if buffer_program.guest_metadata(buffer_stage).is_none() {
                    continue;
                }
                let target = bind.then_some(&mut *ranges);
                if group == 0 {
                    let storage = &self.executor.buffer_bindings.storage[index];
                    crate::shader_buffers::commit_storage_buffers(
                        buffers,
                        gal,
                        buffer_program,
                        buffer_stage,
                        storage,
                        target,
                    )
                } else {
                    crate::shader_buffers::commit_uniform_buffers(
                        buffers,
                        gal,
                        buffer_program,
                        buffer_stage,
                        &state.captured_uniforms[index],
                        root_tables.as_mut(),
                        target,
                    )
                }
                .map_err(ThreedError::backend)?;
            }
            if !ranges.is_empty() {
                gal.pipeline().update_bindings(ranges)?;
            }
        }
        Ok(())
    }
    /// Commits support data; the buffer retains its binding across writes.
    fn commit_support_buffer(&mut self) -> Result<(), ThreedError> {
        let renderer = &mut *self.resources.renderer_resources;
        renderer.support_buffer.commit(&renderer.gal)
    }
    /// Starts newly enabled native transform feedback after bindings are committed.
    fn begin_transform_feedback(
        &mut self,
        state: &ThreedSnapshot,
        enabled: bool,
    ) -> Result<(), ThreedError> {
        if enabled && !self.resources.renderer_resources.feedback_enabled {
            let topology = state.topology;
            self.resources
                .submit(|renderer| renderer.pipeline().begin_transform_feedback(topology))?;
            self.resources.renderer_resources.feedback_enabled = true;
        }
        Ok(())
    }
    /// Binds inline indices and updates emulated feedback vertex count, then
    /// submits the graphics or graphics-as-compute draw if a program linked.
    fn draw_impl(
        &mut self,
        state: &ThreedSnapshot,
        draw: &GuestDraw,
        committed: CommittedDraw,
    ) -> Result<(), ThreedError> {
        if let CommittedDraw::Disabled = committed {
            return Ok(());
        }
        if let GuestDraw::Direct {
            count,
            instances,
            first_instance_id,
            inline_index_count,
            ..
        } = draw
        {
            if *inline_index_count != 0 {
                self.bind_inline_indices(*inline_index_count)?;
            }
            // A continuation places its records after the run's earlier
            // instances, which takes the vertex count even for one instance.
            if *instances > 1 || *first_instance_id != 0 {
                self.set_instanced_draw_vertex_count(*count)?;
            }
        }
        match committed {
            CommittedDraw::Disabled | CommittedDraw::Failed => {}
            CommittedDraw::Graphics if crate::threed_state::mesh_state(state)?.is_some() => {
                self.draw_mesh(draw)?;
            }
            CommittedDraw::Graphics => {
                if !matches!(draw, GuestDraw::Direct { count: 0, .. }) {
                    self.draw_instances(state, draw)?;
                }
            }
            CommittedDraw::Vtg => self.with_program(|this, program| {
                let first_id = match *draw {
                    GuestDraw::Direct {
                        first_instance_id, ..
                    } => first_instance_id,
                    GuestDraw::Indirect { .. } => 0,
                };
                let support = &mut this.resources.renderer_resources.support_buffer;
                support.set_first_instance_id(first_id);
                support.commit(&this.resources.renderer_resources.gal)?;
                this.draw_as_compute(state, draw, program)?;
                // The geometry pass changes topology; republish it before the next draw.
                if program.geometry_as_compute().is_some() {
                    this.executor.render_state.force_topology();
                }
                Ok(())
            })?,
        }
        if !matches!(committed, CommittedDraw::Failed) {
            let accesses = self
                .executor
                .current_program()?
                .metadata()
                .global_addresses();
            if accesses != jinnxd_shader::device_address::GlobalAddressUse::None {
                self.resources.record_address_accesses(accesses)?;
            }
        }
        Ok(())
    }
    /// Draws `draw`. A draw that continues a split run of instances keeps
    /// the guest's base instance as its first host instance and draws in
    /// pieces: each binds the instance-rate streams from the element its
    /// first guest instance fetches and publishes that instance's ID, so
    /// every instance reads what it reads in the unsplit draw.
    fn draw_instances(
        &mut self,
        state: &ThreedSnapshot,
        draw: &GuestDraw,
    ) -> Result<(), ThreedError> {
        let mut command = self.command(state, draw)?;
        let pieces = match *draw {
            GuestDraw::Direct {
                first_instance_id,
                instances,
                ..
            } if first_instance_id != 0 => {
                let device = self.resources.renderer_resources.gal.device().clone();
                let divisors: smallvec::SmallVec<[u32; 16]> = self
                    .executor
                    .ordinary_buffers
                    .vertices()
                    .iter()
                    .flatten()
                    .filter(|selected| selected.divisor != 0)
                    .map(|selected| device.host_vertex_divisor(selected.divisor))
                    .collect();
                instance_pieces(first_instance_id, instances, &divisors)
            }
            GuestDraw::Direct { instances, .. } => smallvec::smallvec![(0, instances)],
            // Indirect draws are not split.
            GuestDraw::Indirect { .. } => smallvec::smallvec![(0, 0)],
        };
        let base_instance = match command {
            Draw::Direct { first_instance, .. } | Draw::Indexed { first_instance, .. } => {
                first_instance
            }
            _ => 0,
        };
        for (start, count) in pieces {
            let support = &mut self.resources.renderer_resources.support_buffer;
            support.set_first_instance_id(start);
            support.commit(&self.resources.renderer_resources.gal)?;
            if start != 0
                && let Some(bindings) = self.commit_vertex_buffers(start, base_instance, true)?
            {
                self.resources
                    .submit(|renderer| renderer.pipeline().set_vertex_buffers(&bindings))?;
                // The next draw binds the streams from their start again.
                self.executor.buffer_bindings.vertex_dirty = true;
            }
            if let Draw::Direct { instances, .. } | Draw::Indexed { instances, .. } = &mut command {
                *instances = count;
            }
            self.resources
                .submit(|renderer| renderer.pipeline().draw(command))?;
        }
        Ok(())
    }
    /// A draw with mesh control launches as many task workgroups, or mesh
    /// workgroups without a task program, as it has vertices. Indirect mesh
    /// draws are skipped: their parameters are laid out for vertex draws.
    fn draw_mesh(&mut self, draw: &GuestDraw) -> Result<(), ThreedError> {
        match *draw {
            GuestDraw::Direct { count, .. } => {
                let command = Draw::MeshTasks { groups: count };
                self.resources
                    .submit(|renderer| renderer.pipeline().draw(command))?;
            }
            GuestDraw::Indirect { .. } => {
                if !std::mem::replace(&mut self.executor.skipped_indirect_mesh, true) {
                    log::warn!(target: "Gpu", "Indirect mesh draws are skipped");
                }
            }
        }
        Ok(())
    }
    /// Binds inline indices immediately and dirties the guest index binding
    /// for the next indexed commit.
    fn bind_inline_indices(&mut self, count: u32) -> Result<(), ThreedError> {
        let gal = &mut self.resources.renderer_resources.gal;
        let range = self
            .executor
            .inline_indices
            .finish(gal, count)
            .map_err(ThreedError::backend)?;
        gal.pipeline()
            .set_index_buffer(range, vk::IndexType::UINT32)?;
        self.executor.buffer_bindings.index_dirty = true;
        Ok(())
    }
    /// Runs graphics stages as compute and draws their generated output, retaining
    /// guest bindings in their stage namespaces.
    fn draw_as_compute(
        &mut self,
        state: &ThreedSnapshot,
        draw: &GuestDraw,
        program: &Arc<jinnxd_vulkan::compute::LinkedProgram>,
    ) -> Result<(), ThreedError> {
        let buffer_maps = self.resources.maps;
        let crate::threed_compute_draw::GraphicsComputeDraw {
            output,
            command,
            topology,
            skip_fragment,
            geometry_index,
        } = crate::threed_compute_draw::prepare(
            crate::threed_compute_draw::GraphicsComputeContext {
                resources: self.resources.reborrow(),
                buffer_maps,
                state,
                vtg: &mut self.executor.vtg,
            },
            program,
            draw,
        )?;
        // The fragment draw uses indices generated by the geometry stage.
        let geometry_binding = (!skip_fragment)
            .then_some(geometry_index.as_ref())
            .flatten();
        let force_index = geometry_binding.is_some();
        self.resources.submit(|renderer| {
            let pipeline = renderer.pipeline();
            if !skip_fragment {
                pipeline.compute_barrier()?;
                pipeline.set_program(program.program())?;
                if let Some(range) = geometry_binding {
                    range.bind_index(renderer)?;
                }
                crate::threed_compute_draw::set_generated(
                    renderer,
                    program.metadata(),
                    jinnxd_shader::GeneratedResourceRole::VertexOutput,
                    output.binding(false),
                )?;
                if let Some(topology) = topology {
                    pipeline.set_primitive_restart(true)?;
                    pipeline.set_primitive_topology(topology)?;
                }
                pipeline.draw(command)?;
            }
            Ok(())
        })?;
        self.executor.vtg.free_buffers();
        if !skip_fragment && topology.is_some() {
            self.executor.render_state.force_primitive_restart();
        }
        if force_index {
            self.executor.ordinary_buffers.force_index_update();
        }
        Ok(())
    }
    /// Commits targets and fixed-function bindings after program failure.
    /// Shader buffers, textures, images and graphics-as-compute require a linked program.
    fn skip_failed_draw(
        &mut self,
        state: &ThreedSnapshot,
        commit: TextureCommit,
    ) -> Result<CommittedDraw, ThreedError> {
        // Translation metadata, when the failure came later, still says
        // whether a vertex processing stage writes the target layer.
        let metadata = self
            .executor
            .program
            .as_ref()
            .and_then(|ticket| ticket.prepared_metadata());
        let layered = metadata.as_ref().is_some_and(|info| {
            info.stages().iter().any(|(stage, metadata)| {
                matches!(
                    stage,
                    Stage::Vertex | Stage::TessellationEvaluation | Stage::Geometry
                ) && metadata.uses_rt_layer
            })
        });
        self.update_render_target_state(state, crate::threed_targets::TargetPolicy::draw(layered))?;
        self.executor.update_render_targets(&mut self.resources)?;
        self.publish_targets()?;
        // Age pool caches once if translated metadata exists and no texture
        // commit has aged them.
        if commit == TextureCommit::Pending && metadata.is_some() {
            self.resources.channel.tick_texture_bindings();
        }
        let committed = self.commit_graphics_bindings(state, None)?;
        self.clear_preparation();
        Ok(committed)
    }
    fn clear(
        &mut self,
        state: &ThreedSnapshot,
        argument: u32,
        layers: u32,
    ) -> Result<(), ThreedError> {
        let enabled = self.effects.conditional(
            state.registers.address(0x1550)?,
            crate::threed_registers::effective_render_condition(state.registers)?,
            &mut self.resources,
        )?;
        if !enabled {
            return Ok(());
        }
        let region = crate::threed_images::ClearRegion::read(state.registers)?;
        if region.is_empty() {
            return Ok(());
        }
        // The clear's targets are selected and their attachments updated.
        let info = crate::threed_images::clear_info(state, &region, argument, layers)?;
        self.update_render_target_state(state, crate::threed_targets::TargetPolicy::clear(info))?;
        // The render scale follows the render-target update.
        let scissor = region.scissor(self.executor.render_target_scale);
        // Scissor and rasterizer discard also affect clears.
        let inputs = self.render_inputs(state, false);
        let pipeline = self.resources.renderer_resources.gal.pipeline();
        let support = &mut self.resources.renderer_resources.support_buffer;
        let groups = clear_state(scissor.is_some());
        let render_state = &mut self.executor.render_state;
        render_state.update(state, inputs, groups, pipeline, support)?;
        self.executor.update_render_targets(&mut self.resources)?;
        let targets = Self::image_targets(
            &mut self.executor.target_selection,
            self.executor.render_target_scale,
        );
        let images = &mut self.executor.images;
        images.clear(
            state,
            argument,
            layers,
            targets,
            scissor,
            &mut self.resources,
        )?;
        if scissor.is_some() {
            let pipeline = self.resources.renderer_resources.gal.pipeline();
            let support = &mut self.resources.renderer_resources.support_buffer;
            let render_state = &self.executor.render_state;
            render_state.update_scissors(state, inputs, pipeline, support)?;
        }
        let layered = self
            .executor
            .last_program
            .as_ref()
            .is_some_and(|program| writes_layer(program.metadata()));
        self.update_render_target_state(state, crate::threed_targets::TargetPolicy::draw(layered))?;
        Ok(())
    }
    fn draw_texture(&mut self, state: &ThreedSnapshot) -> Result<(), ThreedError> {
        self.effects.create_pending_syncs(&mut self.resources)?;
        let layered = self
            .executor
            .last_program
            .as_ref()
            .is_some_and(|program| writes_layer(program.metadata()));
        // Texture draws update ordinary state with non-indexed draw inputs.
        let draw = BufferDrawState {
            indexed: false,
            ..state.buffer_draw
        };
        self.update_state(state, draw)?;
        self.update_render_target_state(state, crate::threed_targets::TargetPolicy::draw(layered))?;
        self.executor.update_render_targets(&mut self.resources)?;
        let targets = Self::image_targets(
            &mut self.executor.target_selection,
            self.executor.render_target_scale,
        );
        self.executor
            .images
            .draw_texture(state, targets, &mut self.resources)?;
        // Invalidate graphics selection and bindings after the texture draw.
        self.executor.force_shader_update();
        self.executor.rebind_textures();
        Ok(())
    }
    /// Whether the selected program emulates transform feedback with storage buffers.
    fn emulates_feedback(&self) -> bool {
        self.executor.buffer_bindings.feedback_outputs
            && !self
                .resources
                .renderer_resources
                .gal
                .device()
                .capabilities()
                .transform_feedback
    }
    /// Publishes mapped feedback buffers' misaligned starts in the support buffer.
    fn set_feedback_offsets(&mut self, mode: BufferBindingMode) {
        if mode != BufferBindingMode::Bind || !self.emulates_feedback() {
            return;
        }
        let support = &mut self.resources.renderer_resources.support_buffer;
        let selection = self.executor.feedback.as_ref().unwrap();
        for (index, buffer) in selection.buffers.iter().enumerate() {
            if buffer.is_some() {
                support.set_tfe_offset(index, selection.offsets[index]);
            }
        }
    }
    /// Publishes the instanced vertex count for emulated transform feedback.
    fn set_instanced_draw_vertex_count(&mut self, count: u32) -> Result<(), ThreedError> {
        if self.emulates_feedback() {
            let support = &mut self.resources.renderer_resources.support_buffer;
            support.set_tfe_vertex_count(count);
            support.commit(&self.resources.renderer_resources.gal)?;
        }
        Ok(())
    }
    fn select_native_feedback(
        &mut self,
        state: &ThreedSnapshot,
        linked: bool,
    ) -> Result<NativeFeedbackSelection, ThreedError> {
        let supported = self.native_transform_feedback();
        let enabled = self.transform_feedback_enabled(state)?;
        let ranges = if supported {
            self.native_feedback_ranges(state)?
        } else {
            // Linked-program feedback bindings synchronize clean buffers. Without
            // a linked program, synchronize them here; dirty buffers wait for a
            // linked draw.
            if !linked && !self.executor.buffer_bindings.feedback_dirty {
                self.native_feedback_ranges(state)?;
            }
            None
        };
        Ok(NativeFeedbackSelection { enabled, ranges })
    }
    /// Selects native feedback ranges when dirty, or synchronizes clean
    /// buffers. While native transform feedback is enabled, clean buffers
    /// also record the draw's GPU write, so a CPU access after the draw's
    /// sync waits for the draw and flushes its data.
    fn native_feedback_ranges(
        &mut self,
        state: &ThreedSnapshot,
    ) -> Result<Option<[Option<BufferRange>; 4]>, ThreedError> {
        let bind = self.executor.buffer_bindings.feedback_dirty;
        let written = self.transform_feedback_enabled(state)?;
        let mut ranges = bind.then(|| std::array::from_fn(|_| None));
        let selection = self.executor.feedback.as_ref().unwrap();
        for (index, selected) in selection.buffers.iter().enumerate() {
            let Some(selected) = selected.as_ref().filter(|selected| !selected.is_unmapped())
            else {
                continue;
            };
            match &mut ranges {
                Some(ranges) => {
                    ranges[index] = selected
                        .buffer_range(
                            self.resources.buffers,
                            &mut self.resources.renderer_resources.gal,
                            BufferStage::default(),
                            true,
                        )
                        .map_err(ThreedError::backend)?;
                }
                None if written => {
                    selected
                        .buffer_range(
                            self.resources.buffers,
                            &mut self.resources.renderer_resources.gal,
                            BufferStage::default(),
                            true,
                        )
                        .map_err(ThreedError::backend)?;
                }
                None => self
                    .resources
                    .buffers
                    .synchronize_buffer_range(
                        &mut self.resources.renderer_resources.gal,
                        &selected.range,
                    )
                    .map_err(ThreedError::backend)?,
            }
        }
        Ok(ranges)
    }
    /// Marks committed binding groups clean. Without a linked program, shader
    /// buffers stay dirty for the next linked program.
    fn commit_buffer_bindings(&mut self, state: &ThreedSnapshot, linked: bool) {
        let buffers_modified = self.resources.buffers.buffers_modified();
        let indexed = state.buffer_draw.indexed;
        match linked {
            true => {
                self.executor
                    .buffer_bindings
                    .commit(indexed, buffers_modified);
            }
            false => {
                let feedback = if self.native_transform_feedback() {
                    FeedbackCommit::Bound
                } else {
                    FeedbackCommit::Deferred
                };
                self.executor.buffer_bindings.commit_fixed_function(
                    indexed,
                    buffers_modified,
                    feedback,
                );
            }
        }
    }
    /// Whether the host binds transform feedback buffers natively; otherwise
    /// vertex stages write them as storage buffers.
    fn native_transform_feedback(&self) -> bool {
        self.resources
            .renderer_resources
            .gal
            .device()
            .capabilities()
            .transform_feedback
    }
    fn materialize_source_bindings(&mut self, state: &ThreedSnapshot) -> Result<(), ThreedError> {
        let cache = &mut *self.resources.buffers;
        let gal = &mut self.resources.renderer_resources.gal;
        // A changed uniform-binding stamp dirties the uniform group.
        let uniforms = Some(state.shader_stamp.uniform_bindings);
        if self.executor.buffer_bindings.uniform_stamp != uniforms {
            self.executor.buffer_bindings.uniform_stamp = uniforms;
            self.executor.buffer_bindings.uniform_dirty = true;
        }
        if let Some(selection) = self
            .executor
            .feedback
            .as_mut()
            .filter(|selection| !selection.created)
        {
            let maps = self.resources.maps;
            let native = cache.renderer().device().capabilities().transform_feedback;
            for (slot, bounds) in selection.buffers.iter_mut().enumerate() {
                if bounds.is_none() {
                    continue;
                }
                let offset = 0x380 + slot as u32 * 32;
                let (address, size) = (
                    state.registers.address(offset + 4)?,
                    u64::from(state.registers.read(offset + 12)?),
                );
                // Transform feedback writes the buffer.
                maps.back_for_write(address, size);
                let range = cache
                    .translate_and_create_multi_buffers(
                        gal,
                        maps,
                        address,
                        size,
                        BufferStage::default(),
                    )
                    .map_err(ThreedError::backend)?;
                let (selected, word_offset) =
                    preparation::align_feedback_bounds(cache, range, native)
                        .map_err(ThreedError::backend)?;
                *bounds = Some(selected);
                selection.offsets[slot] = word_offset;
            }
            selection.created = true;
            self.executor.buffer_bindings.feedback_dirty = true;
        }
        Ok(())
    }
    /// Creates each stage's storage-buffer selections and records alignment.
    fn update_shader_storage(
        &mut self,
        state: &ThreedSnapshot,
        program: &ProgramMetadata,
    ) -> Result<(), ThreedError> {
        let maps = self.resources.maps;
        for (index, stage) in slot_stages(program).into_iter().enumerate() {
            let (buffer_program, buffer_stage) = buffer_program(program, stage);
            if buffer_program.guest_metadata(buffer_stage).is_none() {
                continue;
            }
            self.executor.buffer_bindings.storage_dirty |=
                crate::shader_buffers::create_shader_storage(
                    &mut self.resources,
                    maps,
                    buffer_program.guest_metadata(buffer_stage).unwrap(),
                    stage,
                    &state.captured_uniforms[index],
                    &mut self.executor.buffer_bindings.storage[index],
                )
                .map_err(ThreedError::backend)?;
        }
        Ok(())
    }
    fn method(
        &mut self,
        state: &ThreedSnapshot,
        offset: u32,
        value: u32,
    ) -> Result<(), ThreedError> {
        match offset {
            0x2c8 => {
                self.executor
                    .refresh_modified_textures(&mut self.resources)?;
                self.effects
                    .method(offset, value, state.registers, &mut self.resources)?;
            }
            // The Switch 2 class also sends INVALIDATE_SAMPLER_CACHE and
            // INVALIDATE_TEXTURE_HEADER_CACHE (0x1330, 0x1334) here.
            0x1424 | 0x1428 | 0x1330 | 0x1334 => self.resources.channel.advance_sequence(),
            0xde0 | 0xf7c => {
                self.resources
                    .submit(|renderer| renderer.pipeline().texture_barrier())?;
            }
            // SET_STREAM_OUT_BUFFER_LOAD_WRITE_POINTER: the buffer's next
            // capture writes from the loaded byte position, and a byte count
            // report reads it until then. Emulated feedback places each
            // draw's records from the buffer start.
            0x390 | 0x3b0 | 0x3d0 | 0x3f0 => {
                if self.native_transform_feedback() {
                    let buffer = ((offset - 0x390) / 32) as u8;
                    self.resources.submit(|renderer| {
                        renderer.pipeline().load_transform_feedback(buffer, value)
                    })?;
                }
            }
            0x1530 => {
                if let Some(kind) = reset_counter(value) {
                    self.resources
                        .renderer_resources
                        .gal
                        .reset_counter(kind)
                        .map_err(ThreedError::backend)?;
                }
                self.effects
                    .method(offset, value, state.registers, &mut self.resources)?;
            }
            0x1b0c | 0x168 => {
                // Only the Switch 2 class runs 0x168.
                let ampere = self.effects.architecture() == crate::GpuArchitecture::Ampere;
                let (semaphore, address) = if offset == 0x168 {
                    (
                        ReportSemaphore::decode_execute(value, SemaphoreClass::Threed),
                        u64::from(state.registers.read(0x164)? & 0xff) << 32
                            | u64::from(state.registers.read(0x160)?),
                    )
                } else {
                    (
                        ReportSemaphore::decode(value),
                        state.registers.address(0x1b00)?,
                    )
                };
                match (semaphore.operation, semaphore.source()) {
                    (Operation::ReportOnly, Source::Counter(kind))
                        if !ampere || semaphore.unsupported().is_none() =>
                    {
                        self.counter_report(kind, address, semaphore.structure)?;
                    }
                    _ => {
                        self.effects
                            .method(offset, value, state.registers, &mut self.resources)?
                    }
                }
            }
            _ => self
                .effects
                .method(offset, value, state.registers, &mut self.resources)?,
        }
        Ok(())
    }
}
impl<E: ThreedEffects> NativeThreed<'_, E> {
    /// Registers a report of the host counter `kind` at `address`. Samples
    /// passed is counted at the scaled render resolution and divided back to
    /// guest pixels.
    fn counter_report(
        &mut self,
        kind: CounterKind,
        address: u64,
        structure: Structure,
    ) -> Result<(), ThreedError> {
        let timestamp = self.effects.timestamp();
        let divisor = if kind == CounterKind::SamplesPassed {
            self.executor.render_target_scale * self.executor.render_target_scale
        } else {
            1.0
        };
        let report = self
            .resources
            .renderer_resources
            .gal
            .register_counter_report(kind, || {
                self.effects
                    .counter_report(kind, address, structure, timestamp, divisor)
            })?;
        report.submit().map_err(ThreedError::backend)
    }
    /// Writes changed uniform words to memory and marks their GPU buffer range dirty.
    fn uniform_update(
        &mut self,
        address: u64,
        gpu_address: u64,
        words: &[u32],
    ) -> Result<(), ThreedError> {
        let data: &[u8] = bytemuck::cast_slice(words);
        let view = self.resources.channel.memory.device_view();
        if view
            .write_with_redundancy_check(address, data)
            .map_err(ThreedError::backend)?
        {
            self.resources
                .programs
                .code_watches
                .written(address, data.len() as u64);
            self.resources
                .buffers
                .address_written(address, data.len() as u64);
            let maps = self.resources.maps;
            self.resources
                .buffers
                .force_dirty(
                    &mut self.resources.renderer_resources.gal,
                    maps,
                    gpu_address,
                    data.len() as u64,
                )
                .map_err(ThreedError::backend)?;
        }
        Ok(())
    }
}
impl<E: ThreedEffects> ThreedBackend for NativeThreed<'_, E> {
    fn push_inline_indices(&mut self, words: &[u32]) -> Result<(), ThreedError> {
        self.executor
            .inline_indices
            .push(&self.resources.renderer_resources.gal, words)
            .map_err(ThreedError::backend)
    }

    fn end_conditional(&mut self) {
        self.effects.end_conditional(&mut self.resources);
    }
    fn translate_uniform_update(&mut self, address: u64) -> Result<u64, ThreedError> {
        self.resources
            .maps
            .translate(address)
            .map_err(ThreedError::gpu_access("uniform update translation"))
    }
    fn execute(&mut self, operation: &ThreedOperation) -> Result<(), ThreedError> {
        match operation {
            ThreedOperation::Draw { state, draw } => self.draw(state, draw)?,
            ThreedOperation::UpdateState { state, draw: _ } => {
                let committed = self.update_draw_state(state)?;
                self.executor.committed_draw = Some(committed);
            }
            ThreedOperation::DrawImpl { state, draw } => {
                let committed = self
                    .executor
                    .committed_draw
                    .take()
                    .ok_or_else(|| ThreedError::Invalid("draw without its state update"))?;
                self.draw_impl(state, draw, committed)?;
            }
            ThreedOperation::Clear {
                state,
                argument,
                layers,
            } => self.clear(state, *argument, *layers)?,
            ThreedOperation::UniformUpdate {
                address,
                gpu_address,
                words,
            } => self.uniform_update(*address, *gpu_address, words)?,
            ThreedOperation::Method {
                state,
                offset,
                value,
            } => self.method(state, *offset, *value)?,
            ThreedOperation::DrawTexture { state } => self.draw_texture(state)?,
        }
        if matches!(
            operation,
            ThreedOperation::Draw { .. } | ThreedOperation::Clear { .. }
        ) {
            self.effects.end_conditional(&mut self.resources);
        }
        Ok(())
    }
    fn render_enable(
        &mut self,
        state: &ThreedSnapshot,
        pending: bool,
    ) -> Result<bool, ThreedError> {
        let enabled = self.effects.conditional(
            state.registers.address(0x1550)?,
            crate::threed_registers::effective_render_condition(state.registers)?,
            &mut self.resources,
        )?;
        self.executor.last_draw_enabled = enabled;
        if !enabled && !pending {
            self.clear_preparation();
        }
        if !enabled || pending {
            self.effects.end_conditional(&mut self.resources);
        }
        Ok(enabled)
    }
    fn capture_indirect(
        &mut self,
        draw: &GuestDraw,
    ) -> Result<Option<CapturedIndirect>, ThreedError> {
        let GuestDraw::Indirect {
            address,
            size,
            count_address,
            ..
        } = draw
        else {
            return Ok(None);
        };
        let maps = self.resources.maps;
        let mut capture = |address, size| -> Result<CapturedUniform, ThreedError> {
            let bounds = BufferBounds::new(
                self.resources
                    .buffers
                    .translate_and_create_multi_buffers(
                        &mut self.resources.renderer_resources.gal,
                        maps,
                        address,
                        size,
                        BufferStage::default(),
                    )
                    .map_err(ThreedError::backend)?,
            );
            Ok(CapturedUniform {
                binding: BufferAddress { address, size },
                cpu_address: bounds.first_cpu_address(),
                selection: std::cell::Cell::default(),
                bounds,
            })
        };
        Ok(Some(CapturedIndirect {
            commands: capture(*address, *size)?,
            count: count_address
                .map(|address| capture(address, 4))
                .transpose()?,
        }))
    }
    fn capture_uniform(
        &mut self,
        binding: UniformBinding,
        previous: Option<&CapturedUniform>,
    ) -> Result<Option<CapturedUniform>, ThreedError> {
        capture_uniform(
            self.resources.buffers,
            &mut self.resources.renderer_resources.gal,
            self.resources.maps,
            binding,
            previous
                .map(|previous| previous.selection.get())
                .unwrap_or_default(),
        )
        .map(Some)
        .map_err(ThreedError::backend)
    }
    fn macro_buffer_modified(&mut self, address: u64, size: u64) -> Result<bool, ThreedError> {
        let maps = self.resources.maps;
        let (modified, _) = self
            .resources
            .buffers
            .check_modified(
                &mut self.resources.renderer_resources.gal,
                maps,
                address,
                size,
            )
            .map_err(ThreedError::backend)?;
        Ok(modified)
    }
    fn macro_read_memory(&mut self, address: u64) -> Result<u32, ThreedError> {
        let maps = self.resources.maps;
        let view = self.resources.channel.memory.device_view();
        let mut bytes = [0; 4];
        maps.read_tracked(&view, address, &mut bytes)
            .map_err(ThreedError::gpu_access("macro parameter buffer read"))?;
        Ok(u32::from_le_bytes(bytes))
    }
    fn update_topology(
        &mut self,
        primitive: u32,
        topology: vk::PrimitiveTopology,
    ) -> Result<(), ThreedError> {
        let pipeline = self.resources.renderer_resources.gal.pipeline();
        let topology = pipeline_topology(primitive, topology);
        Ok(self
            .executor
            .render_state
            .update_topology(pipeline, topology)?)
    }
    fn uses_instance_id(&self) -> bool {
        self.executor.vs_uses_instance_id
    }
}
/// Commits graphics textures into retained binding state.
fn commit_graphics_texture_bindings(
    executor: &mut ThreedExecutor,
    resources: &mut GuestResources,
    state: &ThreedSnapshot,
    inputs: &TextureCommitInputs<'_>,
    program: &Arc<jinnxd_vulkan::compute::LinkedProgram>,
) -> Result<bool, ThreedError> {
    let specialization = executor.source.as_ref().or_else(|| {
        executor
            .selection
            .as_ref()
            .map(selection::ShaderSelection::source)
    });
    let mut sink = crate::shader_textures::RendererBindings(&mut executor.pending_texels);
    let Some(mut commit) = crate::shader_textures::select(
        resources,
        inputs.maps,
        inputs.config,
        &mut sink,
        jinnxd_vulkan::gal::BindPoint::Graphics,
        crate::shader_textures::RetainedBindings {
            states: &mut executor.texture_states,
            pools: &mut executor.binding_pools,
        },
    )?
    else {
        return Ok(true);
    };
    let mut specialized =
        bind_graphics_textures(&mut commit, state, inputs, program, specialization)?;
    if program.vertex_as_compute().is_some() {
        specialized &= crate::threed_compute_draw::bind_child_textures(
            &mut commit,
            state,
            program,
            specialization,
            inputs.config,
        )?;
    }
    Ok(specialized)
}

/// The graphics stages' texture bindings, compared with
/// `specialization`. Returns whether every binding matches it.
fn bind_graphics_textures(
    commit: &mut crate::shader_textures::BindingCommit<'_, '_>,
    state: &ThreedSnapshot,
    inputs: &TextureCommitInputs<'_>,
    program: &jinnxd_vulkan::compute::LinkedProgram,
    specialization: Option<&ProgramSource>,
) -> Result<bool, ThreedError> {
    let mut matches = true;
    for (index, stage) in slot_stages(program.metadata()).into_iter().enumerate() {
        if program.guest_metadata(stage).is_none() {
            continue;
        }
        let captured = specialization
            .and_then(|source| source.captured_input())
            .and_then(|input| {
                input
                    .stages()
                    .iter()
                    .find(|capture| capture.stage() == stage)
            })
            .map(|capture| capture.resources());
        matches &= commit.stage(crate::shader_textures::BindingRequest {
            program: program.metadata(),
            stage,
            captured: &state.captured_uniforms[index],
            config: inputs.config,
            render_target_size: inputs.render_target_size,
            specialization: captured,
            scale_stage: stage,
            scale_base: crate::guest_resources::texture_scale_base(program.metadata(), stage),
        })?;
    }
    Ok(matches)
}
fn writes_layer(program: &ProgramMetadata) -> bool {
    [
        Stage::Vertex,
        Stage::TessellationEvaluation,
        Stage::Geometry,
    ]
    .into_iter()
    .any(|stage| {
        program
            .guest_metadata(stage)
            .is_some_and(|m| m.uses_rt_layer)
    }) || [program.vertex_as_compute(), program.geometry_as_compute()]
        .into_iter()
        .flatten()
        .any(|child| {
            child
                .guest_metadata(Stage::Compute)
                .is_some_and(|m| m.uses_rt_layer)
        })
}

fn pipeline_topology(
    primitive: u32,
    native: vk::PrimitiveTopology,
) -> jinnxd_vulkan::gal::PrimitiveTopology {
    use jinnxd_vulkan::gal::PrimitiveTopology;
    match primitive {
        2 => PrimitiveTopology::LineLoop,
        7 => PrimitiveTopology::Quads,
        8 => PrimitiveTopology::QuadStrip,
        _ => native.into(),
    }
}
/// Host draws of `instances` guest instances from guest instance `first`,
/// as `(first guest instance, count)` pairs, given the host divisors of the
/// instance-rate streams. A host draw fetches a divisor-`d` stream's element
/// `⌊k / d⌋` for its instance `k`, which is the guest's element only when the
/// draw starts at a multiple of `d` or ends before the next one.
pub(crate) fn instance_pieces(
    first: u32,
    instances: u32,
    divisors: &[u32],
) -> smallvec::SmallVec<[(u32, u32); 4]> {
    let mut pieces = smallvec::SmallVec::new();
    let (mut start, mut remaining) = (first, instances);
    while remaining != 0 {
        let count = divisors
            .iter()
            .filter(|&&divisor| start % divisor != 0)
            .map(|&divisor| divisor - start % divisor)
            .fold(remaining, u32::min);
        pieces.push((start, count));
        start = start.wrapping_add(count);
        remaining -= count;
    }
    pieces
}
