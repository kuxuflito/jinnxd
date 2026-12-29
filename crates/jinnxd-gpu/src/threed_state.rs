use crate::support_buffer::SupportBufferUpdater;
use crate::threed_rects as rects;
use crate::{PoolConfig, RegisterState, SamplerIndex, ThreedError, ThreedSnapshot};
use ash::vk;
use jinnxd_shader::{
    AlphaTest, GraphicsState, HostCapabilities, InputTopology, MeshState, Tessellation,
    TransformFeedback, TransformFeedbackBuffer,
};
use jinnxd_vulkan::gal::{BlendDescriptor, PolygonModeMask, ThreadedPipeline};
use jinnxd_vulkan::graphics::DepthMode;

pub(crate) fn pools(r: &RegisterState) -> Result<PoolConfig, ThreedError> {
    Ok(PoolConfig {
        texture_address: r.address(0x1574)?,
        texture_maximum: r.read(0x157c)? as i32,
        sampler_address: r.address(0x155c)?,
        sampler_maximum: r.read(0x1564)? as i32,
        texture_buffer_slot: r.read(0x2608)? as u16,
        sampler_index: if r.read(0x1234)? == 1 {
            SamplerIndex::ViaHeaderIndex
        } else {
            SamplerIndex::Independent
        },
    })
}
pub(crate) fn feedback(r: &RegisterState) -> Result<TransformFeedback, ThreedError> {
    if r.read(0x744)? & 1 == 0 {
        return Ok(TransformFeedback::Disabled);
    }
    let mut outputs: [TransformFeedbackBuffer; 4] =
        std::array::from_fn(|_| TransformFeedbackBuffer::capture(&[], 0));
    for i in 0..4 {
        let config = 0x700 + i * 16;
        let count = r.read(config + 4)?.min(128);
        let mut locations = vec![];
        for word in 0..count.div_ceil(4) {
            locations.extend_from_slice(&r.read(0x2800 + i * 128 + word * 4)?.to_le_bytes());
        }
        locations.truncate(count as usize);
        // Each output entry uses the locations and stride of its register-array slot.
        outputs[i as usize] = TransformFeedbackBuffer::capture(&locations, r.read(config + 8)?);
    }
    Ok(TransformFeedback::Enabled(outputs))
}
/// Base address added to every stage's code offset on Maxwell.
const SHADER_BASE_ADDRESS: u32 = 0x1608;
/// Shader register banks: control at the start of each bank, then the
/// Maxwell code offset; Ampere gives each bank a 40-bit program address
/// (`SET_PIPELINE_PROGRAM_ADDRESS_A/B`) instead.
pub(crate) const SHADER_STATE: u32 = 0x2000;
pub(crate) const SHADER_STATE_SIZE: u32 = 64;
const SHADER_STATE_OFFSET: u32 = 4;
const SHADER_STATE_PROGRAM_ADDRESS: u32 = 0x14;
/// The bank of the geometry stage.
const GEOMETRY_BANK: usize = 4;
/// The guest address of a bank's code.
pub(crate) fn bank_code_address(state: &ThreedSnapshot, index: usize) -> Result<u64, ThreedError> {
    let registers = state.registers;
    let bank = SHADER_STATE + index as u32 * SHADER_STATE_SIZE;
    match state.architecture {
        crate::GpuArchitecture::Maxwell => {
            let offset = registers.read(bank + SHADER_STATE_OFFSET)?;
            Ok(registers
                .address(SHADER_BASE_ADDRESS)?
                .wrapping_add(u64::from(offset)))
        }
        crate::GpuArchitecture::Ampere => {
            Ok(registers.address(bank + SHADER_STATE_PROGRAM_ADDRESS)? & 0xff_ffff_ffff)
        }
    }
}
/// `SET_MESH_CONTROL`, whose bit 0 binds task and mesh programs to the
/// vertex and tessellation banks, and the mesh methods after it.
const MESH_CONTROL: u32 = 0x114c;
const MESH_SHADER_A: u32 = 0x1150;
const MESH_SHADER_B: u32 = 0x1154;
const MESH_INIT_SHADER: u32 = 0x1158;
/// The mesh methods while mesh control is enabled; Maxwell has no mesh
/// stages.
pub(crate) fn mesh_state(s: &ThreedSnapshot) -> Result<Option<MeshState>, ThreedError> {
    let r = &s.registers;
    if s.architecture != crate::GpuArchitecture::Ampere || r.read(MESH_CONTROL)? & 1 == 0 {
        return Ok(None);
    }
    Ok(Some(MeshState {
        shader_a: r.read(MESH_SHADER_A)?,
        shader_b: r.read(MESH_SHADER_B)?,
        init_shader: r.read(MESH_INIT_SHADER)?,
    }))
}
pub(crate) fn graphics_state(
    s: &ThreedSnapshot,
    host: &HostCapabilities,
) -> Result<GraphicsState, ThreedError> {
    let r = &s.registers;
    let tessellation = Tessellation::from_register(r.read(0x320)?);
    // Shader input topology follows the guest primitive, before any
    // native index or graphics-as-compute conversion.
    let topology = match s.primitive {
        0 => InputTopology::Points,
        1..=3 => InputTopology::Lines,
        4..=6 => InputTopology::Triangles,
        10 | 11 => InputTopology::LinesAdjacency,
        12 | 13 => InputTopology::TrianglesAdjacency,
        14 => tessellation.output_topology(),
        _ => InputTopology::Points,
    };
    let geometry_address = bank_code_address(s, GEOMETRY_BANK)?;
    let has_geometry = r.read(0x2100)? & 1 != 0 && geometry_address != 0;
    Ok(GraphicsState {
        early_z_force: r.read(0x210)? & 1 != 0,
        topology,
        tessellation,
        alpha_to_coverage: r.read(0x153c)? & 1 != 0,
        alpha_to_coverage_dither: r.read(0x12e0)? & 1 != 0,
        viewport_transform_disabled: r.read(0x192c)? == 0,
        depth_mode: depth_mode(s)? == DepthMode::MinusOneToOne,
        program_point_size: r.read(0x1910)? & 1 != 0,
        point_size_bits: r.read(0x1518)?,
        alpha_test: if r.read(0x12ec)? & 1 == 0 {
            AlphaTest::Always
        } else {
            // Shader specialization uses Always for unknown comparisons;
            // Vulkan depth/stencil conversion has a separate Never fallback.
            match r.read(0x1314)? {
                1 | 0x200 => AlphaTest::Never,
                2 | 0x201 => AlphaTest::Less,
                3 | 0x202 => AlphaTest::Equal,
                4 | 0x203 => AlphaTest::LessOrEqual,
                5 | 0x204 => AlphaTest::Greater,
                6 | 0x205 => AlphaTest::NotEqual,
                7 | 0x206 => AlphaTest::GreaterOrEqual,
                _ => AlphaTest::Always,
            }
        },
        alpha_test_reference_bits: r.read(0x1310)?,
        attribute_types: std::array::from_fn(|i| {
            crate::threed_formats::vertex_input(r.read(0x1160 + i as u32 * 4).unwrap(), host).1
        }),
        constant_buffer_draw_parameters: s.constant_buffer_draw_parameters,
        indirect_draw_parameters: false,
        fragment_output_types: std::array::from_fn(|i| {
            let control = r.read(0x121c).unwrap();
            let index = (control >> (4 + i * 3)) & 7;
            match crate::color_format(r.read(0x810 + index * 64).unwrap())
                .format
                .vulkan()
            {
                vk::Format::R8_UINT
                | vk::Format::R8G8_UINT
                | vk::Format::R8G8B8A8_UINT
                | vk::Format::R16_UINT
                | vk::Format::R16G16_UINT
                | vk::Format::R16G16B16A16_UINT
                | vk::Format::R32_UINT
                | vk::Format::R32G32_UINT
                | vk::Format::R32G32B32A32_UINT => 2,
                vk::Format::R8_SINT
                | vk::Format::R8G8_SINT
                | vk::Format::R8G8B8A8_SINT
                | vk::Format::R16_SINT
                | vk::Format::R16G16_SINT
                | vk::Format::R16G16B16A16_SINT
                | vk::Format::R32_SINT
                | vk::Format::R32G32_SINT
                | vk::Format::R32G32B32A32_SINT => 1,
                _ => 0,
            }
        }),
        dual_source_blend: dual_source_blend(r)?,
        y_negate: r.read(0x13ac)? & 1 != 0,
        // Shaders use an upper-left origin.
        origin_upper_left: true,
        // Vulkan has no native quad topology. Guest geometry presence, rather
        // than host support or a generated companion, controls this adjustment.
        halve_primitive_id: matches!(s.primitive, 7 | 8) && !has_geometry,
        viewport_swizzle: shader_swizzle(r)?,
        mesh: mesh_state(s)?,
    })
}
/// The values the render-state groups read besides the registers.
#[derive(Clone, Copy)]
pub(crate) struct RenderStateInputs {
    /// Scale of the bound render targets.
    pub render_scale: f32,
    pub viewport_limit: u32,
    /// Whether the draw uses an index buffer.
    pub indexed: bool,
    /// Advanced blend equation supported by the host, if selected.
    pub advanced_blend: Option<jinnxd_vulkan::graphics::AdvancedBlendState>,
}

// Each bit selects one render-state callback.
const BLEND: u16 = 1 << 0;
const FACE: u16 = 1 << 1;
const STENCIL: u16 = 1 << 2;
const DEPTH: u16 = 1 << 3;
const TESSELLATION: u16 = 1 << 4;
const VIEWPORT: u16 = 1 << 5;
const LOGIC: u16 = 1 << 6;
const CLAMP: u16 = 1 << 7;
const POLYGON: u16 = 1 << 8;
const BIAS: u16 = 1 << 9;
const RESTART: u16 = 1 << 10;
const LINE: u16 = 1 << 11;
const MASK: u16 = 1 << 12;
const RASTER: u16 = 1 << 13;
const SCISSOR: u16 = 1 << 14;
const SAMPLES: u16 = 1 << 15;

/// Render-state groups updated before the index buffer.
pub(crate) const STATE_BEFORE_INDEX_BUFFER: u16 = !SAMPLES;
/// Render-state groups updated after the index buffer.
pub(crate) const STATE_AFTER_INDEX_BUFFER: u16 = SAMPLES;
/// A clear updates rasterizer discard and, unless it sets its own, scissors.
pub(crate) const fn clear_state(custom_scissor: bool) -> u16 {
    if custom_scissor {
        RASTER
    } else {
        RASTER | SCISSOR
    }
}
const TOTAL_RENDER_TARGETS: usize = 8;

/// The groups dirtied by a write to `offset`. A callback can also read
/// registers whose writes do not dirty that group.
pub(crate) const fn render_state_groups(offset: u32) -> u16 {
    match offset {
        0x37c => RASTER,
        0x320 | 0x324..=0x338 | 0xdcc => TESSELLATION,
        0x1918..=0x1920 => FACE,
        0xdac | 0xdb0 => POLYGON,
        0xdc0..=0xdc8 | 0x156c | 0x15bc | 0x187c => BIAS,
        0x1644..=0x1648 => RESTART,
        0x13b0 | 0x1570 => LINE,
        0x193c => CLAMP,
        0x12cc | 0x12e8 | 0x130c => DEPTH,
        0xf54..=0xf5c | 0x1380..=0x139c | 0x1594..=0x15a4 => STENCIL,
        // The window origin and offset also place the scissors, and the
        // viewport clips bound draws.
        0x13ac | 0xdf8 | 0xdfc | 0xc00..=0xcfc => VIEWPORT | SCISSOR,
        0xa00..=0xbfc | 0xd7c | 0x192c => VIEWPORT,
        0xe00..=0xefc | 0xff4 | 0xff8 => SCISSOR,
        0x19c4..=0x19c8 => LOGIC,
        0xf90 | 0x1a00..=0x1a1c => MASK,
        0xfbc | 0x11e0..=0x11ec | 0x12e0 | 0x153c => SAMPLES,
        0xdd0 | 0xdd4 | 0x12e4 | 0x131c..=0x1328 | 0x133c..=0x137c | 0x1e00..=0x1efc => BLEND,
        _ => 0,
    }
}

/// Decodes dirty register groups and publishes pipeline and support-buffer
/// state. The renderer retains the resulting state.
pub(crate) struct RenderStateUpdater {
    /// Groups dirty regardless of the register-write dirty mask.
    forced: u16,
    /// The topology last sent to the renderer, or none after invalidation.
    published_topology: Option<jinnxd_vulkan::gal::PrimitiveTopology>,
    /// Color targets whose format lacks an alpha channel, from the last update.
    no_alpha_targets: u32,
    /// The selected fragment stage reads fragment coordinates and needs
    /// the viewport size in the support buffer.
    fragment_reads_coordinate: bool,
}
impl Default for RenderStateUpdater {
    fn default() -> Self {
        Self {
            forced: u16::MAX,
            published_topology: None,
            no_alpha_targets: 0,
            fragment_reads_coordinate: false,
        }
    }
}
impl RenderStateUpdater {
    /// Publishes dirty groups selected by `mask` in callback order.
    pub(crate) fn update(
        &mut self,
        snapshot: &ThreedSnapshot,
        inputs: RenderStateInputs,
        mask: u16,
        pipeline: &ThreadedPipeline,
        support: &mut SupportBufferUpdater,
    ) -> Result<(), ThreedError> {
        let dirty = snapshot.render_state_dirty;
        let groups = (dirty.get() | self.forced) & mask;
        if groups == 0 {
            return Ok(());
        }
        self.callbacks(snapshot, inputs, pipeline)
            .run(groups, support)?;
        dirty.set(dirty.get() & !groups);
        self.forced &= !groups;
        Ok(())
    }
    /// Recomputes viewport and scissor state after a render-target scale change.
    pub(crate) fn update_render_target_scale(
        &self,
        snapshot: &ThreedSnapshot,
        inputs: RenderStateInputs,
        pipeline: &ThreadedPipeline,
        support: &mut SupportBufferUpdater,
    ) -> Result<(), ThreedError> {
        self.callbacks(snapshot, inputs, pipeline)
            .run(VIEWPORT | SCISSOR, support)
    }
    /// Refreshes blend state when the set of targets without an alpha channel
    /// changes; destination-alpha factors depend on their formats.
    pub(crate) fn update_no_alpha_targets(
        &mut self,
        no_alpha_targets: u32,
        snapshot: &ThreedSnapshot,
        inputs: RenderStateInputs,
        pipeline: &ThreadedPipeline,
        support: &mut SupportBufferUpdater,
    ) -> Result<(), ThreedError> {
        if self.no_alpha_targets == no_alpha_targets {
            return Ok(());
        }
        self.no_alpha_targets = no_alpha_targets;
        self.callbacks(snapshot, inputs, pipeline)
            .run(BLEND, support)
    }
    /// Restores guest scissors after a clear uses a custom scissor.
    pub(crate) fn update_scissors(
        &self,
        snapshot: &ThreedSnapshot,
        inputs: RenderStateInputs,
        pipeline: &ThreadedPipeline,
        support: &mut SupportBufferUpdater,
    ) -> Result<(), ThreedError> {
        self.callbacks(snapshot, inputs, pipeline)
            .run(SCISSOR, support)
    }
    fn callbacks<'a>(
        &self,
        snapshot: &'a ThreedSnapshot<'a>,
        inputs: RenderStateInputs,
        pipeline: &'a ThreadedPipeline,
    ) -> Callbacks<'a> {
        Callbacks {
            snapshot,
            inputs,
            pipeline,
            fragment_reads_coordinate: self.fragment_reads_coordinate,
        }
    }
    /// Dirties primitive restart when it excludes non-indexed draws and the
    /// draw changes between indexed and non-indexed.
    pub(crate) fn draw_kind_changed(&mut self, r: &RegisterState) -> Result<(), ThreedError> {
        if r.read(0xde8)? & 1 == 0 && r.read(0x1644)? & 1 != 0 {
            self.forced |= RESTART;
        }
        Ok(())
    }
    /// Dirties primitive restart after a draw overrides it.
    pub(crate) fn force_primitive_restart(&mut self) {
        self.forced |= RESTART;
    }
    /// Publishes topology when it differs from the last value or was invalidated.
    pub(crate) fn update_topology(
        &mut self,
        pipeline: &ThreadedPipeline,
        topology: jinnxd_vulkan::gal::PrimitiveTopology,
    ) -> jinnxd_vulkan::Result<()> {
        if self.published_topology != Some(topology) {
            pipeline.set_primitive_topology(topology)?;
            self.published_topology = Some(topology);
        }
        Ok(())
    }
    /// Publishes the window offsets when the selected fragment stage starts
    /// reading fragment coordinates.
    pub(crate) fn select_fragment_coordinate(
        &mut self,
        reads: bool,
        snapshot: &ThreedSnapshot,
        support: &mut SupportBufferUpdater,
    ) -> Result<(), ThreedError> {
        if reads && !self.fragment_reads_coordinate {
            support.set_window_offset(rects::Window::read(snapshot.registers)?.offset);
        }
        self.fragment_reads_coordinate = reads;
        Ok(())
    }
    /// Forces the next topology update to publish its value.
    pub(crate) fn force_topology(&mut self) {
        self.published_topology = None;
    }
    /// Invalidates all render-state groups and the published topology.
    pub(crate) fn invalidate(&mut self) {
        self.forced = u16::MAX;
        self.published_topology = None;
    }
}

/// Register inputs and renderer for one render-state update.
struct Callbacks<'a> {
    snapshot: &'a ThreedSnapshot<'a>,
    inputs: RenderStateInputs,
    pipeline: &'a ThreadedPipeline,
    fragment_reads_coordinate: bool,
}
impl Callbacks<'_> {
    /// Publishes the selected groups in pipeline-state order.
    fn run(&self, groups: u16, support: &mut SupportBufferUpdater) -> Result<(), ThreedError> {
        if groups & BLEND != 0 {
            self.update_blend_state(support)?;
        }
        if groups & FACE != 0 {
            self.update_face_state()?;
        }
        if groups & STENCIL != 0 {
            self.update_stencil_test_state()?;
        }
        if groups & DEPTH != 0 {
            self.update_depth_test_state()?;
        }
        if groups & TESSELLATION != 0 {
            let r = &self.snapshot.registers;
            self.pipeline.set_patch_control_points(r.read(0xdcc)?)?;
        }
        if groups & VIEWPORT != 0 {
            self.update_viewport_transform(support)?;
        }
        if groups & LOGIC != 0 {
            self.update_logic_op_state()?;
        }
        if groups & CLAMP != 0 {
            let r = &self.snapshot.registers;
            self.pipeline
                .set_depth_clamp(r.read(0x193c)? & 0x800 == 0)?;
        }
        if groups & POLYGON != 0 {
            self.update_polygon_mode()?;
        }
        if groups & BIAS != 0 {
            self.update_depth_bias_state()?;
        }
        if groups & RESTART != 0 {
            let r = &self.snapshot.registers;
            let enable =
                r.read(0x1644)? & 1 != 0 && (self.inputs.indexed || r.read(0xde8)? & 1 != 0);
            self.pipeline.set_primitive_restart(enable)?;
        }
        if groups & LINE != 0 {
            // Line width comes from the smooth-width register regardless of smoothing enable.
            let r = &self.snapshot.registers;
            self.pipeline.set_line_width(r.float(0x13b0)?)?;
        }
        if groups & MASK != 0 {
            self.update_rt_color_mask()?;
        }
        if groups & RASTER != 0 {
            let r = &self.snapshot.registers;
            self.pipeline
                .set_rasterizer_discard(r.read(0x37c)? & 1 == 0)?;
        }
        if groups & SCISSOR != 0 {
            self.update_scissor_state()?;
        }
        if groups & SAMPLES != 0 {
            self.update_multisample_state()?;
        }
        Ok(())
    }
    /// An advanced blend equation bypasses per-target blend state and its
    /// support-buffer updates.
    fn update_blend_state(&self, support: &mut SupportBufferUpdater) -> Result<(), ThreedError> {
        if let Some(advanced) = self.inputs.advanced_blend {
            self.pipeline.set_advanced_blend(Some(advanced))?;
            return Ok(());
        }
        let r = &self.snapshot.registers;
        let mut constants = [0.0; 4];
        for (i, constant) in constants.iter_mut().enumerate() {
            *constant = r.float(0x131c + i as u32 * 4)?;
        }
        self.pipeline.set_blend_constants(constants)?;
        let independent = r.read(0x12e4)? & 1 != 0;
        for i in 0..TOTAL_RENDER_TARGETS {
            let (blend, enable, target, common) = if independent {
                (0x1e00 + i as u32 * 32, 0x1360 + i as u32 * 4, i, 0)
            } else {
                (0x133c, 0x1360, 0, 4)
            };
            let enable = r.read(enable)? & 1 != 0;
            let equation = vk::ColorBlendEquationEXT::default()
                .color_blend_op(blend_op(r.read(blend + 4)?))
                .src_color_blend_factor(filtered_blend_factor(r, r.read(blend + 8)?, target)?)
                .dst_color_blend_factor(filtered_blend_factor(r, r.read(blend + 12)?, target)?)
                .alpha_blend_op(blend_op(r.read(blend + 16)?))
                .src_alpha_blend_factor(filtered_blend_factor(r, r.read(blend + 20)?, target)?)
                .dst_alpha_blend_factor(filtered_blend_factor(
                    r,
                    r.read(blend + 24 + common)?,
                    target,
                )?);
            self.pipeline
                .set_blend_state(i, BlendDescriptor { enable, equation })?;
            support.set_render_target_blend_enable(i, enable);
        }
        Ok(())
    }
    fn update_face_state(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        let cull = if r.read(0x1918)? & 1 == 0 {
            vk::CullModeFlags::NONE
        } else {
            match r.read(0x1920)? {
                0x404 => vk::CullModeFlags::FRONT,
                0x408 => vk::CullModeFlags::FRONT_AND_BACK,
                _ => vk::CullModeFlags::BACK,
            }
        };
        self.pipeline.set_face_culling(cull)?;
        self.update_front_face()
    }
    /// Updates front-face winding for face and viewport changes.
    fn update_front_face(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        let mut face = r.read(0x191c)?;
        if r.read(0x13ac)? & 0x10 == 0 {
            face = if face == 0x901 { 0x900 } else { 0x901 };
        }
        // The raster flip and Vulkan winding convention are combined here;
        // unknown values default to clockwise.
        self.pipeline.set_front_face(match face {
            0x900 => vk::FrontFace::COUNTER_CLOCKWISE,
            _ => vk::FrontFace::CLOCKWISE,
        })?;
        Ok(())
    }
    fn update_stencil_test_state(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        let mut stencil = None;
        if r.read(0x1380)? & 1 != 0 {
            let front = stencil_face(r, 0x1384, 0x1394, 0x1398, 0x139c)?;
            let back = if r.read(0x1594)? & 1 != 0 {
                stencil_face(r, 0x1598, 0xf54, 0xf5c, 0xf58)?
            } else {
                front
            };
            stencil = Some([front, back]);
        }
        self.pipeline.set_stencil_test(stencil)?;
        Ok(())
    }
    fn update_depth_test_state(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        self.pipeline.set_depth_test(
            r.read(0x12cc)? & 1 != 0,
            r.read(0x12e8)? & 1 != 0,
            compare(r.read(0x130c)?),
        )?;
        Ok(())
    }
    /// Publishes native viewports and shader viewport support values.
    fn update_viewport_transform(
        &self,
        support: &mut SupportBufferUpdater,
    ) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        let scale = self.inputs.render_scale;
        self.update_front_face()?;
        self.pipeline.set_depth_mode(depth_mode(self.snapshot)?)?;
        let count = self.inputs.viewport_limit.min(16) as usize;
        let mut viewports = [vk::Viewport::default(); 16];
        for (index, native) in viewports[..count].iter_mut().enumerate() {
            let mut viewport = viewport(r, index, scale)?;
            // Shader support values retain the region dimensions; native viewports
            // use nonzero dimensions and depth clamped to [0, 1].
            if viewport.width == 0.0 {
                viewport.width = 1.0;
            }
            if viewport.height == 0.0 {
                viewport.height = 1.0;
            }
            viewport.min_depth = viewport.min_depth.clamp(0.0, 1.0);
            viewport.max_depth = viewport.max_depth.clamp(0.0, 1.0);
            *native = viewport;
        }
        self.pipeline.set_viewports(&viewports[..count])?;
        let region = viewport(r, 0, scale)?;
        support.set_viewport_transform_disable(
            region.width,
            region.height.abs(),
            scale,
            r.read(0x192c)? == 0,
        );
        if self.fragment_reads_coordinate {
            support.set_window_offset(rects::Window::read(r)?.offset);
        }
        Ok(())
    }
    fn update_logic_op_state(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        let mut logic_op = None;
        if r.read(0x19c4)? & 1 != 0 {
            let value = r.read(0x19c8)?;
            logic_op = Some(vk::LogicOp::from_raw(
                if (0x1500..=0x150f).contains(&value) {
                    (value - 0x1500) as i32
                } else {
                    3
                },
            ));
        }
        self.pipeline.set_logic_op(logic_op)?;
        Ok(())
    }
    fn update_polygon_mode(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        let mode = |value| match value {
            0x1b00 => vk::PolygonMode::POINT,
            0x1b01 => vk::PolygonMode::LINE,
            _ => vk::PolygonMode::FILL,
        };
        self.pipeline
            .set_polygon_mode(mode(r.read(0xdac)?), mode(r.read(0xdb0)?))?;
        Ok(())
    }
    fn update_depth_bias_state(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        let enables = PolygonModeMask {
            point: r.read(0xdc0)? & 1 != 0,
            line: r.read(0xdc4)? & 1 != 0,
            fill: r.read(0xdc8)? & 1 != 0,
        };
        let values = [r.float(0x15bc)?, r.float(0x187c)?, r.float(0x156c)?];
        self.pipeline.set_depth_bias(enables, values)?;
        Ok(())
    }
    fn update_rt_color_mask(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        let shared = r.read(0xf90)? & 1 != 0;
        let mut masks = [vk::ColorComponentFlags::empty(); TOTAL_RENDER_TARGETS];
        for (i, mask) in masks.iter_mut().enumerate() {
            let value = r.read(0x1a00 + if shared { 0 } else { i as u32 * 4 })?;
            *mask = vk::ColorComponentFlags::from_raw(
                (value & 1)
                    | ((value >> 4) & 1) << 1
                    | ((value >> 8) & 1) << 2
                    | ((value >> 12) & 1) << 3,
            );
        }
        self.pipeline.set_color_masks(masks)?;
        Ok(())
    }
    fn update_scissor_state(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        let count = self.inputs.viewport_limit.min(16) as usize;
        let mut scissors = [vk::Rect2D::default(); 16];
        for (index, native) in scissors[..count].iter_mut().enumerate() {
            *native = scissor(r, index, self.inputs.render_scale)?;
        }
        self.pipeline.set_scissors(&scissors[..count])?;
        Ok(())
    }
    fn update_multisample_state(&self) -> Result<(), ThreedError> {
        let r = &self.snapshot.registers;
        self.pipeline.set_multisample(
            jinnxd_shader::host_alpha_to_coverage(
                r.read(0x153c)? & 1 != 0,
                r.read(0x12e0)? & 1 != 0,
            ),
            r.read(0x153c)? & 0x10 != 0,
            u64::from(r.read(0xfbc)? & 0xffff),
            [
                u64::from(r.read(0x11e0)?) | (u64::from(r.read(0x11e4)?) << 32),
                u64::from(r.read(0x11e8)?) | (u64::from(r.read(0x11ec)?) << 32),
            ],
        )?;
        Ok(())
    }
}
fn compare(value: u32) -> vk::CompareOp {
    vk::CompareOp::from_raw(match value {
        0x200..=0x207 => value - 0x200,
        1..=8 => value - 1,
        _ => 0,
    } as i32)
}
fn blend_op(value: u32) -> vk::BlendOp {
    match value {
        2 | 0x800a => vk::BlendOp::SUBTRACT,
        3 | 0x800b => vk::BlendOp::REVERSE_SUBTRACT,
        4 | 0x8007 => vk::BlendOp::MIN,
        5 | 0x8008 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}
fn blend_factor(value: u32) -> vk::BlendFactor {
    match value {
        2 | 0x4001 => vk::BlendFactor::ONE,
        3 | 0x4300 => vk::BlendFactor::SRC_COLOR,
        4 | 0x4301 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 | 0x4302 => vk::BlendFactor::SRC_ALPHA,
        6 | 0x4303 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 | 0x4304 => vk::BlendFactor::DST_ALPHA,
        8 | 0x4305 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 | 0x4306 => vk::BlendFactor::DST_COLOR,
        10 | 0x4307 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 | 0x4308 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        0xc001 => vk::BlendFactor::CONSTANT_COLOR,
        0xc002 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        0xc003 => vk::BlendFactor::CONSTANT_ALPHA,
        0xc004 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        0x10 | 0xc900 => vk::BlendFactor::SRC1_COLOR,
        0x11 | 0xc901 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        0x12 | 0xc902 => vk::BlendFactor::SRC1_ALPHA,
        0x13 | 0xc903 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        _ => vk::BlendFactor::ZERO,
    }
}
fn filtered_blend_factor(
    r: &RegisterState,
    value: u32,
    index: usize,
) -> Result<vk::BlendFactor, ThreedError> {
    let factor = blend_factor(value);
    Ok(if no_alpha(r.read(0x810 + index as u32 * 64)?) {
        match factor {
            vk::BlendFactor::DST_ALPHA => vk::BlendFactor::ONE,
            vk::BlendFactor::ONE_MINUS_DST_ALPHA => vk::BlendFactor::ZERO,
            _ => factor,
        }
    } else {
        factor
    })
}
/// Whether the color target format lacks an alpha channel.
pub(crate) fn no_alpha(format: u32) -> bool {
    matches!(
        format,
        0xc3..=0xc9 | 0xce | 0xd7..=0xd9 | 0xe6..=0xe7 | 0xf8..=0xfa
    )
}
fn dual_source_blend(r: &RegisterState) -> Result<bool, ThreedError> {
    let independent = r.read(0x12e4)? & 1 != 0;
    for index in 0..8 {
        if r.read(0x1360 + if independent { index * 4 } else { 0 })? & 1 == 0 {
            continue;
        }
        let base = if independent {
            0x1e00 + index * 32
        } else {
            0x133c
        };
        for offset in [8, 12, 20, if independent { 24 } else { 28 }] {
            if matches!(
                blend_factor(r.read(base + offset)?),
                vk::BlendFactor::SRC1_COLOR
                    | vk::BlendFactor::ONE_MINUS_SRC1_COLOR
                    | vk::BlendFactor::SRC1_ALPHA
                    | vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
            ) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn shader_swizzle(r: &RegisterState) -> Result<u32, ThreedError> {
    let packed = r.read(0xa18)?;
    let x = packed & 7;
    let y = (packed >> 4) & 7;
    let z = (packed >> 8) & 7;
    let w = (packed >> 12) & 7;
    // `[+X, -Y, +Z, +W]` is applied by `viewport`, which negates the height.
    if r.read(0x192c)? == 0 || [x, y, z, w] == [0, 3, 4, 6] {
        Ok(0)
    } else {
        Ok(jinnxd_shader::pack_viewport_swizzle([x, y, z, w]))
    }
}

pub(crate) fn depth_mode(s: &ThreedSnapshot) -> Result<DepthMode, ThreedError> {
    let r = &s.registers;
    let (near, far, translate) = (r.float(0xc08)?, r.float(0xc0c)?, r.float(0xa14)?);
    let minus_one = if !near.is_infinite() && !far.is_infinite() && far - near != 0.0 {
        near != translate && far != translate
    } else {
        r.read(0xd7c)? & 1 == 0
    };
    Ok(if minus_one {
        DepthMode::MinusOneToOne
    } else {
        DepthMode::ZeroToOne
    })
}
fn viewport(r: &RegisterState, index: usize, scale: f32) -> Result<vk::Viewport, ThreedError> {
    if r.read(0x192c)? == 0 {
        // Positions are window pixels, which the shader maps to this
        // viewport's extent (`set_viewport_transform_disable`).
        let [_, _, x1, y1] = rects::surface_clip(r)?;
        let window = rects::Window::read(r)?;
        let [x, y] = window.offset.map(|offset| offset as f32 * scale);
        let height = y1 as f32 * scale;
        return Ok(vk::Viewport {
            x,
            y,
            width: x1 as f32 * scale,
            height: if window.lower_left { -height } else { height },
            min_depth: 0.0,
            max_depth: 1.0,
        });
    }
    let transform = 0xa00 + index as u32 * 32;
    let extents = 0xc00 + index as u32 * 16;
    let sx = r.float(transform)?.abs();
    let mut sy = r.float(transform + 4)?;
    // The transform is in window pixels (`rects::Window::to_target`).
    let window = rects::Window::read(r)?;
    let [offset_x, offset_y] = window.offset.map(|offset| offset as f32);
    let tx = r.float(transform + 12)? + offset_x;
    let mut ty = r.float(transform + 16)?;
    if window.lower_left {
        sy = -sy;
        ty = offset_y - ty;
    } else {
        ty += offset_y;
    }
    let swizzle = r.read(transform + 24)?;
    if swizzle & 7 == 0
        && (swizzle >> 4) & 7 == 3
        && (swizzle >> 8) & 7 == 4
        && (swizzle >> 12) & 7 == 6
    {
        sy = -sy;
    }
    let (mut near, mut far) = (r.float(extents + 8)?, r.float(extents + 12)?);
    if r.float(transform + 8)? < 0.0 {
        std::mem::swap(&mut near, &mut far);
    }
    Ok(vk::Viewport {
        x: (tx - sx) * scale,
        y: (ty - sy) * scale,
        width: sx * 2.0 * scale,
        height: sy * 2.0 * scale,
        min_depth: near,
        max_depth: far,
    })
}
/// Scissor `index`: the region that draws through viewport `index` write.
fn scissor(r: &RegisterState, index: usize, scale: f32) -> Result<vk::Rect2D, ThreedError> {
    let bounds = rects::draw_bounds(r, index)?;
    let (mut x, mut y) = (bounds[0], bounds[1]);
    let mut width = (bounds[2] - x).max(0);
    let mut height = (bounds[3] - y).max(0);
    if scale != 1.0 {
        x = (x as f32 * scale) as i32;
        y = (y as f32 * scale) as i32;
        width = (width as f32 * scale).ceil() as i32;
        height = (height as f32 * scale).ceil() as i32;
    }
    Ok(vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D {
            width: width as u32,
            height: height as u32,
        },
    })
}
fn stencil_face(
    r: &RegisterState,
    ops: u32,
    reference: u32,
    compare_mask: u32,
    write_mask: u32,
) -> Result<vk::StencilOpState, ThreedError> {
    Ok(vk::StencilOpState {
        fail_op: stencil_op(r.read(ops)?),
        depth_fail_op: stencil_op(r.read(ops + 4)?),
        pass_op: stencil_op(r.read(ops + 8)?),
        compare_op: compare(r.read(ops + 12)?),
        compare_mask: r.read(compare_mask)?,
        write_mask: r.read(write_mask)?,
        reference: r.read(reference)?,
    })
}
fn stencil_op(value: u32) -> vk::StencilOp {
    match value {
        2 | 0 => vk::StencilOp::ZERO,
        3 | 0x1e01 => vk::StencilOp::REPLACE,
        4 | 0x1e02 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 | 0x1e03 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 | 0x150a => vk::StencilOp::INVERT,
        7 | 0x8507 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 | 0x8508 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_specialization_preserves_guest_primitive_and_geometry() {
        let host = HostCapabilities {
            gather_bias_precision: 0,
            reduced_precision: false,
            front_facing_bug: false,
            vector_indexing_bug: false,
            storage_buffer_offset_alignment: 16,
            subgroup_size: 32,
            compute_warp_subgroups: false,
            exact_half_conversion: false,
            shared_rounding_mode: false,
            mixed_dot_product: false,
            max_compute_shared_memory: 48 * 1024,
            bgra_formats: true,
            fragment_shader_interlock: false,
            fragment_shader_ordering_intel: false,
            geometry_shaders: false,
            geometry_shader_passthrough: false,
            image_load_formatted: true,
            layer_vertex_tessellation: false,
            non_constant_texture_offset: true,
            scaled_vertex_formats: true,
            separate_samplers: true,
            shader_ballot: true,
            quad_control: false,
            quad_divergent_implicit_lod: false,
            unorm_output_rounding: true,
            nan_coordinates: jinnxd_shader::NanCoordinates::Unknown,
            shader_float64: false,
            shader_non_uniform_indexing: true,
            snorm_buffer_texture_formats: true,
            texture_gather_offsets: true,
            texture_gather_offset_range: [-8, 7],
            texture_shadow_lod: false,
            transform_feedback: false,
            viewport_index_vertex_tessellation: false,
            viewport_mask: false,
            depth_clip_control: false,
            vertex_store_and_atomics: true,
            device_addresses: false,
            mesh: None,
            fragment_shading_rate: false,
            float32_denorm_flush: false,
            float32_denorm_preserve: false,
            float32_signed_zero_inf_nan_preserve: false,
            subgroup_uniform_address: false,
            subgroup_clustered: false,
            dont_inline_address_translations: false,
            linear_compute_lanes: false,
            ballots_include_inactive_lanes: false,
            words_from_stage_blocks: false,
        };
        let engine = crate::ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell);
        let mut registers = engine.registers().clone();
        fn snapshot<'a>(
            engine: &'a crate::ThreedEngine,
            registers: &'a RegisterState,
            primitive: u32,
        ) -> ThreedSnapshot<'a> {
            ThreedSnapshot {
                registers,
                primitive,
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                ..engine.snapshot()
            }
        }
        for (primitive, mode, expected, halve) in [
            (7, 0, InputTopology::Points, true),
            (8, 0, InputTopology::Points, true),
            (9, 0, InputTopology::Points, false),
            (14, 0x000, InputTopology::Points, false),
            (14, 0x100, InputTopology::Lines, false),
            (14, 0x201, InputTopology::Triangles, false),
            (14, 0x302, InputTopology::Triangles, false),
        ] {
            registers.write(0x320, mode).unwrap();
            let captured =
                graphics_state(&snapshot(&engine, &registers, primitive), &host).unwrap();
            assert_eq!(captured.topology, expected);
            assert_eq!(captured.halve_primitive_id, halve);
        }
        registers.write(0x2100, 1).unwrap();
        registers.write(0x160c, 0x1000).unwrap();
        let captured = graphics_state(&snapshot(&engine, &registers, 7), &host).unwrap();
        assert!(!captured.halve_primitive_id);
        // An enabled geometry stage at address zero is treated as absent.
        registers.write(0x160c, 0).unwrap();
        let captured = graphics_state(&snapshot(&engine, &registers, 7), &host).unwrap();
        assert!(captured.halve_primitive_id);
        // An Ampere geometry stage is located by its bank's own program
        // address, which C797 has in place of the program region.
        let ampere = crate::ThreedEngine::new_initialized(crate::GpuArchitecture::Ampere);
        let mut registers = ampere.registers().clone();
        registers.write(0x2100, 1).unwrap();
        registers.write(0x2118, 0x1000).unwrap();
        let captured = graphics_state(&snapshot(&ampere, &registers, 7), &host).unwrap();
        assert!(!captured.halve_primitive_id);
    }
}
