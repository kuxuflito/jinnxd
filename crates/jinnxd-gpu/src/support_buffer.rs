use crate::{
    BufferBounds, GuestResources, ThreedError,
    buffers::{BufferStage, BufferUpdater},
};
use jinnxd_shader::{GeneratedResourceRole, Stage, spirv::SUPPORT_BUFFER_BINDING};
use jinnxd_vulkan::Format;
use jinnxd_vulkan::{
    gal::{
        BindPoint, Binding, BufferAccess, BufferHandle, DescriptorBinding, GalProducer, OwnedBuffer,
    },
    graphics::ProgramMetadata,
};

/// The std140 ABI reserves one render-target factor and 72 texture factors.
pub(crate) const TEXTURE_SCALE_COUNT: usize = 72;

// Field offsets in the shader support buffer's std140 layout.
const FRAGMENT_IS_BGRA: usize = 16;
const VIEWPORT_INVERSE: usize = 144;
const WINDOW_OFFSET: usize = 160;
const FIRST_INSTANCE_ID: usize = 168;
const FRAGMENT_RENDER_SCALE_COUNT: usize = 176;
const RENDER_SCALE: usize = 192;
const TFE_OFFSET: usize = 1360;
const TFE_VERTEX_COUNT: usize = 1376;
const FRAGMENT_ALPHA_TO_COVERAGE: usize = 1392;
const FRAGMENT_UNORM_BITS: usize = 1600;
/// The device addresses of the GPU table and copy table directories, which
/// only programs with address accesses declare.
const DEVICE_TABLES: usize = jinnxd_shader::device_address::SUPPORT_GPU_DIRECTORY_OFFSET as usize;
/// The bytes of the CPU copy: the full support buffer, including the device
/// table and address-segment directory addresses read by programs with address
/// accesses on either guest architecture.
const SUPPORT_BUFFER_SIZE: usize =
    jinnxd_shader::device_address::ADDRESS_SUPPORT_BUFFER_BYTES as usize;

/// Renderer-wide shader support state. Setters record changed words;
/// `commit` writes their enclosing range to the buffer.
pub(crate) struct SupportBufferUpdater {
    data: BufferUpdater<SUPPORT_BUFFER_SIZE>,
    unorm_bits: [u32; 8],
    blend_enabled: [bool; 8],
}
impl Default for SupportBufferUpdater {
    fn default() -> Self {
        let mut data = BufferUpdater::default();
        for index in 0..=TEXTURE_SCALE_COUNT {
            data.set(RENDER_SCALE + index * 16, 1f32.to_bits());
        }
        Self {
            data,
            unorm_bits: [0; 8],
            blend_enabled: [false; 8],
        }
    }
}
impl SupportBufferUpdater {
    pub(crate) fn set_render_target_scale(&mut self, scale: f32) {
        self.data.write(RENDER_SCALE, &[scale.to_bits()]);
    }
    pub(crate) fn update_render_scale(&mut self, index: usize, scale: f32) {
        self.data
            .set(RENDER_SCALE + (1 + index) * 16, scale.to_bits());
    }
    /// The vertex stage's scales follow the fragment stage's, so the fragment
    /// count matters only when the vertex stage has scales.
    pub(crate) fn update_render_scale_fragment_count(
        &mut self,
        total_count: usize,
        fragment_count: usize,
    ) {
        if fragment_count != total_count {
            self.data
                .set(FRAGMENT_RENDER_SCALE_COUNT, fragment_count as u32);
        }
    }
    pub(crate) fn set_alpha_to_coverage_samples(&mut self, samples: u32) {
        if self.data.word(FRAGMENT_ALPHA_TO_COVERAGE) == samples {
            return;
        }
        let orders: [[u32; 8]; 4] = match samples {
            2 => [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [1, 0, 2, 3, 4, 5, 6, 7],
                [1, 0, 2, 3, 4, 5, 6, 7],
                [0, 1, 2, 3, 4, 5, 6, 7],
            ],
            4 => [[3, 0, 1, 2, 4, 5, 6, 7]; 4],
            8 => [
                [6, 2, 4, 3, 1, 5, 0, 7],
                [2, 3, 6, 4, 0, 5, 7, 1],
                [2, 6, 3, 4, 1, 5, 7, 0],
                [3, 2, 4, 6, 0, 5, 1, 7],
            ],
            _ => [[0, 1, 2, 3, 4, 5, 6, 7]; 4],
        };
        self.data.set(FRAGMENT_ALPHA_TO_COVERAGE, samples);
        for (cell, order) in orders.into_iter().enumerate() {
            let mut words = [0u32; 3];
            let mut mask = 0;
            for covered in 0..=8 {
                if covered > 0 && covered <= samples as usize {
                    mask |= 1 << order[covered - 1];
                }
                words[covered >> 2] |= (mask & 255) << ((covered & 3) * 8);
            }
            for (word, value) in words.into_iter().enumerate() {
                self.data.set(
                    FRAGMENT_ALPHA_TO_COVERAGE + (1 + cell * 3 + word) * 16,
                    value,
                );
            }
        }
    }
    pub(crate) fn set_render_target_unorm_bits(&mut self, index: usize, format: Option<Format>) {
        self.unorm_bits[index] = match format {
            Some(
                Format::R8Unorm | Format::R8G8Unorm | Format::R8G8B8A8Unorm | Format::B8G8R8A8Unorm,
            ) => 8 | (8 << 8),
            Some(Format::R16Unorm | Format::R16G16Unorm | Format::R16G16B16A16Unorm) => {
                16 | (16 << 8)
            }
            Some(Format::R10G10B10A2Unorm | Format::B10G10R10A2Unorm) => 10 | (2 << 8),
            _ => 0,
        };
        self.apply_unorm_bits(index);
    }
    pub(crate) fn set_render_target_blend_enable(&mut self, index: usize, enable: bool) {
        if self.blend_enabled[index] != enable {
            self.blend_enabled[index] = enable;
            self.apply_unorm_bits(index);
        }
    }
    /// Blending disables conversion of the 2-bit alpha channel.
    fn apply_unorm_bits(&mut self, index: usize) {
        let bits = self.unorm_bits[index];
        let bits = if self.blend_enabled[index] && bits >> 8 == 2 {
            bits & 255
        } else {
            bits
        };
        self.data.set(FRAGMENT_UNORM_BITS + index * 16, bits);
    }
    pub(crate) fn set_render_target_is_bgra(&mut self, index: usize, bgra: bool) {
        self.data
            .set(FRAGMENT_IS_BGRA + index * 16, u32::from(bgra));
    }
    pub(crate) fn set_viewport_transform_disable(
        &mut self,
        width: f32,
        height: f32,
        scale: f32,
        disable: bool,
    ) {
        let disable = if disable { 1f32 } else { 0f32 };
        if self.data.word(VIEWPORT_INVERSE + 12) != disable.to_bits() || disable != 0.0 {
            self.data.write(
                VIEWPORT_INVERSE,
                &[
                    (scale * 2.0 / width).to_bits(),
                    (scale * 2.0 / height).to_bits(),
                    1f32.to_bits(),
                    disable.to_bits(),
                ],
            );
        }
    }
    /// The window offsets, which fragment coordinates count from.
    pub(crate) fn set_window_offset(&mut self, [x, y]: [i32; 2]) {
        let words = [x as f32, y as f32].map(f32::to_bits);
        if [
            self.data.word(WINDOW_OFFSET),
            self.data.word(WINDOW_OFFSET + 4),
        ] != words
        {
            self.data.write(WINDOW_OFFSET, &words);
        }
    }
    /// The guest instance ID of the draw's first instance, which vertex
    /// stages add to their host instance's place in the draw.
    pub(crate) fn set_first_instance_id(&mut self, id: u32) {
        if self.data.word(FIRST_INSTANCE_ID) != id {
            self.data.write(FIRST_INSTANCE_ID, &[id]);
        }
    }
    pub(crate) fn set_indirect_draw_parameter_offset(&mut self, word: u32) {
        self.data.set(
            jinnxd_shader::spirv::INDIRECT_DRAW_PARAMETER_OFFSET as usize,
            word,
        );
    }
    pub(crate) fn set_tfe_offset(&mut self, index: usize, offset: u32) {
        self.data.set(TFE_OFFSET + index * 4, offset);
    }
    pub(crate) fn set_tfe_vertex_count(&mut self, count: u32) {
        self.data.set(TFE_VERTEX_COUNT, count);
    }
    /// Sets the device addresses of the GPU table and copy table
    /// directories that address accesses translate through, and of the
    /// channel's status block, which their faults record.
    pub(crate) fn set_device_tables(&mut self, addresses: [u64; 3]) {
        for (index, address) in addresses.into_iter().enumerate() {
            let offset = DEVICE_TABLES + index * 8;
            self.data.set(offset, address as u32);
            self.data.set(offset + 4, (address >> 32) as u32);
        }
    }
    /// Sets the device address of the direct physical-leaf read directory (0 when unused).
    pub(crate) fn set_device_direct_directory(&mut self, address: u64) {
        const OFFSET: usize =
            jinnxd_shader::device_address::SUPPORT_DIRECT_DIRECTORY_OFFSET as usize;
        self.data.set(OFFSET, address as u32);
        self.data.set(OFFSET + 4, (address >> 32) as u32);
    }
    /// The support data and whether it changed since the last call; the host graphics driver
    /// places it itself.
    pub(crate) fn take_bytes(&mut self) -> (&[u8], bool) {
        self.data.take_bytes()
    }
    pub(crate) fn commit(&mut self, renderer: &GalProducer) -> Result<(), ThreedError> {
        self.data
            .commit_bound(renderer, SUPPORT_BUFFER_BINDING)
            .map_err(ThreedError::backend)
    }
}

/// Renderer resources shared by every channel through the GPU thread's executor.
pub(crate) struct RendererResources {
    /// The GPU thread's producer and shared span arena. Every channel and
    /// buffer cache publishes through it.
    pub(crate) gal: GalProducer,
    /// The 3D engine's support data.
    pub(crate) support_buffer: SupportBufferUpdater,
    /// Guest compute launches' support data. Their texture render scales use
    /// the fragment stage's slots, so they have a buffer of their own.
    pub(crate) compute_support_buffer: SupportBufferUpdater,
    /// The Ampere root tables, bound as constant banks 24 to 31.
    pub(crate) root_tables: crate::root_table_buffer::RootTableBuffer,
    /// Whether transform feedback has begun on the renderer.
    /// The renderer is shared by every channel, so the flag is too.
    pub(crate) feedback_enabled: bool,
    zero_vertex_buffer: Option<OwnedBuffer>,
}
impl RendererResources {
    pub(crate) fn new(gal: GalProducer) -> Self {
        Self {
            gal,
            support_buffer: SupportBufferUpdater::default(),
            compute_support_buffer: SupportBufferUpdater::default(),
            root_tables: Default::default(),
            feedback_enabled: false,
            zero_vertex_buffer: None,
        }
    }
    pub(crate) fn dispose(&mut self) {
        self.support_buffer = SupportBufferUpdater::default();
        self.compute_support_buffer = SupportBufferUpdater::default();
        self.feedback_enabled = false;
        self.zero_vertex_buffer = None;
    }
    /// The support data of the binding table `point` selects, and the
    /// producer that commits it.
    pub(crate) fn support(
        &mut self,
        point: BindPoint,
    ) -> (&mut SupportBufferUpdater, &mut GalProducer) {
        let support = match point {
            BindPoint::Graphics => &mut self.support_buffer,
            BindPoint::Compute => &mut self.compute_support_buffer,
        };
        (support, &mut self.gal)
    }
    pub(crate) fn zero_vertex_buffer(&mut self) -> Result<BufferHandle, ThreedError> {
        if let Some(buffer) = &self.zero_vertex_buffer {
            return Ok(**buffer);
        }
        let buffer = self
            .gal
            .create_owned_buffer(16, BufferAccess::STREAM)
            .map_err(ThreedError::backend)?;
        self.gal
            .set_buffer_data(*buffer, 0, &[0; 16])
            .map_err(ThreedError::backend)?;
        let handle = *buffer;
        self.zero_vertex_buffer = Some(buffer);
        Ok(handle)
    }
}

/// The support buffer binding every program declares, made into a
/// descriptor only where the draw publishes it.
impl GuestResources<'_> {
    /// Generated feedback bindings are shared by ordinary emulation and VTG
    /// child dispatches. The caller owns the selections from state preparation.
    pub(crate) fn commit_feedback_bindings(
        &mut self,
        program: &ProgramMetadata,
        buffers: &[Option<BufferBounds>; 4],
        mode: crate::shader_buffers::BufferBindingMode,
        descriptors: &mut Vec<DescriptorBinding>,
    ) -> Result<(), ThreedError> {
        if mode == crate::shader_buffers::BufferBindingMode::Update {
            return self.update_feedback_buffers(program, buffers);
        }
        descriptors.clear();
        for (current, binding, index) in feedback_resources(program) {
            if descriptors
                .iter()
                .any(|d| d.set == binding.set && d.binding == binding.binding)
            {
                continue;
            }
            let selected = buffers
                .get(usize::from(index))
                .ok_or(ThreedError::Invalid("feedback buffer index out of range"))?;
            let range = match selected {
                Some(selected) => selected
                    .buffer_range(
                        self.buffers,
                        &mut self.renderer_resources.gal,
                        BufferStage::default(),
                        true,
                    )
                    .map_err(ThreedError::backend)?,
                None => None,
            };
            let declaration = current
                .layout()
                .descriptors
                .iter()
                .find(|d| d.set == binding.set && d.binding == binding.binding)
                .ok_or_else(|| ThreedError::Invalid("feedback descriptor declaration missing"))?;
            descriptors.try_reserve(1).map_err(ThreedError::backend)?;
            descriptors.push(DescriptorBinding {
                set: declaration.set,
                binding: declaration.binding,
                elements: smallvec::smallvec![range.map_or(Binding::Missing, Binding::Buffer)],
            });
        }
        Ok(())
    }
    /// Synchronizes a clean feedback group, which binds nothing. Each buffer
    /// the program writes records the draw's GPU write, so a CPU access after
    /// the draw's sync waits for the draw and flushes its data.
    fn update_feedback_buffers(
        &mut self,
        program: &ProgramMetadata,
        buffers: &[Option<BufferBounds>; 4],
    ) -> Result<(), ThreedError> {
        let mut written = [false; 4];
        for (_, _, index) in feedback_resources(program) {
            *written
                .get_mut(usize::from(index))
                .ok_or(ThreedError::Invalid("feedback buffer index out of range"))? = true;
        }
        let gal = &mut self.renderer_resources.gal;
        for (selected, written) in buffers.iter().zip(written) {
            let Some(selected) = selected.as_ref().filter(|selected| !selected.is_unmapped())
            else {
                continue;
            };
            if written {
                selected
                    .buffer_range(self.buffers, gal, BufferStage::default(), true)
                    .map_err(ThreedError::backend)?;
            } else {
                self.buffers
                    .synchronize_buffer_range(gal, &selected.range)
                    .map_err(ThreedError::backend)?;
            }
        }
        Ok(())
    }
}

/// The generated transform feedback resources of `program` and of the
/// compute programs its vertex and geometry stages run as, each with its
/// declaring program, descriptor binding and buffer index.
fn feedback_resources(
    program: &ProgramMetadata,
) -> impl Iterator<Item = (&ProgramMetadata, jinnxd_shader::Binding, u8)> {
    std::iter::once(program)
        .chain(program.vertex_as_compute().map(AsRef::as_ref))
        .chain(program.geometry_as_compute().map(AsRef::as_ref))
        .flat_map(|current| {
            [Stage::Compute, Stage::Vertex, Stage::Geometry]
                .into_iter()
                .filter_map(move |stage| current.guest_metadata(stage))
                .flat_map(|metadata| &metadata.generated_resources)
                .filter_map(move |resource| match resource.role {
                    GeneratedResourceRole::TransformFeedback(index) => {
                        Some((current, resource.binding, index))
                    }
                    _ => None,
                })
        })
}

/// Guest formats that need shader component swaps when host BGRA formats
/// are unavailable.
pub(crate) fn is_bgr(format: Format) -> bool {
    matches!(
        format,
        Format::B5G6R5Unorm
            | Format::B5G5R5A1Unorm
            | Format::B8G8R8A8Unorm
            | Format::B8G8R8A8Srgb
            | Format::B10G10R10A2Unorm
    )
}

#[cfg(test)]
#[path = "../tests/common/gal.rs"]
mod gal;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_conversion_keeps_guest_target_format_and_msaa() {
        // Guest B5G6R5 can be backed by native BGRA8 on a host without packed
        // formats. Shader UNORM conversion remains disabled for this guest
        // format; the BGRA shader fallback swaps its components.
        let guest_format = crate::color_format(0xe8).format;
        let mut support = SupportBufferUpdater::default();
        support.set_render_target_unorm_bits(0, Some(guest_format));
        assert_eq!(support.data.word(FRAGMENT_UNORM_BITS), 0);
        assert!(is_bgr(guest_format));

        // Packed coverage masks of two samples for cell zero are 0, 1, 3, 3, ... .
        support.set_alpha_to_coverage_samples(2);
        assert_eq!(support.data.word(FRAGMENT_ALPHA_TO_COVERAGE), 2);
        assert_eq!(
            support.data.word(FRAGMENT_ALPHA_TO_COVERAGE + 16),
            0x0303_0100
        );
    }

    #[test]
    fn support_data_retains_device_tables() {
        let mut support = SupportBufferUpdater::default();
        let table = 0x0000_8000_1234_0000u64;
        let summary = 0x0000_8000_5678_0000u64;
        let direct = 0x0000_8000_9abc_0000u64;
        support.set_device_tables([table, summary, 0]);
        support.set_device_direct_directory(direct);
        let (bytes, changed) = support.take_bytes();
        assert!(changed);
        assert_eq!(bytes.len(), SUPPORT_BUFFER_SIZE);
        let read_u64 =
            |offset: usize| u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
        assert_eq!(read_u64(DEVICE_TABLES), table);
        assert_eq!(read_u64(DEVICE_TABLES + 8), summary);
        assert_eq!(
            read_u64(jinnxd_shader::device_address::SUPPORT_DIRECT_DIRECTORY_OFFSET as usize),
            direct
        );
    }

    /// A backend that completes every operation.
    struct Backend;
    impl crate::ThreedBackend for Backend {
        fn execute(&mut self, _: &crate::ThreedOperation) -> Result<(), ThreedError> {
            Ok(())
        }
    }

    /// The viewport and blend fields change with their render-state groups
    /// and the render-target scale, not at every update.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn support_fields_follow_their_state_updates() {
        let instance = Instance::new(&[], true).unwrap();
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut native = gal::Native::new(device, queue);
        let (memory, _) = common::process(2);
        let mut resources =
            crate::test_support::Resources::new(native.take_producer(), memory.retained_owner())
                .unwrap();
        let view = resources.view();
        let pipeline = view.renderer_resources.gal.pipeline();
        let mut engine = crate::ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell);
        let mut backend = Backend;
        let inputs = crate::threed_state::RenderStateInputs {
            render_scale: 1.0,
            viewport_limit: 1,
            indexed: false,
            advanced_blend: None,
        };
        let mut updater = crate::threed_state::RenderStateUpdater::default();
        let mut support = SupportBufferUpdater::default();
        let mut update = |engine: &crate::ThreedEngine, support: &mut _| {
            updater
                .update(&engine.snapshot(), inputs, u16::MAX, pipeline, support)
                .unwrap();
        };
        let inverse_x =
            |support: &SupportBufferUpdater| f32::from_bits(support.data.word(VIEWPORT_INVERSE));
        // Without the viewport transform, viewport 0 is the 8-pixel wide
        // screen scissor.
        engine.write(0x192c, 0, &mut backend).unwrap();
        engine.write(0xff4, 8 << 16, &mut backend).unwrap();
        update(&engine, &mut support);
        assert_eq!(inverse_x(&support), 0.25);

        // A value the state did not set stays until the state changes.
        let overwrite = |support: &mut SupportBufferUpdater| {
            support.set_viewport_transform_disable(1.0, 1.0, 1.0, true);
            assert_eq!(inverse_x(support), 2.0);
        };
        overwrite(&mut support);
        update(&engine, &mut support);
        assert_eq!(inverse_x(&support), 2.0);
        // The screen scissor is tracked for the scissors only; a change of
        // a viewport transform register updates the viewport from it.
        engine.write(0xff4, 4 << 16, &mut backend).unwrap();
        update(&engine, &mut support);
        assert_eq!(inverse_x(&support), 2.0);
        engine.write(0xa00, 3f32.to_bits(), &mut backend).unwrap();
        update(&engine, &mut support);
        assert_eq!(inverse_x(&support), 0.5);

        support.set_render_target_unorm_bits(0, Some(Format::R10G10B10A2Unorm));
        assert_eq!(support.data.word(FRAGMENT_UNORM_BITS), 10 | 2 << 8);
        // Blending turns off RGB10A2's 2-bit alpha rule.
        engine.write(0x1360, 1, &mut backend).unwrap();
        update(&engine, &mut support);
        assert_eq!(support.data.word(FRAGMENT_UNORM_BITS), 10);

        // A render-target scale change updates the viewport transform.
        overwrite(&mut support);
        let scaled = crate::threed_state::RenderStateInputs {
            render_scale: 2.0,
            ..inputs
        };
        updater
            .update_render_target_scale(&engine.snapshot(), scaled, pipeline, &mut support)
            .unwrap();
        assert_eq!(inverse_x(&support), 0.5);
    }

    mod common {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/common/mod.rs"));
    }
    use jinnxd_vulkan::{Device, Instance};

    /// A commit writes the changed fields to the renderer's buffer.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn commits_reach_the_buffer() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut native = gal::Native::new(device.clone(), queue);
        let (memory, _) = common::process(2);
        let mut resources =
            crate::test_support::Resources::new(native.take_producer(), memory.retained_owner())
                .unwrap();
        let mut support = SupportBufferUpdater::default();
        for scale in [1.25f32, 2.5] {
            support.update_render_scale(0, scale);
            support
                .commit(&resources.view().renderer_resources.gal)
                .unwrap();
            let range = *support.data.range().unwrap();
            let sync =
                crate::test_support::publish(&mut resources.view(), crate::HostSyncFlags::FORCE)
                    .unwrap()
                    .unwrap();
            native.renderer.wait_sync(sync).unwrap();
            let mut bytes = vec![0; range.size as usize];
            native
                .renderer
                .get_buffer_data(&range.buffer, range.offset as u64, &mut bytes)
                .unwrap();
            let first_texture = RENDER_SCALE + 16;
            assert_eq!(
                u32::from_le_bytes(bytes[first_texture..first_texture + 4].try_into().unwrap()),
                scale.to_bits()
            );
        }
        drop((support, resources, memory, native, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
