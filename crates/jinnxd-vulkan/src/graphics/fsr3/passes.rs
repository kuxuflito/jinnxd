//! The FSR compute passes: their programs, binding tables and dispatches.
use super::{
    super::{
        BufferRange, DescriptorDeclaration, HelperBinding, ImageView, NativeSampler, ShaderLayout,
        ShaderProgram, StageSource,
    },
    Fsr3Commands, Fsr3Config,
    surfaces::{FrameViews, SharedViews, SlotSurfaces},
};
use crate::{Device, Result};
use ash::vk;
use smallvec::SmallVec;
use std::sync::Arc;

/// The first binding of each register space, as `compile.sh` shifts them: constant buffers
/// (`b#`), samplers (`s#`), sampled textures (`t#`) and storage textures (`u#`).
const BUFFER_BINDINGS: u32 = 0;
const SAMPLER_BINDINGS: u32 = 4;
const SAMPLED_BINDINGS: u32 = 8;
const STORAGE_BINDINGS: u32 = 24;
/// The register of the linear clamp sampler the passes that filter declare.
const LINEAR_SAMPLER: u32 = 1;

/// The register of each constant buffer and the bytes of it the passes read.
const UPSCALER_BUFFER: (u32, u64) = (0, 148);
const PYRAMID_BUFFER: (u32, u64) = (1, 24);
const SHARPENING_BUFFER: (u32, u64) = (1, 16);

/// The most bindings one pass declares.
const MAX_PASS_BINDINGS: usize = 16;

/// The registers a pass declares. A dispatch gives its buffers and views in this order.
struct PassLayout {
    /// Constant buffer registers with the bytes the pass reads.
    buffers: &'static [(u32, u64)],
    linear_sampler: bool,
    sampled: &'static [u32],
    storage: &'static [u32],
}

const PREPARE_INPUTS: PassLayout = PassLayout {
    buffers: &[UPSCALER_BUFFER],
    linear_sampler: false,
    sampled: &[0, 1, 2],
    storage: &[0, 1, 2, 3, 4],
};
const LUMA_PYRAMID: PassLayout = PassLayout {
    buffers: &[UPSCALER_BUFFER, PYRAMID_BUFFER],
    linear_sampler: false,
    sampled: &[0, 1],
    storage: &[0, 1, 7, 8],
};
const SHADING_CHANGE_PYRAMID: PassLayout = PassLayout {
    buffers: &[UPSCALER_BUFFER, PYRAMID_BUFFER],
    linear_sampler: false,
    sampled: &[0, 1, 2, 3],
    storage: &[0, 1, 2, 3, 4, 5, 6],
};
const SHADING_CHANGE: PassLayout = PassLayout {
    buffers: &[UPSCALER_BUFFER],
    linear_sampler: true,
    sampled: &[0],
    storage: &[0],
};
const PREPARE_REACTIVITY: PassLayout = PassLayout {
    buffers: &[UPSCALER_BUFFER],
    linear_sampler: true,
    sampled: &[0, 1, 2, 3, 4, 5, 6, 7, 8],
    storage: &[0, 1, 2],
};
const LUMA_INSTABILITY: PassLayout = PassLayout {
    buffers: &[UPSCALER_BUFFER],
    linear_sampler: true,
    sampled: &[0, 1, 2, 4, 6],
    storage: &[0, 1],
};
/// Accumulation writes the output itself when no sharpening pass follows.
const ACCUMULATE: PassLayout = PassLayout {
    buffers: &[UPSCALER_BUFFER],
    linear_sampler: true,
    sampled: &[0, 1, 2, 3, 4, 5, 7, 8],
    storage: &[0, 1, 2],
};
const ACCUMULATE_SHARPENED: PassLayout = PassLayout {
    buffers: &[UPSCALER_BUFFER],
    linear_sampler: true,
    sampled: &[0, 1, 2, 3, 4, 5, 7, 8],
    storage: &[0, 2],
};
const SHARPEN: PassLayout = PassLayout {
    buffers: &[SHARPENING_BUFFER],
    linear_sampler: false,
    sampled: &[0, 1],
    storage: &[0],
};

/// A compiled pass: one program per permutation `compile.sh` builds.
#[derive(Clone, Copy)]
enum Pass {
    PrepareInputs {
        depth_inverted: bool,
        low_res_motion_vectors: bool,
    },
    LumaPyramid,
    ShadingChangePyramid,
    ShadingChange,
    PrepareReactivity,
    LumaInstability,
    Accumulate {
        hdr: bool,
        low_res_motion_vectors: bool,
        sharpening: bool,
    },
    Sharpen,
}

/// The number of programs `Pass` selects from.
const PROGRAMS: usize = 18;

impl Pass {
    /// The pass's slot in the program cache.
    fn index(self) -> usize {
        match self {
            Self::PrepareInputs {
                depth_inverted,
                low_res_motion_vectors,
            } => usize::from(depth_inverted) << 1 | usize::from(low_res_motion_vectors),
            Self::LumaPyramid => 4,
            Self::ShadingChangePyramid => 5,
            Self::ShadingChange => 6,
            Self::PrepareReactivity => 7,
            Self::LumaInstability => 8,
            Self::Accumulate {
                hdr,
                low_res_motion_vectors,
                sharpening,
            } => {
                9 + (usize::from(hdr) << 2
                    | usize::from(low_res_motion_vectors) << 1
                    | usize::from(sharpening))
            }
            Self::Sharpen => 17,
        }
    }

    fn layout(self) -> &'static PassLayout {
        match self {
            Self::PrepareInputs { .. } => &PREPARE_INPUTS,
            Self::LumaPyramid => &LUMA_PYRAMID,
            Self::ShadingChangePyramid => &SHADING_CHANGE_PYRAMID,
            Self::ShadingChange => &SHADING_CHANGE,
            Self::PrepareReactivity => &PREPARE_REACTIVITY,
            Self::LumaInstability => &LUMA_INSTABILITY,
            Self::Accumulate {
                sharpening: false, ..
            } => &ACCUMULATE,
            Self::Accumulate {
                sharpening: true, ..
            } => &ACCUMULATE_SHARPENED,
            Self::Sharpen => &SHARPEN,
        }
    }

    /// The SPIR-V `compile.sh` builds for the pass.
    fn spirv(self) -> &'static [u8] {
        macro_rules! spv {
            ($name:literal) => {
                include_bytes!(concat!("../../../shaders/fsr3/spv/", $name, ".spv"))
            };
        }
        match self {
            Self::PrepareInputs {
                depth_inverted,
                low_res_motion_vectors,
            } => match (depth_inverted, low_res_motion_vectors) {
                (false, false) => spv!("prepare_inputs_std_highmv"),
                (false, true) => spv!("prepare_inputs_std_lowmv"),
                (true, false) => spv!("prepare_inputs_inv_highmv"),
                (true, true) => spv!("prepare_inputs_inv_lowmv"),
            },
            Self::LumaPyramid => spv!("luma_pyramid"),
            Self::ShadingChangePyramid => spv!("shading_change_pyramid"),
            Self::ShadingChange => spv!("shading_change"),
            Self::PrepareReactivity => spv!("prepare_reactivity"),
            Self::LumaInstability => spv!("luma_instability"),
            Self::Accumulate {
                hdr,
                low_res_motion_vectors,
                sharpening,
            } => match (hdr, low_res_motion_vectors, sharpening) {
                (false, false, false) => spv!("accumulate_sdr_highmv_nosharp"),
                (false, false, true) => spv!("accumulate_sdr_highmv_sharp"),
                (false, true, false) => spv!("accumulate_sdr_lowmv_nosharp"),
                (false, true, true) => spv!("accumulate_sdr_lowmv_sharp"),
                (true, false, false) => spv!("accumulate_hdr_highmv_nosharp"),
                (true, false, true) => spv!("accumulate_hdr_highmv_sharp"),
                (true, true, false) => spv!("accumulate_hdr_lowmv_nosharp"),
                (true, true, true) => spv!("accumulate_hdr_lowmv_sharp"),
            },
            Self::Sharpen => spv!("rcas"),
        }
    }

    /// Compiles the pass's program with the descriptors of its layout.
    #[cold]
    fn build(self, device: &Arc<Device>) -> Result<Arc<ShaderProgram>> {
        let words: Vec<u32> = self
            .spirv()
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        // SAFETY: The words are a Vulkan 1.2 compute module `compile.sh` builds from the vendored
        // FSR pass. Its only optional capability, writing storage images without a format, is a
        // device feature `Fsr3Upscaler::supports` requires, and the layout below declares
        // exactly the registers the pass declares, at the bindings `compile.sh` shifts them to.
        let stage = unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words.into()) }?;
        let layout = self.layout();
        let declaration = |binding, kind, min_size| DescriptorDeclaration {
            set: 0,
            binding,
            kind,
            count: 1,
            stages: vk::ShaderStageFlags::COMPUTE,
            min_size,
        };
        let buffers = layout.buffers.iter().map(|&(register, bytes)| {
            declaration(
                BUFFER_BINDINGS + register,
                vk::DescriptorType::UNIFORM_BUFFER,
                bytes,
            )
        });
        let sampler = layout.linear_sampler.then(|| {
            declaration(
                SAMPLER_BINDINGS + LINEAR_SAMPLER,
                vk::DescriptorType::SAMPLER,
                0,
            )
        });
        let sampled = layout.sampled.iter().map(|&register| {
            declaration(
                SAMPLED_BINDINGS + register,
                vk::DescriptorType::SAMPLED_IMAGE,
                0,
            )
        });
        let storage = layout.storage.iter().map(|&register| {
            declaration(
                STORAGE_BINDINGS + register,
                vk::DescriptorType::STORAGE_IMAGE,
                0,
            )
        });
        ShaderProgram::new(
            device.clone(),
            vec![stage],
            ShaderLayout {
                descriptors: buffers
                    .chain(sampler)
                    .chain(sampled)
                    .chain(storage)
                    .collect(),
                push_constants: Vec::new(),
            },
        )
    }
}

/// The programs of the passes, each compiled when a dispatch first needs it.
pub(super) struct Programs {
    device: Arc<Device>,
    programs: [Option<Arc<ShaderProgram>>; PROGRAMS],
}

impl Programs {
    pub(super) fn new(device: Arc<Device>) -> Self {
        Self {
            device,
            programs: std::array::from_fn(|_| None),
        }
    }

    fn get(&mut self, pass: Pass) -> Result<&Arc<ShaderProgram>> {
        let slot = &mut self.programs[pass.index()];
        if slot.is_none() {
            *slot = Some(pass.build(&self.device)?);
        }
        Ok(slot.as_ref().unwrap())
    }
}

/// The constant buffers of one evaluation and the pyramid passes' workgroup counts.
pub(super) struct FrameConstants {
    pub(super) upscaler: BufferRange,
    pub(super) pyramid: BufferRange,
    pub(super) sharpening: BufferRange,
    pub(super) pyramid_groups: [u32; 2],
}

/// What every pass of one evaluation reads.
pub(super) struct PassInputs<'a> {
    pub(super) surfaces: &'a SlotSurfaces,
    pub(super) views: &'a FrameViews,
    pub(super) constants: &'a FrameConstants,
    pub(super) linear_sampler: &'a Arc<NativeSampler>,
    pub(super) config: Fsr3Config,
    pub(super) render_size: [u32; 2],
    pub(super) output_size: [u32; 2],
}

impl PassInputs<'_> {
    /// Records `pass` with `buffers`, `sampled` and `storage` in its layout's order.
    fn dispatch(
        &self,
        commands: &mut dyn Fsr3Commands,
        programs: &mut Programs,
        pass: Pass,
        (buffers, sampled, storage): (&[&BufferRange], &[&Arc<ImageView>], &[&Arc<ImageView>]),
        groups: [u32; 2],
    ) -> Result<()> {
        let layout = pass.layout();
        debug_assert_eq!(buffers.len(), layout.buffers.len(), "FSR pass buffers");
        debug_assert_eq!(
            sampled.len(),
            layout.sampled.len(),
            "FSR pass sampled views"
        );
        debug_assert_eq!(
            storage.len(),
            layout.storage.len(),
            "FSR pass storage views"
        );
        let mut bindings = SmallVec::<[(u32, HelperBinding<'_>); MAX_PASS_BINDINGS]>::new();
        for (&(register, _), &range) in layout.buffers.iter().zip(buffers) {
            bindings.push((BUFFER_BINDINGS + register, HelperBinding::Buffer(range)));
        }
        if layout.linear_sampler {
            bindings.push((
                SAMPLER_BINDINGS + LINEAR_SAMPLER,
                HelperBinding::Sampler(self.linear_sampler),
            ));
        }
        for (&register, &view) in layout.sampled.iter().zip(sampled) {
            bindings.push((SAMPLED_BINDINGS + register, HelperBinding::image(view)));
        }
        for (&register, &view) in layout.storage.iter().zip(storage) {
            bindings.push((STORAGE_BINDINGS + register, HelperBinding::image(view)));
        }
        let program = programs.get(pass)?;
        commands.dispatch(program, &bindings, [groups[0], groups[1], 1])
    }

    /// Records the passes up to the shading change: input preparation and the luma and
    /// shading change pyramids.
    pub(super) fn record_analysis(
        &self,
        commands: &mut dyn Fsr3Commands,
        programs: &mut Programs,
    ) -> Result<()> {
        let surfaces = self.surfaces;
        let views = self.views;
        let constants = self.constants;
        let render_groups = self.render_size.map(|extent| extent.div_ceil(8));
        let shading_change_groups = self
            .render_size
            .map(|extent| ((extent as f32 * 0.5) as u32).div_ceil(8).max(1));
        self.dispatch(
            commands,
            programs,
            Pass::PrepareInputs {
                depth_inverted: self.config.depth_inverted,
                low_res_motion_vectors: self.config.low_res_motion_vectors,
            },
            (
                &[&constants.upscaler],
                &[&views.motion_vectors, &views.depth, &views.color],
                &[
                    &surfaces.dilated_motion_vectors,
                    &surfaces.dilated_depth,
                    &surfaces.reconstructed_previous_nearest_depth,
                    &surfaces.intermediate_fp16x1,
                    &views.current_luma,
                ],
            ),
            render_groups,
        )?;
        self.dispatch(
            commands,
            programs,
            Pass::LumaPyramid,
            (
                &[&constants.upscaler, &constants.pyramid],
                &[&views.current_luma, &surfaces.intermediate_fp16x1],
                &[
                    &surfaces.pyramid_atomic,
                    &surfaces.frame_info,
                    &surfaces.pyramid_levels[5],
                    &surfaces.farthest_depth_mip1,
                ],
            ),
            constants.pyramid_groups,
        )?;
        let [level0, level1, level2, level3, level4, level5] = &surfaces.pyramid_levels;
        self.dispatch(
            commands,
            programs,
            Pass::ShadingChangePyramid,
            (
                &[&constants.upscaler, &constants.pyramid],
                &[
                    &views.current_luma,
                    &views.previous_luma,
                    &surfaces.dilated_motion_vectors,
                    &views.exposure,
                ],
                &[
                    &surfaces.pyramid_atomic,
                    level0,
                    level1,
                    level2,
                    level3,
                    level4,
                    level5,
                ],
            ),
            constants.pyramid_groups,
        )?;
        self.dispatch(
            commands,
            programs,
            Pass::ShadingChange,
            (
                &[&constants.upscaler],
                &[&surfaces.pyramid],
                &[&surfaces.shading_change],
            ),
            shading_change_groups,
        )
    }

    /// Records the passes from reactivity to the output: reactivity, luma instability,
    /// accumulation and, with sharpening, RCAS.
    pub(super) fn record_resolve(
        &self,
        commands: &mut dyn Fsr3Commands,
        programs: &mut Programs,
        shared: &SharedViews,
    ) -> Result<()> {
        let surfaces = self.surfaces;
        let views = self.views;
        let upscaler = &self.constants.upscaler;
        let render_groups = self.render_size.map(|extent| extent.div_ceil(8));
        let output_groups = self.output_size.map(|extent| extent.div_ceil(8));
        self.dispatch(
            commands,
            programs,
            Pass::PrepareReactivity,
            (
                &[upscaler],
                &[
                    &surfaces.reconstructed_previous_nearest_depth,
                    &surfaces.dilated_motion_vectors,
                    &surfaces.dilated_depth,
                    &views.reactive,
                    &shared.default_reactivity,
                    &views.accumulation_read,
                    &surfaces.shading_change,
                    &views.current_luma,
                    &views.exposure,
                ],
                &[
                    &surfaces.dilated_reactive_masks,
                    &surfaces.new_locks,
                    &views.accumulation_write,
                ],
            ),
            render_groups,
        )?;
        self.dispatch(
            commands,
            programs,
            Pass::LumaInstability,
            (
                &[upscaler],
                &[
                    &views.exposure,
                    &surfaces.dilated_reactive_masks,
                    &surfaces.dilated_motion_vectors,
                    &views.luma_history_read,
                    &views.current_luma,
                ],
                &[&views.luma_history_write, &surfaces.intermediate_fp16x1],
            ),
            render_groups,
        )?;
        let sharpening = self.config.enable_sharpening;
        let motion_vectors = if self.config.low_res_motion_vectors {
            &surfaces.dilated_motion_vectors
        } else {
            &views.motion_vectors
        };
        let sampled: [&Arc<ImageView>; 8] = [
            &views.exposure,
            &surfaces.dilated_reactive_masks,
            motion_vectors,
            &views.upscaled_read,
            &shared.lanczos_lut,
            &surfaces.farthest_depth_mip1,
            &surfaces.intermediate_fp16x1,
            &views.color,
        ];
        let storage: &[&Arc<ImageView>] = if sharpening {
            &[&views.upscaled_write, &surfaces.new_locks]
        } else {
            &[&views.upscaled_write, &views.output, &surfaces.new_locks]
        };
        self.dispatch(
            commands,
            programs,
            Pass::Accumulate {
                hdr: self.config.hdr,
                low_res_motion_vectors: self.config.low_res_motion_vectors,
                sharpening,
            },
            (&[upscaler], &sampled, storage),
            output_groups,
        )?;
        if sharpening {
            self.dispatch(
                commands,
                programs,
                Pass::Sharpen,
                (
                    &[&self.constants.sharpening],
                    &[&views.exposure, &views.upscaled_write],
                    &[&views.output],
                ),
                self.output_size.map(|extent| extent.div_ceil(16)),
            )?;
        }
        Ok(())
    }
}
