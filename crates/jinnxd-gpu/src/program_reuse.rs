//! Checks guest code and specialization state before reusing cached programs.
use crate::shader_capture::ProgramLayout;
use crate::{CapturedUniform, ChannelResources, GpuAddressSpace, PoolConfig, ThreedError};
use jinnxd_shader::{Stage, StageCapture};
use jinnxd_vulkan::compute::{ProgramCompileTicket, ProgramSource};
use std::sync::Arc;

/// A cached stage's translated guest code, including the captured part of
/// its graphics header, laid out in guest memory as `layout` says.
/// Program tables share the byte storage.
pub(crate) struct StageCode {
    bytes: Arc<[u8]>,
    layout: ProgramLayout,
}
impl StageCode {
    /// The code of `stage`, a canonical translation capture, whose code
    /// words are the translated code range.
    pub(crate) fn new(stage: &StageCapture) -> Self {
        let header: &[u8] = stage
            .raw_graphics_header()
            .map_or(&[], |header| bytemuck::cast_slice(header));
        let code: &[u8] = bytemuck::cast_slice(stage.discovery().code_words());
        Self {
            bytes: [header, code].concat().into(),
            layout: ProgramLayout::of(stage.stage(), stage.isa()),
        }
    }
    /// The pass-through header of a mesh program, held in the geometry bank
    /// in place of a program.
    pub(crate) fn pass_through_header(
        header: &[u64; jinnxd_shader::GRAPHICS_HEADER_WORDS],
        isa: jinnxd_shader::ShaderIsa,
    ) -> Self {
        Self {
            bytes: bytemuck::cast_slice(header).into(),
            layout: ProgramLayout::of(Stage::Geometry, isa),
        }
    }
    pub(crate) fn bytes(&self) -> &Arc<[u8]> {
        &self.bytes
    }
    /// The guest addresses of the code of a program at `address`, each with
    /// the byte range of the code that lies there.
    pub(crate) fn guest_ranges(&self, address: u64) -> [(u64, std::ops::Range<usize>); 2] {
        self.layout.guest_ranges(address, self.bytes.len())
    }
    /// Compares cached code with guest code at `address`. Unreadable code
    /// counts as changed.
    pub(crate) fn matches(
        &self,
        address: u64,
        maps: &GpuAddressSpace,
        memory: &jinnxd_kernel::DeviceMemoryView<'_>,
    ) -> bool {
        self.guest_ranges(address)
            .into_iter()
            .all(|(guest, range)| {
                maps.matches_untracked(memory, guest, &self.bytes[range])
                    .unwrap_or(false)
            })
    }
}

/// Checks captured constant-buffer use against each stage's current uniform
/// bindings. Texture specialization is checked separately.
pub(crate) fn bindings_match<'u>(
    source: &ProgramSource,
    program: &ProgramCompileTicket,
    uniforms: impl Fn(Stage) -> Result<&'u [Option<CapturedUniform>], ThreedError>,
) -> Result<bool, ThreedError> {
    let (Some(input), Some(metadata)) = (source.captured_input(), program.prepared_metadata())
    else {
        return Ok(false);
    };
    for (stage, _) in metadata.stages() {
        let uniforms = uniforms(*stage)?;
        let mask = uniforms
            .iter()
            .enumerate()
            .fold(0, |mask, (index, binding)| {
                mask | (u32::from(
                    binding
                        .as_ref()
                        .is_some_and(|buffer| buffer.cpu_address.is_some()),
                ) << index)
            });
        let Some(capture) = input
            .stages()
            .iter()
            .find(|capture| capture.stage() == *stage)
        else {
            return Ok(false);
        };
        if !capture.resources().matches_constant_buffer_use(mask) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Checks texture specialization for every translated stage.
pub(crate) fn textures_match<'u>(
    source: &ProgramSource,
    program: &ProgramCompileTicket,
    uniforms: impl Fn(Stage) -> Result<&'u [Option<CapturedUniform>], ThreedError>,
    config: PoolConfig,
    maps: &GpuAddressSpace,
    (channel, textures): (&mut ChannelResources, &mut crate::TextureCache),
) -> Result<bool, ThreedError> {
    let (Some(input), Some(metadata)) = (source.captured_input(), program.prepared_metadata())
    else {
        return Ok(false);
    };
    for (stage, metadata) in metadata.stages() {
        let Some(capture) = input
            .stages()
            .iter()
            .find(|capture| capture.stage() == *stage)
        else {
            return Ok(false);
        };
        if !crate::shader_textures::specialization_matches(
            channel,
            textures,
            maps,
            metadata,
            capture.resources(),
            uniforms(*stage)?,
            config,
        )? {
            return Ok(false);
        }
    }
    Ok(true)
}
