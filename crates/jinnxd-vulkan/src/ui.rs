//! Immutable CPU draw snapshots rendered in the host's dynamic-rendering scope.
use crate::{
    Device, Error, Overlay, OverlayContext, OverlayPrepareContext, OverlayResources,
    OverlayRetained, Result,
    overlay_stack::{Behind, BehindResources},
};
use ash::vk;
use std::{
    collections::HashMap,
    sync::{Arc, Weak},
};
mod burn;
mod gpu;
mod layers;
pub use burn::{BurnFrame, BurnOverlay, BurnRenderer, BurnTile};

/// Position and UV are finite; color contains premultiplied sRGB bytes.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct UiVertex {
    pub position: [f32; 2],
    pub color: [u8; 4],
    pub tex_coord: [f32; 2],
}
#[derive(Clone, Debug)]
pub struct UiMesh {
    pub vertices: Vec<UiVertex>,
    pub indices: Vec<u32>,
}
/// Immutable premultiplied sRGB RGBA8 pixels.
#[derive(Clone, Debug)]
pub struct UiTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}
#[derive(Clone, Debug)]
pub struct UiDraw {
    pub mesh: Arc<UiMesh>,
    pub texture: Option<Arc<UiTexture>>,
    pub translation: [f32; 2],
    /// Column-major matrix applied after translation, in framebuffer pixels.
    pub transform: [f32; 16],
    /// Signed x, y, width, height in framebuffer pixels.
    pub scissor: Option<[i32; 4]>,
}
#[derive(Clone, Debug, Default)]
pub struct UiFrame {
    pub draws: Vec<UiDraw>,
    pub commands: Vec<UiCommand>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UiFilter {
    Blur { sigma: f32 },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiBlendMode {
    Blend,
    Replace,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiClipOperation {
    Set,
    SetInverse,
    Intersect,
}
#[derive(Clone, Debug)]
pub enum UiCommand {
    Draw(usize),
    PushLayer {
        id: u32,
        scissor: Option<[i32; 4]>,
    },
    PopLayer,
    Composite {
        source: u32,
        destination: u32,
        blend: UiBlendMode,
        filters: Vec<UiFilter>,
        scissor: Option<[i32; 4]>,
    },
    EnableClip(bool),
    Clip {
        operation: UiClipOperation,
        draw: usize,
    },
}

const MAX_DRAWS: usize = 65_536;
const MAX_TEXTURE_DIMENSION: u32 = 16_384;
const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;
/// Largest blur sigma, in pixels, that layer composition accepts. UI producers
/// pass sigma through unchecked; `UiFrame::validate` enforces this range.
const MAX_BLUR_SIGMA: f32 = 256.0;
fn invalid(message: &str) -> Error {
    Error::Message(format!("UI: {message}"))
}

impl UiFrame {
    /// Validate before allocating native resources or recording any command.
    pub fn validate(&self) -> Result<()> {
        if self.draws.len() > MAX_DRAWS {
            return Err(invalid("draw count exceeds limit"));
        }
        if self.commands.len() > MAX_DRAWS {
            return Err(invalid("command count exceeds limit"));
        }
        let mut stack = vec![0u32];
        let mut layers = std::collections::HashSet::from([0u32]);
        let mut clip_depth = 0;
        let mut clip_enabled = false;
        for command in &self.commands {
            let rect = match command {
                UiCommand::Draw(index) | UiCommand::Clip { draw: index, .. }
                    if *index >= self.draws.len() =>
                {
                    return Err(invalid("command references missing draw"));
                }
                UiCommand::PushLayer { id, scissor } => {
                    if *id == 0 || !layers.insert(*id) || stack.len() >= 32 || layers.len() > 64 {
                        return Err(invalid("invalid layer ID or layer limit"));
                    }
                    stack.push(*id);
                    *scissor
                }
                UiCommand::PopLayer => {
                    if stack.len() == 1 {
                        return Err(invalid("unbalanced layer pop"));
                    }
                    stack.pop();
                    None
                }
                UiCommand::Composite {
                    source,
                    destination,
                    filters,
                    scissor,
                    ..
                } => {
                    if clip_enabled && clip_depth == 0 {
                        return Err(invalid("composition uses an uninitialized clip mask"));
                    }
                    if !layers.contains(source)
                        || !layers.contains(destination)
                        || filters.len() > 16
                    {
                        return Err(invalid("invalid composite layer/filter count"));
                    }
                    for filter in filters {
                        match filter {
                            UiFilter::Blur { sigma }
                                if !sigma.is_finite() || *sigma < 0. || *sigma > MAX_BLUR_SIGMA =>
                            {
                                return Err(invalid(&format!(
                                    "blur sigma outside 0..{MAX_BLUR_SIGMA} pixels"
                                )));
                            }
                            _ => {}
                        }
                    }
                    *scissor
                }
                UiCommand::EnableClip(enabled) => {
                    clip_enabled = *enabled;
                    None
                }
                UiCommand::Draw(_) if clip_enabled && clip_depth == 0 => {
                    return Err(invalid("draw uses an uninitialized clip mask"));
                }
                UiCommand::Clip { operation, .. } => {
                    if *operation == UiClipOperation::Intersect && clip_depth == 0 {
                        return Err(invalid("clip intersection requires an initial mask"));
                    }
                    match operation {
                        UiClipOperation::Set | UiClipOperation::SetInverse => clip_depth = 1,
                        UiClipOperation::Intersect => clip_depth += 1,
                    }
                    if clip_depth > 254 {
                        return Err(invalid("clip intersection depth exceeds limit"));
                    }
                    None
                }
                _ => None,
            };
            if rect.is_some_and(|r| r[2] < 0 || r[3] < 0) {
                return Err(invalid("negative command scissor dimensions"));
            }
        }
        if stack.len() != 1 {
            return Err(invalid("unbalanced layer pushes"));
        }
        let mut bytes = 0usize;
        let mut meshes = std::collections::HashSet::new();
        let mut textures = std::collections::HashSet::new();
        for draw in &self.draws {
            if !draw
                .translation
                .iter()
                .chain(draw.transform.iter())
                .all(|v| v.is_finite())
            {
                return Err(invalid("nonfinite translation or transform"));
            }
            if draw.scissor.is_some_and(|r| r[2] < 0 || r[3] < 0) {
                return Err(invalid("negative scissor dimensions"));
            }
            if meshes.insert(Arc::as_ptr(&draw.mesh)) {
                let mesh = &draw.mesh;
                if mesh.indices.len() > u32::MAX as usize
                    || !mesh.indices.len().is_multiple_of(3)
                    || mesh
                        .indices
                        .iter()
                        .any(|&i| i as usize >= mesh.vertices.len())
                {
                    return Err(invalid("invalid triangle indices"));
                }
                if mesh.vertices.iter().any(|v| {
                    !v.position
                        .iter()
                        .chain(v.tex_coord.iter())
                        .all(|x| x.is_finite())
                }) {
                    return Err(invalid("nonfinite vertex data"));
                }
                bytes = bytes
                    .checked_add(
                        mesh.vertices
                            .len()
                            .checked_mul(size_of::<UiVertex>())
                            .ok_or_else(|| invalid("mesh size overflow"))?,
                    )
                    .and_then(|n| n.checked_add(mesh.indices.len().checked_mul(4)?))
                    .ok_or_else(|| invalid("mesh size overflow"))?;
            }
            if let Some(texture) = &draw.texture
                && textures.insert(Arc::as_ptr(texture))
            {
                if texture.width == 0
                    || texture.height == 0
                    || texture.width > MAX_TEXTURE_DIMENSION
                    || texture.height > MAX_TEXTURE_DIMENSION
                {
                    return Err(invalid("texture dimensions outside limit"));
                }
                let length = (texture.width as usize)
                    .checked_mul(texture.height as usize)
                    .and_then(|n| n.checked_mul(4));
                if length != Some(texture.rgba.len()) {
                    return Err(invalid("texture dimensions do not match pixels"));
                }
                bytes = bytes
                    .checked_add(texture.rgba.len())
                    .ok_or_else(|| invalid("frame size overflow"))?;
            }
            if bytes > MAX_FRAME_BYTES {
                return Err(invalid("frame exceeds 256 MiB resource limit"));
            }
        }
        Ok(())
    }
}

fn scissor(rect: Option<[i32; 4]>, extent: [u32; 2]) -> Option<vk::Rect2D> {
    let [x, y, w, h] = rect.unwrap_or([0, 0, extent[0] as i32, extent[1] as i32]);
    let left = i64::from(x).clamp(0, i64::from(extent[0]));
    let top = i64::from(y).clamp(0, i64::from(extent[1]));
    let right = (i64::from(x) + i64::from(w)).clamp(0, i64::from(extent[0]));
    let bottom = (i64::from(y) + i64::from(h)).clamp(0, i64::from(extent[1]));
    (right > left && bottom > top).then_some(vk::Rect2D {
        offset: vk::Offset2D {
            x: left as i32,
            y: top as i32,
        },
        extent: vk::Extent2D {
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        },
    })
}

#[derive(Clone)]
struct DrawResources {
    mesh: Arc<gpu::Mesh>,
    texture: Arc<gpu::Texture>,
    draw: UiDraw,
    scissor: vk::Rect2D,
    sigma: f32,
    direction: [f32; 2],
    source_linear: bool,
}
struct FrameResources {
    state: Arc<gpu::State>,
    /// The target extent the draws' scissors were clipped to.
    extent: [u32; 2],
    draws: Vec<DrawResources>,
    /// Each texture the draws sample, once.
    textures: Vec<Arc<gpu::Texture>>,
    composition: Option<Arc<layers::Composition>>,
    /// What the overlays drawn into the composition's background retain.
    behind: BehindResources,
    // Retain the exact source independently of reusable intermediate targets.
    _background: Option<crate::Frame>,
}
impl OverlayRetained for FrameResources {
    fn submitted(&self) {
        // Every texture either was uploaded already or had its upload
        // recorded in the submitted command buffer.
        for texture in &self.textures {
            texture.mark_uploaded();
        }
        for resources in self.behind.iter().flatten() {
            resources.submitted();
        }
    }
}
impl FrameResources {
    /// Uploads the textures that no submitted recording has uploaded yet.
    fn upload(&self, command: vk::CommandBuffer) {
        for texture in &self.textures {
            if texture.needs_upload() {
                // SAFETY: the host records this command buffer outside
                // rendering on this device, and the frame retains `self`.
                unsafe { texture.upload(command) };
            }
        }
    }
}

/// Records uploads and triangles without creating a queue, submission or pipeline.
pub struct UiRenderer {
    state: Arc<gpu::State>,
    frame: UiFrame,
    /// `prepared` holds `frame`'s resources.
    frame_prepared: bool,
    white: Arc<UiTexture>,
    meshes: HashMap<usize, Weak<gpu::Mesh>>,
    textures: HashMap<usize, Weak<gpu::Texture>>,
    prepared: Option<Arc<FrameResources>>,
    compositions: Vec<Arc<layers::Composition>>,
    prepared_context: Option<(vk::CommandBuffer, [u32; 2], vk::Format, usize, u64)>,
    /// For each of the frame's draws, its index in the prepared draws.
    indices: Vec<Option<usize>>,
}
impl UiRenderer {
    pub fn new(device: Arc<Device>) -> Result<Self> {
        Ok(Self {
            state: Arc::new(gpu::State::new(device)?),
            frame: UiFrame::default(),
            frame_prepared: false,
            white: Arc::new(UiTexture {
                width: 1,
                height: 1,
                rgba: vec![255; 4],
            }),
            meshes: HashMap::new(),
            textures: HashMap::new(),
            prepared: None,
            compositions: Vec::new(),
            prepared_context: None,
            indices: Vec::new(),
        })
    }
    pub fn set_frame(&mut self, frame: UiFrame) -> Result<()> {
        frame.validate()?;
        self.frame = frame;
        self.frame_prepared = false;
        self.prepared_context = None;
        Ok(())
    }
    /// The prepared resources, when they draw the current frame at
    /// `extent` without a layer composition, whose intermediate targets
    /// belong to one recording.
    fn reusable(&self, extent: [u32; 2]) -> Option<Arc<FrameResources>> {
        self.prepared
            .as_ref()
            .filter(|prepared| {
                self.frame_prepared && prepared.composition.is_none() && prepared.extent == extent
            })
            .cloned()
    }
    /// Builds the current frame's resources, finding meshes and textures
    /// that earlier frames still hold and creating the rest.
    fn build(&mut self, context: &OverlayPrepareContext<'_>) -> Result<FrameResources> {
        let mut draws = Vec::new();
        let mut textures: Vec<Arc<gpu::Texture>> = Vec::new();
        self.indices.clear();
        self.indices.resize(self.frame.draws.len(), None);
        for (source_index, draw) in self.frame.draws.iter().enumerate() {
            let Some(scissor) = scissor(draw.scissor, context.extent) else {
                continue;
            };
            if draw.mesh.indices.is_empty() {
                continue;
            }
            let key = Arc::as_ptr(&draw.mesh) as usize;
            let mesh = match self.meshes.get(&key).and_then(Weak::upgrade) {
                Some(value) => value,
                None => {
                    let value = Arc::new(gpu::Mesh::new(
                        self.state.device.clone(),
                        draw.mesh.clone(),
                    )?);
                    self.meshes.insert(key, Arc::downgrade(&value));
                    value
                }
            };
            let source = draw.texture.as_ref().unwrap_or(&self.white);
            let key = Arc::as_ptr(source) as usize;
            let texture = match self.textures.get(&key).and_then(Weak::upgrade) {
                Some(value) => value,
                None => {
                    let value = Arc::new(gpu::Texture::new(self.state.clone(), source.clone())?);
                    self.textures.insert(key, Arc::downgrade(&value));
                    value
                }
            };
            if !textures.iter().any(|known| Arc::ptr_eq(known, &texture)) {
                textures.push(texture.clone());
            }
            self.indices[source_index] = Some(draws.len());
            draws.push(DrawResources {
                mesh,
                texture,
                draw: draw.clone(),
                scissor,
                sigma: 0.,
                direction: [0.; 2],
                source_linear: false,
            });
        }
        // A cached group is reusable only after every recorded frame releases
        // its lease. This also covers unsubmitted or abandoned command buffers.
        self.compositions.retain(|composition| {
            Arc::strong_count(composition) > 1 || composition.matches(context, &self.frame.commands)
        });
        let composition = if self.frame.commands.is_empty() {
            None
        } else {
            let idle = self.compositions.iter().find(|composition| {
                Arc::strong_count(composition) == 1
                    && composition.matches(context, &self.frame.commands)
            });
            Some(match idle {
                Some(composition) => composition.clone(),
                None => {
                    let composition = Arc::new(layers::Composition::new(
                        self.state.clone(),
                        context,
                        &self.frame.commands,
                    )?);
                    self.compositions.push(composition.clone());
                    composition
                }
            })
        };
        let background = composition.as_ref().and_then(|_| {
            context
                .background
                .as_ref()
                .map(|background| background.frame())
        });
        Ok(FrameResources {
            state: self.state.clone(),
            extent: context.extent,
            draws,
            textures,
            composition,
            behind: BehindResources::default(),
            _background: background,
        })
    }
    /// Prepares the frame over the overlays `behind` it, which are prepared.
    /// A frame that composes layers draws them into its background, and then
    /// replaces the host's.
    pub(crate) fn prepare_over(
        &mut self,
        context: OverlayPrepareContext<'_>,
        behind: &mut Behind<'_>,
    ) -> Result<()> {
        if !std::ptr::eq(context.device, self.state.device.as_ref()) {
            return Err(invalid("foreign device"));
        }
        if context.extent.contains(&0)
            || context.extent.iter().any(|&n| n > i32::MAX as u32)
            || context.extent[0] > context.device.limits().max_framebuffer_width
            || context.extent[1] > context.device.limits().max_framebuffer_height
        {
            return Err(invalid("invalid target extent"));
        }
        gpu::srgb_target(context.format)?;
        if !self.frame.commands.is_empty() && context.background.is_none() {
            return Err(invalid("layer composition requires a host background"));
        }
        // A frame drawn again at the same size reuses its resources, so a
        // present that only redraws it allocates nothing.
        let resources = match self.reusable(context.extent) {
            Some(resources) => {
                resources.upload(context.command_buffer);
                resources
            }
            None => {
                // Every fallible resource is built before recording.
                let mut resources = self.build(&context)?;
                resources.upload(context.command_buffer);
                if let Some(composition) = &resources.composition {
                    resources.behind = composition.record(
                        &context,
                        &self.frame.commands,
                        &resources.draws,
                        &self.indices,
                        behind,
                    )?;
                }
                Arc::new(resources)
            }
        };
        self.prepared = Some(resources);
        self.frame_prepared = true;
        self.prepared_context = Some((
            context.command_buffer,
            context.extent,
            context.format,
            context.frame_slot,
            context.generation,
        ));
        self.meshes.retain(|_, value| value.strong_count() > 0);
        self.textures.retain(|_, value| value.strong_count() > 0);
        Ok(())
    }
}
impl Overlay for UiRenderer {
    fn prepare(&mut self, context: OverlayPrepareContext<'_>) -> Result<()> {
        self.prepare_over(context, &mut Behind::default())
    }
    fn replaces_background(&self) -> bool {
        self.prepared
            .as_ref()
            .is_some_and(|p| p.composition.is_some())
    }
    fn record(&mut self, context: OverlayContext<'_>) -> Result<Option<OverlayResources>> {
        if !std::ptr::eq(context.device, self.state.device.as_ref())
            || self.prepared_context
                != Some((
                    context.command_buffer,
                    context.extent,
                    context.format,
                    context.frame_slot,
                    context.generation,
                ))
        {
            return Err(invalid("record requires matching preparation"));
        }
        let resources = self.prepared.as_ref().unwrap();
        unsafe {
            resources.state.bind(context.command_buffer, context.extent);
        }
        if let Some(composition) = &resources.composition {
            unsafe {
                resources.state.draw(
                    context.command_buffer,
                    context.extent,
                    context.format,
                    &composition.output,
                );
            }
        } else {
            for draw in &resources.draws {
                unsafe {
                    resources.state.draw(
                        context.command_buffer,
                        context.extent,
                        context.format,
                        draw,
                    );
                }
            }
        }
        Ok(Some(resources.clone()))
    }
}

#[cfg(test)]
mod tests;
