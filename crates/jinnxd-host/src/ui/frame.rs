//! Conversion owns all resources independently of the thread-confined document.
use jinnxd_vulkan::ui::{
    UiBlendMode, UiClipOperation, UiCommand, UiDraw, UiFilter, UiFrame, UiMesh, UiTexture, UiVertex,
};
use std::{
    collections::HashMap,
    sync::{Arc, Weak},
};
#[derive(Default)]
pub(super) struct FrameMapper {
    last_frame: Option<jinnxd_rmlui::Frame>,
    meshes: HashMap<usize, (Weak<jinnxd_rmlui::Mesh>, Arc<UiMesh>)>,
    textures: HashMap<usize, (Weak<jinnxd_rmlui::Texture>, Arc<UiTexture>)>,
}
impl FrameMapper {
    pub fn map(&mut self, frame: jinnxd_rmlui::Frame) -> UiFrame {
        self.meshes
            .retain(|_, (native, _)| native.strong_count() != 0);
        self.textures
            .retain(|_, (native, _)| native.strong_count() != 0);
        let mut draws = Vec::with_capacity(frame.draws.len());
        for draw in &frame.draws {
            let key = Arc::as_ptr(&draw.mesh) as usize;
            let mesh = self
                .meshes
                .entry(key)
                .or_insert_with(|| {
                    (
                        Arc::downgrade(&draw.mesh),
                        Arc::new(UiMesh {
                            vertices: draw
                                .mesh
                                .vertices
                                .iter()
                                .map(|v| UiVertex {
                                    position: v.position,
                                    color: v.color,
                                    tex_coord: v.tex_coord,
                                })
                                .collect(),
                            indices: draw.mesh.indices.clone(),
                        }),
                    )
                })
                .1
                .clone();
            let texture = draw.texture.as_ref().map(|native| {
                let key = Arc::as_ptr(native) as usize;
                self.textures
                    .entry(key)
                    .or_insert_with(|| {
                        (
                            Arc::downgrade(native),
                            Arc::new(UiTexture {
                                width: native.width,
                                height: native.height,
                                rgba: native.rgba.clone(),
                            }),
                        )
                    })
                    .1
                    .clone()
            });
            draws.push(UiDraw {
                mesh,
                texture,
                translation: draw.translation,
                transform: draw.transform,
                scissor: draw.scissor,
            });
        }
        let commands = frame
            .commands
            .iter()
            .map(|command| match command {
                jinnxd_rmlui::Command::Draw(index) => UiCommand::Draw(*index),
                jinnxd_rmlui::Command::PushLayer { id, scissor } => UiCommand::PushLayer {
                    id: *id,
                    scissor: *scissor,
                },
                jinnxd_rmlui::Command::PopLayer => UiCommand::PopLayer,
                jinnxd_rmlui::Command::EnableClip(enabled) => UiCommand::EnableClip(*enabled),
                jinnxd_rmlui::Command::Clip { operation, draw } => UiCommand::Clip {
                    draw: *draw,
                    operation: match operation {
                        jinnxd_rmlui::ClipOperation::Set => UiClipOperation::Set,
                        jinnxd_rmlui::ClipOperation::SetInverse => UiClipOperation::SetInverse,
                        jinnxd_rmlui::ClipOperation::Intersect => UiClipOperation::Intersect,
                    },
                },
                jinnxd_rmlui::Command::Composite {
                    source,
                    destination,
                    blend,
                    filters,
                    scissor,
                } => UiCommand::Composite {
                    source: *source,
                    destination: *destination,
                    scissor: *scissor,
                    blend: match blend {
                        jinnxd_rmlui::BlendMode::Blend => UiBlendMode::Blend,
                        jinnxd_rmlui::BlendMode::Replace => UiBlendMode::Replace,
                    },
                    filters: filters
                        .iter()
                        .map(|filter| match filter {
                            jinnxd_rmlui::Filter::Blur { sigma } => {
                                UiFilter::Blur { sigma: *sigma }
                            }
                        })
                        .collect(),
                },
            })
            .collect();
        // Keep native Arc identity while the next snapshot is acquired, then
        // release mappings no longer referenced by any native snapshot.
        self.last_frame = Some(frame);
        self.meshes
            .retain(|_, (native, _)| native.strong_count() != 0);
        self.textures
            .retain(|_, (native, _)| native.strong_count() != 0);
        UiFrame { draws, commands }
    }
}
