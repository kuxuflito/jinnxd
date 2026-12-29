use super::{BufferRange, ImageHelper, command::Command, ids::TextureViewId, resources::Slabs};
use crate::graphics::{self, ImageHelperKind, ImageView, PlanarGuestMode};
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy)]
// Every helper operation is a copy; the variants name what each copies.
#[expect(
    clippy::enum_variant_names,
    reason = "each variant names the resource interpretation of its copy operation"
)]
pub(super) enum Operation {
    CopyIncompatible {
        source: TextureViewId,
        destination: TextureViewId,
    },
    CopyColor {
        source: TextureViewId,
        destination: TextureViewId,
    },
    CopySamples {
        source: TextureViewId,
        destination: TextureViewId,
        samples: vk::SampleCountFlags,
        to_multisample: bool,
        stencil: Option<ImageHelperKind>,
    },
    CopyDepthStencilToBuffer {
        source: TextureViewId,
        scratch: BufferRange,
        destination: BufferRange,
        mode: PlanarGuestMode,
        stride: u32,
    },
}
impl ImageHelper {
    pub fn kind(&self) -> ImageHelperKind {
        self.kind
    }
    pub fn device(&self) -> &Arc<crate::Device> {
        &self.shared.device
    }
    fn send(&self, operation: Operation) -> crate::Result<()> {
        self.shared.send(Command::ImageHelper {
            helper: self.kind,
            operation,
        })
    }
    /// Copies between color and depth views through blits in the current submission.
    pub fn copy_color(
        &self,
        source: TextureViewId,
        destination: TextureViewId,
    ) -> crate::Result<()> {
        self.send(Operation::CopyColor {
            source,
            destination,
        })
    }
    pub fn copy_incompatible(
        &self,
        source: TextureViewId,
        destination: TextureViewId,
    ) -> crate::Result<()> {
        self.send(Operation::CopyIncompatible {
            source,
            destination,
        })
    }
    /// Copies into a multisampled view. With `stencil`, the views carry both
    /// planes and each layer draws depth and then stencil in one pass.
    pub fn copy_to_ms(
        &self,
        stencil: Option<&ImageHelper>,
        source: TextureViewId,
        destination: TextureViewId,
        samples: vk::SampleCountFlags,
    ) -> crate::Result<()> {
        self.send(Operation::CopySamples {
            source,
            destination,
            samples,
            to_multisample: true,
            stencil: stencil.map(ImageHelper::kind),
        })
    }
    /// Copies out of a multisampled view, with `stencil` as in [`Self::copy_to_ms`].
    pub fn copy_from_ms(
        &self,
        stencil: Option<&ImageHelper>,
        source: TextureViewId,
        destination: TextureViewId,
        samples: vk::SampleCountFlags,
    ) -> crate::Result<()> {
        self.send(Operation::CopySamples {
            source,
            destination,
            samples,
            to_multisample: false,
            stencil: stencil.map(ImageHelper::kind),
        })
    }
    pub fn draw_texture(
        &self,
        source: TextureViewId,
        sampler: Option<super::ids::SamplerId>,
        source_region: [[f32; 2]; 2],
        destination_region: [[f32; 2]; 2],
    ) -> crate::Result<()> {
        self.shared.send(Command::DrawTexture {
            helper: self.kind,
            source,
            sampler,
            source_region,
            destination_region,
        })
    }
    pub fn copy_depth_stencil_to_buffer(
        &self,
        source: TextureViewId,
        scratch: BufferRange,
        destination: BufferRange,
        mode: PlanarGuestMode,
        stride: u32,
    ) -> crate::Result<()> {
        self.send(Operation::CopyDepthStencilToBuffer {
            source,
            scratch,
            destination,
            mode,
            stride,
        })
    }
}
impl Operation {
    /// The operation over the render thread's native objects.
    pub(super) fn native(
        self,
        slabs: &Slabs,
        helpers: &super::helpers::ImageHelpers,
    ) -> crate::Result<NativeOperation> {
        let view = |view: TextureViewId| slabs.views.get(view).cloned();
        Ok(match self {
            Self::CopyIncompatible {
                source,
                destination,
            } => NativeOperation::CopyIncompatible {
                source: view(source)?,
                destination: view(destination)?,
            },
            Self::CopyColor {
                source,
                destination,
            } => NativeOperation::CopyColor {
                source: view(source)?,
                destination: view(destination)?,
            },
            Self::CopySamples {
                source,
                destination,
                samples,
                to_multisample,
                stencil,
            } => NativeOperation::CopySamples {
                source: view(source)?,
                destination: view(destination)?,
                samples,
                to_multisample,
                stencil: stencil
                    .map(|stencil| helpers.owner(stencil).cloned())
                    .transpose()?,
            },
            Self::CopyDepthStencilToBuffer {
                source,
                scratch,
                destination,
                mode,
                stride,
            } => NativeOperation::CopyDepthStencilToBuffer {
                source: view(source)?,
                scratch: scratch.native(slabs)?,
                destination: destination.native(slabs)?,
                mode,
                stride,
            },
        })
    }
}
/// An [`Operation`] over native objects.
// Every helper operation is a copy; the variants name what each copies.
#[expect(
    clippy::enum_variant_names,
    reason = "each variant names the resource interpretation of its copy operation"
)]
pub(super) enum NativeOperation {
    CopyIncompatible {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
    },
    CopyColor {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
    },
    CopySamples {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        samples: vk::SampleCountFlags,
        to_multisample: bool,
        stencil: Option<Arc<graphics::ImageHelper>>,
    },
    CopyDepthStencilToBuffer {
        source: Arc<ImageView>,
        scratch: graphics::BufferRange,
        destination: graphics::BufferRange,
        mode: PlanarGuestMode,
        stride: u32,
    },
}
impl NativeOperation {
    /// The destination buffer written by this operation, if any.
    pub(super) fn written_buffer(&self) -> Option<&Arc<graphics::NativeBuffer>> {
        match self {
            Self::CopyDepthStencilToBuffer { destination, .. } => Some(&destination.buffer),
            Self::CopyIncompatible { .. } | Self::CopyColor { .. } | Self::CopySamples { .. } => {
                None
            }
        }
    }
    /// Records the operation into `commands` as the helper issues it.
    pub(super) fn record(
        self,
        helper: &graphics::ImageHelper,
        commands: &mut dyn graphics::HelperCommands,
    ) -> crate::Result<()> {
        match self {
            Self::CopyIncompatible {
                source,
                destination,
            } => helper.copy_incompatible(commands, source, destination),
            Self::CopyColor {
                source,
                destination,
            } => helper.copy_color(commands, source, destination),
            Self::CopySamples {
                source,
                destination,
                samples,
                to_multisample,
                stencil,
            } => {
                let copy =
                    |helper: &graphics::ImageHelper,
                     commands: &mut dyn graphics::HelperCommands| {
                        if to_multisample {
                            helper.copy_to_ms(
                                commands,
                                source.clone(),
                                destination.clone(),
                                samples,
                            )
                        } else {
                            helper.copy_from_ms(
                                commands,
                                source.clone(),
                                destination.clone(),
                                samples,
                            )
                        }
                    };
                match stencil {
                    Some(stencil) => graphics::record_aspect_passes(
                        commands,
                        |depth| copy(helper, depth),
                        |planes| copy(&stencil, planes),
                    ),
                    None => copy(helper, commands),
                }
            }
            Self::CopyDepthStencilToBuffer {
                source,
                scratch,
                destination,
                mode,
                stride,
            } => helper.copy_depth_stencil_to_buffer(
                commands,
                source,
                scratch,
                destination,
                mode,
                stride,
            ),
        }
    }
}

impl super::ImageHelpers {
    /// Records a lossless sample-grid transfer on the driver recorder, including both planes
    /// of a combined depth/stencil image in one render pass per layer.
    pub(crate) fn copy_sample_grid(
        &self,
        commands: &mut dyn graphics::HelperCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        samples: vk::SampleCountFlags,
        direction: graphics::SampleCopy,
    ) -> crate::Result<()> {
        let (first, stencil) = direction.helpers(source.range.aspect_mask);
        let stencil = stencil.map(|kind| self.owner(kind).cloned()).transpose()?;
        NativeOperation::CopySamples {
            source,
            destination,
            samples,
            to_multisample: direction == graphics::SampleCopy::ToMultisample,
            stencil,
        }
        .record(self.native(first)?, commands)
    }
}
