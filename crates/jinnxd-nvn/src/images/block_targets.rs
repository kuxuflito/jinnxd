//! Render targets that write a compressed texture's blocks: a render target view of an
//! uncompressed format over a texture of a compressed format with the same bytes per block, as a
//! game that compresses texels on the GPU binds. Vulkan renders into no compressed image, so the
//! host renders into a target surface of the view's format with one texel per block of the
//! viewed level and slice, as the emulated path's texture cache does. The target surface belongs
//! to the compressed surface's host image and ends with it; nothing else reads it, so it is not
//! listed by storage. It is loaded from its level and slice at its first render and at its next
//! render after the surface's texels change other than through it (a load, a reload or a GPU
//! write through another view), and copied into them where rendering to it ends: when the bound
//! targets change, at each event release, before each completion and hand-over of the executor and
//! before such a change. A wait for a pool's bytes or a change of sparse bindings can end the
//! epoch of the draws before that copy: the saves of the surface or of its mapped pages then wait
//! for the copy (`SurfaceSave::copied_from_target`, `GuestImage::pages_copied_from_target`). The
//! compressed surface's storage, tracking and write-back stay its own, as for any GPU write.
use super::{
    Backing, Host, HostImages, Reach, SurfaceWrites, WrittenRegion, make_view,
    surface_views::SurfaceViews,
};
use crate::{
    formats, guest_texture,
    texture::{self, Description, TARGET_2D, TARGET_3D, Texture, View},
    unsupported::unsupported,
};
use jinnxd_gpu::{GuestImage, GuestImages, HostDriverError, RawBlockCopy, ViewUse, WriteBatch};
use jinnxd_texture::TexelRegion;
use jinnxd_vulkan::{driver::DriverRecorder, graphics::ImageView};
use std::sync::Arc;

/// A render target view that writes a compressed texture's blocks: the texture's level and
/// slice (a depth slice of a 3D texture, a layer otherwise) and the view's format.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockView {
    level: u32,
    slice: u32,
    format: u32,
    /// The level's extent in texels.
    texels: [u32; 2],
    /// The level's extent in blocks, the target surface's extent.
    blocks: [u32; 2],
}
impl BlockView {
    /// The block view `view` of `texture` is, when it is one.
    pub(crate) fn of(texture: &Texture, view: &View) -> Option<Self> {
        const RENDERED_FORMAT: u32 = texture::VIEW_ATTACHMENT | texture::VIEW_FORMAT;
        if view.set & RENDERED_FORMAT != RENDERED_FORMAT {
            return None;
        }
        let description = &texture.description;
        let stored = formats::block(description.format)?;
        let viewed = formats::block(view.format)?;
        let compressed = |block: &formats::Block| block.width > 1 || block.height > 1;
        if stored.bytes != viewed.bytes || !compressed(&stored) || compressed(&viewed) {
            return None;
        }
        let level = match view.set & texture::VIEW_LEVELS {
            0 => 0,
            _ => u32::from(view.base_level),
        };
        let slice = match view.set & texture::VIEW_LAYERS {
            0 => 0,
            _ => u32::from(view.first_layer),
        };
        let texels = [description.width, description.height].map(|extent| (extent >> level).max(1));
        Some(Self {
            level,
            slice,
            format: view.format,
            texels,
            blocks: [
                texels[0].div_ceil(stored.width),
                texels[1].div_ceil(stored.height),
            ],
        })
    }
    /// The level and slice of the surface that holds the viewed texture from level and layer
    /// `at`.
    fn subresources(&self, (level, layer): (u32, u32)) -> ash::vk::ImageSubresourceRange {
        ash::vk::ImageSubresourceRange {
            aspect_mask: ash::vk::ImageAspectFlags::COLOR,
            base_mip_level: level + self.level,
            level_count: 1,
            base_array_layer: layer + self.slice,
            layer_count: 1,
        }
    }
    /// The extent a draw renders to, in blocks.
    pub(crate) fn extent(&self) -> [u32; 2] {
        self.blocks
    }
}

/// A block view's target surface and the view of the compressed level its copies use.
pub(super) struct BlockTarget {
    /// The level and layer of the surface that hold the viewed texture's first level and layer.
    at: (u32, u32),
    view_of: BlockView,
    target: Arc<ImageView>,
    storage: BlockStorage,
    /// Whether rendering wrote the target since its last copy into the compressed surface.
    rendered: bool,
    /// Whether the level and slice changed other than through the target since it was loaded.
    stale: bool,
}
enum BlockStorage {
    Native {
        level: Arc<ImageView>,
        depth_slice: u32,
    },
    /// The sampled Vulkan image contains decoded texels. Rendering reads and writes the original blocks.
    Astc {
        region: TexelRegion,
        address: Option<jinnxd_gpu::PoolAddress>,
    },
}

impl BlockTarget {
    pub(super) fn is_rendered(&self) -> bool {
        self.rendered
    }
    fn copy_out(
        &mut self,
        image: &mut GuestImage,
        factory: &GuestImages,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let [width, height] = self.view_of.blocks;
        match &self.storage {
            BlockStorage::Native { level, depth_slice } => recorder.copy_image_region(
                &self.target,
                level,
                ([0; 3], [0, 0, *depth_slice], [width, height, 1]),
            ),
            BlockStorage::Astc { region, address } => {
                let source = RawBlockCopy::from_view(self.target.clone(), [0, 0], [width, height]);
                factory.write_astc_blocks(image, source, *region, *address, recorder)?;
            }
        }
        self.rendered = false;
        Ok(())
    }

    fn load(
        &mut self,
        image: &mut GuestImage,
        factory: &GuestImages,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        match &self.storage {
            BlockStorage::Native { level, depth_slice } => {
                let [width, height] = self.view_of.texels;
                recorder.copy_image_region(
                    level,
                    &self.target,
                    ([0, 0, *depth_slice], [0; 3], [width, height, 1]),
                );
            }
            BlockStorage::Astc { region, address } => {
                let source = factory.read_astc_blocks(image, *region, *address, recorder)?;
                source.copy_to_view(&self.target, [0, 0], recorder)?;
            }
        }
        self.stale = false;
        Ok(())
    }
}

/// Before `host`'s texels change other than through its block targets: copies the targets
/// rendering wrote into their levels, so the change lands over what they rendered in command
/// order, and has every target load its level again at its next render. A surface ahead of its
/// storage has its save wait for the change, and the write registration advances, so bound targets
/// register their writes again.
pub(super) fn texels_change(
    host: &mut Host,
    factory: &GuestImages,
    recorder: &mut DriverRecorder,
    writes: &mut SurfaceWrites,
) -> Result<(), HostDriverError> {
    writes.registration += 1;
    if host.ahead_of_storage
        && let Some(save) = &host.save
    {
        save.follow(recorder.epoch());
    }
    for index in 0..host.block_targets.len() {
        let made = &mut host.block_targets[index];
        made.stale = true;
        if made.rendered {
            made.copy_out(&mut host.image, factory, recorder)?;
            let written = made.view_of.subresources(made.at);
            written_through_target(host, written, writes.unsent.batch(recorder.epoch()))?;
        }
    }
    Ok(())
}

/// The copy of a block target into the subresources `written` of `host` writes the surface: its
/// saves wait for it, and its reloads' hashes no longer match its texels.
fn written_through_target(
    host: &mut Host,
    written: ash::vk::ImageSubresourceRange,
    batch: &WriteBatch,
) -> Result<(), HostDriverError> {
    if let Some(save) = &host.save {
        save.copied_from_target(host.image.regions_of(&written), batch);
    }
    host.image.pages_copied_from_target(written, batch)?;
    let awaits = host.block_targets.iter().any(BlockTarget::is_rendered);
    host.image.await_page_copy(awaits);
    host.image.forget_reloads();
    Ok(())
}

impl HostImages {
    /// The target surface of `block` of `texture`, whose surface `id` holds it from level and
    /// layer `at`; made at its first use and loaded from the level and slice.
    pub(super) fn block_target(
        &mut self,
        (id, at): (u32, (u32, u32)),
        (texture, block): (&Texture, BlockView),
        reach: Reach,
        entry: &'static str,
        recorder: &mut DriverRecorder,
    ) -> Result<Arc<ImageView>, HostDriverError> {
        // The target loads from the surface's level and copies back into it.
        self.convert_waiting_of(id, recorder);
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        let image = self.images[id as usize].as_mut().expect("a listed surface");
        let backing = image.backing;
        let host = image.host.as_mut().expect("prepared by the caller");
        if let Some(made) = host
            .block_targets
            .iter_mut()
            .find(|made| made.at == at && made.view_of == block)
        {
            if matches!(reach, Reach::Blocks | Reach::Write) && made.stale {
                made.load(&mut host.image, factory, recorder)?;
            }
            return Ok(made.target.clone());
        }
        let description = Description {
            gob: texture.description.gob,
            flags: texture.description.flags & texture::IMAGE,
            target: TARGET_2D,
            width: block.blocks[0],
            height: block.blocks[1],
            depth: 1,
            levels: 1,
            format: block.format,
            samples: 0,
            swizzle: texture.description.swizzle,
            depth_stencil_mode: 0,
            stride: 0,
            packaged_layout: 0,
        };
        let surface = Texture {
            description,
            address: texture.address,
            image: 0,
        };
        let (info, _) = guest_texture::info(&surface)
            .ok_or_else(|| unsupported(entry, format!("a block target of {description:?}")))?;
        let image = factory.create(
            info.clone(),
            SurfaceViews::of(&description).declared(),
            recorder,
        )?;
        let target = factory.view(&image, &info, (0, 0), ViewUse::Attachment)?;
        let volume = texture.description.target == TARGET_3D;
        let storage = if host.image.converted_astc() {
            if volume {
                return Err(unsupported(entry, "a converted ASTC volume block target"));
            }
            let region = TexelRegion {
                level: at.0 + block.level,
                layer: at.1 + block.slice,
                offset: [0, 0, 0],
                extent: [block.texels[0], block.texels[1], 1],
            };
            let address = match backing {
                Backing::Storage(storage) => Some(storage.pool_address()),
                _ => None,
            };
            BlockStorage::Astc { region, address }
        } else {
            let mut level = View {
                set: texture::VIEW_LEVELS,
                base_level: block.level as u16,
                level_count: 1,
                ..View::default()
            };
            if !volume {
                level.set |= texture::VIEW_LAYERS;
                level.first_layer = block.slice as u16;
                level.layer_count = 1;
            }
            BlockStorage::Native {
                level: make_view(factory, &host.image, (texture, &level), at, entry)?,
                depth_slice: if volume { block.slice } else { 0 },
            }
        };
        let mut made = BlockTarget {
            at,
            view_of: block,
            target: target.clone(),
            storage,
            rendered: false,
            stale: true,
        };
        if matches!(reach, Reach::Blocks | Reach::Write) {
            made.load(&mut host.image, factory, recorder)?;
        }
        host.block_targets.push(made);
        Ok(target)
    }
    /// The GPU writes `texture` through a view other than a block target, next in command order.
    pub(crate) fn texels_written(
        &mut self,
        texture: &Texture,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let id = self.surface_of(texture.image).surface;
        let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut) else {
            return Ok(());
        };
        if let Some(host) = &mut image.host
            && !host.block_targets.is_empty()
        {
            texels_change(
                host,
                self.factory.as_ref().expect("an active executor"),
                recorder,
                &mut self.writes,
            )?;
            image.count_paged(&mut self.paged_resident_bytes);
        }
        Ok(())
    }
    /// What rendering to the target surface of `block` of `texture` writes of the texture's
    /// surface.
    pub(crate) fn block_target_region(&self, texture: &Texture, block: BlockView) -> WrittenRegion {
        let held = self.surface_of(texture.image);
        WrittenRegion::rendered(block.subresources((held.level, held.layer)))
    }
    /// Rendering writes the target surface of `block` of `texture`, if it was made, next in
    /// command order. The target loads its level again when the registration of the write
    /// loaded the CPU's writes into it.
    pub(crate) fn block_target_rendered(
        &mut self,
        texture: &Texture,
        block: BlockView,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let held = self.surface_of(texture.image);
        let (id, at) = (held.surface, (held.level, held.layer));
        let Some(host) = self
            .images
            .get_mut(id as usize)
            .and_then(Option::as_mut)
            .and_then(|image| image.host.as_mut())
        else {
            return Ok(());
        };
        let Some(index) = host
            .block_targets
            .iter()
            .position(|made| made.at == at && made.view_of == block)
        else {
            return Ok(());
        };
        let made = &mut host.block_targets[index];
        if made.stale {
            let factory = self.factory.as_ref().expect("an active executor");
            made.load(&mut host.image, factory, recorder)?;
        }
        if !std::mem::replace(&mut made.rendered, true) {
            host.image.await_page_copy(true);
            self.rendered_block_targets.push((id, index as u32));
        }
        Ok(())
    }
    /// Copies the target surfaces rendering wrote into their compressed levels and slices, in
    /// command order. A surface that ended since keeps nothing to copy.
    pub(crate) fn copy_out_block_targets(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.copy_selected_block_targets(recorder, |_| true)
    }

    pub(super) fn copy_selected_block_targets(
        &mut self,
        recorder: &mut DriverRecorder,
        selected: impl Fn(u32) -> bool,
    ) -> Result<(), HostDriverError> {
        let mut result = Ok(());
        self.rendered_block_targets.retain(|&(id, index)| {
            if result.is_err() || !selected(id) {
                return true;
            }
            let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut) else {
                return false;
            };
            let Some(host) = image.host.as_mut() else {
                return false;
            };
            let Some(made) = host
                .block_targets
                .get_mut(index as usize)
                .filter(|m| m.rendered)
            else {
                return false;
            };
            result = made.copy_out(
                &mut host.image,
                self.factory.as_ref().expect("an active executor"),
                recorder,
            );
            if result.is_ok() {
                let written = made.view_of.subresources(made.at);
                let batch = self.writes.unsent.batch(recorder.epoch());
                result = written_through_target(host, written, batch);
                image.count_paged(&mut self.paged_resident_bytes);
            }
            result.is_err()
        });
        result
    }
}
