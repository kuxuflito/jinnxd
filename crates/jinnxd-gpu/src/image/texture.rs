//! One guest texture (storage or view), its host texture,
//! its scale, its data synchronization and its references.
//!
//! A texture is an entry of its cache's arena, which the GPU thread reads and
//! writes without locks. Operations that reach other textures (its storage,
//! views, group or the cache's lists) are cache methods taking the texture's
//! [`TextureId`]. Other threads reach only its [`TextureShared`].
use super::{
    HostTexture, TextureCache, TextureGroup, TextureId, TextureShared, WrittenTexels, host,
    host_copy,
    texture_compatibility::{
        self as compatibility, TextureMatchQuality, TextureSearchFlags, TextureViewCompatibility,
    },
    texture_group::{GroupState, TextureIncompatibleOverlap},
    texture_shared::{TexturePoolOwner, scaled_host_texture},
};
use crate::{
    TextureCacheError, TextureInfo, TextureScaleMode, TextureTarget,
    texture_pool::TexturePoolItems, texture_upload::Conversion,
};
use jinnxd_memory::MultiRange;
use jinnxd_texture::TextureLayout;
use jinnxd_vulkan::{
    gal::UploadBytes,
    graphics::{ImageResidency, ViewInfo},
};
use std::{collections::HashMap, sync::Arc};

const BYTE_COMPARISON_SWITCH_THRESHOLD: u32 = 4;
const SCALED_SET_WEIGHT: i32 = 10;
const SCALED_SET_THRESHOLD: i32 = 30;

/// The GPU thread's state of a texture.
pub(crate) struct Texture {
    pub(super) shared: Arc<TextureShared>,
    pub(super) info: TextureInfo,
    pub(super) conversion: Conversion,
    pub(super) can_force_anisotropy: bool,
    /// The range of the shared part, which only the GPU thread changes.
    pub(super) range: MultiRange,
    pub(super) scale_factor: f32,
    pub(super) scale_mode: TextureScaleMode,
    pub(super) group: Option<Arc<TextureGroup>>,
    /// The GPU-thread state of the group this texture is the storage of.
    pub(super) group_state: Option<GroupState>,
    pub(super) first_layer: i32,
    pub(super) first_level: i32,
    pub(super) has_data: bool,
    /// The guest pages of a sparse-resident storage texture; `None` for a
    /// texture whose host image binds all its memory.
    pub(super) tiles: Option<Box<super::texture_tiles::TileResidency>>,
    update_count: u32,
    current_data: Option<Vec<u8>>,
    array_view: Option<(TextureTarget, HostTexture)>,
    storage_views: HashMap<(TextureTarget, jinnxd_vulkan::Format), HostTexture>,
    draw_view: Option<HostTexture>,
    set_host_texture: Option<HostTexture>,
    scaled_set_score: i32,
    /// The storage this texture is a view of; `None` for a storage texture.
    pub(super) view_storage: Option<TextureId>,
    pub(super) views: Vec<TextureId>,
    pub(super) host_texture: Option<HostTexture>,
    pub(super) cache_node: Option<usize>,
    /// The id of the texture's released entry.
    pub(super) released_entry: Option<u64>,
    always_flush_on_overlap: bool,
    had_pool_owner: bool,
    /// References held by pools, the auto-delete cache, released entries,
    /// views of this texture and temporary lookup references.
    pub(super) reference_count: i32,
}

fn can_force_anisotropy(info: &TextureInfo) -> bool {
    matches!(
        info.target,
        TextureTarget::Texture2D | TextureTarget::Texture2DArray
    ) && jinnxd_shader::anisotropy::takes_forced_anisotropy(
        info.width.max(0) as u32,
        info.height.max(0) as u32,
        info.levels.max(0) as u32,
    )
}

/// The host view type and layer count for an array/non-array target
/// conversion within the same texture dimensions.
fn target_projection(
    source: TextureTarget,
    target: TextureTarget,
) -> Option<(ash::vk::ImageViewType, u32)> {
    use TextureTarget as T;
    use ash::vk;
    use vk::ImageViewType as V;
    Some(match (source, target) {
        (T::Texture2D | T::Texture2DArray, T::Texture2D) => (V::TYPE_2D, 1),
        (T::Texture2D | T::Texture2DArray, T::Texture2DArray) => (V::TYPE_2D_ARRAY, 1),
        (T::Texture2DMultisample | T::Texture2DMultisampleArray, T::Texture2DMultisample) => {
            (V::TYPE_2D, 1)
        }
        (T::Texture2DMultisample | T::Texture2DMultisampleArray, T::Texture2DMultisampleArray) => {
            (V::TYPE_2D_ARRAY, 1)
        }
        (T::Cubemap | T::CubemapArray, T::Cubemap) => (V::CUBE, 6),
        (T::Cubemap | T::CubemapArray, T::CubemapArray) => (V::CUBE_ARRAY, 6),
        _ => return None,
    })
}

/// The sampled view of another target with the same dimensions and a compatible layer span.
pub(crate) fn sampled_view_info(
    source: TextureTarget,
    target: TextureTarget,
    view: &ViewInfo,
) -> Option<ViewInfo> {
    let (kind, layers) = target_projection(source, target)?;
    if layers == 0 || layers > view.layers.end - view.layers.start {
        return None;
    }
    let mut view = view.clone();
    view.kind = kind;
    view.layers.end = view.layers.start + layers;
    Some(view)
}

fn exact_match(
    own: &TextureInfo,
    info: &TextureInfo,
    flags: TextureSearchFlags,
) -> TextureMatchQuality {
    let for_sampler = flags.contains(TextureSearchFlags::FOR_SAMPLER);
    let quality = compatibility::format_matches(
        own,
        info,
        for_sampler,
        flags.contains(TextureSearchFlags::DEPTH_ALIAS),
    );
    if quality == TextureMatchQuality::NoMatch
        || !compatibility::layout_matches(own, info)
        || !compatibility::size_matches(own, info, for_sampler)
        || (for_sampler && !compatibility::sampler_params_match(own, info))
    {
        return TextureMatchQuality::NoMatch;
    }
    if flags.contains(TextureSearchFlags::FOR_COPY) {
        let ms_target_compatible = own.target == TextureTarget::Texture2DMultisample
            && info.target == TextureTarget::Texture2D;
        if !ms_target_compatible && !compatibility::target_and_samples_compatible(own, info) {
            return TextureMatchQuality::NoMatch;
        }
    } else if !compatibility::target_and_samples_compatible(own, info) {
        return TextureMatchQuality::NoMatch;
    }
    if own.levels == info.levels {
        quality
    } else {
        TextureMatchQuality::NoMatch
    }
}

/// Stores `selected` in the binding slot `bound`, cloning it only when the
/// slot holds another texture. True when `bound` changed.
fn select(bound: &mut Option<HostTexture>, selected: Option<&HostTexture>) -> bool {
    if bound.as_ref() == selected {
        return false;
    }
    *bound = selected.cloned();
    true
}

impl Texture {
    fn new(
        shared: Arc<TextureShared>,
        info: TextureInfo,
        conversion: Conversion,
        range: MultiRange,
        (first_layer, first_level): (i32, i32),
        (scale_factor, scale_mode): (f32, TextureScaleMode),
    ) -> Self {
        Self {
            shared,
            can_force_anisotropy: can_force_anisotropy(&info),
            info,
            conversion,
            range,
            scale_factor,
            scale_mode,
            group: None,
            group_state: None,
            first_layer,
            first_level,
            has_data: false,
            tiles: None,
            update_count: 0,
            current_data: None,
            array_view: None,
            storage_views: HashMap::new(),
            draw_view: None,
            set_host_texture: None,
            scaled_set_score: 0,
            view_storage: None,
            views: Vec::new(),
            host_texture: None,
            cache_node: None,
            released_entry: None,
            always_flush_on_overlap: false,
            had_pool_owner: false,
            reference_count: 0,
        }
    }

    pub(crate) fn id(&self) -> TextureId {
        self.shared.id()
    }

    pub(crate) fn info(&self) -> &TextureInfo {
        &self.info
    }

    /// Every selection of this buffer texture shares its current native view.
    pub(crate) fn texel_selection(&self) -> Option<crate::GuestTexelSelection> {
        let view = self.shared.texel_view()?;
        Some(crate::GuestTexelSelection::new(
            crate::BufferBounds::new(self.range.clone()),
            self.info.format.format.vulkan(),
            view.clone(),
        ))
    }

    /// Whether this is a buffer texture. Fixed at creation: a buffer texture
    /// is never a view and has no views, so its target never changes.
    pub(crate) fn is_buffer(&self) -> bool {
        self.shared.texel_view().is_some()
    }

    /// First layer and level in the storage, and the texture's slice and
    /// level counts.
    pub(crate) fn view_extent(&self) -> (i32, i32, i32, i32) {
        (
            self.first_layer,
            self.first_level,
            self.info.slices(),
            self.info.levels,
        )
    }

    pub(crate) fn size(&self) -> u64 {
        self.shared.size()
    }

    /// The bytes of the texture's host data at its resolution scale.
    pub(super) fn host_bytes(&self) -> u64 {
        let size = crate::texture_upload::converted_size(self.shared.layout(), self.conversion);
        let scale = f64::from(self.scale_factor);
        (size as f64 * scale * scale) as u64
    }

    pub(crate) fn layer_size(&self) -> u64 {
        self.shared.layout().layer_stride() as u64
    }

    pub(crate) fn range(&self) -> &MultiRange {
        &self.range
    }

    pub(crate) fn group(&self) -> Option<&Arc<TextureGroup>> {
        self.group.as_ref()
    }

    pub(crate) fn is_view(&self) -> bool {
        self.view_storage.is_some()
    }

    pub(crate) fn has_views(&self) -> bool {
        !self.views.is_empty()
    }

    pub(crate) fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    pub(crate) fn scale_mode(&self) -> TextureScaleMode {
        self.scale_mode
    }

    /// Whether the host image takes memory tile by tile.
    pub(crate) fn is_sparse_resident(&self) -> bool {
        self.shared.residency() == ImageResidency::Sparse
    }

    pub(crate) fn can_force_anisotropy(&self) -> bool {
        self.can_force_anisotropy
    }

    pub(crate) fn host_texture(&self) -> Option<&HostTexture> {
        self.host_texture.as_ref()
    }

    pub(super) fn require_host_texture(&self) -> Result<&HostTexture, TextureCacheError> {
        self.host_texture
            .as_ref()
            .ok_or(TextureCacheError::MissingHostTexture)
    }

    pub(crate) fn changed_mapping(&self) -> bool {
        self.shared.changed_mapping()
    }

    pub(crate) fn always_flush_on_overlap(&self) -> bool {
        self.always_flush_on_overlap
    }

    pub(crate) fn had_pool_owner(&self) -> bool {
        self.had_pool_owner
    }

    pub(crate) fn invalidated_sequence(&self) -> i32 {
        self.shared.invalidated_sequence()
    }

    pub(crate) fn has_one_reference(&self) -> bool {
        self.reference_count == 1
    }

    /// Publishes what flushes on other threads read of the texture.
    fn publish_flush_state(&self) {
        // A retired 1x flush texture is dropped here, outside the lock.
        drop(self.shared.publish_flush_state(
            &self.info,
            self.conversion,
            self.host_texture.as_ref(),
            self.scale_factor,
        ));
    }

    /// Sets the host texture of a texture that has none yet.
    fn set_initial_host_texture(&mut self, host: HostTexture) {
        self.host_texture = Some(host);
        self.publish_flush_state();
    }

    fn replace_host_texture(&mut self, host_texture: Option<HostTexture>) {
        self.current_data = None;
        let retired = (
            std::mem::replace(&mut self.host_texture, host_texture),
            self.array_view.take(),
            std::mem::take(&mut self.storage_views),
            self.draw_view.take(),
            self.set_host_texture.take(),
        );
        self.publish_flush_state();
        self.shared.invalidate();
        // Final drops publish native releases through the GAL stream.
        drop(retired);
    }

    fn set_info(&mut self, info: TextureInfo) -> Result<(), TextureCacheError> {
        let (_, conversion) =
            host::host_format(self.shared.context(), &info, self.shared.residency())?;
        self.can_force_anisotropy = can_force_anisotropy(&info);
        self.conversion = conversion;
        self.info = info;
        self.publish_flush_state();
        Ok(())
    }

    pub(crate) fn is_exact_match(
        &self,
        info: &TextureInfo,
        flags: TextureSearchFlags,
    ) -> TextureMatchQuality {
        exact_match(&self.info, info, flags)
    }

    /// Returns view compatibility and the view's first layer and level.
    pub(crate) fn is_view_compatible(
        &self,
        info: &TextureInfo,
        range: &MultiRange,
        exact_size: bool,
        layer_size: u64,
        flags: TextureSearchFlags,
    ) -> (TextureViewCompatibility, i32, i32) {
        use TextureViewCompatibility as C;
        let own = &self.info;
        let device = self.shared.context().renderer.device();
        let mut result = compatibility::propagate_view_compatibility(
            C::Full,
            compatibility::view_format_compatible(device, own, info, flags),
        );
        if result != C::Incompatible {
            result = compatibility::propagate_view_compatibility(
                result,
                compatibility::view_target_compatible(device, own, info),
            );
            let both_ms = compatibility::is_multisample(own.target)
                && compatibility::is_multisample(info.target);
            if both_ms
                && (own.samples_in_x != info.samples_in_x || own.samples_in_y != info.samples_in_y)
            {
                result = C::Incompatible;
            }
        }
        if result == C::Incompatible {
            return (C::Incompatible, 0, 0);
        }
        let Some((first_layer, first_level)) = self
            .range
            .find_offset(range)
            .and_then(|offset| self.shared.layout().find_subresource(offset as usize))
            .map(|(layer, level)| (layer as i32, level as i32))
        else {
            return (C::LayoutIncompatible, 0, 0);
        };
        if !compatibility::view_layout_compatible(own, info, first_level)
            || (info.slices() > 1 && self.layer_size() != layer_size)
        {
            return (C::LayoutIncompatible, first_layer, first_level);
        }
        result = compatibility::propagate_view_compatibility(
            result,
            compatibility::view_size_matches(own, info, exact_size, first_level),
        );
        result = compatibility::propagate_view_compatibility(
            result,
            compatibility::view_sub_images_in_bounds(own, info, first_layer, first_level),
        );
        (result, first_layer, first_level)
    }

    pub(crate) fn data_overlaps(
        &self,
        texture: &Texture,
        compatibility: TextureViewCompatibility,
    ) -> bool {
        let (own, other) = (&self.info, &texture.info);
        if compatibility == TextureViewCompatibility::LayoutIncompatible
            && own.gob_blocks_z > 1
            && own.gob_blocks_z == other.gob_blocks_z
        {
            // Slices of layout compatible 3D textures interleave.
            return false;
        }
        let (range, other_range) = (&self.range, &texture.range);
        let (layout, other_layout) = (self.shared.layout(), texture.shared.layout());
        if other_layout.subresource_count() == 1 && layout.subresource_count() == 1 {
            return range.overlaps_with(other_range);
        }
        let other_regions: Vec<_> = other_layout
            .regions()
            .map(|region| other_range.slice(region.start as u64, region.len() as u64))
            .collect();
        layout.regions().any(|region| {
            let region = range.slice(region.start as u64, region.len() as u64);
            other_regions
                .iter()
                .any(|other| region.overlaps_with(other))
        })
    }

    fn create_view_of(
        &self,
        host: &HostTexture,
        info: ViewInfo,
        format: jinnxd_vulkan::Format,
    ) -> Result<HostTexture, TextureCacheError> {
        Ok(self
            .shared
            .context()
            .renderer
            .create_texture_view_with_format(host.texture().clone(), info, format)?)
    }

    /// Selects the host texture for a binding of `target` into `bound`,
    /// creating one array view of another target with the same dimensions.
    /// True when `bound` changed; a
    /// selection `bound` already holds is not cloned.
    pub(crate) fn select_target_texture(
        &mut self,
        target: TextureTarget,
        bound: &mut Option<HostTexture>,
    ) -> Result<bool, TextureCacheError> {
        if target == self.info.target {
            return Ok(select(bound, self.host_texture.as_ref()));
        }
        if let Some((view_target, view)) = &self.array_view {
            return Ok(select(bound, (*view_target == target).then_some(view)));
        }
        let Some(host) = &self.host_texture else {
            return Ok(select(bound, None));
        };
        let Some(info) = sampled_view_info(self.info.target, target, host.info()) else {
            return Ok(select(bound, None));
        };
        let view = self.create_view_of(host, info, host.format())?;
        let changed = select(bound, Some(&view));
        self.array_view = Some((target, view));
        Ok(changed)
    }

    /// The host texture of a storage image binding of `target`, read and
    /// written as `format`, into the binding slot `bound` as
    /// [`select_target_texture`](Self::select_target_texture). Identity
    /// components and color aspect, as images take no swizzle.
    pub(crate) fn select_storage_texture(
        &mut self,
        target: TextureTarget,
        format: Option<jinnxd_vulkan::Format>,
        bound: &mut Option<HostTexture>,
    ) -> Result<bool, TextureCacheError> {
        use ash::vk;
        let Some(host) = &self.host_texture else {
            return Ok(select(bound, None));
        };
        let format = format.unwrap_or_else(|| host.format());
        if let Some(view) = self.storage_views.get(&(target, format)) {
            return Ok(select(bound, Some(view)));
        }
        let (kind, layers) = if target == self.info.target {
            (
                host.info().kind,
                host.info().layers.end - host.info().layers.start,
            )
        } else if let Some(projection) = target_projection(self.info.target, target) {
            projection
        } else {
            return Ok(select(bound, None));
        };
        if !host
            .texture_info()
            .image
            .usage
            .contains(vk::ImageUsageFlags::STORAGE)
            || self.info.format.format.is_depth_or_stencil()
            || !self
                .shared
                .context()
                .renderer
                .device()
                .formats()
                .optimal(vk::FormatFeatureFlags::STORAGE_IMAGE, &[format])
        {
            log::error!(target: "Gpu",
                "Cannot bind storage image: guest format {:?}, native format {:?}, view format {:?}, usage {:?}, guest target {:?}, shader target {:?}, extent {:?}, samples {:?}",
                self.info.format.format, host.texture_info().image.format, format,
                host.texture_info().image.usage, self.info.target, target,
                host.texture_info().image.extent, host.texture_info().image.samples);
            return Err(TextureCacheError::Unsupported(
                "storage image native usage/format",
            ));
        }
        let view = self.create_view_of(
            host,
            ViewInfo {
                kind,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: host.info().mips.clone(),
                layers: host.info().layers.start..host.info().layers.start + layers,
                components: vk::ComponentMapping::default(),
            },
            format,
        )?;
        let changed = select(bound, Some(&view));
        self.storage_views.insert((target, format), view);
        Ok(changed)
    }

    /// The host view of draws and copies: every
    /// depth/stencil plane and identity components, independently of the
    /// aspect and swizzle a binding samples.
    pub(crate) fn draw_texture(&mut self) -> Result<HostTexture, TextureCacheError> {
        let host = self.require_host_texture()?;
        let format = self.info.format.format;
        let mut view = host.info().clone();
        if format.is_depth_or_stencil() {
            view.aspect = crate::texture_depth_stencil::guest_aspect(format, None);
        }
        let components = host.info().components;
        let identity = {
            use ash::vk::ComponentSwizzle as S;
            [
                (components.r, S::R),
                (components.g, S::G),
                (components.b, S::B),
                (components.a, S::A),
            ]
            .into_iter()
            .all(|(component, own)| component == S::IDENTITY || component == own)
        };
        if identity && view.aspect == host.info().aspect {
            return Ok(host.clone());
        }
        if let Some(draw) = &self.draw_view {
            return Ok(draw.clone());
        }
        view.components = ash::vk::ComponentMapping::default();
        let draw = self.create_view_of(host, view, host.format())?;
        self.draw_view = Some(draw.clone());
        Ok(draw)
    }

    /// Host-layout data for a rectangle of the first layer and level.
    fn set_host_data(
        &self,
        data: UploadBytes,
        offset: [u32; 2],
        extent: [u32; 2],
        row_length: u32,
    ) -> Result<(), TextureCacheError> {
        let view = self.require_host_texture()?;
        let renderer = &self.shared.context().renderer;
        let level = view.info().mips.start;
        let layer = view.info().layers.start;
        let plane = |aspect| {
            renderer.create_texture_view_with_format(
                view.texture().clone(),
                ViewInfo {
                    kind: ash::vk::ImageViewType::TYPE_2D,
                    mips: level..level + 1,
                    layers: layer..layer + 1,
                    aspect,
                    components: ash::vk::ComponentMapping::default(),
                },
                view.format(),
            )
        };
        let offset = [offset[0], offset[1], 0];
        let extent = [extent[0], extent[1], 1];
        if let Conversion::DepthStencil(mode) = self.conversion {
            for (aspect, bytes) in crate::texture_depth_stencil::upload_planes(&data, mode)?
                .into_iter()
                .flatten()
            {
                renderer.set_texture_data_region(
                    plane(aspect)?.id(),
                    bytes,
                    offset,
                    extent,
                    row_length,
                )?;
            }
        } else {
            let aspect = if self.info.format.format.is_depth_or_stencil() {
                crate::texture_depth_stencil::guest_aspect(self.info.format.format, None)
            } else {
                ash::vk::ImageAspectFlags::COLOR
            };
            renderer.set_texture_data_region(
                plane(aspect)?.id(),
                data,
                offset,
                extent,
                row_length,
            )?;
        }
        Ok(())
    }

    /// Releases the host textures of a texture leaving the cache.
    fn dispose(&mut self) {
        self.replace_host_texture(None);
        if let Some(view) = self.shared.texel_view() {
            view.clear();
        }
    }
}

/// The texture operations of the GPU thread.
impl TextureCache {
    /// A new texture at `(first_layer, first_level)` of its storage, at
    /// `(scale_factor, scale_mode)`.
    fn insert_texture(
        &mut self,
        info: TextureInfo,
        layout: Arc<TextureLayout>,
        range: MultiRange,
        position: (i32, i32),
        (scale, residency): ((f32, TextureScaleMode), ImageResidency),
    ) -> Result<TextureId, TextureCacheError> {
        let (_, conversion) = host::host_format(self.context(), &info, residency)?;
        let context = self.context().clone();
        Ok(self.arena.insert(|id| {
            let shared = Arc::new(TextureShared::new(
                id,
                &context,
                layout,
                range.clone(),
                (&info, conversion, scale.0),
                residency,
            ));
            Texture::new(shared, info, conversion, range, position, scale)
        }))
    }

    /// A storage texture, loaded at scale 1x, whose host image has
    /// `residency`. A sparse-resident one is never scaled.
    pub(crate) fn new_texture(
        &mut self,
        info: TextureInfo,
        layout: Arc<TextureLayout>,
        range: MultiRange,
        (scale_mode, residency): (TextureScaleMode, ImageResidency),
    ) -> Result<TextureId, TextureCacheError> {
        let tiles = match residency {
            ImageResidency::Full => None,
            ImageResidency::Sparse => Some(Box::new(super::texture_tiles::TileResidency::new(
                info.gpu_address,
                layout.guest_size() as u64,
                &range,
            )?)),
        };
        let scale_mode = if tiles.is_some() {
            TextureScaleMode::Blacklisted
        } else {
            scale_mode
        };
        let sparse = tiles.is_some();
        let texture =
            self.insert_texture(info, layout, range, (0, 0), ((1.0, scale_mode), residency))?;
        self.texture_mut(texture)?.tiles = tiles;
        if sparse && !self.sparse.contains(&texture) {
            self.sparse.push(texture);
        }
        Ok(texture)
    }

    fn view_storage(&self, texture: TextureId) -> Result<TextureId, TextureCacheError> {
        Ok(self.texture(texture)?.view_storage.unwrap_or(texture))
    }

    /// A view only records that it has data; a storage texture creates its
    /// host texture and loads its data when asked.
    pub(crate) fn initialize_data(
        &mut self,
        texture: TextureId,
        is_view: bool,
        with_data: bool,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture_mut(texture)?;
        if entry.is_buffer() {
            // Its data is the buffer cache's; bindings take the buffer range
            // of the texture's memory as storage.
            entry.has_data = true;
            return Ok(());
        }
        let group = entry.group.clone();
        let with_data = with_data
            || match group {
                Some(group) => self.flush_incompatible_overlaps_if_needed(&group)?,
                None => false,
            };
        if with_data {
            debug_assert!(!is_view);
            let entry = self.texture_mut(texture)?;
            let host = host::create_texture(
                entry.shared.context(),
                &entry.info,
                entry.shared.layout(),
                (entry.scale_factor, entry.shared.residency()),
            )?;
            entry.set_initial_host_texture(host);
            self.synchronize_memory(texture, owner)?;
            if self.texture(texture)?.scale_mode == TextureScaleMode::Scaled {
                self.set_scale(texture, self.context().res_scale())?;
            }
        } else {
            self.texture_mut(texture)?.has_data = true;
            if !is_view {
                // The texture is not loaded at its next synchronization.
                self.check_modified(texture, true)?;
                let res_scale = self.context().res_scale();
                let entry = self.texture_mut(texture)?;
                if entry.scale_mode == TextureScaleMode::Scaled {
                    // Without data there is nothing to scale up.
                    entry.scale_factor = res_scale;
                }
                let host = host::create_texture(
                    entry.shared.context(),
                    &entry.info,
                    entry.shared.layout(),
                    (entry.scale_factor, entry.shared.residency()),
                )?;
                entry.set_initial_host_texture(host);
            }
        }
        Ok(())
    }

    pub(crate) fn initialize_group(
        &mut self,
        texture: TextureId,
        has_layer_views: bool,
        has_mip_views: bool,
        incompatible_overlaps: Vec<TextureIncompatibleOverlap>,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture_mut(texture)?;
        let (group, state) = TextureGroup::new(
            &entry.shared,
            &entry.info,
            entry.shared.layout(),
            incompatible_overlaps,
        );
        entry.shared.set_group(Some(group.clone()));
        entry.group = Some(group.clone());
        entry.group_state = Some(state);
        self.initialize_group_handles(&group, has_layer_views, has_mip_views)
    }

    /// Creates a view of `parent` at `first_layer` and
    /// `first_level`, relative to it.
    pub(crate) fn create_view(
        &mut self,
        parent: TextureId,
        info: TextureInfo,
        layout: Arc<TextureLayout>,
        range: MultiRange,
        (first_layer, first_level): (i32, i32),
    ) -> Result<TextureId, TextureCacheError> {
        let entry = self.texture(parent)?;
        let host = host::create_view(
            self.context(),
            entry.require_host_texture()?,
            &entry.info,
            &info,
            first_layer,
            first_level,
        )?;
        let position = (
            entry.first_layer + first_layer,
            entry.first_level + first_level,
        );
        let scale = (entry.scale_factor, entry.scale_mode);
        let view =
            self.insert_texture(info, layout, range, position, (scale, ImageResidency::Full))?;
        let entry = self.texture_mut(view)?;
        entry.has_data = true;
        entry.set_initial_host_texture(host);
        let storage = self.view_storage(parent)?;
        self.add_view(storage, view)?;
        Ok(view)
    }

    fn add_view(&mut self, storage: TextureId, view: TextureId) -> Result<(), TextureCacheError> {
        let entry = self.texture_mut(storage)?;
        entry.reference_count += 1;
        entry.views.push(view);
        let group = entry.group.clone();
        self.texture_mut(view)?.view_storage = Some(storage);
        let group = group.ok_or(TextureCacheError::MissingGroup)?;
        self.add_group_view(&group, view)?;
        if let Some(old) = self.texture(view)?.group.clone()
            && !Arc::ptr_eq(&old, &group)
            && old.is_storage(view)
        {
            // The view's own group is no longer used.
            self.inherit_group(&group, &old)?;
            let state = self.texture_mut(view)?.group_state.take();
            self.dispose_group(&old, state)?;
        }
        let entry = self.texture_mut(view)?;
        entry.shared.set_group(Some(group.clone()));
        entry.group = Some(group);
        Ok(())
    }

    fn remove_view(
        &mut self,
        storage: TextureId,
        view: TextureId,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture_mut(storage)?;
        if let Some(index) = entry.views.iter().position(|other| *other == view) {
            entry.views.remove(index);
        }
        if let Some(group) = entry.group.clone() {
            self.remove_group_view(&group, view);
        }
        self.texture_mut(view)?.view_storage = None;
        self.decrement_reference_count(storage)?;
        Ok(())
    }

    /// Replaces the guest memory range; the caller holds the range list's write lock.
    pub(super) fn replace_range(
        &mut self,
        texture: TextureId,
        range: MultiRange,
    ) -> Result<(), TextureCacheError> {
        self.release_changed_tiles(texture, &range)?;
        let entry = self.texture_mut(texture)?;
        entry.shared.set_range(range.clone());
        if let Some(tiles) = entry.tiles.as_deref_mut() {
            tiles.memory = super::sparse_blocks::MemoryIndex::new(&range);
        }
        entry.range = range;
        let group = entry.group.clone().ok_or(TextureCacheError::MissingGroup)?;
        self.group_range_changed(&group)
    }

    /// Copy dependencies between `texture` at `(layer, level)` and
    /// `contained`.
    pub(crate) fn create_copy_dependency(
        &mut self,
        texture: TextureId,
        contained: TextureId,
        (layer, level): (i32, i32),
        copy_to: bool,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture(texture)?;
        let group = entry.group.clone().ok_or(TextureCacheError::MissingGroup)?;
        let (first_layer, first_level) = (entry.first_layer, entry.first_level);
        if self
            .texture(contained)?
            .group
            .as_ref()
            .is_some_and(|other| Arc::ptr_eq(other, &group))
        {
            return Ok(());
        }
        self.create_group_texture_copy_dependency(
            &group,
            contained,
            (first_layer + layer, first_level + level),
            copy_to,
            owner,
        )
    }

    fn allow_scaled_set_data(&mut self, texture: TextureId) -> Result<bool, TextureCacheError> {
        let entry = self.texture_mut(texture)?;
        entry.scaled_set_score += SCALED_SET_WEIGHT;
        if entry.scaled_set_score >= SCALED_SET_THRESHOLD {
            self.blacklist_scale(texture)?;
            return Ok(false);
        }
        Ok(true)
    }

    pub(crate) fn blacklist_scale(&mut self, texture: TextureId) -> Result<(), TextureCacheError> {
        self.texture_mut(texture)?.scale_mode = TextureScaleMode::Blacklisted;
        self.set_scale(texture, 1.0)
    }

    pub(crate) fn propagate_scale(
        &mut self,
        texture: TextureId,
        other: TextureId,
    ) -> Result<(), TextureCacheError> {
        let (own, others) = (self.texture(texture)?, self.texture(other)?);
        if others.scale_mode == TextureScaleMode::Blacklisted
            || own.scale_mode == TextureScaleMode::Blacklisted
        {
            self.blacklist_scale(texture)?;
            self.blacklist_scale(other)?;
        } else {
            // The configured scale is preferred, otherwise the larger one.
            let target = self.context().res_scale();
            let (own, others) = (own.scale_factor, others.scale_factor);
            let shared = if own == target || others == target {
                target
            } else {
                own.max(others)
            };
            self.set_scale(texture, shared)?;
            self.set_scale(other, shared)?;
        }
        Ok(())
    }

    fn scaled_host_texture(
        &self,
        texture: TextureId,
        scale: f32,
        copy: bool,
        storage: Option<HostTexture>,
    ) -> Result<HostTexture, TextureCacheError> {
        let entry = self.texture(texture)?;
        scaled_host_texture(
            &mut &self.context().renderer,
            self.context(),
            entry.shared.layout(),
            (&entry.info, entry.host_texture.as_ref()),
            scale,
            copy,
            storage,
        )
    }

    pub(crate) fn set_scale(
        &mut self,
        texture: TextureId,
        scale: f32,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture(texture)?;
        let unscaled = entry.scale_mode == TextureScaleMode::Blacklisted
            || (entry.scale_mode == TextureScaleMode::Undesired && scale == 1.0);
        let mode = if unscaled {
            entry.scale_mode
        } else {
            TextureScaleMode::Scaled
        };
        if let Some(storage) = entry.view_storage {
            self.texture_mut(storage)?.scale_mode = mode;
            return self.set_scale(storage, scale);
        }
        if entry.scale_factor != scale {
            log::debug!(
                target: "Gpu",
                "Rescaling {}x{} {:?} to ({} to {scale}). ",
                entry.info.width,
                entry.info.height,
                entry.info.format.format,
                entry.scale_factor,
            );
            let new_storage = self.scaled_host_texture(texture, scale, true, None)?;
            let entry = self.texture_mut(texture)?;
            entry.scale_factor = scale;
            entry.replace_host_texture(Some(new_storage));
            // Every view is recreated on the new storage.
            let entry = self.texture(texture)?;
            if let Some(host) = entry.host_texture.clone() {
                let (views, own_info) = (entry.views.clone(), entry.info.clone());
                let (first_layer, first_level) = (entry.first_layer, entry.first_level);
                for view in views {
                    let view_entry = self.texture(view)?;
                    let new_view = host::create_view(
                        self.context(),
                        &host,
                        &own_info,
                        &view_entry.info,
                        view_entry.first_layer - first_layer,
                        view_entry.first_level - first_level,
                    )?;
                    let view_entry = self.texture_mut(view)?;
                    view_entry.scale_factor = scale;
                    view_entry.replace_host_texture(Some(new_view));
                    view_entry.scale_mode = mode;
                }
            }
        }
        let entry = self.texture_mut(texture)?;
        if entry.scale_mode == mode {
            return Ok(());
        }
        entry.scale_mode = mode;
        for view in entry.views.clone() {
            self.texture_mut(view)?.scale_mode = mode;
        }
        Ok(())
    }

    /// Loads the data the CPU changed since the last synchronization.
    pub(crate) fn synchronize_memory(
        &mut self,
        texture: TextureId,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture(texture)?;
        if entry.is_buffer() || !entry.shared.take_dirty() {
            return Ok(());
        }
        if entry.tiles.is_some() {
            return self.synchronize_tiles(texture);
        }
        if entry.has_data {
            self.synchronize_group_memory(texture, owner)
        } else {
            self.check_modified(texture, true)?;
            self.synchronize_full(texture)
        }
    }

    /// Loads all of the texture's data.
    pub(super) fn synchronize_full(&mut self, texture: TextureId) -> Result<(), TextureCacheError> {
        let context = self.context().clone();
        let entry = self.texture_mut(texture)?;
        let data = super::read_range(&context, &entry.range)?;
        // Decoding ASTC on the CPU is slow; data that did not change is not
        // decoded again.
        if entry.conversion.is_astc() {
            if entry.update_count < BYTE_COMPARISON_SWITCH_THRESHOLD {
                entry.update_count += 1;
            } else {
                if entry.current_data.as_deref() == Some(data.as_slice()) {
                    return Ok(());
                }
                entry.current_data = Some(data.clone());
            }
        }
        let host = if entry.scale_factor != 1.0 && self.allow_scaled_set_data(texture)? {
            // The data is loaded at 1x scale, then scaled up.
            let set = self.texture(texture)?.set_host_texture.clone();
            let set = self.scaled_host_texture(texture, 1.0, false, set)?;
            self.texture_mut(texture)?.set_host_texture = Some(set.clone());
            Some(set)
        } else {
            None
        };
        // The entry is borrowed from the arena beside the conversion cache.
        let entry = self
            .arena
            .get(texture)
            .ok_or(TextureCacheError::ReleasedTexture)?;
        let target = match &host {
            Some(set) => set,
            None => entry.require_host_texture()?,
        };
        let multisample = compatibility::is_multisample(entry.info.target);
        // Host multisample images take no buffer uploads.
        if !multisample || target.texture_info().image.samples == ash::vk::SampleCountFlags::TYPE_1
        {
            let renderer = &context.renderer;
            crate::texture_upload::upload(
                renderer.device(),
                crate::texture_upload::UploadTarget::of(target),
                (
                    entry.shared.layout(),
                    entry.conversion,
                    context.astc_converter(),
                ),
                &data,
                multisample,
                Some((renderer, &mut self.conversions)),
            )?
            .publish(renderer, target.texture())?;
        }
        if let Some(set) = &host
            && let Some(host) = &entry.host_texture
        {
            host_copy::copy_scaled(&context, set, host)?;
        }
        self.texture_mut(texture)?.has_data = true;
        Ok(())
    }

    /// Uploads host-layout data for the whole texture.
    pub(crate) fn set_data(
        &mut self,
        texture: TextureId,
        data: UploadBytes,
        row_length: u32,
    ) -> Result<(), TextureCacheError> {
        self.blacklist_scale(texture)?;
        self.check_modified(texture, true)?;
        let entry = self.texture(texture)?;
        let extent = [entry.info.width as u32, entry.info.height as u32];
        self.prepare_write(texture, WrittenTexels::Rectangle([0, 0], extent))?;
        let entry = self.texture_mut(texture)?;
        entry.always_flush_on_overlap = true;
        entry.set_host_data(data, [0, 0], extent, row_length)?;
        entry.has_data = true;
        Ok(())
    }

    /// Uploads host-layout data for a rectangle
    /// of the first layer and level.
    pub(crate) fn set_data_region(
        &mut self,
        texture: TextureId,
        data: UploadBytes,
        offset: [u32; 2],
        extent: [u32; 2],
        row_length: u32,
    ) -> Result<(), TextureCacheError> {
        self.blacklist_scale(texture)?;
        self.prepare_write(texture, WrittenTexels::Rectangle(offset, extent))?;
        let entry = self.texture_mut(texture)?;
        entry.set_host_data(data, offset, extent, row_length)?;
        entry.current_data = None;
        entry.has_data = true;
        Ok(())
    }

    /// Converts and uploads one slice of guest data starting at texture byte
    /// `guest_offset`.
    pub(crate) fn set_data_slice_from_guest(
        &mut self,
        texture: TextureId,
        guest: &[u8],
        guest_offset: usize,
        layer: i32,
        level: i32,
    ) -> Result<(), TextureCacheError> {
        self.blacklist_scale(texture)?;
        let entry = self.texture_mut(texture)?;
        let view = entry.require_host_texture()?;
        let multisample = compatibility::is_multisample(entry.info.target);
        if !multisample || view.texture_info().image.samples == ash::vk::SampleCountFlags::TYPE_1 {
            let context = entry.shared.context();
            let renderer = &context.renderer;
            crate::texture_upload::upload_slice(
                renderer.device(),
                crate::texture_upload::UploadTarget::of(view),
                (
                    entry.shared.layout(),
                    entry.conversion,
                    context.astc_converter(),
                ),
                (layer as u32, level as u32),
                (guest_offset, guest),
                multisample,
            )?
            .publish(renderer, view.texture())?;
        }
        entry.current_data = None;
        entry.has_data = true;
        Ok(())
    }

    /// Writes the GPU-modified data back to guest
    /// memory. True when data was flushed.
    pub(crate) fn flush_modified(
        &mut self,
        texture: TextureId,
        tracked: bool,
    ) -> Result<bool, TextureCacheError> {
        let device = self.context().renderer.device();
        if !compatibility::can_texture_flush(device, &self.texture(texture)?.info) {
            return Ok(false);
        }
        self.flush_group_modified(texture, tracked)
    }

    /// Writes all of the texture's data back to guest memory.
    pub(crate) fn flush(
        &mut self,
        texture: TextureId,
        tracked: bool,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture(texture)?;
        if !compatibility::can_texture_flush(self.context().renderer.device(), &entry.info) {
            return Ok(());
        }
        let context = self.context().clone();
        let (range, layout) = (entry.range.clone(), entry.shared.layout().clone());
        let sparse = entry.shared.sparse_writeback(0);
        super::writeback_range(&context, (&range, sparse), tracked, |region| {
            self.texture_data_from_gpu(texture, tracked, None, |host| {
                layout.swizzle(host, region).map_err(Into::into)
            })
        })
    }

    /// Reads the host texture (all of it, or the `selection` slice), in the
    /// host layout of the texture. A scaled texture is read at 1x,
    /// blacklisting it when `blacklist` is set.
    fn texture_data_from_gpu(
        &mut self,
        texture: TextureId,
        blacklist: bool,
        selection: Option<[u32; 2]>,
        convert: impl FnOnce(&[u8]) -> Result<(), TextureCacheError>,
    ) -> Result<(), TextureCacheError> {
        if blacklist {
            self.blacklist_scale(texture)?;
            return self.read_host_texture(texture, selection, convert);
        }
        let scale = self.texture(texture)?.scale_factor;
        if scale != 1.0 {
            self.set_scale(texture, 1.0)?;
            let result = self.read_host_texture(texture, selection, convert);
            self.set_scale(texture, scale)?;
            result
        } else {
            self.read_host_texture(texture, selection, convert)
        }
    }

    fn read_host_texture(
        &self,
        texture: TextureId,
        selection: Option<[u32; 2]>,
        convert: impl FnOnce(&[u8]) -> Result<(), TextureCacheError>,
    ) -> Result<(), TextureCacheError> {
        let host = self.texture(texture)?.require_host_texture()?;
        self.context()
            .renderer
            .with_texture_data(host, selection, convert)
            .map_err(TextureCacheError::from)?
    }

    /// Writes one slice into `region`, which
    /// holds the guest bytes from texture byte `region_offset`.
    pub(super) fn texture_data_slice_from_gpu(
        &mut self,
        texture: TextureId,
        (region, region_offset): (&mut [u8], usize),
        (layer, level): (i32, i32),
        blacklist: bool,
    ) -> Result<(), TextureCacheError> {
        let shared = self.texture(texture)?.shared.clone();
        self.texture_data_from_gpu(
            texture,
            blacklist,
            Some([layer as u32, level as u32]),
            |host| shared.convert_slice_to_guest(region, region_offset, layer, level, host),
        )
    }

    /// Makes `texture` a view of `parent` with the
    /// given host texture.
    pub(crate) fn replace_view(
        &mut self,
        texture: TextureId,
        parent: TextureId,
        info: TextureInfo,
        host_texture: HostTexture,
        (first_layer, first_level): (i32, i32),
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        self.texture_mut(texture)?.reference_count += 1;
        let parent_storage = self.view_storage(parent)?;
        self.synchronize_memory(parent_storage, owner)?;
        // The views of this texture move to the new parent.
        let views = self.texture(texture)?.views.clone();
        let parent_entry = self.texture(parent)?;
        if let Some(parent_host) = parent_entry.host_texture.clone() {
            let parent_info = parent_entry.info.clone();
            for view in views {
                let entry = self.texture(view)?;
                let position = (
                    entry.first_layer + first_layer,
                    entry.first_level + first_level,
                );
                let view_info = entry.info.clone();
                let new_view = host::create_view(
                    self.context(),
                    &parent_host,
                    &parent_info,
                    &view_info,
                    position.0,
                    position.1,
                )?;
                self.replace_view(view, parent, view_info, new_view, position, owner)?;
            }
        }
        self.texture_mut(texture)?
            .replace_host_texture(Some(host_texture));
        if let Some(storage) = self.texture(texture)?.view_storage {
            self.remove_view(storage, texture)?;
        }
        let parent_entry = self.texture(parent)?;
        let position = (
            parent_entry.first_layer + first_layer,
            parent_entry.first_level + first_level,
        );
        let entry = self.texture_mut(texture)?;
        (entry.first_layer, entry.first_level) = position;
        let parent_storage = self.view_storage(parent)?;
        self.add_view(parent_storage, texture)?;
        self.texture_mut(texture)?.set_info(info)?;
        self.decrement_reference_count(texture)?;
        Ok(())
    }

    pub(crate) fn signal_modified(
        &mut self,
        texture: TextureId,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture_mut(texture)?;
        entry.scaled_set_score = (entry.scaled_set_score - 1).max(0);
        let group = entry
            .group
            .as_ref()
            .ok_or(TextureCacheError::MissingGroup)?;
        if entry.shared.modified_stale() || group.has_copy_dependencies() {
            entry.shared.clear_modified_stale();
            self.signal_group_modified(texture, None, owner)?;
        }
        self.lift(texture, owner)
    }

    /// Updates modification tracking and binding references, returning true
    /// when a tracking handle requests a host sync.
    pub(crate) fn signal_modifying(
        &mut self,
        texture: TextureId,
        bound: bool,
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<bool, TextureCacheError> {
        if bound {
            self.prepare_write(texture, WrittenTexels::FirstLevel)?;
        }
        let entry = self.texture_mut(texture)?;
        if bound {
            entry.scaled_set_score = (entry.scaled_set_score - 1).max(0);
        }
        let group = entry
            .group
            .as_ref()
            .ok_or(TextureCacheError::MissingGroup)?;
        let mut force_sync = false;
        if entry.shared.modified_stale()
            || group.has_copy_dependencies()
            || group.has_flush_buffer()
        {
            entry.shared.clear_modified_stale();
            force_sync = self.signal_group_modified(texture, Some(bound), owner)?;
        }
        self.lift(texture, owner)?;
        if bound {
            self.texture_mut(texture)?.reference_count += 1;
        } else {
            self.decrement_reference_count(texture)?;
        }
        Ok(force_sync)
    }

    pub(crate) fn increment_reference_count(
        &mut self,
        texture: TextureId,
    ) -> Result<(), TextureCacheError> {
        self.texture_mut(texture)?.reference_count += 1;
        Ok(())
    }

    /// Adds a pool owner and reference, ending any released entry.
    pub(crate) fn increment_pool_reference(
        &mut self,
        texture: TextureId,
        owner: TexturePoolOwner,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture_mut(texture)?;
        entry.had_pool_owner = true;
        entry.shared.add_pool_owner(owner);
        entry.reference_count += 1;
        self.remove_released(texture)
    }

    /// Releases a reference and returns true when none remain.
    pub(crate) fn decrement_reference_count(
        &mut self,
        texture: TextureId,
    ) -> Result<bool, TextureCacheError> {
        let entry = self.texture_mut(texture)?;
        entry.reference_count -= 1;
        let count = entry.reference_count;
        if count == 0 {
            if let Some(storage) = entry.view_storage {
                self.remove_view(storage, texture)?;
            }
            self.remove_texture_from_cache(texture);
        }
        debug_assert!(count >= 0);
        self.delete_if_not_used(texture)?;
        Ok(count <= 0)
    }

    /// Releases the reference held by entry `id` of `pool`.
    pub(crate) fn decrement_pool_reference(
        &mut self,
        texture: TextureId,
        pool: &Arc<TexturePoolItems>,
        id: i32,
    ) -> Result<bool, TextureCacheError> {
        let entry = self.texture(texture)?;
        let references = entry.shared.remove_pool_owners(pool, id);
        if references == 0 {
            // The reference was already removed.
            return Ok(entry.reference_count <= 0);
        }
        debug_assert_eq!(references, 1);
        self.decrement_reference_count(texture)
    }

    pub(crate) fn remove_from_pools(
        &mut self,
        texture: TextureId,
    ) -> Result<(), TextureCacheError> {
        let owners = self.texture(texture)?.shared.take_pool_owners();
        for owner in owners {
            if let Some(pool) = owner.pool.upgrade() {
                pool.force_remove(self, texture, owner.id)?;
            }
        }
        self.remove_released(texture)?;
        self.texture(texture)?.shared.invalidate();
        Ok(())
    }

    /// A texture without references and views
    /// leaves the arena and releases its host textures and group.
    fn delete_if_not_used(&mut self, texture: TextureId) -> Result<(), TextureCacheError> {
        let entry = self.texture(texture)?;
        if entry.reference_count == 0
            && entry.views.is_empty()
            && let Some(entry) = self.arena.remove(texture)
        {
            self.dispose_texture(entry)?;
        }
        Ok(())
    }

    /// Releases the host resources of a texture taken out of the arena.
    pub(super) fn dispose_texture(
        &mut self,
        mut texture: Texture,
    ) -> Result<(), TextureCacheError> {
        texture.dispose();
        if let Some(group) = texture.group.clone()
            && group.is_storage(texture.id())
        {
            self.dispose_group(&group, texture.group_state.take())?;
        }
        Ok(())
    }
}
