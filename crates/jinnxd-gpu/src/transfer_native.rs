use crate::{
    BufferCache, CopySurface, DepthStencilMode, DmaCopy, GpuAddressSpace, InlineUpload,
    SwizzleComponent, TextureCache, TextureFormatInfo, TextureInfo, TextureTarget, TransferError,
    TransferRelease, TransferSink, TwodBlit, TwodSurface, color_format,
    image::{Texture, TextureId, TextureSearchFlags},
};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_vulkan::gal::{GalProducer, UploadBytes};

/// Context ordering and counter releases stay with the GPU channel. The
/// transfer adapter owns memory/cache effects and never fabricates completion.
pub(crate) trait TransferOrdering {
    fn prepare_dma(&mut self) -> Result<(), TransferError>;
    fn advance_sequence(&mut self);
    fn release_semaphore(&mut self, release: TransferRelease) -> Result<(), TransferError>;
}

pub(crate) struct NativeTransferSink<'a, O: TransferOrdering> {
    pub memory: &'a RetainedProcessMemory,
    pub maps: &'a GpuAddressSpace,
    pub(crate) buffers: &'a mut BufferCache,
    pub(crate) gal: &'a mut GalProducer,
    pub(crate) textures: &'a mut TextureCache,
    pub(crate) sync: &'a crate::host_sync::SyncRegistry,
    pub ordering: &'a mut O,
    pub fast_2d_copy: bool,
}
impl<O: TransferOrdering> NativeTransferSink<'_, O> {
    /// Finds or creates a copy texture and synchronizes its guest memory.
    fn find_or_create_copy(
        &mut self,
        info: TextureInfo,
        flags: TextureSearchFlags,
        size_hint: [i32; 2],
    ) -> Result<Option<TextureId>, TransferError> {
        let texture = self.textures.find_or_create_texture(
            Some(self.maps),
            TextureSearchFlags::FOR_COPY | flags,
            info,
            Some(size_hint),
            None,
            self.sync,
        )?;
        if let Some(texture) = texture {
            self.textures.synchronize_memory(texture, self.sync)?;
        }
        Ok(texture)
    }
    /// Copies a cached texture into the DMA destination texture.
    fn copy_texture_to_texture(
        &mut self,
        source: TextureId,
        copy: &DmaCopy,
    ) -> Result<bool, TransferError> {
        self.textures.synchronize_memory(source, self.sync)?;
        let format = self.textures.texture(source)?.info().format;
        let mut surface = copy.destination.clone();
        surface.width = copy.width / u32::from(format.bytes_per_block);
        surface.height = copy.height;
        surface.depth = 1;
        let blocks = [0, 0, surface.width as i32, surface.height as i32];
        if self.write_sparse_blocks(&surface, format, blocks, (source, [0, 0]))? {
            return Ok(true);
        }
        let Some(destination) = self.find_or_create_copy(
            texture_info(&surface, format),
            TextureSearchFlags::NONE,
            [copy.width as i32, copy.height as i32],
        )?
        else {
            return Ok(false);
        };
        // A copy of a texture onto itself leaves it unchanged.
        if destination == source {
            return Ok(true);
        }
        if self.textures.texture(source)?.scale_factor()
            != self.textures.texture(destination)?.scale_factor()
        {
            self.textures.propagate_scale(destination, source)?;
        }
        let (Some(source_host), Some(destination_host)) = (
            self.textures.texture(source)?.host_texture(),
            self.textures.texture(destination)?.host_texture(),
        ) else {
            return Ok(false);
        };
        let (source_host, destination_host) = (source_host.id(), destination_host.id());
        self.textures
            .prepare_write(destination, crate::image::WrittenTexels::All)?;
        self.textures
            .context()
            .renderer
            .pipeline()
            .copy_texture(source_host, destination_host)?;
        self.textures.signal_modified(destination, self.sync)?;
        Ok(true)
    }
    fn linear_data(
        &mut self,
        surface: &CopySurface,
        width: u32,
        height: u32,
        target: &TextureInfo,
    ) -> Result<UploadBytes, TransferError> {
        let bpp = u32::from(target.format.bytes_per_block);
        let host_row = (u64::from(target.width as u32) * u64::from(bpp) + 3) & !3;
        let host_size = usize::try_from(host_row * u64::from(target.height as u32))
            .map_err(|_| TransferError::HostLimit)?;
        let mut data = vec![0; host_size];
        if surface.linear {
            let line = usize::try_from(u64::from(width) * u64::from(surface.bytes_per_pixel))
                .map_err(|_| TransferError::HostLimit)?;
            if line > host_row as usize {
                return Err(TransferError::InvalidGeometry);
            }
            for y in 0..height {
                let address = surface
                    .address
                    .wrapping_add((i64::from(y) * i64::from(surface.pitch)) as u64);
                self.read(address, &mut data[y as usize * host_row as usize..][..line])?;
            }
        } else {
            // Full texture conversion uses byte X coordinates; the remap
            // fallback shifts pixel X by the pixel size's trailing zero count.
            let layout = jinnxd_texture::SurfaceLayout::block_linear(
                surface.width * surface.bytes_per_pixel,
                surface.height,
                surface.gob_y,
                surface.gob_z,
                1,
                surface.gob,
            )?;
            let line = width as usize * surface.bytes_per_pixel as usize;
            if line > host_row as usize || height > target.height as u32 {
                return Err(TransferError::InvalidGeometry);
            }
            for y in 0..height {
                for x in (0..line).step_by(16) {
                    let count = (line - x).min(16);
                    let address = surface
                        .address
                        .wrapping_add(layout.offset(x as u32, y)? as u64);
                    let at = y as usize * host_row as usize + x;
                    self.read(address, &mut data[at..at + count])?;
                }
            }
        }
        Ok(data.into())
    }
    fn blit_native(
        &mut self,
        source: TextureId,
        destination: TextureId,
        source_region: [i32; 4],
        destination_region: [i32; 4],
        linear: bool,
    ) -> Result<(), TransferError> {
        let src = self.textures.texture_mut(source)?.draw_texture()?;
        let dst = self.textures.texture_mut(destination)?.draw_texture()?;
        let written = [
            destination_region[0].min(destination_region[2]),
            destination_region[1].min(destination_region[3]),
        ]
        .map(|n| n.max(0) as u32);
        let extent = [
            destination_region[0].abs_diff(destination_region[2]),
            destination_region[1].abs_diff(destination_region[3]),
        ];
        self.textures.prepare_write(
            destination,
            crate::image::WrittenTexels::Rectangle(written, extent),
        )?;
        let src_region = [
            [source_region[0], source_region[1]],
            [source_region[2], source_region[3]],
        ];
        let dst_region = [
            [destination_region[0], destination_region[1]],
            [destination_region[2], destination_region[3]],
        ];
        let renderer = &self.textures.context().renderer;
        if let Some((source_offset, destination_offset, extent)) =
            exact_copy((&src, source_region), (&dst, destination_region))
        {
            renderer.pipeline().copy_texture_region(
                src.id(),
                dst.id(),
                source_offset,
                destination_offset,
                extent,
            )?;
        } else {
            renderer.copy_texture_scaled(&src, &dst, src_region, dst_region, linear)?;
        }
        self.textures.signal_modified(destination, self.sync)?;
        Ok(())
    }
    /// Writes the `blocks` of `surface`, in texels of `format`, into the
    /// sparse-resident texture whose blocks they are, from `source`. False
    /// when no such texture holds them or the write cannot run on the
    /// device; the copy then takes a texture of its own.
    fn write_sparse_blocks(
        &mut self,
        surface: &CopySurface,
        format: TextureFormatInfo,
        blocks: [i32; 4],
        source: (TextureId, [u32; 2]),
    ) -> Result<bool, TransferError> {
        if format.is_compressed() {
            return Ok(false);
        }
        let Some(destination) = self.textures.find_sparse_blocks(
            self.maps,
            surface,
            u32::from(format.bytes_per_block),
            blocks,
        )?
        else {
            return Ok(false);
        };
        Ok(self
            .textures
            .write_sparse_blocks(self.maps, destination, source, self.sync)?)
    }
    fn twod_info(surface: &TwodSurface, hint: i32) -> TextureInfo {
        let mut info = texture_info(&surface.surface, color_format(surface.format));
        let bytes_per_pixel = i32::from(info.format.bytes_per_block);
        if info.is_linear {
            info.width = info.stride as i32 / bytes_per_pixel;
        }
        info.width = crate::image::texture_cache::minimum_width_in_gob(
            info.width,
            hint,
            bytes_per_pixel,
            info.is_linear,
        );
        info
    }
}
impl<O: TransferOrdering> TransferSink for NativeTransferSink<'_, O> {
    type Error = TransferError;
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), Self::Error> {
        self.maps
            .read_tracked(&self.memory.device_view(), address, output)?;
        Ok(())
    }
    fn read_untracked(&mut self, address: u64, output: &mut [u8]) -> Result<(), Self::Error> {
        self.maps
            .read_untracked(&self.memory.device_view(), address, output)?;
        Ok(())
    }
    fn write(&mut self, address: u64, input: &[u8], resource: bool) -> Result<(), Self::Error> {
        if resource {
            self.maps.write_tracked_resource(
                self.buffers.resource_writer(),
                address,
                input,
                None,
            )?;
        } else {
            self.maps
                .write(&self.memory.device_view(), address, input)?;
        }
        Ok(())
    }
    fn kind_at(&mut self, address: u64) -> Result<crate::MappingKind, Self::Error> {
        Ok(self.maps.kind_at(address)?)
    }
    fn prepare_dma(&mut self) -> Result<(), Self::Error> {
        self.ordering.prepare_dma()
    }
    fn advance_sequence(&mut self) {
        self.ordering.advance_sequence();
    }
    fn semaphore(&mut self, release: TransferRelease) -> Result<(), Self::Error> {
        self.buffers.apply_address_writes(self.gal)?;
        self.ordering.release_semaphore(release)
    }
    fn copy_buffer(
        &mut self,
        source: u64,
        destination: u64,
        size: usize,
        required_kind: Option<crate::MappingKind>,
    ) -> Result<(), Self::Error> {
        self.buffers.copy_buffer(
            self.gal,
            self.maps,
            source,
            destination,
            size as u64,
            required_kind,
        )?;
        Ok(())
    }
    fn clear_buffer(
        &mut self,
        destination: u64,
        size: usize,
        value: u32,
    ) -> Result<(), Self::Error> {
        self.buffers
            .clear_buffer(self.gal, self.maps, destination, size as u64, value)?;
        Ok(())
    }
    fn inline_texture(&mut self, upload: &InlineUpload, data: &[u8]) -> Result<bool, Self::Error> {
        let Some(texture) = self.textures.find_texture(
            self.maps,
            &upload.surface,
            upload.line_length,
            upload.line_count,
        ) else {
            return Ok(false);
        };
        self.textures.synchronize_memory(texture, self.sync)?;
        let bytes_per_block = self
            .textures
            .texture(texture)?
            .info()
            .format
            .bytes_per_block;
        self.textures.set_data_region(
            texture,
            data.to_vec().into(),
            [upload.surface.x, upload.surface.y],
            [
                upload.line_length / u32::from(bytes_per_block),
                upload.line_count,
            ],
            0,
        )?;
        self.textures.signal_modified(texture, self.sync)?;
        Ok(true)
    }
    fn dma_texture(&mut self, copy: &DmaCopy) -> Result<bool, Self::Error> {
        // Pixels of different sizes need each pixel converted, which neither
        // texture copy does.
        if copy.remap.as_ref().is_some_and(|remap| !remap.identity())
            || copy.source.bytes_per_pixel != copy.destination.bytes_per_pixel
            || !copy.source.is_complete(copy.width, copy.height)
            || !copy.destination.is_complete(copy.width, copy.height)
        {
            return Ok(false);
        }
        if !copy.source.linear
            && let Some(source) =
                self.textures
                    .find_texture(self.maps, &copy.source, copy.width, copy.height)
            && self.textures.texture(source)?.info().height as u32 == copy.height
        {
            // The source holds a reference while the destination is found or
            // created, so that lookup cannot evict it.
            self.textures.increment_reference_count(source)?;
            let copied = self.copy_texture_to_texture(source, copy);
            self.textures.decrement_reference_count(source)?;
            return copied;
        }
        if copy.destination.linear && !copy.source.linear {
            return Ok(false);
        }
        if let Some(destination) =
            self.textures
                .find_texture(self.maps, &copy.destination, copy.width, copy.height)
        {
            let info = self.textures.texture(destination)?.info().clone();
            let data = self.linear_data(&copy.source, copy.width, copy.height, &info)?;
            let bpp = u32::from(info.format.bytes_per_block);
            let row_length = (info.width as u32 * bpp).next_multiple_of(4) / bpp;
            self.textures.synchronize_memory(destination, self.sync)?;
            self.textures.set_data(destination, data, row_length)?;
            self.textures.signal_modified(destination, self.sync)?;
            return Ok(true);
        }
        Ok(false)
    }
    fn blit(&mut self, request: &TwodBlit) -> Result<(), Self::Error> {
        let mut source_surface = request.source.clone();
        let source_hint = request.source_region[2];
        let source_format = color_format(source_surface.format);
        let mut destination_info =
            Self::twod_info(&request.destination, request.destination_region[2]);
        let mut source_region = request.source_region;
        let destination_region = request.destination_region;
        let bpp = i32::from(source_format.bytes_per_block);
        let aligned_width = source_surface.surface.pitch / bpp;
        let mut source_offset = 0;
        if source_surface.surface.linear
            && source_surface.surface.width as i32 == source_region[2]
            && source_region[2] > aligned_width
            && source_region[0] > 0
        {
            source_offset = source_region[0].wrapping_mul(bpp) as u64;
            source_surface.surface.width = source_surface
                .surface
                .width
                .wrapping_sub(source_region[0] as u32);
            source_region[2] -= source_region[0];
            source_region[0] = 0;
        }
        let mut source_info = Self::twod_info(&source_surface, source_hint);
        source_info.gpu_address = source_info.gpu_address.wrapping_add(source_offset);
        let same_format = request.source.format == request.destination.format;
        let direct = self.fast_2d_copy
            && source_region[2] == destination_region[2]
            && source_region[3] == destination_region[3]
            && compatible(&source_surface, &request.destination)
            && complete_region(&source_surface, source_region)
            && complete_region(&request.destination, destination_region);
        let mut source_flags = TextureSearchFlags::NONE;
        if same_format {
            source_flags |= TextureSearchFlags::DEPTH_ALIAS;
        }
        if direct {
            source_flags |= TextureSearchFlags::NO_CREATE;
        }
        let source = self.find_or_create_copy(
            source_info,
            source_flags,
            [request.source_region[2], request.source_region[3]],
        )?;
        let Some(source) = source else {
            if direct {
                self.copy_twod_memory(
                    // Memory fallback uses the surface address without the
                    // offset applied to texture lookup.
                    &source_surface.surface,
                    &request.destination.surface,
                    source_region[2] as u32,
                    source_region[3] as u32,
                    bpp as u32,
                )?;
            }
            return Ok(());
        };
        self.textures.lift(source, self.sync)?;
        let source_entry = self.textures.texture(source)?;
        if source_entry.info().format.format.is_depth_or_stencil() {
            destination_info.format = source_entry.info().format;
        }
        let destination_flags = if source_entry.scale_mode() == crate::TextureScaleMode::Scaled {
            TextureSearchFlags::WITH_UPSCALE
        } else {
            TextureSearchFlags::NONE
        };
        // A copy of whole blocks into a sparse-resident texture writes it.
        // Regions run from their first texel to past their last.
        let size = |region: [i32; 4]| {
            [
                region[2].wrapping_sub(region[0]),
                region[3].wrapping_sub(region[1]),
            ]
        };
        let [width, height] = size(destination_region);
        if size(source_region) == [width, height]
            && source_region[..2].iter().all(|n| *n >= 0)
            && self.write_sparse_blocks(
                &request.destination.surface,
                destination_info.format,
                [destination_region[0], destination_region[1], width, height],
                (source, [source_region[0] as u32, source_region[1] as u32]),
            )?
        {
            return Ok(());
        }
        let Some(destination) = self.find_or_create_copy(
            destination_info,
            destination_flags,
            [destination_region[2], destination_region[3]],
        )?
        else {
            return Ok(());
        };
        let samples = |texture: &Texture| texture.info().samples_in_x * texture.info().samples_in_y;
        if samples(self.textures.texture(source)?) > 1
            || samples(self.textures.texture(destination)?) > 1
        {
            self.textures.propagate_scale(source, destination)?;
        }
        let scale = |region: [i32; 4], texture: &Texture| {
            std::array::from_fn(|i| {
                let samples = if i % 2 == 0 {
                    texture.info().samples_in_x
                } else {
                    texture.info().samples_in_y
                };
                (texture.scale_factor() * (region[i] / samples as i32) as f32).ceil() as i32
            })
        };
        let source_region = scale(source_region, self.textures.texture(source)?);
        let destination_region = scale(destination_region, self.textures.texture(destination)?);
        self.blit_native(
            source,
            destination,
            source_region,
            destination_region,
            request.linear_filter,
        )
    }
}
/// The offsets and extent of a blit between `regions` (first texel to past
/// the last) of views of one format that a transfer copy performs: no
/// scaling, flip, multisampling or depth, and within both views. A copy keeps the
/// texel bits, which a blit may not: a float blit can canonicalise NaNs,
/// and compressed blocks copied as RGBA32F texels hold NaN patterns.
fn exact_copy(
    (source, source_region): (&jinnxd_vulkan::gal::TextureView, [i32; 4]),
    (destination, destination_region): (&jinnxd_vulkan::gal::TextureView, [i32; 4]),
) -> Option<([u32; 3], [u32; 3], [u32; 3])> {
    let within = |view: &jinnxd_vulkan::gal::TextureView, [x0, y0, x1, y1]: [i32; 4]| {
        let [width, height, _] = view.extent();
        (0 <= x0 && x0 < x1 && x1 as u32 <= width && 0 <= y0 && y0 < y1 && y1 as u32 <= height)
            .then(|| [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32])
    };
    let [sx, sy, width, height] = within(source, source_region)?;
    let [dx, dy, dw, dh] = within(destination, destination_region)?;
    ([dw, dh] == [width, height]
        && source.format() == destination.format()
        && !source.format().is_depth_or_stencil()
        && source.texture_info().samples == 1
        && destination.texture_info().samples == 1)
        .then_some(([sx, sy, 0], [dx, dy, 0], [width, height, 1]))
}
fn compatible(a: &TwodSurface, b: &TwodSurface) -> bool {
    let source = &a.surface;
    let destination = &b.surface;
    color_format(a.format).bytes_per_block == color_format(b.format).bytes_per_block
        && source.height == destination.height
        && source.depth == destination.depth
        && source.linear == destination.linear
        && a.memory_layout == b.memory_layout
        && if source.linear {
            source.pitch == destination.pitch
        } else {
            source.width == destination.width
        }
}
fn complete_region(surface: &TwodSurface, region: [i32; 4]) -> bool {
    let info = &surface.surface;
    if region[0] != 0 || region[1] != 0 || region[3] != info.height as i32 {
        return false;
    }
    let bpp = i32::from(color_format(surface.format).bytes_per_block);
    let alignment = if info.linear { 1 } else { 64 / bpp };
    let width = if info.linear {
        info.pitch / bpp
    } else {
        info.width as i32
    };
    width == region[2].wrapping_add(alignment - 1) & !(alignment - 1)
}
impl<O: TransferOrdering> NativeTransferSink<'_, O> {
    fn copy_twod_memory(
        &mut self,
        src: &CopySurface,
        dst: &CopySurface,
        width: u32,
        height: u32,
        bpp: u32,
    ) -> Result<(), TransferError> {
        let layout = jinnxd_texture::SurfaceLayout::pitch(width, height, src.pitch, bpp)?;
        let size = if src.linear {
            layout.rectangle_range(0, 0, width, height)?.1
        } else {
            jinnxd_texture::SurfaceLayout::block_linear(
                width, height, src.gob_y, src.gob_z, bpp, src.gob,
            )?
            .rectangle_range(0, 0, width, height)?
            .1
        };
        let mut data = vec![0; size];
        self.read(src.address, &mut data)?;
        let surface_width = if src.linear {
            src.pitch as u32 / bpp
        } else {
            src.width
        };
        if width == surface_width && height == src.height {
            return self.write(dst.address, &data, false);
        }
        let mut destination = vec![0; size];
        self.read(dst.address, &mut destination)?;
        if src.linear {
            let line = surface_width as usize * bpp as usize;
            for y in 0..src.height as usize {
                let at = y * src.pitch as usize;
                destination
                    .get_mut(at..at + line)
                    .ok_or(TransferError::InvalidGeometry)?
                    .copy_from_slice(
                        data.get(at..at + line)
                            .ok_or(TransferError::InvalidGeometry)?,
                    );
            }
        } else {
            let layout = jinnxd_texture::SurfaceLayout::block_linear(
                width * bpp,
                height,
                src.gob_y,
                src.gob_z,
                1,
                src.gob,
            )?;
            for y in 0..height {
                for x in 0..width * bpp {
                    let at = layout.offset(x, y)? as usize;
                    destination[at] = data[at];
                }
            }
        }
        self.write(dst.address, &destination, false)
    }
}
fn texture_info(surface: &CopySurface, format: TextureFormatInfo) -> TextureInfo {
    TextureInfo {
        gpu_address: surface.address,
        width: surface.width as i32,
        height: surface.height as i32,
        depth_or_layers: surface.depth as i32,
        levels: 1,
        samples_in_x: 1,
        samples_in_y: 1,
        stride: surface.pitch as u32,
        is_linear: surface.linear,
        gob_blocks_y: surface.gob_y,
        gob_blocks_z: surface.gob_z,
        gob_blocks_tile_x: 1,
        gob: surface.gob,
        target: TextureTarget::Texture2D,
        format,
        depth_stencil_mode: DepthStencilMode::Depth,
        swizzle: [
            SwizzleComponent::Red,
            SwizzleComponent::Green,
            SwizzleComponent::Blue,
            SwizzleComponent::Alpha,
        ],
        layer_stride: 0,
        invalid_format: None,
    }
}
