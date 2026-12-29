//! Host images a host graphics driver owns, one per guest texture storage it chooses. They are
//! native images of their own, created with the texture cache's format, layout and conversion
//! rules and loaded from guest memory through the driver's recorder; the cache neither finds nor
//! tracks them. The driver keys them by its own objects and decides when their storage changed.
use super::{TextureContext, chunk_writes_reach, host};
use crate::{
    HostDriverContext, TextureInfo, TextureTarget,
    host_driver::HostDriverError,
    texture_multisample::ImageViews,
    texture_upload::{self, Conversion, PlaneData, UploadTarget},
};
use jinnxd_memory::{
    FallibleRegionSignal, HOST_DRIVER_IMAGE_RESOURCE, MultiRange, RegionFlags, RegionHandle,
};
use jinnxd_texture::{GOB_BYTES, GOB_ROWS, MemoryLayout, TextureLayout};
use jinnxd_vulkan::{
    driver::{BufferImageDirection, DriverRange, DriverRecorder, LoadOrder, PartState, Parts},
    graphics::{
        BLOCK_LINEAR_SOURCE_ALIGNMENT, BlockLinearSlice, ImageResidency, ImageView, NativeImage,
        SampleCopy, ViewInfo,
    },
};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use loads::{ImageLoads, SentPart};
use open_saves::OpenSave;
use smallvec::SmallVec;

/// What a view of a guest image is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewUse {
    /// Sampled, with the texture's swizzle and the aspect its depth/stencil mode selects.
    Sampled,
    /// A render target or transfer: stored channels and every storage aspect.
    Attachment,
}

/// Creates, views and loads a host driver's images: the texture cache's format and memory
/// rules, without the cache.
pub struct GuestImages {
    context: Arc<TextureContext>,
    page_faults: pages::PageFaults,
    finalized: FinalizedPools,
    storage_stores: storage_order::StorageStores,
    open_saves: Arc<OpenSaves>,
    /// The buffer virtual page loads read guest storage into, kept up to one upload's size.
    load_scratch: std::cell::RefCell<Vec<u8>>,
    /// Whether a load may leave a texture's large levels waiting (`large_levels`).
    levels_wait: bool,
}

/// The storage's bytes a reload loaded, and where they lie in the storage.
pub struct LoadedBytes {
    pub at: std::ops::Range<usize>,
    pub bytes: Vec<u8>,
}

/// A virtual image byte range and the physical pool storage it maps to. A hole has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePageMapping {
    /// Whether the physical pool supplies a CPU-visible mapping.
    pub cpu_mappable: bool,
    pub offset: u64,
    pub size: u64,
    pub address: Option<PoolAddress>,
}

mod blocks;
mod cpu_stores;
mod finalized;
mod loads;
mod open_saves;
mod page_read;
mod pages;
mod raw;
mod region_writes;
mod spans;
mod storage_order;
mod views;
mod waiting;
mod write_back;
mod write_batches;
pub use finalized::{FinalizedPools, PoolAddress, PoolRegistration};
pub use loads::PendingLoad;
pub use open_saves::OpenSaves;
pub use pages::{PageMark, PageMarks, PendingEvictionSave, VirtualInitialLoad, WrittenLoads};
pub use raw::RawBlockCopy;
pub use region_writes::ReplacedTexels;
pub use views::DeclaredViews;
pub use waiting::{LargeLevelConversion, LargeLevels};
pub use write_back::{StagedRead, StagedWriteBack, for_each_difference};
pub use write_batches::{UnsentWrites, WriteBatch};

/// A host image over a guest texture's storage, and how its texels convert.
pub struct GuestImage {
    image: Arc<NativeImage>,
    /// A virtually mapped multisample image's physical bytes, one texel per guest sample.
    sample_grid: Option<Arc<NativeImage>>,
    /// The view of the whole storage, which views of the texture are relative to.
    base: ViewInfo,
    info: TextureInfo,
    layout: TextureLayout,
    conversion: Conversion,
    /// The views loads write through, one per subresource range, made at the first load.
    load_views: HashMap<LoadViewKey, Arc<ImageView>>,
    /// The xxh3-128 hash of each region's bytes at its last reload, zero for none: a reload of
    /// equal bytes records nothing. Empty until the image's first reload and again after a full
    /// load or a GPU write to the image, so a full load computes none. 16 bytes a region: under
    /// 1 MB for a game whose 5,600 host images of about ten regions each all reload.
    reloaded: Vec<u128>,
    /// The hash of the storage bytes the image's texels are the conversion of: set by a load
    /// of converted storage ([`GuestImages::load_converted`]), none after anything else
    /// writes a texel.
    converted_from: Option<u128>,
    /// The planes whose conversion waits (`waiting`).
    waiting: Vec<waiting::WaitingPlane>,
    pages: Option<Box<pages::Mapping>>,
    raw: Option<Box<raw::RawTiles>>,
    /// Counted because the image's saves read it on guest threads.
    loads: Arc<ImageLoads>,
    /// The load of an image whose first texels are left to come, by a load from its storage, by
    /// copies or by a write that covers it.
    first_load: Option<loads::PendingLoad>,
}
/// The levels, layers, aspect and dimensions a load view covers.
#[derive(Clone, PartialEq, Eq, Hash)]
struct LoadViewKey {
    mips: std::ops::Range<u32>,
    layers: std::ops::Range<u32>,
    aspect: ash::vk::ImageAspectFlags,
    kind: ash::vk::ImageViewType,
}

impl HostDriverContext<'_> {
    /// What creates, views and loads the driver's images; their accesses to pool storage hold
    /// `finalized`, their saves list themselves in `open_saves`, and their loads convert textures
    /// as `conversion` says.
    pub fn guest_images(
        &self,
        finalized: FinalizedPools,
        open_saves: Arc<OpenSaves>,
        conversion: LargeLevelConversion,
    ) -> GuestImages {
        let context = Arc::new(self.textures.context().for_host_driver());
        // Waiting levels are kept off by the sampled views' minimum level, which a device
        // without `VK_EXT_image_view_min_lod` cannot set.
        let levels_wait = conversion == LargeLevelConversion::OverFrames
            && context.renderer.device().supports_view_min_level();
        GuestImages {
            context,
            page_faults: Default::default(),
            finalized,
            storage_stores: Default::default(),
            open_saves,
            load_scratch: Default::default(),
            levels_wait,
        }
    }
}

impl GuestImages {
    /// The saves whose storage may lack GPU writes behind no protection.
    pub fn open_saves(&self) -> &OpenSaves {
        &self.open_saves
    }
    /// A new host image for guest texture `info`, admitting the views `views` declares, moved
    /// to the general layout before the recorder's following commands.
    ///
    /// # Errors
    /// Returns the layout, format or device error when the image cannot be created.
    pub fn create(
        &self,
        info: TextureInfo,
        views: DeclaredViews<'_>,
        recorder: &mut DriverRecorder,
    ) -> Result<GuestImage, HostDriverError> {
        let layout = TextureLayout::new(info.layout_descriptor()?)?;
        self.allocate(info, layout, (ImageResidency::Full, views), recorder)
    }
    fn allocate(
        &self,
        info: TextureInfo,
        layout: TextureLayout,
        (residency, views): (ImageResidency, DeclaredViews<'_>),
        recorder: &mut DriverRecorder,
    ) -> Result<GuestImage, HostDriverError> {
        let device = self.context.renderer.device();
        let (format, conversion) = host::host_format(&self.context, &info, residency)?;
        let native = host::image_info(device, &info, &layout, format, residency)?;
        let image = self.native_storage(&info, (conversion, native), views, recorder)?;
        let base = host::storage_view(&info, &layout, &image.info(), format, conversion);
        Ok(GuestImage {
            loads: Arc::default(),
            first_load: None,
            image,
            sample_grid: None,
            base,
            info,
            layout,
            conversion,
            load_views: HashMap::new(),
            reloaded: Vec::new(),
            converted_from: None,
            waiting: Vec::new(),
            pages: None,
            raw: None,
        })
    }
    /// Makes virtually mapped multisample storage loadable and saveable in the guest sample order.
    ///
    /// # Errors
    /// Returns the device error if the single-sample grid cannot be allocated.
    pub fn map_sample_grid(
        &self,
        image: &mut GuestImage,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let target = match image.info.target {
            TextureTarget::Texture2DMultisample => TextureTarget::Texture2D,
            TextureTarget::Texture2DMultisampleArray => TextureTarget::Texture2DArray,
            _ => return Ok(()),
        };
        let info = TextureInfo {
            target,
            samples_in_x: 1,
            samples_in_y: 1,
            ..image.info.clone()
        };
        let device = self.context.renderer.device();
        let native = host::image_info(
            device,
            &info,
            &image.layout,
            image.image.info().format,
            ImageResidency::Full,
        )?;
        image.sample_grid = Some(crate::texture_multisample::create_native_storage(
            device,
            &info,
            (image.conversion, native),
            ImageViews::Storage,
            recorder,
        )?);
        Ok(())
    }
    /// A view of `image` as texture `info`, starting at its layer and level `at`, for `usage`.
    /// A format the image's storage cannot be viewed as reads the storage format.
    ///
    /// # Errors
    /// Returns the layout, format or device error when the view cannot be created.
    pub fn view(
        &self,
        image: &GuestImage,
        info: &TextureInfo,
        at: (i32, i32),
        usage: ViewUse,
    ) -> Result<Arc<ImageView>, HostDriverError> {
        let storage = image.image.info();
        let (mut view, format) = host::native_view_info(
            &self.context,
            (&storage, &image.base),
            &image.info,
            info,
            at,
        )?;
        let mut min_level = None;
        if usage == ViewUse::Attachment {
            view.components = ash::vk::ComponentMapping::default();
            view.aspect = storage.aspect();
        } else if let Some(converted) = image.first_converted_level() {
            // A sampled view keeps the guest's levels, so size and level queries count from the
            // guest's base level, and samples no level that waits for its conversion
            // (`waiting`). One that would sample only such levels is the caller's to settle
            // (`waits_within`).
            let first = converted.min(view.mips.end - 1);
            min_level = (first > view.mips.start).then_some(first);
        }
        if !storage.admits_view(&view) {
            return Err(Box::new(jinnxd_vulkan::Error::Unsupported(
                "a texture view outside its texture's subresources",
            )));
        }
        Ok(match min_level {
            Some(min_level) => image.image.view_with_min_level(view, format, min_level)?,
            None => image.image.view_with_format(view, format)?,
        })
    }
    /// A renderer view of `view`, a view of `image` as guest texture `info`, which the display
    /// presents; the renderer keeps the image while the view lives.
    ///
    /// # Errors
    /// Returns the renderer's error when it is closed.
    pub fn present_view(
        &self,
        view: &Arc<ImageView>,
        info: &TextureInfo,
    ) -> Result<jinnxd_vulkan::gal::TextureView, HostDriverError> {
        Ok(self.context.renderer.install_native_view(
            view,
            info.format.format,
            info.samples_in_x * info.samples_in_y,
        )?)
    }
    /// Loads all of `image` from its storage at `address`, before the recorder's following
    /// commands; finalized storage loads nothing. Virtual mappings load every native sample
    /// from the guest grid.
    ///
    /// # Errors
    /// Returns the memory, layout or conversion error when the storage cannot be read or
    /// converted.
    pub fn load(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        place: &mut StoragePlace<'_>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let load = image.begin_whole_load(recorder);
        self.load_texels(image, address, place, recorder)?;
        load.sent(recorder);
        Ok(())
    }
    /// The commands of `load`.
    fn load_texels(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        place: &mut StoragePlace<'_>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let multisample = image.sample_grid.is_none()
            && super::texture_compatibility::is_multisample(image.info.target);
        if multisample && image.image.info().samples != ash::vk::SampleCountFlags::TYPE_1 {
            return Ok(());
        }
        image.reloaded.clear();
        image.converted_from = None;
        if !multisample
            && (self.try_load_in_place(image, address, place, recorder)?
                || self.try_load_on_gpu(image, address, recorder)?)
        {
            return Ok(());
        }
        let Some(guest) = self.read_storage(address, image.layout.guest_size() as u64)? else {
            return Ok(());
        };
        self.load_bytes(image, &guest, (multisample, LargeLevels::Convert), recorder)
    }
    /// The bytes of the `size` bytes of storage at `address`; none for finalized storage.
    fn read_storage(
        &self,
        address: PoolAddress,
        size: u64,
    ) -> Result<Option<Vec<u8>>, HostDriverError> {
        let range = MultiRange::new(address.address, size);
        let held = self.finalized.hold_to_read(&self.context)?;
        if held.finalized(address.pool) {
            return Ok(None);
        }
        Ok(Some(super::read_range_waited(&self.context, &range)?))
    }
    /// Loads all of `image` from `guest`, the bytes of its storage, before the recorder's
    /// following commands.
    fn load_bytes(
        &self,
        image: &mut GuestImage,
        guest: &[u8],
        (multisample, large): (bool, LargeLevels),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        image.reload_raw(0..guest.len(), Some(guest), recorder)?;
        let storage = image.storage_image().info();
        let upload = texture_upload::upload(
            self.context.renderer.device(),
            UploadTarget {
                image: &storage,
                base: &image.base,
            },
            (
                &image.layout,
                image.conversion,
                self.context.astc_converter(),
            ),
            guest,
            multisample,
            None,
        )?;
        image.record(upload, (LoadOrder::BeforePart, large), recorder)?;
        image.copy_sample_grid(
            image.base.layers.clone(),
            SampleCopy::ToMultisample,
            recorder,
        )
    }
    /// Whether a load of texture `info` converts ASTC blocks: the load whose result a host
    /// image of equal bytes already holds (`converted_storage`).
    ///
    /// # Errors
    /// Returns the format error of `info`.
    pub fn converts(&self, info: &TextureInfo) -> Result<bool, HostDriverError> {
        let (_, conversion) = host::host_format(&self.context, info, ImageResidency::Full)?;
        Ok(conversion.is_astc() && !super::texture_compatibility::is_multisample(info.target))
    }
    /// The hash of the storage bytes at `address` of texture `info`, whose load converts them
    /// (`converts`), read in place; none for finalized storage. The caller tracks the storage
    /// first, so that a write after the read marks it.
    ///
    /// # Errors
    /// Returns the layout error of `info`, or the memory error of the read.
    pub fn converted_storage_hash(
        &self,
        info: &TextureInfo,
        address: PoolAddress,
    ) -> Result<Option<u128>, HostDriverError> {
        let layout = TextureLayout::new(info.layout_descriptor()?)?;
        let size = layout.guest_size() as u64;
        let range = MultiRange::new(address.address, size);
        {
            let held = self.finalized.hold_to_read(&self.context)?;
            if held.finalized(address.pool) {
                return Ok(None);
            }
            if let Some(hash) = super::hash_range_waited(&self.context, &range)? {
                return Ok(Some(hash));
            }
        }
        Ok(self
            .read_storage(address, size)?
            .map(|bytes| xxhash_rust::xxh3::xxh3_128(&bytes)))
    }
    /// Whether `image` is a host image of a texture like `info`, at any address, that admits
    /// the views `views` declares: an image a texture of `info` with those views can take as
    /// its own (`GuestImage::placed_at`).
    ///
    /// # Errors
    /// Returns the format error when a declared format has no host format.
    pub fn serves(
        &self,
        image: &GuestImage,
        info: &TextureInfo,
        views: DeclaredViews<'_>,
    ) -> Result<bool, HostDriverError> {
        let placed = TextureInfo {
            gpu_address: info.gpu_address,
            ..image.info.clone()
        };
        if placed != *info {
            return Ok(false);
        }
        match views {
            DeclaredViews::Image => self.admits(image, info.format, true),
            DeclaredViews::Formats(formats) => {
                for &format in formats {
                    if !self.admits(image, format, false)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }
    /// Loads all of `image`, the image of a texture whose load converts its storage
    /// (`converts`), from its storage at `address`, before the recorder's following commands,
    /// and notes the hash of the bytes it converted; finalized storage loads nothing. Its
    /// large levels wait (`waiting`).
    ///
    /// # Errors
    /// Returns the memory, layout or conversion error when the storage cannot be read or
    /// converted.
    pub fn load_converted(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        image.reloaded.clear();
        let Some(guest) = self.read_storage(address, image.layout.guest_size() as u64)? else {
            return Ok(());
        };
        let large = self.large_levels(LargeLevels::Wait);
        self.load_bytes(image, &guest, (false, large), recorder)?;
        image.converted_from = Some(xxhash_rust::xxh3::xxh3_128(&guest));
        Ok(())
    }
    /// Whether `image` is eligible for direct GPU block-linear detiling on `recorder`.
    fn can_gpu_load_block_linear(image: &GuestImage, recorder: &DriverRecorder) -> bool {
        matches!(image.conversion, Conversion::Direct)
            && !image.layout.is_3d()
            && image.sample_grid.is_none()
            && image.image.info().samples == ash::vk::SampleCountFlags::TYPE_1
            && image.raw.is_none()
            && recorder.block_linear_ready()
    }
    /// Loads a direct, single-sample 2D block-linear image on the GPU, before the part, from its
    /// pool storage itself: the CPU copies nothing but the tail mips the pass cannot load.
    /// `place` resolves the storage to buffer ranges. Returns `true` when it handles the load
    /// (including finalized storage), and `false`, with nothing recorded, when `place` has no
    /// range for it.
    ///
    /// The pass runs where the upload of `try_load_on_gpu` does, before the part and behind the
    /// recorder's full barrier, so it reads the storage after every command submitted before
    /// it, and after the pending stores through device addresses, which its start waits for
    /// with `FinalizedPools::hold_to_read` as the CPU loads do. It sees every write a CPU read
    /// at this call would see, and also the CPU writes made after the call until the part is
    /// submitted. A tracked image's storage is tracked before this call, so such a later write
    /// marks its region, which loads again; a dormant image has no tracking, and waking it
    /// tracks its storage and loads the whole image again.
    fn try_load_in_place(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        place: &mut StoragePlace<'_>,
        recorder: &mut DriverRecorder,
    ) -> Result<bool, HostDriverError> {
        if !Self::can_gpu_load_block_linear(image, recorder) {
            return Ok(false);
        }
        if self
            .finalized
            .hold_to_read(&self.context)?
            .finalized(address.pool)
        {
            return Ok(true);
        }
        let mut strips = Vec::new();
        let mut cpu_regions = smallvec::SmallVec::<[u32; 4]>::new();
        for region in 0..image.layout.regions().count() as u32 {
            let split = gpu_slice(&image.layout, address.address, region)
                .is_some_and(|slice| push_strips(&image.layout, &slice, &mut strips));
            if !split {
                cpu_regions.push(region);
            }
        }
        if strips.is_empty() {
            return Ok(false);
        }
        strips.sort_unstable_by_key(|strip| strip.slice.span.0);
        let mut sources = Vec::with_capacity(strips.len());
        for (batch, start, end) in span_batches(&strips, |strip| strip.slice.span, STRIP_BYTES) {
            let range = place(
                (
                    PoolAddress {
                        address: start,
                        ..address
                    },
                    end - start,
                ),
                recorder,
            );
            // The game may have unmapped finalized storage, which loads nothing.
            if self.finalized.hold().finalized(address.pool) {
                return Ok(true);
            }
            let Some(range) = range? else {
                return Ok(false);
            };
            sources.extend(batch.iter().map(|strip| DriverRange {
                buffer: range.buffer,
                offset: range.offset + (strip.slice.span.0 - start),
                size: strip.slice.span.1,
            }));
        }
        let storage = image.image.info();
        let base = image.base.clone();
        let target = UploadTarget {
            image: &storage,
            base: &base,
        };
        for (Strip { slice, top }, source) in strips.iter().zip(&sources) {
            let (layer, level) = slice.layer_level;
            let (view, _) = texture_upload::slice_target(target, layer, level);
            let view = image.load_view(view)?;
            recorder.load_block_linear(
                (view, [0, *top, 0]),
                *source,
                slice.slice,
                LoadOrder::BeforePart,
            );
        }
        self.load_regions_on_cpu(image, address, &cpu_regions, recorder)?;
        Ok(true)
    }
    /// Loads a direct, single-sample 2D block-linear image straight into staging and
    /// detiles its slices on the GPU before the part, falling back to CPU slices only for tail
    /// mips or regions outside the GPU pass's bounds. Returns `true` when it handles the load
    /// (including finalized storage).
    fn try_load_on_gpu(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        recorder: &mut DriverRecorder,
    ) -> Result<bool, HostDriverError> {
        let total_size = image.layout.guest_size() as u64;
        if total_size == 0 || !Self::can_gpu_load_block_linear(image, recorder) {
            return Ok(false);
        }
        let max_staged = recorder.max_staged_bytes();
        let region_count = image.layout.regions().count();
        let mut gpu_slices = smallvec::SmallVec::<[GpuSlice; 8]>::with_capacity(region_count);
        let mut cpu_regions = smallvec::SmallVec::<[u32; 4]>::new();
        for region in 0..region_count as u32 {
            if let Some(slice) = gpu_slice(&image.layout, 0, region)
                && slice.slice.fits(slice.span.1)
                && slice.span.0 + slice.span.1 <= total_size
                && slice.span.1 <= max_staged
            {
                gpu_slices.push(slice);
            } else {
                cpu_regions.push(region);
            }
        }
        if gpu_slices.is_empty() {
            return Ok(false);
        }
        gpu_slices.sort_unstable_by_key(|slice| slice.span.0);
        let storage = image.image.info();
        let base = image.base.clone();
        let target = UploadTarget {
            image: &storage,
            base: &base,
        };
        for (batch, batch_start, batch_end) in
            span_batches(&gpu_slices, |slice| slice.span, max_staged)
        {
            recorder.reserve_staging(batch_end - batch_start)?;
            let staged = {
                let held = self.finalized.hold_to_read(&self.context)?;
                if held.finalized(address.pool) {
                    return Ok(true);
                }
                let span = MultiRange::new(address.address + batch_start, batch_end - batch_start);
                recorder.stage_with(
                    (batch_end - batch_start) as usize,
                    |out| -> Result<(), HostDriverError> {
                        Ok(super::read_into_waited(&self.context, &span, out)?)
                    },
                )?
            };
            for slice in batch {
                let (layer, level) = slice.layer_level;
                let (view_info, _) = texture_upload::slice_target(target, layer, level);
                let view = image.load_view(view_info)?;
                let start = slice.span.0 - batch_start;
                let source = staged.slice(start..start + slice.span.1);
                recorder.load_block_linear(
                    (view, [0; 3]),
                    source,
                    slice.slice,
                    LoadOrder::BeforePart,
                );
            }
        }
        self.load_regions_on_cpu(image, address, &cpu_regions, recorder)?;
        Ok(true)
    }
    /// Loads `regions` of a new `image` through the CPU, before the part; finalized storage
    /// loads nothing.
    fn load_regions_on_cpu(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        regions: &[u32],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let levels = image.layout.mips().len() as u32;
        let storage = image.image.info();
        let base = image.base.clone();
        let target = UploadTarget {
            image: &storage,
            base: &base,
        };
        for &region in regions {
            let Some(range) = image.layout.region(region as usize) else {
                continue;
            };
            let span = MultiRange::new(
                address.address + range.start as u64,
                (range.end - range.start) as u64,
            );
            let guest = {
                let held = self.finalized.hold_to_read(&self.context)?;
                if held.finalized(address.pool) {
                    return Ok(());
                }
                super::read_range_waited(&self.context, &span)?
            };
            let slice = (region / levels, region % levels);
            let upload = texture_upload::upload_slice(
                self.context.renderer.device(),
                target,
                (
                    &image.layout,
                    image.conversion,
                    self.context.astc_converter(),
                ),
                slice,
                (range.start, &guest),
                false,
            )?;
            image.record(
                upload,
                (LoadOrder::BeforePart, LargeLevels::Convert),
                recorder,
            )?;
        }
        Ok(())
    }
}

/// A host image's GPU writes, saved into its guest storage before a CPU access to the storage
/// reads or overwrites it. The executor counts the epochs whose commands write the image; a
/// guest thread whose access faults on the storage saves the image on that thread, as the
/// emulated texture cache flushes. It is shared between those threads for two reasons: it keeps
/// the host image alive past the executor's release of it while a fault may still read it, and
/// its read submits on the renderer's queue, whose own lock orders it with the driver's
/// submissions.
pub struct SurfaceSave {
    context: Arc<TextureContext>,
    raw: Option<raw::RawSaves>,
    image: Mutex<SavedImage>,
    layout: TextureLayout,
    /// The storage's pool and process address.
    address: PoolAddress,
    /// Held across the write into the storage, which a finalized pool's storage skips.
    finalized: FinalizedPools,
    parts: Arc<Parts>,
    /// The newest epoch with a command that writes the image, by the recorder's count. A part's
    /// commands, the loads recorded before it and a block target's copy into the image
    /// included, complete before the part's timeline value; a save reads the image once the
    /// value of the last submitted part of that epoch is reached, so it reads no texels a
    /// command not yet complete may still write, except those of parts submitted during the
    /// read, which leave the surface unsaved.
    last_write: AtomicU64,
    /// The image's loads: a save leaves out the bytes of those not submitted.
    loads: Arc<ImageLoads>,
    /// The timeline value whose writes the storage holds.
    saved: AtomicU64,
    writes: region_writes::WriteLog,
    /// The image's place among the surfaces that share its storage.
    order: storage_order::StorageOrder,
    /// Serializes guest faults, remaps and write-backs writing the same physical storage, and
    /// holds what the storage received.
    saving: Mutex<write_back::SavedCopy>,
    /// Whether a save `ImageTracking::protect` registered has not run. The executor raises
    /// `last_write` and then reads this; a save clears this and then reads `last_write`, all
    /// sequentially consistent: either the executor protects the storage for its write, or the
    /// save sees the write and is `incomplete`.
    armed: AtomicBool,
    /// Whether the last save left out writes or loads not yet submitted. A save sets it and then
    /// reads the count of epochs handed over; the executor raises that count and then reads this,
    /// all sequentially consistent: either the executor protects the storage again before the
    /// guest can see the epoch's fence, or the save stores the epoch's writes. It keeps the
    /// executor from waiting for a save that can still store everything. The executor sets it
    /// too, for texels a target of another layout held during the save (`copied_from_target`).
    incomplete: AtomicBool,
    /// Lists the save while the storage may lack GPU writes behind no protection.
    open_saves: Arc<OpenSaves>,
    listed: AtomicBool,
    /// The tracking of the storage, for the protection an event poll adds: that of the last
    /// `ImageTracking::protect`. The executor replaces it when the surface wakes with a new one.
    tracking: Mutex<Weak<ImageTracking>>,
    /// Whether write-backs bring the GPU writes into the storage, which the executor then does
    /// not protect: set at a GPU write that finds the storage holding every earlier write, so
    /// each later write is staged by the hand-over of its epoch or one before the next
    /// completion. The executor sets it; a save on a guest thread reads it.
    writes_back: AtomicBool,
    /// Tells the executor that a save ended, before the marks of the CPU's writes after it.
    ended: Box<dyn Fn() + Send + Sync>,
    /// How often a GPU write ended the snapshot, by `changed`. Counted by the executor as it
    /// records the write, and read by saves on other threads, as the lock on `saving` is held
    /// while a save waits for the GPU. A part that holds the write can be submitted before the
    /// count, but the executor records the release the game waits for after it: a save for data
    /// the game stores once it waited for the write sees the count.
    changes: AtomicU64,
    /// Whether the storage can lack a GPU write to it beside the image's saves. The executor sets
    /// it before `changes` counts a write to the image that follows such a write.
    lacks_storage_writes: AtomicBool,
    /// Whether a save for a CPU access gave the storage a snapshot (`SavedCopy::snapshot`) that
    /// stays for write-backs; written under `saving`. The executor stages the texels of such an
    /// image with each hand-over that follows a write, and writes them back once the epoch
    /// completes.
    cpu_read: AtomicBool,
    /// The bytes of the image and of one texel in host order when the image is one colour
    /// level and layer of single texel blocks and its storage's rows hold whole texels, the
    /// only shape staged.
    staged_bytes: Option<[usize; 2]>,
    /// The texels staged with the hand-overs of the epochs the storage may lack, oldest first,
    /// and the newest ones.
    staged: Mutex<SmallVec<[write_back::StagedTexels; 2]>>,
}

/// The host image a save reads.
struct SavedImage {
    /// A view of every level and layer.
    view: Arc<ImageView>,
    info: jinnxd_vulkan::gal::TextureInfo,
    /// The images this one was created again from, oldest first, each until the copy out of it is
    /// submitted.
    earlier: Vec<EarlierImage>,
}

/// An image whose texels were copied into one created again. Nothing writes it afterwards, so it
/// holds every submitted write until its copy is submitted.
struct EarlierImage {
    /// The recorder keeps the image until the copy completed.
    image: Weak<NativeImage>,
    view: jinnxd_vulkan::graphics::ViewInfo,
    copied: SentPart,
}

impl SavedImage {
    /// The view and description that hold every submitted write, and the submitted part to wait
    /// for before reading them; zero for none.
    fn submitted(
        &mut self,
        parts: &Parts,
    ) -> Result<(Arc<ImageView>, jinnxd_vulkan::gal::TextureInfo, u64), HostDriverError> {
        let mut copy = 0;
        while let Some(earlier) = self.earlier.first() {
            match (earlier.copied.state(parts), earlier.image.upgrade()) {
                ((_, PartState::Unsubmitted), Some(image)) => {
                    let info = jinnxd_vulkan::gal::TextureInfo {
                        image: image.info(),
                        ..self.info
                    };
                    return Ok((image.view(earlier.view.clone())?, info, copy));
                }
                ((part, PartState::Submitted), _) => copy = part,
                (_, None) | ((_, PartState::Completed), _) => {}
            }
            self.earlier.remove(0);
        }
        Ok((self.view.clone(), self.info, copy))
    }
}

impl SurfaceSave {
    /// The tracking of the storage, while the surface has one.
    fn tracking(&self) -> Option<Arc<ImageTracking>> {
        self.lock_tracking().upgrade()
    }
    /// Event polls protect the storage through `tracking`.
    fn track_with(&self, tracking: &Arc<ImageTracking>) {
        let mut tracked = self.lock_tracking();
        if !std::ptr::eq(tracked.as_ptr(), Arc::as_ptr(tracking)) {
            *tracked = Arc::downgrade(tracking);
        }
    }
    fn lock_tracking(&self) -> std::sync::MutexGuard<'_, Weak<ImageTracking>> {
        self.tracking
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    fn lock_image(&self) -> std::sync::MutexGuard<'_, SavedImage> {
        self.image
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    /// `save` for the CPU access that faulted on the storage.
    fn save_for_cpu_access(self: &Arc<Self>) -> Result<(), HostDriverError> {
        let mut copy = self.lock_saving();
        copy.cpu_accessed = true;
        self.save_into(copy)
    }
    /// `save_for_cpu_access` where an event poll protected the storage for the GPU writes of the
    /// parts through timeline value `through`. An image on write-backs waits only for those: the
    /// game may have recorded the next frame's writes to it. Their texels come from the oldest
    /// staged readback that holds them. A read of the image itself follows every submitted part,
    /// so while their epoch is still open it waits for later submitted writes too, whose texels
    /// it can then hold.
    fn save_released(self: &Arc<Self>, through: u64) -> Result<(), HostDriverError> {
        let mut copy = self.lock_saving();
        copy.cpu_accessed = true;
        if !self.writes_back() {
            return self.save_into(copy);
        }
        if copy.retired || !self.writes.lacks_through(through, &self.parts) {
            return Ok(());
        }
        let changes = self.changes.load(Ordering::Acquire);
        self.begin_save(&mut copy, changes);
        if !self.save_staged(&mut copy, through)? {
            self.save_image(&mut copy, through)?;
        }
        if !self.is_saved() {
            self.hold_storage(&mut copy)?;
        }
        drop(copy);
        (self.ended)();
        Ok(())
    }
    /// The image was created again: `view` shows the new image, into which the last command
    /// sent to `recorder` copies the texels of `earlier`, which `earlier_view` views whole.
    fn created_again(
        &self,
        view: Arc<ImageView>,
        (earlier, earlier_view): (&Arc<NativeImage>, jinnxd_vulkan::graphics::ViewInfo),
        recorder: &mut DriverRecorder,
    ) {
        let copied = SentPart::of_last_command(recorder);
        let mut image = self.lock_image();
        image.info.image = view.image().info();
        image.view = view;
        image.earlier.push(EarlierImage {
            image: Arc::downgrade(earlier),
            view: earlier_view,
            copied,
        });
    }
    /// Commands of epoch `epoch` change the image's texels, by a GPU write or by a load from the
    /// storage: the image counts as saved once a save followed them.
    pub fn follow(&self, epoch: u64) {
        self.last_write.fetch_max(epoch, Ordering::SeqCst);
    }
    /// Whether the storage holds the GPU writes of the image's epochs through `epoch`.
    pub fn holds_epoch(&self, epoch: u64) -> bool {
        self.parts
            .holds_epoch(self.saved.load(Ordering::Acquire), epoch)
    }
    /// Whether the storage holds every GPU write recorded so far.
    pub fn is_saved(&self) -> bool {
        self.holds_epoch(self.last_write.load(Ordering::SeqCst))
    }
    /// Whether a save `ImageTracking::protect` registered has not run.
    pub fn is_armed(&self) -> bool {
        self.armed.load(Ordering::SeqCst)
    }
    /// Writes the image's texels into its storage once the submitted commands that write or load
    /// it completed, then tells the executor. A write in an epoch not yet handed over is left out,
    /// as are the bytes of a load not yet submitted (`loads`): the save waits on no work the
    /// executor still holds. The executor protects the storage again for what is left out
    /// (`OpenSaves`), or stages it for a write-back. With a snapshot only the texels the GPU
    /// changed are written. Finalized storage takes nothing: its writes count saved. Nor does that
    /// of a retired image.
    ///
    /// # Errors
    /// Returns the device error of the wait or the read, or the memory or layout error of the
    /// write into the storage.
    pub fn save(self: &Arc<Self>) -> Result<(), HostDriverError> {
        self.save_into(self.lock_saving())
    }
    fn save_into(
        self: &Arc<Self>,
        mut copy: std::sync::MutexGuard<'_, write_back::SavedCopy>,
    ) -> Result<(), HostDriverError> {
        if copy.retired {
            return Ok(());
        }
        let handled = self.parts.newest_handled();
        self.incomplete.store(false, Ordering::SeqCst);
        self.armed.store(false, Ordering::SeqCst);
        self.open_saves.list(self);
        self.save_submitted(&mut copy)?;
        if !self.is_saved() {
            self.hold_storage(&mut copy)?;
            self.incomplete.store(true, Ordering::SeqCst);
            // An epoch handed over before the executor could see that is saved here.
            if self.parts.wait_handled_after(handled)? {
                self.save_submitted(&mut copy)?;
                if !self.is_saved() {
                    self.hold_storage(&mut copy)?;
                }
            }
        }
        drop(copy);
        (self.ended)();
        Ok(())
    }
    /// Writes the texels of the submitted commands into the storage.
    fn save_submitted(&self, copy: &mut write_back::SavedCopy) -> Result<(), HostDriverError> {
        let changes = self.changes.load(Ordering::Acquire);
        let epoch = self.last_write.load(Ordering::SeqCst);
        let through = self.parts.submitted_through(epoch);
        let whole = self.parts.holds_epoch(through, epoch);
        self.begin_save(copy, changes);
        if self.saved.load(Ordering::Acquire) < through {
            if !self.save_staged(copy, through)? {
                self.save_image(copy, through)?;
            }
            if self.writes.has_stored_newest() {
                let saved = if whole { Parts::end_of(epoch) } else { through };
                self.saved.fetch_max(saved, Ordering::AcqRel);
            }
        }
        Ok(())
    }
    /// Writes the regions with GPU writes the storage lacks, as the parts through timeline value
    /// `through` leave them, into the storage bytes that no load not yet submitted reads.
    fn save_image(
        &self,
        copy: &mut write_back::SavedCopy,
        through: u64,
    ) -> Result<(), HostDriverError> {
        let surface = (&self.layout, &*self.parts);
        if self.writes.unstored(surface, through).is_empty() {
            return Ok(());
        }
        let bytes = 0..self.layout.guest_size() as u64;
        let loads = self.loads.over(&bytes, &self.parts);
        if loads.pending.contains(&bytes) {
            return Ok(());
        }
        let (view, info, copied) = self.lock_image().submitted(&self.parts)?;
        self.parts
            .wait_through(through.max(loads.part).max(copied))?;
        // The wait can outlast later parts, whose writes the image then holds too.
        let texels = self.writes.unstored(surface, through);
        if let Some(raw) = &self.raw {
            let tiles = raw.submitted(&self.parts);
            let left = raw::unwritten(&tiles, &self.layout, &loads.pending)?;
            self.write_texels(copy, (&texels, &left), |guest| {
                tiles
                    .iter()
                    .try_for_each(|tile| tile.fill(&self.context, &self.layout, (0, guest)))
            })?;
        } else {
            self.write_texels(copy, (&texels, &loads.pending), |guest| {
                swizzle_image(&self.context, (view, &info, &self.layout), guest)
            })?;
        }
        self.writes.stored(&texels, &loads.pending);
        Ok(())
    }
}

impl OpenSave for SurfaceSave {
    fn listed(&self) -> &AtomicBool {
        &self.listed
    }
    fn is_armed(&self) -> bool {
        self.is_armed()
    }
    fn lacks_writes(&self) -> bool {
        !self.is_saved() && self.tracking().is_some()
    }
    fn protect_incomplete(self: Arc<Self>) -> Result<(), HostDriverError> {
        let is_open = self.incomplete.load(Ordering::SeqCst) && !self.is_armed();
        if is_open
            && !self.is_saved()
            && !self.writes_back()
            && let Some(tracking) = self.tracking()
        {
            tracking.protect(&self)?;
        }
        Ok(())
    }
    fn protect_through(self: Arc<Self>, through: u64) -> Result<(), HostDriverError> {
        if self.writes.lacks_through(through, &self.parts)
            && let Some(tracking) = self.tracking()
        {
            tracking.register_saves(Arc::new(move |_, _| self.save_released(through)))?;
        }
        Ok(())
    }
}

/// Stores every rendered slice in the guest layout while preserving padding; finalized storage
/// takes nothing.
fn store_image(
    context: &TextureContext,
    image: (
        Arc<ImageView>,
        &jinnxd_vulkan::gal::TextureInfo,
        &TextureLayout,
    ),
    address: PoolAddress,
    finalized: &FinalizedPools,
) -> Result<(), super::TextureCacheError> {
    let size = image.2.guest_size() as u64;
    let range = MultiRange::new(address.address, size);
    let storage = address.address..address.address + size;
    let kept = match chunk_writes_reach(context, &storage) {
        true => storage_order::padding_of(image.2)?,
        false => spans::Spans::new(),
    };
    finalized.writeback(context, address.pool, &range, &kept, |guest| {
        swizzle_image(context, image, guest)
    })
}

/// Reads every rendered slice and writes it into `guest`, the storage's bytes, in the guest
/// layout.
fn swizzle_image(
    context: &TextureContext,
    (view, info, layout): (
        Arc<ImageView>,
        &jinnxd_vulkan::gal::TextureInfo,
        &TextureLayout,
    ),
    guest: &mut [u8],
) -> Result<(), super::TextureCacheError> {
    context
        .renderer
        .with_driver_image_slices(view, info, |[layer, level], host| {
            let stride = layout.mips()[level as usize].host_slice_stride;
            for (z, slice) in host.chunks(stride).enumerate() {
                layout.swizzle_slice(level, layer, z as u32, 0, slice, guest)?;
            }
            Ok::<_, jinnxd_texture::LayoutError>(())
        })??;
    Ok(())
}

/// The action that runs `save` at a CPU access to a protected region.
fn save_action(save: &Arc<SurfaceSave>) -> FallibleRegionSignal {
    let save = save.clone();
    Arc::new(move |_, _| save.save_for_cpu_access())
}

/// The CPU's writes to a guest image's storage, one region per level and layer (per level of a
/// 3D image): the first write to an armed region calls the image's mark with the region's
/// index. A region stays written (`is_written`) until it is armed, and a mark of a region that is
/// not written loads nothing: only code that then loads a region may arm it. Dropping it ends the
/// tracking.
pub struct ImageTracking {
    regions: Vec<RegionHandle>,
}
impl ImageTracking {
    /// Arms region `region`: the next write to it marks it. Arm a region before reading its
    /// bytes, so a write during the read marks it again.
    ///
    /// # Errors
    /// Returns the memory error when the storage cannot be protected.
    pub fn arm(&self, region: u32) -> Result<(), HostDriverError> {
        Ok(self.regions[region as usize].reprotect(false)?)
    }
    /// Arms `regions`, as `arm` does for each, with one protection call per run of adjacent
    /// regions.
    ///
    /// # Errors
    /// Returns the memory error when the storage cannot be protected.
    pub fn arm_all(&self, regions: &[u32]) -> Result<(), HostDriverError> {
        let handles = regions.iter().map(|&region| &self.regions[region as usize]);
        Ok(RegionHandle::reprotect_all_clean(handles)?)
    }
    /// Whether the CPU wrote region `region` since it was last armed. The image lacks the write.
    pub fn is_written(&self, region: u32) -> bool {
        self.regions[region as usize].dirty()
    }
    /// The regions the CPU wrote since they were last armed (`is_written`).
    pub fn written(&self) -> impl Iterator<Item = u32> {
        (0..self.regions()).filter(|&region| self.is_written(region))
    }
    /// Makes the next CPU access to any region, read or write, run `save` first on the accessing
    /// thread. A region's save runs once; a write after it marks the region. A region the CPU
    /// wrote before stays marked until the executor arms and loads it.
    ///
    /// # Errors
    /// Returns the memory error when the storage cannot be protected.
    pub fn protect(self: &Arc<Self>, save: &Arc<SurfaceSave>) -> Result<(), HostDriverError> {
        save.track_with(self);
        save.armed.store(true, Ordering::SeqCst);
        self.register_saves(save_action(save))
    }
    /// Makes the next CPU access to any region run `action` first.
    fn register_saves(&self, action: FallibleRegionSignal) -> Result<(), HostDriverError> {
        RegionHandle::register_fallible_actions_batch(
            self.regions
                .iter()
                .map(|region| (region, Some(action.clone()))),
        )?;
        Ok(())
    }
    /// Makes the next CPU access to `region` run `save` first, as `protect` does for every
    /// region.
    ///
    /// # Errors
    /// Returns the memory error when the storage cannot be protected.
    pub fn protect_region(
        &self,
        region: u32,
        save: &Arc<SurfaceSave>,
    ) -> Result<(), HostDriverError> {
        Ok(self.regions[region as usize].register_fallible_action(Some(save_action(save)))?)
    }
    /// Ends the saves `protect` registered that have not run, so the CPU's next read of a region
    /// takes no fault. A region the CPU wrote stays written.
    ///
    /// # Errors
    /// Returns the memory error when the storage's protection cannot change.
    pub fn end_protection(&self, save: &SurfaceSave) -> Result<(), HostDriverError> {
        save.armed.store(false, Ordering::Release);
        for region in &self.regions {
            region.register_action(None)?;
        }
        Ok(RegionHandle::protect_as_required(&self.regions)?)
    }
    /// Arms every region, with one protection call per run of adjacent regions.
    ///
    /// # Errors
    /// Returns the memory error when the storage cannot be protected.
    pub fn arm_every(&self) -> Result<(), HostDriverError> {
        Ok(RegionHandle::reprotect_all_clean(&self.regions)?)
    }
    /// The number of regions.
    pub fn regions(&self) -> u32 {
        self.regions.len() as u32
    }
}
impl Drop for ImageTracking {
    fn drop(&mut self) {
        if let Err(error) = RegionHandle::dispose_all(&self.regions) {
            log::warn!(
                target: "Gpu",
                "A host-driver image's write tracking did not end: {error}"
            );
        }
    }
}

/// How the GPU copies a pitch-linear image's texels to and from its storage: rows of
/// `row_length` texels, `extent` texels from the image's first texel.
#[derive(Clone, Copy, Debug)]
pub struct PitchCopy {
    row_length: u32,
    extent: [u32; 3],
}

impl GuestImages {
    /// Prepares CPU writeback to `address` for single-sample storage in the
    /// image's native format. Each level includes all its array layers or depth slices.
    /// `ended` tells the executor that a save ended.
    ///
    /// # Errors
    /// Returns the device error when the image's view cannot be made.
    pub fn surface_save(
        &self,
        image: &GuestImage,
        address: PoolAddress,
        parts: Arc<Parts>,
        ended: Box<dyn Fn() + Send + Sync>,
    ) -> Result<Option<Arc<SurfaceSave>>, HostDriverError> {
        if (!matches!(image.conversion, Conversion::Direct) && image.raw.is_none())
            || super::texture_compatibility::is_multisample(image.info.target)
        {
            return Ok(None);
        }
        let layout = TextureLayout::new(*image.layout.descriptor())?;
        let info = image.image.info();
        let view = image.image.view(image.base.clone())?;
        let colour = view.subresources().aspect_mask == ash::vk::ImageAspectFlags::COLOR;
        let staged_bytes = (image.raw.is_none()
            && colour
            && info.mip_levels == 1
            && info.layers == 1
            && info.extent[2] == 1)
            .then(|| info.transfer_block(ash::vk::ImageAspectFlags::COLOR))
            .transpose()?
            .filter(|&[width, height, _]| width == 1 && height == 1)
            .map(|[_, _, texel]| {
                [
                    (info.extent[0] * info.extent[1] * texel) as usize,
                    texel as usize,
                ]
            })
            .filter(|&[bytes, _]| bytes == layout.mips()[0].host_slice_stride)
            .filter(|&[_, texel]| match layout.descriptor().memory_layout {
                MemoryLayout::Pitch { stride } => (stride as usize).is_multiple_of(texel),
                MemoryLayout::BlockLinear { .. } => true,
            });
        Ok(Some(Arc::new(SurfaceSave {
            changes: AtomicU64::new(0),
            cpu_read: AtomicBool::new(false),
            staged_bytes,
            staged: Mutex::default(),
            raw: image.raw.as_ref().map(|r| r.saves.clone()),
            context: self.context.clone(),
            image: Mutex::new(SavedImage {
                view,
                info: jinnxd_vulkan::gal::TextureInfo {
                    image: info,
                    format: image.info.format.format,
                    samples: 1,
                },
                earlier: Vec::new(),
            }),
            layout,
            address,
            finalized: self.finalized.clone(),
            parts,
            last_write: AtomicU64::new(0),
            loads: image.loads.clone(),
            saved: AtomicU64::new(0),
            lacks_storage_writes: AtomicBool::new(true),
            writes: region_writes::WriteLog::default(),
            order: storage_order::StorageOrder::new(self.storage_stores.clone()),
            saving: Mutex::new(write_back::SavedCopy::default()),
            armed: AtomicBool::new(false),
            incomplete: AtomicBool::new(false),
            open_saves: self.open_saves.clone(),
            listed: AtomicBool::new(false),
            tracking: Mutex::default(),
            writes_back: AtomicBool::new(false),
            ended,
        })))
    }
    /// Stores a rendered image into its storage at `address`, before a virtual remap or a
    /// buffer use; finalized storage takes nothing. The caller completes all commands that
    /// write the image first. `parts` is the driver's timeline.
    ///
    /// # Errors
    /// Returns a layout, device or memory error, including unsupported sample or texel conversions.
    pub fn store(
        &self,
        image: &GuestImage,
        address: PoolAddress,
        parts: &Parts,
    ) -> Result<(), HostDriverError> {
        if let Some(raw) = &image.raw {
            return Ok(raw.saves.store(
                (&self.context, &image.layout, parts),
                address,
                &self.finalized,
            )?);
        }
        if !matches!(
            image.conversion,
            Conversion::Direct | Conversion::DepthStencil(_)
        ) {
            return Err(Box::new(super::TextureCacheError::Unsupported(
                "storing a converted host-driver image on remap",
            )));
        }
        let storage = image.storage_image();
        let info = jinnxd_vulkan::gal::TextureInfo {
            image: storage.info(),
            format: image.info.format.format,
            samples: 1,
        };
        Ok(store_image(
            &self.context,
            (storage.full_view()?, &info, &image.layout),
            address,
            &self.finalized,
        )?)
    }
    /// Tracks the CPU's and engines' writes to `image`'s storage at process address `address`,
    /// region by region; `mark` takes the index of a written region. Every region starts unarmed.
    /// An announced write marks only the regions its bytes reach, and marks them again once its
    /// bytes land, as refresh points load marked regions at times of their own.
    ///
    /// # Errors
    /// Returns the memory error when the storage cannot be tracked.
    pub fn track(
        &self,
        image: &GuestImage,
        address: u64,
        mark: Arc<dyn Fn(u32) + Send + Sync>,
    ) -> Result<ImageTracking, HostDriverError> {
        self.track_regions(&image.layout, address, RegionFlags::MARKED_ON_LANDING, mark)
    }
    /// `track`, or `track_managed` for storage without a CPU mapping, of the storage at
    /// `address` of a host image of texture `info`, before the image exists.
    ///
    /// # Errors
    /// Returns the layout error of `info`, or the memory error when the storage cannot be
    /// tracked.
    pub fn track_texture(
        &self,
        info: &TextureInfo,
        (address, cpu_mappable): (u64, bool),
        mark: Arc<dyn Fn(u32) + Send + Sync>,
    ) -> Result<ImageTracking, HostDriverError> {
        let layout = TextureLayout::new(info.layout_descriptor()?)?;
        let flags = match cpu_mappable {
            true => RegionFlags::MARKED_ON_LANDING,
            false => RegionFlags::MARKED_ON_LANDING | RegionFlags::MANAGED_ONLY,
        };
        self.track_regions(&layout, address, flags, mark)
    }
    /// Tracks only managed writes to `image`'s non-CPU-mappable storage at process address
    /// `address`, region by region, without installing host page protection for guest CPU faults.
    /// The game's CPU does not access such storage, but the video engines write it when the game
    /// hands them a surface there.
    ///
    /// # Errors
    /// Returns the memory error when the storage cannot be tracked.
    pub fn track_managed(
        &self,
        image: &GuestImage,
        address: u64,
        mark: Arc<dyn Fn(u32) + Send + Sync>,
    ) -> Result<ImageTracking, HostDriverError> {
        self.track_regions(
            &image.layout,
            address,
            RegionFlags::MARKED_ON_LANDING | RegionFlags::MANAGED_ONLY,
            mark,
        )
    }
    fn track_regions(
        &self,
        layout: &TextureLayout,
        address: u64,
        flags: RegionFlags,
        mark: Arc<dyn Fn(u32) + Send + Sync>,
    ) -> Result<ImageTracking, HostDriverError> {
        let ranges: Vec<(u64, u64)> = layout
            .regions()
            .map(|range| {
                (
                    address + range.start as u64,
                    (range.end - range.start) as u64,
                )
            })
            .collect();
        let regions =
            self.context
                .memory
                .begin_tracking_batch(&ranges, HOST_DRIVER_IMAGE_RESOURCE, flags)?;
        for (index, region) in regions.iter().enumerate() {
            let mark = mark.clone();
            let index = index as u32;
            region.register_dirty_event(Arc::new(move || mark(index)));
        }
        Ok(ImageTracking { regions })
    }
    /// Loads region `region` of `image` (`ImageTracking`'s numbering) from its storage at
    /// `address`, after the recorder's commands so far; finalized storage loads nothing.
    /// With `LargeLevels::Wait` a large level that converts waits (`waiting`).
    ///
    /// # Errors
    /// Returns the memory, layout or conversion error when the storage cannot be read or
    /// converted.
    pub fn reload(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        (region, large): (u32, LargeLevels),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let large = self.large_levels(large);
        self.reload_region(image, address, (region, large), recorder)?;
        Ok(())
    }
    /// `large`, where loads may leave levels waiting; otherwise every level converts with the
    /// load.
    fn large_levels(&self, large: LargeLevels) -> LargeLevels {
        match self.levels_wait {
            true => large,
            false => LargeLevels::Convert,
        }
    }
    /// `reload`, returning the bytes it loaded, if it loaded any.
    ///
    /// # Errors
    /// Returns the memory, layout or conversion error when the storage cannot be read or
    /// converted.
    pub fn reload_bytes(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        region: u32,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<LoadedBytes>, HostDriverError> {
        self.reload_region(image, address, (region, LargeLevels::Convert), recorder)
    }
    fn reload_region(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        (region, large): (u32, LargeLevels),
        recorder: &mut DriverRecorder,
    ) -> Result<Option<LoadedBytes>, HostDriverError> {
        let multisample = image.sample_grid.is_none()
            && super::texture_compatibility::is_multisample(image.info.target);
        if multisample && image.image.info().samples != ash::vk::SampleCountFlags::TYPE_1 {
            return Ok(None);
        }
        let Some(range) = image.layout.region(region as usize) else {
            return Ok(None);
        };
        let span = MultiRange::new(
            address.address + range.start as u64,
            (range.end - range.start) as u64,
        );
        let unchanged = |hash| image.reloaded.get(region as usize) == Some(&hash);
        let guest = {
            let held = self.finalized.hold_to_read(&self.context)?;
            if held.finalized(address.pool)
                || super::hash_range_waited(&self.context, &span)?.is_some_and(unchanged)
            {
                return Ok(None);
            }
            // The bytes uploaded are hashed again: a write may have landed since the hash above.
            super::read_range_waited(&self.context, &span)?
        };
        let hash = xxhash_rust::xxh3::xxh3_128(&guest);
        let unchanged = unchanged(hash);
        let load = image.begin_load(range.start as u64..range.end as u64, recorder);
        image.reload_raw(range.clone(), Some(&guest), recorder)?;
        if unchanged {
            load.sent(recorder);
            return Ok(None);
        }
        let (layers, level) = region_slices(&image.layout, region);
        let storage = image.storage_image().info();
        let gpu_reloaded = if !multisample
            && !guest.is_empty()
            && Self::can_gpu_load_block_linear(image, recorder)
            && (guest.len() as u64) <= recorder.max_staged_bytes()
            && let Some((slice, (layer, level))) = gpu_region_buffer_slice(&image.layout, region)
            && slice.fits(guest.len() as u64)
        {
            let staged = recorder.stage(&guest)?;
            let target = UploadTarget {
                image: &storage,
                base: &image.base,
            };
            let (view_info, _) = texture_upload::slice_target(target, layer, level);
            let view = image.load_view(view_info)?;
            recorder.load_block_linear((view, [0; 3]), staged, slice, LoadOrder::InCommandOrder);
            true
        } else {
            false
        };
        if !gpu_reloaded {
            for layer in layers {
                let slice = (layer, level);
                let upload = texture_upload::upload_slice(
                    self.context.renderer.device(),
                    UploadTarget {
                        image: &storage,
                        base: &image.base,
                    },
                    (
                        &image.layout,
                        image.conversion,
                        self.context.astc_converter(),
                    ),
                    slice,
                    (range.start, &guest),
                    multisample,
                )?;
                image.record(upload, (LoadOrder::InCommandOrder, large), recorder)?;
                image.copy_sample_grid(layer..layer + 1, SampleCopy::ToMultisample, recorder)?;
            }
        }
        load.sent(recorder);
        if image.reloaded.is_empty() {
            image.reloaded.resize(image.layout.regions().count(), 0);
        }
        image.reloaded[region as usize] = hash;
        Ok(Some(LoadedBytes {
            at: range,
            bytes: guest,
        }))
    }
    /// Loads region `region` of `image` on the GPU in command order. A compute pass reads the
    /// region's block-linear bytes through the range `place` resolves in `address`'s pool.
    /// Bytes past the end of the range read as zero. Finalized storage loads nothing.
    ///
    /// Returns [`GpuLoad::Recorded`] when it records the load, or the reason it skipped it.
    ///
    /// # Errors
    /// Returns the error of `place`, unless the registration was finalized meanwhile: the game
    /// may have unmapped finalized storage, which loads nothing.
    pub fn load_on_gpu(
        &self,
        image: &mut GuestImage,
        (address, region): (PoolAddress, u32),
        place: impl FnOnce(
            (PoolAddress, u64),
            &mut DriverRecorder,
        ) -> Result<Option<DriverRange>, HostDriverError>,
        recorder: &mut DriverRecorder,
    ) -> Result<GpuLoad, HostDriverError> {
        if self.finalized.hold().finalized(address.pool) {
            return Ok(GpuLoad::Finalized);
        }
        if let Some(obstacle) = image.gpu_load_obstacle() {
            return Ok(obstacle);
        }
        if !recorder.block_linear_ready() {
            return Ok(GpuLoad::Compiling);
        }
        let Some(GpuSlice {
            slice,
            layer_level: (layer, level),
            span,
        }) = gpu_slice(&image.layout, address.address, region)
        else {
            return Ok(GpuLoad::Layout);
        };
        let (start, size) = span;
        // Resolving the source can import guest pages. Keep the pool record a leaf lock.
        let source = place(
            (
                PoolAddress {
                    address: start,
                    ..address
                },
                size,
            ),
            recorder,
        );
        if self.finalized.hold().finalized(address.pool) {
            return Ok(GpuLoad::Finalized);
        }
        let Some(source) = source? else {
            return Ok(GpuLoad::NoPool);
        };
        if !slice.fits(source.size) {
            return Ok(GpuLoad::Unfit);
        }
        let storage = image.image.info();
        let target = UploadTarget {
            image: &storage,
            base: &image.base,
        };
        let (view, _) = texture_upload::slice_target(target, layer, level);
        let view = image.load_view(view)?;
        let load = image.begin_load(image.region_bytes(region), recorder);
        recorder.load_block_linear((view, [0; 3]), source, slice, LoadOrder::InCommandOrder);
        load.sent(recorder);
        if let Some(hash) = image.reloaded.get_mut(region as usize) {
            *hash = 0;
        }
        Ok(GpuLoad::Recorded)
    }
    /// How the GPU copies `image`'s texels to and from its storage, for a pitch-linear image of
    /// one level and layer whose host texels are its guest bytes; none for other images.
    pub fn pitch_copy(&self, image: &GuestImage) -> Option<PitchCopy> {
        let descriptor = image.layout.descriptor();
        let MemoryLayout::Pitch { stride } = descriptor.memory_layout else {
            return None;
        };
        let storage = image.image.info();
        let aspect = storage.aspect();
        let single = descriptor.levels == 1 && descriptor.layers == 1 && descriptor.depth == 1;
        let block = storage.transfer_block(aspect).ok()?;
        let fits = single
            && matches!(image.conversion, Conversion::Direct)
            && aspect == ash::vk::ImageAspectFlags::COLOR
            && storage.samples == ash::vk::SampleCountFlags::TYPE_1
            && storage.extent == [descriptor.width, descriptor.height, 1]
            && block
                == [
                    descriptor.block_width,
                    descriptor.block_height,
                    descriptor.bytes_per_block,
                ]
            && stride.is_multiple_of(descriptor.bytes_per_block);
        fits.then(|| PitchCopy {
            row_length: stride / descriptor.bytes_per_block * descriptor.block_width,
            extent: storage.extent,
        })
    }
    /// Loads pitch-linear `image` on the GPU in command order: `copy` from the range `place`
    /// resolves over its storage at `address`. `load` is the load the caller began for the bytes.
    /// Finalized storage loads nothing.
    ///
    /// # Errors
    /// Returns the error of `place`, unless the registration was finalized meanwhile, or the device
    /// error when the image's view cannot be created.
    pub fn load_pitch(
        &self,
        image: &mut GuestImage,
        (address, copy, load): (PoolAddress, PitchCopy, PendingLoad),
        place: impl FnOnce(
            (PoolAddress, u64),
            &mut DriverRecorder,
        ) -> Result<DriverRange, HostDriverError>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let source = place((address, image.layout.guest_size() as u64), recorder);
        if !self.finalized.hold().finalized(address.pool) {
            let view = self.pitch_view(image)?;
            recorder.copy_buffer_image(
                source?,
                &view,
                ([0; 3], copy.extent),
                (copy.row_length, 0),
                BufferImageDirection::IntoImage,
            );
            image.forget_reloads();
        }
        load.sent(recorder);
        Ok(())
    }
    /// The view of `image`'s first level and layer that pitch copies go through.
    fn pitch_view(&self, image: &mut GuestImage) -> Result<Arc<ImageView>, HostDriverError> {
        let mut base = image.base.clone();
        base.mips = base.mips.start..base.mips.start + 1;
        base.layers = base.layers.start..base.layers.start + 1;
        base.components = ash::vk::ComponentMapping::default();
        image.load_view(base)
    }
}

impl GuestImage {
    /// Why no region of the image can load on the GPU ([`GuestImages::load_on_gpu`]), whatever its
    /// pool; none where one may.
    pub fn gpu_load_obstacle(&self) -> Option<GpuLoad> {
        if !matches!(self.conversion, Conversion::Direct) {
            return Some(GpuLoad::Converted);
        }
        (super::texture_compatibility::is_multisample(self.info.target) || self.layout.is_3d())
            .then_some(GpuLoad::Layout)
    }
    fn storage_image(&self) -> &Arc<NativeImage> {
        self.sample_grid.as_ref().unwrap_or(&self.image)
    }
    /// Records the copy of rendered native samples into their physical storage image.
    ///
    /// # Errors
    /// Returns the device or layout error if the transfer cannot be recorded.
    pub fn pack_sample_grid(&self, recorder: &mut DriverRecorder) -> Result<(), HostDriverError> {
        self.copy_sample_grid(
            self.base.layers.clone(),
            SampleCopy::from_native(self.image.info().samples),
            recorder,
        )
    }
    fn copy_sample_grid(
        &self,
        layers: std::ops::Range<u32>,
        direction: SampleCopy,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(grid) = &self.sample_grid else {
            return Ok(());
        };
        let view = ViewInfo {
            layers,
            components: ash::vk::ComponentMapping::default(),
            aspect: self.image.info().aspect(),
            ..self.base.clone()
        };
        let native = self.image.view(view.clone())?;
        let grid = grid.view(view)?;
        let (source, destination) = if direction == SampleCopy::ToMultisample {
            (grid, native)
        } else {
            (native, grid)
        };
        recorder.copy_sample_grid(
            source,
            destination,
            crate::texture_multisample::requested_samples(&self.info)?,
            direction,
        );
        Ok(())
    }
    /// The regions, in order, that `bytes` of the image's storage reach.
    pub fn regions_in(&self, bytes: &std::ops::Range<u64>) -> impl Iterator<Item = u32> {
        self.layout
            .regions()
            .enumerate()
            .filter(move |(_, region)| {
                (region.start as u64) < bytes.end && bytes.start < region.end as u64
            })
            .map(|(index, _)| index as u32)
    }
    /// The regions that hold `subresources` of the image.
    pub fn regions_of(
        &self,
        subresources: &ash::vk::ImageSubresourceRange,
    ) -> impl Iterator<Item = u32> + use<> {
        let info = self.image.info();
        let end = |base: u32, count: u32, all: u32| base.saturating_add(count).min(all);
        let levels = subresources.base_mip_level
            ..end(
                subresources.base_mip_level,
                subresources.level_count,
                info.mip_levels,
            );
        // A region of a 3D image is a level with all its slices.
        let layers = match info.extent[2] > 1 {
            true => 0..1,
            false => {
                subresources.base_array_layer
                    ..end(
                        subresources.base_array_layer,
                        subresources.layer_count,
                        info.layers,
                    )
            }
        };
        layers.flat_map(move |layer| {
            let first = layer * info.mip_levels;
            levels.clone().map(move |level| first + level)
        })
    }
    /// The bytes of the image's storage that region `region` holds.
    pub fn region_bytes(&self, region: u32) -> std::ops::Range<u64> {
        let bytes = self
            .layout
            .region(region as usize)
            .expect("a region of the image");
        bytes.start as u64..bytes.end as u64
    }
    /// The GPU writes the image or loads it from storage the GPU wrote: its texels no longer
    /// match the bytes its regions last reloaded.
    pub fn forget_reloads(&mut self) {
        debug_assert!(!self.waits(), "a write to texels follows their conversion");
        self.reloaded.clear();
        self.converted_from = None;
    }
    /// The hash of the storage bytes whose conversion the image's texels are, while nothing
    /// but that load wrote them, none of its levels waits and the image keeps no other copy of
    /// its storage.
    pub fn converted_from(&self) -> Option<u128> {
        if self.waits() {
            return None;
        }
        self.loaded_conversion()
    }
    /// `converted_from`, also while levels of that load wait.
    pub fn loaded_conversion(&self) -> Option<u128> {
        if self.pages.is_some() || self.raw.is_some() || self.sample_grid.is_some() {
            return None;
        }
        self.converted_from
    }
    /// The image as that of a texture of its description at `gpu_address`.
    #[must_use]
    pub fn placed_at(mut self, gpu_address: u64) -> Self {
        self.info.gpu_address = gpu_address;
        self
    }
    /// The bytes of guest storage whose texels the image has device memory for: all of them, or
    /// those of a sparse image's resident pages.
    pub fn resident_bytes(&self) -> u64 {
        match &self.pages {
            Some(pages) if self.image.info().residency == ImageResidency::Sparse => {
                pages.resident_bytes()
            }
            _ => self.layout.guest_size() as u64,
        }
    }
    /// The device bytes the image's texels take, to the precision a memory limit needs.
    pub fn texel_bytes(&self) -> u64 {
        let native = self.image.info();
        let texel = match self.conversion {
            Conversion::AstcBc7(_) => 1,
            _ => 4,
        };
        (0..native.mip_levels)
            .map(|level| {
                native
                    .extent
                    .iter()
                    .map(|&extent| u64::from((extent >> level).max(1)))
                    .product::<u64>()
            })
            .sum::<u64>()
            * u64::from(native.layers)
            * texel
    }
    /// Records the planes of `upload` into the image in `order`; with `LargeLevels::Wait` its
    /// large levels that convert wait instead. The planes that waited to convert into a view
    /// the upload writes are dropped: these are the view's texels now.
    fn record(
        &mut self,
        upload: texture_upload::TextureUpload,
        (order, large): (LoadOrder, LargeLevels),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.converted_from = None;
        let large = match self.pages.is_some() || self.raw.is_some() || self.sample_grid.is_some() {
            true => LargeLevels::Convert,
            false => large,
        };
        let mut planes = Vec::with_capacity(upload.planes.len());
        for plane in upload.planes {
            let level = plane.target.mips.start;
            let view = self.load_view(plane.target)?;
            self.stop_waiting(&view);
            planes.push((view, level, plane.data));
        }
        for (view, level, data) in planes {
            match data {
                PlaneData::Host { bytes, region } => {
                    recorder.load_image(view, bytes, region, order)
                }
                PlaneData::Astc { source, .. } => {
                    self.record_astc((view, level), source, (order, large), recorder)
                }
                PlaneData::Device { .. } => {
                    unreachable!("a load without a conversion store keeps nothing on the device")
                }
            }
        }
        Ok(())
    }
    /// The view of storage subresources `target` that loads write through.
    fn load_view(&mut self, target: ViewInfo) -> Result<Arc<ImageView>, HostDriverError> {
        cached_view(
            &mut self.load_views,
            self.sample_grid.as_ref().unwrap_or(&self.image),
            target,
        )
    }
}

fn cached_view(
    views: &mut HashMap<LoadViewKey, Arc<ImageView>>,
    image: &Arc<NativeImage>,
    target: ViewInfo,
) -> Result<Arc<ImageView>, HostDriverError> {
    let key = LoadViewKey {
        mips: target.mips.clone(),
        layers: target.layers.clone(),
        aspect: target.aspect,
        kind: target.kind,
    };
    if let Some(view) = views.get(&key) {
        return Ok(view.clone());
    }
    let view = image.view(target)?;
    views.insert(key, view.clone());
    Ok(view)
}

/// Resolves a span of a named pool's storage to its buffer range; none when no buffer shows it.
type StoragePlace<'a> = dyn FnMut((PoolAddress, u64), &mut DriverRecorder) -> Result<Option<DriverRange>, HostDriverError>
    + 'a;

/// The outcome of [`GuestImages::load_on_gpu`] for one region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuLoad {
    Recorded,
    /// The source pool registration has ended.
    Finalized,
    /// The image's texels need a conversion.
    Converted,
    /// The image is multisampled, 3D or pitch-linear, or its offsets pass 32 bits.
    Layout,
    /// The load program is still compiling.
    Compiling,
    /// The region's span starts outside the pool's buffer storage, or the pool was initialized
    /// after the batch captured its buffer ranges.
    NoPool,
    /// The slice does not fit one pass: its rows or start are not whole 16-byte segments, or it
    /// is too large for one dispatch or binding.
    Unfit,
}

/// A region of a block-linear image as the block-linear pass loads it.
struct GpuSlice {
    slice: BlockLinearSlice,
    /// The region's layer and level.
    layer_level: (u32, u32),
    /// The span of process memory the pass reads the region from, as start and size.
    span: (u64, u64),
}

/// Slice `region` of `layout` as the block-linear pass loads it from the region's bytes at
/// storage address `address`, read from a start aligned for any storage buffer binding. None
/// for a pitch-linear layout or offsets past 32 bits.
fn gpu_slice(layout: &TextureLayout, address: u64, region: u32) -> Option<GpuSlice> {
    let range = layout.region(region as usize)?;
    let levels = layout.mips().len() as u32;
    let (layer, level) = (region / levels, region % levels);
    let mip = &layout.mips()[level as usize];
    let first = layer as usize * layout.layer_stride() + mip.guest_offset;
    let start = address + range.start as u64;
    let aligned = start & !(BLOCK_LINEAR_SOURCE_ALIGNMENT - 1);
    let lead = start - aligned;
    let base = u32::try_from(lead + first.checked_sub(range.start)? as u64).ok()?;
    let slice = block_linear_slice(layout, level, base)?;
    let span = (aligned, lead + (range.end - range.start) as u64);
    Some(GpuSlice {
        slice,
        layer_level: (layer, level),
        span,
    })
}

/// The runs of `items`, sorted by the start of their storage `span` (start, size), whose storage
/// from the run's first start to its last end stays within `limit` bytes or is the first item's
/// alone; each with that start and end.
fn span_batches<T>(
    items: &[T],
    span: impl Fn(&T) -> (u64, u64),
    limit: u64,
) -> impl Iterator<Item = (&[T], u64, u64)> {
    let mut rest = items;
    std::iter::from_fn(move || {
        let (first, others) = rest.split_first()?;
        let (start, size) = span(first);
        let limit = limit.max(size);
        let mut end = start + size;
        let joined = others
            .iter()
            .take_while(|item| {
                let (item_start, item_size) = span(item);
                let merged = end.max(item_start + item_size);
                let joins = merged - start <= limit;
                if joins {
                    end = merged;
                }
                joins
            })
            .count();
        let (batch, after) = rest.split_at(1 + joined);
        rest = after;
        Some((batch, start, end))
    })
}

/// The most storage one strip of a slice takes, so that loading a large image needs neither a
/// large scratch nor a large range.
const STRIP_BYTES: u64 = 1 << 24;

/// Whole rows of GOB blocks of a slice, loaded at texel row `top` of its level.
struct Strip {
    slice: GpuSlice,
    top: u32,
}

/// Adds the strips of `whole`, a slice of `layout`, to `strips`. Returns `false`, adding none,
/// when the pass cannot load one of them.
fn push_strips(layout: &TextureLayout, whole: &GpuSlice, strips: &mut Vec<Strip>) -> bool {
    let added = strips.len();
    let slice = &whole.slice;
    let block_height = layout.descriptor().block_height;
    let gob_block_rows = GOB_ROWS as u32 * slice.gob_height;
    let strip_gob_blocks = (STRIP_BYTES / u64::from(slice.row_of_gobs).max(1)).max(1) as u32;
    let strip_rows = gob_block_rows * strip_gob_blocks;
    let strip_bytes = u64::from(strip_gob_blocks) * u64::from(slice.row_of_gobs);
    let (start, size) = whole.span;
    for (index, row) in (0..slice.rows).step_by(strip_rows as usize).enumerate() {
        let first = u64::from(slice.base) + index as u64 * strip_bytes;
        let lead = first % BLOCK_LINEAR_SOURCE_ALIGNMENT;
        let Some(bytes) = size.checked_sub(first) else {
            strips.truncate(added);
            return false;
        };
        let bytes = lead + bytes.min(strip_bytes);
        let rows = strip_rows.min(slice.rows - row);
        let top = row * block_height;
        let part = BlockLinearSlice {
            base: lead as u32,
            rows,
            extent: [
                slice.extent[0],
                (rows * block_height).min(slice.extent[1] - top),
                slice.extent[2],
            ],
            ..*slice
        };
        if !part.fits(bytes) {
            strips.truncate(added);
            return false;
        }
        strips.push(Strip {
            slice: GpuSlice {
                slice: part,
                layer_level: whole.layer_level,
                span: (start + first - lead, bytes),
            },
            top,
        });
    }
    true
}

/// Slice `region` of `layout` as the block-linear pass loads it from an upload buffer holding
/// the region's own bytes (`layout.region(region)` starting at offset 0).
fn gpu_region_buffer_slice(
    layout: &TextureLayout,
    region: u32,
) -> Option<(BlockLinearSlice, (u32, u32))> {
    let range = layout.region(region as usize)?;
    let levels = layout.mips().len() as u32;
    let (layer, level) = (region / levels, region % levels);
    let mip = &layout.mips()[level as usize];
    let first = layer as usize * layout.layer_stride() + mip.guest_offset;
    let base = u32::try_from(first.checked_sub(range.start)?).ok()?;
    let slice = block_linear_slice(layout, level, base)?;
    Some((slice, (layer, level)))
}

/// The layers, or depth slices of a 3D layout, and the level of region `region` of `layout`: a 3D
/// region is one level with all its depth slices, any other one level of one layer.
fn region_slices(layout: &TextureLayout, region: u32) -> (std::ops::Range<u32>, u32) {
    if layout.is_3d() {
        return (0..layout.mips()[region as usize].depth, region);
    }
    let levels = layout.mips().len() as u32;
    let layer = region / levels;
    (layer..layer + 1, region % levels)
}

/// Block-linear load geometry for mip `level` of `layout` starting at byte offset `base` in its
/// source buffer.
fn block_linear_slice(layout: &TextureLayout, level: u32, base: u32) -> Option<BlockLinearSlice> {
    let descriptor = layout.descriptor();
    let MemoryLayout::BlockLinear { gob, .. } = descriptor.memory_layout else {
        return None;
    };
    let mip = &layout.mips()[level as usize];
    let gob_block = GOB_BYTES * mip.gob_blocks_y as usize * mip.gob_blocks_z as usize;
    let raw_row_bytes = u64::from(mip.width_blocks) * u64::from(descriptor.bytes_per_block);
    let segment = jinnxd_texture::SEGMENT_BYTES as u64;
    let (row_bytes, row_length) = if raw_row_bytes.is_multiple_of(segment) {
        (raw_row_bytes, 0)
    } else if segment.is_multiple_of(u64::from(descriptor.bytes_per_block)) {
        let padded = raw_row_bytes.next_multiple_of(segment);
        let texels =
            (padded / u64::from(descriptor.bytes_per_block)) * u64::from(descriptor.block_width);
        (padded, u32::try_from(texels).ok()?)
    } else {
        (raw_row_bytes, 0)
    };
    Some(BlockLinearSlice {
        base,
        rows: mip.height_blocks,
        row_bytes: u32::try_from(row_bytes).ok()?,
        row_length,
        gob_height: mip.gob_blocks_y,
        row_of_gobs: u32::try_from(mip.row_of_gobs).ok()?,
        column_stride: u32::try_from(gob_block).ok()?,
        arrangement: gob,
        extent: [
            (descriptor.width >> level).max(1),
            (descriptor.height >> level).max(1),
            1,
        ],
    })
}

/// A sampled view of `view`, a view of a texture of target `source`, whose dimensions match the
/// shader declaration `shape`. Dimensions the image cannot be viewed with leave the binding
/// empty; identical targets keep `view`.
///
/// # Errors
/// Returns the shader target or device error when the declaration or the projected view cannot
/// be made.
pub fn sampled_view(
    view: &Arc<ImageView>,
    source: TextureTarget,
    shape: jinnxd_shader::TextureShape,
) -> Result<Option<Arc<ImageView>>, HostDriverError> {
    let target =
        crate::shader_textures::shader_target(shape.dimension, shape.array, shape.multisample)?;
    if target == source {
        return Ok(Some(view.clone()));
    }
    let range = view.subresources();
    let shown = ViewInfo {
        kind: ash::vk::ImageViewType::TYPE_2D,
        aspect: range.aspect_mask,
        mips: range.base_mip_level..range.base_mip_level + range.level_count,
        layers: range.base_array_layer..range.base_array_layer + range.layer_count,
        components: ash::vk::ComponentMapping::default(),
    };
    let Some(projected) = super::sampled_view_info(source, target, &shown)
        .filter(|projected| view.image().info().admits_view(projected))
    else {
        return Ok(None);
    };
    let layers = projected.layers.end - projected.layers.start;
    Ok(Some(view.project_layers(projected.kind, layers)?))
}
