//! The host images of textures, on the executor: the driver's own images. Which surface a
//! texture shows and where its bytes are is decided on the game's threads (`image_table`); each
//! surface gets its host image at its first use, loaded from its storage, and keeps it until its
//! memory pool is finalized, its storage moves or a new surface absorbs it. Views of a surface's
//! image are made once and kept with it.
//!
//! A surface placed over storage that other surfaces hold owns those bytes: the others turn
//! dormant. A texture the game makes again after another took its bytes owns them again;
//! otherwise every surface a game ever placed over a range it streams textures through would
//! follow each write there. A dormant surface follows no writes, and one that no texture pool
//! slot names loses its host image. A slot registration naming a dormant surface, or a draw,
//! copy or call that uses it, wakes it: it follows writes again from a full load. A pool element
//! written for a slot that names it shows its host image as it stands, and so does a handle that
//! the game bound before the surface turned dormant and does not bind again.
//!
//! A surface follows the writes into its storage, by the CPU and by the engines that write
//! guest memory themselves, such as the video compositor writing a movie's frames into storage
//! the CPU cannot map through NVN. A write marks its region. Refresh points handle the marks in
//! command order: when a recorded batch starts, an imported syncpoint wait succeeds, an event
//! wait succeeds whose event the CPU can signal and whose value comes from guest memory, at a
//! present and at texture invalidation. A marked region loads there, except in CPU-mappable
//! storage of a surface no texture pool slot names: that region turns stale and loads at the
//! surface's next use as a render target, copy operand or pool element, or at its present. A
//! draw reaches a named surface through any handle into the bound pool, also one the shader reads
//! from guest memory, so a named surface's marked regions load at the refresh point. A region
//! whose bytes equal those of its last reload, with no GPU write to the image since, records no
//! load. Storage without a CPU mapping takes only the engines' writes, so its marked regions
//! changed: a block-linear one loads in a compute pass that reads the pool's buffer, with no
//! CPU pass over its bytes.
//!
//! A buffer write into a block-linear surface's storage makes the written regions stale. They
//! load in command order before the next read or partial write of the surface's texels. A
//! surface whose host image is made while such a write is unfinished starts out stale. Only a
//! surface whose storage holds all its texels turns stale (`!needs_store`). A recorded buffer
//! write saves the surface's rendered texels first; stores through GPU addresses are known only
//! once they ran, with no save before them, and a surface ahead of its storage then loads the
//! bytes with the write instead (`load_storage`).
//!
//! The first CPU access to a rendered surface's storage saves its GPU writes.
//! `UnsavedSurfaces` names the saves needed by driver calls that read storage.
//! A buffer use that overlaps rendered texels saves them before accessing storage.
//! Mapped virtual images track the latest writer of each physical page. Matching
//! aliases copy texels on GPU reads, and CPU faults save the pages they reach.
mod access_images;
mod block_targets;
mod buffer_blocks;
mod kept;
mod page_aliases;
mod page_index;
mod raw;
mod storage_claims;
mod storage_index;
mod surface_views;
mod waiting;
use super::{
    guest_texture,
    image_table::{Backing, NewImage, Rebacking, Storage, Subresource},
    texture::{self, Description, Texture, View},
    unsupported::unsupported,
};
pub(crate) use access_images::{AccessImageId, StorageView, other_access_size};
pub(crate) use block_targets::BlockView;
use jinnxd_gpu::{
    GpuLoad, GuestImage, GuestImages, HostDriverError, ImagePageMapping, ImageTracking,
    LargeLevels, PageMark, PageMarks, PendingEvictionSave, PitchCopy, PoolAddress, ReplacedTexels,
    StagedRead, StagedWriteBack, SurfaceSave, TextureCacheError, TextureInfo, UnsentWrites,
    ViewUse, VirtualInitialLoad,
};
use jinnxd_shader::TextureShape;
use jinnxd_vulkan::{
    Format,
    driver::{DriverRange, DriverRecorder, Parts},
    gal::TextureView,
    graphics::ImageView,
};
use smallvec::SmallVec;
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, PoisonError},
};
pub(crate) use storage_claims::{StorageClaim, WrittenBytes};
use storage_index::StorageIndex;

/// Whether `rectangle` leaves part of level `level` of a surface of `description` out.
fn partial_rectangle(description: &Description, level: u32, rectangle: Option<[u32; 4]>) -> bool {
    rectangle.is_some_and(|[x, y, width, height]| {
        let level_width = (description.width >> level).max(1);
        let level_height = (description.height >> level).max(1);
        !(x == 0 && y == 0 && width >= level_width && height >= level_height)
    })
}

/// What a write reaches of an image.
#[derive(Clone, Copy)]
pub(crate) struct WrittenRegion {
    /// Its levels and layers. Slices of a 3D level written through a view of them are layers.
    subresources: ash::vk::ImageSubresourceRange,
    /// The rectangle of the level it reaches, when not all of it.
    rectangle: Option<[u32; 4]>,
    /// Which texels of the subresources it replaces.
    coverage: Coverage,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Coverage {
    /// All of them.
    Whole,
    /// Those of the rectangle or of some slices.
    Part,
    /// Those a shader picks.
    Unknown,
}
impl WrittenRegion {
    /// A write that replaces every texel of `rectangle` through `view`, or of the view's whole
    /// extent, in the depth slices `slices` of a view of a whole 3D level, or in all of them.
    /// A draw can leave texels of its target, but the target is loaded before its write is
    /// registered, so nothing is left to load.
    pub(crate) fn replaced(
        view: &ImageView,
        rectangle: Option<[u32; 4]>,
        slices: Option<std::ops::Range<u32>>,
    ) -> Self {
        let subresources = view.subresources();
        let [width, height, depth] = view.extent();
        let all_slices = if view.depth_slices() {
            let depth = view.image().info().extent[2] >> subresources.base_mip_level;
            subresources.layer_count >= depth.max(1)
        } else {
            slices.is_none_or(|slices| slices.start == 0 && slices.end >= depth)
        };
        let all_texels = rectangle.is_none_or(|[x, y, across, down]| {
            x == 0 && y == 0 && across >= width && down >= height
        });
        Self {
            subresources,
            // Another format's texels can be blocks of the image's.
            rectangle: rectangle.filter(|_| view.format() == view.image().info().format),
            coverage: if all_slices && all_texels {
                Coverage::Whole
            } else {
                Coverage::Part
            },
        }
    }
    /// Rendering that reaches every texel of `subresources`.
    fn rendered(subresources: ash::vk::ImageSubresourceRange) -> Self {
        Self {
            subresources,
            rectangle: None,
            coverage: Coverage::Whole,
        }
    }
    /// A copy into a part of each of `subresources`.
    fn copied(subresources: ash::vk::ImageSubresourceRange) -> Self {
        Self {
            subresources,
            rectangle: None,
            coverage: Coverage::Part,
        }
    }
    /// A shader's stores to `subresources`, which can leave any of their texels.
    pub(crate) fn stored(subresources: ash::vk::ImageSubresourceRange) -> Self {
        Self {
            subresources,
            rectangle: None,
            coverage: Coverage::Unknown,
        }
    }
}

/// The CPU's writes into a surface's storage that its image lacks.
#[must_use = "a save of the image writes over them unless they load"]
pub(crate) struct CpuWrites {
    surface: u32,
    /// The regions of the surface, or the runs of a paged one.
    places: SmallVec<[u32; 4]>,
    /// The order of the recorded GPU write to a paged surface that they precede; zero when none
    /// is recorded yet.
    before: u64,
}
impl CpuWrites {
    fn none(surface: u32) -> Self {
        Self {
            surface,
            places: SmallVec::new(),
            before: 0,
        }
    }
    /// Adds the regions of `host` that the CPU wrote, unless its storage can lack a GPU write,
    /// which a load would take from the image.
    fn add_regions(&mut self, host: &Host) {
        let lacks_writes = host
            .save
            .as_ref()
            .is_some_and(|save| save.lacks_storage_writes());
        if let Some(tracking) = &host.tracking
            && !lacks_writes
        {
            self.places.extend(tracking.regions.written());
        }
    }
}

/// How a draw or command uses an image or a buffer range.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Read,
    /// A render target, copy destination or written storage buffer: the GPU writes it.
    Written,
}

/// What a refresh point loads besides the marked regions of named surfaces.
pub(crate) enum Refresh {
    /// Nothing more.
    Marks,
    /// The stale regions of the presented surface.
    Present(u32),
}

/// How a request reaches a surface's host image.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reach {
    /// A draw, copy or driver call uses the texture: a dormant surface wakes.
    Used,
    /// A heap slot or framebuffer names the view. Its texels are consumed later.
    Listed,
    /// A write uses the surface without reading another image's texels.
    Write,
    /// An operation needs the texture's original block representation.
    Blocks,
}

/// Block-linear surfaces in CPU-mappable storage with GPU writes their storage lacks, with
/// what saves each into its storage where the host can. The executor lists a surface at its
/// first such write and at its absorption of a listed surface, and drops the entry when the
/// surface is saved or its id is released. Driver calls on the game's threads read it.
#[derive(Default)]
pub(crate) struct UnsavedSurfaces {
    /// The number of listed surfaces, written under the lock. Calls on the game's threads read
    /// it to skip the lock while nothing is listed.
    count: std::sync::atomic::AtomicUsize,
    listed: Mutex<HashMap<u32, Option<Arc<SurfaceSave>>>>,
}
impl UnsavedSurfaces {
    /// Whether any of `ids` is listed.
    pub(crate) fn any(&self, ids: impl IntoIterator<Item = u32>) -> bool {
        if self.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return false;
        }
        let listed = self.listed.lock().unwrap_or_else(PoisonError::into_inner);
        ids.into_iter().any(|id| listed.contains_key(&id))
    }
    /// Saves the listed surfaces among `ids` into their storage, on the calling thread. False
    /// when one of them cannot be saved.
    ///
    /// # Errors
    /// Returns the error of a save.
    pub(crate) fn save(&self, ids: impl IntoIterator<Item = u32>) -> Result<bool, HostDriverError> {
        if self.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return Ok(true);
        }
        let mut saves = Vec::new();
        {
            let listed = self.listed.lock().unwrap_or_else(PoisonError::into_inner);
            for id in ids {
                match listed.get(&id) {
                    None => {}
                    Some(Some(save)) => saves.push(save.clone()),
                    Some(None) => return Ok(false),
                }
            }
        }
        for save in saves {
            save.save()?;
        }
        Ok(true)
    }
    fn list(&self, id: u32, save: Option<Arc<SurfaceSave>>) {
        let mut listed = self.listed.lock().unwrap_or_else(PoisonError::into_inner);
        listed.insert(id, save);
        self.count
            .store(listed.len(), std::sync::atomic::Ordering::Release);
    }
    fn unlist(&self, id: u32) {
        if self.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        let mut listed = self.listed.lock().unwrap_or_else(PoisonError::into_inner);
        if listed.remove(&id).is_some() {
            self.count
                .store(listed.len(), std::sync::atomic::Ordering::Release);
        }
    }
    fn drop_ids(&self, ids: &[u32]) {
        if ids.is_empty() || self.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        let mut listed = self.listed.lock().unwrap_or_else(PoisonError::into_inner);
        if !listed.is_empty() {
            for id in ids {
                listed.remove(id);
            }
            self.count
                .store(listed.len(), std::sync::atomic::Ordering::Release);
        }
    }
}
/// The mark a surface's save sends the executor, beside the marks of its regions.
const SAVED_MARK: u32 = u32::MAX;
/// What tracking callbacks and saves on guest threads queue for the executor, in order.
#[derive(Default)]
struct MarksQueue {
    /// Whether `items` holds marks, written under the lock. The executor reads it to skip the
    /// lock while nothing is queued; a mark it misses is taken the next time.
    pending: std::sync::atomic::AtomicBool,
    items: Mutex<Vec<(u32, u32)>>,
}
impl MarksQueue {
    fn push(&self, item: (u32, u32)) {
        let mut items = self.items.lock().unwrap_or_else(PoisonError::into_inner);
        items.push(item);
        self.pending
            .store(true, std::sync::atomic::Ordering::Release);
    }
    /// Moves the queued marks into `dst`, which must be empty, and leaves the queue `dst`'s
    /// buffer.
    fn take_into(&self, dst: &mut Vec<(u32, u32)>) {
        debug_assert!(dst.is_empty());
        if !self.pending.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let mut items = self.items.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::swap(&mut *items, dst);
        self.pending
            .store(false, std::sync::atomic::Ordering::Release);
    }
}
/// Surface and region or page indices for the executor.
type Marks = Arc<MarksQueue>;

/// The presents between two rounds that take superseded images from held memory.
const SUPERSEDED_INTERVAL_FRAMES: u64 = 8;

/// The state that registers GPU writes to surfaces.
#[derive(Default)]
struct SurfaceWrites {
    /// Counts the saves the executor makes and the changes of a surface's texels other than
    /// through its block targets (`block_targets::texels_change`), after each of which a bound
    /// target registers its GPU writes again: a save starts a new count of unsaved writes, and a
    /// reload records region hashes that the target's next write must forget. A target in
    /// storage the CPU can access also registers its writes again in each recorder epoch, which
    /// a fence, a flush and a present end. An event release or a report inside the epoch does
    /// not count: a save before the end of the epoch stays incomplete, so the target's later
    /// draws in the epoch are saved too.
    registration: u64,
    /// The writes since the last `send_writes`.
    unsent: UnsentWrites,
}

/// The executor's host images, by id.
pub(crate) struct HostImages {
    images: Vec<Option<HostImage>>,
    /// Current mapped runs of reserved surfaces awaiting their first image view.
    pending_pages: HashMap<u32, Vec<ImagePageMapping>>,
    page_aliases: page_aliases::PageAliases,
    writes: SurfaceWrites,
    /// Counts GPU writes to paged surfaces that overlap another mapped image's physical pages.
    paged_overlap_writes: u64,
    /// The surfaces with storage, by the process addresses their storage covers.
    by_storage: StorageIndex,
    /// The surfaces of `by_storage` that are awake or have a host image (`list_in_use`). A game
    /// that streams textures through a range leaves ever more dormant surfaces without one
    /// there, which only the claims of its bytes concern. The display searches `by_storage`
    /// too: the first surface placed at its address is the one it shows.
    in_use: StorageIndex,
    storage_changes: storage_claims::StorageChanges,
    /// What creates and loads the images, from the executor's start.
    factory: Option<GuestImages>,
    /// The driver's timeline, which saves wait on.
    parts: Option<Arc<Parts>>,
    /// Whether a surface whose GPU writes cannot be saved into its storage was logged.
    unsaveable_logged: bool,
    /// The written regions and pages, which the next refresh handles.
    marks: Marks,
    /// The pages of paged surfaces whose storage holds bytes of the CPU that the image lacks, as
    /// a save found, which the executor marks after a hand-over.
    kept_stores: Marks,
    /// The kept stores being handled, kept for their memory.
    handled_stores: Vec<(u32, u32)>,
    /// The marks a refresh point handles, kept for their memory.
    handled: Vec<(u32, u32)>,
    /// The pitch-linear surfaces in CPU-mappable storage that the GPU wrote since their last
    /// write-back.
    /// The surfaces a GPU write to storage refreshes, kept for their memory.
    overlapping: Vec<u32>,
    /// The texture pool slots, by pool and slot, that name surfaces placements turned dormant
    /// since the draw state last took them.
    pub(crate) dormant_slots: Vec<(u32, u32)>,
    /// The texture pool slots, by pool and slot, that name surfaces absorptions moved to their
    /// absorbing surface since the draw state last took them. Their views show the absorbed
    /// surface.
    pub(crate) moved_slots: Vec<(u32, u32)>,
    /// The texture pool slots, by pool and slot, whose evicted surface was re-created, or whose
    /// surface's host image was created again for new views, and must be re-materialized in
    /// texture pool heaps before the next draw.
    pub(crate) restored_slots: Vec<(u32, u32)>,
    /// Whether a host image was created again for new views since the executor last refreshed
    /// the views its bound targets hold.
    widened: bool,
    /// The surfaces whose levels wait for their conversion.
    waiting: waiting::WaitingLevels,
    /// The pairs of absorbed and absorbing surface addresses whose lost GPU writes were logged.
    lost_writes: HashSet<(u64, u64)>,
    /// The block targets rendering wrote since their last copy, by surface and index in its
    /// `Host::block_targets`.
    rendered_block_targets: Vec<(u32, u32)>,
    /// The surfaces written since the last hand-over whose storage the CPU read before.
    cpu_read_writes: Vec<u32>,
    /// The surfaces whose first texels a write gave in place of a load, until the write's
    /// commands are sent.
    first_writes: Vec<u32>,
    /// The number of GPU writes to surfaces in pool storage so far, which orders their saves.
    write_number: u64,
    /// The write-backs of the texels staged since the last completion was issued.
    write_backs: Vec<StagedWriteBack>,
    unsaved_surfaces: Arc<UnsavedSurfaces>,
    /// In-flight asynchronous writebacks of evicted paged images.
    pending_eviction_saves: Vec<PendingEvictionSave>,
    /// The page `storage_unclaimed` checked last.
    page_claim: Option<storage_claims::PageClaim>,
    /// Background thread that drops retired host images (`mprotect` tracking teardown and
    /// `vkDestroyImage`/`vkFreeMemory`) off the `GPU.Back` executor thread.
    reaper: HostReaper,
    /// The host images kept after their surface ended, for textures of the same bytes.
    kept: kept::KeptImages,
    /// The surfaces whose host image was made holding the conversion of the bytes of each
    /// hash (`Host::listed_conversion`), which a new texture of the same bytes copies.
    converted: HashMap<u128, Vec<u32>>,
    /// Present frame counter for LRU VRAM pressure eviction.
    frame: u64,
    /// The total of the hosts' `Host::paged_bytes`.
    paged_resident_bytes: u64,
    /// Surface IDs that currently own a materialized host image, kept compact for eviction scans.
    resident_images: Vec<u32>,
    /// Cooldown avoiding repeated scans when no resident image is idle enough to evict.
    evict_cooldown: Option<EvictCooldown>,
}

/// Skips repeated eviction scans while no resident image is idle enough and pressure has not
/// escalated.
#[derive(Clone, Copy)]
struct EvictCooldown {
    resume_frame: u64,
    vram_needed: bool,
    allow_readback: bool,
    idle_frames: u64,
}
impl EvictCooldown {
    fn allows_skip(self, frame: u64, vram_needed: bool, round: &EvictionRound) -> bool {
        frame < self.resume_frame
            && (!vram_needed || self.vram_needed)
            && (!round.allow_readback || self.allow_readback)
            && round.idle_frames >= self.idle_frames
    }
}

/// One present's eviction round: its limits and the images it chose so far.
struct EvictionRound {
    vram_pressure: bool,
    paged_pressure: bool,
    allow_readback: bool,
    /// The frames an image must stay unused before it is chosen.
    idle_frames: u64,
    /// The device-local bytes in use, less those of the chosen images.
    usage: u64,
    /// The device-local usage the round evicts down to.
    target: u64,
    /// The paged host bytes, less those of the chosen superseded images.
    paged_bytes: u64,
    /// The paged host bytes the round evicts down to.
    paged_target: u64,
    max_free: usize,
    readback_budget: usize,
    /// The chosen images that need no save.
    free_count: usize,
    evict_ids: Vec<u32>,
    /// The chosen paged images whose live writes are saved first.
    paged_readback: Vec<u32>,
}

impl EvictionRound {
    /// The round that takes superseded images from held memory without pressure: those that
    /// need no save and stayed unused for some frames, so that a target the game alternates with
    /// another keeps its image.
    fn of_superseded_images(paged_bytes: u64) -> Self {
        const IDLE_FRAMES: u64 = 16;
        const MAX_FREE: usize = 64;
        Self {
            vram_pressure: false,
            paged_pressure: true,
            allow_readback: false,
            idle_frames: IDLE_FRAMES,
            usage: 0,
            target: 0,
            paged_bytes,
            paged_target: 0,
            max_free: MAX_FREE,
            readback_budget: 0,
            free_count: 0,
            evict_ids: Vec::new(),
            paged_readback: Vec::new(),
        }
    }
}

/// Drops retired [`Host`] objects on a dedicated background thread so page-tracking teardown
/// (`mprotect` TLB shootdowns) and Vulkan image/memory destruction stay off `GPU.Back`.
///
/// The drop may run while the executor tracks the same pages for a re-created image: each
/// image owns its own region handles, and the memory tracker removes a handle's region under
/// its own lock and recomputes the protection from the regions that remain, so a retired
/// handle never removes the protection of another image's handle. A retired host has
/// discarded its page writes, so its drop saves nothing. When the thread cannot start or its
/// queue is full, the host drops on the executor.
#[derive(Default)]
struct HostReaper {
    sender: Option<std::sync::mpsc::SyncSender<Retired>>,
    thread: Option<std::thread::JoinHandle<()>>,
}
/// What the reaper thread drops: a host, the views and tracking of a host whose image is kept
/// (`kept::KeptImages`), or an image that was kept.
type Retired = Box<dyn Send>;

impl HostReaper {
    fn retire(&mut self, mut host: Host) {
        host.image.discard_all_page_writes();
        if let Some(save) = &host.save {
            save.retire();
        }
        self.send(Box::new(host));
    }
    fn send(&mut self, retired: Retired) {
        if self.sender.is_none() {
            let (sender, receiver) = std::sync::mpsc::sync_channel::<Retired>(256);
            match std::thread::Builder::new()
                .name("GPU.Reaper".into())
                .spawn(move || {
                    while let Ok(retired) = receiver.recv() {
                        drop(retired);
                    }
                }) {
                Ok(thread) => {
                    self.sender = Some(sender);
                    self.thread = Some(thread);
                }
                Err(error) => {
                    log::error!(
                        target: "Nvn",
                        "cannot start the thread that drops retired images: {error}"
                    );
                    drop(retired);
                    return;
                }
            }
        }
        if let Some(sender) = &self.sender
            && let Err(
                std::sync::mpsc::TrySendError::Full(returned)
                | std::sync::mpsc::TrySendError::Disconnected(returned),
            ) = sender.try_send(retired)
        {
            drop(returned);
        }
    }
}

impl Drop for HostReaper {
    fn drop(&mut self) {
        self.sender = None;
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::error!(target: "Nvn", "the thread that drops retired images panicked");
        }
    }
}
struct HostImage {
    /// The pool in which the game placed the texture. A different backing pool is a virtual mapping.
    pool: u32,
    /// The GPU address of the image's first byte, which faults name, and its size.
    address: u64,
    size: u64,
    description: Description,
    backing: Backing,
    /// The views the game declares for this surface, which its host image admits.
    views: surface_views::SurfaceViews,
    host: Option<Host>,
    /// The surface whose host image holds this image's bytes; none for a surface of its own,
    /// which the rest of the fields describe.
    surface: Option<Subresource>,
    /// Whether another surface was placed over this surface's storage since its last wake.
    dormant: bool,
    /// Whether `HostImages::in_use` lists this surface.
    in_use: bool,
    /// The texture pool slots, by pool and slot, whose registrations name this surface or its
    /// subresources.
    named: Vec<(u32, u32)>,
    /// Registrations retained by parked submissions after their slots were replaced.
    retained_names: usize,
    /// The present frame in which this surface was last used.
    last_used_frame: u64,
    /// Why this surface's last host image was evicted, its pool slots dematerialized; none once
    /// it has another.
    evicted: Option<Evicted>,
    /// Index of this surface in `HostImages::resident_images` while `host` is `Some`.
    resident_slot: Option<usize>,
}
impl HostImage {
    /// Counts the resident bytes of the surface's host image, if it has one, in `total`
    /// (`HostImages::paged_resident_bytes`), after a change of its backing or its resident
    /// pages: a page mapping, or a write before the first one.
    fn count_paged(&mut self, total: &mut u64) {
        let Some(host) = &mut self.host else {
            return;
        };
        let bytes = match self.backing.is_paged() {
            true => host.image.resident_bytes(),
            false => 0,
        };
        *total = *total - std::mem::replace(&mut host.paged_bytes, bytes) + bytes;
    }
}
/// Why a surface's host image was evicted.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Evicted {
    /// No draw used the surface for some frames.
    Idle,
    /// Another image's GPU writes superseded the surface's writes to its pages
    /// (`PageAliases::is_superseded`).
    Superseded,
}
/// Whether a virtual host image's initial texels have been uploaded from guest storage.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VirtualLoadState {
    /// Initial texels are resident in the host image.
    Loaded,
    /// Initial guest-storage upload was skipped because live compatible aliases cover every page.
    DeferredToAlias,
    /// Initial guest-storage upload was deferred on `Reach::Listed`; must load from storage before
    /// any read or partial write, or can be discarded on a full-surface write.
    DeferredStorage,
}

/// A surface's host image and the views made of it.
struct Host {
    image: GuestImage,
    /// The image's resident bytes at the last `HostImage::count_paged`, zero while the surface
    /// is not paged.
    paged_bytes: u64,
    /// Most recent GPU block copy, in executor order. Zero until a qualifying write.
    views: Vec<(ViewKey, Arc<ImageView>)>,
    /// The views the display presents, by surface format, with their renderer views.
    display: Vec<(Format, TextureView)>,
    /// Sampled views by the view they project and the shader's dimensions.
    sampled: Vec<(Arc<ImageView>, TextureShape, Option<Arc<ImageView>>)>,
    /// The target surfaces of the block views rendered into this surface.
    block_targets: Vec<block_targets::BlockTarget>,
    /// What storage bindings of another access size than the surface's texels show.
    access_images: Vec<access_images::AccessImage>,
    /// None while the surface is dormant, and after a wake until its next use loads it.
    tracking: Option<Tracking>,
    /// How the GPU copies a pitch-linear surface's texels to and from its storage.
    pitch: Option<PitchCopy>,
    /// Whether the GPU wrote the image since its texels last matched its storage.
    ahead_of_storage: bool,
    /// The number of the newest GPU write to the image while its surface lay in pool storage
    /// (`HostImages::write_number`); zero before the first.
    newest_write: u64,
    /// Whether a skipped load or an unrefreshed GPU write to storage was logged.
    logged: bool,
    /// Whether a load of storage without a CPU mapping that the GPU could not make was logged.
    cpu_load_logged: bool,
    /// Whether initial virtual-image texels still await a deferred storage upload or alias copy.
    load_state: VirtualLoadState,
    /// What saves a block-linear surface's GPU writes into CPU-mappable storage, made at its
    /// first such write.
    save: Option<Arc<SurfaceSave>>,
    /// The hash `HostImages::converted` lists the surface under: that of the bytes whose
    /// conversion the image held when it was made.
    listed_conversion: Option<u128>,
    /// The surface's place among the surfaces whose levels wait, while it is listed.
    waiting: Option<waiting::WaitingKey>,
    /// The first level the image's sampled views may show, when its levels waited at the
    /// last listing: what the kept views were made for.
    shown_from: Option<u32>,
    /// The regions, sorted, whose bytes a buffer write changed since the image loaded them, or
    /// was still to change at the first load. The surface is stale while it has any.
    buffer_written: Vec<u32>,
}
impl Host {
    /// Loads a region from the storage at `address` in command order. A surface with a save
    /// loads under the save's lock, so no save in flight writes older texels over the bytes it
    /// reads, and they renew the save's snapshot.
    fn reload(
        &mut self,
        factory: &GuestImages,
        address: PoolAddress,
        (region, large): (u32, LargeLevels),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        match &self.save {
            Some(save) => save
                .reload_with(|| factory.reload_bytes(&mut self.image, address, region, recorder)),
            None => factory.reload(&mut self.image, address, (region, large), recorder),
        }
    }
    /// Arms region `region`, whose CPU write the image lacks, and loads it from the storage at
    /// `address` in command order. A write during the load marks the region again.
    fn load_written(
        &mut self,
        factory: &GuestImages,
        address: PoolAddress,
        region: u32,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if let Some(tracking) = &self.tracking {
            tracking.regions.arm(region)?;
        }
        self.reload(factory, address, (region, LargeLevels::Convert), recorder)
    }
    /// `reload` that keeps the buffer writes the image holds. Guest memory can lack one, while it is
    /// unfinished or until its pool saves it. The region then loads on the GPU from the pool's
    /// buffer alone, in command order after those writes and without waiting for them: the buffer
    /// takes what the CPU stored before the load, and a later store marks the region again. An image
    /// that cannot load there took each buffer write from guest memory, which holds it. Staged
    /// texels are in the storage by then: only an image ahead of its storage has them, and
    /// `load_stores` wrote them.
    fn reload_with_buffer_writes(
        &mut self,
        factory: &GuestImages,
        address: PoolAddress,
        (region, large): (u32, LargeLevels),
        (pools, entry): (&mut crate::pools::HostPools, &'static str),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let bytes = self.image.region_bytes(region);
        let bytes = address.address + bytes.start..address.address + bytes.end;
        if !pools.guest_memory_holds_writes(&bytes) {
            let from = (address, region);
            match self.load_from_pool(factory, from, (&mut *pools, entry), recorder)? {
                GpuLoad::Recorded => {
                    self.leave_snapshot();
                    return Ok(());
                }
                GpuLoad::Finalized => return Ok(()),
                _ => {
                    pools.save_finished_writes(&bytes)?;
                }
            }
        }
        self.reload(factory, address, (region, large), recorder)
    }
    /// Loads region `region` on the GPU in command order from the pool's buffer over the storage
    /// at `address`, which holds every buffer write recorded so far. `entry` names the request in a
    /// fault.
    fn load_from_pool(
        &mut self,
        factory: &GuestImages,
        (address, region): (PoolAddress, u32),
        (pools, entry): (&mut crate::pools::HostPools, &'static str),
        recorder: &mut DriverRecorder,
    ) -> Result<GpuLoad, HostDriverError> {
        let Some(copy) = self.pitch else {
            return factory.load_on_gpu(
                &mut self.image,
                (address, region),
                |span, recorder| pools.image_range(span, entry, recorder),
                recorder,
            );
        };
        let bytes = self.image.region_bytes(region);
        let load = self.image.begin_load(bytes, recorder);
        factory.load_pitch(
            &mut self.image,
            (address, copy, load),
            |span, recorder| pools.pitch_range(span, entry, recorder),
            recorder,
        )?;
        Ok(GpuLoad::Recorded)
    }
    /// A load gave a region of the image bytes that the snapshot of its save lacks, so the snapshot
    /// ends. A snapshot that outlasts `SurfaceSave::changed` belongs to an image of one region,
    /// whose GPU writes that load replaced.
    fn leave_snapshot(&mut self) {
        let Some(save) = &self.save else {
            return;
        };
        if !save.is_saved() {
            if !save.is_cpu_read_after_saves() {
                save.changed();
                return;
            }
            save.writes_replaced();
        }
        save.leave_write_backs();
    }
    /// `load_written` where the storage can lack GPU writes: loads only what the CPU stored, or
    /// the whole region where the save cannot tell that from those writes.
    fn load_stores(
        &mut self,
        factory: &GuestImages,
        address: PoolAddress,
        region: u32,
        pools: (&mut crate::pools::HostPools, &'static str),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if let Some(tracking) = &self.tracking {
            tracking.regions.arm(region)?;
        }
        if let Some(save) = &self.save
            && save.load_stores(&mut self.image, region, recorder)?
        {
            return Ok(());
        }
        let region = (region, LargeLevels::Convert);
        self.reload_with_buffer_writes(factory, address, region, pools, recorder)
    }
    /// Whether the storage holds every GPU write to the surface, whose save is `save`: those a
    /// block target holds are in neither the image nor the storage.
    fn is_saved(&self, save: &SurfaceSave) -> bool {
        save.is_saved()
            && !self
                .block_targets
                .iter()
                .any(block_targets::BlockTarget::is_rendered)
    }
    /// The storage holds every GPU write to the image: the save's protection and snapshot end.
    fn saved(&mut self) -> Result<(), HostDriverError> {
        self.ahead_of_storage = false;
        self.logged = false;
        if let Some(save) = &self.save {
            save.end_saves();
            if let Some(tracking) = &self.tracking {
                tracking.regions.end_protection(save)?;
            }
        }
        Ok(())
    }
    /// The commands that give a virtual image its first texels were sent to `recorder`.
    fn first_loaded(&mut self, recorder: &mut DriverRecorder) {
        self.load_state = VirtualLoadState::Loaded;
        self.image.first_texels_sent(recorder);
    }
}
/// A tracked surface's regions.
struct Tracking {
    /// Shared with the surface's save, which event polls protect the storage through.
    regions: Arc<ImageTracking>,
    /// The marked regions that load at the surface's next use, unarmed until then; each at
    /// most once, so no more entries than the surface has regions.
    stale: Vec<u32>,
}
/// The loads of written pool bytes into the images over them, from their begin until they are
/// made (`HostImages::begin_storage_loads`).
#[must_use = "the bytes of a load that is never made are never saved"]
pub(crate) struct StorageLoads {
    written: std::ops::Range<u64>,
    pages: Option<page_aliases::BufferPageLoads>,
    surfaces: SmallVec<[SurfaceLoad; 2]>,
}
/// A load of `bytes` of the storage of `surface` that is made with the write that caused it.
struct SurfaceLoad {
    surface: u32,
    bytes: std::ops::Range<u64>,
    load: jinnxd_gpu::PendingLoad,
    /// Whether the snapshot of the surface's save takes the bytes too.
    renews_snapshot: bool,
}
/// The fields of a texture and view that a view of the surface's image shows.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ViewKey {
    description: Description,
    view: View,
    /// The level and layer of the surface at which the texture starts.
    at: (u32, u32),
}

impl HostImages {
    pub(crate) fn new(unsaved_surfaces: Arc<UnsavedSurfaces>) -> Self {
        Self {
            images: Vec::new(),
            pending_pages: HashMap::new(),
            page_aliases: Default::default(),
            writes: SurfaceWrites::default(),
            paged_overlap_writes: 0,
            storage_changes: storage_claims::StorageChanges::default(),
            by_storage: StorageIndex::default(),
            in_use: StorageIndex::default(),
            factory: None,
            parts: None,
            unsaveable_logged: false,
            marks: Arc::default(),
            kept_stores: Arc::default(),
            handled_stores: Vec::new(),
            handled: Vec::new(),
            overlapping: Vec::new(),
            dormant_slots: Vec::new(),
            moved_slots: Vec::new(),
            restored_slots: Vec::new(),
            waiting: waiting::WaitingLevels::default(),
            widened: false,
            lost_writes: HashSet::new(),
            rendered_block_targets: Vec::new(),
            cpu_read_writes: Vec::new(),
            first_writes: Vec::new(),
            write_number: 0,
            write_backs: Vec::new(),
            unsaved_surfaces,
            pending_eviction_saves: Vec::new(),
            page_claim: None,
            reaper: HostReaper::default(),
            kept: kept::KeptImages::default(),
            converted: HashMap::new(),
            frame: 0,
            paged_resident_bytes: 0,
            resident_images: Vec::new(),
            evict_cooldown: None,
        }
    }

    /// Clears the eviction scan cooldown after an external change that may unpin resident images.
    pub(crate) fn invalidate_eviction_cooldown(&mut self) {
        self.evict_cooldown = None;
    }

    /// Ends `host`, whose surface ended or left it. An image that still holds the conversion
    /// of the bytes it loaded, and nothing a save or a block target must bring out of it, is
    /// kept for a texture of the same bytes; the rest of the host, or all of it, drops on the
    /// reaper thread.
    fn retire(&mut self, host: Host) {
        let converted_from = host
            .image
            .converted_from()
            .filter(|_| !host.ahead_of_storage && host.save.is_none())
            .filter(|_| host.block_targets.is_empty());
        let Some(converted_from) = converted_from else {
            self.reaper.retire(host);
            return;
        };
        let Host {
            image,
            views,
            display,
            sampled,
            access_images,
            tracking,
            ..
        } = host;
        self.kept.keep(converted_from, image, self.frame);
        self.reaper
            .send(Box::new((views, display, sampled, access_images, tracking)));
    }
    /// The host image of a live surface that still holds the conversion of the bytes hashing
    /// to `hash` and is an image of texture `info`.
    fn converted_twin(
        &self,
        hash: u128,
        info: &jinnxd_gpu::TextureInfo,
    ) -> Result<Option<&GuestImage>, HostDriverError> {
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        for &listed in self.converted.get(&hash).into_iter().flatten().rev() {
            let Some(host) = self.images[listed as usize]
                .as_ref()
                .and_then(|image| image.host.as_ref())
            else {
                continue;
            };
            if host.image.converted_from() == Some(hash)
                && factory.serves(&host.image, info, jinnxd_gpu::DeclaredViews::Formats(&[]))?
            {
                return Ok(Some(&host.image));
            }
        }
        Ok(None)
    }
    /// Drops the kept images a present no longer keeps (`kept::KeptImages::pop_excess`), and
    /// under device memory pressure all of them, before any live image is evicted. Returns
    /// the device-local bytes dropped.
    fn trim_kept(&mut self, budget: Option<(u64, u64)>, pressed: bool) -> u64 {
        let mut dropped = 0;
        while let Some((image, bytes)) =
            self.kept
                .pop_excess(self.frame, budget.map(|(_, budget)| budget), pressed)
        {
            dropped += bytes;
            self.reaper.send(Box::new(image));
        }
        dropped
    }

    /// Installs `host` on surface `id` and records `id` in `resident_images`.
    fn install_host(&mut self, id: u32, host: Host) {
        let slot = self.resident_images.len();
        self.resident_images.push(id);
        let image = self.image_mut(id);
        debug_assert!(image.host.is_none() && image.resident_slot.is_none());
        image.host = Some(host);
        image.resident_slot = Some(slot);
        self.count_paged(id);
        self.list_in_use(id);
    }
    /// `HostImage::count_paged` of surface `id`.
    fn count_paged(&mut self, id: u32) {
        self.images[id as usize]
            .as_mut()
            .expect("a listed image")
            .count_paged(&mut self.paged_resident_bytes);
    }

    /// Takes surface `id`'s host image, removing `id` from `resident_images` in O(1).
    fn take_host(&mut self, id: u32) -> Option<Host> {
        let (host, resident_slot) = {
            let image = self.images.get_mut(id as usize)?.as_mut()?;
            (image.host.take(), image.resident_slot.take())
        };
        if let Some(host) = &host {
            self.paged_resident_bytes -= host.paged_bytes;
        }
        if let Some(hash) = host.as_ref().and_then(|host| host.listed_conversion)
            && let std::collections::hash_map::Entry::Occupied(mut listed) =
                self.converted.entry(hash)
        {
            listed.get_mut().retain(|&listed| listed != id);
            if listed.get().is_empty() {
                listed.remove();
            }
        }
        if let Some(slot) = resident_slot {
            let removed = self.resident_images.swap_remove(slot);
            debug_assert_eq!(removed, id);
            if let Some(&moved_id) = self.resident_images.get(slot)
                && let Some(moved) = self
                    .images
                    .get_mut(moved_id as usize)
                    .and_then(Option::as_mut)
            {
                moved.resident_slot = Some(slot);
            }
        }
        self.list_in_use(id);
        host
    }

    /// Completes any in-flight asynchronous eviction writebacks whose GPU copy has finished.
    fn poll_pending_eviction_saves(&mut self) -> Result<(), HostDriverError> {
        if self.pending_eviction_saves.is_empty() {
            return Ok(());
        }
        let Some(parts) = self.parts.as_ref() else {
            return Ok(());
        };
        let mut i = 0;
        while i < self.pending_eviction_saves.len() {
            if self.pending_eviction_saves[i].is_ready(parts) {
                let pending = self.pending_eviction_saves.swap_remove(i);
                self.storage_changes.departures += 1;
                pending.finish()?;
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    /// Waits for and writes back any in-flight eviction save overlapping `span`.
    pub(super) fn flush_pending_eviction_saves_for_span(
        &mut self,
        span: std::ops::Range<u64>,
    ) -> Result<(), HostDriverError> {
        if self.pending_eviction_saves.is_empty() || span.is_empty() {
            return Ok(());
        }
        let mut i = 0;
        while i < self.pending_eviction_saves.len() {
            if self.pending_eviction_saves[i].overlaps(&span) {
                let pending = self.pending_eviction_saves.swap_remove(i);
                self.storage_changes.departures += 1;
                pending.finish()?;
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    /// Waits for and writes back any in-flight eviction save overlapping `mappings`.
    pub(super) fn flush_pending_eviction_saves_for_mappings(
        &mut self,
        mappings: &[ImagePageMapping],
    ) -> Result<(), HostDriverError> {
        if self.pending_eviction_saves.is_empty() {
            return Ok(());
        }
        for m in mappings {
            if let Some(at) = m.address
                && m.size != 0
            {
                self.flush_pending_eviction_saves_for_span(at.address..at.address + m.size)?;
            }
        }
        Ok(())
    }

    /// Waits for and writes back any in-flight eviction save overlapping the storage or the
    /// mapped pages of `images`.
    pub(crate) fn flush_pending_eviction_saves_for_images(
        &mut self,
        images: &[u32],
    ) -> Result<(), HostDriverError> {
        for &id in images {
            if self.pending_eviction_saves.is_empty() {
                return Ok(());
            }
            let Some(image) = self.images.get(id as usize).and_then(Option::as_ref) else {
                continue;
            };
            if let Backing::Storage(storage) = image.backing {
                let span = storage.address..storage.address + image.size;
                self.flush_pending_eviction_saves_for_span(span)?;
            } else if let Some(pages) = self.pending_pages.get(&id).cloned() {
                self.flush_pending_eviction_saves_for_mappings(&pages)?;
            }
        }
        Ok(())
    }

    /// Records that `surface` was used in the current frame for LRU eviction.
    pub(crate) fn touch(&mut self, surface: u32) {
        let frame = self.frame;
        if let Some(image) = self
            .images
            .get_mut(surface as usize)
            .and_then(Option::as_mut)
        {
            image.last_used_frame = frame;
        }
    }
    /// The frame the uses recorded now (`touch`) belong to.
    pub(crate) fn current_frame(&self) -> u64 {
        self.frame
    }
    /// Records that the owning surface of `image` was used in the current frame for LRU eviction.
    pub(crate) fn touch_image(&mut self, image: u32) {
        let surface = self.surface_of(image).surface;
        self.touch(surface);
    }

    /// Evicts idle host images oldest-first when device-local VRAM usage exceeds budget pressure,
    /// saving any surviving GPU writes on departing paged virtual images first. Returns any
    /// texture pool slots whose cached view resolutions must be dropped, plus whether any host
    /// image was evicted.
    /// `budget` is the device-local `(usage, budget)` the present read, its usage without
    /// `held_free`, the free bytes of image memory a running title holds. In such memory an evicted
    /// image's range serves the next image at no cost, so superseded images leave without
    /// pressure too.
    pub(crate) fn evict_under_budget_pressure(
        &mut self,
        device: &jinnxd_vulkan::Device,
        budget: Option<(u64, u64)>,
        held_free: Option<u64>,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
        is_pinned: impl Fn(u32) -> bool,
    ) -> Result<(Vec<(u32, u32)>, bool), HostDriverError> {
        self.frame += 1;
        self.poll_pending_eviction_saves()?;
        let local_bytes = device
            .memory_stats()
            .device_local_bytes
            .saturating_sub(held_free.unwrap_or(0));
        let Some(mut round) = self.eviction_round(local_bytes, budget) else {
            self.trim_kept(budget, false);
            if held_free.is_none() || !self.frame.is_multiple_of(SUPERSEDED_INTERVAL_FRAMES) {
                return Ok((Vec::new(), false));
            }
            let mut round = EvictionRound::of_superseded_images(self.paged_resident_bytes);
            self.evict_superseded(&mut round);
            return self.retire_evicted(round.evict_ids, &round.paged_readback, pools, recorder);
        };
        let dropped = self.trim_kept(budget, round.vram_pressure);
        round.usage = round.usage.saturating_sub(dropped);
        // Superseded paged images first: they come from a queue, so frames where they relieve
        // pressure scan no table.
        self.evict_superseded(&mut round);
        // Scan the image table while either VRAM or paged pressure remains after superseded
        // images.
        let vram_remaining = round.vram_pressure && round.usage > round.target;
        let paged_remaining = round.paged_pressure && round.paged_bytes > round.paged_target;
        if (vram_remaining || paged_remaining)
            && (round.free_count < round.max_free
                || round.paged_readback.len() < round.readback_budget)
            && !self
                .evict_cooldown
                .is_some_and(|cooldown| cooldown.allows_skip(self.frame, vram_remaining, &round))
        {
            self.evict_idle(&mut round, &is_pinned);
        }
        self.retire_evicted(round.evict_ids, &round.paged_readback, pools, recorder)
    }

    /// The limits of this present's eviction round, or none without VRAM or paged pressure.
    fn eviction_round(
        &self,
        local_bytes: u64,
        budget: Option<(u64, u64)>,
    ) -> Option<EvictionRound> {
        const EVICT_TRIGGER_PERCENT: u64 = 84;
        const EVICT_READBACK_PERCENT: u64 = 88;
        const EVICT_CRITICAL_PERCENT: u64 = 92;
        const EVICT_TARGET_PERCENT: u64 = 76;
        const IDLE_FRAMES: u64 = 120;
        const HIGH_PRESSURE_IDLE_FRAMES: u64 = 60;
        const CRITICAL_PRESSURE_IDLE_FRAMES: u64 = 16;
        const PAGED_PROACTIVE_IDLE_FRAMES: u64 = 45;
        const PAGED_HARD_IDLE_FRAMES: u64 = 16;
        const MAX_FREE_PER_FRAME: usize = 64;
        const MAX_READBACK_PER_FRAME: usize = 16;
        const MAX_PROACTIVE_FREE_PER_FRAME: usize = 24;
        const MAX_PROACTIVE_READBACK_PER_FRAME: usize = 8;
        const MAX_PENDING_EVICTION_SAVES: usize = 32;
        /// Divides the budget into the bytes paged hosts hold before they are evicted without
        /// VRAM pressure, within the two bounds below.
        const PAGED_SOFT_CAP_BUDGET_SHARE: u64 = 3;
        const PAGED_SOFT_CAP_MIN_BYTES: u64 = 512 << 20;
        const PAGED_SOFT_CAP_MAX_BYTES: u64 = 4096 << 20;

        let paged_bytes = self.paged_resident_bytes;
        let (budget_usage, budget) = budget?;
        let usage = budget_usage.max(local_bytes);
        let paged_soft_cap = (budget / PAGED_SOFT_CAP_BUDGET_SHARE)
            .clamp(PAGED_SOFT_CAP_MIN_BYTES, PAGED_SOFT_CAP_MAX_BYTES);
        // The hard cap is a third above the soft cap; eviction stops at three quarters of it.
        let paged_hard_cap = paged_soft_cap + paged_soft_cap / 3;
        let paged_target = paged_soft_cap * 3 / 4;
        let vram_pressure = usage > budget.saturating_mul(EVICT_TRIGGER_PERCENT) / 100;
        let paged_pressure = paged_bytes > paged_soft_cap;
        if !vram_pressure && !paged_pressure {
            return None;
        }
        let critical_pressure = usage > budget.saturating_mul(EVICT_CRITICAL_PERCENT) / 100;
        let allow_readback =
            usage > budget.saturating_mul(EVICT_READBACK_PERCENT) / 100 || paged_pressure;
        let idle_frames = if critical_pressure {
            CRITICAL_PRESSURE_IDLE_FRAMES
        } else if vram_pressure && allow_readback {
            HIGH_PRESSURE_IDLE_FRAMES
        } else if vram_pressure {
            IDLE_FRAMES
        } else if paged_bytes > paged_hard_cap {
            PAGED_HARD_IDLE_FRAMES
        } else {
            PAGED_PROACTIVE_IDLE_FRAMES
        };
        let target = budget.saturating_mul(EVICT_TARGET_PERCENT) / 100;
        let max_free = if vram_pressure {
            MAX_FREE_PER_FRAME
        } else {
            MAX_PROACTIVE_FREE_PER_FRAME
        };
        let max_readback = if vram_pressure {
            MAX_READBACK_PER_FRAME
        } else {
            MAX_PROACTIVE_READBACK_PER_FRAME
        };
        let readback_budget = MAX_PENDING_EVICTION_SAVES
            .saturating_sub(self.pending_eviction_saves.len())
            .min(max_readback);
        Some(EvictionRound {
            vram_pressure,
            paged_pressure,
            allow_readback,
            idle_frames,
            usage,
            target,
            paged_bytes,
            paged_target,
            max_free,
            readback_budget,
            free_count: 0,
            evict_ids: Vec::new(),
            paged_readback: Vec::new(),
        })
    }

    /// Chooses idle superseded paged images from the queue of superseded images.
    fn evict_superseded(&mut self, round: &mut EvictionRound) {
        let mut deferred = Vec::new();
        let queued = self.page_aliases.superseded_len();
        for _ in 0..queued {
            let vram_done = !round.vram_pressure || round.usage <= round.target;
            let paged_done = !round.paged_pressure || round.paged_bytes <= round.paged_target;
            if (vram_done && paged_done)
                || (round.free_count >= round.max_free
                    && round.paged_readback.len() >= round.readback_budget)
            {
                break;
            }
            let Some(id) = self.page_aliases.pop_superseded() else {
                break;
            };
            let Some(image) = self.images.get(id as usize).and_then(Option::as_ref) else {
                continue;
            };
            let Some(host) = image.host.as_ref() else {
                continue;
            };
            if image.backing != Backing::Paged || !self.page_aliases.is_superseded(id) {
                continue;
            }
            if image.retained_names != 0 || image.last_used_frame + round.idle_frames >= self.frame
            {
                deferred.push(id);
                continue;
            }
            let size = host.image.resident_bytes();
            let check_paged = host.ahead_of_storage;
            let needs_readback = if check_paged {
                self.paged_image_has_live_writes(id)
            } else {
                false
            };
            if needs_readback {
                if !round.allow_readback || round.paged_readback.len() >= round.readback_budget {
                    deferred.push(id);
                    continue;
                }
                round.paged_readback.push(id);
            } else {
                if round.free_count >= round.max_free {
                    deferred.push(id);
                    continue;
                }
                round.free_count += 1;
            }
            round.evict_ids.push(id);
            round.usage = round.usage.saturating_sub(size);
            round.paged_bytes = round.paged_bytes.saturating_sub(size);
        }
        for id in deferred {
            self.page_aliases.requeue_superseded(id);
        }
    }

    /// Chooses idle images from the resident host table, those without writes to save first, then
    /// the least recently used and the largest. Under paged pressure without remaining VRAM
    /// pressure, only paged images with resident pages are considered.
    fn evict_idle(&mut self, round: &mut EvictionRound, is_pinned: &impl Fn(u32) -> bool) {
        const MAX_COOLDOWN_FRAMES: u64 = 30;
        let vram_needed = round.vram_pressure && round.usage > round.target;
        let mut eligible = Vec::new();
        let mut next_ready = u64::MAX;
        for &id in &self.resident_images {
            let Some(image) = self.images.get(id as usize).and_then(Option::as_ref) else {
                continue;
            };
            let Some(host) = image.host.as_ref() else {
                continue;
            };
            let is_paged = image.backing.is_paged();
            let size = host.image.resident_bytes();
            if !vram_needed && (!is_paged || size == 0) {
                continue;
            }
            if (host.ahead_of_storage && !matches!(image.backing, Backing::Paged))
                || image.retained_names != 0
            {
                continue;
            }
            let ready_frame = image
                .last_used_frame
                .saturating_add(round.idle_frames)
                .saturating_add(1);
            if ready_frame > self.frame {
                next_ready = next_ready.min(ready_frame);
                continue;
            }
            let pinned = is_pinned(id);
            let check_paged = host.ahead_of_storage
                && image.backing == Backing::Paged
                && !self.page_aliases.has_no_recorded_live_writes(id);
            if pinned && !image.dormant && !self.page_aliases.is_superseded(id) {
                continue;
            }
            if check_paged && !round.allow_readback {
                continue;
            }
            if !round.evict_ids.is_empty() && round.evict_ids.contains(&id) {
                continue;
            }
            eligible.push((id, check_paged, is_paged, image.last_used_frame, size));
        }
        if eligible.is_empty() {
            let resume_frame = next_ready.min(self.frame.saturating_add(MAX_COOLDOWN_FRAMES));
            self.evict_cooldown = Some(EvictCooldown {
                resume_frame,
                vram_needed,
                allow_readback: round.allow_readback,
                idle_frames: round.idle_frames,
            });
            return;
        }
        self.evict_cooldown = None;
        let mut candidates = Vec::with_capacity(eligible.len());
        for (id, check_paged, is_paged, last_used, size) in eligible {
            let needs_readback = if check_paged {
                self.paged_image_has_live_writes(id)
            } else {
                false
            };
            candidates.push((needs_readback, last_used, size, id, is_paged));
        }
        candidates.sort_unstable_by_key(|&(needs_readback, last_used, size, _, _)| {
            (needs_readback, last_used, std::cmp::Reverse(size))
        });
        for (needs_readback, _, size, id, is_paged) in candidates {
            let vram_done = !round.vram_pressure || round.usage <= round.target;
            let paged_done = !round.paged_pressure || round.paged_bytes <= round.paged_target;
            if vram_done && paged_done {
                break;
            }
            if vram_done && (!is_paged || size == 0) {
                continue;
            }
            if round.free_count >= round.max_free
                && round.paged_readback.len() >= round.readback_budget
            {
                break;
            }
            if needs_readback {
                if round.paged_readback.len() >= round.readback_budget {
                    continue;
                }
                round.paged_readback.push(id);
            } else {
                if round.free_count >= round.max_free {
                    continue;
                }
                round.free_count += 1;
            }
            round.evict_ids.push(id);
            round.usage = round.usage.saturating_sub(size);
            if is_paged {
                round.paged_bytes = round.paged_bytes.saturating_sub(size);
            }
        }
    }

    /// Evicts the chosen images, saving the live writes of `paged_readback` first.
    fn retire_evicted(
        &mut self,
        evict_ids: Vec<u32>,
        paged_readback: &[u32],
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(Vec<(u32, u32)>, bool), HostDriverError> {
        let mut evicted_slots = Vec::new();
        let mut evicted_any = false;
        if !evict_ids.is_empty() {
            if !paged_readback.is_empty() {
                self.store_evicted_pages(paged_readback.iter().copied(), pools, recorder)?;
            }
            for id in evict_ids {
                let Some(host) = self.take_host(id) else {
                    continue;
                };
                let reason = match self.page_aliases.is_superseded(id) {
                    true => Evicted::Superseded,
                    false => Evicted::Idle,
                };
                let image = self.image_mut(id);
                image.evicted = Some(reason);
                evicted_slots.extend_from_slice(&image.named);
                if image.backing.is_paged() {
                    let mappings = host.image.page_mappings();
                    self.pending_pages.insert(id, mappings);
                    self.page_aliases.remove(id);
                }
                self.unsaved_surfaces.unlist(id);
                self.reaper.retire(host);
                evicted_any = true;
            }
            if evicted_any {
                self.writes.registration += 1;
                self.evict_cooldown = None;
            }
        }
        Ok((evicted_slots, evicted_any))
    }
    /// Takes what creates the images, when the executor starts.
    pub(crate) fn start(&mut self, factory: GuestImages, parts: Arc<Parts>) {
        factory.open_saves().start(&parts);
        self.factory = Some(factory);
        self.parts = Some(parts);
    }
    /// Learns of a new image, and makes the images it absorbs subresources of it. An absorbed
    /// surface with GPU writes its storage lacks is saved into its storage first where its save
    /// holds them all; the new image is listed unsaved when one keeps writes its storage lacks.
    /// True when an absorbed image had a host image, whose views the bound targets may hold.
    ///
    /// # Errors
    /// Returns the error of an absorbed surface's save.
    pub(crate) fn add(&mut self, image: NewImage) -> Result<bool, HostDriverError> {
        let index = image.id as usize;
        if self.images.len() <= index {
            self.images.resize_with(index + 1, || None);
        }
        self.images[index] = Some(HostImage {
            pool: image.pool,
            address: image.address,
            size: image.size,
            description: image.description,
            backing: Backing::Unmapped,
            views: surface_views::SurfaceViews::of(&image.description),
            host: None,
            surface: image.surface,
            dormant: false,
            in_use: false,
            named: Vec::new(),
            retained_names: 0,
            last_used_frame: self.frame,
            evicted: None,
            resident_slot: None,
        });
        match image.surface {
            Some(part) => self.declare_part(part.surface, &image.description),
            None => {
                if image.backing.is_paged() {
                    self.pending_pages.insert(image.id, image.pages);
                }
                self.attach(image.id, image.backing);
            }
        }
        let mut ended = false;
        for (absorbed, subresource) in image.absorbed {
            if self
                .images
                .get(absorbed as usize)
                .is_none_or(Option::is_none)
            {
                continue;
            }
            let host = self.take_host(absorbed);
            let Some(Some(old)) = self.images.get_mut(absorbed as usize) else {
                continue;
            };
            old.surface = Some(subresource);
            let lost = match &host {
                Some(host) if host.ahead_of_storage => match &host.save {
                    Some(save) => {
                        save.save()?;
                        !save.is_saved()
                    }
                    None => true,
                },
                _ => false,
            };
            if lost && self.lost_writes.insert((old.address, image.address)) {
                lost_writes(old, image.address, &image.description);
            }
            if self.unsaved_surfaces.any([absorbed]) {
                if lost {
                    self.unsaved_surfaces.list(image.id, None);
                } else {
                    self.unsaved_surfaces.unlist(absorbed);
                }
            }
            let mut named = std::mem::take(&mut old.named);
            let retained_names = std::mem::take(&mut old.retained_names);
            let views = std::mem::replace(
                &mut old.views,
                surface_views::SurfaceViews::of(&old.description),
            );
            self.moved_slots.extend_from_slice(&named);
            let surface = self.image_mut(image.id);
            surface.views.absorb(&views);
            surface.named.append(&mut named);
            surface.retained_names += retained_names;
            ended |= host.is_some();
            self.page_aliases.remove(absorbed);
            self.pending_pages.remove(&absorbed);
            self.detach(absorbed);
            if let Some(host) = host {
                self.retire(host);
            }
        }
        if let (None, Backing::Storage(storage)) = (image.surface, image.backing) {
            ended |= self.place(image.id, storage.address..storage.address + image.size);
        }
        Ok(ended)
    }
    /// The game made a texture of image `id` again. When another surface was placed over any
    /// part of the image's surface since its last wake, the surface is awake again and owns the
    /// image's bytes. True when a host image ended, whose views the bound targets may hold.
    pub(crate) fn place_again(&mut self, id: u32) -> bool {
        let Some(surface) = self.listed_surface(id) else {
            return false;
        };
        let (offset, size) = {
            let image = self.image(id);
            (image.address - self.image(surface).address, image.size)
        };
        let owner = self.image_mut(surface);
        let (true, Backing::Storage(storage)) = (owner.dormant, owner.backing) else {
            return false;
        };
        owner.dormant = false;
        self.list_in_use(surface);
        let start = storage.address + offset;
        self.place(surface, start..start + size)
    }
    /// Surface `id` now owns the process memory `bytes` of its storage: the other surfaces whose
    /// storage overlaps them turn dormant, except those holding GPU writes their storage lacks.
    /// True when a host image ended, whose views the bound targets may hold.
    fn place(&mut self, id: u32, bytes: std::ops::Range<u64>) -> bool {
        let mut overlapping = std::mem::take(&mut self.overlapping);
        overlapping.clear();
        self.in_use
            .overlapping(bytes.start, bytes.end, &mut overlapping);
        let mut ended = false;
        for other in overlapping.drain(..) {
            if other == id || self.unsaved_surfaces.any([other]) {
                continue;
            }
            let retire_unnamed = {
                let image = self.images[other as usize]
                    .as_mut()
                    .expect("a listed image");
                if image
                    .host
                    .as_ref()
                    .is_some_and(|host| host.ahead_of_storage)
                {
                    continue;
                }
                image.dormant = true;
                if image.named.is_empty() && image.retained_names == 0 {
                    true
                } else {
                    if let Some(host) = &mut image.host {
                        host.tracking = None;
                    }
                    self.dormant_slots.extend_from_slice(&image.named);
                    false
                }
            };
            self.evict_cooldown = None;
            if retire_unnamed && let Some(host) = self.take_host(other) {
                self.retire(host);
                ended = true;
            }
            self.list_in_use(other);
        }
        self.overlapping = overlapping;
        ended
    }
    /// The registration at `slot` of texture pool `pool` names image `id`. A dormant surface
    /// wakes at its next use.
    pub(crate) fn name(&mut self, id: u32, slot: (u32, u32)) {
        let Some(surface) = self.listed_surface(id) else {
            return;
        };
        let image = self.image_mut(surface);
        image.named.push(slot);
        image.dormant = false;
        self.list_in_use(surface);
    }
    /// Retains the surface for a registration saved by a parked submission.
    pub(crate) fn retain_name(&mut self, id: u32) {
        if let Some(surface) = self.listed_surface(id) {
            self.image_mut(surface).retained_names += 1;
        }
    }
    pub(crate) fn release_name(&mut self, id: u32) -> bool {
        let Some(surface) = self.listed_surface(id) else {
            return false;
        };
        let image = self.image_mut(surface);
        image.retained_names -= 1;
        if image.retained_names == 0 {
            self.evict_cooldown = None;
        }
        self.drop_unnamed_dormant_host(surface)
    }
    /// Whether image `id` is of a surface whose host image was evicted after other images'
    /// GPU writes superseded its writes, and which no draw has named since: a render target whose
    /// memory the game gave to others.
    pub(crate) fn superseded(&self, id: u32) -> bool {
        self.listed_surface(id)
            .is_some_and(|surface| self.image(surface).evicted == Some(Evicted::Superseded))
    }
    pub(crate) fn dormant(&self, id: u32) -> bool {
        self.listed_surface(id)
            .is_some_and(|surface| self.image(surface).dormant)
    }
    /// The registration at `slot` of texture pool `pool` no longer names image `id`. A dormant
    /// surface no slot names loses its host image; true when one ended, whose views the bound
    /// targets may hold.
    pub(crate) fn unname(&mut self, id: u32, (pool, slot): (u32, u32)) -> bool {
        let Some(surface) = self.listed_surface(id) else {
            return false;
        };
        let image = self.image_mut(surface);
        if let Some(at) = image.named.iter().position(|&named| named == (pool, slot)) {
            image.named.swap_remove(at);
        }
        if image.named.is_empty() {
            self.evict_cooldown = None;
        }
        self.drop_unnamed_dormant_host(surface)
    }
    /// Retires the host image of dormant surface `surface` that no name holds; true when one
    /// ended.
    fn drop_unnamed_dormant_host(&mut self, surface: u32) -> bool {
        let image = self.image(surface);
        if !image.dormant || !image.named.is_empty() || image.retained_names != 0 {
            return false;
        }
        let Some(host) = self.take_host(surface) else {
            return false;
        };
        self.retire(host);
        true
    }
    /// Wakes image `id`'s surface when it is dormant, or awake with a host image that follows no
    /// writes yet, a bound handle naming it: it is tracked again from a full load, recorded now.
    pub(crate) fn wake_named(
        &mut self,
        id: u32,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(surface) = self.listed_surface(id) else {
            return Ok(());
        };
        let image = self.image(surface);
        let asleep = image.dormant
            || image
                .host
                .as_ref()
                .is_some_and(|host| host.tracking.is_none());
        let (true, Backing::Storage(storage)) = (asleep, image.backing) else {
            return Ok(());
        };
        self.prepare(surface, storage, Reach::Used, pools, recorder)
    }
    /// The texture pool slots, by pool and slot, whose registrations name `surface` or its
    /// subresources.
    pub(crate) fn named_slots(&self, surface: u32) -> &[(u32, u32)] {
        self.images
            .get(surface as usize)
            .and_then(Option::as_ref)
            .map_or(&[], |image| &image.named)
    }
    /// The surface of image `id`, when the executor has the image.
    pub(crate) fn listed_surface(&self, id: u32) -> Option<u32> {
        let listed = self.images.get(id as usize).is_some_and(Option::is_some);
        (id != 0 && listed).then(|| self.surface_of(id).surface)
    }
    /// Whether a write of image `id` through a view of base level `level` within `rectangle`
    /// registers what a write of the whole view registers (`written`): the surface lies in pool
    /// storage, where the region decides nothing, or the rectangle covers the level.
    pub(crate) fn writes_whole_view(
        &self,
        id: u32,
        level: u32,
        rectangle: Option<[u32; 4]>,
    ) -> bool {
        self.images
            .get(self.surface_of(id).surface as usize)
            .and_then(Option::as_ref)
            .is_some_and(|image| {
                matches!(image.backing, Backing::Storage(_))
                    || !partial_rectangle(&image.description, level, rectangle)
            })
    }
    /// The surface that holds image `id`'s bytes, and where.
    pub(crate) fn surface_of(&self, id: u32) -> Subresource {
        self.images
            .get(id as usize)
            .and_then(Option::as_ref)
            .and_then(|image| image.surface)
            .unwrap_or(Subresource {
                surface: id,
                level: 0,
                layer: 0,
            })
    }
    /// Gives surface `id` its storage, and lists it by its storage.
    fn attach(&mut self, id: u32, backing: Backing) {
        let image = self.image_mut(id);
        image.backing = backing;
        let size = image.size;
        self.count_paged(id);
        if let Backing::Storage(storage) = backing {
            self.by_storage
                .insert(storage.address, storage.address + size, id);
            self.storage_changes.arrivals += 1;
        }
        self.list_in_use(id);
    }
    /// Lists surface `id` in `in_use` or removes it, after a change of its storage, its host
    /// image or its dormancy.
    fn list_in_use(&mut self, id: u32) {
        let Some(Some(image)) = self.images.get_mut(id as usize) else {
            return;
        };
        let Backing::Storage(storage) = image.backing else {
            return;
        };
        let in_use = image.host.is_some() || !image.dormant;
        if std::mem::replace(&mut image.in_use, in_use) == in_use {
            return;
        }
        let end = storage.address + image.size;
        match in_use {
            true => self.in_use.insert(storage.address, end, id),
            false => self.in_use.remove(storage.address, end, id),
        }
    }
    /// Removes surface `id` from its storage's list.
    fn detach(&mut self, id: u32) {
        let Some(Some(image)) = self.images.get_mut(id as usize) else {
            return;
        };
        let size = image.size;
        let old = std::mem::replace(&mut image.backing, Backing::Unmapped);
        let in_use = std::mem::take(&mut image.in_use);
        self.count_paged(id);
        if let Backing::Storage(storage) = old {
            let end = storage.address + size;
            self.by_storage.remove(storage.address, end, id);
            if in_use {
                self.in_use.remove(storage.address, end, id);
            }
            self.storage_changes.departures += 1;
        }
    }
    /// Drops the images of a finalized memory pool, retiring their host images off the executor
    /// thread so tracking teardown and Vulkan destruction do not stall `GPU.Back`.
    pub(crate) fn release(&mut self, ids: &[u32]) {
        self.unsaved_surfaces.drop_ids(ids);
        for &id in ids {
            self.page_aliases.remove(id);
            self.pending_pages.remove(&id);
            self.detach(id);
            let host = self.take_host(id);
            if let Some(slot) = self.images.get_mut(id as usize) {
                slot.take();
            }
            if let Some(host) = host {
                self.retire(host);
            }
        }
    }
    /// Whether the backing of this surface still lacks texels written by the GPU.
    pub(crate) fn needs_store(&self, id: u32) -> bool {
        self.images
            .get(id as usize)
            .and_then(Option::as_ref)
            .and_then(|image| image.host.as_ref())
            .is_some_and(|host| {
                host.ahead_of_storage && !host.save.as_ref().is_some_and(|save| host.is_saved(save))
            })
    }

    /// Packs rendered samples for readback.
    pub(crate) fn prepare_remap_store(
        &mut self,
        id: u32,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let image = self.images[id as usize]
            .as_mut()
            .expect("a rendered surface");
        image
            .host
            .as_ref()
            .expect("a rendered surface")
            .image
            .pack_sample_grid(recorder)
    }

    /// Saves a rendered surface's texels at their old physical address after its writes complete.
    pub(crate) fn store_before_remap(&self, id: u32) -> Result<(), HostDriverError> {
        let image = self.image(id);
        let Backing::Storage(storage) = image.backing else {
            return Err(unbacked(
                "nvnMemoryPoolMapVirtual",
                image,
                "missing physical storage",
            ));
        };
        let host = image.host.as_ref().expect("a rendered surface");
        if let Some(save) = &host.save {
            return save.save();
        }
        self.factory
            .as_ref()
            .expect("the executor starts before drawing")
            .store(
                &host.image,
                storage.pool_address(),
                self.parts
                    .as_ref()
                    .expect("the executor starts before drawing"),
            )
    }

    /// Updates only the affected pages. A later first use sees the final mapping even if
    /// the game mapped and released a physical pool before ever sampling this surface.
    pub(crate) fn map_pages(
        &mut self,
        change: &Rebacking,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.image_mut(change.id).backing = Backing::Paged;
        if let Some(pending) = self.pending_pages.get_mut(&change.id) {
            for &mapping in &change.pages {
                replace_pending_pages(pending, mapping);
            }
            return Ok(());
        }
        self.flush_pending_eviction_saves_for_mappings(&change.pages)?;
        self.load_deferred_virtual_storage(change.id, pools, recorder)?;
        load_ready_pages(&change.pages, pools, recorder)?;
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        let host = self.images[change.id as usize]
            .as_mut()
            .and_then(|image| image.host.as_mut())
            .ok_or_else(|| Box::new(UnknownImage(change.id)) as HostDriverError)?;
        block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
        let applied = factory.map_virtual(&mut host.image, &change.pages, recorder)?;
        self.count_paged(change.id);
        let image = self.image(change.id);
        let (address, size) = (image.address, image.size);
        self.map_physical_aliases(change.id, (address, size), &applied, pools, recorder)?;
        Ok(())
    }
    /// Moves image `id` to the storage a mapping change gave it; its host image is made and
    /// loaded again from that storage at its next use. `DrawResources::reback` writes it back
    /// first. Returns the registrations whose views or missing descriptors have changed.
    pub(crate) fn reback(
        &mut self,
        rebacking: &Rebacking,
    ) -> Result<&[(u32, u32)], HostDriverError> {
        let id = rebacking.id;
        if self.images.get(id as usize).is_none_or(Option::is_none) {
            return Err(Box::new(UnknownImage(id)));
        }
        self.unsaved_surfaces.unlist(id);
        self.page_aliases.remove(id);
        self.detach(id);
        self.attach(id, rebacking.backing);
        if let Some(host) = self.take_host(id) {
            self.retire(host);
        }
        Ok(&self.image(id).named)
    }
    /// Each image's id, GPU address and description.
    pub(crate) fn placed(&self) -> impl Iterator<Item = (u32, u64, &Description)> {
        self.images.iter().enumerate().filter_map(|(id, image)| {
            let image = image.as_ref()?;
            Some((id as u32, image.address, &image.description))
        })
    }
    fn image(&self, id: u32) -> &HostImage {
        self.images[id as usize].as_ref().expect("a listed image")
    }
    fn image_mut(&mut self, id: u32) -> &mut HostImage {
        self.images[id as usize].as_mut().expect("a listed image")
    }
    /// The count a bound target compares to register its GPU writes once between write-back
    /// points, reloads, remaps and alias changes.
    pub(crate) fn write_registration(&self) -> u64 {
        self.writes.registration
    }
    /// The count of overlapping GPU writes through paged images.
    pub(crate) fn paged_overlap_writes(&self) -> u64 {
        self.paged_overlap_writes
    }
    /// Whether a bound attachment of image `id` requires per-epoch write registration (CPU-visible
    /// writeback saves or shared sparse tiles).
    pub(crate) fn target_needs_epoch(&self, id: u32) -> bool {
        let surface = self.surface_of(id).surface;
        let Some(image) = self.images.get(surface as usize).and_then(Option::as_ref) else {
            return true;
        };
        match image.backing {
            Backing::Storage(storage) => storage.cpu_mappable,
            Backing::Paged => image.host.as_ref().is_none_or(|host| {
                host.image.has_cpu_mappable_pages() || host.image.can_share_sparse_pages()
            }),
            Backing::BeforeTiles => false,
            Backing::Unmapped | Backing::Discontiguous => true,
        }
    }
    /// Whether writes to other paged images can overlap the physical pages of image `id`.
    pub(crate) fn target_watches_overlaps(&self, id: u32) -> bool {
        let surface = self.surface_of(id).surface;
        let Some(image) = self.images.get(surface as usize).and_then(Option::as_ref) else {
            return false;
        };
        if image.backing != Backing::Paged {
            return false;
        }
        !self
            .page_aliases
            .image(surface)
            .is_some_and(|mapped| mapped.whole_owner && !mapped.whole_owner_overlaps)
    }
    /// Whether a bound attachment of image `id` currently has backed storage that can be resolved.
    pub(crate) fn target_is_backed(&self, id: u32) -> bool {
        let surface = self.surface_of(id).surface;
        self.images
            .get(surface as usize)
            .and_then(Option::as_ref)
            .is_some_and(|image| {
                !matches!(image.backing, Backing::Unmapped | Backing::Discontiguous)
            })
    }
    /// Whether paged image `id` holds exclusive latest-write ownership of every mapped page.
    pub(crate) fn target_is_whole_owner(&self, id: u32) -> bool {
        let surface = self.surface_of(id).surface;
        self.page_aliases
            .image(surface)
            .is_some_and(|mapped| mapped.whole_owner)
    }
    /// Whether a write of `region` can leave texels of surface `surface` as they are.
    fn leaves_texels(&self, surface: u32, region: &WrittenRegion) -> bool {
        let range = &region.subresources;
        self.images
            .get(surface as usize)
            .and_then(Option::as_ref)
            .is_some_and(|image| {
                region.coverage != Coverage::Whole
                    || range.base_mip_level != 0
                    || range.base_array_layer != 0
                    || range.level_count < image.description.levels
                    || range.layer_count < texture::layers(&image.description)
            })
    }
    /// Loads the paged surface `surface` when its first load still waits, or, for a write whose
    /// `coverage` is not known, when another image wrote its pages since.
    fn load_left_texels(
        &mut self,
        surface: u32,
        coverage: Coverage,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if let Some(image) = self.images.get(surface as usize).and_then(Option::as_ref)
            && image.backing == Backing::Paged
            && image.host.as_ref().is_some_and(|host| {
                coverage == Coverage::Unknown || host.load_state != VirtualLoadState::Loaded
            })
        {
            self.read_page_aliases(surface, pools, recorder)?;
        }
        Ok(())
    }
    /// Loads the texels image `id` still lacks and a write of `region` leaves as they are. A
    /// load can wait for the GPU, which ends the epoch, so a command calls this before it
    /// registers a write or takes memory of the epoch; `written` then has nothing to load.
    pub(crate) fn load_before_write(
        &mut self,
        id: u32,
        region: &WrittenRegion,
        entry: &'static str,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let surface = self.surface_of(id).surface;
        if self.leaves_texels(surface, region) {
            self.load_left_texels(surface, region.coverage, pools, recorder)?;
        }
        self.load_buffer_writes(surface, entry, pools, recorder)
    }
    /// Marks the GPU's writes to image `id` in epoch `epoch` as not in its storage; its next
    /// reloads record their bytes even when they equal those of the last reload. For
    /// CPU-mappable storage, the next CPU access saves the surface first.
    /// `UnsavedSurfaces` lists surfaces for driver calls that read their storage.
    /// Returns the CPU's writes that precede this one in the storage and that the image lacks.
    pub(crate) fn written(
        &mut self,
        id: u32,
        region: WrittenRegion,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<CpuWrites, HostDriverError> {
        let surface = self.surface_of(id).surface;
        self.convert_waiting_of(surface, recorder);
        let partial = self.leaves_texels(surface, &region);
        if partial {
            // Another image's writes since a shader store prepared stay pending: the store's own
            // order decides between them.
            self.load_left_texels(surface, Coverage::Part, pools, recorder)?;
        }
        // The load can wait for the GPU, which ends the epoch.
        let epoch = recorder.epoch();
        let frame = self.frame;
        let Some(image) = self
            .images
            .get_mut(surface as usize)
            .and_then(Option::as_mut)
        else {
            return Ok(CpuWrites::none(surface));
        };
        image.last_used_frame = frame;
        let backing = image.backing;
        let Some(host) = image.host.as_mut() else {
            return Ok(CpuWrites::none(surface));
        };
        host.load_state = VirtualLoadState::Loaded;
        if host.image.awaits_first_texels() {
            self.first_writes.push(surface);
        }
        if backing == Backing::Paged {
            let selection = host
                .image
                .written_page_offsets(region.subresources, region.rectangle)?;
            let (pages, rectangle) = (selection.bytes, selection.rectangle);
            self.order_shared_write(surface, &pages, recorder);
            let (order, overlaps) = self.page_aliases.written(surface, pages.clone());
            if !partial {
                self.page_aliases
                    .clear_stale_after_full_write(surface, order);
            }
            self.paged_overlap_writes += u64::from(overlaps);
            let host = self.images[surface as usize]
                .as_mut()
                .unwrap()
                .host
                .as_mut()
                .unwrap();
            host.image.forget_reloads();
            let recorded = self
                .factory
                .as_ref()
                .expect("an active executor")
                .write_mapped_pages(
                    &mut host.image,
                    pages,
                    rectangle,
                    (order, self.writes.unsent.batch(epoch)),
                    recorder.parts(),
                )?;
            host.ahead_of_storage = true;
            if !recorded.copied_runs.is_empty() {
                self.end_page_copies_over_surfaces(surface, (&recorded.copied_runs, order));
            }
            return Ok(CpuWrites {
                surface,
                places: recorded.stored_runs,
                before: order,
            });
        }
        self.stored_surface_written(surface, &region, pools, recorder)
    }
    /// Ends the copies of the pages of paged surface `id` that write `order` wrote in `runs` and
    /// that lie over the storage of a plain surface with a save. The saves of the two do not tell
    /// each other what they store.
    fn end_page_copies_over_surfaces(&self, id: u32, (runs, order): (&[u32], u64)) {
        let host = self.image(id).host.as_ref().expect("a written surface");
        host.image.end_page_copies((runs, order), |storage| {
            self.in_use
                .any_overlapping(storage.start, storage.end, |other| {
                    let other = self.image(other).host.as_ref();
                    other.is_some_and(|other| other.save.is_some())
                })
        });
    }
    /// Whether a surface that shares storage with surface `id` was written after `id`'s newest
    /// write. The save of a surface whose host image ended counts too.
    fn is_written_over(&self, id: u32) -> bool {
        let image = self.image(id);
        let (Backing::Storage(storage), Some(host)) = (image.backing, &image.host) else {
            return false;
        };
        host.save
            .as_ref()
            .is_some_and(|save| save.is_written_over())
            || self
                .in_use
                .any_overlapping(storage.address, storage.address + image.size, |other| {
                    self.image(other)
                        .host
                        .as_ref()
                        .is_some_and(|other| other.newest_write > host.newest_write)
                })
    }
    /// `written` for surface `surface` outside the paged ones: numbers the write in the order of
    /// the saves and has the next CPU access to CPU-mappable storage save the surface first.
    fn stored_surface_written(
        &mut self,
        surface: u32,
        region: &WrittenRegion,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<CpuWrites, HostDriverError> {
        let mut lacking = CpuWrites::none(surface);
        let image = self.images[surface as usize]
            .as_mut()
            .expect("a written surface");
        let mappable = matches!(image.backing, Backing::Storage(storage) if storage.cpu_mappable);
        let host = image.host.as_mut().expect("a written surface");
        host.image.forget_reloads();
        let was_ahead = std::mem::replace(&mut host.ahead_of_storage, true);
        let storage = image.address..image.address + image.size;
        if !was_ahead && mappable && host.save.is_none() {
            self.make_save(surface)?;
        }
        // A bound target another surface was written over registers its next write again.
        self.writes.registration += u64::from(self.is_written_over(surface));
        self.write_number += 1;
        let host = self.images[surface as usize]
            .as_mut()
            .and_then(|image| image.host.as_mut())
            .expect("a written surface");
        host.newest_write = self.write_number;
        if let Some(save) = &host.save
            && !was_ahead
            && save.lacks_storage_writes()
            && pools.guest_memory_holds_writes(&storage)
        {
            save.storage_complete();
        }
        if let (Some(save), Some(tracking)) = (&host.save, &host.tracking) {
            save.enter_write_backs();
            let batch = self.writes.unsent.batch(recorder.epoch());
            let earlier = was_ahead.then(|| save.newest_write_epoch());
            save.written(
                (batch, self.write_number),
                host.image.regions_of(&region.subresources),
                match region.coverage {
                    Coverage::Whole => ReplacedTexels::All,
                    Coverage::Part | Coverage::Unknown => ReplacedTexels::Some,
                },
            );
            let is_protected = was_ahead && save.is_armed();
            if save.writes_back() {
                save.list_open();
            } else if !is_protected {
                tracking.regions.protect(save)?;
                // A save of the earlier writes that was running ended before the protection
                // began. One that ran since saw this write and keeps the CPU's stores.
                if earlier.is_none_or(|epoch| save.holds_epoch(epoch)) {
                    lacking.add_regions(host);
                }
            }
            if save.is_cpu_read() && !self.cpu_read_writes.contains(&surface) {
                self.cpu_read_writes.push(surface);
            }
        }
        if !was_ahead && mappable {
            self.unsaved_surfaces.list(surface, host.save.clone());
        }
        // The saves of mapped pages do not tell the surface what they store, so its copy of the
        // storage can lack it.
        let host = self.image(surface).host.as_ref();
        if let Some(save) = host.and_then(|host| host.save.as_ref())
            && save.may_hold_snapshot()
            && self.has_mapped_pages(storage)
        {
            save.changed();
        }
        Ok(lacking)
    }
    /// The CPU's writes into the storage of image `id` that the image lacks, where the storage
    /// holds every GPU write to it.
    fn cpu_writes(&self, id: u32) -> CpuWrites {
        let surface = self.surface_of(id).surface;
        let image = self.image(surface);
        let mut lacking = CpuWrites::none(surface);
        let Some(host) = &image.host else {
            return lacking;
        };
        match image.backing {
            Backing::Paged => lacking.places = host.image.cpu_written_runs(),
            Backing::Storage(storage) if storage.cpu_mappable && !self.needs_store(surface) => {
                lacking.add_regions(host);
            }
            _ => {}
        }
        lacking
    }
    /// Loads the CPU's writes `lacking` in command order, before a GPU write to the surface. A
    /// save leaves out the bytes of a load not yet submitted.
    pub(crate) fn load_cpu_writes(
        &mut self,
        lacking: &CpuWrites,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if lacking.places.is_empty() {
            return Ok(());
        }
        let image = self.images[lacking.surface as usize]
            .as_mut()
            .expect("a written surface");
        let host = image.host.as_mut().expect("a written surface");
        let factory = self.factory.as_ref().expect("an active executor");
        block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
        if let Backing::Storage(storage) = image.backing {
            for &region in &lacking.places {
                host.load_written(factory, storage.pool_address(), region, recorder)?;
            }
        } else {
            let runs = (lacking.places.as_slice(), lacking.before);
            factory.load_cpu_written_runs(&mut host.image, runs, recorder)?;
        }
        // The GPU write changes the texels: storage bytes equal to these load again after it.
        host.image.forget_reloads();
        host.load_access_images(recorder);
        Ok(())
    }
    /// Makes what saves surface `id`, in CPU-mappable storage, and orders its saves with those of
    /// the surfaces over the same storage.
    #[cold]
    fn make_save(&mut self, id: u32) -> Result<(), HostDriverError> {
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        let parts = self
            .parts
            .as_ref()
            .expect("the executor starts before drawing");
        let image = self.images[id as usize].as_mut().expect("a listed image");
        let (Backing::Storage(storage), Some(host)) = (image.backing, image.host.as_mut()) else {
            return Ok(());
        };
        host.save = surface_save(
            factory,
            parts,
            &self.marks,
            id,
            &host.image,
            storage.pool_address(),
        )?;
        let Some(save) = host.save.clone() else {
            if !std::mem::replace(&mut self.unsaveable_logged, true) {
                unsaveable(image.address, &image.description);
            }
            return Ok(());
        };
        let span = storage.address..storage.address + image.size;
        let mut overlapping = std::mem::take(&mut self.overlapping);
        self.in_use
            .overlapping(span.start, span.end, &mut overlapping);
        for other in overlapping.drain(..).filter(|&other| other != id) {
            if let Some(other) = self
                .image(other)
                .host
                .as_ref()
                .and_then(|host| host.save.as_ref())
            {
                save.share_storage_with(other);
            }
        }
        self.overlapping = overlapping;
        Ok(())
    }

    /// Backs writes in an untiled reservation. An attachment or transfer supplies its subresources
    /// and the written rectangle when known. Storage image writes can reach the whole level.
    pub(crate) fn prepare_implicit_write(
        &mut self,
        id: u32,
        selection: Option<(ash::vk::ImageSubresourceRange, Option<[u32; 4]>)>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let surface = self.surface_of(id);
        let image = self.images[surface.surface as usize]
            .as_mut()
            .expect("a prepared surface");
        if image.backing != Backing::BeforeTiles {
            return Ok(());
        }
        let description = image.description;
        let Some(host) = image.host.as_mut() else {
            return Ok(());
        };
        let (level, layers, rect) = match selection {
            Some((r, rect)) => (
                r.base_mip_level,
                r.base_array_layer..r.base_array_layer + r.layer_count,
                rect,
            ),
            None => (
                surface.level,
                surface.layer..surface.layer + texture::layers(&description),
                None,
            ),
        };
        let [width, height] = [description.width, description.height].map(|n| (n >> level).max(1));
        let [x, y, dx, dy] = rect.unwrap_or([0, 0, width, height]);
        let extent = [
            dx.min(width.saturating_sub(x)),
            dy.min(height.saturating_sub(y)),
        ];
        if extent.contains(&0) {
            return Ok(());
        }
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        for region in written_regions(&description, (level, layers, None), [x, y], extent) {
            factory.prepare_virtual_write(&mut host.image, region, recorder)?;
        }
        self.count_paged(surface.surface);
        Ok(())
    }

    /// The view of `view` of `texture` and its image's backing storage; `entry` names the
    /// request in a fault. A kept view shows a host image that admits its format: the surface
    /// admits the format before the view is made, its formats only grow, and an image created
    /// again drops its views.
    /// A view of a surface whose levels wait for their conversion converts them first: only a
    /// sampled view shows a surface at its converted levels (`sampled_view`).
    pub(crate) fn view(
        &mut self,
        (texture, view): (&Texture, &View),
        reach: Reach,
        entry: &'static str,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(Arc<ImageView>, std::ops::Range<u64>), HostDriverError> {
        let (subresource, span) = self.prepared(texture, reach, entry, pools, recorder)?;
        self.convert_waiting_of(subresource.surface, recorder);
        let made = self.view_at((texture, view), subresource, entry, recorder)?;
        Ok((made, span))
    }
    /// The kept or new view of `view` of `texture`, which lies at `subresource` of its
    /// prepared surface.
    fn view_at(
        &mut self,
        (texture, view): (&Texture, &View),
        Subresource {
            surface: id,
            level,
            layer,
        }: Subresource,
        entry: &'static str,
        recorder: &mut DriverRecorder,
    ) -> Result<Arc<ImageView>, HostDriverError> {
        let key = ViewKey {
            description: texture.description,
            view: *view,
            at: (level, layer),
        };
        let host = self.images[id as usize]
            .as_ref()
            .and_then(|image| image.host.as_ref())
            .expect("prepared above");
        if let Some((_, view)) = host.views.iter().find(|(shown, _)| *shown == key) {
            return Ok(view.clone());
        }
        self.admit_view((texture, view), recorder)?;
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        let host = self.images[id as usize]
            .as_mut()
            .and_then(|image| image.host.as_mut())
            .expect("prepared above");
        let made = make_view(factory, &host.image, (texture, view), (level, layer), entry)?;
        host.views.push((key, made.clone()));
        Ok(made)
    }
    /// The target surface of `block` of `texture`, which renders the blocks of its level and
    /// slice, and the backing storage of the texture's image.
    pub(crate) fn block_target_view(
        &mut self,
        (texture, block): (&Texture, BlockView),
        reach: Reach,
        entry: &'static str,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(Arc<ImageView>, std::ops::Range<u64>), HostDriverError> {
        let (subresource, span) = self.prepared(texture, reach, entry, pools, recorder)?;
        if matches!(reach, Reach::Blocks | Reach::Write) {
            self.read_image_alias(subresource.surface, entry, pools, recorder)?;
        }
        let at = (subresource.level, subresource.layer);
        let target = self.block_target(
            (subresource.surface, at),
            (texture, block),
            reach,
            entry,
            recorder,
        )?;
        Ok((target, span))
    }
    /// Where `texture`'s bytes lie in their surface, whose host image is made and loaded, and
    /// the surface's storage span.
    pub(crate) fn prepared(
        &mut self,
        texture: &Texture,
        reach: Reach,
        entry: &'static str,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(Subresource, std::ops::Range<u64>), HostDriverError> {
        if texture.image == 0 {
            let what = if texture.description.target == texture::TARGET_BUFFER {
                "a buffer texture used as an image"
            } else {
                "a texture the host cannot lay out"
            };
            return Err(unsupported(
                entry,
                format!("{what}: {:?}", texture.description),
            ));
        }
        let frame = self.frame;
        let subresource = self.surface_of(texture.image);
        let id = subresource.surface;
        self.image_mut(id).last_used_frame = frame;
        let storage = self.storage(id, entry)?;
        let address = if let Some(storage) = storage {
            self.prepare(id, storage, reach, pools, recorder)?;
            self.load_stale(id, (&mut *pools, entry), recorder)?;
            if reach != Reach::Listed {
                self.read_image_alias(id, entry, pools, recorder)?;
            }
            self.waiting_changed(id);
            storage.address
        } else {
            if self.image(id).host.is_none() {
                self.create(id, None, reach, pools, recorder)?;
            }
            if matches!(reach, Reach::Used | Reach::Blocks) {
                self.read_image_alias(id, entry, pools, recorder)?;
            }
            self.image(id).address
        };
        Ok((subresource, address..address + self.image(id).size))
    }
    /// Uploads guest storage for a virtual image whose initial upload was deferred on
    /// `Reach::Listed`, flushing any overlapping in-flight eviction writebacks first.
    pub(super) fn load_deferred_virtual_storage(
        &mut self,
        id: u32,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let needs_load = self
            .images
            .get(id as usize)
            .and_then(Option::as_ref)
            .and_then(|image| image.host.as_ref())
            .is_some_and(|host| host.load_state == VirtualLoadState::DeferredStorage);
        if !needs_load {
            return Ok(());
        }
        if let Some(mapped) = self.page_aliases.image(id) {
            let spans = joined(
                mapped
                    .iter_pages()
                    .map(|(_, (address, size))| address..address + size),
            );
            for span in spans {
                self.flush_pending_eviction_saves_for_span(span.clone())?;
                pools.load_ready(&span, recorder)?;
            }
        }
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        let host = self.images[id as usize]
            .as_mut()
            .and_then(|image| image.host.as_mut())
            .expect("a deferred virtual image has a host");
        factory.load_virtual_storage(&mut host.image, recorder)?;
        host.first_loaded(recorder);
        Ok(())
    }
    /// Makes surface `id`'s host image over `storage` and loads it, when it has none, and wakes
    /// a dormant surface that `reach` uses.
    fn prepare(
        &mut self,
        id: u32,
        storage: Storage,
        reach: Reach,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if reach != Reach::Listed && std::mem::take(&mut self.image_mut(id).dormant) {
            self.list_in_use(id);
        }
        let image = self.image(id);
        match &image.host {
            None => self.create(id, Some(storage), reach, pools, recorder),
            Some(host) if host.tracking.is_none() && !image.dormant => {
                self.wake(id, storage, pools, recorder)
            }
            Some(_) => Ok(()),
        }
    }
    /// Creates surface `id`'s host image and records its load from `storage`; a dormant
    /// surface's follows no writes.
    #[cold]
    fn create(
        &mut self,
        id: u32,
        storage: Option<Storage>,
        reach: Reach,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let (surface_size, image_pool, image_dormant, image_backing, surface) = {
            let image = self.image(id);
            (
                image.size,
                image.pool,
                image.dormant,
                image.backing,
                Texture {
                    description: image.description,
                    address: image.address,
                    image: id,
                },
            )
        };
        let (info, _) = guest_texture::info(&surface).ok_or_else(|| {
            unsupported(
                "nvnTextureInitialize",
                format!("a texture the host cannot store: {:?}", surface.description),
            )
        })?;
        check_host_samples(
            ash::vk::SampleCountFlags::from_raw(info.samples_in_x * info.samples_in_y),
            recorder,
        )?;
        if let Some(storage) = storage {
            self.flush_pending_eviction_saves_for_span(
                storage.address..storage.address + surface_size,
            )?;
        } else if !self.pending_eviction_saves.is_empty() {
            let pages: Vec<ImagePageMapping> = self
                .pending_pages
                .get(&id)
                .map_or_else(Vec::new, Clone::clone);
            self.flush_pending_eviction_saves_for_mappings(&pages)?;
        }
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        // The first load reads the storage before the commands recorded now, and on the CPU also
        // before those the GPU has not finished.
        let write_unfinished = match storage {
            Some(storage) => {
                !pools.save_finished_writes(&(storage.address..storage.address + surface_size))?
            }
            None => false,
        };
        let mut listed_conversion = None;
        let (created, tracking, pitch, applied, load_state) = if let Some(storage) = storage {
            let declared = self.images[id as usize]
                .as_ref()
                .expect("a listed image")
                .views
                .declared();
            let create = |recorder: &mut DriverRecorder| {
                factory.create(info.clone(), declared, recorder).inspect_err(|_| {
                    log::error!(target: "Nvn", "cannot create a host image for {:?}", surface.description);
                })
            };
            // A tracked texture in its own pool whose load converts its bytes takes a kept
            // image of the same bytes when one serves it. The storage is tracked before it is
            // read, so a write the read missed marks the surface.
            let converts =
                !image_dormant && image_pool == storage.pool && factory.converts(&info)?;
            let (created, tracking) = match converts {
                true => {
                    let regions = factory.track_texture(
                        &info,
                        (storage.address, storage.cpu_mappable),
                        self.mark(id),
                    )?;
                    regions.arm_every()?;
                    let tracking = Tracking {
                        regions: Arc::new(regions),
                        stale: Vec::new(),
                    };
                    let address = storage.pool_address();
                    let hash = factory.converted_storage_hash(&info, address)?;
                    let kept = match hash {
                        Some(hash) => self
                            .kept
                            .take(hash, |image| factory.serves(image, &info, declared))?,
                        None => None,
                    };
                    let created = match kept {
                        Some(kept) => kept.placed_at(info.gpu_address),
                        None => {
                            let mut created = create(recorder)?;
                            let twin = match hash {
                                Some(hash) => self.converted_twin(hash, &info)?,
                                None => None,
                            };
                            match twin {
                                Some(twin) => {
                                    factory.copy_converted(twin, &mut created, recorder)?
                                }
                                None => factory.load_converted(&mut created, address, recorder)?,
                            }
                            created
                        }
                    };
                    (created, Some(tracking))
                }
                false => {
                    let mut created = create(recorder)?;
                    if image_pool != storage.pool {
                        factory.map_sample_grid(&mut created, recorder)?;
                    }
                    let tracking = match image_dormant {
                        true => None,
                        false => Some(self.track(id, storage, &created)?),
                    };
                    factory.load(
                        &mut created,
                        storage.pool_address(),
                        &mut |span, recorder| pools.imported_storage(span, recorder),
                        recorder,
                    )?;
                    (created, tracking)
                }
            };
            let pitch = factory.pitch_copy(&created);
            listed_conversion = created.loaded_conversion();
            (created, tracking, pitch, None, VirtualLoadState::Loaded)
        } else {
            let pages = self
                .pending_pages
                .get(&id)
                .expect("a reserved surface owns its pending pages");
            let mapping = (image_backing != Backing::BeforeTiles).then_some(pages.as_slice());
            let tiled = texture::has_sparse_tiles(&surface.description);
            let defer_to_alias = !tiled
                && mapping.is_some_and(|pages| {
                    self.can_defer_virtual_load(&info, surface.address, surface_size, pages)
                });
            let defer_storage =
                !defer_to_alias && reach == Reach::Listed && !tiled && mapping.is_some();
            let initial_load = if defer_to_alias || defer_storage {
                VirtualInitialLoad::Deferred
            } else {
                VirtualInitialLoad::FromStorage
            };
            let (created, applied, actual_load) = recorder
                .with_evictable_images(|recorder| {
                    factory.create_virtual(
                        info,
                        self.page_marks(id),
                        mapping,
                        tiled,
                        (initial_load, &mut |recorder| {
                            load_ready_pages(mapping.unwrap_or_default(), pools, recorder)
                        }),
                        recorder,
                    )
                })
                .map_err(|error| describe_native_texture_error(error, &surface.description))?;
            let load_state = match actual_load {
                VirtualInitialLoad::FromStorage => VirtualLoadState::Loaded,
                VirtualInitialLoad::Deferred if defer_to_alias => VirtualLoadState::DeferredToAlias,
                VirtualInitialLoad::Deferred => VirtualLoadState::DeferredStorage,
            };
            (created, None, None, Some(applied), load_state)
        };
        self.install_host(
            id,
            Host {
                image: created,
                paged_bytes: 0,
                views: Vec::new(),
                display: Vec::new(),
                sampled: Vec::new(),
                block_targets: Vec::new(),
                access_images: Vec::new(),
                tracking,
                pitch,
                ahead_of_storage: false,
                newest_write: 0,
                logged: false,
                cpu_load_logged: false,
                load_state,
                save: None,
                listed_conversion,
                waiting: None,
                shown_from: None,
                buffer_written: Vec::new(),
            },
        );
        if write_unfinished {
            self.buffer_write_unloaded(id, &(0..surface_size));
        }
        self.waiting_changed(id);
        if let Some(hash) = listed_conversion {
            self.converted.entry(hash).or_default().push(id);
        }
        let image_slot = self.image_mut(id);
        if image_slot.evicted.take().is_some() && !image_slot.named.is_empty() {
            let named = image_slot.named.clone();
            self.restored_slots.extend(named);
        }
        self.pending_pages.remove(&id);
        if let Some(applied) = applied {
            self.map_physical_aliases(
                id,
                (surface.address, surface_size),
                &applied,
                pools,
                recorder,
            )?;
            if !applied.is_empty() {
                self.writes.registration += 1;
            }
            if load_state == VirtualLoadState::DeferredStorage {
                if self.page_aliases.image(id).is_some() {
                    self.page_aliases.mark_stale_unloaded(id);
                } else if let Some(host) = self.image_mut(id).host.as_mut() {
                    host.first_loaded(recorder);
                }
            }
        }
        Ok(())
    }
    /// Follows the writes to woken surface `id`'s storage again, and records its full load.
    #[cold]
    fn wake(
        &mut self,
        id: u32,
        storage: Storage,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let size = self.image(id).size;
        let bytes = storage.address..storage.address + size;
        self.flush_pending_eviction_saves_for_span(bytes.clone())?;
        // The load reads guest memory. The writes it lacks load before the next use, on the GPU
        // without a save where the image can load there.
        let image = &self
            .image(id)
            .host
            .as_ref()
            .expect("a woken surface's host image")
            .image;
        let lacks_writes = match image.gpu_load_obstacle() {
            None => !pools.guest_memory_holds_writes(&bytes),
            Some(_) => !pools.save_finished_writes(&bytes)?,
        };
        let mut host = self
            .image_mut(id)
            .host
            .take()
            .expect("a woken surface's host image");
        let tracked = self.track(id, storage, &host.image);
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        let loaded = tracked.and_then(|tracking| {
            host.tracking = Some(tracking);
            if let Some(save) = &host.save {
                save.leave_write_backs();
            }
            block_targets::texels_change(&mut host, factory, recorder, &mut self.writes)?;
            factory.load(
                &mut host.image,
                storage.pool_address(),
                &mut |span, recorder| pools.imported_storage(span, recorder),
                recorder,
            )
        });
        self.image_mut(id).host = Some(host);
        if lacks_writes {
            self.buffer_write_unloaded(id, &(0..size));
        }
        self.waiting_changed(id);
        loaded
    }
    /// The tracking of the writes to surface `id`'s storage, every region armed, so that a
    /// write during the load that follows marks its region again.
    fn track(
        &self,
        id: u32,
        storage: Storage,
        image: &GuestImage,
    ) -> Result<Tracking, HostDriverError> {
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        let regions = if storage.cpu_mappable {
            factory.track(image, storage.address, self.mark(id))?
        } else {
            factory.track_managed(image, storage.address, self.mark(id))?
        };
        regions.arm_every()?;
        Ok(Tracking {
            regions: Arc::new(regions),
            stale: Vec::new(),
        })
    }
    fn mark(&self, id: u32) -> Arc<dyn Fn(u32) + Send + Sync> {
        let marks = self.marks.clone();
        Arc::new(move |region| {
            marks.push((id, region));
        })
    }
    fn page_marks(&self, id: u32) -> PageMarks {
        let marks = self.marks.clone();
        let kept_stores = self.kept_stores.clone();
        Arc::new(move |mark| match mark {
            PageMark::Written(page) => marks.push((id, page)),
            PageMark::StoreKept(page) => kept_stores.push((id, page)),
        })
    }
    /// Protects storage again whose last save left out writes, so the CPU's next access saves
    /// them, and marks the pages whose stores a save kept. It follows each hand-over, before the
    /// guest can see a fence of the epoch.
    pub(crate) fn rearm_incomplete_saves(&mut self) -> Result<(), HostDriverError> {
        let factory = self.factory.as_ref().expect("an active executor");
        factory.open_saves().protect_incomplete()?;
        self.mark_kept_stores();
        Ok(())
    }
    /// Marks the pages whose stores by the CPU a save kept.
    fn mark_kept_stores(&mut self) {
        let factory = self.factory.as_ref().expect("an active executor");
        self.kept_stores.take_into(&mut self.handled_stores);
        for (surface, page) in self.handled_stores.drain(..) {
            let image = self.images.get(surface as usize).and_then(Option::as_ref);
            // Another surface can have the id since.
            if let Some(image) = image
                && image.backing == Backing::Paged
                && let Some(host) = &image.host
            {
                factory.stale_virtual_page(&host.image, page);
                self.marks.push((surface, page));
            }
        }
    }
    /// Records an event release, which writes `value` into the event's `word`. The caller sent
    /// the writes before it (`send_writes`).
    pub(crate) fn release_event(
        &self,
        word: &DriverRange,
        value: u32,
        recorder: &mut DriverRecorder,
    ) {
        let factory = self.factory.as_ref().expect("an active executor");
        factory.open_saves().release(recorder, word, value);
    }
    /// Handles the marks at a refresh point, in command order. `entry` names the request in
    /// errors.
    pub(crate) fn refresh(
        &mut self,
        recorder: &mut DriverRecorder,
        refresh: Refresh,
        (pools, entry): (&mut crate::pools::HostPools, &'static str),
    ) -> Result<(), HostDriverError> {
        self.mark_kept_stores();
        self.marks.take_into(&mut self.handled);
        if !self.handled.is_empty() {
            let mut handled = std::mem::take(&mut self.handled);
            for &(surface, region) in &handled {
                self.handle_mark(surface, region, recorder, (&mut *pools, entry))?;
                self.waiting_changed(surface);
            }
            handled.clear();
            self.handled = handled;
        }
        if let Refresh::Present(surface) = refresh {
            self.load_stale(surface, (&mut *pools, entry), recorder)?;
            self.read_image_alias(surface, entry, pools, recorder)?;
            self.waiting_changed(surface);
        }
        Ok(())
    }
    /// Handles a mark of `region` of `surface`. In CPU-mappable storage, a surface ahead of its
    /// storage loads what the CPU stored in the region and protects it for its save again, or
    /// keeps its texels when it has no save, and the region of a surface no texture pool slot
    /// names turns stale. A region that loaded since the mark keeps its texels. Any other marked
    /// region is armed and loads.
    fn handle_mark(
        &mut self,
        surface: u32,
        region: u32,
        recorder: &mut DriverRecorder,
        (pools, entry): (&mut crate::pools::HostPools, &'static str),
    ) -> Result<(), HostDriverError> {
        let Some(image) = self
            .images
            .get_mut(surface as usize)
            .and_then(Option::as_mut)
        else {
            return Ok(());
        };
        let Some(host) = image.host.as_mut() else {
            return Ok(());
        };
        let Backing::Storage(storage) = image.backing else {
            if image.backing == Backing::Paged {
                let factory = self.factory.as_ref().expect("an active executor");
                if host.load_state == VirtualLoadState::DeferredStorage {
                    factory.rearm_virtual_page(&host.image, region)?;
                    return Ok(());
                }
                block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
                factory.reload_virtual_page(&mut host.image, region, recorder)?;
            }
            return Ok(());
        };
        let Some(tracking) = host.tracking.as_mut() else {
            return Ok(());
        };
        if region == SAVED_MARK {
            let Some(save) = &host.save else {
                return Ok(());
            };
            if host.is_saved(save) {
                // The marks of the CPU's writes after the save follow this one.
                host.saved()?;
                self.unsaved_surfaces.unlist(surface);
            }
            return Ok(());
        }
        // The region was armed after this mark was queued, and loaded then.
        if region >= tracking.regions.regions() || !tracking.regions.is_written(region) {
            return Ok(());
        }
        if host.save.as_ref().is_some_and(|save| save.writes_back()) {
            // The CPU wrote the storage, which no protection covers: the region loads in command
            // order, once the storage holds the staged GPU writes that precede the CPU's.
            let factory = self
                .factory
                .as_ref()
                .expect("the executor starts before drawing");
            block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
            let address = storage.pool_address();
            host.load_stores(factory, address, region, (pools, entry), recorder)?;
            if let (Some(save), Some(tracking)) = (&host.save, &host.tracking)
                && !save.writes_back()
            {
                // The load ended the write-backs, so the CPU's next access saves the surface.
                tracking.regions.protect_region(region, save)?;
            }
            return Ok(());
        }
        if storage.cpu_mappable && host.ahead_of_storage {
            if host.save.is_none() {
                if !std::mem::replace(&mut host.logged, true) {
                    skipped_load(image.address, &image.description);
                }
                return Ok(());
            }
            // The image lacks the CPU's write, which landed after a save. It loads in command
            // order over any GPU writes recorded since, which the game left unordered with the
            // CPU's, and the region's next access saves the surface again. An access before the
            // load is submitted saves nothing of the loaded bytes, so the CPU's write stays in
            // the storage; the region is protected once the load began, so that every such access
            // sees it.
            let factory = self
                .factory
                .as_ref()
                .expect("the executor starts before drawing");
            block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
            let address = storage.pool_address();
            host.load_stores(factory, address, region, (pools, entry), recorder)?;
            if let (Some(save), Some(tracking)) = (&host.save, &host.tracking) {
                tracking.regions.protect_region(region, save)?;
            }
            return Ok(());
        }
        if storage.cpu_mappable {
            if image.named.is_empty() && image.retained_names == 0 {
                if !tracking.stale.contains(&region) {
                    tracking.stale.push(region);
                }
                return Ok(());
            }
            // A slot named the surface after the region turned stale.
            tracking.stale.retain(|&stale| stale != region);
        }
        // In storage without a CPU mapping, an engine's write supplies new texels over any GPU
        // writes to the image. Only engines write there, so the region's bytes changed: it loads
        // on the GPU from the pool's buffer, without the CPU reading them to compare them with the
        // last load, where the GPU can load it.
        tracking.regions.arm(region)?;
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
        if !storage.cpu_mappable {
            let from = (storage.pool_address(), region);
            let load = host.load_from_pool(factory, from, (&mut *pools, entry), recorder)?;
            match load {
                GpuLoad::Recorded | GpuLoad::Finalized => return Ok(()),
                // The program compiles at start-up.
                GpuLoad::Compiling => {}
                _ if !std::mem::replace(&mut host.cpu_load_logged, true) => {
                    cpu_load(image.address, &image.description, load);
                }
                _ => {}
            }
        }
        let region = (region, host.reloaded_large_levels());
        let address = storage.pool_address();
        host.reload_with_buffer_writes(factory, address, region, (pools, entry), recorder)
    }
    /// Arms and loads surface `id`'s stale regions in command order, before its use. `entry` names
    /// the request that uses it in a fault.
    fn load_stale(
        &mut self,
        id: u32,
        (pools, entry): (&mut crate::pools::HostPools, &'static str),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut) else {
            return Ok(());
        };
        let (Backing::Storage(storage), Some(host)) = (image.backing, image.host.as_mut()) else {
            return Ok(());
        };
        if host
            .tracking
            .as_ref()
            .is_none_or(|tracking| tracking.stale.is_empty())
        {
            return Ok(());
        }
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before drawing");
        block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
        let large = host.reloaded_large_levels();
        let tracking = host
            .tracking
            .as_mut()
            .expect("a surface with stale regions is tracked");
        tracking.regions.arm_all(&tracking.stale)?;
        let mut stale = std::mem::take(&mut tracking.stale);
        let address = storage.pool_address();
        for region in stale.drain(..) {
            let (region, pools) = ((region, large), (&mut *pools, entry));
            host.reload_with_buffer_writes(factory, address, region, pools, recorder)?;
        }
        host.tracking
            .as_mut()
            .expect("a surface with stale regions is tracked")
            .stale = stale;
        Ok(())
    }
    /// Supplies rendered texels before an operation reads or writes the corresponding pool bytes.
    pub(crate) fn unsaved_under(
        &mut self,
        (start, end): (u64, u64),
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let had_mapped = self.has_mapped_pages(start..end);
        self.store_buffer_pages(start..end, pools, recorder)?;
        if had_mapped {
            self.writes.registration += 1;
        }
        let mut overlapping = std::mem::take(&mut self.overlapping);
        self.in_use.overlapping(start, end, &mut overlapping);
        let mut stores: SmallVec<[u32; 2]> = overlapping
            .drain(..)
            .filter(|&id| self.needs_store(id))
            .collect();
        self.overlapping = overlapping;
        if !stores.is_empty() {
            self.store_rendered_surfaces(&mut stores, pools, recorder)?;
        }
        Ok(())
    }

    /// Save native image writes before a buffer changes the same physical bytes. A later
    /// read of a different image sharing the bytes must retain that buffer write too. Bytes that
    /// several of `owners` share keep the texels of the one written last, so they are stored in
    /// the order of their newest writes.
    pub(super) fn store_rendered_surfaces(
        &mut self,
        owners: &mut [u32],
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        owners.sort_unstable_by_key(|&id| {
            self.image(id)
                .host
                .as_ref()
                .expect("a rendered surface")
                .newest_write
        });
        self.copy_out_block_targets(recorder)?;
        for &id in &*owners {
            self.image(id)
                .host
                .as_ref()
                .expect("a rendered surface")
                .image
                .pack_sample_grid(recorder)?;
        }
        pools.finish_writes(recorder)?;
        self.writes.registration += 1;
        for &id in &*owners {
            self.store_before_remap(id)?;
            let host = self
                .image_mut(id)
                .host
                .as_mut()
                .expect("a rendered surface");
            host.saved()?;
            self.unsaved_surfaces.unlist(id);
        }
        Ok(())
    }

    /// Follows a buffer write of the pool bytes `written`: begins their loads into every surface
    /// and mapped page over them. From then on no save writes the surfaces' older texels over the
    /// bytes, and none that began before is left. A surface whose storage holds all its texels
    /// turns stale and loads the written regions before its next use (`load_buffer_writes`). A
    /// pitch-linear surface loads through a copy on the GPU, and one ahead of its storage loads the
    /// written bytes on the CPU, both in `load_storage`.
    pub(crate) fn begin_storage_loads(
        &mut self,
        written: std::ops::Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<StorageLoads, HostDriverError> {
        let pages = self.begin_buffer_page_loads(written.clone(), recorder)?;
        let mut surfaces = SmallVec::new();
        let mut overlapping = std::mem::take(&mut self.overlapping);
        self.in_use
            .overlapping(written.start, written.end, &mut overlapping);
        for surface in overlapping.drain(..) {
            // Storage holds every texel once the save before the transfer ran.
            let in_storage = !self.needs_store(surface);
            let image = self.images[surface as usize]
                .as_mut()
                .expect("registered surface");
            let (Backing::Storage(storage), Some(host)) = (image.backing, image.host.as_mut())
            else {
                continue;
            };
            let bytes = written.start.saturating_sub(storage.address)
                ..(written.end - storage.address).min(image.size);
            if let Some(save) = &host.save {
                save.storage_written();
            }
            if in_storage {
                if host.ahead_of_storage {
                    host.saved()?;
                    self.unsaved_surfaces.unlist(surface);
                }
                if let Some(save) = &host.save {
                    save.leave_write_backs();
                }
                if host.pitch.is_none() {
                    self.buffer_write_unloaded(surface, &bytes);
                    continue;
                }
            }
            let load = host.image.begin_load(bytes.clone(), recorder);
            if let Some(save) = &host.save {
                save.changed();
            }
            // Waits for a save in progress, which may not know of the load.
            let renews_snapshot = !in_storage
                && host
                    .save
                    .as_ref()
                    .is_some_and(|save| save.is_cpu_read_after_saves());
            surfaces.push(SurfaceLoad {
                surface,
                bytes,
                load,
                renews_snapshot,
            });
        }
        self.overlapping = overlapping;
        Ok(StorageLoads {
            written,
            pages,
            surfaces,
        })
    }

    /// Makes the loads `begin_storage_loads` began, once the pools count their bytes GPU-written.
    /// `entry` names the request that wrote them in a fault.
    pub(crate) fn load_storage(
        &mut self,
        loads: StorageLoads,
        (pools, entry): (&mut crate::pools::HostPools, &'static str),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let StorageLoads {
            written,
            pages,
            surfaces,
        } = loads;
        self.load_buffer_pages(&written, pages, pools, recorder)?;
        let mut visible = false;
        for SurfaceLoad {
            surface,
            bytes,
            load,
            renews_snapshot,
        } in surfaces
        {
            let image = self.images[surface as usize]
                .as_mut()
                .expect("registered surface");
            let (Backing::Storage(storage), Some(host)) = (image.backing, image.host.as_mut())
            else {
                unreachable!("a load begins for a surface with storage and a host image");
            };
            // A pitch-linear surface loads through the GPU, which orders the write itself.
            if (renews_snapshot || host.pitch.is_none()) && !std::mem::replace(&mut visible, true) {
                pools.load_ready(&written, recorder)?;
            }
            if renews_snapshot && let Some(save) = &host.save {
                save.take_storage(bytes.start as usize..bytes.end as usize)?;
            }
            let factory = self.factory.as_ref().expect("an active executor");
            waiting::convert_waiting(
                (&mut self.waiting, &mut self.restored_slots),
                (surface, image),
                recorder,
            );
            let host = image.host.as_mut().expect("a surface with a host image");
            block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
            host.image.forget_reloads();
            if let Some(copy) = host.pitch {
                factory.load_pitch(
                    &mut host.image,
                    (storage.pool_address(), copy, load),
                    |span, recorder| pools.pitch_range(span, entry, recorder),
                    recorder,
                )?;
                continue;
            }
            factory.reload_storage(&mut host.image, storage.pool_address(), bytes, recorder)?;
            load.sent(recorder);
        }
        Ok(())
    }
    /// Records that the host image of surface `id` lacks a buffer write of `bytes` of its
    /// storage, which `load_buffer_writes` loads.
    fn buffer_write_unloaded(&mut self, id: u32, bytes: &std::ops::Range<u64>) {
        let host = self.images[id as usize]
            .as_mut()
            .and_then(|image| image.host.as_mut())
            .expect("a surface with a host image");
        if host.buffer_written.is_empty() {
            // A bound target prepares its writes again, which loads the regions first.
            self.writes.registration += 1;
            self.page_aliases.mark_stale_unloaded(id);
        }
        for region in host.image.regions_in(bytes) {
            if let Err(at) = host.buffer_written.binary_search(&region) {
                host.buffer_written.insert(at, region);
            }
        }
    }
    /// Loads the regions of surface `id` that buffer writes changed, in command order: on the
    /// GPU, or on the CPU once the GPU wrote their bytes. Every read and partial write of the
    /// surface's texels calls this first, so the surface can stay stale until then. `entry` names
    /// the request that needs the texels in a fault.
    fn load_buffer_writes(
        &mut self,
        id: u32,
        entry: &'static str,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut) else {
            return Ok(());
        };
        let Backing::Storage(storage) = image.backing else {
            return Ok(());
        };
        let Some(host) = image
            .host
            .as_mut()
            .filter(|host| !host.buffer_written.is_empty())
        else {
            return Ok(());
        };
        let regions = std::mem::take(&mut host.buffer_written);
        self.page_aliases.loaded(id);
        waiting::convert_waiting(
            (&mut self.waiting, &mut self.restored_slots),
            (id, image),
            recorder,
        );
        let host = image.host.as_mut().expect("a surface with a host image");
        let factory = self.factory.as_ref().expect("an active executor");
        block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
        host.image.forget_reloads();
        let address = storage.pool_address();
        for region in regions {
            let from = (address, region);
            let load = host.load_from_pool(factory, from, (&mut *pools, entry), recorder)?;
            if matches!(load, GpuLoad::Recorded | GpuLoad::Finalized) {
                continue;
            }
            let bytes = host.image.region_bytes(region);
            let bytes = storage.address + bytes.start..storage.address + bytes.end;
            pools.load_ready(&bytes, recorder)?;
            let region = (region, LargeLevels::Convert);
            factory.reload(&mut host.image, address, region, recorder)?;
        }
        Ok(())
    }
    /// The storage of surface `id`; `entry` names the request in a fault.
    fn storage(&self, id: u32, entry: &'static str) -> Result<Option<Storage>, HostDriverError> {
        let image = self
            .images
            .get(id as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| unsupported(entry, "a texture whose memory pool was finalized"))?;
        match image.backing {
            Backing::Storage(storage) => Ok(Some(storage)),
            Backing::Paged | Backing::BeforeTiles => Ok(None),
            Backing::Unmapped => Err(unbacked(
                entry,
                image,
                "an unmapped range of a virtual memory pool",
            )),
            Backing::Discontiguous => Err(unbacked(
                entry,
                image,
                "virtual memory mapped to discontiguous storage",
            )),
        }
    }
    pub(crate) fn discard_unmapped_copy(
        &mut self,
        id: u32,
        (selection, rect, slices): (
            ash::vk::ImageSubresourceRange,
            [u32; 4],
            Option<std::ops::Range<u32>>,
        ),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let id = self.surface_of(id).surface;
        let image = self.images[id as usize]
            .as_mut()
            .expect("a prepared copy destination");
        if image.backing == Backing::Paged {
            let host = image.host.as_mut().expect("a prepared copy destination");
            let factory = self.factory.as_ref().expect("an active executor");
            let layers =
                selection.base_array_layer..selection.base_array_layer + selection.layer_count;
            let (offset, extent) = ([rect[0], rect[1]], [rect[2], rect[3]]);
            let level = (selection.base_mip_level, layers, slices);
            for region in written_regions(&image.description, level, offset, extent) {
                factory.discard_unmapped_write(&mut host.image, region, recorder)?;
            }
        }
        Ok(())
    }

    /// The storage span of the prepared surface backing an image descriptor.
    pub(crate) fn surface_storage(
        &self,
        image: u32,
        entry: &'static str,
    ) -> Result<std::ops::Range<u64>, HostDriverError> {
        let surface = self.surface_of(image).surface;
        let address = self
            .storage(surface, entry)?
            .map_or(self.image(surface).address, |storage| storage.address);
        Ok(address..address + self.image(surface).size)
    }
    /// A sampled view of the texture with the shader's dimensions, kept with its image.
    pub(crate) fn sampled_view(
        &mut self,
        (texture, view): (&Texture, &View),
        shape: Option<TextureShape>,
        reach: Reach,
        pools: &mut crate::pools::HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<Arc<ImageView>>, HostDriverError> {
        const ENTRY: &str = "nvnTexturePoolRegisterTexture";
        let (subresource, _) = self.prepared(texture, reach, ENTRY, pools, recorder)?;
        let mut base = self.view_at((texture, view), subresource, ENTRY, recorder)?;
        let waits = self
            .image(subresource.surface)
            .host
            .as_ref()
            .is_some_and(|host| host.image.waits_within(&base));
        if waits {
            // The view shows only levels that wait, or is an attachment view, which shows
            // them all.
            self.convert_waiting_of(subresource.surface, recorder);
            base = self.view_at((texture, view), subresource, ENTRY, recorder)?;
        }
        let Some(shape) = shape else {
            return Ok(Some(base));
        };
        let surface = self.surface_of(texture.image).surface;
        let host = self
            .image_mut(surface)
            .host
            .as_mut()
            .expect("view makes the host image");
        if let Some((_, _, projected)) = host
            .sampled
            .iter()
            .find(|(shown, kept, _)| Arc::ptr_eq(shown, &base) && *kept == shape)
        {
            return Ok(projected.clone());
        }
        let (info, _, _) = guest_texture::view_info(texture, view)
            .ok_or_else(|| unsupported(ENTRY, format!("{view:?} of {:?}", texture.description)))?;
        let projected = jinnxd_gpu::guest_sampled_view(&base, info.target, shape)?;
        host.sampled.push((base, shape, projected.clone()));
        Ok(projected)
    }
    /// The surface the display reads at process address `address` when it has a host image.
    pub(crate) fn presented_surface(&self, address: u64) -> Option<u32> {
        self.by_storage.starting_at(address).find(|&id| {
            self.images
                .get(id as usize)
                .and_then(Option::as_ref)
                .is_some_and(|image| image.host.is_some())
        })
    }
    /// A renderer view as the display's `surface` of the host image whose storage starts at
    /// process address `address`. Returns none when no host image starts there.
    pub(crate) fn frame(
        &mut self,
        address: u64,
        surface: &TextureInfo,
    ) -> Result<Option<TextureView>, HostDriverError> {
        let Some(id) = self.presented_surface(address) else {
            return Ok(None);
        };
        let frame = self.frame;
        let factory = self
            .factory
            .as_ref()
            .expect("the executor starts before presenting");
        let image = self.images[id as usize].as_mut().expect("found above");
        image.last_used_frame = frame;
        let host = image.host.as_mut().expect("found above");
        if let Some((_, view)) = host
            .display
            .iter()
            .find(|(format, _)| *format == surface.format.format)
        {
            return Ok(Some(view.clone()));
        }
        let native = factory.view(&host.image, surface, (0, 0), ViewUse::Sampled)?;
        let view = factory.present_view(&native, surface)?;
        host.display.push((surface.format.format, view.clone()));
        Ok(Some(view))
    }
}

/// The texels of `level` a write of `extent` texels at `offset` reaches in
/// each of `layers`: the layer, or of a 3D texture the depth `slices` the
/// write names, every slice of the level when it names none.
fn written_regions(
    description: &Description,
    (level, layers, slices): (u32, std::ops::Range<u32>, Option<std::ops::Range<u32>>),
    offset: [u32; 2],
    extent: [u32; 2],
) -> impl Iterator<Item = jinnxd_texture::TexelRegion> {
    let (layers, [z, depth]) = if description.target == texture::TARGET_3D {
        let slices = slices.unwrap_or(0..(description.depth >> level).max(1));
        (0..1, [slices.start, slices.len() as u32])
    } else {
        (layers, [0, 1])
    };
    layers.map(move |layer| jinnxd_texture::TexelRegion {
        level,
        layer,
        offset: [offset[0], offset[1], z],
        extent: [extent[0], extent[1], depth],
    })
}

/// The fault of a use of `image`, whose storage is `where_`.
#[cold]
fn unbacked(entry: &'static str, image: &HostImage, where_: &str) -> HostDriverError {
    unsupported(
        entry,
        format!(
            "a texture at {:#x} ({:?}) over {where_}",
            image.address, image.description
        ),
    )
}

/// Replaces the covered slice of sorted mapped runs before an image's first use.
fn replace_pending_pages(pages: &mut Vec<ImagePageMapping>, mapping: ImagePageMapping) {
    let end = mapping.offset + mapping.size;
    let first = pages.partition_point(|page| page.offset + page.size <= mapping.offset);
    let last = pages[first..].partition_point(|page| page.offset < end) + first;
    let before = pages
        .get(first)
        .filter(|page| page.offset < mapping.offset)
        .map(|page| ImagePageMapping {
            size: mapping.offset - page.offset,
            ..*page
        });
    let after = last
        .checked_sub(1)
        .and_then(|i| pages.get(i))
        .filter(|page| page.offset + page.size > end)
        .map(|page| ImagePageMapping {
            offset: end,
            size: page.offset + page.size - end,
            address: page.address.map(|at| at.offset(end - page.offset)),
            ..*page
        });
    pages.splice(
        first..last,
        [before, mapping.address.map(|_| mapping), after]
            .into_iter()
            .flatten(),
    );
}

/// Logs that absorbed surface `old`, which the GPU wrote, lost those writes to the surface at
/// `address`.
#[cold]
fn lost_writes(old: &HostImage, address: u64, description: &Description) {
    log::warn!(
        target: "Nvn",
        "the texture at {:#x} ({:?}) became part of the texture at {address:#x} ({description:?}); \
         what the GPU wrote to it is lost",
        old.address,
        old.description
    );
}
/// `spans` with each run of adjoining ones as one.
fn joined(
    spans: impl Iterator<Item = std::ops::Range<u64>>,
) -> SmallVec<[std::ops::Range<u64>; 4]> {
    let mut runs = SmallVec::<[std::ops::Range<u64>; 4]>::new();
    for span in spans {
        match runs.last_mut() {
            Some(run) if run.end == span.start => run.end = span.end,
            _ => runs.push(span),
        }
    }
    runs
}
/// Brings the GPU writes over the physical pages of `mappings` into guest memory, before a CPU
/// load of texels from them.
fn load_ready_pages(
    mappings: &[ImagePageMapping],
    pools: &mut crate::pools::HostPools,
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    let pages = mappings
        .iter()
        .filter_map(|page| Some((page.address?.address, page.size)));
    for run in joined(pages.map(|(address, size)| address..address + size)) {
        pools.load_ready(&run, recorder)?;
    }
    Ok(())
}
/// Logs that the texture at `address`, in storage without a CPU mapping, loads on the CPU for
/// the reason `load` names.
#[cold]
fn cpu_load(address: u64, description: &Description, load: GpuLoad) {
    log::debug!(
        target: "Nvn",
        "the texture at {address:#x} ({description:?}) loads on the CPU: {load:?}"
    );
}
/// Logs that a CPU write to a texture the GPU wrote is not loaded. Tracking is by page, so the
/// write may be to other bytes on the texture's pages.
#[cold]
fn skipped_load(address: u64, description: &Description) {
    log::warn!(
        target: "Nvn",
        "the CPU possibly wrote the texture at {address:#x} ({description:?}), which holds GPU \
         writes; the texture keeps the GPU's texels"
    );
}
impl HostImages {
    /// Tells saves which part holds the writes to surfaces sent so far, which they can read from
    /// that part on. Call it before the CPU can learn that the writes completed: before the epoch
    /// of a completion ends, and before an event release or a report, which the CPU can meet
    /// inside the epoch.
    pub(crate) fn send_writes(&mut self, recorder: &mut DriverRecorder) {
        self.writes.unsent.send(recorder);
        for surface in self.first_writes.drain(..) {
            // An image made again since then may wait for its own first texels.
            if let Some(host) = self.images[surface as usize]
                .as_mut()
                .and_then(|image| image.host.as_mut())
                && host.load_state == VirtualLoadState::Loaded
            {
                host.image.first_texels_sent(recorder);
            }
        }
    }
    /// Stages the texels of the surfaces written since the last hand-over whose storage the
    /// CPU read before, in the open epoch, which the caller hands over next. The next
    /// completion issued writes them back once the epoch completed, and a CPU access before
    /// then waits for that epoch only, and for no copy of its own.
    ///
    /// # Errors
    /// Returns the device error of the staging buffer.
    pub(crate) fn stage_cpu_read_surfaces(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if self.cpu_read_writes.is_empty() {
            return Ok(());
        }
        let mut regions = Vec::new();
        let mut saves = Vec::new();
        let mut size = 0;
        for surface in self.cpu_read_writes.drain(..) {
            let Some(save) = self
                .images
                .get(surface as usize)
                .and_then(Option::as_ref)
                .and_then(|image| image.host.as_ref())
                .and_then(|host| host.save.as_ref())
            else {
                continue;
            };
            if let Some(region) = save.staged_region(size) {
                size = region.destination.end;
                saves.push((save.clone(), region.destination.clone()));
                regions.push(region);
            }
        }
        if regions.is_empty() {
            return Ok(());
        }
        let read = StagedRead::new(recorder.stage_image_regions(&regions)?);
        self.write_backs.extend(
            saves
                .into_iter()
                .map(|(save, bytes)| save.staged(&read, bytes)),
        );
        Ok(())
    }
    /// The write-backs of the texels staged since the last call, which the next completion
    /// runs once its epoch completed.
    pub(crate) fn has_write_backs(&self) -> bool {
        !self.write_backs.is_empty()
    }
    pub(crate) fn take_write_backs(&mut self) -> Vec<StagedWriteBack> {
        std::mem::take(&mut self.write_backs)
    }
}
/// What saves surface `id`'s `image` into its storage at `address`, with the
/// executor's image factory and timeline; its save queues the surface's `SAVED_MARK` in `marks`.
#[cold]
fn surface_save(
    factory: &GuestImages,
    parts: &Arc<Parts>,
    marks: &Marks,
    id: u32,
    image: &GuestImage,
    address: PoolAddress,
) -> Result<Option<Arc<SurfaceSave>>, HostDriverError> {
    let marks = marks.clone();
    let ended = Box::new(move || marks.push((id, SAVED_MARK)));
    factory.surface_save(image, address, parts.clone(), ended)
}
/// Adds the NVN descriptor to native image errors that carry a message.
#[cold]
fn describe_native_texture_error(
    mut error: HostDriverError,
    description: &Description,
) -> HostDriverError {
    if let Some(TextureCacheError::Native(native)) = error.downcast_mut::<TextureCacheError>()
        && let jinnxd_vulkan::Error::Message(message) = native.as_mut()
    {
        message.push_str(&format!(" ({description:?})"));
    }
    error
}

/// Logs that the GPU's writes to a texture cannot reach its CPU-mappable storage.
#[cold]
fn unsaveable(address: u64, description: &Description) {
    log::warn!(
        target: "Nvn",
        "the GPU wrote the texture at {address:#x} ({description:?}), whose texels cannot be \
         saved into its storage; the CPU reads the storage without the GPU's writes"
    );
}
/// A view of `image` showing `view` of `texture`, whose first level and layer are `at` in the
/// surface.
fn make_view(
    factory: &GuestImages,
    image: &GuestImage,
    (texture, view): (&Texture, &View),
    (level, layer): (u32, u32),
    entry: &'static str,
) -> Result<Arc<ImageView>, HostDriverError> {
    let (info, _, _) = guest_texture::view_info(texture, view)
        .ok_or_else(|| unsupported(entry, format!("{view:?} of {:?}", texture.description)))?;
    let first_level = match view.set & texture::VIEW_LEVELS {
        0 => 0,
        _ => i32::from(view.base_level),
    };
    let first_layer = match view.set & texture::VIEW_LAYERS {
        0 => 0,
        _ => i32::from(view.first_layer),
    };
    let at = (first_layer + layer as i32, first_level + level as i32);
    let usage = match view.set & texture::VIEW_ATTACHMENT {
        0 => ViewUse::Sampled,
        _ => ViewUse::Attachment,
    };
    factory.view(image, &info, at, usage)
}

/// A storage change for an image the executor does not have: the game's side queued it out of
/// order with the image's creation or release.
#[derive(Debug)]
struct UnknownImage(u32);

impl std::fmt::Display for UnknownImage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "a storage change for image {}, which the executor does not have",
            self.0
        )
    }
}
impl std::error::Error for UnknownImage {}

/// Fails for multisampled storage outside the host's common framebuffer sample counts.
fn check_host_samples(
    samples: ash::vk::SampleCountFlags,
    recorder: &DriverRecorder,
) -> Result<(), HostDriverError> {
    if samples == ash::vk::SampleCountFlags::TYPE_1
        || recorder
            .device()
            .capabilities()
            .sample_counts
            .contains(samples)
    {
        return Ok(());
    }
    Err(unsupported(
        "nvnTextureInitialize",
        format!(
            "{}-sample texture storage outside the host's common framebuffer sample counts",
            samples.as_raw()
        ),
    ))
}
