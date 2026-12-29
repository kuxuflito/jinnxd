use crate::{
    Error, GpuQueue, GpuQueues, Result,
    capabilities::{
        self, Capabilities, Features, HardwareInfo, Platform, Probe, SwapchainMaintenance,
    },
    format::FormatSupport,
};
use ash::{Entry, vk};
use jinnxd_shader::BindingPolicy;
use std::{
    cell::Cell,
    collections::BTreeMap,
    ffi::{CStr, c_void},
    marker::PhantomData,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
};

#[derive(Clone, Default)]
pub struct ValidationLog {
    messages: Arc<Mutex<Vec<String>>>,
}
impl ValidationLog {
    pub fn messages(&self) -> Vec<String> {
        self.messages
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}
unsafe extern "system" fn debug_callback(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: Vulkan passes valid callback data for the call's duration.
    let data = unsafe { &*data };
    // SAFETY: The message is a nul-terminated string valid for the call.
    let message = unsafe { CStr::from_ptr(data.p_message) }.to_string_lossy();
    if !kind.intersects(
        vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
            | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
    ) {
        log::warn!(target: "Gpu", "Vulkan: {message}");
        return vk::FALSE;
    }
    // SAFETY: Vulkan calls this only while the messenger and its retained log
    // exist.
    let log = unsafe { &*(user as *const ValidationLog) };
    let message = message.into_owned();
    eprintln!("Vulkan validation: {message}");
    log.messages
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(message);
    vk::FALSE
}

pub struct Instance {
    pub(crate) entry: Entry,
    pub(crate) raw: ash::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    log: Box<ValidationLog>,
    /// The forms of swapchain maintenance whose surface extension this
    /// instance enabled; empty for an instance without surfaces or without
    /// surface maintenance.
    surface_forms: Vec<SwapchainMaintenance>,
}
impl Instance {
    pub fn new(extensions: &[&CStr], validation: bool) -> Result<Arc<Self>> {
        // The dynamically loaded library is retained until all Vulkan owners drop.
        let entry = unsafe { Entry::load() }.map_err(|e| Error::Message(e.to_string()))?;
        if unsafe { entry.try_enumerate_instance_version() }?.unwrap_or(vk::API_VERSION_1_0)
            < vk::API_VERSION_1_3
        {
            return Err(Error::Unsupported("Vulkan 1.3 loader"));
        }
        let mut available = unsafe { entry.enumerate_instance_extension_properties(None) }?;
        if validation {
            available.extend(unsafe {
                entry.enumerate_instance_extension_properties(Some(c"VK_LAYER_KHRONOS_validation"))
            }?);
        }
        let offered = |name: &CStr| {
            available
                .iter()
                .any(|extension| extension.extension_name_as_c_str() == Ok(name))
        };
        let mut names = extensions.to_vec();
        let mut surface_forms = Vec::new();
        if extensions.contains(&ash::khr::surface::NAME) {
            // Devices are selected after the instance exists, so every offered
            // form of surface maintenance is enabled, and device selection
            // chooses among the forms enabled here. Presentation works without
            // any of them.
            surface_forms = SwapchainMaintenance::FORMS
                .into_iter()
                .filter(|form| offered(form.surface_extension()))
                .collect();
            if !surface_forms.is_empty() {
                // Every form of surface maintenance depends on it.
                names.push(ash::khr::get_surface_capabilities2::NAME);
            }
            names.extend(surface_forms.iter().map(|form| form.surface_extension()));
            if offered(ash::ext::swapchain_colorspace::NAME) {
                names.push(ash::ext::swapchain_colorspace::NAME);
            }
        }
        if validation {
            names.extend([
                ash::ext::debug_utils::NAME,
                ash::ext::validation_features::NAME,
            ]);
        }
        names.sort();
        names.dedup();
        let missing: Vec<_> = names
            .iter()
            .filter(|name| !offered(name))
            .map(|name| name.to_string_lossy().into_owned())
            .collect();
        if !missing.is_empty() {
            return Err(Error::Message(format!(
                "missing Vulkan instance extensions: {}",
                missing.join(", ")
            )));
        }
        let layers = if validation {
            vec![c"VK_LAYER_KHRONOS_validation".as_ptr()]
        } else {
            vec![]
        };
        let pointers: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
        let application = vk::ApplicationInfo::default()
            .application_name(c"jinnxd")
            .api_version(vk::API_VERSION_1_3);
        let features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut validation_features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&features);
        let mut log = Box::<ValidationLog>::default();
        let mut debug_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(debug_callback))
            .user_data((&mut *log as *mut ValidationLog).cast());
        let mut create = vk::InstanceCreateInfo::default()
            .application_info(&application)
            .enabled_extension_names(&pointers)
            .enabled_layer_names(&layers);
        if validation {
            create = create
                .push_next(&mut validation_features)
                .push_next(&mut debug_info);
        }
        let raw = unsafe { entry.create_instance(&create, None) }?;
        let mut owner = Self {
            entry,
            raw,
            debug: None,
            log,
            surface_forms,
        };
        if validation {
            let api = ash::ext::debug_utils::Instance::new(&owner.entry, &owner.raw);
            debug_info.p_next = std::ptr::null();
            let messenger = unsafe { api.create_debug_utils_messenger(&debug_info, None) }?;
            owner.debug = Some((api, messenger));
        }
        Ok(Arc::new(owner))
    }
    pub fn raw(&self) -> &ash::Instance {
        &self.raw
    }
    pub fn entry(&self) -> &Entry {
        &self.entry
    }
    pub fn validation_log(&self) -> ValidationLog {
        (*self.log).clone()
    }
}
impl Drop for Instance {
    fn drop(&mut self) {
        unsafe {
            if let Some((api, messenger)) = &self.debug {
                api.destroy_debug_utils_messenger(*messenger, None);
            }
            self.raw.destroy_instance(None);
        }
    }
}

/// Borrows a surface whose native window and instance remain alive.
#[derive(Clone, Copy)]
pub struct SurfaceRef<'a> {
    pub(crate) handle: vk::SurfaceKHR,
    pub(crate) instance: &'a Arc<Instance>,
}
impl<'a> SurfaceRef<'a> {
    /// # Safety
    /// The surface must belong to this instance. Its native display/window and
    /// surface must remain valid for the entire borrow, including pending presents.
    pub unsafe fn new(instance: &'a Arc<Instance>, handle: vk::SurfaceKHR) -> Self {
        Self { instance, handle }
    }
}

struct SelectionOptions<'a> {
    vertex_store_and_atomics: bool,
    geometry_shaders: bool,
    layer_vertex_tessellation: bool,
    optional_samplers: bool,
    legacy_storage_image_features: bool,
    image_4444_formats: bool,
    sparse_buffers: bool,
    feedback_and_primitive_queries: bool,
    /// The instance enables the validation layer.
    validated: bool,
    settings: crate::DeviceSettings,
    required_device: Option<&'a str>,
}
impl Default for SelectionOptions<'_> {
    fn default() -> Self {
        Self {
            vertex_store_and_atomics: true,
            geometry_shaders: true,
            layer_vertex_tessellation: true,
            optional_samplers: true,
            legacy_storage_image_features: true,
            image_4444_formats: true,
            sparse_buffers: true,
            feedback_and_primitive_queries: true,
            validated: false,
            settings: crate::DeviceSettings::default(),
            required_device: None,
        }
    }
}

impl SelectionOptions<'_> {
    fn apply_device_overrides(&self, probe: &Probe, selection: &mut capabilities::Selection) {
        if !self.vertex_store_and_atomics {
            selection.enabled.vertex_pipeline_stores_and_atomics = false;
            selection.capabilities.vertex_store_and_atomics = false;
        }
        if !self.geometry_shaders {
            selection.enabled.geometry_shader = false;
            selection.capabilities.geometry_shaders = false;
            selection.capabilities.geometry_shader_passthrough = false;
        }
        if !self.layer_vertex_tessellation {
            selection.enabled.shader_output_layer = false;
            selection.capabilities.layer_vertex_tessellation = false;
        }
        selection.enabled.robust_buffer_access &= probe.features.robust_buffer_access;
        if !self.legacy_storage_image_features {
            // Leave shader capability reports unchanged while disabling native features.
            selection.enabled.shader_storage_image_read_without_format = false;
            selection.enabled.shader_storage_image_write_without_format = false;
        }
    }
}

/// A physical device and driver exposed by the Vulkan loader for headless work.
#[derive(Debug)]
#[non_exhaustive]
pub struct HeadlessDevice {
    /// The device and driver build identifier accepted for strict selection.
    pub id: String,
    /// The device and driver's display names and version.
    pub hardware: HardwareInfo,
    /// The reason the device cannot be selected, if one exists.
    pub unavailable: Option<Error>,
}

/// Device-local memory alignment and types eligible to back native sparse buffer aliases.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NativeSparseBuffers {
    pub(crate) alignment: u64,
    pub(crate) memory_types: u32,
}
impl NativeSparseBuffers {
    fn probe(device: &Device) -> Option<Self> {
        if !device.capabilities.sparse_buffer {
            return None;
        }
        let usage = crate::guest_memory::sparse_buffers::native_sparse_alias_usage(device);
        let probe_size = 64 * 1024;
        let info = vk::BufferCreateInfo::default()
            .flags(crate::resources::Buffer::SPARSE_ALIAS_FLAGS)
            .size(probe_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `info` describes a valid probe buffer for this device.
        let handle = unsafe { device.raw.create_buffer(&info, None) }.ok()?;
        // SAFETY: `handle` is live on `device`.
        let requirements = unsafe { device.raw.get_buffer_memory_requirements(handle) };
        // SAFETY: `handle` has not been bound and is no longer needed.
        unsafe { device.raw.destroy_buffer(handle, None) };
        if requirements.size != probe_size || !requirements.alignment.is_power_of_two() {
            return None;
        }
        let excluded = vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD
            | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD;
        let memory_types = (0..device.memory.memory_type_count)
            .filter(|&kind| {
                let flags = device.memory.memory_types[kind as usize].property_flags;
                requirements.memory_type_bits & (1u32 << kind) != 0
                    && flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    && !flags.intersects(excluded)
            })
            .fold(0u32, |mask, kind| mask | (1u32 << kind));
        (memory_types != 0).then_some(Self {
            alignment: requirements.alignment,
            memory_types,
        })
    }
}

/// Where draws take their fragment size from. The primitive rate never applies.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FragmentRate {
    /// The rate attachment's texel, or one pixel without an attachment.
    Attachment,
    /// This size, ignoring any rate attachment.
    Size(vk::Extent2D),
}

pub struct Device {
    descriptor_allocators: Mutex<crate::descriptor_pool::DescriptorLayoutCache>,
    pub(crate) memory_blocks: AtomicU64,
    pub(crate) physical_memory_bytes: AtomicU64,
    pub(crate) local_memory_bytes: AtomicU64,
    /// The bytes of guest memory imported with a memory type of a `DEVICE_LOCAL` heap.
    pub(crate) imported_local_bytes: AtomicU64,
    pub(crate) instance: Arc<Instance>,
    pub(crate) raw: ash::Device,
    pub(crate) physical: vk::PhysicalDevice,
    pub(crate) memory: vk::PhysicalDeviceMemoryProperties,
    /// The memory the firmware reserves for the GPU, where the kernel driver reports it
    /// (`allocation_policy::read_reserved_vram_bytes`).
    reserved_vram_bytes: Option<u64>,
    pci_address: Option<crate::PciAddress>,
    /// The kernel driver's limit on the processor's memory the GPU maps, on an integrated GPU
    /// whose kernel driver reports it.
    mapped_memory: Option<crate::mapped_memory::MappedMemoryLimit>,
    pub(crate) family: u32,
    /// The queue family used by `vkQueuePresentKHR`; equals `family` when sharing the graphics
    /// queue or when a second queue was allocated in `family`.
    pub(crate) present_family: u32,
    /// The graphics family and the compute-only family whose queue runs the
    /// work of the guest's side channels, when it does; buffers and images are
    /// shared between the two.
    pub(crate) channel_families: Option<[u32; 2]>,
    pub(crate) shaders: ash::ext::shader_object::Device,
    pub(crate) calibrated_timestamps: Option<ash::ext::calibrated_timestamps::Device>,
    pub(crate) driver_conditional: Option<ash::ext::conditional_rendering::Device>,
    /// Present when the device offers `VK_AMD_buffer_marker`.
    pub(crate) buffer_marker: Option<ash::amd::buffer_marker::Device>,
    /// Present when the device offers `VK_KHR_push_descriptor`.
    pub(crate) push_descriptor: Option<ash::khr::push_descriptor::Device>,
    /// Present when the device enables `VK_EXT_descriptor_buffer`.
    pub(crate) descriptor_buffer: Option<ash::ext::descriptor_buffer::Device>,
    /// Uniform bindings excluded from push descriptor layouts, chosen by the
    /// first program that qualifies for them and fixed for this device.
    /// Programs are created on compilation workers, so the choice is shared.
    pub(crate) push_descriptor_reserved_bindings: OnceLock<&'static [u32]>,
    pub(crate) feedback: Option<(
        ash::ext::transform_feedback::Device,
        crate::graphics::feedback::FeedbackLimits,
    )>,
    id: String,
    capabilities: Capabilities,
    hardware: HardwareInfo,
    formats: FormatSupport,
    enabled: Features,
    /// The cooperative matrices the device enables, when it offers them.
    cooperative_matrices: Option<crate::capabilities::CooperativeMatrices>,
    pub(crate) sample_location_properties: Option<crate::graphics::SampleLocationProperties>,
    pub(crate) sample_location_api: Option<ash::ext::sample_locations::Device>,
    shading_rate: Option<ash::khr::fragment_shading_rate::Device>,
    feedback_loop: Option<ash::ext::attachment_feedback_loop_dynamic_state::Device>,
    /// Present when the device enables task and mesh shaders.
    pub(crate) mesh_shader: Option<ash::ext::mesh_shader::Device>,
    /// `vkReleaseSwapchainImages`, present when the device enables a form of
    /// swapchain maintenance.
    pub(crate) release_swapchain_images: Option<vk::PFN_vkReleaseSwapchainImagesEXT>,
    /// Present when the device supports device addresses: the functions
    /// that import guest memory.
    pub(crate) guest_import: Option<crate::guest_memory::GuestImportApi>,
    pub(crate) imported_sparse_buffers:
        Option<crate::guest_memory::sparse_buffers::ImportedSparseBuffers>,
    pub(crate) native_sparse_buffers: Option<NativeSparseBuffers>,
    /// The transform feedback usage of the host driver's guest memory buffers, or none where
    /// they take none (`guest_memory::capture_usage`).
    pub(crate) capture_usage: vk::BufferUsageFlags,
    /// Present when the startup probe admitted address segments.
    pub(crate) address_segments: Option<crate::guest_memory::segments::AddressSegmentSupport>,
    limits: vk::PhysicalDeviceLimits,
    texel_buffer_alignment: crate::capabilities::TexelBufferAlignment,
    max_custom_border_color_samplers: u32,
    custom_border_color_samplers: AtomicU32,
    pub(crate) ownership_bits: Arc<OwnershipSpace>,
}
/// Command buffer ownership bits, one per pool slot. The space grows as
/// command pools reserve slots.
#[derive(Default)]
pub(crate) struct OwnershipSpace {
    used: Mutex<Vec<u64>>,
}
/// A run of ownership bits, given back when the last holder drops: the
/// pool, the uses of its slots and the lists those uses retain, so no list
/// clears a bit another pool owns.
pub(crate) struct OwnershipBits {
    space: Arc<OwnershipSpace>,
    first: u32,
    count: u32,
}
impl OwnershipSpace {
    /// The lowest run of `count` free bits, for the slots of a new command
    /// pool.
    pub(crate) fn take(self: &Arc<Self>, count: u32) -> Result<OwnershipBits> {
        let mut used = self.used.lock().unwrap();
        let taken = |used: &[u64], bit: u32| {
            used.get((bit / 64) as usize)
                .is_some_and(|word| word & (1 << (bit % 64)) != 0)
        };
        let mut first = 0;
        while let Some(bit) = (first..first + count).find(|&bit| taken(&used, bit)) {
            first = bit + 1;
        }
        let words = (first + count).div_ceil(64) as usize;
        let missing = words.saturating_sub(used.len());
        if missing != 0 {
            used.try_reserve(missing)
                .map_err(|_| Error::Unsupported("command buffer ownership metadata"))?;
            used.resize(words, 0);
        }
        for bit in first..first + count {
            used[(bit / 64) as usize] |= 1 << (bit % 64);
        }
        Ok(OwnershipBits {
            space: self.clone(),
            first,
            count,
        })
    }
}
impl OwnershipBits {
    /// The bit of slot `slot`.
    pub(crate) fn bit(&self, slot: usize) -> u32 {
        self.first + slot as u32
    }
}
impl Drop for OwnershipBits {
    fn drop(&mut self) {
        let mut used = self.space.used.lock().unwrap();
        for bit in self.first..self.first + self.count {
            used[(bit / 64) as usize] &= !(1 << (bit % 64));
        }
    }
}
impl Device {
    /// The layout cache entry of `key` (`DescriptorLayoutCache`).
    pub(crate) fn descriptor_allocator(
        &self,
        key: crate::descriptor_pool::DescriptorLayoutKey,
    ) -> Result<Arc<crate::descriptor_pool::DescriptorAllocator>> {
        self.descriptor_allocators
            .lock()
            .unwrap()
            .allocator(self, key)
    }
    /// Destroys the descriptor layouts that only the device's cache owns and the pools that
    /// ended set caches left with the others.
    ///
    /// # Safety
    /// No unfinished command buffer uses a set or template of a dropped set cache.
    pub(crate) unsafe fn release_unused_descriptor_layouts(&self) {
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            self.descriptor_allocators.lock().unwrap().release_unused();
        }
    }
    /// Physical regular blocks, including provisional creation reservations.
    /// Independent allocation domains share the UMA heap total.
    pub fn memory_stats(&self) -> crate::DeviceMemoryStats {
        crate::DeviceMemoryStats {
            blocks: self.memory_blocks.load(Ordering::Acquire),
            physical_bytes: self.physical_memory_bytes.load(Ordering::Acquire),
            device_local_bytes: self.local_memory_bytes.load(Ordering::Acquire),
        }
    }
    pub fn id(&self) -> &str {
        &self.id
    }
    /// Whether the renderer runs the work of the guest's side channels on a
    /// compute queue.
    pub fn has_compute_queue(&self) -> bool {
        self.channel_families.is_some()
    }
    /// Capability reports adjusted for this device's supported feature admission.
    /// Actual native creation bits are available from `enabled_features`.
    pub fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }
    /// Whether the device is an integrated GPU, which reaches system memory without crossing
    /// a bus.
    pub fn is_integrated(&self) -> bool {
        // SAFETY: `physical` is the physical device of this instance's live device.
        let properties = unsafe {
            self.instance
                .raw
                .get_physical_device_properties(self.physical)
        };
        properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
    }
    /// Whether the startup probe admitted address segments, which shaders reach the host
    /// driver's GPU address space through.
    pub fn address_segments(&self) -> bool {
        self.address_segments.is_some()
    }
    /// Whether the device has address segments whose units bind device memory only, with no
    /// imports of guest pages: every unit a pool holds bytes of shows a home of device memory.
    pub fn segment_unit_homes(&self) -> bool {
        self.address_segments
            .as_ref()
            .is_some_and(|support| support.imports.is_none())
    }
    /// Alignment required of sparse import offsets, available after the alias probe succeeds.
    pub fn sparse_import_alignment(&self) -> Option<u64> {
        self.imported_sparse_buffers
            .as_ref()
            .map(|sparse| sparse.alignment)
    }
    /// Alignment required of native device-local sparse buffer binds, when supported.
    pub fn sparse_native_alignment(&self) -> Option<u64> {
        self.native_sparse_buffers
            .as_ref()
            .map(|sparse| sparse.alignment)
    }
    /// Whether buffers created by the host driver can expose 64-bit GPU device addresses to
    /// programs in the block form, whose pushed block the device has to have room for.
    pub fn has_host_driver_device_addresses(&self) -> bool {
        self.enabled.buffer_device_address
            && self.enabled.shader_int64
            && self.limits.max_push_constants_size >= jinnxd_shader::blocks::PUSHED_BLOCK_BYTES
    }
    /// Whether `VK_EXT_descriptor_buffer` is enabled on this device.
    pub(crate) fn supports_descriptor_buffer(&self) -> bool {
        self.descriptor_buffer.is_some()
    }
    /// `VK_EXT_descriptor_buffer` properties when enabled.
    pub(crate) fn descriptor_buffer_properties(
        &self,
    ) -> Option<&crate::capabilities::DescriptorBufferProperties> {
        self.capabilities.descriptor_buffer.as_ref()
    }
    /// The memory the firmware reserves for the GPU, where the kernel driver reports it.
    pub(crate) fn reserved_vram_bytes(&self) -> Option<u64> {
        self.reserved_vram_bytes
    }
    /// The kernel driver's limit on the processor's memory the GPU maps, where jinnxd checks
    /// its memory against it.
    pub(crate) fn mapped_memory(&self) -> Option<&crate::mapped_memory::MappedMemoryLimit> {
        self.mapped_memory.as_ref()
    }
    /// The memory past the kernel driver's limit on the processor's memory the GPU maps that
    /// ended a game with `failure`, if it did. The memory may have been refused on another
    /// thread than the one that failed, or lost its type on the way; this takes the refusal.
    pub fn take_mapped_memory_shortfall(
        &self,
        failure: &(dyn std::error::Error + 'static),
    ) -> Option<crate::MappedMemoryShortfall> {
        self.mapped_memory.as_ref()?.take_shortfall(failure)
    }
    /// Forgets what an earlier game did under the kernel driver's limit on the processor's
    /// memory the GPU maps, as a game starts.
    pub fn reset_mapped_memory_shortfall(&self) {
        if let Some(limit) = &self.mapped_memory {
            limit.reset();
        }
    }
    /// Size in bytes of the largest `DEVICE_LOCAL` memory heap on this device.
    pub fn largest_device_local_heap(&self) -> u64 {
        let count = self.memory.memory_heap_count as usize;
        self.memory.memory_heaps[..count]
            .iter()
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .max()
            .unwrap_or(0)
    }
    /// Whether a host-visible `DEVICE_LOCAL` heap larger than `SMALL_BAR_LIMIT` is present.
    pub fn has_rebar_device_local(&self) -> bool {
        /// The size of a host-visible `DEVICE_LOCAL` heap without resizable BAR (ReBAR):
        /// 256 MiB.
        const SMALL_BAR_LIMIT: u64 = 256 * 1024 * 1024;
        let required = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        types.iter().any(|ty| {
            ty.property_flags.contains(required)
                && self.memory.memory_heaps[ty.heap_index as usize].size > SMALL_BAR_LIMIT
        })
    }
    /// Current `(usage, budget)` in bytes across all `DEVICE_LOCAL` heaps, when
    /// `VK_EXT_memory_budget` is enabled, both without the guest memory imported into those
    /// heaps, and the budget full when the imports reach it. A driver counts an import in the
    /// usage and in the budget of its heap, but the import takes no memory that freeing an
    /// allocation could give back, and it would raise the share of the budget in use for every
    /// caller that compares the two.
    pub fn device_local_budget(&self) -> Option<(u64, u64)> {
        if !self.capabilities.memory_budget {
            return None;
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        // SAFETY: `self.physical` belongs to `self.instance` and `VK_EXT_memory_budget` is active.
        unsafe {
            self.instance
                .raw
                .get_physical_device_memory_properties2(self.physical, &mut props);
        }
        let count = self.memory.memory_heap_count as usize;
        let mut usage = 0u64;
        let mut budget = 0u64;
        for i in 0..count {
            if self.memory.memory_heaps[i]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            {
                usage = usage.saturating_add(budget_props.heap_usage[i]);
                budget = budget.saturating_add(budget_props.heap_budget[i]);
            }
        }
        if budget == 0 {
            return None;
        }
        let imported = self.imported_local_bytes.load(Ordering::Relaxed);
        if imported >= budget {
            // The imports leave nothing: a budget of one byte, all in use, reads as full.
            return Some((1, 1));
        }
        Some((usage.saturating_sub(imported), budget - imported))
    }
    /// Imports one page of a new guest memory backing as a buffer of every kind a host
    /// driver's memory pools bind as, then frees it: whether this device's guest memory import
    /// works for this process, which the capabilities alone do not show (`/dev/udmabuf` may
    /// exist and be closed to the process).
    ///
    /// # Errors
    /// The import's error, or [`crate::Error::Unsupported`] for a device without guest memory
    /// imports or when the page's backing cannot be made.
    pub fn probe_guest_memory_bindings(self: &Arc<Self>) -> crate::Result<()> {
        let import = self.capabilities().device_addresses.import()?;
        let alignment = import.alignment();
        let backing = jinnxd_memory::GuestBacking::new(alignment as usize).map_err(|_| {
            crate::Error::Unsupported("a guest memory backing for the import probe")
        })?;
        let probe_page_range = 0..alignment;
        let pages = crate::GuestMemoryPages::new(&backing, vec![probe_page_range], import)?;
        crate::resources::Buffer::import_guest(self.clone(), pages, crate::GuestMemoryUse::Bindings)
            .map(drop)
    }
    /// Whether host-driver conditions can gate native draws and bound-target clears
    /// (`VK_EXT_conditional_rendering`).
    pub fn supports_driver_conditional(&self) -> bool {
        self.driver_conditional.is_some()
    }
    pub fn hardware(&self) -> &HardwareInfo {
        &self.hardware
    }
    pub fn formats(&self) -> &FormatSupport {
        &self.formats
    }
    /// Features actually passed to logical-device creation, including native safety policy.
    pub fn enabled_features(&self) -> &Features {
        &self.enabled
    }
    /// The cooperative matrices the device enables, when it offers them.
    pub(crate) fn cooperative_matrices(&self) -> Option<&crate::capabilities::CooperativeMatrices> {
        self.cooperative_matrices.as_ref()
    }
    /// The limits the pool heaps of programs in the block form fit in: each stage's and each
    /// pipeline layout's sampled image, sampler and storage image limits across every set it
    /// binds, and each stage's resource limit.
    pub fn pool_heaps(&self) -> jinnxd_shader::blocks::PoolHeaps {
        let limits = &self.limits;
        jinnxd_shader::blocks::PoolHeaps::within(
            limits
                .max_per_stage_descriptor_sampled_images
                .min(limits.max_descriptor_set_sampled_images),
            limits
                .max_per_stage_descriptor_samplers
                .min(limits.max_descriptor_set_samplers),
            limits
                .max_per_stage_descriptor_storage_images
                .min(limits.max_descriptor_set_storage_images),
            limits.max_per_stage_resources,
        )
    }
    /// Whether persistent pool-array sets of `kind` can be written in place while bound and
    /// while commands that do not read the written elements are pending: through descriptor
    /// buffers, or through update-after-bind sets of `kind`. A set's missing elements are null
    /// image views or null texel buffer views, which need `nullDescriptor`; a sampler set holds
    /// the default sampler there.
    pub fn supports_persistent_array(&self, kind: vk::DescriptorType) -> bool {
        if !self.enabled.descriptor_binding_variable_descriptor_count {
            return false;
        }
        let update_after_bind = match kind {
            vk::DescriptorType::SAMPLER => {
                return self.supports_descriptor_buffer()
                    || self.writes_sets_while_bound(
                        self.enabled
                            .descriptor_binding_sampled_image_update_after_bind,
                    );
            }
            vk::DescriptorType::SAMPLED_IMAGE => {
                self.enabled
                    .descriptor_binding_sampled_image_update_after_bind
            }
            vk::DescriptorType::STORAGE_IMAGE => {
                self.enabled
                    .descriptor_binding_storage_image_update_after_bind
            }
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                self.enabled
                    .descriptor_binding_uniform_texel_buffer_update_after_bind
            }
            vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                self.enabled
                    .descriptor_binding_storage_texel_buffer_update_after_bind
            }
            _ => return false,
        };
        self.supports_descriptor_buffer()
            || (self.enabled.null_descriptor && self.writes_sets_while_bound(update_after_bind))
    }
    /// Whether sets of a kind whose update-after-bind feature is `update_after_bind` can be
    /// written while bound and pending, in elements no pending command reads.
    fn writes_sets_while_bound(&self, update_after_bind: bool) -> bool {
        update_after_bind
            && self.enabled.descriptor_binding_update_unused_while_pending
            && self.enabled.descriptor_binding_partially_bound
    }
    /// Enabled core Vulkan features used by resource and draw admission.
    pub fn features(&self) -> vk::PhysicalDeviceFeatures {
        self.enabled.core()
    }
    pub fn limits(&self) -> vk::PhysicalDeviceLimits {
        self.limits
    }
    pub(crate) fn texel_buffer_alignment(&self) -> crate::capabilities::TexelBufferAlignment {
        self.texel_buffer_alignment
    }
    /// Whether a texel buffer view takes its own usage, a subset of its buffer's
    /// (`VK_KHR_maintenance5`), rather than every texel usage of the buffer.
    pub(crate) fn supports_buffer_view_usage(&self) -> bool {
        self.enabled.maintenance5
    }
    /// Whether Vulkan 1.3 `synchronization2` (`vkCmdPipelineBarrier2`) is enabled.
    pub(crate) fn synchronization2(&self) -> bool {
        self.enabled.synchronization2
    }
    /// The bindings guest shaders are translated with, for this device's
    /// bound descriptor set limit.
    pub fn binding_policy(&self) -> BindingPolicy {
        BindingPolicy::vulkan(self.limits.max_bound_descriptor_sets)
    }
    /// The host divisor for a guest instance-rate divisor: the guest value
    /// when the device supports attribute divisors, else 1 (every instance),
    /// interpreting the guest register as signed. Values with the high bit set
    /// select 1 as well.
    /// The divisor the host applies to an instance-rate stream with guest
    /// divisor `guest`.
    pub fn host_vertex_divisor(&self, guest: u32) -> u32 {
        if self.capabilities.vertex_attribute_divisor && guest.cast_signed() > 1 {
            guest
        } else {
            1
        }
    }
    pub fn supports_mirror_clamp_to_edge(&self) -> bool {
        self.enabled.sampler_mirror_clamp_to_edge
    }
    /// Whether samplers can take the minimum or maximum of their texels.
    pub(crate) fn supports_sampler_filter_minmax(&self) -> bool {
        self.enabled.sampler_filter_minmax
    }
    /// Whether image views can keep sampling off their first levels
    /// (`NativeImage::view_with_min_level`).
    pub fn supports_view_min_level(&self) -> bool {
        self.capabilities.image_view_min_lod
    }
    pub fn supports_custom_border_color(&self) -> bool {
        self.capabilities.custom_border_color
    }
    pub(crate) fn reserve_custom_sampler(&self) -> Result<()> {
        self.custom_border_color_samplers
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                (count < self.max_custom_border_color_samplers).then(|| count + 1)
            })
            .map(|_| ())
            .map_err(|_| Error::DeviceLimit("custom border color samplers"))
    }
    pub(crate) fn release_custom_sampler(&self) {
        self.custom_border_color_samplers
            .fetch_sub(1, Ordering::Relaxed);
    }
    pub fn name(&self) -> &str {
        &self.hardware.model
    }
    /// Where the GPU sits on the PCI bus, none where the driver does not say.
    pub fn pci_address(&self) -> Option<crate::PciAddress> {
        self.pci_address
    }
    /// Shared resource creation access. Queue submission remains owned by `Queue`.
    pub fn raw(&self) -> &ash::Device {
        &self.raw
    }
    pub fn instance(&self) -> &Arc<Instance> {
        &self.instance
    }
    pub fn queue_family(&self) -> u32 {
        self.family
    }
    pub fn for_surface(surface: SurfaceRef<'_>) -> Result<(Arc<Self>, Queue)> {
        Self::for_surface_with(surface, crate::DeviceSettings::default())
    }
    /// Selects a device for `surface` under the user's `settings`.
    pub fn for_surface_with(
        surface: SurfaceRef<'_>,
        settings: crate::DeviceSettings,
    ) -> Result<(Arc<Self>, Queue)> {
        Self::select(
            surface.instance,
            Some(surface),
            SelectionOptions {
                settings,
                ..SelectionOptions::default()
            },
        )
    }
    /// Selects the same shader-object backend without a presentation surface.
    pub fn headless(instance: &Arc<Instance>) -> Result<(Arc<Self>, Queue)> {
        Self::headless_with(instance, crate::DeviceSettings::default())
    }
    /// [`Self::headless`] under `settings`: a compatible preferred device,
    /// else a discrete, then an integrated GPU.
    pub fn headless_with(
        instance: &Arc<Instance>,
        settings: crate::DeviceSettings,
    ) -> Result<(Arc<Self>, Queue)> {
        Self::select(
            instance,
            None,
            SelectionOptions {
                settings,
                ..SelectionOptions::default()
            },
        )
    }
    /// Opens the specified headless device and driver build.
    ///
    /// # Errors
    /// A specified ID must identify one compatible device and driver build.
    pub fn headless_with_target(
        instance: &Arc<Instance>,
        settings: crate::DeviceSettings,
        required_device: &str,
    ) -> Result<(Arc<Self>, Queue)> {
        Self::select(
            instance,
            None,
            SelectionOptions {
                settings,
                required_device: Some(required_device),
                ..SelectionOptions::default()
            },
        )
    }
    /// Reports the headless devices visible to the loader and opens each compatible device.
    ///
    /// # Errors
    /// Returns an error when physical device enumeration fails. Errors from individual devices
    /// appear in their reports.
    pub fn headless_devices(
        instance: &Arc<Instance>,
        settings: crate::DeviceSettings,
    ) -> Result<Vec<HeadlessDevice>> {
        let options = SelectionOptions {
            validated: instance.debug.is_some(),
            settings,
            ..SelectionOptions::default()
        };
        let channel_queues = crate::channel_queues::QueueSetting::for_device();
        let mut by_id = BTreeMap::<_, Vec<_>>::new();
        for (physical, probe) in Self::probes(instance, None)? {
            by_id
                .entry(probe.preparation_id())
                .or_default()
                .push((physical, probe));
        }
        let mut devices = Vec::new();
        for (id, matches) in by_id {
            let ambiguous = matches.len() > 1;
            for (physical, probe) in matches {
                let hardware = probe.hardware(Platform::HOST);
                let unavailable = if ambiguous {
                    Some(Error::HeadlessDeviceAmbiguous(id.clone()))
                } else {
                    Self::admit(probe, None, channel_queues, &options)
                        .and_then(|(probe, selection)| {
                            Self::open(instance, physical, probe, selection, &options)
                        })
                        .err()
                };
                devices.push(HeadlessDevice {
                    id: id.clone(),
                    hardware,
                    unavailable,
                });
            }
        }
        Ok(devices)
    }
    #[cfg(feature = "fault-injection")]
    pub(crate) fn headless_for_graphics_transform_tests(
        instance: &Arc<Instance>,
        vertex_store_and_atomics: bool,
        geometry_shaders: bool,
        layer_vertex_tessellation: bool,
    ) -> Result<(Arc<Self>, Queue)> {
        Self::select(
            instance,
            None,
            SelectionOptions {
                vertex_store_and_atomics,
                geometry_shaders,
                layer_vertex_tessellation,
                ..SelectionOptions::default()
            },
        )
    }
    #[cfg(feature = "fault-injection")]
    pub(crate) fn headless_without_optional_sampler_features(
        instance: &Arc<Instance>,
    ) -> Result<(Arc<Self>, Queue)> {
        Self::select(
            instance,
            None,
            SelectionOptions {
                optional_samplers: false,
                ..SelectionOptions::default()
            },
        )
    }
    #[cfg(feature = "fault-injection")]
    pub(crate) fn headless_without_feedback_and_primitive_queries(
        instance: &Arc<Instance>,
    ) -> Result<(Arc<Self>, Queue)> {
        Self::select(
            instance,
            None,
            SelectionOptions {
                feedback_and_primitive_queries: false,
                ..SelectionOptions::default()
            },
        )
    }
    #[cfg(feature = "fault-injection")]
    pub(crate) fn headless_without_sparse_buffers(
        instance: &Arc<Instance>,
    ) -> Result<(Arc<Self>, Queue)> {
        Self::select(
            instance,
            None,
            SelectionOptions {
                sparse_buffers: false,
                ..SelectionOptions::default()
            },
        )
    }
    #[cfg(feature = "fault-injection")]
    pub(crate) fn headless_without_legacy_storage_image_features(
        instance: &Arc<Instance>,
    ) -> Result<(Arc<Self>, Queue)> {
        Self::select(
            instance,
            None,
            SelectionOptions {
                legacy_storage_image_features: false,
                ..Default::default()
            },
        )
    }
    #[cfg(feature = "fault-injection")]
    pub(crate) fn headless_without_image_4444_formats(
        instance: &Arc<Instance>,
    ) -> Result<(Arc<Self>, Queue)> {
        Self::select(
            instance,
            None,
            SelectionOptions {
                image_4444_formats: false,
                ..Default::default()
            },
        )
    }
    /// Commands exposed by VK_EXT_shader_object, including its dynamic state.
    pub fn shader_objects(&self) -> &ash::ext::shader_object::Device {
        &self.shaders
    }
    fn select(
        instance: &Arc<Instance>,
        surface: Option<SurfaceRef<'_>>,
        options: SelectionOptions<'_>,
    ) -> Result<(Arc<Self>, Queue)> {
        let options = SelectionOptions {
            validated: instance.debug.is_some(),
            ..options
        };
        let mut candidates = Vec::new();
        let channel_queues = crate::channel_queues::QueueSetting::for_device();
        for (physical, probe) in Self::probes(instance, surface)? {
            let id = if let Some(required) = options.required_device {
                let id = probe.preparation_id();
                if id != required {
                    continue;
                }
                id
            } else {
                probe.id()
            };
            let device_type = probe.device_type;
            let surface_forms = surface.map(|_| instance.surface_forms.as_slice());
            let result = Self::admit(probe, surface_forms, channel_queues, &options);
            candidates.push((
                id,
                device_type,
                result.map(|(probe, selection)| (physical, probe, selection)),
            ));
        }
        let index = if let Some(required) = options.required_device {
            match candidates.len() {
                0 => return Err(Error::HeadlessDeviceMissing(required.to_owned())),
                1 => 0,
                _ => return Err(Error::HeadlessDeviceAmbiguous(required.to_owned())),
            }
        } else {
            capabilities::choose(&candidates, options.settings.preferred_gpu.as_deref())
                .ok_or_else(|| {
                    let rejected: Vec<_> = candidates
                        .iter()
                        .filter_map(|(_, _, result)| result.as_ref().err().map(ToString::to_string))
                        .collect();
                    Error::Message(format!(
                        "no compatible Vulkan shader-object device: {}",
                        rejected.join("; ")
                    ))
                })?
        };
        let (_, _, accepted) = candidates.swap_remove(index);
        let (physical, probe, selection) = accepted?;
        Self::open(instance, physical, probe, selection, &options)
    }

    fn probes<'a>(
        instance: &'a Instance,
        surface: Option<SurfaceRef<'a>>,
    ) -> Result<impl Iterator<Item = (vk::PhysicalDevice, Probe)> + 'a> {
        let surfaces = ash::khr::surface::Instance::new(&instance.entry, &instance.raw);
        // SAFETY: The instance is live.
        let devices = unsafe { instance.raw.enumerate_physical_devices() }?;
        Ok(devices.into_iter().map(move |physical| {
            // SAFETY: The physical device and any surface belong to the live instance.
            let probe = unsafe {
                Probe::read(
                    &instance.entry,
                    &instance.raw,
                    physical,
                    |family| match surface {
                        Some(surface) => surfaces.get_physical_device_surface_support(
                            physical,
                            family,
                            surface.handle,
                        ),
                        None => Ok(true),
                    },
                )
            };
            (physical, probe)
        }))
    }

    fn admit(
        mut probe: Probe,
        surface_forms: Option<&[SwapchainMaintenance]>,
        channel_queues: crate::channel_queues::QueueSetting,
        options: &SelectionOptions<'_>,
    ) -> Result<(Probe, capabilities::Selection)> {
        // Test controls remove support before deriving the creation parameters and report.
        if !options.optional_samplers {
            probe.features.custom_border_colors = false;
            probe.features.custom_border_color_without_format = false;
            probe.features.sampler_mirror_clamp_to_edge = false;
            probe
                .extensions
                .retain(|e| e.as_c_str() != ash::ext::custom_border_color::NAME);
        }
        if probe.properties.vertex_divisor_revision < 3 {
            probe.features.vertex_attribute_instance_rate_divisor = false;
        }
        if !options.feedback_and_primitive_queries {
            probe.features.transform_feedback = false;
            probe.features.primitives_generated_query = false;
        }
        if !options.sparse_buffers {
            probe.features.sparse_binding = false;
            probe.features.sparse_residency_aliased = false;
            probe.features.sparse_residency_buffer = false;
        }
        if !options.image_4444_formats {
            probe.features.format_a4r4g4b4 = false;
            probe.features.format_a4b4g4r4 = false;
        }
        // The validation layer does not know the mixed dot product's
        // extension and rejects its modules, so a validated device uses the
        // form it can check.
        if options.validated {
            probe
                .features
                .shader_mixed_float_dot_product_float16_acc_float32 = false;
        }
        let selection = capabilities::select(
            &probe,
            Platform::HOST,
            surface_forms,
            channel_queues,
            &options.settings,
        )
        .map_err(|missing| {
            Error::Message(format!(
                "{} [{}]: {}",
                probe.name,
                probe.id(),
                missing.join(", ")
            ))
        })?;
        Ok((probe, selection))
    }

    fn open(
        instance: &Arc<Instance>,
        physical: vk::PhysicalDevice,
        probe: Probe,
        mut selection: capabilities::Selection,
        options: &SelectionOptions<'_>,
    ) -> Result<(Arc<Self>, Queue)> {
        options.apply_device_overrides(&probe, &mut selection);
        let raw = create_logical_device(instance, physical, &selection)?;
        // SAFETY: The device was created with one queue in the selected main family.
        let queue = unsafe { raw.get_device_queue(selection.family, 0) };
        let present_raw = selection.present_queue.map(|(family, index)| {
            // SAFETY: `create_logical_device` allocated `index + 1` queues in `family`.
            unsafe { raw.get_device_queue(family, index) }
        });
        let present_family = selection
            .present_queue
            .map_or(selection.family, |(family, _)| family);
        let shaders = ash::ext::shader_object::Device::new(&instance.raw, &raw);
        let calibrated_timestamps = (selection
            .extensions
            .contains(&ash::ext::calibrated_timestamps::NAME)
            && calibrates_device_domain(instance, physical))
        .then(|| ash::ext::calibrated_timestamps::Device::new(&instance.raw, &raw));
        let driver_conditional = selection
            .enabled
            .conditional_rendering
            .then(|| ash::ext::conditional_rendering::Device::new(&instance.raw, &raw));
        let buffer_marker = selection
            .extensions
            .contains(&ash::amd::buffer_marker::NAME)
            .then(|| ash::amd::buffer_marker::Device::new(&instance.raw, &raw));
        let push_descriptor = selection
            .capabilities
            .max_push_descriptors
            .map(|_| ash::khr::push_descriptor::Device::new(&instance.raw, &raw));
        let descriptor_buffer = selection
            .enabled
            .descriptor_buffer
            .then(|| ash::ext::descriptor_buffer::Device::new(&instance.raw, &raw));
        let feedback = selection
            .enabled
            .transform_feedback
            .then(|| transform_feedback(instance, physical, &raw));
        let shading_rate = selection
            .capabilities
            .shading_rate_tile
            .map(|_| ash::khr::fragment_shading_rate::Device::new(&instance.raw, &raw));
        let feedback_loop = selection
            .capabilities
            .dynamic_attachment_feedback_loop
            .then(|| {
                ash::ext::attachment_feedback_loop_dynamic_state::Device::new(&instance.raw, &raw)
            });
        let mesh_shader = selection
            .capabilities
            .mesh_shaders
            .is_some()
            .then(|| ash::ext::mesh_shader::Device::new(&instance.raw, &raw));
        let release_swapchain_images = selection
            .swapchain_maintenance
            .and_then(|form| release_swapchain_images(instance, &raw, form));
        let guest_import = selection
            .capabilities
            .device_addresses
            .import()
            .ok()
            .map(|import| crate::guest_memory::GuestImportApi::new(import, &instance.raw, &raw));
        // SAFETY: The physical device belongs to this live instance.
        let memory = unsafe { instance.raw.get_physical_device_memory_properties(physical) };
        let c = &selection.capabilities;
        let sample_location_properties = c
            .sample_locations
            .map(|counts| sample_location_properties(instance, physical, counts));
        let sample_location_api = c
            .sample_locations
            .map(|_| ash::ext::sample_locations::Device::new(&instance.raw, &raw));
        let max_custom_border_color_samplers = if c.custom_border_color {
            probe.properties.max_custom_border_color_samplers
        } else {
            0
        };
        let mut device = Arc::new(Self {
            memory_blocks: AtomicU64::new(0),
            physical_memory_bytes: AtomicU64::new(0),
            local_memory_bytes: AtomicU64::new(0),
            imported_local_bytes: AtomicU64::new(0),
            instance: instance.clone(),
            raw,
            physical,
            memory,
            reserved_vram_bytes: crate::allocation_policy::read_reserved_vram_bytes(probe.drm_node),
            pci_address: probe.pci_address,
            mapped_memory: (probe.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU)
                .then(|| crate::mapped_memory::MappedMemoryLimit::read(probe.drm_node))
                .flatten(),
            family: selection.family,
            present_family,
            channel_families: selection
                .compute_family
                .map(|compute| [selection.family, compute]),
            shaders,
            calibrated_timestamps,
            driver_conditional,
            buffer_marker,
            push_descriptor,
            descriptor_buffer,
            push_descriptor_reserved_bindings: OnceLock::new(),
            feedback,
            shading_rate,
            feedback_loop,
            mesh_shader,
            release_swapchain_images,
            guest_import,
            imported_sparse_buffers: None,
            native_sparse_buffers: None,
            capture_usage: vk::BufferUsageFlags::empty(),
            address_segments: None,
            id: probe.id(),
            limits: probe.limits,
            texel_buffer_alignment: probe.properties.texel_buffer_alignment,
            max_custom_border_color_samplers,
            custom_border_color_samplers: AtomicU32::new(0),
            ownership_bits: Arc::default(),
            descriptor_allocators: Default::default(),
            capabilities: selection.capabilities,
            hardware: selection.hardware,
            formats: probe.formats,
            enabled: selection.enabled,
            cooperative_matrices: selection.cooperative_matrices,
            sample_location_properties,
            sample_location_api,
        });
        let imported_sparse_buffers =
            crate::guest_memory::sparse_buffers::ImportedSparseBuffers::probe(&device, queue)?;
        let native_sparse_buffers = NativeSparseBuffers::probe(&device);
        let address_segments = crate::guest_memory::segments::AddressSegmentSupport::probe(
            &device,
            queue,
            native_sparse_buffers.as_ref(),
        )?;
        let capture_usage = crate::guest_memory::capture_usage(
            &device,
            imported_sparse_buffers.as_ref(),
            native_sparse_buffers.as_ref(),
            address_segments.as_ref(),
        );
        let depth_clip_control = crate::depth_clip_range::applies_dynamic_range(&device, queue)?;
        let owner = Arc::get_mut(&mut device)
            .expect("the device is unpublished and the probe has released its resources");
        owner.capabilities.depth_clip_control = depth_clip_control;
        owner.imported_sparse_buffers = imported_sparse_buffers;
        owner.native_sparse_buffers = native_sparse_buffers;
        owner.address_segments = address_segments;
        owner.capture_usage = capture_usage;
        let queue = Queue::for_new_device(&device, queue, present_raw)?;
        Ok((device, queue))
    }
    /// Binds the graphics shaders `bound` and leaves every other graphics
    /// stage the device enables unbound, as a draw with shader objects
    /// requires.
    ///
    /// # Safety
    /// `command` must be this device's command buffer in the recording state,
    /// and each shader of `bound` this device's shader of its stage.
    pub(crate) unsafe fn bind_graphics_shaders(
        &self,
        command: vk::CommandBuffer,
        bound: &[(vk::ShaderStageFlags, vk::ShaderEXT)],
    ) {
        let core = self.features();
        let mesh = self.mesh_shader.is_some();
        let optional = [
            (vk::ShaderStageFlags::GEOMETRY, core.geometry_shader != 0),
            (
                vk::ShaderStageFlags::TESSELLATION_CONTROL,
                core.tessellation_shader != 0,
            ),
            (
                vk::ShaderStageFlags::TESSELLATION_EVALUATION,
                core.tessellation_shader != 0,
            ),
            (vk::ShaderStageFlags::TASK_EXT, mesh),
            (vk::ShaderStageFlags::MESH_EXT, mesh),
        ];
        let mut stages = [vk::ShaderStageFlags::empty(); 7];
        let mut shaders = [vk::ShaderEXT::null(); 7];
        let enabled = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT]
            .into_iter()
            .chain(
                optional
                    .into_iter()
                    .filter(|&(_, on)| on)
                    .map(|(stage, _)| stage),
            );
        let mut count = 0;
        for stage in enabled {
            stages[count] = stage;
            shaders[count] = bound
                .iter()
                .find(|(candidate, _)| *candidate == stage)
                .map_or(vk::ShaderEXT::null(), |&(_, shader)| shader);
            count += 1;
        }
        // SAFETY: the caller's contract.
        unsafe {
            self.shaders
                .cmd_bind_shaders(command, &stages[..count], &shaders[..count]);
        }
    }
    /// Unbinds the compute shader object after a dispatch.
    ///
    /// RADV on GFX12 (RX 9000 series; Mesa 26.2.6, and Mesa main in November
    /// 2026) queues a compute shader's registers in a fixed 256-entry buffer
    /// that only a draw or dispatch empties. Each buffer copy that RADV records
    /// with CP DMA restores the bound compute shader afterwards and queues
    /// eight more entries. The 33rd such copy after a dispatch overflows the
    /// buffer into the command stream that follows it, and the next command
    /// recorded into that stream faults. With no compute shader bound, the
    /// restore queues nothing, so every dispatch unbinds its shader.
    ///
    /// # Safety
    /// `command` must be this device's command buffer in the recording state.
    pub(crate) unsafe fn unbind_compute_shader(&self, command: vk::CommandBuffer) {
        // SAFETY: The caller's contract.
        unsafe {
            self.shaders.cmd_bind_shaders(
                command,
                &[vk::ShaderStageFlags::COMPUTE],
                &[vk::ShaderEXT::null()],
            );
        }
    }
    /// Defaults for optional dynamic state required by enabled device features.
    ///
    /// # Safety
    /// `command` must be this device's command buffer in the recording state.
    pub(crate) unsafe fn set_optional_draw_state(
        &self,
        command: vk::CommandBuffer,
        depth_clamp: bool,
        provoking: vk::ProvokingVertexModeEXT,
    ) {
        let c = &self.capabilities;
        let api = &self.shaders;
        // SAFETY: The caller's contract: `command` is recording on this device. Each command is
        // guarded by the feature or extension it needs. ash 0.38 has no wrapper for the feedback
        // loop command, so it calls the loaded function pointer.
        unsafe {
            if self.enabled_features().provoking_vertex_last {
                api.cmd_set_provoking_vertex_mode(command, provoking);
            }
            self.set_fragment_rate(command, FragmentRate::Attachment);
            if c.depth_clip_enable {
                api.cmd_set_depth_clip_enable(command, !depth_clamp);
            }
            // The enabled feature requires the range on every draw, also on a device whose
            // draws ignore it and that therefore reports no depth clip control.
            if self.enabled.depth_clip_control {
                api.cmd_set_depth_clip_negative_one_to_one(command, false);
            }
            if c.sample_locations.is_some() {
                api.cmd_set_sample_locations_enable(command, false);
            }
            if c.bresenham_lines {
                api.cmd_set_line_rasterization_mode(
                    command,
                    vk::LineRasterizationModeEXT::BRESENHAM,
                );
                api.cmd_set_line_stipple_enable(command, false);
            }
            if let Some(feedback) = &self.feedback_loop {
                (feedback.fp().cmd_set_attachment_feedback_loop_enable_ext)(
                    command,
                    vk::ImageAspectFlags::NONE,
                );
            }
        }
    }
    /// The state of an internal triangle-list draw: the defaults of
    /// [`Self::set_optional_draw_state`] without depth clamp and with the first
    /// vertex provoking, one sample with every sample enabled, and no culling,
    /// primitive restart, depth bias, depth or stencil test, alpha to coverage
    /// or logic op. Vertex input, blending, viewports and scissors are the
    /// caller's.
    ///
    /// # Safety
    /// `command` must be this device's command buffer in the recording state.
    pub(crate) unsafe fn set_internal_draw_state(&self, command: vk::CommandBuffer) {
        let api = &self.shaders;
        // SAFETY: The caller's contract: `command` is recording on this device.
        unsafe {
            self.set_optional_draw_state(command, false, vk::ProvokingVertexModeEXT::FIRST_VERTEX);
            api.cmd_set_cull_mode(command, vk::CullModeFlags::NONE);
            api.cmd_set_front_face(command, vk::FrontFace::COUNTER_CLOCKWISE);
            api.cmd_set_primitive_topology(command, vk::PrimitiveTopology::TRIANGLE_LIST);
            api.cmd_set_primitive_restart_enable(command, false);
            api.cmd_set_rasterizer_discard_enable(command, false);
            api.cmd_set_depth_bias_enable(command, false);
            api.cmd_set_depth_clamp_enable(command, false);
            api.cmd_set_polygon_mode(command, vk::PolygonMode::FILL);
            self.raw.cmd_set_line_width(command, 1.0);
            api.cmd_set_rasterization_samples(command, vk::SampleCountFlags::TYPE_1);
            api.cmd_set_sample_mask(command, vk::SampleCountFlags::TYPE_1, &[u32::MAX]);
            api.cmd_set_alpha_to_coverage_enable(command, false);
            api.cmd_set_alpha_to_one_enable(command, false);
            api.cmd_set_depth_test_enable(command, false);
            api.cmd_set_depth_write_enable(command, false);
            api.cmd_set_depth_compare_op(command, vk::CompareOp::ALWAYS);
            api.cmd_set_depth_bounds_test_enable(command, false);
            api.cmd_set_stencil_test_enable(command, false);
            api.cmd_set_logic_op_enable(command, false);
        }
    }
    /// Sets the fragment size of the following draws.
    ///
    /// # Safety
    /// `command` must be this device's command buffer in the recording state. A size other than
    /// one pixel requires `pipeline_fragment_shading_rate`.
    pub(crate) unsafe fn set_fragment_rate(&self, command: vk::CommandBuffer, rate: FragmentRate) {
        let Some(api) = &self.shading_rate else {
            return;
        };
        let (size, attachment) = match rate {
            FragmentRate::Attachment => (
                vk::Extent2D {
                    width: 1,
                    height: 1,
                },
                vk::FragmentShadingRateCombinerOpKHR::REPLACE,
            ),
            FragmentRate::Size(size) => (size, vk::FragmentShadingRateCombinerOpKHR::KEEP),
        };
        // SAFETY: The caller's contract; the extension is enabled with attachment rates, which
        // `REPLACE` needs. The pointers name locals that outlive the call. ash 0.38 has no
        // wrapper for `vkCmdSetFragmentShadingRateKHR`.
        unsafe {
            (api.fp().cmd_set_fragment_shading_rate_khr)(
                command,
                &size,
                &[vk::FragmentShadingRateCombinerOpKHR::KEEP, attachment],
            );
        }
    }
    /// # Safety
    /// `command` must be this device's recording command buffer. Nonempty aspects
    /// require the enabled feedback features and admitted image usage/layouts.
    pub(crate) unsafe fn set_attachment_feedback_loop(
        &self,
        command: vk::CommandBuffer,
        aspects: vk::ImageAspectFlags,
    ) {
        if let Some(feedback) = &self.feedback_loop {
            unsafe {
                (feedback.fp().cmd_set_attachment_feedback_loop_enable_ext)(command, aspects);
            }
        }
    }
    pub(crate) fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.memory.memory_type_count)
            .find(|i| {
                bits & (1 << i) != 0
                    && self.memory.memory_types[*i as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or(Error::Unsupported("required Vulkan memory type"))
    }
    /// Whether the processor caches its accesses to memory of type `memory_type`.
    pub(crate) fn is_host_cached(&self, memory_type: u32) -> bool {
        self.memory.memory_types[memory_type as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_CACHED)
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        self.descriptor_allocators.get_mut().unwrap().clear();
        unsafe {
            self.raw.destroy_device(None);
        }
    }
}

struct PresentQueue {
    device: Arc<Device>,
    raw: vk::Queue,
}
impl Drop for PresentQueue {
    fn drop(&mut self) {
        // SAFETY: `device` keeps the device alive, and the owning `Queue` is the only user of
        // this queue and is being dropped, so no other call uses it concurrently.
        crate::resources::complete_before_drop(|| unsafe {
            self.device
                .raw
                .queue_wait_idle(self.raw)
                .map_err(Into::into)
        });
    }
}

/// An externally synchronized handle to the device queue.
pub struct Queue {
    pub(crate) device: Arc<Device>,
    synchronization: Arc<QueueSynchronization>,
    /// As [`QueueTarget::stopping`], for a queue made from a target.
    stopping: Option<Arc<AtomicBool>>,
    /// Dedicated present queue, when available, so `vkQueuePresentKHR` does not hold
    /// `synchronization.state` while blocking in WSI.
    present_queue: Option<PresentQueue>,
    submitter: Option<crate::async_submit::AsyncSubmitter>,
    /// The compute queue of the side channels. After the submitter, which
    /// drains before the timelines go.
    channel_queues: Option<crate::channel_queues::ChannelQueues>,
    /// The queues of the channels whose work the open recording holds.
    held_queues: Cell<GpuQueues>,
    commands: std::cell::OnceCell<Arc<crate::resources::CommandPool>>,
    pub(crate) fences: Arc<crate::resources::FencePool>,
    pub(crate) queries: Arc<crate::graphics::counter::QueryAllocator>,
    /// After the command pools, which complete their commands before the descriptor sets drop.
    pub(crate) recording: crate::graphics::RecordingState,
    // Submissions hold their query buffers boxed; recycling the boxes avoids an
    // allocation per submission.
    #[expect(
        clippy::vec_box,
        reason = "submissions own boxed query buffers and return the same boxes to this recycling pool"
    )]
    pub(crate) query_storage: Vec<Box<crate::graphics::counter::QueryBuffers>>,
    _serialized: PhantomData<Cell<()>>,
}
impl Queue {
    fn for_new_device(
        device: &Arc<Device>,
        queue: vk::Queue,
        present_raw: Option<vk::Queue>,
    ) -> Result<Self> {
        // SAFETY: This fresh device has no queue or render access published.
        // This is its sole canonical main queue; background projections cannot
        // construct shader access.
        let recording = unsafe { crate::graphics::RecordingState::for_new_device() };
        Ok(Self {
            device: device.clone(),
            synchronization: Arc::new(QueueSynchronization::new(device.clone(), queue)?),
            present_queue: present_raw.map(|raw| PresentQueue {
                device: device.clone(),
                raw,
            }),
            channel_queues: device
                .channel_families
                .map(|[_, family]| crate::channel_queues::ChannelQueues::new(device, family))
                .transpose()?,
            held_queues: Cell::default(),
            submitter: None,
            commands: std::cell::OnceCell::new(),
            fences: Arc::new(crate::resources::FencePool::new(device.clone())),
            queries: Arc::new(crate::graphics::counter::QueryAllocator::new(
                device.clone(),
            )),
            _serialized: PhantomData,
            stopping: None,
            recording,
            query_storage: Vec::new(),
        })
    }

    pub(crate) fn enable_async_submitter(
        &mut self,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<()> {
        if !self.device.capabilities().quirks.qualcomm_proprietary && self.submitter.is_none() {
            let compute = self
                .channel_queues
                .as_ref()
                .map(|queues| (self.queue_target(GpuQueue::Compute), queues.order.clone()));
            self.submitter =
                crate::async_submit::AsyncSubmitter::new(self.target(), compute, wake)?;
        }
        Ok(())
    }
    /// Whether the completion of each submission wakes the render thread
    /// (`enable_async_submitter`'s `wake`).
    pub(crate) fn wakes_at_completion(&self) -> bool {
        self.submitter.is_some()
    }
    pub(crate) fn drain_submissions(&self) {
        if let Some(submitter) = &self.submitter {
            submitter.drain();
        }
    }
    /// Waits for every submission of the queue's command pools and frees what their commands
    /// retain.
    pub(crate) fn finish_submitted(&self) -> Result<()> {
        self.drain_submissions();
        let compute = self
            .channel_queues
            .as_ref()
            .and_then(|queues| queues.compute_pool.get());
        for pool in self.commands.get().into_iter().chain(compute) {
            pool.finish_submitted()?;
        }
        Ok(())
    }
    /// Submits `command` on the active queue. With a compute queue it
    /// signals the queue's next timeline value and waits on the other
    /// queue's timeline for `other_queue_value`, or the value a queue wait
    /// requested, whichever is higher.
    pub(crate) fn submit_buffer(
        &self,
        command: vk::CommandBuffer,
        fence: Arc<crate::resources::Fence>,
        other_queue_value: u64,
    ) -> Result<()> {
        let mut submission = crate::async_submit::Submission {
            queue: GpuQueue::Graphics,
            command,
            waits: [self.binding_wait(), None],
            signal: None,
        };
        if let Some(queues) = &self.channel_queues {
            submission.queue = queues.active();
            let (wait, signal) = queues.next_submission(submission.queue, other_queue_value);
            submission.waits[1] = wait;
            submission.signal = Some(signal);
            fence.set_timeline(submission.queue, signal.value);
        }
        if let Some(submitter) = &self.submitter {
            if submitter.enabled() {
                submitter.enqueue(submission, fence);
                return Ok(());
            }
            submitter.drain();
        }
        let queue = submission.queue;
        // The drained submissions reached the driver or failed; a wait the
        // other queue can no longer signal fails here.
        let ordered = match (&self.channel_queues, submission.waits[1]) {
            (Some(queues), Some(wait)) => queues.order.wait_submitted(queue.other(), wait.value),
            _ => Ok(()),
        };
        let result = ordered.and_then(|()| {
            self.queue_target(queue).submit(
                command,
                fence.handle,
                &submission.waits,
                submission.signal,
            )
        });
        if let (Some(queues), Some(signal)) = (&self.channel_queues, submission.signal) {
            match result {
                Ok(()) => queues.order.submitted(queue, signal.value),
                Err(error) => queues.order.failed(queue, error),
            }
        }
        result?;
        if let Some(submitter) = &self.submitter {
            submitter.watch(queue, fence);
        }
        Ok(())
    }
    /// The compute queue of the side channels, when the renderer has one.
    pub(crate) fn channel_queues(&self) -> Option<&crate::channel_queues::ChannelQueues> {
        self.channel_queues.as_ref()
    }
    /// The queue new recordings are rented from and submitted to.
    pub(crate) fn active_queue(&self) -> GpuQueue {
        self.channel_queues
            .as_ref()
            .map_or(GpuQueue::Graphics, |queues| queues.active())
    }
    /// The open recording holds work of a channel of `queue`.
    pub(crate) fn hold_queue(&self, queue: GpuQueue) {
        self.held_queues
            .set(self.held_queues.get() | GpuQueues::from(queue));
    }
    /// The queues of the channels whose work the open recording holds, so far
    /// and at its submission: at least the active queue's. With one queue,
    /// every recording holds the work of every channel.
    pub(crate) fn held_queues(&self) -> GpuQueues {
        match &self.channel_queues {
            Some(queues) => self.held_queues.get() | GpuQueues::from(queues.active()),
            None => GpuQueues::ALL,
        }
    }
    /// [`held_queues`](Self::held_queues) of the recording being
    /// submitted; the next recording begins holding none.
    pub(crate) fn take_held_queues(&self) -> GpuQueues {
        let held = self.held_queues();
        self.held_queues.set(GpuQueues::NONE);
        held
    }
    /// The submission target of `queue`; the graphics queue's without a
    /// compute queue.
    fn queue_target(&self, queue: GpuQueue) -> QueueTarget {
        match (&self.channel_queues, queue) {
            (Some(queues), GpuQueue::Compute) => QueueTarget {
                device: self.device.clone(),
                synchronization: queues.compute.clone(),
                stopping: self.stopping.clone(),
            },
            _ => self.target(),
        }
    }
    /// Submits `command` in the order of this queue's sparse binds: it waits
    /// for every bind batch queued before it, and the next bind batch, which
    /// every later submission follows, waits for its commands to complete.
    /// It does not wait for earlier command submissions.
    ///
    /// # Errors
    /// Returns `Stopped` once the game the queue was made for stops, and Vulkan errors.
    pub(crate) fn submit_in_bind_order(
        &self,
        command: vk::CommandBuffer,
        fence: Arc<crate::resources::Fence>,
    ) -> Result<()> {
        let _binding = self.synchronization.bind_updates.lock().unwrap();
        let semaphore = self.synchronization.timeline()?;
        let previous = self.synchronization.bound.load(Ordering::Acquire);
        let wait = TimelineWait {
            semaphore,
            value: previous,
        };
        let signal = TimelineWait {
            semaphore,
            value: previous + 1,
        };
        // The signal must follow the queued asynchronous submissions, which
        // wait for earlier values and which the lock drains.
        let queue = self.lock();
        queue.refuse_after_stop(self.stopping.as_deref())?;
        self.target().submit_locked(
            &queue,
            &[command],
            fence.handle,
            &[Some(wait), None],
            Some(signal),
        )?;
        drop(queue);
        self.synchronization
            .bound
            .store(signal.value, Ordering::Release);
        if let Some(submitter) = &self.submitter {
            submitter.watch(GpuQueue::Graphics, fence);
        }
        Ok(())
    }
    /// Queues sparse binds after every earlier bind batch of this queue.
    /// Sparse binding is not ordered with command buffers by submission
    /// order, so each batch waits for the previous batch's value on the
    /// queue's timeline and signals the next, and every later submission
    /// through [`submit_buffer`](Self::submit_buffer) waits for the last one.
    /// A bind therefore takes effect before any command submitted after it,
    /// and binds of one range take effect in the order they were queued.
    pub(crate) fn bind_sparse(
        &self,
        buffers: &[vk::SparseBufferMemoryBindInfo<'_>],
        opaque_images: &[vk::SparseImageOpaqueMemoryBindInfo<'_>],
        images: &[vk::SparseImageMemoryBindInfo<'_>],
        fence: vk::Fence,
    ) -> Result<()> {
        self.bind_sparse_after(buffers, opaque_images, images, fence, None)
    }
    /// Binds after an optional submitted command-buffer timeline point.
    ///
    /// # Errors
    /// Returns `Stopped` once the game the queue was made for stops, and Vulkan errors.
    pub(crate) fn bind_sparse_after(
        &self,
        buffers: &[vk::SparseBufferMemoryBindInfo<'_>],
        opaque_images: &[vk::SparseImageOpaqueMemoryBindInfo<'_>],
        images: &[vk::SparseImageMemoryBindInfo<'_>],
        fence: vk::Fence,
        after: Option<TimelineWait>,
    ) -> Result<()> {
        let _binding = self.synchronization.bind_updates.lock().unwrap();
        let timeline = [self.synchronization.timeline()?];
        let wait_semaphores = [
            timeline[0],
            after.map_or(vk::Semaphore::null(), |point| point.semaphore),
        ];
        let previous = [
            self.synchronization.bound.load(Ordering::Acquire),
            after.map_or(0, |point| point.value),
        ];
        let count = 1 + usize::from(after.is_some());
        let next = [previous[0] + 1];
        let mut values = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&previous[..count])
            .signal_semaphore_values(&next);
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(&wait_semaphores[..count])
            .buffer_binds(buffers)
            .image_opaque_binds(opaque_images)
            .image_binds(images)
            .signal_semaphores(&timeline)
            .push_next(&mut values);
        let queue = self.lock();
        queue.refuse_after_stop(self.stopping.as_deref())?;
        // SAFETY: The callers' bind infos name live resources and memory of
        // this device, which they retain until the fence or a later
        // submission that waits for `next` completes.
        unsafe {
            self.device.raw.queue_bind_sparse(*queue, &[info], fence)?;
        }
        drop(queue);
        self.synchronization.bound.store(next[0], Ordering::Release);
        Ok(())
    }
    /// The timeline value a submission waits for to follow every sparse bind
    /// queued before it.
    pub(crate) fn binding_wait(&self) -> Option<TimelineWait> {
        self.synchronization.binding_wait()
    }
    /// Queues binds of address segments after every earlier segment bind and the optional
    /// submitted command-buffer timeline point `after`, on a timeline of their own: they wait
    /// for no other bind, and the host driver's later submissions wait for them through
    /// [`QueueTarget::segment_binding_wait`]. A thread that waits for the queue has it next, so
    /// a caller with many binds that splits them into calls keeps no other thread waiting for
    /// longer than one.
    ///
    /// # Errors
    /// Returns `Stopped` once the game the queue was made for stops, and Vulkan errors.
    pub(crate) fn bind_segments(
        &self,
        buffers: &[vk::SparseBufferMemoryBindInfo<'_>],
        after: Option<TimelineWait>,
    ) -> Result<()> {
        let timeline = self.synchronization.segment_timeline()?;
        let bound = self.synchronization.segments_bound.load(Ordering::Acquire);
        let previous = (bound != 0).then_some(TimelineWait {
            semaphore: timeline,
            value: bound,
        });
        let mut wait_semaphores = [vk::Semaphore::null(); 2];
        let mut wait_values = [0; 2];
        let mut count = 0;
        for wait in [previous, after].into_iter().flatten() {
            wait_semaphores[count] = wait.semaphore;
            wait_values[count] = wait.value;
            count += 1;
        }
        let timeline = [timeline];
        let next = [bound + 1];
        let mut values = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values[..count])
            .signal_semaphore_values(&next);
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(&wait_semaphores[..count])
            .buffer_binds(buffers)
            .signal_semaphores(&timeline)
            .push_next(&mut values);
        let queue = self.lock();
        queue.refuse_after_stop(self.stopping.as_deref())?;
        // SAFETY: The segments and the memory the binds name belong to this device, and their
        // owners keep them until a submission that waits for `next` completes.
        let submitted = unsafe {
            self.device
                .raw
                .queue_bind_sparse(*queue, &[info], vk::Fence::null())
        };
        queue.hand_over();
        submitted?;
        self.synchronization
            .segments_bound
            .store(next[0], Ordering::Release);
        Ok(())
    }
    pub(crate) fn target(&self) -> QueueTarget {
        QueueTarget {
            device: self.device.clone(),
            synchronization: self.synchronization.clone(),
            stopping: self.stopping.clone(),
        }
    }
    pub(crate) fn command_pool(&self) -> Result<Arc<crate::resources::CommandPool>> {
        let (slot, queue, family) = match &self.channel_queues {
            Some(queues) if queues.active() == GpuQueue::Compute => (
                &queues.compute_pool,
                Some(GpuQueue::Compute),
                self.device
                    .channel_families
                    .expect("a compute queue has a compute family")[1],
            ),
            Some(_) => (&self.commands, Some(GpuQueue::Graphics), self.device.family),
            None => (&self.commands, None, self.device.family),
        };
        if let Some(commands) = slot.get() {
            return Ok(commands.clone());
        }
        let commands = Arc::new(crate::resources::CommandPool::for_queue(
            self.device.clone(),
            16,
            queue,
            family,
        )?);
        // Queue is not Sync: its sole owner constructs the pool, with no
        // callback into this queue during native pool creation.
        assert!(slot.set(commands.clone()).is_ok());
        Ok(commands)
    }
    pub(crate) fn lock(&self) -> QueueGuard<'_> {
        self.drain_submissions();
        QueueGuard(self.synchronization.state.lock())
    }
    /// Waits until the GPU has completed everything submitted to the queue.
    pub(crate) fn wait_idle(&self) -> Result<()> {
        // SAFETY: The guard holds the queue for the call.
        unsafe { self.device.raw.queue_wait_idle(*self.lock()) }.map_err(Into::into)
    }
    /// Calls `present` with the queue that presents use, externally
    /// synchronized for the call: the dedicated present queue, which only
    /// presents use and `&mut self` owns, or else the main queue under its
    /// lock.
    pub(crate) fn with_present_queue<R>(&mut self, present: impl FnOnce(vk::Queue) -> R) -> R {
        match &self.present_queue {
            Some(queue) => present(queue.raw),
            None => present(*self.lock()),
        }
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }
}
#[derive(Clone)]
pub(crate) struct QueueTarget {
    device: Arc<Device>,
    synchronization: Arc<QueueSynchronization>,
    /// Set when the game whose host driver submits here stops: the queue then takes no more of
    /// its work. Read under the queue's lock, so that [`Queue::wait_idle`] after the stop
    /// waits for everything the driver submits.
    stopping: Option<Arc<AtomicBool>>,
}
impl QueueTarget {
    /// This target for the host driver of a game that sets `stopping` when it stops.
    pub(crate) fn until_stopping(self, stopping: Arc<AtomicBool>) -> Self {
        Self {
            stopping: Some(stopping),
            ..self
        }
    }
    pub(crate) fn submit(
        &self,
        command: vk::CommandBuffer,
        fence: vk::Fence,
        waits: &[Option<TimelineWait>; 2],
        signal: Option<TimelineWait>,
    ) -> std::result::Result<(), vk::Result> {
        let queue = QueueGuard(self.synchronization.state.lock());
        self.submit_locked(&queue, &[command], fence, waits, signal)
    }
    /// Submits `buffers` in order as one batch, after `waits` and before `signal`.
    ///
    /// # Errors
    /// Returns `Stopped` once the target's game stops, and Vulkan errors.
    pub(crate) fn submit_commands(
        &self,
        buffers: &[vk::CommandBuffer],
        waits: &[Option<TimelineWait>; 2],
        signal: Option<TimelineWait>,
    ) -> Result<()> {
        let queue = QueueGuard(self.synchronization.state.lock());
        queue.refuse_after_stop(self.stopping.as_deref())?;
        self.submit_locked(&queue, buffers, vk::Fence::null(), waits, signal)
            .map_err(Into::into)
    }
    fn submit_locked(
        &self,
        queue: &QueueGuard<'_>,
        buffers: &[vk::CommandBuffer],
        fence: vk::Fence,
        waits: &[Option<TimelineWait>; 2],
        signal: Option<TimelineWait>,
    ) -> std::result::Result<(), vk::Result> {
        let mut wait_semaphores = [vk::Semaphore::null(); 2];
        let mut wait_values = [0; 2];
        let mut count = 0;
        for wait in waits.iter().flatten() {
            wait_semaphores[count] = wait.semaphore;
            wait_values[count] = wait.value;
            count += 1;
        }
        let signal_semaphores = signal.map(|signal| signal.semaphore);
        let signal_values = signal.map(|signal| signal.value);
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS; 2];
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values[..count])
            .signal_semaphore_values(signal_values.as_slice());
        let mut info = vk::SubmitInfo::default().command_buffers(buffers);
        if count != 0 {
            info = info
                .wait_semaphores(&wait_semaphores[..count])
                .wait_dst_stage_mask(&stages[..count]);
        }
        if signal.is_some() {
            info = info.signal_semaphores(signal_semaphores.as_slice());
        }
        if count != 0 || signal.is_some() {
            info = info.push_next(&mut timeline);
        }
        // SAFETY: The item retains its fence; the recording owner retains the
        // command pool and captures until that fence completes. The timeline
        // belongs to this queue's synchronization, which outlives the
        // submission.
        unsafe { self.device.raw.queue_submit(**queue, &[info], fence) }
    }
    /// The timeline value a submission waits for to follow every sparse bind queued before it,
    /// as [`Queue::binding_wait`].
    pub(crate) fn binding_wait(&self) -> Option<TimelineWait> {
        self.synchronization.binding_wait()
    }
    /// The timeline value a submission waits for to follow every address segment bind queued
    /// before it ([`Queue::bind_segments`]).
    pub(crate) fn segment_binding_wait(&self) -> Option<TimelineWait> {
        let value = self.synchronization.segments_bound.load(Ordering::Acquire);
        let semaphore = *self.synchronization.segment_timeline.get()?;
        (value != 0).then_some(TimelineWait { semaphore, value })
    }
    /// A queue for a background thread's own recordings, on the render
    /// queue's graphics queue. Submission order and the transfers' barriers
    /// order them after every earlier submission to that queue and before
    /// every later one, and they follow its sparse binds. A second native
    /// queue could follow the graphics queue's work only through a timeline,
    /// which its submissions signal only beside a compute queue. With a
    /// compute queue, background work and that queue's conflicting
    /// submissions wait for each other on the CPU
    /// (`graphics::image_queue_uses`, `graphics::buffer_uses`).
    pub(crate) fn background(&self) -> Result<Queue> {
        Ok(Queue {
            device: self.device.clone(),
            synchronization: self.synchronization.clone(),
            present_queue: None,
            channel_queues: None,
            held_queues: Cell::default(),
            submitter: None,
            commands: std::cell::OnceCell::from(Arc::new(crate::resources::CommandPool::new(
                self.device.clone(),
                2,
            )?)),
            fences: Arc::new(crate::resources::FencePool::new(self.device.clone())),
            queries: Arc::new(crate::graphics::counter::QueryAllocator::new(
                self.device.clone(),
            )),
            _serialized: PhantomData,
            stopping: self.stopping.clone(),
            recording: crate::graphics::RecordingState::background(),
            query_storage: Vec::new(),
        })
    }
}
pub(crate) struct QueueGuard<'a>(parking_lot::MutexGuard<'a, QueueState>);
impl QueueGuard<'_> {
    /// Fails with `Stopped` when `stopping` is set.
    fn refuse_after_stop(&self, stopping: Option<&AtomicBool>) -> Result<()> {
        if stopping.is_some_and(|stopping| stopping.load(Ordering::Acquire)) {
            return Err(crate::Error::Stopped);
        }
        Ok(())
    }
    /// Unlocks the queue for the thread that has waited for it longest, if one waits: a plain
    /// unlock lets this thread lock it again first.
    fn hand_over(self) {
        parking_lot::MutexGuard::unlock_fair(self.0);
    }
}
impl std::ops::Deref for QueueGuard<'_> {
    type Target = vk::Queue;
    fn deref(&self) -> &Self::Target {
        &self.0.raw
    }
}
struct QueueState {
    raw: vk::Queue,
}
/// A wait for a timeline semaphore value before a submission's commands.
#[derive(Clone, Copy)]
pub(crate) struct TimelineWait {
    pub(crate) semaphore: vk::Semaphore,
    pub(crate) value: u64,
}
pub(crate) struct QueueSynchronization {
    device: Arc<Device>,
    state: parking_lot::Mutex<QueueState>,
    /// The sparse bind timeline of [`Queue::bind_sparse`], created by the
    /// first bind.
    timeline: OnceLock<vk::Semaphore>,
    /// Serializes timeline allocation and advancement by the render queue and the host driver.
    bind_updates: Mutex<()>,
    /// The value the last sparse bind batch signals on `timeline`; zero
    /// before the first. Background queues read the value when preparing submissions.
    bound: AtomicU64,
    /// The timeline of [`Queue::bind_segments`], created by the first segment bind. Only the
    /// host driver's submit thread binds segments and submits after them.
    segment_timeline: OnceLock<vk::Semaphore>,
    /// The value the last segment bind signals on `segment_timeline`; zero before the first.
    segments_bound: AtomicU64,
}
impl QueueSynchronization {
    pub(crate) fn new(device: Arc<Device>, raw: vk::Queue) -> Result<Self> {
        Ok(Self {
            device,
            state: parking_lot::Mutex::new(QueueState { raw }),
            timeline: OnceLock::new(),
            bind_updates: Mutex::new(()),
            bound: AtomicU64::new(0),
            segment_timeline: OnceLock::new(),
            segments_bound: AtomicU64::new(0),
        })
    }
    /// The timeline value a submission waits for to follow every sparse bind queued before it.
    fn binding_wait(&self) -> Option<TimelineWait> {
        let value = self.bound.load(Ordering::Acquire);
        let semaphore = *self.timeline.get()?;
        (value != 0).then_some(TimelineWait { semaphore, value })
    }
    fn timeline(&self) -> Result<vk::Semaphore> {
        // The caller holds the sparse timeline update lock.
        self.timeline_of(&self.timeline)
    }
    fn segment_timeline(&self) -> Result<vk::Semaphore> {
        // Only the host driver's submit thread binds segments.
        self.timeline_of(&self.segment_timeline)
    }
    /// The timeline semaphore in `slot`, created at the first use by the slot's only creator.
    fn timeline_of(&self, slot: &OnceLock<vk::Semaphore>) -> Result<vk::Semaphore> {
        if let Some(&semaphore) = slot.get() {
            return Ok(semaphore);
        }
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        // SAFETY: The device enables timeline semaphores with sparse binding;
        // this owner destroys the semaphore after its queue is idle.
        let semaphore = unsafe {
            self.device.raw.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                None,
            )
        }?;
        assert!(slot.set(semaphore).is_ok());
        Ok(semaphore)
    }
}
impl Drop for QueueSynchronization {
    fn drop(&mut self) {
        crate::resources::complete_before_drop(|| unsafe {
            self.device
                .raw
                .queue_wait_idle(self.state.get_mut().raw)
                .map_err(Into::into)
        });
        for semaphore in [self.timeline.get(), self.segment_timeline.get()]
            .into_iter()
            .flatten()
        {
            // SAFETY: The queue is idle, so no batch waits for or signals it.
            unsafe { self.device.raw.destroy_semaphore(*semaphore, None) };
        }
    }
}

fn create_logical_device(
    instance: &Instance,
    physical: vk::PhysicalDevice,
    selection: &capabilities::Selection,
) -> Result<ash::Device> {
    let priorities = [1.0, 1.0];
    let present_family = selection.present_queue.map(|(family, _)| family);
    let main_count = if present_family == Some(selection.family) {
        2
    } else {
        1
    };
    let mut queues = vec![
        vk::DeviceQueueCreateInfo::default()
            .queue_family_index(selection.family)
            .queue_priorities(&priorities[..main_count]),
    ];
    if let Some(family) = selection.compute_family {
        let count = if present_family == Some(family) { 2 } else { 1 };
        queues.push(
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities[..count]),
        );
    }
    if let Some(family) = present_family
        && family != selection.family
        && Some(family) != selection.compute_family
    {
        queues.push(
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities[..1]),
        );
    }
    // SAFETY: The physical device belongs to this live instance. Selection admitted its
    // extensions, features and queue families.
    unsafe {
        selection
            .enabled
            .create_device(&instance.raw, physical, &queues, &selection.extensions)
    }
    .map_err(Error::from)
}

fn transform_feedback(
    instance: &Instance,
    physical: vk::PhysicalDevice,
    raw: &ash::Device,
) -> (
    ash::ext::transform_feedback::Device,
    crate::graphics::feedback::FeedbackLimits,
) {
    let mut limits = vk::PhysicalDeviceTransformFeedbackPropertiesEXT::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
    // SAFETY: The physical device belongs to this live instance and supports transform feedback.
    unsafe {
        instance
            .raw
            .get_physical_device_properties2(physical, &mut properties);
    }
    (
        ash::ext::transform_feedback::Device::new(&instance.raw, raw),
        crate::graphics::feedback::FeedbackLimits {
            buffers: limits.max_transform_feedback_buffers,
            buffer_size: limits.max_transform_feedback_buffer_size,
            stream_data_size: limits.max_transform_feedback_stream_data_size,
            buffer_data_size: limits.max_transform_feedback_buffer_data_size,
            stride: limits.max_transform_feedback_buffer_data_stride,
        },
    )
}

/// `vkReleaseSwapchainImages` under the name of the form the device enables,
/// or `None` when the driver does not resolve it.
fn release_swapchain_images(
    instance: &Instance,
    raw: &ash::Device,
    form: SwapchainMaintenance,
) -> Option<vk::PFN_vkReleaseSwapchainImagesEXT> {
    // SAFETY: The device belongs to this live instance and enables the form's extension.
    let command = unsafe {
        instance
            .raw
            .get_device_proc_addr(raw.handle(), form.release_command().as_ptr())
    }?;
    // SAFETY: The command of either form has the signature of
    // `vkReleaseSwapchainImagesEXT`, which the KHR command aliases.
    Some(unsafe {
        std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkReleaseSwapchainImagesEXT>(
            command,
        )
    })
}

fn sample_location_properties(
    instance: &Instance,
    physical: vk::PhysicalDevice,
    counts: vk::SampleCountFlags,
) -> crate::graphics::SampleLocationProperties {
    let mut samples = vk::PhysicalDeviceSampleLocationsPropertiesEXT::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut samples);
    // SAFETY: The physical device belongs to this live instance and supports sample locations.
    unsafe {
        instance
            .raw
            .get_physical_device_properties2(physical, &mut properties);
    }
    crate::graphics::SampleLocationProperties {
        counts,
        grid: [
            samples.max_sample_location_grid_size.width,
            samples.max_sample_location_grid_size.height,
        ],
        variable: samples.variable_sample_locations != 0,
    }
}

/// Whether VK_EXT_calibrated_timestamps calibrates the device's own time domain, which
/// report timestamps sample. A failed query counts as no.
fn calibrates_device_domain(instance: &Instance, physical: vk::PhysicalDevice) -> bool {
    let api = ash::ext::calibrated_timestamps::Instance::new(&instance.entry, &instance.raw);
    // SAFETY: The physical device belongs to this live instance, and the device enables the
    // extension that provides the command.
    match unsafe { api.get_physical_device_calibrateable_time_domains(physical) } {
        Ok(domains) => domains.contains(&vk::TimeDomainKHR::DEVICE),
        Err(error) => {
            log::warn!(target: "Gpu", "Calibrateable time domains unavailable: {error}");
            false
        }
    }
}
