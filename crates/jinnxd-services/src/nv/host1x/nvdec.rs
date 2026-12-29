use super::memory::{DeviceMemory, ReadSpan};
use crate::nv::wire::fault;
use jinnxd_codec::{H264Decoder, H264GuestPictureInfo, Vp8Decoder, Vp8GuestPictureInfo};
use jinnxd_ipc::ServiceFault;
use jinnxd_nvdec::{
    ApplicationId, DecoderId, FrameField, NvdecSurface, SurfaceCache, SurfaceRequest,
    SurfaceWriteScratch, device_address, read_surface, write_surface_fields_with_scratch,
    write_surface_with_scratch,
};
use jinnxd_vp9::{
    decoder::{Decoder, FrameError, Reference},
    guest::{GuestPictureInfo, backward_updates_to_guest, entropy_probs_from_guest},
    video::{Vp9Mv, Vp9MvRef},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

fn native(error: impl std::fmt::Debug) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(format!("{error:?}"))))
}
static NEXT_DECODER: AtomicU64 = AtomicU64::new(1);
#[derive(Default)]
struct Context {
    revision: u64,
    h264: Option<(DecoderId, H264Decoder)>,
    vp8: Option<(DecoderId, Vp8Decoder)>,
}
#[derive(Default)]
struct ContextSlot {
    revision: AtomicU64,
    decoders: Mutex<Context>,
}
#[derive(Default)]
struct ContextMap {
    next: u64,
    live: BTreeMap<u64, Arc<ContextSlot>>,
    retired: Vec<Arc<ContextSlot>>,
}
/// Context lifecycle never waits for a decoder or a tracked memory callback.
/// Native decoder retirement happens on its owning device worker.
#[derive(Default)]
pub(super) struct Contexts {
    state: Mutex<ContextMap>,
    trim: AtomicBool,
}
impl Contexts {
    pub fn create(&self) -> u64 {
        let mut state = self.state.lock().unwrap();
        state.next += 1;
        let id = state.next;
        state.live.insert(id, Arc::default());
        id
    }
    pub fn destroy(&self, id: u64) {
        let mut state = self.state.lock().unwrap();
        if let Some(context) = state.live.remove(&id) {
            context.revision.fetch_add(1, Ordering::AcqRel);
            state.retired.push(context);
        }
        self.trim.store(true, Ordering::Release);
    }
    fn get(&self, id: u64) -> Option<Arc<ContextSlot>> {
        self.state.lock().unwrap().live.get(&id).cloned()
    }
    pub fn release_retired(&self) {
        let retired = { std::mem::take(&mut self.state.lock().unwrap().retired) };
        drop(retired);
    }
}
impl ContextSlot {
    fn decoders(&self) -> std::sync::MutexGuard<'_, Context> {
        let mut context = self.decoders.lock().unwrap();
        let revision = self.revision.load(Ordering::Acquire);
        if context.revision != revision {
            *context = Context {
                revision,
                ..Context::default()
            };
        }
        context
    }
}
pub(super) struct Nvdec {
    registers: [u32; 0x5e0 / 4],
    contexts: Arc<Contexts>,
    current: Option<Arc<ContextSlot>>,
    cache: SurfaceCache<NvdecSurface>,
    write_scratch: SurfaceWriteScratch,
    /// Decodes the VP9 streams of every context.
    vp9: Decoder,
    /// Guest bytes of a VP9 output plane the decoder asks to load.
    load_buffer: Vec<u8>,
}
impl Nvdec {
    pub fn new(contexts: Arc<Contexts>) -> Self {
        Self {
            registers: [0; 0x5e0 / 4],
            contexts,
            current: None,
            cache: SurfaceCache::new(),
            write_scratch: SurfaceWriteScratch::default(),
            vp9: Decoder::new(),
            load_buffer: Vec::new(),
        }
    }
    pub fn bind(&mut self, id: u64) {
        if let Some(context) = self.contexts.get(id) {
            self.current = Some(context);
        }
    }
    fn trim(&mut self) {
        if self.contexts.trim.swap(false, Ordering::AcqRel) {
            self.cache.trim();
        }
    }
    pub fn retire(&mut self) {
        self.trim();
        if let Some(context) = &self.current {
            drop(context.decoders());
        }
        self.contexts.release_retired();
    }
    fn reg(&self, offset: usize) -> u32 {
        self.registers[offset / 4]
    }
    fn picture<const N: usize>(
        &self,
        memory: &DeviceMemory,
        register: usize,
    ) -> Result<[u8; N], ServiceFault> {
        let mut bytes = [0; N];
        memory
            .read(device_address(self.reg(register)), &mut bytes)
            .map_err(native)?;
        Ok(bytes)
    }
    fn bitstream(&self, memory: &DeviceMemory, size: u32) -> Result<ReadSpan, ServiceFault> {
        if (size as i32) < 0 {
            return Err(fault("negative NVDEC bitstream size"));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size as usize).map_err(native)?;
        bytes.resize(size as usize, 0);
        memory
            .span(device_address(self.reg(0x408)), bytes)
            .map_err(native)
    }
    pub fn write(
        &mut self,
        offset: u32,
        value: u32,
        memory: &mut DeviceMemory,
    ) -> Result<(), ServiceFault> {
        self.trim();
        let Some(register) = self.registers.get_mut((offset / 4) as usize) else {
            return Ok(());
        };
        *register = value;
        if offset / 4 != 0x300 / 4 {
            return Ok(());
        }
        self.decode(memory)
    }
    /// Decodes using the selected application codec.
    fn decode(&mut self, memory: &mut DeviceMemory) -> Result<(), ServiceFault> {
        let register = self.reg(0x200);
        match ApplicationId::from_register(register) {
            Some(ApplicationId::H264) => self.h264(memory),
            Some(ApplicationId::Vp8) => self.vp8(memory),
            Some(ApplicationId::Vp9) => self.vp9(memory),
            application_id => {
                // Print a codec by name, or as a signed integer
                // when undefined.
                let codec = application_id
                    .map_or_else(|| (register as i32).to_string(), |id| format!("{id:?}"));
                log::error!(target: "Nvdec", "Decode: Unsupported codec \"{codec}\".");
                Ok(())
            }
        }
    }
    fn h264(&mut self, memory: &mut DeviceMemory) -> Result<(), ServiceFault> {
        let guest = H264GuestPictureInfo::from_bytes(&self.picture(memory, 0x404)?);
        let info = guest.convert();
        let data = self.bitstream(memory, guest.bitstream_size)?;
        let index = guest.output_surface_index() as usize;
        if index >= 17 {
            return Err(fault("NVDEC H264 output surface index out of range"));
        }
        let (luma, chroma) = (self.reg(0x430 + index * 4), self.reg(0x474 + index * 4));
        self.trim();
        let context = self
            .current
            .clone()
            .ok_or_else(|| fault("NVDEC H264 has no bound context"))?;
        let mut context = context.decoders();
        let (owner, decoder) = context.h264.get_or_insert_with(|| {
            (
                DecoderId(NEXT_DECODER.fetch_add(1, Ordering::Relaxed)),
                H264Decoder::new(),
            )
        });
        let (width, height) = (
            (guest.pic_width_in_mbs as i32).wrapping_mul(16),
            (guest.pic_height_in_mbs as i32).wrapping_mul(16),
        );
        let id = self
            .cache
            .get(
                memory,
                SurfaceRequest {
                    owner: *owner,
                    luma_offset: 0,
                    chroma_offset: 0,
                    width,
                    height,
                },
                || Ok(NvdecSurface::ffmpeg(width, height)),
            )
            .map_err(native)?;
        let NvdecSurface::Ffmpeg(output) = self.cache.surface_mut(id).unwrap() else {
            unreachable!()
        };
        if decoder.decode(&info, output, &data).map_err(native)? {
            if output.field() == FrameField::Progressive {
                write_surface_with_scratch(
                    memory,
                    output,
                    luma.wrapping_add(guest.luma_frame_offset),
                    chroma.wrapping_add(guest.chroma_frame_offset),
                    &mut self.write_scratch,
                )
                .map_err(native)?;
            } else {
                write_surface_fields_with_scratch(
                    memory,
                    output,
                    luma.wrapping_add(guest.luma_top_field_offset),
                    chroma.wrapping_add(guest.chroma_top_field_offset),
                    luma.wrapping_add(guest.luma_bottom_field_offset),
                    chroma.wrapping_add(guest.chroma_bottom_field_offset),
                    &mut self.write_scratch,
                )
                .map_err(native)?;
            }
            memory.check().map_err(native)?;
        }
        self.trim();
        self.cache.put(id);
        Ok(())
    }
    fn vp8(&mut self, memory: &mut DeviceMemory) -> Result<(), ServiceFault> {
        let guest = Vp8GuestPictureInfo::from_bytes(&self.picture(memory, 0x404)?);
        let data = self.bitstream(memory, guest.vld_buffer_size)?;
        let (luma, chroma) = (self.reg(0x43c), self.reg(0x480));
        self.trim();
        let context = self
            .current
            .clone()
            .ok_or_else(|| fault("NVDEC VP8 has no bound context"))?;
        let mut context = context.decoders();
        let (owner, decoder) = context.vp8.get_or_insert_with(|| {
            (
                DecoderId(NEXT_DECODER.fetch_add(1, Ordering::Relaxed)),
                Vp8Decoder::new(),
            )
        });
        let (width, height) = (guest.frame_width as i32, guest.frame_height as i32);
        let id = self
            .cache
            .get(
                memory,
                SurfaceRequest {
                    owner: *owner,
                    luma_offset: 0,
                    chroma_offset: 0,
                    width,
                    height,
                },
                || Ok(NvdecSurface::ffmpeg(width, height)),
            )
            .map_err(native)?;
        let NvdecSurface::Ffmpeg(output) = self.cache.surface_mut(id).unwrap() else {
            unreachable!()
        };
        if decoder
            .decode(&guest.convert(), output, &data)
            .map_err(native)?
        {
            write_surface_with_scratch(memory, output, luma, chroma, &mut self.write_scratch)
                .map_err(native)?;
            memory.check().map_err(native)?;
        }
        self.trim();
        self.cache.put(id);
        Ok(())
    }
    fn vp9(&mut self, memory: &mut DeviceMemory) -> Result<(), ServiceFault> {
        let guest = GuestPictureInfo::from_bytes(&self.picture(memory, 0x404)?);
        let entropy = self.picture::<0xea0>(memory, 0x5c0)?;
        let sizes = [
            guest.last_frame_size,
            guest.golden_frame_size,
            guest.alt_frame_size,
            guest.current_frame_size,
        ];
        let mut ids = Vec::new();
        self.trim();
        let offsets: [(u32, u32); 4] =
            std::array::from_fn(|i| (self.reg(0x430 + i * 4), self.reg(0x474 + i * 4)));
        let request = |i: usize| SurfaceRequest {
            owner: DecoderId(0),
            luma_offset: offsets[i].0,
            chroma_offset: offsets[i].1,
            width: sizes[i].width as i32,
            height: sizes[i].height as i32,
        };
        let create =
            |i: usize| move || NvdecSurface::vp9(sizes[i].width as i32, sizes[i].height as i32);
        for i in 0..3 {
            ids.push(
                self.cache
                    .get(memory, request(i), create(i))
                    .map_err(native)?,
            );
            memory.check().map_err(native)?;
        }
        let mut info = guest.convert();
        info.entropy = entropy_probs_from_guest(&entropy);
        let mut data = self.bitstream(memory, guest.bitstream_size)?;
        let size = guest.current_frame_size;
        let count = (size.width as usize).div_ceil(8) * (size.height as usize).div_ceil(8);
        let output_address = device_address(self.reg(0x5d4));
        let (luma, chroma, counts_address) = (
            self.reg(0x43c),
            self.reg(0x480),
            device_address(self.reg(0x5c4)),
        );
        let mut input_span = if info.use_prev_in_find_mv_refs {
            Some(
                memory
                    .span(device_address(self.reg(0x5d8)), vec![0; count * 16])
                    .map_err(native)?,
            )
        } else {
            None
        };
        let mut mvs_region =
            jinnxd_nvdec::WritableRegion::acquire(memory, output_address, count * 16)
                .map_err(native)?;
        memory.check().map_err(native)?;
        let mut vectors = parse_vectors(mvs_region.bytes());
        // These raw input spans were acquired before output tracking. Observe
        // its flushes through the retained direct owners, never current VA.
        data.refresh().map_err(native)?;
        let input = match &mut input_span {
            Some(span) => parse_vectors(span.refresh().map_err(native)?),
            None => Vec::new(),
        };
        // The decode writes every pixel of the output unless a tile is corrupt
        // or the frame predicts from its own output; the decoder reads the
        // earlier pixels through the loader in those cases. Nothing that can
        // fail runs between taking the output and the decode.
        let (output_id, output_unread) = self
            .cache
            .get_unread(request(3), create(3))
            .map_err(native)?;
        ids.push(output_id);
        let wanted = [0, 1, 2].map(|index| (ids[index] != ids[3]).then_some(ids[index]));
        let (output, references) = self
            .cache
            .output_and_reference_options(ids[3], wanted)
            .unwrap();
        let references = references.map(|reference| match reference {
            Some(NvdecSurface::Vp9(surface)) => Reference::Surface(surface),
            None => Reference::Current,
            _ => unreachable!(),
        });
        let NvdecSurface::Vp9(output) = output else {
            unreachable!()
        };
        let load_buffer = &mut self.load_buffer;
        let mut load = |surface: &mut jinnxd_vp9::surface::Surface| {
            read_surface(&*memory, surface, luma, chroma, load_buffer).map_err(native)?;
            memory.check().map_err(native)
        };
        let decoded = self.vp9.decode_with_references(
            &mut info,
            output,
            references,
            &data,
            &input,
            &mut vectors,
            output_unread.then_some(&mut load as _),
        );
        let decoded = match decoded {
            Ok(decoded) => Ok(decoded),
            Err(FrameError::Decode(error)) => Err(native(error)),
            // The output holds neither the guest's pixels nor a decode, so no
            // later request may find it.
            Err(FrameError::Load(fault)) => {
                self.cache.discard(output_id);
                return Err(fault);
            }
        };
        write_vectors(mvs_region.bytes_mut(), &vectors);
        mvs_region.publish(memory);
        memory.check().map_err(native)?;
        let result = (|| {
            if decoded? {
                write_surface_with_scratch(memory, output, luma, chroma, &mut self.write_scratch)
                    .map_err(native)?;
                memory.check().map_err(native)?;
            }
            let counts = backward_updates_to_guest(&info.backward_update_counts);
            let mut counts_region =
                jinnxd_nvdec::WritableRegion::acquire(memory, counts_address, counts.len())
                    .map_err(native)?;
            memory.check().map_err(native)?;
            counts_region.bytes_mut().copy_from_slice(&counts);
            counts_region.publish(memory);
            drop(counts_region);
            memory.check().map_err(native)?;
            Ok(())
        })();
        if result.is_ok() {
            self.trim();
            for id in ids {
                self.cache.put(id);
            }
        }
        // Noncontiguous WritableRegion is retired after counts/surface writes,
        // also on exceptions; earlier writes remain visible.
        drop(mvs_region);
        memory.check().map_err(native)?;
        result
    }
}
fn parse_vectors(bytes: &[u8]) -> Vec<Vp9MvRef> {
    bytes
        .chunks_exact(16)
        .map(|b| Vp9MvRef {
            mvs: std::array::from_fn(|i| Vp9Mv {
                row: i16::from_le_bytes(b[i * 4..i * 4 + 2].try_into().unwrap()),
                col: i16::from_le_bytes(b[i * 4 + 2..i * 4 + 4].try_into().unwrap()),
            }),
            ref_frames: std::array::from_fn(|i| {
                i32::from_le_bytes(b[8 + i * 4..12 + i * 4].try_into().unwrap())
            }),
        })
        .collect()
}
fn write_vectors(bytes: &mut [u8], vectors: &[Vp9MvRef]) {
    for (b, m) in bytes.chunks_exact_mut(16).zip(vectors) {
        for i in 0..2 {
            b[i * 4..i * 4 + 2].copy_from_slice(&m.mvs[i].row.to_le_bytes());
            b[i * 4 + 2..i * 4 + 4].copy_from_slice(&m.mvs[i].col.to_le_bytes());
            b[8 + i * 4..12 + i * 4].copy_from_slice(&m.ref_frames[i].to_le_bytes());
        }
    }
}
