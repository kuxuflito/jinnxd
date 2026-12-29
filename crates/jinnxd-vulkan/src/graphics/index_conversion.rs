use super::{
    BufferRange, DescriptorBinding, DescriptorElement, Dispatch, DispatchCommand, HelperCommands,
    NativeBuffer, RenderCommand, ShaderProgram,
};
use crate::{
    Error, Result,
    compute::{
        BufferAccess, BufferDeclaration, BufferKind, CompileRejected, CompileTicket,
        ComputeCompiler, ComputeLayout, HostComputeSource, Priority, ShaderStatus,
    },
};
use std::sync::Arc;
pub(super) mod cache;
mod indirect;
use cache::{Key, Slot};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum IndexPattern {
    Quads,
    TriangleFan,
    QuadStrip,
    LineLoop,
    QuadsLast,
    QuadStripLast,
    TriangleFanFirst,
}
/// A topology pattern shared by GPU conversion and CPU-generated indices.
struct PatternShape {
    /// Input vertices per primitive.
    vertices: u32,
    base: u32,
    stride: u32,
    /// Offsets of the output vertices from `primitive * stride + base`; an
    /// index below zero reads index zero.
    offsets: &'static [i32],
}
impl IndexPattern {
    pub(crate) const COUNT: usize = Self::TriangleFanFirst as usize + 1;
    pub(crate) fn provoking(self, mode: ash::vk::ProvokingVertexModeEXT) -> Self {
        use ash::vk::ProvokingVertexModeEXT as Mode;
        match (self, mode) {
            (Self::Quads | Self::QuadsLast, Mode::LAST_VERTEX) => Self::QuadsLast,
            (Self::Quads | Self::QuadsLast, _) => Self::Quads,
            (Self::QuadStrip | Self::QuadStripLast, Mode::LAST_VERTEX) => Self::QuadStripLast,
            (Self::QuadStrip | Self::QuadStripLast, _) => Self::QuadStrip,
            (Self::TriangleFan | Self::TriangleFanFirst, Mode::FIRST_VERTEX) => {
                Self::TriangleFanFirst
            }
            (Self::TriangleFan | Self::TriangleFanFirst, _) => Self::TriangleFan,
            _ => self,
        }
    }
    fn shape(self) -> PatternShape {
        let (vertices, base, stride, offsets): (u32, u32, u32, &'static [i32]) = match self {
            Self::LineLoop => (2, 0, 1, &[0, 1]),
            Self::Quads => (4, 0, 4, &[0, 1, 2, 0, 2, 3]),
            Self::QuadsLast => (4, 0, 4, &[0, 1, 3, 1, 2, 3]),
            Self::QuadStripLast => (4, 2, 2, &[-2, -1, 1, 0, -2, 1]),
            Self::TriangleFanFirst => (3, 2, 1, &[-1, 0, i32::MIN]),
            Self::TriangleFan => (3, 2, 1, &[i32::MIN, -1, 0]),
            Self::QuadStrip => (4, 2, 2, &[-2, -1, 1, -2, 1, 0]),
        };
        PatternShape {
            vertices,
            base,
            stride,
            offsets,
        }
    }
    fn primitives(self, count: u32) -> u32 {
        let shape = self.shape();
        if count < shape.vertices {
            0
        } else {
            (count - shape.base) / shape.stride
        }
    }
    fn output_vertices(self) -> u32 {
        self.shape().offsets.len() as u32
    }
    pub(crate) fn converted(self, count: u32) -> Result<u32> {
        self.primitives(count)
            .checked_mul(self.output_vertices())
            .filter(|count| *count <= i32::MAX as u32)
            .ok_or(Error::Unsupported("converted index count overflow"))
    }
    /// The index shader's 16 parameters, as their bit patterns:
    /// the pattern offsets, vertices in and out, index sizes in and out, base
    /// index, index stride, source byte offset and primitive count.
    fn parameters(self, index_size: u32, source_offset: u32, primitives: u32) -> [u32; 16] {
        let shape = self.shape();
        let mut words = [0; 16];
        for (word, offset) in words.iter_mut().zip(shape.offsets) {
            *word = *offset as u32;
        }
        words[8] = shape.vertices;
        words[9] = shape.offsets.len() as u32;
        words[10] = index_size;
        words[11] = 4;
        words[12] = shape.base;
        words[13] = shape.stride;
        words[14] = source_offset;
        words[15] = primitives;
        words
    }
    /// The input index of `vertex` of `primitive`, clamped to index zero.
    fn slot(self, primitive: u32, vertex: u32) -> u32 {
        let shape = self.shape();
        let index = i64::from(primitive) * i64::from(shape.stride)
            + i64::from(shape.base)
            + i64::from(shape.offsets[vertex as usize]);
        index.max(0) as u32
    }
    /// The uint32 indices of `primitives`, starting at primitive `first`.
    fn repeat(self, first: u32, primitives: u32) -> Result<Vec<u8>> {
        let vertices = self.output_vertices();
        let size = (primitives - first) as usize * vertices as usize * 4;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| Error::Unsupported("repeating index allocation"))?;
        for primitive in first..primitives {
            for vertex in 0..vertices {
                bytes.extend_from_slice(&self.slot(primitive, vertex).to_le_bytes());
            }
        }
        Ok(bytes)
    }
}
/// Append-only uint32 indices for non-indexed draws of unsupported topologies. A line loop's
/// closing edge depends on its vertex count, so line loops do not take them.
#[derive(Default)]
pub(crate) struct RepeatingBuffer {
    range: Option<BufferRange>,
    /// Indices the buffer holds.
    count: u32,
}
impl RepeatingBuffer {
    pub(crate) fn holds(&self, count: u32) -> bool {
        count <= self.count
    }
    /// A buffer holding at least the converted
    /// indices of `vertices`, which must be at least one primitive. A larger
    /// buffer records a copy of the earlier indices into `commands` and
    /// writes only the added primitives.
    pub(crate) fn get(
        &mut self,
        commands: &mut dyn HelperCommands,
        pattern: IndexPattern,
        staging: &super::MemoryAllocationDomain,
        vertices: u32,
    ) -> Result<BufferRange> {
        let count = pattern.converted(vertices)?;
        if let Some(range) = &self.range
            && self.holds(count)
        {
            return Ok(range.clone());
        }
        let size = u64::from(count) * 4;
        let buffer = staging.allocate(size, super::BufferMemoryClass::HostMapped)?;
        let held = u64::from(self.count) * 4;
        let added = pattern.repeat(
            self.count / pattern.output_vertices(),
            pattern.primitives(vertices),
        )?;
        // The added indices are written while no command buffer uses the
        // new buffer yet; the copy of the earlier ones writes other bytes.
        // No conversion of the new buffer exists for a write to invalidate.
        if buffer.is_host_mapped() {
            buffer.set_host_data(held, &added)?;
        } else {
            commands.record(RenderCommand::CopyBuffer {
                source: BufferRange::new(staging.upload(&added)?, 0, size - held)?,
                destination: BufferRange::new(buffer.clone(), held, size - held)?,
            })?;
        }
        if let Some(previous) = self.range.take() {
            commands.record(RenderCommand::CopyBuffer {
                source: previous,
                destination: BufferRange::new(buffer.clone(), 0, held)?,
            })?;
        }
        let range = BufferRange::new(buffer, 0, size)?;
        self.range = Some(range.clone());
        self.count = count;
        Ok(range)
    }
}
/// The index and indirect programs once admitted; `None` where the device
/// cannot run a module (see `IndexConversionTicket::prepare`).
pub(crate) struct IndexConversionTicket {
    topology: Option<CompileTicket>,
    indirect: Option<CompileTicket>,
    device: Arc<crate::Device>,
    staging: Arc<super::MemoryAllocationDomain>,
}
impl IndexConversionTicket {
    /// Prepares topology and indirect programs. Both use the standard (std430)
    /// uniform layout, and the index program accesses 8-bit storage. A device
    /// missing a required feature gets no corresponding program and skips it.
    pub(crate) fn prepare(
        compiler: &ComputeCompiler,
        staging: Arc<super::MemoryAllocationDomain>,
    ) -> std::result::Result<Self, CompileRejected> {
        let device = compiler.native_device().unwrap_or(staging.device()).clone();
        let features = device.enabled_features();
        let layout = features.uniform_buffer_standard_layout;
        let topology = if layout && features.uniform_and_storage_buffer8_bit_access {
            Some(topology_program(compiler)?)
        } else {
            None
        };
        let indirect = if layout {
            Some(indirect_program(compiler)?)
        } else {
            None
        };
        Ok(Self {
            topology,
            indirect,
            device,
            staging,
        })
    }
    pub(crate) fn wait(self) -> Result<IndexConversions> {
        if !Arc::ptr_eq(self.staging.device(), &self.device)
            || self.staging.class() != super::MemoryPoolClass::Buffer
        {
            return Err(Error::Unsupported(
                "index helper staging device or memory class",
            ));
        }
        let settle = |ticket: Option<CompileTicket>| -> Result<Option<Arc<ShaderProgram>>> {
            match ticket.as_ref().map(CompileTicket::wait_shader) {
                None => Ok(None),
                Some(ShaderStatus::Ready(shader)) => {
                    Ok(Some(ShaderProgram::from_compute_shader(shader)))
                }
                // The compiler reported the failure; the program is skipped.
                Some(ShaderStatus::Failed(_)) => Ok(None),
                _ => Err(Error::Unsupported(
                    "index conversion shader compilation cancelled",
                )),
            }
        };
        Ok(IndexConversions {
            topology: settle(self.topology)?,
            indirect: settle(self.indirect)?,
            device: self.device,
            reusable: None,
        })
    }
}
/// Programs and output storage for conversion on one recorder. A program that failed to
/// build, or that the device cannot run, emits no conversion dispatch: the draw reads the
/// output's zero indices.
pub(crate) struct IndexConversions {
    topology: Option<Arc<ShaderProgram>>,
    indirect: Option<Arc<ShaderProgram>>,
    device: Arc<crate::Device>,
    /// The driver's output slots. The rendering consumer retains its
    /// converted ranges in the source buffer's cache instead.
    reusable: Option<[Option<Arc<NativeBuffer>>; 2]>,
}

#[derive(Clone, Copy)]
enum OutputBuffer {
    Indices,
    Commands,
}
pub(crate) struct ConvertedIndices {
    pub(crate) range: Option<BufferRange>,
    pub(crate) count: u32,
}
pub(crate) struct IndirectIndexRequest {
    pub(crate) indices: BufferRange,
    pub(crate) commands: BufferRange,
    pub(crate) count: Option<BufferRange>,
    pub(crate) pattern: IndexPattern,
    pub(crate) index_width: u32,
    pub(crate) max_count: u32,
    pub(crate) stride: u32,
    pub(crate) primitive_restart: bool,
}
pub(crate) struct ConvertedIndirectIndices {
    pub(crate) indices: BufferRange,
    pub(crate) commands: BufferRange,
}
fn compile(
    compiler: &ComputeCompiler,
    bytes: &[u8],
    local: [u32; 3],
    declarations: &[(u32, u32, u64, BufferKind, BufferAccess)],
) -> std::result::Result<CompileTicket, CompileRejected> {
    let words = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let layout = ComputeLayout::new(
        declarations
            .iter()
            .map(
                |&(set, binding, min_size, kind, access)| BufferDeclaration {
                    set,
                    binding,
                    min_size,
                    kind,
                    access,
                },
            )
            .collect(),
    )
    .expect("fixed index helper layout");
    // SAFETY: Each embedded module has `spirv-opt --graphics-robust-access`
    // applied (shaders/image-helpers/README.md) and declares
    // exactly this layout. The transform clamps every storage access to the
    // bound range (`OpArrayLength`) and every fixed-size array access to its
    // declared length; the uniform blocks are bound with at least their
    // declared sizes, the minimum ranges above. The device enables the
    // features the modules need (`IndexConversionTicket::prepare`).
    let source =
        unsafe { HostComputeSource::new(words, local, layout) }.expect("fixed index helper module");
    compiler.try_compile(source, Priority::Demand)
}
fn dispatch(
    program: &Arc<ShaderProgram>,
    elements: Vec<(u32, u32, DescriptorElement)>,
    command: DispatchCommand<BufferRange>,
) -> RenderCommand {
    RenderCommand::Dispatch(Dispatch {
        program: program.clone(),
        descriptors: elements
            .into_iter()
            .map(|(set, binding, element)| DescriptorBinding {
                set,
                binding,
                elements: vec![element],
            })
            .collect::<Vec<_>>()
            .into(),
        push_constants: vec![],
        command,
    })
}
/// Index shader parameter block size: 16 signed 32-bit words.
const INDEX_PARAMETER_BYTES: u64 = 64;
/// Uniform buffer window containing the indirect draw count: 64 uint32 words.
const DRAW_COUNT_WINDOW: u64 = 256;
fn topology_program(
    compiler: &ComputeCompiler,
) -> std::result::Result<CompileTicket, CompileRejected> {
    use BufferAccess::{Read, Write};
    use BufferKind::{Storage, Uniform};
    compile(
        compiler,
        include_bytes!("../../shaders/image-helpers/convert-index-buffer.comp.spv"),
        [16, 1, 1],
        &[
            (0, 0, INDEX_PARAMETER_BYTES, Uniform, Read),
            (1, 1, 1, Storage, Read),
            (1, 2, 1, Storage, Write),
        ],
    )
}
fn indirect_program(
    compiler: &ComputeCompiler,
) -> std::result::Result<CompileTicket, CompileRejected> {
    use BufferAccess::{Read, ReadWrite, Write};
    use BufferKind::{Storage, Uniform};
    compile(
        compiler,
        include_bytes!("../../shaders/image-helpers/convert-indirect-data.comp.spv"),
        [1, 1, 1],
        &[
            (0, 0, DRAW_COUNT_WINDOW, Uniform, Read),
            (1, 1, 4, Storage, Read),
            (1, 2, 4, Storage, Write),
            (
                1,
                3,
                INDIRECT_PARAMETER_WORDS as u64 * 4,
                Storage,
                ReadWrite,
            ),
        ],
    )
}
/// Indirect parameter block: the 16 index conversion parameters, then the
/// dispatch the indirect program writes and the indirect data description.
const INDIRECT_PARAMETER_WORDS: usize = 24;
impl IndexConversions {
    /// Selects reusable outputs for a recorder whose barriers order every
    /// conversion after the preceding draw's reads. That recorder reports a
    /// conversion it cannot make instead of drawing zero indices, so both
    /// programs must exist.
    pub(crate) fn reuse_outputs(mut self) -> Result<Self> {
        if self.topology.is_none() || self.indirect.is_none() {
            return Err(Error::Unsupported("index conversion shaders unavailable"));
        }
        self.reusable = Some(Default::default());
        Ok(self)
    }

    fn output(
        &mut self,
        kind: OutputBuffer,
        source: &BufferRange,
        size: u64,
    ) -> Result<BufferRange> {
        let allocate = |bytes| {
            source
                .buffer
                .conversion_destination(bytes, super::BufferMemoryClass::DeviceLocal)
        };
        let buffer = match &mut self.reusable {
            Some(buffers) => {
                let slot = &mut buffers[kind as usize];
                if slot.as_ref().is_none_or(|buffer| buffer.size() < size) {
                    *slot = Some(allocate(
                        size.next_power_of_two()
                            .min(u64::from(self.device.limits().max_storage_buffer_range)),
                    )?);
                }
                slot.as_ref().unwrap().clone()
            }
            None => allocate(size)?,
        };
        BufferRange::new(buffer, 0, size)
    }

    fn validate(
        &self,
        device: &Arc<crate::Device>,
        source: &BufferRange,
        width: u32,
        restart: bool,
    ) -> Result<u32> {
        if !Arc::ptr_eq(device, &self.device) || !Arc::ptr_eq(source.buffer.device(), &self.device)
        {
            return Err(Error::Unsupported("index helper device mismatch"));
        }
        source.buffer.require_ready()?;
        source.buffer.range(source.offset, source.size)?;
        if !matches!(width, 1 | 2 | 4) || restart {
            return Err(Error::Unsupported(
                "index helper width or primitive restart",
            ));
        }
        let count = u32::try_from(source.size / u64::from(width))
            .map_err(|_| Error::Unsupported("index source size overflow"))?;
        // The shader's parameters are signed 32-bit integers.
        if count > i32::MAX as u32 || source.size > i32::MAX as u64 {
            return Err(Error::Unsupported("index source count or offset"));
        }
        Ok(count)
    }
    /// Binds the source at the nearest storage-buffer alignment. Shader offsets are
    /// relative to this descriptor, including for a small range in a large guest pool.
    fn storage_span(&self, range: &BufferRange) -> Result<(DescriptorElement, u32)> {
        let alignment = self.device.limits().min_storage_buffer_offset_alignment;
        let offset = range.offset & !(alignment - 1);
        let padding = range.offset - offset;
        let size = padding + range.size;
        if size > u64::from(self.device.limits().max_storage_buffer_range).min(i32::MAX as u64) {
            return Err(Error::DeviceLimit("index helper storage descriptor range"));
        }
        Ok((
            DescriptorElement::Buffer(BufferRange::new(range.buffer.clone(), offset, size)?),
            padding as u32,
        ))
    }
    fn capacity(&self, pattern: IndexPattern, count: u32) -> Result<u32> {
        let capacity = pattern.converted(count)?;
        if u64::from(capacity) * 4 > u64::from(self.device.limits().max_storage_buffer_range) {
            return Err(Error::DeviceLimit(
                "converted index storage descriptor range",
            ));
        }
        Ok(capacity)
    }
    /// A cache miss dispatches into the caller's device-local output and
    /// publishes a retained entry only after recording succeeds.
    pub(crate) fn convert(
        &mut self,
        commands: &mut dyn HelperCommands,
        source: &BufferRange,
        pattern: IndexPattern,
        width: u32,
        restart: bool,
    ) -> Result<ConvertedIndices> {
        let count = self.validate(commands.device(), source, width, restart)?;
        let capacity = self.capacity(pattern, count)?;
        if capacity == 0 {
            return Ok(ConvertedIndices {
                range: None,
                count: 0,
            });
        }
        let key = Key::Direct { pattern, width };
        // Without the render access (a recording off the render loop) the
        // conversion is made and not cached.
        let hit = commands.render_access().and_then(|access| {
            cache::find(access, &source.buffer, source.offset, source.size, &key)?.slot(access)
        });
        if let Some(slot) = hit {
            return Ok(ConvertedIndices {
                range: Some(slot.range),
                count: capacity,
            });
        }
        let primitives = pattern.primitives(count);
        let groups = primitives.div_ceil(16);
        if groups > self.device.limits().max_compute_work_group_count[0] {
            return Err(Error::DeviceLimit("index conversion dispatch"));
        }
        let size = u64::from(capacity) * 4;
        let output = self.output(OutputBuffer::Indices, source, size)?;
        let slot = Slot::new(output.clone());
        let prepared = match commands.render_access() {
            Some(access) => {
                let entry = cache::prepare(
                    access,
                    &source.buffer,
                    source.offset,
                    source.size,
                    key,
                    Some(slot.clone()),
                )?;
                let observations = cache::observers(access, source, &entry)?;
                Some((entry, observations))
            }
            None => None,
        };
        if let Some(program) = self.topology.as_ref() {
            let (input, offset) = self.storage_span(source)?;
            let parameters = commands.parameters(&pattern.parameters(width, offset, primitives))?;
            commands.record(dispatch(
                program,
                vec![
                    (0, 0, DescriptorElement::Buffer(parameters)),
                    (1, 1, input),
                    (1, 2, DescriptorElement::Buffer(output.clone())),
                ],
                DispatchCommand::Direct {
                    groups: [groups, 1, 1],
                },
            ))?;
        }
        commands.finish_helper();
        if let Some((entry, observations)) = prepared
            && let Some(access) = commands.render_access()
        {
            entry.update(access, slot);
            source.buffer.converted.rw(access).indices.publish(entry);
            for observer in observations {
                observer.publish(access);
            }
        }
        Ok(ConvertedIndices {
            range: Some(output),
            count: capacity,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Device, Instance, Queue,
        graphics::{MemoryAllocationDomain, MemoryPoolClass, QueueRecording, RenderBatch},
    };

    /// The two programs convert quads directly and through indirect
    /// data with a draw count: the source is read in place at its offset, the
    /// counted draw is rewritten and the draws past the count are zeroed.
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn quads_convert_directly_and_from_counted_indirect_data() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        // The render loop's recordings hold the access that caches conversions.
        // SAFETY: The test records only buffers of this queue's device.
        let compiler =
            ComputeCompiler::new(device.clone(), crate::compute::CompileLimits::default()).unwrap();
        let staging = Arc::new(MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            Default::default(),
        ));
        let mut helper = IndexConversionTicket::prepare(&compiler, staging.clone())
            .unwrap_or_else(|_| panic!("index helper admission"))
            .wait()
            .unwrap();
        assert!(helper.topology.is_some() && helper.indirect.is_some());
        let words = |values: &[u32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let read = |queue: &mut Queue, range: BufferRange| -> Vec<u32> {
            let size = range.size;
            let readback = staging.upload(&vec![0xaa; size as usize]).unwrap();
            let mut copy = RenderBatch::new(device.clone());
            copy.commands.push(RenderCommand::CopyBuffer {
                source: range,
                destination: BufferRange::new(readback.clone(), 0, size).unwrap(),
            });
            copy.submit(queue).unwrap().wait().unwrap();
            readback
                .inner
                .read()
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect()
        };
        // Eight 16-bit indices 10..=17 after two bytes of padding.
        let mut bytes = vec![0xee, 0xee];
        bytes.extend((10u16..18).flat_map(u16::to_le_bytes));
        let indices = BufferRange::new(staging.upload(&bytes).unwrap(), 2, 16).unwrap();
        let submit = |queue: &mut Queue, record: &mut dyn FnMut(&mut QueueRecording<'_>)| {
            let mut recording = QueueRecording::new(queue, &staging);
            record(&mut recording);
            for submission in recording.finish().unwrap() {
                submission.wait().unwrap();
            }
        };
        let mut direct = None;
        submit(&mut queue, &mut |recording| {
            direct = Some(
                helper
                    .convert(recording, &indices, IndexPattern::Quads, 2, false)
                    .unwrap(),
            );
        });
        let direct = direct.unwrap();
        assert_eq!(direct.count, 12);
        // The cached conversion serves the same source until a write to it.
        let output = |direct: &ConvertedIndices| direct.range.as_ref().unwrap().buffer.clone();
        let mut again = Vec::new();
        submit(&mut queue, &mut |recording| {
            again.push(
                helper
                    .convert(recording, &indices, IndexPattern::Quads, 2, false)
                    .unwrap(),
            );
            let access = recording.render_access().unwrap();
            indices.buffer.signal_write(access, 0, 4);
            again.push(
                helper
                    .convert(recording, &indices, IndexPattern::Quads, 2, false)
                    .unwrap(),
            );
        });
        assert!(Arc::ptr_eq(&output(&again[0]), &output(&direct)));
        assert!(!Arc::ptr_eq(&output(&again[1]), &output(&direct)));
        assert_eq!(
            read(&mut queue, direct.range.unwrap()),
            [10, 11, 12, 10, 12, 13, 14, 15, 16, 14, 16, 17]
        );
        // The two active draws start on different quad boundaries. The third
        // record is past the GPU count and must be cleared.
        let commands = BufferRange::new(
            staging
                .upload(&words(&[
                    4,
                    3,
                    4,
                    7,
                    9,
                    4,
                    1,
                    1,
                    u32::MAX,
                    5,
                    4,
                    1,
                    0,
                    0,
                    0,
                ]))
                .unwrap(),
            0,
            60,
        )
        .unwrap();
        let mut count = vec![0; 256];
        count[8] = 2;
        let count = BufferRange::new(staging.upload(&count).unwrap(), 8, 4).unwrap();
        let mut request = Some(IndirectIndexRequest {
            indices,
            commands,
            count: Some(count),
            pattern: IndexPattern::Quads,
            index_width: 2,
            max_count: 3,
            stride: 20,
            primitive_restart: false,
        });
        let mut converted = None;
        submit(&mut queue, &mut |recording| {
            converted = Some(
                helper
                    .convert_indirect(recording, request.take().unwrap())
                    .unwrap(),
            );
        });
        let converted = converted.unwrap();
        assert_eq!(
            read(&mut queue, converted.commands),
            [6, 3, 6, 7, 9, 6, 1, 0, u32::MAX, 5, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            read(&mut queue, converted.indices)[..12],
            [11, 12, 13, 11, 13, 14, 14, 15, 16, 14, 16, 17]
        );
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
    /// A larger quad draw keeps the indices of the smaller buffer, copied on
    /// the GPU, after which the added primitives follow.
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn repeating_buffer_grows_append_only() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let staging = MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            Default::default(),
        );
        let staging = Arc::new(staging);
        let mut repeating = RepeatingBuffer::default();
        let mut get = |vertices| {
            let mut recording = QueueRecording::new(&mut queue, &staging);
            let range = repeating
                .get(&mut recording, IndexPattern::Quads, &staging, vertices)
                .unwrap();
            let submissions = recording.finish().unwrap();
            let filled = !submissions.is_empty();
            for submission in submissions {
                submission.wait().unwrap();
            }
            (range, filled)
        };
        let (small, _) = get(4);
        let (large, filled) = get(12);
        assert!(filled && !Arc::ptr_eq(&small.buffer, &large.buffer));
        let (reused, filled) = get(8);
        assert!(!filled && Arc::ptr_eq(&reused.buffer, &large.buffer));
        let indices: Vec<u32> = large
            .buffer
            .inner
            .read()
            .unwrap()
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        assert_eq!(
            indices,
            [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11]
        );
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
