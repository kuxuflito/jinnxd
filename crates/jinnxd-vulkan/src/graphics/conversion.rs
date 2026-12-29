use super::render_access::{RenderAccess, RenderCell};
use super::{
    BufferRange, DescriptorBindings, Dispatch, DispatchCommand, HelperCommands, NativeBuffer,
    RenderCommand, ShaderProgram, VertexBinding,
};
use crate::{
    Error, Result,
    compute::{
        BufferAccess, BufferDeclaration, BufferKind, CompileRejected, CompileTicket,
        ComputeCompiler, ComputeLayout, HostComputeSource, Priority, ShaderStatus,
    },
};
use std::sync::Arc;

mod byte_indices;

/// Records per dispatched work group of the stride program.
const CONVERT_ELEMENTS_PER_WORKGROUP: u64 = 32 * 100;

fn buffer_dispatch(
    program: &Arc<ShaderProgram>,
    parameters: BufferRange,
    source: BufferRange,
    output: BufferRange,
    groups: u32,
) -> Dispatch {
    let bindings = [(0, 0, parameters), (1, 1, source), (1, 2, output)];
    Dispatch {
        program: program.clone(),
        descriptors: DescriptorBindings::buffers(bindings),
        push_constants: vec![],
        command: DispatchCommand::Direct {
            groups: [groups, 1, 1],
        },
    }
}

/// Stride conversion program: parameters in set 0, input and output in set 1.
fn stride_program() -> HostComputeSource {
    let words = include_bytes!("../../shaders/image-helpers/change-buffer-stride.comp.spv")
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let declaration = |set, binding, kind, access, min_size| BufferDeclaration {
        set,
        binding,
        min_size,
        kind,
        access,
    };
    let layout = ComputeLayout::new(vec![
        declaration(0, 0, BufferKind::Uniform, BufferAccess::Read, 16),
        declaration(1, 1, BufferKind::Storage, BufferAccess::Read, 1),
        declaration(1, 2, BufferKind::Storage, BufferAccess::Write, 1),
    ])
    .expect("fixed helper buffer layout");
    // SAFETY: The embedded module declares exactly this layout. It reads
    // its parameters and computes byte addresses as signed 32-bit integers;
    // `signed_domain` admits a dispatch only when both strides, the input
    // range's end and records times the target stride fit that domain. Its
    // byte accesses then stay within the bound whole buffers, because
    // `stride_dispatch` passes an input range inside its buffer and an
    // output buffer of at least records times the target stride.
    unsafe { HostComputeSource::new(words, [64, 1, 1], layout) }.expect("fixed helper module")
}

/// The 8-bit program's addresses are signed 32-bit integers: both strides,
/// the input range's end and the output records' end must be representable.
fn signed_domain(source: &BufferRange, strides: RecordStrides, records: u64) -> bool {
    let max = i32::MAX as u64;
    u64::from(strides.source_stride) <= max
        && u64::from(strides.target_stride) <= max
        && source
            .offset
            .checked_add(source.size)
            .is_some_and(|end| end <= max)
        && records
            .checked_mul(strides.target_stride.into())
            .is_some_and(|end| end <= max)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexRestart {
    Disabled,
    Enabled,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RecordStrides {
    source_stride: u32,
    target_stride: u32,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum ConversionKind {
    Records(RecordStrides),
    ByteIndices(IndexRestart),
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    offset: u64,
    size: u64,
    kind: ConversionKind,
}
pub(super) struct CacheEntry {
    key: Key,
    output: BufferRange,
    revision: u64,
    backing_revisions: Vec<(Arc<NativeBuffer>, u64)>,
}
/// A buffer's converted copies, reached only through its device's
/// [`RenderAccess`].
pub(super) type ConvertedBuffers = RenderCell<Converted>;
#[derive(Default)]
pub(super) struct Converted {
    /// Stride conversions of ranges of the buffer.
    strides: Vec<CacheEntry>,
    /// Index conversions of ranges of the buffer.
    pub(super) indices: super::index_conversion::cache::Cache,
    /// Advanced by every signalled write; cached copies keep the revision
    /// of the buffers they were made from.
    write_revision: u64,
}

/// Preparation retains the compiler ticket without submitting native work.
pub(crate) struct BufferConversionTicket {
    compile: Option<CompileTicket>,
    indices: std::result::Result<Option<CompileTicket>, Arc<Error>>,
    device: Arc<crate::Device>,
    staging: Arc<super::MemoryAllocationDomain>,
}
impl BufferConversionTicket {
    pub(crate) fn wait(self) -> Result<BufferConversions> {
        let (indices, index_error) = match self.indices {
            Ok(None) => (None, None),
            Err(error) => (None, Some(error)),
            Ok(Some(ticket)) => match ticket.wait_shader() {
                ShaderStatus::Ready(shader) => {
                    (Some(ShaderProgram::from_compute_shader(shader)), None)
                }
                ShaderStatus::Failed(error) => (None, Some(error)),
                ShaderStatus::Pending | ShaderStatus::Cancelled => (None, None),
            },
        };
        let program = match self.compile.as_ref().map(CompileTicket::wait_shader) {
            None => None,
            Some(ShaderStatus::Ready(shader)) => Some(ShaderProgram::from_compute_shader(shader)),
            // An unlinked 8-bit program selects the transfer copy.
            Some(ShaderStatus::Failed(_)) => None,
            Some(ShaderStatus::Pending | ShaderStatus::Cancelled) => {
                return Err(Error::Unsupported("stride helper compilation cancelled"));
            }
        };
        Ok(BufferConversions {
            program,
            indices,
            index_error,
            device: self.device,
            staging: self.staging,
        })
    }
}

/// Widens byte indices with 32-bit storage and converts other buffer strides
/// with an 8-bit shader when supported, otherwise with a cleared output and
/// one copy region per record. Guest alignment and index-type selection
/// belong to the caller, before native draw capture.
pub(crate) struct BufferConversions {
    program: Option<Arc<ShaderProgram>>,
    indices: Option<Arc<ShaderProgram>>,
    index_error: Option<Arc<Error>>,
    device: Arc<crate::Device>,
    staging: Arc<super::MemoryAllocationDomain>,
}
/// A cache entry published after its conversion records on the caller's
/// current command buffer; a conversion that fails to record publishes none.
struct Publication {
    source: Arc<NativeBuffer>,
    source_revision: u64,
    key: Key,
    output: BufferRange,
    backing_revisions: Vec<(Arc<NativeBuffer>, u64)>,
}
/// The cached copy of `key` from `source`, unless a write to its sources or
/// output was signalled since it was made.
fn cached(access: &RenderAccess, source: &BufferRange, key: Key) -> Option<BufferRange> {
    let converted = source.buffer.converted.ro(access);
    let entry = converted.strides.iter().find(|entry| entry.key == key)?;
    let current = entry.backing_revisions.iter().all(|(backing, revision)| {
        *revision != u64::MAX && *revision == backing.write_revision(access)
    }) && entry.revision != u64::MAX
        && entry.revision == entry.output.buffer.write_revision(access);
    current.then(|| entry.output.clone())
}
impl Publication {
    /// The publication of `output` as the copy of `key` from `source`, with
    /// the revisions it is made from.
    fn prepare(
        access: &mut RenderAccess,
        source: &BufferRange,
        key: Key,
        output: &BufferRange,
    ) -> Result<Self> {
        let mut backing_revisions = Vec::new();
        if let Some(sparse) = &source.buffer.sparse {
            backing_revisions
                .try_reserve_exact(sparse.ranges.len())
                .map_err(|_| Error::Unsupported("sparse conversion snapshot allocation"))?;
            let mut offset = 0;
            for range in &sparse.ranges {
                if offset < source.offset + source.size && source.offset < offset + range.size {
                    backing_revisions
                        .push((range.buffer.clone(), range.buffer.write_revision(access)));
                }
                offset += range.size;
            }
        }
        source
            .buffer
            .converted
            .rw(access)
            .strides
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("buffer conversion cache allocation"))?;
        Ok(Self {
            source: source.buffer.clone(),
            source_revision: source.buffer.write_revision(access),
            key,
            output: output.clone(),
            backing_revisions,
        })
    }
    fn commit(self, access: &mut RenderAccess) -> bool {
        // A source write signalled between the conversion and publication
        // found no entry to remove; the copy may predate it.
        if self.source.write_revision(access) != self.source_revision {
            return false;
        }
        let key = self.key;
        let entry = CacheEntry {
            key,
            revision: self.output.buffer.write_revision(access),
            output: self.output,
            backing_revisions: self.backing_revisions,
        };
        let (converted, vertices) = self.source.converted.rw_with_vertices(access);
        let entries = &mut converted.strides;
        if let Some(index) = entries.iter().position(|entry| entry.key == key) {
            vertices.dirty_buffer(&entries.swap_remove(index).output.buffer);
        }
        if entries.try_reserve(1).is_err() {
            return false;
        }
        entries.push(entry);
        true
    }
}
impl BufferConversions {
    /// Compiles byte-index widening only without native 8-bit index support,
    /// and the stride program only with 8-bit shader storage.
    pub(crate) fn prepare(
        compiler: &ComputeCompiler,
        staging: Arc<super::MemoryAllocationDomain>,
    ) -> std::result::Result<BufferConversionTicket, CompileRejected> {
        let device = compiler.native_device().unwrap_or(staging.device()).clone();
        let compile = if device.capabilities().shader_int8 {
            Some(compiler.try_compile(stride_program(), Priority::Demand)?)
        } else {
            None
        };
        let indices = if device.capabilities().index_type_uint8 {
            Ok(None)
        } else {
            compiler
                .try_compile(byte_indices::program(), Priority::Demand)
                .map(Some)
                .map_err(|_| Arc::new(Error::Unsupported("byte index helper admission")))
        };
        Ok(BufferConversionTicket {
            compile,
            indices,
            device,
            staging,
        })
    }
    fn convert_records(
        &self,
        commands: &mut dyn HelperCommands,
        source: &BufferRange,
        kind: ConversionKind,
    ) -> Result<(BufferRange, bool)> {
        source.buffer.require_ready()?;
        let device = &self.device;
        if !Arc::ptr_eq(commands.device(), device)
            || !Arc::ptr_eq(source.buffer.device(), device)
            || !Arc::ptr_eq(self.staging.device(), device)
            || self.staging.class() != super::MemoryPoolClass::Buffer
        {
            return Err(Error::Message("buffer conversion device mismatch".into()));
        }
        source.buffer.range(source.offset, source.size)?;
        let (source_stride, target_stride) = match kind {
            ConversionKind::Records(strides) => (strides.source_stride, strides.target_stride),
            ConversionKind::ByteIndices(_) => (1, 2),
        };
        if source_stride == 0 || target_stride < source_stride {
            return Err(Error::Message(
                "buffer conversion requires a positive growing stride".into(),
            ));
        }
        let records = source.size.div_ceil(u64::from(source_stride));
        let size = records
            .checked_mul(u64::from(target_stride))
            .ok_or_else(|| Error::Message("buffer conversion size overflows".into()))?;
        let key = Key {
            offset: source.offset,
            size: source.size,
            kind,
        };
        // Without the render access (a recording off the render loop) the
        // copy is made and not cached.
        if let Some(access) = commands.render_access()
            && let Some(range) = cached(access, source, key)
        {
            return Ok((range, true));
        }
        let tail = match kind {
            ConversionKind::Records(_) => false,
            ConversionKind::ByteIndices(_) => byte_indices::needs_tail(source),
        };
        // Round allocations to whole words and keep at least four bytes even
        // for an empty conversion; Vulkan buffers cannot be empty.
        let output = source.buffer.conversion_destination(
            size.max(4).next_multiple_of(4) + if tail { byte_indices::WORD_BYTES } else { 0 },
            super::BufferMemoryClass::DeviceLocal,
        )?;
        // Only vertex binding accepts an empty range; transfer and descriptor
        // constructors continue to reject it.
        let range = BufferRange {
            buffer: output,
            offset: 0,
            size,
        };
        let publication = commands
            .render_access()
            .map(|access| Publication::prepare(access, source, key, &range))
            .transpose()?;
        self.record_conversion(commands, source, key, records, &range.buffer)?;
        let cached = match (publication, commands.render_access()) {
            (Some(publication), Some(access)) => publication.commit(access),
            _ => false,
        };
        Ok((range, cached))
    }
    fn record_conversion(
        &self,
        commands: &mut dyn HelperCommands,
        source: &BufferRange,
        key: Key,
        records: u64,
        output: &Arc<NativeBuffer>,
    ) -> Result<()> {
        let strides = match key.kind {
            ConversionKind::Records(strides) => strides,
            ConversionKind::ByteIndices(restart) => {
                let program = self
                    .indices
                    .as_ref()
                    .expect("byte-index conversion checks its program before recording");
                byte_indices::record(commands, program, source, output, restart)?;
                commands.finish_helper();
                return Ok(());
            }
        };
        match &self.program {
            Some(program) if signed_domain(source, strides, records) => {
                let dispatch =
                    self.stride_dispatch(commands, program, source, strides, records, output)?;
                commands.record(RenderCommand::Dispatch(dispatch))?;
                commands.finish_helper();
                Ok(())
            }
            // Without the program, or beyond its signed address domain, the
            // transfer path copies the same records.
            _ => {
                commands.record(RenderCommand::ClearBuffer {
                    range: BufferRange::new(output.clone(), 0, output.size())?,
                    value: 0,
                })?;
                // Vulkan rejects a copy without regions.
                if records != 0 {
                    commands.record(RenderCommand::CopyBufferRecords {
                        source: source.clone(),
                        destination: BufferRange::new(output.clone(), 0, output.size())?,
                        source_stride: strides.source_stride,
                        destination_stride: strides.target_stride,
                    })?;
                }
                Ok(())
            }
        }
    }
    /// The 8-bit program copies the source range and zeros each record's
    /// padding, including unavailable bytes in the final record.
    fn stride_dispatch(
        &self,
        commands: &mut dyn HelperCommands,
        program: &Arc<ShaderProgram>,
        source: &BufferRange,
        strides: RecordStrides,
        records: u64,
        output: &Arc<NativeBuffer>,
    ) -> Result<Dispatch> {
        let word = |value: u64| {
            u32::try_from(value).map_err(|_| Error::DeviceLimit("stride conversion parameter"))
        };
        let parameters = commands.parameters(&[
            strides.source_stride,
            strides.target_stride,
            word(source.size)?,
            word(source.offset)?,
        ])?;
        Ok(buffer_dispatch(
            program,
            parameters,
            BufferRange::new(source.buffer.clone(), 0, source.buffer.size())?,
            BufferRange::new(output.clone(), 0, output.size())?,
            word(1 + records / CONVERT_ELEMENTS_PER_WORKGROUP)?,
        ))
    }
    /// Widens each 8-bit index to 16 bits for devices without native 8-bit
    /// index support, preserving the restart marker when enabled.
    pub(crate) fn convert_i8_to_i16(
        &self,
        commands: &mut dyn HelperCommands,
        indices: &BufferRange,
        restart: IndexRestart,
    ) -> Result<BufferRange> {
        if self.indices.is_none() {
            return Err(self
                .index_error
                .as_ref()
                .map_or(Error::Unsupported("byte index helper missing"), |error| {
                    Error::Shared(error.clone())
                }));
        }
        self.convert_records(commands, indices, ConversionKind::ByteIndices(restart))
            .map(|(range, _)| range)
    }
    /// Rebinds `binding` to a copy with the device's aligned stride, recording
    /// cache misses on the caller's current command buffer. The caller
    /// flushes input overlays before lookup; publication follows successful
    /// recording.
    ///
    /// The copy uses the native bound size, rounded up to whole elements on
    /// AMD. A final partial element keeps its available bytes; missing bytes
    /// and stride padding are zeroed.
    pub(crate) fn restride_vertex_buffer(
        &self,
        commands: &mut dyn HelperCommands,
        binding: &mut VertexBinding<BufferRange>,
        scalar_alignment: u32,
    ) -> Result<bool> {
        let capabilities = self.device.capabilities();
        let Some(stride) = binding.aligned_stride(capabilities, scalar_alignment) else {
            return Ok(false);
        };
        let size = binding.bound_size(capabilities.vendor);
        if size == 0 {
            binding.stride = stride;
            return Ok(false);
        }
        let source = BufferRange::new(binding.range.buffer.clone(), binding.range.offset, size)?;
        let (converted, cached) = self.convert_records(
            commands,
            &source,
            ConversionKind::Records(RecordStrides {
                source_stride: binding.stride,
                target_stride: stride,
            }),
        )?;
        binding.range = converted;
        binding.stride = stride;
        Ok(cached)
    }
}
impl NativeBuffer {
    pub(super) fn visit_write_targets<'a>(
        self: &'a Arc<Self>,
        offset: u64,
        size: u64,
        callback: &mut impl FnMut(&'a Arc<Self>, u64, u64),
    ) {
        callback(self, offset, size);
        if let Some(sparse) = &self.sparse {
            let mut virtual_offset = 0;
            for range in &sparse.ranges {
                let start = offset.max(virtual_offset);
                let end = (offset + size).min(virtual_offset + range.size);
                if start < end {
                    range.buffer.visit_write_targets(
                        range.offset + start - virtual_offset,
                        end - start,
                        callback,
                    );
                }
                virtual_offset += range.size;
            }
        }
    }
    /// Releases cached conversions independently of native owners and pending
    /// command-buffer dependencies.
    pub(crate) fn dispose_conversions(&self, access: &mut RenderAccess) {
        let (converted, vertices) = self.converted.rw_with_vertices(access);
        for entry in &converted.strides {
            vertices.dirty_buffer(&entry.output.buffer);
        }
        converted.strides.clear();
        let indices = std::mem::take(&mut converted.indices);
        indices.dispose(access);
    }
    /// The revision of the buffer's signalled writes.
    pub(super) fn write_revision(&self, access: &RenderAccess) -> u64 {
        self.converted.ro(access).write_revision
    }
    /// Invalidates converted copies that overlap a written range.
    pub(crate) fn signal_write(&self, access: &mut RenderAccess, offset: u64, size: u64) {
        let (converted, vertices) = self.converted.rw_with_vertices(access);
        converted.write_revision += 1;
        converted.strides.retain(|entry| {
            let key = entry.key;
            let retain = !(offset < key.offset + key.size && key.offset < offset + size);
            if !retain {
                vertices.dirty_buffer(&entry.output.buffer);
            }
            retain
        });
        self.invalidate_index_conversions(access, offset, size);
        if let Some(sparse) = &self.sparse {
            let mut virtual_offset = 0;
            for range in &sparse.ranges {
                let start = offset.max(virtual_offset);
                let end = (offset + size).min(virtual_offset + range.size);
                if start < end {
                    range.buffer.signal_write(
                        access,
                        range.offset + start - virtual_offset,
                        end - start,
                    );
                }
                virtual_offset += range.size;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Device, Instance,
        compute::CompileLimits,
        graphics::{MemoryAllocationDomain, MemoryPoolClass, QueueRecording, RenderBatch},
    };

    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn stride_conversion_keeps_partial_records() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        assert!(device.capabilities().shader_int8);
        let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
        let staging = Arc::new(MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            Default::default(),
        ));
        let with_program = BufferConversions::prepare(&compiler, staging.clone())
            .unwrap_or_else(|_| panic!("stride helper admission"))
            .wait()
            .unwrap();
        assert!(with_program.program.is_some());
        let copy_only = BufferConversions {
            program: None,
            indices: None,
            index_error: None,
            device: device.clone(),
            staging: staging.clone(),
        };
        for helper in [with_program, copy_only] {
            let expected = [0, 1, 2, 0, 255, 7, 0, 0];
            let source = staging.upload(&[9, 0, 1, 2, 255, 7]).unwrap();
            let input = BufferRange::new(source, 1, 5).unwrap();
            let mut recording = QueueRecording::new(&mut queue, &staging);
            let mut binding = VertexBinding {
                binding: 0,
                range: input,
                stride: 3,
                rate: ash::vk::VertexInputRate::VERTEX,
                divisor: 1,
            };
            helper
                .restride_vertex_buffer(&mut recording, &mut binding, 4)
                .unwrap();
            let output = binding.range;
            for submission in recording.finish().unwrap() {
                submission.wait().unwrap();
            }
            assert_eq!((output.offset, output.size), (0, expected.len() as u64));
            let readback = staging.upload(&[0xaa; 8]).unwrap();
            let mut copy = RenderBatch::new(device.clone());
            copy.commands.push(RenderCommand::CopyBuffer {
                source: output,
                destination: BufferRange::new(readback.clone(), 0, expected.len() as u64).unwrap(),
            });
            copy.submit(&mut queue).unwrap().wait().unwrap();
            assert_eq!(readback.inner.read().unwrap(), expected);
        }
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn byte_index_widening_preserves_restart_state() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
        let staging = Arc::new(MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            Default::default(),
        ));
        let ticket = compiler
            .try_compile(byte_indices::program(), Priority::Demand)
            .unwrap_or_else(|_| panic!("byte index helper admission"));
        let ShaderStatus::Ready(shader) = ticket.wait_shader() else {
            panic!("byte index helper compilation");
        };
        let helper = BufferConversions {
            program: None,
            indices: Some(ShaderProgram::from_compute_shader(shader)),
            index_error: None,
            device: device.clone(),
            staging: staging.clone(),
        };
        let bytes = [9, 9, 9, 255, 2, 255, 3, 255, 42, 255];
        let source = NativeBuffer::allocate(
            device.clone(),
            bytes.len() as u64,
            super::super::BufferMemoryClass::DeviceLocal,
        )
        .unwrap();
        let input = BufferRange::new(source.clone(), 3, 7).unwrap();
        let mut recording = QueueRecording::new(&mut queue, &staging);
        recording
            .record(RenderCommand::CopyBuffer {
                source: BufferRange::new(staging.upload(&bytes).unwrap(), 0, bytes.len() as u64)
                    .unwrap(),
                destination: BufferRange::new(source, 0, bytes.len() as u64).unwrap(),
            })
            .unwrap();
        let readbacks = [
            IndexRestart::Disabled,
            IndexRestart::Enabled,
            IndexRestart::Disabled,
        ]
        .map(|restart| {
            let output = helper
                .convert_i8_to_i16(&mut recording, &input, restart)
                .unwrap();
            let readback = staging.upload(&[0xaa; 14]).unwrap();
            recording
                .record(RenderCommand::CopyBuffer {
                    source: output,
                    destination: BufferRange::new(readback.clone(), 0, 14).unwrap(),
                })
                .unwrap();
            (restart, readback)
        });
        for submission in recording.finish().unwrap() {
            submission.wait().unwrap();
        }
        for (restart, readback) in readbacks {
            let marker = if restart == IndexRestart::Enabled {
                u16::MAX
            } else {
                u16::from(u8::MAX)
            };
            let indices: Vec<_> = readback
                .inner
                .read()
                .unwrap()
                .chunks_exact(2)
                .map(|bytes| u16::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            assert_eq!(indices, [marker, 2, marker, 3, marker, 42, marker]);
        }
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
