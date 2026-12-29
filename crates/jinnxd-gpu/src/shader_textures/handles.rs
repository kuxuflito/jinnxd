//! Per-commit constant-buffer mappings. Only selected handle words are copied.
use crate::{CapturedUniform, TextureCacheError};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{GuestPhysicalSegment, MemoryRange};
use std::cell::OnceCell;

pub(super) struct Buffers<'a> {
    captured: &'a [Option<CapturedUniform>],
    memory: &'a RetainedProcessMemory,
    texture: Selection,
    sampler: Selection,
    // A shared sampler reads texture storage until a texture change moves it.
    sampler_shared: bool,
}

#[derive(Default)]
struct Selection {
    slot: Option<u16>,
    buffer: Option<Buffer>,
}

impl<'a> Buffers<'a> {
    pub(super) fn new(
        captured: &'a [Option<CapturedUniform>],
        memory: &'a RetainedProcessMemory,
    ) -> Self {
        Self {
            captured,
            memory,
            texture: Selection::default(),
            sampler: Selection::default(),
            sampler_shared: false,
        }
    }

    fn select(&self, slot: u16) -> Option<Buffer> {
        let buffer = self.captured.get(slot as usize).and_then(Option::as_ref)?;
        let cpu = buffer.cpu_address?;
        Some(Buffer {
            bounds: [MemoryRange::new(cpu, buffer.binding.size)],
            mapping: OnceCell::new(),
        })
    }

    // Retain the last texture and sampler selections. Returning to an older
    // slot reacquires its mapping. A changed texture selection also refreshes
    // a matching sampler selection with the same retained owners.
    pub(super) fn update(&mut self, texture: u16, sampler: u16) {
        if self.texture.slot != Some(texture) {
            let selected = self.select(texture);
            if self.sampler_shared {
                self.sampler.buffer = self.texture.buffer.take();
                self.sampler_shared = false;
            }
            self.texture = Selection {
                slot: Some(texture),
                buffer: selected,
            };
            if sampler == texture {
                self.sampler = Selection {
                    slot: Some(sampler),
                    buffer: None,
                };
                self.sampler_shared = true;
            }
        }
        if self.sampler.slot != Some(sampler) {
            let selected = self.select(sampler);
            self.sampler_shared = false;
            self.sampler = Selection {
                slot: Some(sampler),
                buffer: selected,
            };
        }
    }

    pub(super) fn texture_bounds(&self) -> &[MemoryRange] {
        self.texture
            .buffer
            .as_ref()
            .map_or(&[], |buffer| &buffer.bounds)
    }

    pub(super) fn read_word(&self, sampler: bool, word: usize) -> Result<u32, TextureCacheError> {
        self.read(
            if sampler && !self.sampler_shared {
                self.sampler.buffer.as_ref()
            } else {
                self.texture.buffer.as_ref()
            },
            word,
        )
    }

    fn read(&self, buffer: Option<&Buffer>, word: usize) -> Result<u32, TextureCacheError> {
        let Some(buffer) = buffer else { return Ok(0) };
        if buffer.mapping.get().is_none() {
            let view = self.memory.device_view();
            let capture = view.capture_mappings();
            let mut physical =
                capture.physical_segments(buffer.bounds[0].address, buffer.bounds[0].size)?;
            let mapping = if physical.len() <= 1 {
                Mapping::Inline(physical.next().map(|physical| Segment {
                    start: 0,
                    end: physical.size(),
                    physical,
                }))
            } else {
                let mut segments = Vec::new();
                segments.try_reserve_exact(physical.len())?;
                let mut start = 0;
                for physical in physical {
                    let end = start + physical.size();
                    segments.push(Segment {
                        start,
                        end,
                        physical,
                    });
                    start = end;
                }
                Mapping::Fragmented(segments)
            };
            let _ = buffer.mapping.set(mapping);
        }
        if word as u64 >= buffer.bounds[0].size / 4 {
            return Ok(0);
        }
        let segments = buffer.mapping.get().unwrap().segments();
        let mut offset = word as u64 * 4;
        let first = segments.partition_point(|segment| segment.end <= offset);
        let segment = &segments[first];
        if segment.end - offset >= 4 {
            return Ok(segment.physical.read_u32(offset - segment.start)?);
        }
        let mut output = [0; 4];
        let mut copied = 0;
        for segment in &segments[first..] {
            let count = (segment.end - offset).min((4 - copied) as u64) as usize;
            segment.physical.backing().read(
                segment.physical.offset() + offset - segment.start,
                &mut output[copied..copied + count],
            )?;
            copied += count;
            offset += count as u64;
            if copied == 4 {
                break;
            }
        }
        Ok(u32::from_le_bytes(output))
    }
}

struct Buffer {
    bounds: [MemoryRange; 1],
    mapping: OnceCell<Mapping>,
}
enum Mapping {
    Inline(Option<Segment>),
    Fragmented(Vec<Segment>),
}
impl Mapping {
    fn segments(&self) -> &[Segment] {
        match self {
            Self::Inline(segment) => segment.as_slice(),
            Self::Fragmented(segments) => segments,
        }
    }
}
struct Segment {
    start: u64,
    end: u64,
    physical: GuestPhysicalSegment,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BufferAddress, GpuAddressSpace, MappingKind, SamplerIndex, TextureArraySource,
        TextureHandle, TextureHandleIds,
    };
    use jinnxd_memory::GuestMemory;
    mod common {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/common/mod.rs"));
    }
    #[test]
    fn shared_sampler_keeps_mapping_after_texture_selection() {
        let (process, cpu) = common::process(2);
        let owner = process.retained_owner();
        let mut maps = GpuAddressSpace::default();
        maps.map(0x1000, cpu, 8192, MappingKind::PITCH).unwrap();
        let uniforms = [
            Some(BufferAddress {
                address: 0x1000,
                size: 4096,
            }),
            Some(BufferAddress {
                address: 0x2000,
                size: 4096,
            }),
        ];
        owner
            .device_view()
            .write_untracked(cpu, &11u32.to_le_bytes())
            .unwrap();
        owner
            .device_view()
            .write_untracked(cpu + 4096, &22u32.to_le_bytes())
            .unwrap();
        let captured = uniforms.map(|binding| {
            binding.map(|binding| {
                crate::shader_buffers::capture_uniform_deferred(&maps, binding).unwrap()
            })
        });
        let mut buffers = Buffers::new(&captured, &owner);
        buffers.update(0, 0);
        assert!(
            buffers
                .texture
                .buffer
                .as_ref()
                .unwrap()
                .mapping
                .get()
                .is_none()
        );
        assert_eq!(buffers.read_word(false, 0).unwrap(), 11);
        assert!(matches!(
            buffers.texture.buffer.as_ref().unwrap().mapping.get(),
            Some(Mapping::Inline(_))
        ));
        buffers.update(1, 0);
        assert_eq!(buffers.read_word(false, 0).unwrap(), 22);
        owner
            .device_view()
            .write_untracked(cpu, &33u32.to_le_bytes())
            .unwrap();
        assert_eq!(buffers.read_word(true, 0).unwrap(), 33);
    }

    #[test]
    fn segmented_handle_words_preserve_retained_selection() {
        use jinnxd_kernel::{PageState, Permission};
        let (process, heap) = common::process(3);
        let owner = process.retained_owner();
        let cpu = process.layout().stack.start + 0x10000;
        let first = owner.resolve_pages(heap, 4096).unwrap();
        let second = owner.resolve_pages(heap + 8192, 4096).unwrap();
        owner
            .map_pages(cpu, &first, PageState::KernelStack, Permission::ReadWrite)
            .unwrap();
        owner
            .map_pages(
                cpu + 4096,
                &second,
                PageState::KernelStack,
                Permission::ReadWrite,
            )
            .unwrap();
        let mut maps = GpuAddressSpace::default();
        maps.map(0x1000, cpu, 8192, MappingKind::PITCH).unwrap();
        let uniforms = [Some(BufferAddress {
            address: 0x1ffe,
            size: 8,
        })];
        owner
            .device_view()
            .write_untracked(cpu + 4094, &0x89ab_cdefu32.to_le_bytes())
            .unwrap();
        owner
            .device_view()
            .write_untracked(cpu + 4098, &0x1234_5678u32.to_le_bytes())
            .unwrap();
        let captured = uniforms.map(|binding| {
            binding.map(|binding| {
                crate::shader_buffers::capture_uniform_deferred(&maps, binding).unwrap()
            })
        });
        let mut buffers = Buffers::new(&captured, &owner);
        buffers.update(0, 0);
        assert_eq!(buffers.read_word(false, 0).unwrap(), 0x89ab_cdef);
        assert_eq!(buffers.read_word(true, 1).unwrap(), 0x1234_5678);
        owner
            .device_view()
            .write_untracked(cpu + 4094, &0xfedc_ba98u32.to_le_bytes())
            .unwrap();
        assert_eq!(buffers.read_word(false, 0).unwrap(), 0xfedc_ba98);
        owner
            .unmap_pages(cpu, &first, PageState::KernelStack)
            .unwrap();
        owner
            .unmap_pages(cpu + 4096, &second, PageState::KernelStack)
            .unwrap();
        assert_eq!(buffers.read_word(false, 0).unwrap(), 0xfedc_ba98);
        assert_eq!(buffers.read_word(false, 2).unwrap(), 0);
    }

    #[test]
    fn live_handles_observe_writes_and_remap_on_commit() {
        let (process, cpu) = common::process(2);
        let owner = process.retained_owner();
        let mut maps = GpuAddressSpace::default();
        maps.map(0x1000, cpu, 4096, MappingKind::PITCH).unwrap();
        let uniforms = [Some(BufferAddress {
            address: 0x1000,
            size: 4096,
        })];
        owner
            .device_view()
            .write_untracked(cpu + 12, &0xabc0_0041u32.to_le_bytes())
            .unwrap();
        let captured = uniforms.map(|binding| {
            binding.map(|binding| {
                crate::shader_buffers::capture_uniform_deferred(&maps, binding).unwrap()
            })
        });
        maps.map(0x1000, cpu + 4096, 4096, MappingKind::PITCH)
            .unwrap();
        let mut buffers = Buffers::new(&captured, &owner);
        buffers.update(0, 0);
        assert!(buffers.sampler_shared);
        assert_eq!(buffers.read_word(false, 3).unwrap(), 0xabc0_0041);
        owner
            .device_view()
            .write_untracked(cpu + 12, &0x1230_0042u32.to_le_bytes())
            .unwrap();
        assert_eq!(buffers.read_word(false, 3).unwrap(), 0x1230_0042);
        drop(buffers);
        maps.map(0x1000, cpu + 4096, 4096, MappingKind::PITCH)
            .unwrap();
        owner
            .device_view()
            .write_untracked(cpu + 4096 + 12, &0x4560_0043u32.to_le_bytes())
            .unwrap();
        let captured = uniforms.map(|binding| {
            binding.map(|binding| {
                crate::shader_buffers::capture_uniform_deferred(&maps, binding).unwrap()
            })
        });
        let mut buffers = Buffers::new(&captured, &owner);
        buffers.update(0, 0);
        assert_eq!(buffers.read_word(false, 3).unwrap(), 0x4560_0043);
    }

    #[test]
    fn live_handle_modes_keep_bounds_split_slots_and_array_stride() {
        let (process, cpu) = common::process(2);
        let owner = process.retained_owner();
        let mut maps = GpuAddressSpace::default();
        maps.map(0x1000, cpu, 8192, MappingKind::PITCH).unwrap();
        let uniforms = [
            Some(BufferAddress {
                address: 0x1000,
                size: 19,
            }),
            Some(BufferAddress {
                address: 0x2000,
                size: 12,
            }),
            None,
        ];
        let texture = [0x0030_0041u32, 0x0050_0042, 0, 0x0060_0043];
        let sampler = [0u32, 0x0070_0000, 0x1234];
        owner
            .cpu_view()
            .write(
                cpu,
                &texture
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        owner
            .cpu_view()
            .write(
                cpu + 4096,
                &sampler
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let captured = uniforms.map(|binding| {
            binding.map(|binding| {
                crate::shader_buffers::capture_uniform_deferred(&maps, binding).unwrap()
            })
        });
        let mut buffers = Buffers::new(&captured, &owner);
        buffers.update(0, 1);
        let read = |sampler, word| buffers.read_word(sampler, word);
        for (handle, expected) in [
            (0x1000_4000, (0x41, 7)),
            (0x2000_8001, (0x42, 0x235)),
            (0x3049_0000, (0x41, 0x127)),
        ] {
            let source = TextureArraySource::Live {
                handle: TextureHandle {
                    constant_buffer_slot: 0x0002_0000,
                    handle,
                },
                read: &read,
                sampler_index: SamplerIndex::Independent,
            };
            assert_eq!(
                source.resolve(0).unwrap(),
                TextureHandleIds {
                    texture: expected.0,
                    sampler: expected.1
                }
            );
        }
        let source = TextureArraySource::Live {
            handle: TextureHandle {
                constant_buffer_slot: 0,
                handle: 1,
            },
            read: &read,
            sampler_index: SamplerIndex::ViaHeaderIndex,
        };
        assert_eq!(
            source.resolve(1).unwrap(),
            TextureHandleIds {
                texture: 0x43,
                sampler: 0x43
            }
        );
        assert_eq!(
            source.resolve(2).unwrap(),
            TextureHandleIds {
                texture: 0,
                sampler: 0
            }
        );
        assert_eq!(buffers.read_word(false, 4).unwrap(), 0);
        buffers.update(2, 40);
        assert_eq!(buffers.read_word(false, 0).unwrap(), 0);
        assert_eq!(buffers.read_word(true, 0).unwrap(), 0);
    }
}
