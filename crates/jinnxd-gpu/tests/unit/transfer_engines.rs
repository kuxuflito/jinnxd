use crate::{DmaEngine, InlineEngine, TransferError, TransferSink, TwodEngine};
#[derive(Default)]
struct Memory {
    bytes: Vec<u8>,
    writes: Vec<(u64, Vec<u8>)>,
    reads: Vec<(u64, bool)>,
    blits: Vec<crate::TwodBlit>,
    sequence: u32,
    semaphores: Vec<crate::TransferRelease>,
}
impl TransferSink for Memory {
    type Error = TransferError;
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), Self::Error> {
        self.reads.push((address, true));
        output.copy_from_slice(&self.bytes[address as usize..address as usize + output.len()]);
        Ok(())
    }
    fn read_untracked(&mut self, address: u64, output: &mut [u8]) -> Result<(), Self::Error> {
        self.reads.push((address, false));
        output.copy_from_slice(&self.bytes[address as usize..address as usize + output.len()]);
        Ok(())
    }
    fn write(&mut self, address: u64, input: &[u8], _resource: bool) -> Result<(), Self::Error> {
        self.bytes[address as usize..address as usize + input.len()].copy_from_slice(input);
        self.writes.push((address, input.to_vec()));
        Ok(())
    }
    fn kind_at(&mut self, _address: u64) -> Result<crate::MappingKind, Self::Error> {
        Ok(crate::MappingKind::PITCH)
    }
    fn prepare_dma(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
    fn advance_sequence(&mut self) {
        self.sequence += 1;
    }
    fn semaphore(&mut self, release: crate::TransferRelease) -> Result<(), Self::Error> {
        self.semaphores.push(release);
        Ok(())
    }
    fn inline_texture(&mut self, _: &crate::InlineUpload, _: &[u8]) -> Result<bool, Self::Error> {
        Ok(false)
    }
    fn dma_texture(&mut self, _: &crate::DmaCopy) -> Result<bool, Self::Error> {
        Ok(false)
    }
    fn copy_buffer(
        &mut self,
        source: u64,
        destination: u64,
        size: usize,
        _: Option<crate::MappingKind>,
    ) -> Result<(), Self::Error> {
        let mut bytes = vec![0; size];
        self.read(source, &mut bytes)?;
        self.write(destination, &bytes, true)
    }
    fn clear_buffer(
        &mut self,
        destination: u64,
        size: usize,
        value: u32,
    ) -> Result<(), Self::Error> {
        let mut bytes = vec![0; size];
        for word in bytes.chunks_exact_mut(4) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        self.write(destination, &bytes, true)
    }
    fn blit(&mut self, request: &crate::TwodBlit) -> Result<(), Self::Error> {
        self.blits.push(request.clone());
        Ok(())
    }
}
#[test]
fn inline_launch_keeps_destination_and_pads_each_line() {
    let mut engine = InlineEngine::new(crate::GpuArchitecture::Maxwell);
    let mut sink = Memory {
        bytes: vec![0; 8192],
        ..Default::default()
    };
    for (offset, value) in [
        (0x180, 3),
        (0x184, 2),
        (0x18c, 256),
        (0x190, 16),
        (0x198, 64),
        (0x19c, 8),
        (0x1a8, 2),
        (0x1ac, 1),
        (0x1b0, 1),
    ] {
        engine.write(offset, value, &mut sink).unwrap();
    }
    engine.write(0x18c, 512, &mut sink).unwrap();
    engine.load([0x44332211][..].into(), &mut sink).unwrap();
    assert!(sink.writes.is_empty());
    engine
        .load([0x88776655, 0xffffffff][..].into(), &mut sink)
        .unwrap();
    assert_eq!(&sink.bytes[274..277], &[0x11, 0x22, 0x33]);
    assert_eq!(&sink.bytes[290..293], &[0x55, 0x66, 0x77]);
    assert_eq!(sink.sequence, 1);
    engine.load([0][..].into(), &mut sink).unwrap();
    assert_eq!(sink.sequence, 1);
}
#[test]
fn dma_remap_keeps_components_and_signals_after_copy() {
    let mut engine = DmaEngine::new(crate::GpuArchitecture::Maxwell);
    let mut sink = Memory {
        bytes: vec![0; 8192],
        ..Default::default()
    };
    sink.bytes[256..260].copy_from_slice(&[1, 2, 3, 4]);
    sink.bytes[512..516].fill(99);
    for (offset, value) in [
        (0x244, 1024),
        (0x248, 7),
        (0x404, 256),
        (0x40c, 512),
        (0x410, 4),
        (0x414, 4),
        (0x418, 1),
        (0x41c, 1),
        (0x700, 0xab),
        (0x708, 0x0330_6542),
    ] {
        engine.write(offset, value, &mut sink).unwrap();
    }
    engine.write(0x300, 0x780 | 8, &mut sink).unwrap();
    assert_eq!(&sink.bytes[512..516], &[3, 0xab, 0, 99]);
    assert_eq!(sink.reads, vec![(256, true), (512, false)]);
    assert_eq!(
        sink.semaphores,
        vec![crate::TransferRelease {
            address: 1024,
            payload: 7,
            structure: crate::report_semaphore::Structure::OneWord,
            reduction: None,
        }]
    );
}
#[test]
fn dma_three_byte_block_pixels_use_shift_addressing() {
    let mut engine = DmaEngine::new(crate::GpuArchitecture::Maxwell);
    let mut sink = Memory {
        bytes: vec![0; 8192],
        ..Default::default()
    };
    sink.bytes[256..259].copy_from_slice(&[1, 2, 3]);
    for (offset, value) in [
        (0x404, 256),
        (0x40c, 512),
        (0x410, 3),
        (0x418, 1),
        (0x41c, 1),
        (0x708, 0x0220_0012),
        (0x710, 64),
        (0x714, 8),
        (0x720, 5),
    ] {
        engine.write(offset, value, &mut sink).unwrap();
    }
    engine.write(0x300, 0x680, &mut sink).unwrap();
    assert_eq!(&sink.bytes[517..520], &[3, 2, 1]);
    assert_eq!(&sink.bytes[527..530], &[0; 3]);
}

#[test]
fn complete_matching_dma_layout_copies_inter_row_padding() {
    let mut engine = DmaEngine::new(crate::GpuArchitecture::Maxwell);
    let mut sink = Memory {
        bytes: vec![99; 8192],
        ..Default::default()
    };
    for (i, byte) in sink.bytes[256..292].iter_mut().enumerate() {
        *byte = i as u8;
    }
    for (offset, value) in [
        (0x404, 256),
        (0x40c, 512),
        (0x410, 32),
        (0x414, 32),
        (0x418, 4),
        (0x41c, 2),
    ] {
        engine.write(offset, value, &mut sink).unwrap();
    }
    engine.write(0x300, 0x380, &mut sink).unwrap();
    assert_eq!(&sink.bytes[512..548], &sink.bytes[256..292]);
}

#[test]
fn twod_blits_keep_upper_addresses_and_corner_regions() {
    let mut engine = TwodEngine::new(crate::GpuArchitecture::Maxwell);
    let mut sink = Memory::default();
    for (offset, value) in [
        (0x220, 0x10203040),
        (0x224, 0x50607080),
        (0x250, 0x12345678),
        (0x254, 0x9abcdef0),
        (0x208, 0x10000),
        (0x238, 0x20000),
        (0x88c, 0x11),
        (0x8b0, 7),
        (0x8b4, 11),
        (0x8b8, 2),
        (0x8bc, 3),
        (0x8c4, 2),
        (0x8cc, 4),
        (0x8d4, 3),
        (0x8dc, 5),
    ] {
        engine.write(offset, value, &mut sink).unwrap();
    }
    let request = &sink.blits[0];
    assert_eq!(request.source.surface.address, 0x123456789abcdef0);
    assert_eq!(request.destination.surface.address, 0x1020304050607080);
    assert_eq!(request.source.memory_layout, 0x20000);
    assert_eq!(request.destination.memory_layout, 0x10000);
    assert_eq!(request.source_region, [2, 3, 6, 15]);
    assert_eq!(request.destination_region, [7, 11, 9, 14]);
    assert!(request.linear_filter);
    for (layout, expected) in [(2, false), (3, true)] {
        engine.write(0x204, layout, &mut sink).unwrap();
        engine.write(0x234, layout, &mut sink).unwrap();
        engine.write(0x8dc, 5, &mut sink).unwrap();
        let request = sink.blits.last().unwrap();
        assert_eq!(request.source.surface.linear, expected);
        assert_eq!(request.destination.surface.linear, expected);
    }
}

/// One side of a rectangle copy as the reference copy addresses it.
#[derive(Clone, Copy, Debug)]
struct Side {
    address: u64,
    linear: bool,
    width: u32,
    height: u32,
    pitch: i32,
    gob_y: u32,
    gob_z: u32,
    x: u32,
    y: u32,
    bytes_per_pixel: u32,
}

impl Side {
    fn layout(&self) -> Result<jinnxd_texture::SurfaceLayout, TransferError> {
        use jinnxd_texture::SurfaceLayout;
        if self.linear {
            return Ok(SurfaceLayout::pitch(
                self.width,
                self.height,
                self.pitch,
                self.bytes_per_pixel,
            )?);
        }
        let alignment = 64 / self.bytes_per_pixel;
        let width = self.width.wrapping_add(alignment - 1) & !(alignment - 1);
        Ok(SurfaceLayout::block_linear(
            width * self.bytes_per_pixel,
            self.height,
            self.gob_y,
            self.gob_z,
            1,
            jinnxd_texture::GobArrangement::Tegra,
        )?)
    }

    fn offset(&self, x: u32, y: u32) -> Result<i64, TransferError> {
        let x = if self.linear {
            x
        } else {
            x << self.bytes_per_pixel.trailing_zeros()
        };
        Ok(self.layout()?.offset(x, y)?)
    }

    fn range(&self, width: u32, height: u32) -> Result<(i64, usize), TransferError> {
        if self.linear {
            let (start, size) = self.layout()?.rectangle_range(0, 0, width, height)?;
            let start = start + i64::from(self.pitch.min(0)) * i64::from(height - 1);
            return Ok((start, size));
        }
        let start = self.offset(self.x, self.y)?;
        let last = self.offset(self.x + width - 1, self.y + height - 1)?
            + i64::from(self.bytes_per_pixel)
            - 1;
        let size = usize::try_from(last - start + 1).map_err(|_| TransferError::InvalidGeometry)?;
        Ok((start, size))
    }

    fn complete(&self, width: u32, height: u32) -> bool {
        let bpp = self.bytes_per_pixel;
        if self.linear {
            let alignment = 32 / bpp;
            self.pitch > 0
                && self.pitch as u32 / bpp == width.wrapping_add(alignment - 1) & !(alignment - 1)
        } else {
            let alignment = 64 / bpp;
            self.x == 0
                && self.y == 0
                && self.width == width.wrapping_add(alignment - 1) & !(alignment - 1)
                && self.height == height
        }
    }

    /// The surface registers at `base` (0x728 source, 0x70c destination) and
    /// the copy registers that hold this side's address and pitch.
    fn registers(&self, base: u32, address: u32, pitch: u32) -> Vec<(u32, u32)> {
        let block = self.gob_y.trailing_zeros() << 4 | self.gob_z.trailing_zeros() << 8;
        vec![
            (base, block),
            (base + 4, self.width),
            (base + 8, self.height),
            (base + 20, self.x | self.y << 16),
            (address, self.address as u32),
            (pitch, self.pitch as u32),
        ]
    }
}

/// Remap register 0x708: component size, source and destination component
/// counts and the destination mapping.
#[derive(Clone, Copy, Debug)]
struct Remap {
    component_size: u32,
    source_components: u32,
    destination_components: u32,
    mapping: [u32; 4],
    constants: [u32; 2],
}

impl Remap {
    fn word(&self) -> u32 {
        let mut word = (self.component_size - 1) << 16
            | (self.source_components - 1) << 20
            | (self.destination_components - 1) << 24;
        for (i, &mapping) in self.mapping.iter().enumerate() {
            word |= mapping << (i * 4);
        }
        word
    }

    fn identity(&self) -> bool {
        (0..self.destination_components as usize).all(|i| self.mapping[i] == i as u32)
    }
}

/// Per-pixel rectangle copy: each pixel's offset is computed from its surface
/// layout, and the whole destination span is read, patched and written once.
fn reference_rectangle_copy(
    memory: &mut Memory,
    source: &Side,
    destination: &Side,
    width: u32,
    height: u32,
    remap: Option<&Remap>,
) -> Result<(), TransferError> {
    let (src_start, src_size) = source.range(width, height)?;
    let (dst_start, dst_size) = destination.range(width, height)?;
    let mut input = vec![0; src_size];
    let mut output = vec![0; dst_size];
    memory.read(source.address.wrapping_add(src_start as u64), &mut input)?;
    let dst_address = destination.address.wrapping_add(dst_start as u64);
    let identity = remap.is_none_or(Remap::identity);
    if identity
        && source.complete(width, height)
        && destination.complete(width, height)
        && (source.linear || !destination.linear)
        && source.layout()? == destination.layout()?
    {
        return memory.write(dst_address, &input, false);
    }
    memory.read_untracked(dst_address, &mut output)?;
    if identity && !matches!(source.bytes_per_pixel, 1 | 2 | 4 | 8 | 12 | 16) {
        return Err(TransferError::Unsupported("DMA identity pixel size"));
    }
    for y in 0..height {
        for x in 0..width {
            let span_index =
                |offset: i64| usize::try_from(offset).map_err(|_| TransferError::InvalidGeometry);
            let src = span_index(source.offset(source.x + x, source.y + y)? - src_start)?;
            let dst =
                span_index(destination.offset(destination.x + x, destination.y + y)? - dst_start)?;
            let Some(remap) = remap.filter(|_| !identity) else {
                let size = source.bytes_per_pixel as usize;
                let pixel = input
                    .get(src..src + size)
                    .ok_or(TransferError::InvalidGeometry)?;
                output
                    .get_mut(dst..dst + size)
                    .ok_or(TransferError::InvalidGeometry)?
                    .copy_from_slice(pixel);
                continue;
            };
            let size = remap.component_size as usize;
            for component in 0..remap.destination_components as usize {
                let mapping = remap.mapping[component] as usize;
                let at = dst + component * size;
                let bytes = match mapping {
                    0..4 => input
                        .get(src + mapping * size..src + (mapping + 1) * size)
                        .ok_or(TransferError::InvalidGeometry)?
                        .to_vec(),
                    4 | 5 => remap.constants[mapping - 4].to_le_bytes()[..size].to_vec(),
                    _ => continue,
                };
                output
                    .get_mut(at..at + size)
                    .ok_or(TransferError::InvalidGeometry)?
                    .copy_from_slice(&bytes);
            }
        }
    }
    memory.write(dst_address, &output, false)
}

/// Deterministic xorshift generator for the copy cases.
struct Cases(u64);

impl Cases {
    fn below(&mut self, bound: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % u64::from(bound)) as u32
    }

    fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }

    fn remap(&mut self) -> Option<Remap> {
        if self.chance(40) {
            return None;
        }
        let destination_components = 1 + self.below(4);
        let identity = self.chance(40);
        Some(Remap {
            component_size: 1 + self.below(4),
            source_components: 1 + self.below(4),
            destination_components,
            mapping: std::array::from_fn(|i| if identity { i as u32 } else { self.below(8) }),
            constants: [self.below(u32::MAX), self.below(u32::MAX)],
        })
    }

    fn side(&mut self, base: u64, bpp: u32, width: u32, height: u32) -> Side {
        let address = base + u64::from(self.below(64));
        let linear = self.chance(50);
        let complete = self.chance(20);
        let mut side = Side {
            address,
            linear,
            width: 1 + self.below(80),
            height: 1 + self.below(64),
            pitch: 0,
            gob_y: 1 << self.below(5),
            gob_z: 1 << self.below(3),
            x: if linear { 0 } else { self.below(70) },
            y: if linear { 0 } else { self.below(40) },
            bytes_per_pixel: bpp,
        };
        if linear {
            let row = width * bpp;
            let pitch = if complete {
                let alignment = 32 / bpp;
                (width.wrapping_add(alignment - 1) & !(alignment - 1)) * bpp
            } else if self.chance(10) {
                self.below(row + 1)
            } else {
                row + self.below(40)
            };
            side.pitch = if !complete && self.chance(30) {
                -(pitch as i32)
            } else {
                pitch as i32
            };
        } else if !complete && self.chance(15) {
            // Narrower than one GOB: each row of blocks starts again at the
            // offset of the first.
            side.width = 0;
            if self.chance(50) {
                side.y = self.below(5) * 8 * side.gob_y;
            }
        } else if complete {
            let alignment = 64 / bpp;
            side.x = 0;
            side.y = 0;
            side.width = width.wrapping_add(alignment - 1) & !(alignment - 1);
            side.height = height;
        }
        side
    }
}

/// The engine checks each copy's geometry once and then addresses pixels by
/// row and column terms and contiguous runs. Compare it with checked per-pixel
/// addressing over pitch and block-linear surfaces, pixel sizes 1 to 16,
/// remaps, negative and overlapping pitches, origins and GOB heights,
/// including copies that fail.
#[test]
fn dma_rectangle_copy_matches_per_pixel_reference() {
    const SOURCE: u64 = 0x10_0000;
    const DESTINATION: u64 = 0x28_0000;
    let mut cases = Cases(0x9e37_79b9_7f4a_7c15);
    let mut memory = Memory {
        bytes: vec![0; 0x40_0000],
        ..Default::default()
    };
    for byte in &mut memory.bytes {
        *byte = cases.below(256) as u8;
    }
    let initial = memory.bytes.clone();
    for case in 0..4000 {
        let remap = cases.remap();
        let (src_bpp, dst_bpp) = remap.map_or((1, 1), |m| {
            (
                m.component_size * m.source_components,
                m.component_size * m.destination_components,
            )
        });
        let width = 1 + cases.below(40);
        let height = if cases.chance(10) {
            8 << cases.below(2)
        } else {
            1 + cases.below(12)
        };
        let source = cases.side(SOURCE, src_bpp, width, height);
        let mut destination = cases.side(DESTINATION, dst_bpp, width, height);
        if src_bpp == dst_bpp && cases.chance(15) {
            // Same geometry, so complete copies can take the whole-span path.
            destination = Side {
                address: destination.address,
                ..source
            };
        }

        let mut expected = Memory {
            bytes: memory.bytes.clone(),
            ..Default::default()
        };
        let expected_result = reference_rectangle_copy(
            &mut expected,
            &source,
            &destination,
            width,
            height,
            remap.as_ref(),
        );

        let mut engine = DmaEngine::new(crate::GpuArchitecture::Maxwell);
        let mut registers = source.registers(0x728, 0x404, 0x410);
        registers.extend(destination.registers(0x70c, 0x40c, 0x414));
        registers.extend([(0x418, width), (0x41c, height)]);
        let mut flags = 0x200;
        flags |= u32::from(source.linear) << 7 | u32::from(destination.linear) << 8;
        if let Some(remap) = &remap {
            registers.extend([
                (0x700, remap.constants[0]),
                (0x704, remap.constants[1]),
                (0x708, remap.word()),
            ]);
            flags |= 0x400;
        }
        for (offset, value) in registers {
            engine.write(offset, value, &mut memory).unwrap();
        }
        memory.reads.clear();
        memory.writes.clear();
        let result = engine.write(0x300, flags, &mut memory);

        let context =
            format!("case {case}: {source:?} -> {destination:?} {width}x{height} {remap:?}");
        match (&result, &expected_result) {
            (Ok(()), Ok(())) => {}
            (Err(error), Err(reference)) => assert_eq!(
                std::mem::discriminant(error),
                std::mem::discriminant(reference),
                "{context}: {error:?} vs {reference:?}"
            ),
            _ => panic!("{context}: {result:?} vs {expected_result:?}"),
        }
        assert_eq!(memory.reads, expected.reads, "{context}");
        assert_eq!(memory.writes, expected.writes, "{context}");
        assert!(memory.bytes == expected.bytes, "{context}");
        memory.bytes.copy_from_slice(&initial);
    }
}
