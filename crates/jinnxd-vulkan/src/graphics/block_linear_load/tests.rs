use super::*;
use crate::{
    Device, Instance,
    compute::CompileLimits,
    graphics::{HelperCommands, MemoryPoolClass, QueueRecording},
};
use jinnxd_texture::{GOB_BYTES, MemoryLayout, TextureDescriptor, TextureLayout};

/// Bytes before the texture in the source buffer, so that slices start inside the range.
const LEAD: usize = 48;

/// The pass against jinnxd-texture's CPU linearization, for both GOB arrangements, GOB blocks
/// one to sixteen GOBs high, rows that end inside a GOB column and a GOB block, and slices past
/// the first layer and level. A texture of one layer and level reads from a source that ends
/// after its texel rows, as a region's last row of GOB blocks may end past the memory that
/// holds it.
#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn pass_matches_the_cpu_linearization() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let staging = Arc::new(MemoryAllocationDomain::new(
        device.clone(),
        MemoryPoolClass::Buffer,
        Default::default(),
    ));
    let program = BlockLinearProgram::prepare(&compiler).unwrap();
    program.ticket.wait_shader();
    let program = program.ready().expect("block-linear load program").clone();
    let mut random = 0x9e37_79b9_7f4a_7c15_u64;
    // Arrangement, GOB block height, width and height in texels, bytes per texel, layers and
    // levels; the slice of the last layer and level loads.
    let shapes = [
        (GobArrangement::Tegra, 16, [1280, 720], 4, 1, 1),
        (GobArrangement::Tegra, 4, [404, 150], 16, 3, 3),
        (GobArrangement::Turing, 2, [64, 64], 4, 1, 2),
        (GobArrangement::Turing, 8, [30, 50], 8, 2, 1),
        (GobArrangement::Tegra, 1, [4, 3], 4, 1, 1),
    ];
    for (gob, gob_height, [width, height], bytes_per_block, layers, levels) in shapes {
        let layout = TextureLayout::new(TextureDescriptor {
            width,
            height,
            depth: 1,
            levels,
            layers,
            block_width: 1,
            block_height: 1,
            bytes_per_block,
            memory_layout: MemoryLayout::BlockLinear {
                gob_blocks_y: gob_height,
                gob_blocks_z: 1,
                gob_blocks_x: 1,
                layer_stride: 0,
                gob,
            },
        })
        .unwrap();
        let (layer, level) = (layers - 1, levels - 1);
        let mip = &layout.mips()[level as usize];
        let mut guest = (0..LEAD + layout.guest_size())
            .map(|_| {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                (random >> 32) as u8
            })
            .collect::<Vec<_>>();
        let slice = BlockLinearSlice {
            base: (LEAD + layer as usize * layout.layer_stride() + mip.guest_offset) as u32,
            rows: mip.height_blocks,
            row_bytes: mip.width_blocks * bytes_per_block,
            row_length: 0,
            gob_height: mip.gob_blocks_y,
            row_of_gobs: mip.row_of_gobs as u32,
            column_stride: (GOB_BYTES as u32) * mip.gob_blocks_y * mip.gob_blocks_z,
            arrangement: gob,
            extent: [mip.width_blocks, mip.height_blocks, 1],
        };
        let end = match layers * levels {
            1 => (LEAD + (width * height * bytes_per_block) as usize)
                .next_multiple_of(16)
                .min(guest.len()),
            _ => guest.len(),
        };
        assert!(slice.fits(end as u64), "{slice:?}");
        let source = staging.upload(&guest).unwrap();
        guest[end..].fill(0);
        let linear = staging
            .upload(&vec![0; slice.linear_bytes() as usize])
            .unwrap();
        let mut recording = QueueRecording::new(&mut queue, &staging);
        let parameters = recording.parameters(&slice.parameters()).unwrap();
        let command = pass(
            &program,
            &slice,
            parameters,
            BufferRange::new(source, 0, end as u64).unwrap(),
            BufferRange::new(linear.clone(), 0, slice.linear_bytes()).unwrap(),
        );
        recording.record(command).unwrap();
        for submission in recording.finish().unwrap() {
            submission.wait().unwrap();
        }
        let mut expected = vec![0; mip.host_slice_stride];
        layout
            .linearize_slice(level, layer, 0, 0, &guest[LEAD..], &mut expected)
            .unwrap();
        let loaded = linear.inner.read().unwrap();
        let rows = loaded.chunks(slice.row_bytes as usize);
        for (y, (gpu, cpu)) in rows.zip(expected.chunks(mip.host_row_stride)).enumerate() {
            assert_eq!(gpu, &cpu[..gpu.len()], "{slice:?} row {y}");
        }
    }
    compiler.shutdown_shared();
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
