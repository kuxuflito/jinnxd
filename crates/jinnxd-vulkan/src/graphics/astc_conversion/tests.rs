use super::*;
use crate::{
    Instance,
    compute::CompileLimits,
    graphics::{MemoryPoolClass, QueueRecording},
};
use jinnxd_texture::{TextureExtent, encode_bc7};

/// Xorshift: reproducible texels without a dependency.
struct Random(u64);
impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
}

/// Texels whose 4x4 blocks reach every mode choice of the encoder: random
/// colour and alpha channel values, opaque, one non-opaque alpha value,
/// low variance, two colours with varying alpha channel values, opaque
/// blocks whose colour range has exactly the variance where the encoder changes mode,
/// and blocks of one colour, opaque or with any alpha value.
fn shaped_texels(width: u32, height: u32, slices: u32, random: &mut Random) -> Vec<u8> {
    let blocks_x = width.div_ceil(4);
    let mut texels = Vec::new();
    for slice in 0..slices {
        let blocks = (0..blocks_x * height.div_ceil(4))
            .map(|_| (random.next(), random.next()))
            .collect::<Vec<_>>();
        for y in 0..height {
            for x in 0..width {
                let (kind, base) = blocks[((y / 4) * blocks_x + x / 4) as usize];
                let noise = random.next();
                let texel = match (kind ^ slice) % 8 {
                    0 => noise,
                    1 => noise | 0xff00_0000,
                    2 => (noise & 0x00ff_ffff) | (base & 0x7f00_0000),
                    3 => base
                        .to_le_bytes()
                        .iter()
                        .zip(noise.to_le_bytes())
                        .rev()
                        .fold(0, |texel, (&b, n)| {
                            texel << 8 | u32::from(b.saturating_add(n & 3))
                        }),
                    4 => {
                        (if noise & 1 == 0 { base } else { !base } & 0x00ff_ffff)
                            | (noise & 0xff00_0000)
                    }
                    5 => base,
                    6 => base | 0xff00_0000,
                    // Red and green apart by 12 and 4: a variance of 160.
                    _ => {
                        (base & 0x007f_7f7f | 0xff00_0000) + if noise & 1 == 0 { 0 } else { 0x040c }
                    }
                };
                texels.extend_from_slice(&texel.to_le_bytes());
            }
        }
    }
    texels
}

/// The encode pass against the CPU encoder, over full and edge blocks,
/// layers and depth slices.
#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn encode_pass_matches_the_cpu_encoder() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let staging = Arc::new(MemoryAllocationDomain::new(
        device.clone(),
        MemoryPoolClass::Buffer,
        Default::default(),
    ));
    let programs = AstcPrograms::prepare(&compiler).unwrap();
    programs.encode.wait_shader();
    programs.decode.wait_shader();
    let programs = programs.ready().expect("conversion programs");
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let shapes = [
        // Set 0 storage ranges use the storage buffer limit.
        ([300, 200, 1], 1),
        ([13, 10, 1], 2),
        ([7, 5, 3], 1),
        ([5, 7, 1], 6),
        ([2, 3, 1], 16),
        ([1, 1, 1], 1),
    ];
    let mut cases: Vec<_> = shapes
        .into_iter()
        .map(|(extent @ [width, height, depth], layers)| {
            (
                extent,
                layers,
                shaped_texels(width, height, depth * layers, &mut random),
            )
        })
        .collect();
    // Block v of 256 holds colour v in every channel, so every entry of the
    // table of blocks of one colour is compared.
    let solid = (0..64 * 64).map(|i: u32| ((i / 256) * 16 + (i % 64) / 4) * 0x0101_0101);
    cases.push(([64, 64, 1], 1, solid.flat_map(u32::to_le_bytes).collect()));
    for (extent, layers, texels) in cases {
        let plane = AstcPlane::new(&device, [4, 4], AstcTarget::Bc7, extent, layers, [0; 3])
            .expect("plane within limits");
        let [width, height, depth] = extent;
        let sizes = plane.sizes(&device).unwrap();
        let input = staging.upload(&texels).unwrap();
        let output = staging.upload(&vec![0; sizes.bc7 as usize]).unwrap();
        let mut recording = QueueRecording::new(&mut queue, &staging);
        let parameters = recording.parameters(&plane.encode_parameters()).unwrap();
        let pass = encode(
            &programs.encode,
            &plane,
            parameters,
            BufferRange::new(input, 0, sizes.texels).unwrap(),
            BufferRange::new(output.clone(), 0, sizes.bc7).unwrap(),
        );
        recording.record(pass.unwrap()).unwrap();
        for submission in recording.finish().unwrap() {
            submission.wait().unwrap();
        }
        let extent = TextureExtent {
            width,
            height,
            depth,
            levels: 1,
            layers,
        };
        let expected = encode_bc7(extent, &texels).unwrap();
        let encoded = output.inner.read().unwrap();
        for (block, (gpu, cpu)) in encoded.chunks(16).zip(expected.chunks(16)).enumerate() {
            assert_eq!(gpu, cpu, "{extent:?} block {block}");
        }
    }
    compiler.shutdown_shared();
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
