use super::*;

fn input(format: AstcFormat, extent: TextureExtent) -> Vec<u8> {
    (0..format.encoded_size(extent).unwrap() / BLOCK_BYTES)
        .flat_map(|index| match index % 3 {
            0 => [0; BLOCK_BYTES],
            1 => {
                let mut bytes = [index as u8; BLOCK_BYTES];
                bytes[..2].copy_from_slice(&0x0dfcu16.to_le_bytes());
                bytes
            }
            // First valid block of the committed `4x4-13x11` sample.
            _ => [
                0x31, 0x70, 0xd5, 0x85, 0x1a, 0x87, 0x76, 0xc7, 0x01, 0x24, 0xcc, 0x2c, 0xc1, 0x98,
                0xd7, 0xe1,
            ],
        })
        .collect()
}

#[test]
fn parallel_matches_serial_for_edges_mips_layers_and_volumes() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        for (bw, bh) in FOOTPRINTS {
            let format = AstcFormat::new(bw.into(), bh.into()).unwrap();
            for (width, height, depth, layers) in [
                (257, 193, 3, 2),
                (1, 8193, 1, 1),
                (8193, 1, 1, 1),
                (5, 3, 4096, 1),
                (3, 3, 1, 2048),
                (65, 49, 1, 4),
            ] {
                let extent = TextureExtent {
                    width,
                    height,
                    depth,
                    layers,
                    levels: 3,
                };
                let data = input(format, extent);
                let size = format.decoded_size(extent).unwrap();
                let mut serial = vec![0xa5; size + 7];
                let mut parallel = serial.clone();
                let expected = format
                    .decode_into_impl(extent, &data, &mut serial, false)
                    .unwrap();
                let actual = format.decode_into(extent, &data, &mut parallel).unwrap();
                assert_eq!(actual, expected, "{format:?} {extent:?}");
                assert_eq!(parallel, serial, "{format:?} {extent:?}");
                assert_eq!(&parallel[size..], &[0xa5; 7]);
            }
        }
    });
}

#[test]
fn parallel_volume_counts_validate_before_writing() {
    let format = AstcFormat::new(4, 4).unwrap();
    let extent = TextureExtent {
        width: 5,
        height: 1,
        depth: 2048,
        layers: 2,
        levels: 2,
    };
    let mut data = vec![0; format.encoded_size(extent).unwrap()];
    let size = format.decoded_size(extent).unwrap();
    let mut output = vec![0xa5; size + 3];
    assert!(format.decode_into(extent, &data[1..], &mut output).is_err());
    assert!(output.iter().all(|&b| b == 0xa5));
    assert!(
        format
            .decode_into(extent, &data, &mut output[..size - 1])
            .is_err()
    );
    assert!(output.iter().all(|&b| b == 0xa5));
    let count = data.len() / BLOCK_BYTES;
    data.extend_from_slice(&[0; BLOCK_BYTES]);
    assert_eq!(format.decode_into(extent, &data, &mut output), Ok(count));
    assert!(output[..size].iter().all(|&b| b == 0));
    assert_eq!(&output[size..], &[0xa5; 3]);
}

#[test]
#[ignore = "bounded release cost check; run with --release --ignored --nocapture"]
fn parallel_decode_cost() {
    let format = AstcFormat::new(4, 4).unwrap();
    let cold_extent = TextureExtent {
        width: 1024,
        height: 1024,
        depth: 1,
        layers: 1,
        levels: 1,
    };
    let cold_input = input(format, cold_extent);
    let mut cold_output = vec![0; format.decoded_size(cold_extent).unwrap()];
    let start = std::time::Instant::now();
    let cold_rejected = format
        .decode_into(cold_extent, &cold_input, &mut cold_output)
        .unwrap();
    println!(
        "default pool first decode: {:?}; workers: {}; available CPUs: {}",
        start.elapsed(),
        rayon::current_num_threads(),
        std::thread::available_parallelism().unwrap()
    );
    let mut expected = vec![0; cold_output.len()];
    assert_eq!(
        format
            .decode_into_impl(cold_extent, &cold_input, &mut expected, false)
            .unwrap(),
        cold_rejected
    );
    assert_eq!(expected, cold_output);
    for (width, height, levels, layers, repeats) in [
        (17, 9, 1, 1, 10000),
        (1024, 1024, 1, 1, 12),
        (8193, 1, 1, 1, 100),
        (8193, 5, 4, 2, 30),
        (65, 49, 3, 4, 100),
    ] {
        let extent = TextureExtent {
            width,
            height,
            depth: 1,
            layers,
            levels,
        };
        let data = input(format, extent);
        let mut output = vec![0; format.decoded_size(extent).unwrap()];
        let mut expected = output.clone();
        let expected_count = format
            .decode_into_impl(extent, &data, &mut expected, false)
            .unwrap();
        assert_eq!(expected_count, (data.len() / BLOCK_BYTES).div_ceil(3));
        for parallel in [false, true] {
            let count = format
                .decode_into_impl(extent, &data, &mut output, parallel)
                .unwrap();
            assert_eq!(count, expected_count);
            assert_eq!(output, expected);
            let start = std::time::Instant::now();
            for _ in 0..repeats {
                std::hint::black_box(
                    format
                        .decode_into_impl(extent, &data, &mut output, parallel)
                        .unwrap(),
                );
                std::hint::black_box(&output);
            }
            println!(
                "{extent:?}, parallel={parallel}, {repeats} decodes: {:?}",
                start.elapsed()
            );
        }
    }
}
