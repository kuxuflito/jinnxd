use super::*;

#[path = "../../../tests/common/gal.rs"]
mod fixture;

fn key(n: u128) -> ConversionKey {
    ConversionKey(n)
}

fn host(bytes: u64) -> Converted {
    Converted::Host(vec![vec![0; bytes as usize].into()])
}

/// An unwritten device result keeps its blocks, counted as resident,
/// and drops them on the first cache call after its conversion wrote it,
/// without being looked up again.
#[test]
#[ignore = "requires headless Vulkan"]
fn written_results_release_their_blocks_on_the_next_cache_call() {
    use super::super::{AstcConverter, Format, tests};
    let instance = jinnxd_vulkan::Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let native = fixture::Native::new(device, queue);
    let renderer = &native.renderer;
    let ready = std::time::Instant::now();
    while !renderer.astc_conversion_ready() {
        assert!(ready.elapsed().as_secs() < 120, "conversion programs");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let layout = tests::layout([8, 5], [75, 61, 1], 3, 2);
    let guest = tests::random_blocks(layout.guest_size(), &mut 0x3c6e_f372_fe94_f82b);
    let view = tests::texture(renderer, &layout, Format::Bc7Srgb);
    let conversion = Conversion::AstcBc7(jinnxd_texture::AstcFormat::new(8, 5).unwrap());
    let whole = (&layout, conversion, AstcConverter::Gpu);
    let mut cache = ConversionCache::new(0);
    let upload = super::super::upload(
        renderer.device(),
        super::super::UploadTarget::of(&view),
        whole,
        &guest,
        false,
        Some((renderer, &mut cache)),
    );
    let upload = upload.unwrap();
    let blocks = match &upload.planes[0].data {
        PlaneData::Astc { source, .. } => source.blocks.len() as u64,
        _ => panic!("converted on the GPU"),
    };
    let buffer = cache
        .slots
        .iter()
        .flatten()
        .find_map(|slot| match &slot.converted {
            Converted::Device { buffer, .. } => Some(buffer.size() as u64),
            Converted::Host(_) => None,
        })
        .unwrap();
    assert!(cache.get(key(1)).is_none());
    assert_eq!(
        cache.resident,
        buffer + blocks,
        "blocks held while unwritten"
    );
    upload.publish(renderer, view.texture()).unwrap();
    renderer
        .with_texture_data(&view, None, <[u8]>::to_vec)
        .unwrap();
    assert!(cache.get(key(1)).is_none());
    assert_eq!(cache.resident, buffer, "blocks released once written");
    assert!(cache.unwritten.is_empty());
    drop(native);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// With a 64 MiB budget and 8 MiB results, the ninth result removes the
/// least recently used one; a result looked up since is kept.
#[test]
fn least_recently_used_results_leave_once_over_the_budget() {
    let mut cache = ConversionCache::new(0);
    let size = MIN_BUDGET / RESULT_BUDGET_SHARE;
    for n in 0..8 {
        cache.insert(key(n), host(size));
    }
    assert!(cache.get(key(0)).is_some());
    cache.insert(key(8), host(size));
    assert!(cache.get(key(1)).is_none(), "least recently used");
    for n in [0, 2, 3, 4, 5, 6, 7, 8] {
        assert!(cache.get(key(n)).is_some(), "result {n}");
    }
    assert_eq!(cache.resident, MIN_BUDGET);
    cache.insert(key(9), host(size + 1));
    assert!(cache.get(key(9)).is_none(), "larger than a result may be");
}
