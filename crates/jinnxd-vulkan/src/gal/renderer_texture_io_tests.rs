//! Texture actions on the render thread meeting textures that a guest
//! thread creates and releases while the action runs.
use super::*;

const RED: [u8; 4] = [255, 0, 0, 255];

fn texture_info(extent: [u32; 2]) -> crate::gal::TextureInfo {
    crate::gal::TextureInfo {
        image: graphics::ImageInfo::color(extent),
        format: crate::Format::R8G8B8A8Unorm,
        samples: 1,
    }
}
fn color_texture(renderer: &ThreadedRenderer, extent: [u32; 2]) -> crate::gal::Texture {
    renderer
        .create_texture_with_view_formats(texture_info(extent), &[], false)
        .unwrap()
}
fn full_view() -> graphics::ViewInfo {
    graphics::ViewInfo {
        kind: vk::ImageViewType::TYPE_2D,
        aspect: vk::ImageAspectFlags::COLOR,
        mips: 0..1,
        layers: 0..1,
        components: vk::ComponentMapping::default(),
    }
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn texture_action_uses_guest_texture_before_queued_install() {
    with_gpu_thread(|producer| {
        let source = producer
            .create_texture_view_with_format(
                color_texture(producer, [2, 1]),
                full_view(),
                crate::Format::R8G8B8A8Unorm,
            )
            .unwrap();
        producer
            .set_texture_data(source.id(), RED.repeat(2).into())
            .unwrap();
        let guest = producer.clone();
        let copied = producer
            .texture_io_action(move |io| {
                // The guest thread's installs queue behind this action.
                let destination = std::thread::spawn(move || {
                    guest
                        .create_background_texture_full_view(
                            color_texture(&guest, [4, 1]),
                            full_view(),
                            crate::Format::R8G8B8A8Unorm,
                        )
                        .unwrap()
                })
                .join()
                .unwrap();
                io.copy_texture_scaled(
                    &source,
                    &destination,
                    [[0, 0], [2, 1]],
                    [[0, 0], [4, 1]],
                    false,
                )
                .map_err(Arc::new)
                .and_then(|()| io.with_texture_data(&destination, None, <[u8]>::to_vec))
            })
            .unwrap();
        assert_eq!(copied.unwrap(), RED.repeat(4));
    });
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn action_created_texture_outlives_queued_guest_release() {
    with_gpu_thread(|producer| {
        let guest = producer.clone();
        let texture = producer
            .texture_io_action(move |io| {
                // The guest texture's install and deletion queue behind this
                // action.
                std::thread::spawn(move || drop(color_texture(&guest, [2, 1])))
                    .join()
                    .unwrap();
                io.create_texture_with_view_formats(texture_info([2, 1]), &[], false)
            })
            .unwrap()
            .unwrap();
        let view = producer.create_texture_view(texture, full_view()).unwrap();
        producer
            .set_texture_data(view.id(), RED.repeat(2).into())
            .unwrap();
        producer
            .with_texture_data(&view, None, |bytes| assert_eq!(bytes, RED.repeat(2)))
            .unwrap();
    });
}
