#![cfg(feature = "test-support")]
use jinnxd_host::input::{Keycode, Scancode};
use jinnxd_host::{
    Options,
    native_input::{InputConfiguration, NativeInput},
    test_support,
};
use jinnxd_kernel::{MemoryPages, Permission, SharedMemory};
use jinnxd_services::hid::{Device, HidState};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
fn keyboard(state: &HidState) -> (u64, u64) {
    let mut index = [0; 8];
    state
        .shared_memory
        .pages()
        .read(0x3810, &mut index)
        .unwrap();
    let index = u64::from_le_bytes(index);
    let mut sample = [0; 0x30];
    state
        .shared_memory
        .pages()
        .read(0x3828 + index * 0x38, &mut sample)
        .unwrap();
    (
        u64::from_le_bytes(sample[..8].try_into().unwrap()),
        u64::from_le_bytes(sample[16..24].try_into().unwrap()),
    )
}
fn await_keys(state: &HidState, expected: u64) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while keyboard(state).1 != expected {
        assert!(
            Instant::now() < deadline,
            "HID keyboard publication timeout: expected {expected:#x}, observed {:?}",
            keyboard(state)
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}
#[test]
#[ignore = "requires native Vulkan presentation, SDL3 and a window system"]
fn window_events_publish_real_hid_and_release_before_teardown() {
    let memory = |size| {
        Arc::new(SharedMemory::new(
            MemoryPages::new(size).unwrap(),
            0,
            Permission::None,
            Permission::Read,
        ))
    };
    let kernel = jinnxd_kernel::ProcessRegistry::configured(
        Default::default(),
        jinnxd_kernel::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
    )
    .unwrap()
    .kernel
    .scheduler
    .clone();
    let hid = HidState::new(&kernel.wake_handle(), memory(0x40000), memory(0x8000)).unwrap();
    hid.activate(Device::Keyboard).unwrap();
    let input = NativeInput::open(
        hid.clone(),
        InputConfiguration {
            enable_keyboard: true,
            ..Default::default()
        },
    )
    .unwrap();
    let observe = hid.clone();
    test_support::run_with_delivery(
        Options {
            width: 64,
            height: 64,
            validation: true,
            ..Default::default()
        },
        test_support::Settings::default(),
        input,
        move |control, notices| {
            loop {
                if matches!(
                    notices.recv_timeout(Duration::from_secs(20)).unwrap(),
                    test_support::Notice::Presented
                ) {
                    break;
                }
            }
            control.focus(true);
            control.key_with_layout(Scancode::Z, Keycode::X, true);
            await_keys(&observe, 1 << 0x1b);
            control.focus(false);
            await_keys(&observe, 0);
            control.focus(true);
            control.key_with_layout(Scancode::Z, Keycode::X, false);
            control.key_with_layout(Scancode::Z, Keycode::X, true);
            await_keys(&observe, 1 << 0x1b);
            control.stop();
        },
    )
    .unwrap();
    let (samples, keys) = keyboard(&hid);
    assert!(samples > 0);
    assert_eq!(
        keys, 0,
        "the retained HID sink receives releases before teardown"
    );
}
