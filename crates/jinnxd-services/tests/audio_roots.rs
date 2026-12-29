#[path = "support/audio_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
use jinnxd_audio::renderer::{DeviceChannels, RendererPlatform};
use jinnxd_ipc::DispatchOutcome;
use jinnxd_memory::GuestMemory;
use jinnxd_services::audio::{device_service::AudioDeviceRegistry, snoop::AudioSnoopManager};
use receiver_fixture::{Receiver, session};
use std::sync::Arc;
fn device_name(receiver: &mut Receiver, name: &str) -> u64 {
    let address = receiver.heap + 0x4000;
    let mut bytes = [0; 256];
    bytes[..name.len()].copy_from_slice(name.as_bytes());
    receiver.memory.write(address, &bytes).unwrap();
    address
}
#[test]
fn virtual_devices_filter_usb_and_isolate_applet_volumes() {
    let mut receiver = Receiver::new();
    let registry = AudioDeviceRegistry::new(DeviceChannels::Surround, RendererPlatform::Switch);
    let mut old = session(
        registry
            .service(&receiver.server, 1, u32::from_le_bytes(*b"REV1"))
            .unwrap(),
    );
    let mut new = session(
        registry
            .service(&receiver.server, 1, u32::from_le_bytes(*b"REV4"))
            .unwrap(),
    );
    let mut other = session(
        registry
            .service(&receiver.server, 2, u32::from_le_bytes(*b"REV4"))
            .unwrap(),
    );
    let names = receiver.heap + 0x5000;
    let reply = receiver.call(&mut old, 0, &[], &[], &[], &[(names, 5 * 256)]);
    assert_eq!(reply.data, 4u32.to_le_bytes());
    let mut bytes = [0; 5 * 256];
    receiver.memory.read(names, &mut bytes).unwrap();
    assert_eq!(&bytes[512..525], b"AudioTvOutput");
    let usb = device_name(&mut receiver, "AudioUsbDeviceOutput");
    assert_eq!(
        receiver
            .call(&mut old, 1, &0.25f32.to_le_bytes(), &[], &[(usb, 256)], &[])
            .result,
        0
    );
    assert_eq!(
        receiver
            .call(&mut old, 2, &[], &[], &[(usb, 256)], &[])
            .data,
        0.0f32.to_le_bytes()
    );
    let jack = device_name(&mut receiver, "AudioStereoJackOutput");
    assert_eq!(
        receiver
            .call(&mut new, 2, &[], &[], &[(jack, 256)], &[])
            .data,
        0.25f32.to_le_bytes()
    );
    assert_eq!(
        receiver
            .call(&mut other, 2, &[], &[], &[(jack, 256)], &[])
            .data,
        0.0f32.to_le_bytes()
    );
    assert_eq!(
        receiver.call(&mut new, 5, &[], &[], &[], &[]).data,
        6u32.to_le_bytes()
    );
    let event = receiver.call(&mut new, 4, &[], &[], &[], &[]).copy_handles[0];
    assert!(
        !receiver
            .server
            .readable_event_from_handle(event)
            .unwrap()
            .is_signaled()
    );
    let unimplemented = receiver.call(&mut new, 15, &0u64.to_le_bytes(), &[], &[], &[]);
    assert_eq!(unimplemented.result, 153 | (513 << 9));
    assert!(unimplemented.copy_handles.is_empty());
}
/// Mario Kart World ends when `IsAudioDeviceOutputVolumeAutoTuneEnabled`
/// fails, so the Switch 2 server answers commands 15 to 20.
#[test]
fn switch2_devices_serve_notifications_and_auto_tune() {
    let mut receiver = Receiver::new();
    let registry = AudioDeviceRegistry::new(DeviceChannels::Stereo, RendererPlatform::Switch2);
    let mut device = session(
        registry
            .service(&receiver.server, 1, u32::from_le_bytes(*b"REv5"))
            .unwrap(),
    );
    let notification = receiver.call(&mut device, 17, &0u64.to_le_bytes(), &[], &[], &[]);
    assert_eq!(notification.result, 0);
    assert!(
        !receiver
            .server
            .readable_event_from_handle(notification.copy_handles[0])
            .unwrap()
            .is_signaled()
    );
    let release = receiver.call(&mut device, 18, &0u64.to_le_bytes(), &[], &[], &[]);
    assert_eq!(release.result, 0);
    assert_eq!(receiver.call(&mut device, 20, &[], &[], &[], &[]).data, [0]);
    assert_eq!(
        receiver.call(&mut device, 19, &[1], &[], &[], &[]).result,
        0
    );
    assert_eq!(receiver.call(&mut device, 20, &[], &[], &[], &[]).data, [1]);
}
#[test]
fn snoop_selects_firmware_commands_and_retains_parameter_faults() {
    let mut receiver = Receiver::new();
    let mut old = session(Arc::new(AudioSnoopManager::new(16)));
    assert!(
        receiver
            .call(&mut old, 0, &[], &[], &[], &[])
            .data
            .is_empty()
    );
    assert_eq!(receiver.call(&mut old, 6, &[], &[], &[], &[]).data, [0; 4]);
    let mut new = session(Arc::new(AudioSnoopManager::new(20)));
    assert_eq!(receiver.call(&mut new, 0, &[], &[], &[], &[]).data, [0; 4]);
    let address = receiver.heap + 0x5000;
    assert!(matches!(
        receiver.dispatch(&mut new, 3, &[], &[], &[], &[(address, 256)]),
        DispatchOutcome::Fault(_)
    ));
    receiver.memory.write(address, &[7; 3]).unwrap();
    assert_eq!(
        receiver
            .call(&mut new, 2, &[], &[], &[(address, 3)], &[])
            .result,
        0
    );
    let target = receiver.heap + 0x6000;
    receiver.call(&mut new, 3, &[], &[], &[], &[(target, 256)]);
    let mut actual = [0; 256];
    receiver.memory.read(target, &mut actual).unwrap();
    assert_eq!(&actual[..3], [7; 3]);
    assert_eq!(&actual[3..], [0; 253]);
    assert!(matches!(
        receiver.dispatch(&mut new, 2, &[], &[], &[(address, 257)], &[]),
        DispatchOutcome::Fault(_)
    ));
}
