//! Device choice for unit tests whose subject needs a device capability.
use crate::{Device, DeviceSettings, Instance, Queue, capabilities::Capabilities};
use std::sync::Arc;

/// The preferred headless device when it has `capability`, else the first
/// other device that does. A driver can lack a capability its hardware has:
/// RADV in Mesa 25.0 offers sparse binding only on a queue family of its own,
/// so jinnxd's sparse buffers are unavailable there.
///
/// # Panics
/// When no device has `capability`.
pub(crate) fn headless_with(
    instance: &Arc<Instance>,
    capability: impl Fn(&Capabilities) -> bool,
) -> (Arc<Device>, Queue) {
    let preferred = Device::headless(instance).unwrap();
    if capability(preferred.0.capabilities()) {
        return preferred;
    }
    let preferred_id = preferred.0.id().to_owned();
    drop(preferred);
    Device::headless_devices(instance, DeviceSettings::default())
        .unwrap()
        .into_iter()
        .filter(|device| device.unavailable.is_none() && device.id != preferred_id)
        .map(|device| {
            Device::headless_with_target(instance, DeviceSettings::default(), &device.id).unwrap()
        })
        .find(|(device, _)| capability(device.capabilities()))
        .expect("a headless device with the capability")
}
