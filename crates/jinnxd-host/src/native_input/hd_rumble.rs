use jinnxd_common::input::Vibration;
use sdl3::gamepad::Gamepad;
use sdl3_sys::hidapi;
use std::ptr::NonNull;

/// A direct HID handle is independent of SDL's gamepad handle. Both are owned
/// by the same `Device` and closed before SDL shuts down.
pub(super) struct HdRumble {
    handle: HidHandle,
    count: u8,
    last_write: u64,
    usb: bool,
    /// The encoded motor values the controller plays, `None` once stopped.
    playing: Option<[u8; 8]>,
}
enum HidHandle {
    Device(NonNull<hidapi::SDL_hid_device>),
    #[cfg(test)]
    Capture(std::sync::Arc<std::sync::Mutex<Vec<Vec<u8>>>>),
}
#[derive(Default)]
pub(super) struct HdPolicy {
    pub vendor: u16,
    pub product: u16,
}
impl HdPolicy {
    /// Whether the controller takes direct rumble.
    pub(super) fn takes_rumble(&self) -> bool {
        matches!(self.product, 0x2006 | 0x2007 | 0x2008 | 0x2009 | 0x200e)
    }
}
impl HdRumble {
    pub fn open(gamepad: &Gamepad, policy: &mut HdPolicy) -> Option<Self> {
        policy.vendor = gamepad.vendor_id().unwrap_or(0);
        if !matches!(policy.vendor, 0x057e | 0x28de | 0x054c) {
            return None;
        }
        policy.product = gamepad.product_id().unwrap_or(0);
        if !matches!(
            policy.product,
            0x2006
                | 0x2007
                | 0x2008
                | 0x2009
                | 0x200e
                | 0x2066
                | 0x2067
                | 0x2068
                | 0x2069
                | 0x2073
                | 0x11ff
                | 0x1205
                | 0x1106
                | 0x0ce6
        ) {
            return None;
        }
        // A serial parsed as a nonzero i32 skips direct HID access and uses
        // ordinary rumble. Other serials open without a serial filter.
        if gamepad
            .serial_number()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .is_some_and(|s| s != 0)
        {
            return None;
        }
        let handle = NonNull::new(unsafe {
            hidapi::SDL_hid_open(policy.vendor, policy.product, std::ptr::null())
        })?;
        let info = unsafe { hidapi::SDL_hid_get_device_info(handle.as_ptr()) };
        let usb = !info.is_null() && unsafe { (*info).bus_type == hidapi::SDL_hid_bus_type::USB };
        let mut owner = Self {
            handle: HidHandle::Device(handle),
            count: 0,
            last_write: 0,
            usb,
            playing: None,
        };
        if policy.vendor == 0x057e && matches!(policy.product, 0x2009 | 0x200e) {
            let mut init = [0; 64];
            init[0] = 0x80;
            init[1] = 0x05;
            // Serialize device initialization with SDL joystick access.
            unsafe {
                sdl3_sys::joystick::SDL_LockJoysticks();
            }
            owner.write(&init);
            unsafe {
                sdl3_sys::joystick::SDL_UnlockJoysticks();
            }
        }
        Some(owner)
    }
    /// Plays `pair` on a controller that takes direct rumble; false when the
    /// write failed. A change inside the controller's
    /// packet period is not written; the next update's call writes the value
    /// current then.
    pub fn rumble(&mut self, pair: [Vibration; 2], policy: &HdPolicy) -> bool {
        self.rumble_at(pair, policy, sdl3::timer::ticks())
    }
    fn rumble_at(&mut self, pair: [Vibration; 2], policy: &HdPolicy, now: u64) -> bool {
        let mut motors = [0; 8];
        for (bytes, value) in motors.chunks_exact_mut(4).zip(pair) {
            bytes.copy_from_slice(&encode(value));
        }
        if self.playing == Some(motors) {
            return true;
        }
        let poll = if policy.vendor == 0x057e {
            if policy.product == 0x2009 && self.usb {
                8
            } else {
                16
            }
        } else {
            0
        };
        if now.wrapping_sub(self.last_write) <= poll {
            return true;
        }
        let written = self.write_motors(motors, now);
        if written {
            self.playing = Some(motors);
        }
        written
    }
    /// Retirement must bypass ordinary packet throttling. Nintendo's standard
    /// neutral motor encoding is also used by SDL's Switch HIDAPI backend.
    pub(super) fn stop(&mut self) {
        const NEUTRAL: [u8; 8] = [0x00, 0x01, 0x40, 0x40, 0x00, 0x01, 0x40, 0x40];
        if self.playing.is_some() && self.write_motors(NEUTRAL, sdl3::timer::ticks()) {
            self.playing = None;
        }
    }
    fn write_motors(&mut self, motors: [u8; 8], now: u64) -> bool {
        let mut packet = [0; 10];
        packet[0] = 0x10;
        packet[1] = self.count & 15;
        packet[2..].copy_from_slice(&motors);
        self.count = (self.count + 1) & 15;
        let written = self.write(&packet);
        if written {
            self.last_write = now;
        }
        written
    }
    fn write(&mut self, bytes: &[u8]) -> bool {
        match &self.handle {
            HidHandle::Device(handle) => {
                // The handle and slice stay valid for the synchronous native write.
                unsafe { hidapi::SDL_hid_write(handle.as_ptr(), bytes.as_ptr(), bytes.len()) >= 0 }
            }
            #[cfg(test)]
            HidHandle::Capture(writes) => {
                writes.lock().unwrap().push(bytes.to_vec());
                true
            }
        }
    }
}
impl Drop for HdRumble {
    fn drop(&mut self) {
        match &self.handle {
            HidHandle::Device(handle) => unsafe {
                hidapi::SDL_hid_close(handle.as_ptr());
            },
            #[cfg(test)]
            HidHandle::Capture(_) => {}
        }
    }
}

fn amplitude(raw: f32, low: bool) -> i32 {
    let encoded = if raw > 0. && raw < 0.012 {
        1.
    } else if (0.012..0.112).contains(&raw) {
        4. * f64::from(raw * 110.).log2()
    } else if (0.112..0.225).contains(&raw) {
        16. * f64::from(raw * 17.).log2()
    } else if (0.225..=1.).contains(&raw) {
        32. * f64::from(raw * 8.7).log2()
    } else {
        0.
    };
    let encoded = (encoded / 2. + if low { 64. } else { 0. })
        .round_ties_even()
        .clamp(0., 100.2867);
    if low {
        encoded.round_ties_even() as i32
    } else {
        encoded as i32
    }
}
fn encode(value: Vibration) -> [u8; 4] {
    let low_amp = amplitude(value.amplitude_low, true);
    let low_freq = (32. * f64::from(value.frequency_low * 0.1).log2() - 64.)
        .clamp(f64::from(81.75177f32), f64::from(1_252.572_3_f32)) as i32
        + (low_amp >> 8);
    let high_freq = (32. * f64::from(value.frequency_high * 0.1).log2() - 96.)
        .clamp(f64::from(81.75177f32), f64::from(1_252.572_3_f32)) as i32;
    let high_amp = amplitude(value.amplitude_high, false) + (high_freq >> 8);
    [
        low_freq as u8,
        high_amp as u8,
        high_freq as u8,
        low_amp as u8,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hd_packet_period_delays_rumble_but_not_its_stop() {
        let writes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut hd = HdRumble {
            handle: HidHandle::Capture(writes.clone()),
            count: 15,
            last_write: 5_000,
            usb: false,
            playing: None,
        };
        let policy = HdPolicy {
            vendor: 0x057e,
            product: 0x2009,
        };
        let active = Vibration {
            amplitude_low: 0.8,
            amplitude_high: 0.6,
            ..Vibration::NEUTRAL
        };
        assert!(hd.rumble_at([active; 2], &policy, 5_000));
        assert!(
            writes.lock().unwrap().is_empty(),
            "ordinary packets remain rate limited"
        );
        // The next update writes the value the period held back, once.
        assert!(hd.rumble_at([active; 2], &policy, 5_017));
        assert!(hd.rumble_at([active; 2], &policy, 5_034));
        assert_eq!(writes.lock().unwrap().len(), 1);
        hd.stop();
        assert_eq!(writes.lock().unwrap().len(), 2);
        let silence = writes.lock().unwrap().last().unwrap().clone();
        assert_eq!(silence[0], 0x10);
        assert_eq!(&silence[2..6], &[0x00, 0x01, 0x40, 0x40]);
        assert_eq!(&silence[6..], &[0x00, 0x01, 0x40, 0x40]);
        assert!(hd.rumble_at([active; 2], &policy, hd.last_write.wrapping_add(17)));
        assert_ne!(&writes.lock().unwrap().last().unwrap()[2..], &silence[2..]);
    }
}
