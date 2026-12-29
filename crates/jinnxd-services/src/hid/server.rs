use super::*;
use crate::application::wire;
use jinnxd_content::GuestTarget;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};

struct Controls {
    fusion_enabled: bool,
    fusion: [f32; 2],
    accelerometer: [f32; 2],
    accelerometer_mode: u32,
    gyro_mode: u32,
    passthrough: bool,
    handheld_mode: u64,
    home_protection: bool,
    vibration_permitted: bool,
    seven_axis_strength: f32,
    usb_controller: bool,
    communication_mode: u64,
    xpad_handle: u32,
    /// The pointer range `InitializeNmouse` or `SetNmousePointerRanges`
    /// set last; none before the first.
    nmouse_pointer_ranges: Option<[i32; 2]>,
}
pub struct HidServer {
    hid: Arc<HidState>,
    /// Switch 2 guests also get commands 213 (`SendVibrationValueInMode`), 214
    /// (`SendVibrationValuesInMode`), 220 (`IsOunceVibrationDeviceMounted`),
    /// 3110..=3113 (`Jcms`), and 3130..=3143 (`Nmouse`).
    target: GuestTarget,
    controls: Mutex<Controls>,
    xpad: (ReadableEvent, WritableEvent),
    palma: (ReadableEvent, WritableEvent),
}
impl HidServer {
    pub fn new(hid: Arc<HidState>, target: GuestTarget) -> Self {
        let xpad = event_pair(&hid.wake);
        xpad.1.signal();
        Self {
            hid: hid.clone(),
            target,
            xpad,
            palma: event_pair(&hid.wake),
            controls: Mutex::new(Controls {
                fusion_enabled: false,
                fusion: [0.; 2],
                accelerometer: [0.; 2],
                accelerometer_mode: 0,
                gyro_mode: 1,
                passthrough: false,
                handheld_mode: 0,
                home_protection: false,
                vibration_permitted: true,
                seven_axis_strength: 0.,
                usb_controller: false,
                communication_mode: 0,
                xpad_handle: 0,
                nmouse_pointer_ranges: None,
            }),
        }
    }
    fn run(
        &self,
        c: &mut RequestContext<'_>,
        reply: &mut ServiceReply,
    ) -> Result<(), ServiceFault> {
        if matches!(c.command_id, 92 | 100 | 101) && c.message.special_header_word().is_none() {
            return Err(wire::native("HID command has no handle descriptor"));
        }
        let minimum = minimum_input(c.command_id, self.target)
            .ok_or_else(|| wire::native("unknown HID command"))?;
        // These setters assign before reading their trailing arguments.
        let partial_setter = matches!(
            c.command_id,
            69 | 70 | 73 | 76 | 79 | 84 | 132 | 204 | 308 | 401 | 1000
        );
        if !partial_setter {
            require(c, minimum)?;
        }
        match c.command_id {
            0 => reply.objects.push(Some(Arc::new(AppletResource {
                memory: self.hid.shared_memory.clone(),
                handle: Mutex::new(0),
            }))),
            1 | 11 | 21 | 26 | 31 => {
                let device = match c.command_id {
                    1 => Device::DebugPad,
                    11 => Device::Touch,
                    21 => Device::Mouse,
                    26 => Device::DebugMouse,
                    _ => Device::Keyboard,
                };
                self.hid.activate(device).map_err(native)?;
            }
            40 => {
                let handle = crate::receiving_host(c.host)?
                    .export_readable_event(&self.xpad.0)
                    .map_err(|_| wire::native("handle allocation failed"))?;
                self.controls.lock().unwrap().xpad_handle = handle;
                reply.copy_handles.push(handle);
            }
            41 => {
                let handle = self.controls.lock().unwrap().xpad_handle;
                // Ignore the close result and keep the saved handle.
                let _ = crate::receiving_host(c.host)?.close_handle(handle);
            }
            55 | 59 | 208 | 503 => reply.data.extend_from_slice(&0u64.to_le_bytes()),
            58 | 62 | 65 => reply.copy_handles.push(0),
            68 => reply
                .data
                .push(self.controls.lock().unwrap().fusion_enabled as u8),
            69 => self.controls.lock().unwrap().fusion_enabled = u32_at(c, 0)? != 0,
            70 | 73 => {
                let values = [u32_at(c, 8)? as i32 as f32, u32_at(c, 12)? as i32 as f32];
                let mut controls = self.controls.lock().unwrap();
                // Setters read integers then convert to the float fields.
                if c.command_id == 70 {
                    controls.fusion = values;
                } else {
                    controls.accelerometer = values;
                }
            }
            71 | 74 => {
                let controls = self.controls.lock().unwrap();
                let values = if c.command_id == 71 {
                    controls.fusion
                } else {
                    controls.accelerometer
                };
                for value in values {
                    reply.data.extend_from_slice(&value.to_le_bytes());
                }
            }
            72 => self.controls.lock().unwrap().fusion = [0.; 2],
            75 => self.controls.lock().unwrap().accelerometer = [0.; 2],
            76 => self.controls.lock().unwrap().accelerometer_mode = u32_at(c, 8)?,
            77 => reply.data.extend_from_slice(
                &self
                    .controls
                    .lock()
                    .unwrap()
                    .accelerometer_mode
                    .to_le_bytes(),
            ),
            78 => self.controls.lock().unwrap().accelerometer_mode = 0,
            79 => self.controls.lock().unwrap().gyro_mode = u32_at(c, 4)?,
            80 => reply
                .data
                .extend_from_slice(&self.controls.lock().unwrap().gyro_mode.to_le_bytes()),
            81 => self.controls.lock().unwrap().gyro_mode = 1,
            82 => {
                // This query uses player slot zero.
                let state = self.hid.state.lock().unwrap();
                reply
                    .data
                    .push(npad::at_rest(&self.hid, state.styles[0], 0).map_err(native)? as u8);
            }
            83 => reply.data.push(0),
            84 => self.controls.lock().unwrap().passthrough = u32_at(c, 0)? != 0,
            85 => reply
                .data
                .push(self.controls.lock().unwrap().passthrough as u8),
            100 => self.hid.state.lock().unwrap().supported_styles = u32_at(c, 0)?,
            101 => reply.data.extend_from_slice(
                &self
                    .hid
                    .state
                    .lock()
                    .unwrap()
                    .supported_styles
                    .to_le_bytes(),
            ),
            102 => {
                let range = wire::pointer(c, 0)?;
                let bytes = wire::read(c, range)?;
                let mut state = self.hid.state.lock().unwrap();
                state.supported_players.fill(false);
                let ids: Vec<_> = bytes
                    .chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                    .collect();
                for &id in &ids {
                    if let Some(player) = player_index(id).filter(|&player| player < 9) {
                        state.supported_players[player] = true;
                    }
                }
                crate::stub!(
                    class "ServiceHid",
                    "SetSupportedNpadIdType",
                    message "{} Players: {}",
                    ids.len(),
                    ids.iter().map(|&id| npad_id_name(id)).collect::<Vec<_>>().join(",")
                );
            }
            103 | 109 => self.hid.activate_npads().map_err(native)?,
            106 => {
                let player = player_index(u32_at(c, 0)?)
                    .filter(|&player| player < 9)
                    .ok_or_else(|| wire::native("invalid style event player"))?;
                let pair = &self.hid.style_events[player];
                let handle = crate::receiving_host(c.host)?
                    .export_readable_event(&pair.0)
                    .map_err(|_| wire::native("handle allocation failed"))?;
                pair.1.signal();
                reply.copy_handles.push(handle);
            }
            108 => {
                let id = u32_at(c, 0)?;
                let pattern: u64 = match id {
                    0 => 1,
                    1 => 3,
                    2 => 7,
                    3 => 15,
                    4 => 9,
                    5 => 5,
                    6 => 13,
                    7 => 6,
                    16 | 32 => 0,
                    _ => return Err(wire::native("invalid LED player")),
                };
                reply.data.extend_from_slice(&pattern.to_le_bytes());
            }
            120 => {
                let value = wire::input_u64(c, 8)?;
                if value > 1 {
                    return Err(wire::native("invalid Joy-Con hold type"));
                }
                self.hid.set_joy_hold(value);
            }
            121 => reply
                .data
                .extend_from_slice(&self.hid.joy_hold().to_le_bytes()),
            122 | 123 | 124 | 133 => {
                if let Some(player) = player_index(u32_at(c, 0)?) {
                    let _state = self.hid.state.lock().unwrap();
                    let value = u32::from(c.command_id != 124);
                    self.hid
                        .shared_memory
                        .pages()
                        .write(0x9a04 + player as u64 * 0x5000, &value.to_le_bytes())
                        .map_err(native)?;
                }
                // Destination assignment produces no output; merging is unimplemented.
            }
            128 => self.controls.lock().unwrap().handheld_mode = wire::input_u64(c, 8)?,
            129 => reply
                .data
                .extend_from_slice(&self.controls.lock().unwrap().handheld_mode.to_le_bytes()),
            131 => reply
                .data
                .push(self.controls.lock().unwrap().home_protection as u8),
            132 => self.controls.lock().unwrap().home_protection = wire::input::<1>(c, 0)?[0] != 0,
            200 => {
                let handle = wire::input::<4>(c, 0)?;
                if handle_player(&handle).is_none() {
                    reply.result = (123 << 9) | 202;
                    return Ok(());
                }
                if handle[2] > 1 {
                    reply.result = (124 << 9) | 202;
                    return Ok(());
                }
                let kind: u32 = match handle[0] {
                    3..=7 | 32 | 33 => 1,
                    8 => 2,
                    _ => 0,
                };
                let position: u32 = if kind == 1 {
                    u32::from(handle[2]) + 1
                } else {
                    0
                };
                reply.data.extend_from_slice(&kind.to_le_bytes());
                reply.data.extend_from_slice(&position.to_le_bytes());
            }
            // 213, `SendVibrationValueInMode`, is 201 with a leading u16
            // vibration mode (padded to 4 bytes), which the SDK sets to 2 and
            // the value does not depend on.
            201 | 213 => {
                let offset = if c.command_id == 213 { 4 } else { 0 };
                let handle = wire::input::<4>(c, offset)?;
                self.set_vibration(&handle, vibration(c.data, offset + 4)?);
            }
            202 => {
                let handle = wire::input::<4>(c, 0)?;
                let value = handle_player(&handle)
                    .and_then(|player| {
                        let pair = self.hid.vibration(player);
                        pair.get(usize::from(handle[2])).copied()
                    })
                    .unwrap_or(Vibration::NEUTRAL);
                for value in [
                    value.amplitude_low,
                    value.frequency_low,
                    value.amplitude_high,
                    value.frequency_high,
                ] {
                    reply.data.extend_from_slice(&value.to_le_bytes());
                }
            }
            203 => reply.objects.push(Some(Arc::new(ActiveVibrationList))),
            204 => {
                self.controls.lock().unwrap().vibration_permitted = wire::input::<1>(c, 0)?[0] != 0
            }
            205 => reply
                .data
                .push(self.controls.lock().unwrap().vibration_permitted as u8),
            // 214, `SendVibrationValuesInMode`, is 206 with a leading u16
            // vibration mode, which the 19.3.3 SDK sets to 2 and the values
            // do not depend on.
            206 | 214 => self.vibrations(c)?,
            211 | 402 | 403 => reply.data.push(1),
            // 220, `IsOunceVibrationDeviceMounted`, asks for the vibration
            // device of a Switch 2 controller. A Switch 2 guest's controllers
            // count as such.
            220 => {
                let handle = wire::input::<4>(c, 0)?;
                let mounted = handle_player(&handle)
                    .is_some_and(|player| self.hid.has_vibration_device(player, handle[2]));
                reply.data.push(u8::from(mounted));
            }
            308 => {
                self.controls.lock().unwrap().seven_axis_strength = f32::from_bits(u32_at(c, 0)?)
            }
            309 => reply.data.extend_from_slice(
                &self
                    .controls
                    .lock()
                    .unwrap()
                    .seven_axis_strength
                    .to_le_bytes(),
            ),
            400 => reply
                .data
                .push(self.controls.lock().unwrap().usb_controller as u8),
            401 => self.controls.lock().unwrap().usb_controller = wire::input::<1>(c, 0)?[0] != 0,
            404 => reply.data.extend_from_slice(&[1, 1]),
            405 => reply.data.push(0),
            406 => reply.data.extend_from_slice(&[0, 0]),
            500 => reply.data.extend_from_slice(&0u32.to_le_bytes()),
            501 | 504 | 505 | 507 | 510 => self.palma.1.signal(),
            502 => reply.copy_handles.push(
                crate::receiving_host(c.host)?
                    .export_readable_event(&self.palma.0)
                    .map_err(|_| wire::native("handle allocation failed"))?,
            ),
            1000 => self.controls.lock().unwrap().communication_mode = wire::input_u64(c, 0)?,
            1001 => reply.data.extend_from_slice(
                &self
                    .controls
                    .lock()
                    .unwrap()
                    .communication_mode
                    .to_le_bytes(),
            ),
            3110 | 3130 | 3139 => {
                let pointer_range = if c.command_id != 3110 {
                    Some([u32_at(c, 4)? as i32, u32_at(c, 8)? as i32])
                } else {
                    None
                };
                let handle = c
                    .message
                    .copy_handles()
                    .next()
                    .ok_or_else(|| wire::native("transfer memory handle missing"))?;
                let receiving = crate::receiving_host(c.host)?;
                let write_result = match receiving.transfer_memory_from_handle(handle) {
                    Some(memory) => {
                        // The client reads ring headers and sample counts from this transfer memory;
                        // zero bytes read as empty rings, whatever the client's allocator left there.
                        memory
                            .write(0, &vec![0; memory.size() as usize])
                            .map_err(|error| ServiceFault::Native(Box::new(error)))
                    }
                    None => Err(wire::native("copy handle is not a transfer memory")),
                };
                let close_result = receiving.close_handle(handle);
                write_result?;
                close_result?;
                if let Some(range) = pointer_range {
                    self.controls.lock().unwrap().nmouse_pointer_ranges = Some(range);
                }
            }
            3132 => {
                let width = u32_at(c, 0)? as i32;
                let height = u32_at(c, 4)? as i32;
                self.controls.lock().unwrap().nmouse_pointer_ranges = Some([width, height]);
            }
            3133 => {
                let [width, height] = self
                    .controls
                    .lock()
                    .unwrap()
                    .nmouse_pointer_ranges
                    .ok_or_else(|| {
                        wire::native("GetNmousePointerRanges before InitializeNmouse")
                    })?;
                reply.data.extend_from_slice(&width.to_le_bytes());
                reply.data.extend_from_slice(&height.to_le_bytes());
            }
            // These registered commands are stubs with no output or effect.
            _ => {}
        }
        if partial_setter {
            require(c, minimum)?;
        }
        self.log_stub(c);
        Ok(())
    }
    /// Logs each stubbed command with arguments at sequential request offsets
    /// and the current control state.
    /// Arguments are read infallibly, so logging never changes the result.
    fn log_stub(&self, c: &RequestContext<'_>) {
        if !log::log_enabled!(target: "Stub::ServiceHid", log::Level::Warn) {
            return;
        }
        let i32_at = |offset: usize| i32::from_le_bytes(crate::data_at(c.data, offset));
        let u32_at = |offset: usize| u32::from_le_bytes(crate::data_at(c.data, offset));
        let i64_at = |offset: usize| i64::from_le_bytes(crate::data_at(c.data, offset));
        let u64_at = |offset: usize| u64::from_le_bytes(crate::data_at(c.data, offset));
        let aruid = i64_at;
        // Use zero when no PID descriptor was supplied.
        let pid = c.message.pid().unwrap_or(0);
        let controls = self.controls.lock().unwrap();
        let gyro_mode = || match controls.gyro_mode {
            0 => "Loose".to_owned(),
            1 => "Standard".to_owned(),
            2 => "Tight".to_owned(),
            other => (other as i32).to_string(),
        };
        let handheld_mode = || match controls.handheld_mode as i32 {
            0 => "Dual".to_owned(),
            1 => "Single".to_owned(),
            2 => "None".to_owned(),
            other => other.to_string(),
        };
        let [revise_power, revise_range] = controls.fusion;
        let [accelerometer_x, accelerometer_y] = controls.accelerometer;
        let id = c.command_id;
        match id {
            1 | 11 | 21 | 26 | 31 | 104 | 126 | 127 | 209 | 300 | 303 | 304 | 305 | 307 | 310 => {
                crate::stub!(
                    class "ServiceHid",
                    match id {
                        1 => "ActivateDebugPad",
                        11 => "ActivateTouchScreen",
                        21 => "ActivateMouse",
                        26 => "ActivateDebugMouse",
                        31 => "ActivateKeyboard",
                        104 => "DeactivateNpad",
                        126 => "StartLrAssignmentMode",
                        127 => "StopLrAssignmentMode",
                        209 => "BeginPermitVibrationSession",
                        300 => "ActivateConsoleSixAxisSensor",
                        303 => "ActivateSevenSixAxisSensor",
                        304 => "StartSevenSixAxisSensor",
                        305 => "StopSevenSixAxisSensor",
                        307 => "FinalizeSevenSixAxisSensor",
                        _ => "ResetSevenSixAxisSensorTimestamp",
                    },
                    "appletResourceUserId" = aruid(0)
                )
            }
            32 => {
                crate::stub!(class "ServiceHid", "SendKeyboardLockKeyEvent", "flags" = u32_at(0))
            }
            40 | 41 => crate::stub!(
                class "ServiceHid",
                if id == 40 { "AcquireXpadIdEventHandle" } else { "ReleaseXpadIdEventHandle" },
                "xpadId" = i64_at(0)
            ),
            51 => crate::stub!(
                class "ServiceHid",
                "ActivateXpad",
                "appletResourceUserId" = aruid(4),
                "basicXpadId" = i32_at(0)
            ),
            55 | 59 | 210 => crate::stub!(
                class "ServiceHid",
                match id {
                    55 => "GetXpadIds",
                    59 => "GetJoyXpadIds",
                    _ => "EndPermitVibrationSession",
                }
            ),
            56 | 58 | 63 | 64 | 65 => crate::stub!(
                class "ServiceHid",
                match id {
                    56 => "ActivateJoyXpad",
                    58 => "GetJoyXpadLifoHandle",
                    63 => "ActivateJoySixAxisSensor",
                    64 => "DeactivateJoySixAxisSensor",
                    _ => "GetJoySixAxisSensorLifoHandle",
                },
                "joyXpadId" = i32_at(0)
            ),
            60..=62 => crate::stub!(
                class "ServiceHid",
                match id {
                    60 => "ActivateSixAxisSensor",
                    61 => "DeactivateSixAxisSensor",
                    _ => "GetSixAxisSensorLifoHandle",
                },
                "basicXpadId" = i32_at(0)
            ),
            66 | 67 | 85 | 87 | 88 => crate::stub!(
                class "ServiceHid",
                match id {
                    66 => "StartSixAxisSensor",
                    67 => "StopSixAxisSensor",
                    85 => "IsSixAxisSensorUnalteredPassthroughEnabled",
                    87 => "LoadSixAxisSensorCalibrationParameter",
                    _ => "GetSixAxisSensorIcInformation",
                },
                "appletResourceUserId" = aruid(8),
                "sixAxisSensorHandle" = i32_at(0)
            ),
            68 | 69 => crate::stub!(
                class "ServiceHid",
                if id == 68 { "IsSixAxisSensorFusionEnabled" } else { "EnableSixAxisSensorFusion" },
                "appletResourceUserId" = aruid(8),
                "sixAxisSensorHandle" = i32_at(if id == 68 { 0 } else { 4 }),
                "_sixAxisSensorFusionEnabled" = crate::log_bool(controls.fusion_enabled)
            ),
            70..=72 => crate::stub!(
                class "ServiceHid",
                match id {
                    70 => "SetSixAxisSensorFusionParameters",
                    71 => "GetSixAxisSensorFusionParameters",
                    _ => "ResetSixAxisSensorFusionParameters",
                },
                "appletResourceUserId" = aruid(if id == 70 { 16 } else { 8 }),
                "sixAxisSensorHandle" = i32_at(0),
                "RevisePower" = crate::log_f32(revise_power),
                "ReviseRange" = crate::log_f32(revise_range)
            ),
            73..=75 => crate::stub!(
                class "ServiceHid",
                match id {
                    73 => "SetAccelerometerParameters",
                    74 => "GetAccelerometerParameters",
                    _ => "ResetAccelerometerParameters",
                },
                "appletResourceUserId" = aruid(if id == 73 { 16 } else { 8 }),
                "sixAxisSensorHandle" = i32_at(0),
                "X" = crate::log_f32(accelerometer_x),
                "Y" = crate::log_f32(accelerometer_y)
            ),
            76..=78 => crate::stub!(
                class "ServiceHid",
                match id {
                    76 => "SetAccelerometerPlayMode",
                    77 => "GetAccelerometerPlayMode",
                    _ => "ResetAccelerometerPlayMode",
                },
                "appletResourceUserId" = aruid(if id == 76 { 12 } else { 8 }),
                "sixAxisSensorHandle" = i32_at(0),
                "_accelerometerPlayMode" = controls.accelerometer_mode
            ),
            79..=81 => crate::stub!(
                class "ServiceHid",
                match id {
                    79 => "SetGyroscopeZeroDriftMode",
                    80 => "GetGyroscopeZeroDriftMode",
                    _ => "ResetGyroscopeZeroDriftMode",
                },
                "appletResourceUserId" = aruid(8),
                "sixAxisSensorHandle" = i32_at(0),
                "_gyroscopeZeroDriftMode" = gyro_mode()
            ),
            83 => crate::stub!(
                class "ServiceHid",
                "IsFirmwareUpdateAvailableForSixAxisSensor",
                "appletResourceUserId" = aruid(8),
                "sixAxisSensorHandle" = i32_at(0),
                "_isFirmwareUpdateAvailableForSixAxisSensor" = "False"
            ),
            84 => crate::stub!(
                class "ServiceHid",
                "EnableSixAxisSensorUnalteredPassthrough",
                "appletResourceUserId" = aruid(8),
                "sixAxisSensorHandle" = i32_at(4),
                "_isSixAxisSensorUnalteredPassthroughEnabled" = crate::log_bool(controls.passthrough)
            ),
            91 => crate::stub!(
                class "ServiceHid",
                "ActivateGesture",
                "appletResourceUserId" = aruid(0),
                "unknown0" = i32_at(8)
            ),
            92 => crate::stub!(
                class "ServiceHid",
                "SetGestureOutputRanges",
                "pid" = pid,
                "unknown0" = u16::from_le_bytes(crate::data_at(c.data, 0))
            ),
            100 => crate::stub!(
                class "ServiceHid",
                "SetSupportedNpadStyleSet",
                "pid" = pid,
                "appletResourceUserId" = aruid(8),
                "type" = controller_type_name(u32_at(0))
            ),
            101 => {
                let styles = self.hid.state.lock().unwrap().supported_styles;
                crate::stub!(
                    class "ServiceHid",
                    "GetSupportedNpadStyleSet",
                    "appletResourceUserId" = aruid(0),
                    "SupportedStyleSets" = controller_type_name(styles)
                )
            }
            103 | 109 => crate::stub!(
                class "ServiceHid",
                "ActiveNpadImpl",
                "appletResourceUserId" = aruid(if id == 103 { 0 } else { 8 }),
                "revision" = if id == 103 { 0 } else { u64_at(0) }
            ),
            106 => crate::stub!(
                class "ServiceHid",
                "AcquireNpadStyleSetUpdateEventHandle",
                "appletResourceUserId" = aruid(4),
                "npadId" = player_index(u32_at(0)).map_or_else(String::new, player_name),
                "npadStyleSet" = i64_at(12)
            ),
            107 => crate::stub!(
                class "ServiceHid",
                "DisconnectNpad",
                "appletResourceUserId" = aruid(4),
                "npadIdType" = npad_id_name(u32_at(0))
            ),
            125 => {
                let (first, second) = (u32_at(0), u32_at(4));
                if player_index(first).is_some() && player_index(second).is_some() {
                    crate::stub!(
                        class "ServiceHid",
                        "MergeSingleJoyAsDualJoy",
                        "appletResourceUserId" = aruid(8),
                        "npadIdType0" = npad_id_name(first),
                        "npadIdType1" = npad_id_name(second)
                    )
                }
            }
            128 | 129 => crate::stub!(
                class "ServiceHid",
                if id == 128 { "SetNpadHandheldActivationMode" } else { "GetNpadHandheldActivationMode" },
                "appletResourceUserId" = aruid(0),
                "_npadHandheldActivationMode" = handheld_mode()
            ),
            130 => crate::stub!(
                class "ServiceHid",
                "SwapNpadAssignment",
                "appletResourceUserId" = aruid(8),
                "oldNpadAssignment" = i32_at(0),
                "newNpadAssignment" = i32_at(4)
            ),
            131 | 132 => {
                let base = if id == 131 { 0 } else { 1 };
                crate::stub!(
                    class "ServiceHid",
                    if id == 131 {
                        "IsUnintendedHomeButtonInputProtectionEnabled"
                    } else {
                        "EnableUnintendedHomeButtonInputProtection"
                    },
                    "appletResourceUserId" = aruid(base + 4),
                    "unknown0" = u32_at(base),
                    "_unintendedHomeButtonInputProtectionEnabled" =
                        crate::log_bool(controls.home_protection)
                )
            }
            134 => crate::stub!(
                class "ServiceHid",
                "SetNpadUseAnalogStickUseCenterClamp",
                "pid" = u64_at(0),
                "appletResourceUserId" = aruid(12),
                "_npadAnalogStickCenterClampEnabled" = crate::log_bool(u32_at(8) != 0)
            ),
            204 => crate::stub!(
                class "ServiceHid",
                "PermitVibration",
                "_vibrationPermitted" = crate::log_bool(controls.vibration_permitted)
            ),
            207 => crate::stub!(
                class "ServiceHid",
                "SendVibrationGcErmCommand",
                "appletResourceUserId" = aruid(12),
                "vibrationDeviceHandle" = i32_at(0),
                "vibrationGcErmCommand" = i64_at(4)
            ),
            208 => crate::stub!(
                class "ServiceHid",
                "GetActualVibrationGcErmCommand",
                "appletResourceUserId" = aruid(4),
                "vibrationDeviceHandle" = i32_at(0),
                "_vibrationGcErmCommand" = 0
            ),
            301 | 302 => crate::stub!(
                class "ServiceHid",
                if id == 301 { "StartConsoleSixAxisSensor" } else { "StopConsoleSixAxisSensor" },
                "appletResourceUserId" = aruid(4),
                "consoleSixAxisSensorHandle" = i32_at(0)
            ),
            306 => crate::stub!(
                class "ServiceHid",
                "InitializeSevenSixAxisSensor",
                "appletResourceUserId" = aruid(0),
                "counter0" = i64_at(8),
                "counter1" = i64_at(16)
            ),
            308 | 309 => crate::stub!(
                class "ServiceHid",
                if id == 308 {
                    "SetSevenSixAxisSensorFusionStrength"
                } else {
                    "GetSevenSixAxisSensorFusionStrength"
                },
                "appletResourceUserId" = aruid(if id == 308 { 4 } else { 0 }),
                "_sevenSixAxisSensorFusionStrength" = crate::log_f32(controls.seven_axis_strength)
            ),
            400 | 401 => crate::stub!(
                class "ServiceHid",
                if id == 400 { "IsUsbFullKeyControllerEnabled" } else { "EnableUsbFullKeyController" },
                "_usbFullKeyControllerEnabled" = crate::log_bool(controls.usb_controller)
            ),
            402 => crate::stub!(
                class "ServiceHid",
                "IsUsbFullKeyControllerConnected",
                "unknown0" = i32_at(0),
                "Connected" = "True"
            ),
            403 => crate::stub!(
                class "ServiceHid",
                "HasBattery",
                "npadId" = i32_at(0),
                "HasBattery" = "True"
            ),
            404 => crate::stub!(
                class "ServiceHid",
                "HasLeftRightBattery",
                "npadId" = i32_at(0),
                "HasLeftBattery" = "True",
                "HasRightBattery" = "True"
            ),
            405 => crate::stub!(
                class "ServiceHid",
                "GetNpadInterfaceType",
                "npadId" = i32_at(0),
                "NpadInterfaceType" = 0
            ),
            406 => crate::stub!(
                class "ServiceHid",
                "GetNpadLeftRightInterfaceType",
                "npadId" = i32_at(0),
                "LeftInterfaceType" = 0,
                "RightInterfaceType" = 0
            ),
            500 => crate::stub!(
                class "ServiceHid",
                "GetPalmaConnectionHandle",
                "appletResourceUserId" = aruid(4),
                "unknown0" = i32_at(0),
                "palmaConnectionHandle" = 0
            ),
            501 | 502 | 506 | 508 | 511 | 512 => crate::stub!(
                class "ServiceHid",
                match id {
                    501 => "InitializePalma",
                    502 => "AcquirePalmaOperationCompleteEvent",
                    506 => "ReadPalmaStep",
                    508 => "ResetPalmaStep",
                    511 => "ReadPalmaUniqueCode",
                    _ => "SetPalmaUniqueCodeInvalid",
                },
                "palmaConnectionHandle" = i32_at(0)
            ),
            503 => crate::stub!(
                class "ServiceHid",
                "GetPalmaOperationInfo",
                "palmaConnectionHandle" = i32_at(0),
                "unknown0" = 0
            ),
            504 => crate::stub!(
                class "ServiceHid",
                "PlayPalmaActivity",
                "palmaConnectionHandle" = i32_at(0),
                "unknown0" = i64_at(4)
            ),
            505 => crate::stub!(
                class "ServiceHid",
                "SetPalmaFrModeType",
                "palmaConnectionHandle" = i32_at(0),
                "frModeType" = i64_at(4)
            ),
            507 => crate::stub!(
                class "ServiceHid",
                "EnablePalmaStep",
                "palmaConnectionHandle" = i32_at(0),
                "enabledPalmaStep" = crate::log_bool(crate::data_at::<1>(c.data, 4)[0] != 0)
            ),
            509 | 510 => crate::stub!(
                class "ServiceHid",
                if id == 509 { "ReadPalmaApplicationSection" } else { "WritePalmaApplicationSection" },
                "palmaConnectionHandle" = i32_at(0),
                "unknown0" = i64_at(4),
                "unknown1" = i64_at(12)
            ),
            522 => crate::stub!(
                class "ServiceHid",
                "SetIsPalmaAllConnectable",
                "appletResourceUserId" = aruid(0),
                "unknownBool" = i64_at(8)
            ),
            1000 => crate::stub!(
                class "ServiceHid",
                "SetNpadCommunicationMode",
                "appletResourceUserId" = aruid(8),
                "_npadCommunicationMode" = controls.communication_mode as i64
            ),
            1001 => crate::stub!(
                class "ServiceHid",
                "GetNpadCommunicationMode",
                "_npadCommunicationMode" = controls.communication_mode as i64
            ),
            1002 => crate::stub!(
                class "ServiceHid",
                "SetTouchScreenConfiguration",
                "appletResourceUserId" = aruid(8),
                "touchScreenConfigurationForNx" = i64_at(0)
            ),
            1004 => crate::stub!(
                class "ServiceHid",
                "SetTouchScreenResolution",
                "width" = i32_at(0),
                "height" = i32_at(4),
                "appletResourceUserId" = aruid(8)
            ),
            3110 => crate::stub!(
                class "ServiceHid",
                "InitializeJcms",
                "appletResourceUserId" = aruid(0),
                "transferMemorySize" = u64_at(8)
            ),
            3111 => crate::stub!(
                class "ServiceHid",
                "FinalizeJcms",
                "appletResourceUserId" = aruid(0)
            ),
            3112 | 3113 => crate::stub!(
                class "ServiceHid",
                if id == 3112 { "StartJcms" } else { "StopJcms" },
                "jcmsHandle" = u32_at(0),
                "appletResourceUserId" = aruid(8)
            ),
            3130 | 3139 => crate::stub!(
                class "ServiceHid",
                "InitializeNmouse",
                "width" = i32_at(4),
                "height" = i32_at(8),
                "appletResourceUserId" = aruid(16)
            ),
            3131 => crate::stub!(
                class "ServiceHid",
                "FinalizeNmouse",
                "appletResourceUserId" = aruid(0)
            ),
            3132 => crate::stub!(
                class "ServiceHid",
                "SetNmousePointerRanges",
                "width" = i32_at(0),
                "height" = i32_at(4),
                "appletResourceUserId" = aruid(8)
            ),
            3133 => crate::stub!(
                class "ServiceHid",
                "GetNmousePointerRanges",
                "appletResourceUserId" = aruid(0)
            ),
            3134..=3138 | 3140..=3143 => crate::stub!(
                class "ServiceHid",
                match id {
                    3134 => "SetNmousePointerMovementArea",
                    3135 => "EnableShowingCursor",
                    3136 => "SetNmouseButtonConfigJoyLeftJcms",
                    3137 => "SetNmouseButtonConfigJoyRightJcms",
                    3138 => "SetMergedNmouseSourceTypes",
                    3140 => "SetNmousePointerPosition",
                    3141 => "EnableNmousePointer",
                    3142 => "RestrictNmousePointer",
                    _ => "SetNmouseButtonConfigStandardMouse",
                }
            ),
            3150 => crate::stub!(
                class "ServiceHid",
                "SetMouseLibraryVersion",
                "version" = u32_at(0),
                "appletResourceUserId" = aruid(8)
            ),
            _ => {}
        }
    }
    fn vibrations(&self, c: &mut RequestContext<'_>) -> Result<(), ServiceFault> {
        let handles = wire::pointer(c, 0)?;
        let handles = wire::read(c, handles)?;
        let values = wire::pointer(c, 1)?;
        let values = wire::read(c, values)?;
        if handles.len() / 4 == 0 || handles.len() / 4 != values.len() / 16 {
            return Ok(());
        }
        for (handle, value) in handles.chunks_exact(4).zip(values.chunks_exact(16)) {
            self.set_vibration(handle, vibration(value, 0)?);
        }
        Ok(())
    }
    /// A value for a handle that names no player is dropped.
    fn set_vibration(&self, handle: &[u8], value: Vibration) {
        if let Some(player) = handle_player(handle) {
            self.hid.set_vibration(player, handle[2], value);
        }
    }
}
impl Service for HidServer {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && minimum_input(id, self.target).is_some()).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        if let Err(fault) = self.run(c, &mut reply) {
            reply.fault = Some(fault);
        }
        reply
    }
}
struct AppletResource {
    memory: Arc<SharedMemory>,
    handle: Mutex<u32>,
}
impl Service for AppletResource {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let result = (|| {
            let mut handle = self.handle.lock().unwrap();
            if *handle == 0 {
                *handle = crate::receiving_host(c.host)?
                    .export_shared_memory(self.memory.clone())
                    .map_err(|_| wire::native("handle allocation failed"))?;
            }
            Ok::<_, ServiceFault>(*handle)
        })();
        match result {
            Ok(handle) => wire::copy_handle(handle),
            Err(fault) => crate::fault_reply(fault),
        }
    }
}
struct ActiveVibrationList;
impl Service for ActiveVibrationList {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match require(c, 4) {
            Ok(()) => ServiceReply::default(),
            Err(fault) => crate::fault_reply(fault),
        }
    }
}
fn minimum_input(id: u32, target: GuestTarget) -> Option<usize> {
    Some(match id {
        // `SendVibrationValueInMode {u16 vibration mode, u16 pad,
        // VibrationDeviceHandle, VibrationValue, u64 applet resource user id}`.
        213 if target == GuestTarget::Nx2 => 32,
        // `SendVibrationValuesInMode {u16 vibration mode, u64 applet
        // resource user id}`.
        214 if target == GuestTarget::Nx2 => 16,
        // `IsOunceVibrationDeviceMounted {VibrationDeviceHandle, u64 applet
        // resource user id at 8}`.
        220 if target == GuestTarget::Nx2 => 16,
        3110 | 3112 | 3113 if target == GuestTarget::Nx2 => 16,
        3111 if target == GuestTarget::Nx2 => 8,
        // Switch 2 `Nmouse` family (3130..=3143). `InitializeNmouse`, 3130
        // and 3139, is `{u8 pointer type, i32 width at 4, i32 height at 8,
        // u64 applet resource user id at 0x10, u64 transfer memory size at
        // 0x18}`, 3139 with a u32 at 0xc.
        3131 | 3133 if target == GuestTarget::Nx2 => 8,
        3132 | 3135 | 3136 | 3137 | 3138 | 3143 if target == GuestTarget::Nx2 => 16,
        3134 | 3140 | 3141 | 3142 if target == GuestTarget::Nx2 => 24,
        3130 | 3139 if target == GuestTarget::Nx2 => 32,
        55 | 59 | 203 | 205 | 210 | 400 | 525 | 1001 => 0,
        204 | 401 => 1,
        92 => 2,
        32 | 56 | 58 | 60 | 61 | 62 | 63 | 64 | 65 | 108 | 200 | 402 | 403 | 404 | 405 | 406
        | 501 | 502 | 503 | 506 | 508 | 511 | 512 => 4,
        507 => 5,
        0 | 1 | 11 | 21 | 26 | 31 | 40 | 41 | 101 | 102 | 103 | 104 | 121 | 126 | 127 | 129
        | 206 | 209 | 300 | 303 | 304 | 305 | 307 | 309 | 310 => 8,
        51 | 91 | 107 | 131 | 202 | 208 | 211 | 301 | 302 | 308 | 500 | 504 | 505 => 12,
        132 => 13,
        66 | 67 | 68 | 69 | 71 | 72 | 74 | 75 | 77 | 78 | 79 | 80 | 81 | 82 | 83 | 84 | 85 | 87
        | 88 | 100 | 109 | 120 | 122 | 124 | 125 | 128 | 130 | 522 | 1000 | 1002 | 1004 | 3150 => {
            16
        }
        76 | 106 | 123 | 133 | 134 | 207 | 509 | 510 => 20,
        70 | 73 | 306 => 24,
        201 => 28,
        _ => return None,
    })
}
fn player_index(id: u32) -> Option<usize> {
    match id {
        0..=7 => Some(id as usize),
        32 => Some(8),
        16 => Some(9),
        _ => None,
    }
}
/// The input player of a vibration device handle, whose second byte is the
/// Npad ID: handheld is 0x20 there and input player 8.
fn handle_player(handle: &[u8]) -> Option<u32> {
    player_index(u32::from(handle[1])).map(|player| player as u32)
}
fn require(c: &RequestContext<'_>, size: usize) -> Result<(), ServiceFault> {
    if c.data.len() < size {
        Err(wire::native("short HID command input"))
    } else {
        Ok(())
    }
}
fn u32_at(c: &RequestContext<'_>, offset: usize) -> Result<u32, ServiceFault> {
    wire::input(c, offset).map(u32::from_le_bytes)
}

fn native(error: impl std::error::Error + Send + Sync + 'static) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
fn vibration(bytes: &[u8], offset: usize) -> Result<Vibration, ServiceFault> {
    let bytes = bytes
        .get(offset..offset + 16)
        .ok_or_else(|| wire::native("short vibration value"))?;
    let f = |offset| f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    Ok(Vibration {
        amplitude_low: f(0),
        frequency_low: f(4),
        amplitude_high: f(8),
        frequency_high: f(12),
    })
}
