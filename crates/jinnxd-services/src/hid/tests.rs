use super::*;
use crate::applet::seams::NpadAssignment;
use crate::tests::hid_state as state;

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

#[test]
fn hid_resource_maps_boot_storage_and_keeps_settings() {
    use crate::application::tests::{Host, call, receiving_server, session};
    use jinnxd_memory::GuestMemory;
    let (_registry, receiver, mut thread) = receiving_server();
    let state = HidState::new(
        &crate::tests::fixture_wake(),
        receiver.boot_memory().hid.clone(),
        receiver.boot_memory().infrared.clone(),
    )
    .unwrap();
    let mut root = session(Arc::new(HidServer::new(
        state.clone(),
        jinnxd_content::GuestTarget::Nx1,
    )));
    let mut host = Host {
        receiving: Some(receiver),
        ..Default::default()
    };
    assert_eq!(call(&mut root, &mut host, 0, &[0; 8]).result, 0);
    let mut resource = host.sessions.remove(0);
    let handle = call(&mut resource, &mut host, 0, &[]).copy_handles[0];
    assert_eq!(
        call(&mut resource, &mut host, 0, &[]).copy_handles,
        [handle]
    );
    let memory = thread.ipc_context().process.memory.clone();
    let address = memory.layout().stack.start + 0x1000000;
    assert_eq!(
        thread
            .call(jinnxd_kernel::SvcCall::MapSharedMemory {
                handle: handle as i32,
                address,
                size: 0x40000,
                permission: 1,
            })
            .unwrap()
            .result,
        0
    );
    assert_eq!(call(&mut root, &mut host, 31, &[0; 8]).result, 0);
    state
        .sample(
            Some(KeyboardSample {
                modifiers: 5,
                keys: [8, 0, 0, 0],
            }),
            MouseSample::default(),
            &[],
            &[],
            &[],
        )
        .unwrap();
    let mut bytes = [0; 0x30];
    // Activation publishes 17 entries; the subsequent sample selects slot 1.
    memory
        .read(address + 0x3800 + 40 + 0x38, &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 8), 5);
    assert_eq!(word(&bytes, 16), 8);

    let mut fusion = [0; 24];
    fusion[8..12].copy_from_slice(&(-3i32).to_le_bytes());
    fusion[12..16].copy_from_slice(&4i32.to_le_bytes());
    assert_eq!(call(&mut root, &mut host, 70, &fusion).result, 0);
    let values = call(&mut root, &mut host, 71, &[0; 16]).data;
    assert_eq!(f32::from_bits(word(&values, 0)), -3.);
    assert_eq!(f32::from_bits(word(&values, 4)), 4.);

    assert_eq!(
        call(&mut root, &mut host, 200, &[3, 255, 0, 0]).result,
        (123 << 9) | 202
    );

    drop(resource);
    drop(root);
    drop(state);
    memory
        .read(address + 0x3800 + 40 + 0x38, &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 8), 5);
    thread.finish().unwrap();
}
/// A vibration device handle names one side of a controller, and handheld by its
/// Npad ID, 0x20, which is input player 8.
#[test]
fn a_vibration_value_changes_only_the_side_it_names() {
    use crate::application::tests::{Host, call, session};
    let state = state();
    let assign = |player, style| {
        state
            .configure(&[ControllerAssignment { player, style }])
            .unwrap();
    };
    let mut root = session(Arc::new(HidServer::new(
        state.clone(),
        jinnxd_content::GuestTarget::Nx1,
    )));
    let mut host = Host::default();
    let mut send = |position, amplitude: f32| {
        let mut request = [0; 28];
        request[..4].copy_from_slice(&[4, 0x20, position, 0]);
        request[4..8].copy_from_slice(&amplitude.to_le_bytes());
        assert_eq!(call(&mut root, &mut host, 201, &request).result, 0);
        // `GetActualVibrationValue` answers the device's value.
        let query = [4, 0x20, position, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let actual = call(&mut root, &mut host, 202, &query).data;
        f32::from_bits(word(&actual, 0))
    };
    let playing = || state.vibration(8).map(|side| side.amplitude_low);
    assign(8, ControllerStyle::Handheld);
    assert_eq!(send(0, 0.5), 0.5);
    assert_eq!(send(1, 0.75), 0.75);
    assert_eq!(playing(), [0.5, 0.75]);
    send(0, 0.);
    assert_eq!(playing(), [0., 0.75]);
    // Without a controller the player has no device, and gets one at rest.
    assign(0, ControllerStyle::JoyPair);
    assert_eq!(send(1, 0.5), 0.);
    assign(8, ControllerStyle::Handheld);
    assert_eq!(playing(), [0.; 2]);
}
/// Mario Kart World stops when command 214, `SendVibrationValuesInMode`,
/// its rumble path, is not served.
#[test]
fn switch2_vibration_values_reach_the_controller() {
    use crate::application::tests::{Host, call_buffers, session};
    let state = state();
    state
        .configure(&[ControllerAssignment {
            player: 0,
            style: ControllerStyle::JoyPair,
        }])
        .unwrap();
    let mut root = session(Arc::new(HidServer::new(
        state.clone(),
        jinnxd_content::GuestTarget::Nx2,
    )));
    let mut host = Host {
        memory: vec![0; 0x1000],
        ..Host::default()
    };
    // Two handles for player 0, positions 0 and 1, and their values.
    host.memory[0x100..0x108].copy_from_slice(&[3, 0, 0, 0, 3, 0, 1, 0]);
    for (index, value) in [0.5f32, 160., 0.25, 320., 0.75, 170., 0.5, 330.]
        .into_iter()
        .enumerate()
    {
        host.memory[0x200 + index * 4..0x204 + index * 4].copy_from_slice(&value.to_le_bytes());
    }
    let mut request = [0; 16];
    // Vibration mode 2, as the SDK sends, and the applet resource user ID.
    request[..2].copy_from_slice(&2u16.to_le_bytes());
    request[8..].copy_from_slice(&1u64.to_le_bytes());
    let reply = call_buffers(
        &mut root,
        &mut host,
        214,
        &request,
        &[],
        &[],
        &[(0x100, 8), (0x200, 0x20)],
        &[],
    );
    assert_eq!(reply.result, 0);
    let pair = state.vibration(0);
    assert_eq!((pair[0].amplitude_low, pair[1].amplitude_low), (0.5, 0.75));
}
/// Ocarina of Time stops when it plays the ocarina and command 220,
/// `IsOunceVibrationDeviceMounted`, is not served.
#[test]
fn switch2_controllers_have_mounted_vibration_devices() {
    use crate::application::tests::{Host, call, session};
    let state = state();
    state
        .configure(&[ControllerAssignment {
            player: 8,
            style: ControllerStyle::Handheld,
        }])
        .unwrap();
    let mut root = session(Arc::new(HidServer::new(
        state,
        jinnxd_content::GuestTarget::Nx2,
    )));
    let mut host = Host::default();
    let mut mounted = |handle: [u8; 4]| {
        let mut request = [0; 16];
        request[..4].copy_from_slice(&handle);
        request[8..].copy_from_slice(&1u64.to_le_bytes());
        let reply = call(&mut root, &mut host, 220, &request);
        assert_eq!(reply.result, 0);
        reply.data
    };
    assert_eq!(mounted([4, 0x20, 0, 0]), [1]);
    assert_eq!(mounted([4, 0x20, 1, 0]), [1]);
    // Player 1 has no controller.
    assert_eq!(mounted([3, 0, 0, 0]), [0]);
}
#[test]
fn sampled_devices_publish_activation_deltas_and_touch_fields() {
    let state = state();
    let keyboard = KeyboardSample {
        modifiers: 3,
        keys: [0x10, 0, 0, 1],
    };
    let mouse = MouseSample {
        position: [19, 23],
        wheel: [1, -2],
        buttons: 5,
        connected: true,
    };
    state.sample(Some(keyboard), mouse, &[], &[], &[]).unwrap();
    let mut header = [0; 16];
    state
        .shared_memory
        .pages()
        .read(0x3810, &mut header)
        .unwrap();
    assert_eq!(header, [0; 16]);
    state.activate(Device::Keyboard).unwrap();
    state.activate(Device::Mouse).unwrap();
    let touch = TouchPoint {
        position: [123, 456],
        diameter: [10, 15],
        angle: 7,
        attributes: 1,
    };
    state
        .sample(Some(keyboard), mouse, &[&[touch]], &[], &[])
        .unwrap();
    let mut bytes = [0; 0x30];
    KEYBOARD
        .current(state.shared_memory.pages(), &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 0), 18);
    assert_eq!(word(&bytes, 8), 3);
    assert_eq!(word(&bytes, 16), 0x10);
    assert_eq!(word(&bytes, 40), 1);
    let mut bytes = [0; 0x28];
    MOUSE
        .current(state.shared_memory.pages(), &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 8), 19);
    assert_eq!(word(&bytes, 16), 19);
    assert_eq!(word(&bytes, 28), (-2i32) as u32);
    assert_eq!(word(&bytes, 36), 2);
    let mut bytes = [0; 0x290];
    TOUCH
        .current(state.shared_memory.pages(), &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 8), 1);
    assert_eq!(word(&bytes, 24), 1);
    assert_eq!(word(&bytes, 28), 0);
    assert_eq!(word(&bytes, 32), 123);
    assert_eq!(word(&bytes, 48), 7);
    let end = TouchPoint {
        attributes: 2,
        ..touch
    };
    state
        .sample(None, Default::default(), &[&[end], &[]], &[], &[])
        .unwrap();
    let mut keyboard = [0; 0x30];
    KEYBOARD
        .current(state.shared_memory.pages(), &mut keyboard)
        .unwrap();
    assert_eq!(word(&keyboard, 0), 18);
    TOUCH
        .current(state.shared_memory.pages(), &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 0), 3);
    assert_eq!(word(&bytes, 8), 0);
    state
        .shared_memory
        .pages()
        .read(0x400 + 40 + 2 * 0x298, &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 0), 2);
    assert_eq!(word(&bytes, 8), 1);
    assert_eq!(word(&bytes, 24), 2);
    let mut debug = [0; 0x20];
    DEBUG_PAD
        .current(state.shared_memory.pages(), &mut debug)
        .unwrap();
    assert_eq!(word(&debug, 0), 3);
    assert_eq!(&debug[8..], &[0; 24]);
}
#[test]
fn controller_remap_signals_and_defaults_survive_release() {
    let state = state();
    state
        .configure(&[ControllerAssignment {
            player: 0,
            style: ControllerStyle::JoyPair,
        }])
        .unwrap();
    state.state.lock().unwrap().supported_styles = 1;
    state
        .sample(
            Default::default(),
            Default::default(),
            &[],
            &[ControllerSample {
                player: 0,
                buttons: 3,
                left_stick: [-10, 20],
                right_stick: [30, 40],
            }],
            &[],
        )
        .unwrap();
    assert!(state.style_events[0].0.is_signaled());
    // The pair plays as a Pro Controller, the style the game's screen asks for.
    assert_eq!(state.validate(1, 1, 1).configured_count, 1);
    assert!(state.validate(1, 1, 1).valid);
    let ring = Ring {
        offset: 0x9a00 + 0x1408,
        size: 0x28,
        sampling_offset: 0,
    };
    let mut bytes = [0; 0x28];
    ring.current(state.shared_memory.pages(), &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 8), 3);
    assert_eq!(word(&bytes, 16), (-10i32) as u32);
    assert_eq!(word(&bytes, 32), 3);
    state.style_events[0].0.clear();
    state
        .sample(
            Default::default(),
            Default::default(),
            &[],
            &[ControllerSample {
                player: 0,
                ..Default::default()
            }],
            &[],
        )
        .unwrap();
    assert!(!state.style_events[0].0.is_signaled());
    ring.current(state.shared_memory.pages(), &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 8), 0);
    state
        .configure(&[ControllerAssignment {
            player: 0,
            style: ControllerStyle::Handheld,
        }])
        .unwrap();
    state.set_docked(true);
    state
        .sample(Default::default(), Default::default(), &[], &[], &[])
        .unwrap();
    assert_eq!(state.state.lock().unwrap().styles[0], 0);
    assert!(!state.validate(1, 1, 31).valid);
    assert!(
        state
            .configure(&[ControllerAssignment {
                player: 9,
                style: ControllerStyle::Pro
            }])
            .is_err()
    );
    state.set_docked(false);
    state
        .configure(&[ControllerAssignment {
            player: 0,
            style: ControllerStyle::from_bits(3),
        }])
        .unwrap();
    state
        .sample(None, MouseSample::default(), &[], &[], &[])
        .unwrap();
    assert_eq!(state.state.lock().unwrap().configured[0], 3);
    assert_eq!(state.state.lock().unwrap().styles[0], 0);
}

#[test]
fn paired_motion_sensors_keep_memory_after_owner_drop() {
    let state = state();
    state
        .configure(&[ControllerAssignment {
            player: 0,
            style: ControllerStyle::JoyPair,
        }])
        .unwrap();
    state
        .sample(
            Default::default(),
            Default::default(),
            &[],
            &[],
            &[
                MotionSample {
                    player: 0,
                    acceleration: [1., 2., 3.],
                    orientation: [4.; 9],
                    ..Default::default()
                },
                MotionSample {
                    player: 0,
                    angular_velocity: [5., 6., 7.],
                    ..Default::default()
                },
            ],
        )
        .unwrap();
    let mut bytes = [0; 0x60];
    let left = Ring {
        offset: 0x9a00 + 0x1758 + 2 * 0x708,
        size: 0x60,
        sampling_offset: 8,
    };
    let right = Ring {
        offset: 0x9a00 + 0x1758 + 3 * 0x708,
        size: 0x60,
        sampling_offset: 8,
    };
    left.current(state.shared_memory.pages(), &mut bytes)
        .unwrap();
    assert_eq!(f32::from_bits(word(&bytes, 16)), 1.);
    assert_eq!(f32::from_bits(word(&bytes, 52)), 4.);
    assert_eq!(word(&bytes, 8), 1);
    right
        .current(state.shared_memory.pages(), &mut bytes)
        .unwrap();
    assert_eq!(f32::from_bits(word(&bytes, 28)), 5.);
    assert_eq!(word(&bytes, 88), 1);
    let memory = state.shared_memory.clone();
    drop(state);
    right.current(memory.pages(), &mut bytes).unwrap();
    assert_eq!(f32::from_bits(word(&bytes, 28)), 5.);
}

#[test]
fn handheld_controller_reports_both_joy_con_attached() {
    // Mario Tennis Aces starts the controller applet on every frame while
    // the handheld controller lacks either Joy-Con's connected and wired bits.
    let state = state();
    state
        .configure(&[ControllerAssignment {
            player: 0,
            style: ControllerStyle::Handheld,
        }])
        .unwrap();
    state
        .sample(
            Default::default(),
            Default::default(),
            &[],
            &[ControllerSample {
                player: 8,
                ..Default::default()
            }],
            &[],
        )
        .unwrap();
    let handheld_ring = Ring {
        offset: 0x9a00 + 8 * 0x5000 + 0x28 + 0x350,
        size: 0x28,
        sampling_offset: 0,
    };
    let mut bytes = [0; 0x28];
    handheld_ring
        .current(state.shared_memory.pages(), &mut bytes)
        .unwrap();
    assert_eq!(word(&bytes, 32), 0x3f);
}

#[test]
fn switch2_jcms_commands_accept_and_close_transfer_memory() {
    use crate::application::tests::{
        Buffers, Host, call, outcome_with_copy_handles, receiving_server, session,
    };
    use jinnxd_content::GuestTarget;
    use jinnxd_ipc::{DispatchOutcome, Protocol, Service};
    use jinnxd_kernel::SvcCall;

    let state = state();
    let nx1 = HidServer::new(state.clone(), GuestTarget::Nx1);
    for id in 3110..=3113 {
        assert!(nx1.command(Protocol::Cmif, id).is_none());
    }

    let (_registry, receiver, mut thread) = receiving_server();
    let heap = {
        let _callback = thread.enter_callback();
        let reply = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })
            .unwrap();
        assert_eq!(reply.result, 0);
        reply.outputs[0]
    };
    let transfer = {
        let _callback = thread.enter_callback();
        thread
            .call(SvcCall::CreateTransferMemory {
                address: heap,
                size: 0x4000,
                permission: 0,
            })
            .unwrap()
            .outputs[0] as u32
    };
    assert!(receiver.transfer_memory_from_handle(transfer).is_some());

    let mut root = session(Arc::new(HidServer::new(state, GuestTarget::Nx2)));
    let mut host = Host {
        receiving: Some(receiver.clone()),
        ..Default::default()
    };

    let mut init_data = [0u8; 16];
    init_data[..8].copy_from_slice(&1u64.to_le_bytes());
    init_data[8..].copy_from_slice(&0x4000u64.to_le_bytes());
    assert!(matches!(
        outcome_with_copy_handles(
            &mut root,
            &mut host,
            3110,
            &init_data,
            Buffers::default(),
            &[]
        ),
        DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Native(_))
    ));
    let DispatchOutcome::Reply(reply) = outcome_with_copy_handles(
        &mut root,
        &mut host,
        3110,
        &init_data,
        Buffers::default(),
        &[transfer],
    ) else {
        panic!("expected JCMS initialize reply");
    };
    assert_eq!(reply.reply.result, 0);
    assert!(receiver.transfer_memory_from_handle(transfer).is_none());

    let mut handle_and_aruid = [0u8; 16];
    handle_and_aruid[..4].copy_from_slice(&0x10u32.to_le_bytes());
    handle_and_aruid[8..].copy_from_slice(&1u64.to_le_bytes());
    assert_eq!(
        call(&mut root, &mut host, 3112, &handle_and_aruid).result,
        0
    );
    assert_eq!(
        call(&mut root, &mut host, 3113, &handle_and_aruid).result,
        0
    );
    assert_eq!(
        call(&mut root, &mut host, 3111, &1u64.to_le_bytes()).result,
        0
    );
    thread.finish().unwrap();
}
