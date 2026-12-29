//! CMIF command metadata and packed argument layouts for audio services.
use jinnxd_ipc::{BufferArgument, BufferTransport, CommandSpec};
/// One buffer argument, in declaration order.
#[derive(Clone, Copy)]
pub(super) struct Buffer {
    /// Sent to the service; otherwise received from it.
    pub input: bool,
    /// AutoSelect transport; otherwise MapAlias.
    pub auto: bool,
}
/// A MapAlias buffer the service writes.
pub(super) const OUT: Buffer = Buffer {
    input: false,
    auto: false,
};
/// A MapAlias buffer the service reads.
pub(super) const IN: Buffer = Buffer {
    input: true,
    auto: false,
};
pub(super) fn spec(
    input: usize,
    pid: bool,
    copies: usize,
    objects: usize,
    buffers: &[Buffer],
) -> CommandSpec {
    CommandSpec {
        input_size: Some(input),
        send_pid: pid,
        copy_handles: copies,
        output_objects: objects,
        buffers: buffers
            .iter()
            .map(|&Buffer { input, auto }| BufferArgument {
                input,
                transport: if auto {
                    BufferTransport::Auto {
                        mode: 0,
                        fixed_size: None,
                    }
                } else {
                    BufferTransport::MapAlias { mode: 0 }
                },
            })
            .collect(),
        ..CommandSpec::default()
    }
}
pub(super) fn direct(input: bool, id: u32) -> Option<CommandSpec> {
    if id > if input { 14 } else { 13 } {
        return None;
    }
    let append = id == 3 || (input && matches!(id, 7 | 8 | 10)) || (!input && id == 7);
    let released = id == 5 || (input && id == 9) || (!input && id == 8);
    let auto = if input {
        matches!(id, 8..=10)
    } else {
        matches!(id, 7 | 8)
    };
    let size = if append || id == 6 {
        8
    } else if id == 12 {
        4
    } else {
        0
    };
    Some(spec(
        size,
        false,
        usize::from(input && matches!(id, 7 | 10)),
        0,
        &if append {
            vec![Buffer { input: true, auto }]
        } else if released {
            vec![Buffer { input: false, auto }]
        } else {
            vec![]
        },
    ))
}
pub(super) fn manager(input: bool, id: u32) -> Option<CommandSpec> {
    if id > if input { 5 } else { 3 } {
        return None;
    }
    let open = matches!(id, 1 | 3 | 5);
    let auto = matches!(id, 2..=4);
    Some(spec(
        if open {
            if id == 5 { 24 } else { 16 }
        } else {
            0
        },
        open,
        usize::from(open),
        usize::from(open),
        &if open {
            vec![Buffer { input: false, auto }, Buffer { input: true, auto }]
        } else {
            vec![Buffer { input: false, auto }]
        },
    ))
}
pub(super) fn recorder(id: u32) -> Option<CommandSpec> {
    if id > 11 {
        return None;
    }
    Some(spec(
        if matches!(id, 3 | 6 | 7 | 8) {
            8
        } else if id == 11 {
            16
        } else {
            0
        },
        false,
        0,
        0,
        &if matches!(id, 3 | 8) {
            vec![Buffer {
                input: true,
                auto: id == 8,
            }]
        } else if matches!(id, 5 | 9) {
            vec![Buffer {
                input: false,
                auto: id == 9,
            }]
        } else {
            vec![]
        },
    ))
}
pub(super) fn device(id: u32) -> Option<CommandSpec> {
    if id > 20 || id == 9 {
        return None;
    }
    let buffers = if matches!(id, 1 | 2 | 7 | 8) {
        vec![Buffer {
            input: true,
            auto: matches!(id, 7 | 8),
        }]
    } else if matches!(id, 0 | 3 | 6 | 10 | 13 | 14) {
        vec![Buffer {
            input: false,
            auto: matches!(id, 6 | 10),
        }]
    } else {
        vec![]
    };
    Some(spec(
        if matches!(id, 1 | 7) {
            4
        } else if (15..=18).contains(&id) {
            8
        } else if id == 19 {
            1
        } else {
            0
        },
        false,
        0,
        0,
        &buffers,
    ))
}

pub(super) fn renderer_manager(id: u32) -> Option<CommandSpec> {
    Some(match id {
        0 => spec(72, true, 2, 1, &[]),
        1 => spec(52, false, 0, 0, &[]),
        2 => spec(8, false, 0, 1, &[]),
        3 => spec(80, true, 1, 1, &[]),
        4 => spec(16, false, 0, 1, &[]),
        _ => return None,
    })
}

pub(super) fn renderer(id: u32) -> Option<CommandSpec> {
    if id > 13 {
        return None;
    }
    // Update (4) and its AutoSelect form (10): output, performance, input.
    let auto = id == 10;
    Some(spec(
        if matches!(id, 8 | 12) { 4 } else { 0 },
        false,
        0,
        0,
        &if matches!(id, 4 | 10) {
            vec![
                Buffer { input: false, auto },
                Buffer { input: false, auto },
                Buffer { input: true, auto },
            ]
        } else {
            vec![]
        },
    ))
}
