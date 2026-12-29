use jinnxd_ipc::result::hipc;
use jinnxd_ipc::*;

fn message(
    send: &[(u32, u32, u32)],
    receive: &[(u32, u32, u32)],
    pointers: &[(u32, u32)],
) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(
        &(4u32
            | (pointers.len() as u32) << 16
            | (send.len() as u32) << 20
            | (receive.len() as u32) << 24)
            .to_le_bytes(),
    );
    bytes.extend_from_slice(&0u32.to_le_bytes());
    for (word0, word1) in pointers {
        bytes.extend_from_slice(&word0.to_le_bytes());
        bytes.extend_from_slice(&word1.to_le_bytes());
    }
    for (word0, word1, word2) in send.iter().chain(receive) {
        for word in [word0, word1, word2] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    bytes
}
#[test]
fn buffers_select_map_modes_and_align_output_pointers() {
    let bytes = message(&[(12, 0x40, 1)], &[(20, 0x80, 0)], &[(8 << 16, 0x100)]);
    let message = Message::decode(&bytes).unwrap();
    let args = [
        BufferArgument {
            input: true,
            transport: BufferTransport::MapAlias { mode: 1 },
        },
        BufferArgument {
            input: true,
            transport: BufferTransport::Pointer { fixed_size: None },
        },
        BufferArgument {
            input: false,
            transport: BufferTransport::Auto {
                mode: 0,
                fixed_size: None,
            },
        },
        BufferArgument {
            input: false,
            transport: BufferTransport::Pointer {
                fixed_size: Some(7),
            },
        },
    ];
    let prepared = prepare_buffers(
        &message,
        &args,
        BufferRange {
            address: 0x100,
            size: 64,
        },
        &[],
    )
    .unwrap();
    assert_eq!(
        prepared.ranges,
        vec![
            BufferRange {
                address: 0x40,
                size: 12
            },
            BufferRange {
                address: 0x100,
                size: 8
            },
            BufferRange {
                address: 0x80,
                size: 20
            },
            BufferRange {
                address: 0x130,
                size: 7
            }
        ]
    );
    assert_eq!(
        prepared.reply_pointers,
        vec![
            ReplyPointer {
                address: 0,
                size: 0,
                receive_index: 0
            },
            ReplyPointer {
                address: 0x130,
                size: 7,
                receive_index: 1
            }
        ]
    );
    let wrong = [BufferArgument {
        input: true,
        transport: BufferTransport::MapAlias { mode: 0 },
    }];
    assert_eq!(
        prepare_buffers(
            &message,
            &wrong,
            BufferRange {
                address: 0,
                size: 0
            },
            &[]
        )
        .unwrap_err(),
        hipc::INVALID_CMIF_REQUEST
    );
}
#[test]
fn auto_pointer_checks_precede_guest_access() {
    let bytes = message(&[], &[(0, 0, 0)], &[(24 << 16, 0x100)]);
    let message = Message::decode(&bytes).unwrap();
    let args = [
        BufferArgument {
            input: true,
            transport: BufferTransport::Pointer { fixed_size: None },
        },
        BufferArgument {
            input: false,
            transport: BufferTransport::Auto {
                mode: 0,
                fixed_size: None,
            },
        },
    ];
    assert_eq!(
        prepare_buffers(
            &message,
            &args,
            BufferRange {
                address: 0x100,
                size: 32
            },
            &[16]
        )
        .unwrap_err(),
        hipc::POINTER_BUFFER_TOO_SMALL
    );
    let prepared = prepare_buffers(
        &message,
        &args,
        BufferRange {
            address: 0x100,
            size: 64,
        },
        &[16],
    )
    .unwrap();
    assert_eq!(
        prepared.ranges[1],
        BufferRange {
            address: 0x130,
            size: 16
        }
    );
    assert_eq!(prepared.ranges[1].subrange(12, 4), Ok(0x13c));
    assert_eq!(
        prepared.ranges[1].subrange(12, 5),
        Err(hipc::INVALID_CMIF_REQUEST)
    );
}

#[test]
fn hle_receive_sizes_keep_signed_ranges_and_wrapping_cursor() {
    let mut bytes = vec![0; 56];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&(8u32 | (4 << 10)).to_le_bytes());
    bytes[36..38].copy_from_slice(&0x8000u16.to_le_bytes());
    bytes[38..40].copy_from_slice(&8u16.to_le_bytes());
    let message = Message::decode(&bytes).unwrap();
    let prepared = prepare_hle_receive(&message, CmifAlignment::MessageStart, 0x8000).unwrap();
    assert_eq!(
        prepared.ranges,
        vec![
            BufferRange {
                address: 0x8000,
                size: (-32768i64) as u64
            },
            BufferRange {
                address: 0,
                size: 8
            }
        ]
    );
    assert_eq!(
        prepared.reply_pointers,
        vec![
            ReplyPointer {
                address: 0x8000,
                size: 0x8000,
                receive_index: 0
            },
            ReplyPointer {
                address: 0,
                size: 8,
                receive_index: 1
            }
        ]
    );
}
