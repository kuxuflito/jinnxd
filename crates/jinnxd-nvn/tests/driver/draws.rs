//! Indirect arguments written by earlier GPU commands in the same submission.
use super::{
    copy,
    fixture::{Address, CPU_CACHED, CPU_UNCACHED, GPU_CACHED, Objects, Script, Value, run},
    state::{program_with_vertex, scene},
};
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;

const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const MOV_ZERO: u64 = 0x0100_0000_0007_f000;
const MOV_ONE: u64 = 0x0103_f800_0007_f000;
const EXIT: u64 = 0xe300_0000_0007_000f;

/// The point's X coordinate is a dynamically addressed base instance from CB0. Over a
/// three-texel viewport, X = 0 lands in texel 1 and X = 0.5 in texel 2, both inside a texel
/// rather than on an edge between two.
fn base_instance_point(script: &mut Script, objects: &Objects, offset: u64, fragment: &[u64]) {
    script.data(offset, &0x644u32.to_le_bytes());
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferBindUniformBuffer",
            &[buffer, Value(0), Value(0), Address(offset), Value(256)],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(3), Value(1)],
        );
    program_with_vertex(
        script,
        objects,
        &[
            (0x1326u64 << 50) | (3 << 34) | (7 << 16) | 5,
            (0x3be4u64 << 50) | (4 << 48) | (5 << 8) | (7 << 16),
            MOV_ZERO | 1,
            MOV_ZERO | 2,
            MOV_ONE | 3,
            0xeff1_8000_0707_ff00,
            EXIT,
        ],
        fragment,
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn arrays_indirect_reads_the_record_after_a_gpu_copy() {
    let (mut script, objects, target) = scene(1.0);
    let (_, records) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(
        records,
        &[1u32, 1, 3, 0.5f32.to_bits()]
            .map(u32::to_le_bytes)
            .concat(),
    );
    base_instance_point(
        &mut script,
        &objects,
        records + 0x300,
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    let indirect = records + 0x100;
    copy(&mut script, &objects, records, indirect, 16);
    let buffer = Address(objects.command_buffer);
    script
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(0)])
        .call(
            "nvnCommandBufferDrawArraysIndirect",
            &[buffer, Value(0), Value(0)],
        )
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)])
        .call(
            "nvnCommandBufferDrawArraysIndirect",
            &[buffer, Value(0), Address(indirect)],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(target, observed)
        .observe(target + 8, observed + 8);
    assert_eq!(
        run(&script).bytes(observed, 16),
        [BLUE, RED, RED, BLUE].concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn elements_indirect_reads_the_record_after_a_gpu_copy() {
    let (mut script, objects, target) = scene(1.0);
    let (_, records) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(
        records,
        &[1u32, 1, 2, 1.0f32.to_bits(), 0.5f32.to_bits()]
            .map(u32::to_le_bytes)
            .concat(),
    );
    let indices = records + 0x200;
    script.data(
        indices,
        &[0xffffu16, 0xffff, 1].map(u16::to_le_bytes).concat(),
    );
    // The vertex stage reads base instance for X and base vertex for W. The fragment
    // stage reads its own zero CB0 word 400 as green, so a fragment parameter leak turns yellow.
    // No vertex attributes are fetched, so the float bit pattern is a valid vertex offset.
    script.data(records + 0x300, &0x644u32.to_le_bytes());
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferBindUniformBuffer",
            &[
                buffer,
                Value(0),
                Value(0),
                Address(records + 0x300),
                Value(256),
            ],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(3), Value(1)],
        );
    program_with_vertex(
        &mut script,
        &objects,
        &[
            (0x1326u64 << 50) | (3 << 34) | (7 << 16) | 5,
            (0x3be4u64 << 50) | (4 << 48) | (5 << 8) | (7 << 16),
            MOV_ZERO | 1,
            MOV_ZERO | 2,
            MOV_ZERO | (0x640 << 20) | 5,
            (0x3be4u64 << 50) | (4 << 48) | (5 << 8) | (7 << 16) | 3,
            0xeff1_8000_0707_ff00,
            EXIT,
        ],
        &[
            MOV_ONE,
            MOV_ZERO | (0x640 << 20) | 5,
            (0x3be4u64 << 50) | (4 << 48) | (5 << 8) | (7 << 16) | 1,
            MOV_ZERO | 2,
            MOV_ONE | 3,
            EXIT,
        ],
    );
    let indirect = records + 0x100;
    copy(&mut script, &objects, records, indirect, 20);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetPrimitiveRestart",
            &[buffer, Value(1), Value(u16::MAX.into())],
        )
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(0)])
        .call(
            "nvnCommandBufferDrawElementsIndirect",
            &[buffer, Value(0), Value(1), Value(0), Value(0)],
        )
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)])
        .call(
            "nvnCommandBufferDrawElementsIndirect",
            &[
                buffer,
                Value(0),
                Value(1),
                Address(indices),
                Address(indirect),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(target, observed)
        .observe(target + 8, observed + 8);
    assert_eq!(
        run(&script).bytes(observed, 16),
        [BLUE, BLUE, RED, BLUE].concat(),
        "both vertex parameters position the point while fragment CB0 stays zero"
    );
}

/// Stores the two driver base words and the shader instance ID through storage slot zero.
fn base_words_program(script: &mut Script, objects: &Objects) {
    program_with_vertex(
        script,
        objects,
        &[
            load_constant(0, 0, 0x110),
            load_constant(0, 1, 0x114),
            load_constant(0, 2, 0x640),
            load_constant(0, 3, 0x644),
            (0x3bf6u64 << 50) | (255 << 39) | (0x2f8 << 20) | (7 << 16) | (255 << 8) | 4,
            store_word(2, 0),
            store_word(3, 4),
            store_word(4, 8),
            MOV_ZERO,
            MOV_ZERO | 1,
            MOV_ZERO | 2,
            MOV_ONE | 3,
            0xeff1_8000_0707_ff00,
            EXIT,
        ],
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
}

/// A bank no draw binds reads zero: bank 5, uniform binding 2, gives the fragment its color.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_bank_no_draw_binds_reads_zero() {
    let (mut script, objects, target) = scene(1.0);
    super::state::program(
        &mut script,
        &objects,
        &[
            load_constant(5, 0, 0),
            load_constant(5, 1, 4),
            load_constant(5, 2, 8),
            load_constant(5, 3, 12),
            EXIT,
        ],
    );
    super::state::point(&mut script, &objects, 0);
    assert_eq!(
        super::state::pixels(&mut script, &objects, target),
        [[0; 4], BLUE, BLUE, BLUE].concat()
    );
}

/// A storage buffer whose address a shader reads from a game uniform buffer is the one at the
/// address the uniform buffer holds at each draw: an inline update of the address between two
/// draws, with no bind, sends the second draw's store to the other buffer.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_storage_address_in_a_uniform_buffer_is_read_at_each_draw() {
    let (mut script, objects, _) = scene(1.0);
    let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (uniform, first, second, update) = (data, data + 0x200, data + 0x300, data + 0x400);
    script.pointer(uniform, first).pointer(update, second);
    // Bank 3 is uniform binding 0; the store goes through the address in r0:r1.
    program_with_vertex(
        &mut script,
        &objects,
        &[
            load_constant(3, 0, 0),
            load_constant(3, 1, 4),
            MOV_ONE | 4,
            store_word(4, 0),
            MOV_ZERO,
            MOV_ZERO | 1,
            MOV_ZERO | 2,
            MOV_ONE | 3,
            0xeff1_8000_0707_ff00,
            EXIT,
        ],
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    let buffer = Address(objects.command_buffer);
    let draw = [buffer, Value(0), Value(0), Value(1)];
    script
        .call(
            "nvnCommandBufferBindUniformBuffer",
            &[buffer, Value(0), Value(0), Address(uniform), Value(256)],
        )
        .call("nvnCommandBufferDrawArrays", &draw)
        .call(
            "nvnCommandBufferUpdateUniformBuffer",
            &[
                buffer,
                Address(uniform),
                Value(256),
                Value(0),
                Value(8),
                Address(update),
            ],
        )
        .call("nvnCommandBufferDrawArrays", &draw);
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(first, observed)
        .observe(second, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 4), 1.0f32.to_le_bytes());
    assert_eq!(finished.bytes(observed + 8, 4), 1.0f32.to_le_bytes());
}

#[test]
#[ignore = "requires headless Vulkan"]
fn direct_draws_supply_bases_and_start_instance_ids_at_zero() {
    let (mut script, objects, _) = scene(1.0);
    let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(data, &0u16.to_le_bytes());
    base_words_program(&mut script, &objects);
    let buffer = Address(objects.command_buffer);
    let output = data + 0x100;
    script.call(
        "nvnCommandBufferBindStorageBuffer",
        &[buffer, Value(0), Value(0), Address(output), Value(12)],
    );
    let negative = u64::from((-2i32) as u32);
    let draws: [(&str, &[super::fixture::Argument], [u32; 3]); 5] = [
        (
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(5), Value(1)],
            [0, 0, 0],
        ),
        (
            "nvnCommandBufferDrawArraysInstanced",
            &[buffer, Value(0), Value(5), Value(1), Value(7), Value(1)],
            [0, 7, 0],
        ),
        (
            "nvnCommandBufferDrawElementsBaseVertex",
            &[
                buffer,
                Value(0),
                Value(1),
                Value(1),
                Address(data),
                Value(negative),
            ],
            [(-2i32) as u32, 0, 0],
        ),
        (
            "nvnCommandBufferDrawElementsInstanced",
            &[
                buffer,
                Value(0),
                Value(1),
                Value(1),
                Address(data),
                Value(negative),
                Value(9),
                Value(1),
            ],
            [(-2i32) as u32, 9, 0],
        ),
        (
            "nvnCommandBufferDrawElements",
            &[buffer, Value(0), Value(1), Value(1), Address(data)],
            [0, 0, 0],
        ),
    ];
    for (index, (entry, arguments, _)) in draws.iter().enumerate() {
        script.call(entry, arguments);
        copy(
            &mut script,
            &objects,
            output,
            data + 0x200 + index as u64 * 16,
            12,
        );
    }
    script.submit_and_wait(&objects);
    let observed = script.storage(5 * 16);
    for index in 0..5 {
        let address = data + 0x200 + index * 16;
        script
            .observe(address, observed + index * 16)
            .observe(address + 8, observed + index * 16 + 8);
    }
    let finished = run(&script);
    for (index, (_, _, expected)) in draws.iter().enumerate() {
        assert_eq!(
            finished.bytes(observed + index as u64 * 16, 12),
            expected.map(u32::to_le_bytes).concat()
        );
    }
}

/// `mov rN, c[bank][byte]`: bank 3 is uniform binding 0 of the stage, bank 0 the driver's
/// constants.
pub(super) fn load_constant(bank: u64, register: u64, byte: u64) -> u64 {
    (0x1326u64 << 50) | (bank << 34) | ((byte / 4) << 20) | (7 << 16) | register
}
/// `stg.e [r0 + byte], rN`: a store through the address in r0:r1.
pub(super) fn store_word(register: u64, byte: u64) -> u64 {
    (0x3bb6u64 << 50) | (4 << 48) | (1 << 45) | (byte << 20) | (7 << 16) | register
}
/// A vertex program that runs `body`, then stores `registers` in order to storage buffer 0,
/// whose address the driver's constants hold at 0x110.
fn store_words_program(script: &mut Script, objects: &Objects, body: &[u64], registers: &[u64]) {
    let mut vertex = vec![load_constant(0, 0, 0x110), load_constant(0, 1, 0x114)];
    vertex.extend_from_slice(body);
    vertex.extend(
        registers
            .iter()
            .enumerate()
            .map(|(index, &register)| store_word(register, 4 * index as u64)),
    );
    vertex.extend([
        MOV_ZERO,
        MOV_ZERO | 1,
        MOV_ZERO | 2,
        MOV_ONE | 3,
        0xeff1_8000_0707_ff00,
        EXIT,
    ]);
    program_with_vertex(
        script,
        objects,
        &vertex,
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
}
fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Uniform updates between draws reach only the draws after them: an update inside a bound
/// block, a second update of the same bytes, and an update of a block bound at another binding
/// and offset. Pool storage holds the last bytes after the fence.
#[test]
#[ignore = "requires headless Vulkan"]
fn uniform_updates_between_draws_reach_only_later_draws() {
    let (mut script, objects, _) = scene(1.0);
    let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (uniform, second_block) = (data, data + 0x100);
    let outputs = [data + 0x200, data + 0x300, data + 0x400];
    let payloads = [data + 0x500, data + 0x510, data + 0x520];
    script
        .data(uniform, &words(&[1, 2, 3]))
        .data(second_block, &words(&[4]))
        .data(payloads[0], &words(&[20]))
        .data(payloads[1], &words(&[21]))
        .data(payloads[2], &words(&[40]));
    // Binding 0 is bank 3, binding 1 bank 4.
    store_words_program(
        &mut script,
        &objects,
        &[
            load_constant(3, 2, 0),
            load_constant(3, 3, 4),
            load_constant(3, 4, 8),
            load_constant(4, 5, 0),
        ],
        &[2, 3, 4, 5],
    );
    let buffer = Address(objects.command_buffer);
    let update = |address: u64, payload: u64| {
        [
            buffer,
            Address(address),
            Value(4),
            Value(0),
            Value(4),
            Address(payload),
        ]
    };
    script
        .call(
            "nvnCommandBufferBindUniformBuffer",
            &[buffer, Value(0), Value(0), Address(uniform), Value(0x100)],
        )
        .call(
            "nvnCommandBufferBindUniformBuffer",
            &[
                buffer,
                Value(0),
                Value(1),
                Address(second_block),
                Value(0x100),
            ],
        );
    let draws: [&[(u64, u64)]; 3] = [
        &[],
        &[(uniform + 4, payloads[0])],
        &[(uniform + 4, payloads[1]), (second_block, payloads[2])],
    ];
    for (output, updates) in outputs.into_iter().zip(draws) {
        for &(address, payload) in updates {
            script.call(
                "nvnCommandBufferUpdateUniformBuffer",
                &update(address, payload),
            );
        }
        script
            .call(
                "nvnCommandBufferBindStorageBuffer",
                &[buffer, Value(0), Value(0), Address(output), Value(16)],
            )
            .call(
                "nvnCommandBufferDrawArrays",
                &[buffer, Value(0), Value(0), Value(1)],
            );
    }
    script.submit_and_wait(&objects);

    let finished = run(&script);
    assert_eq!(finished.bytes(outputs[0], 16), words(&[1, 2, 3, 4]));
    assert_eq!(finished.bytes(outputs[1], 16), words(&[1, 20, 3, 4]));
    assert_eq!(finished.bytes(outputs[2], 16), words(&[1, 21, 3, 40]));
    assert_eq!(finished.bytes(uniform, 12), words(&[1, 21, 3]));
    assert_eq!(finished.bytes(second_block, 4), words(&[40]));
}

/// A draw in a later submission reads the bytes the CPU wrote into a bound uniform block of a
/// CPU-cached pool before submitting it, with the binding kept from the earlier submission.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_writes_before_a_submission_reach_kept_uniform_bindings() {
    let (mut script, objects, _) = scene(1.0);
    let (_, uniform) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x1000);
    let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let outputs = [data, data + 0x100];
    let payload = data + 0x200;
    script
        .data(uniform, &words(&[7]))
        .data(payload, &words(&[9]));
    store_words_program(&mut script, &objects, &[load_constant(3, 2, 0)], &[2]);
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferBindUniformBuffer",
        &[buffer, Value(0), Value(0), Address(uniform), Value(0x100)],
    );
    for (index, output) in outputs.into_iter().enumerate() {
        if index != 0 {
            script.copy_words(payload, uniform, 1);
        }
        script
            .call(
                "nvnCommandBufferBindStorageBuffer",
                &[buffer, Value(0), Value(0), Address(output), Value(16)],
            )
            .call(
                "nvnCommandBufferDrawArrays",
                &[buffer, Value(0), Value(0), Value(1)],
            );
        script.submit_and_wait(&objects);
    }

    let finished = run(&script);
    assert_eq!(finished.bytes(outputs[0], 4), words(&[7]));
    assert_eq!(finished.bytes(outputs[1], 4), words(&[9]));
}

/// A draw that reads a uniform block a GPU copy wrote earlier in the same submission, and that
/// an update then changed, reads both: the copy has not reached memory when the draw is
/// recorded, so the draw cannot read the block's bytes from memory.
#[test]
#[ignore = "requires headless Vulkan"]
fn uniform_updates_after_a_gpu_write_keep_its_bytes() {
    let (mut script, objects, _) = scene(1.0);
    let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (uniform, copied, payload, output) = (data, data + 0x100, data + 0x110, data + 0x200);
    script
        .data(uniform, &words(&[1, 2, 3]))
        .data(copied, &words(&[30]))
        .data(payload, &words(&[20]));
    store_words_program(
        &mut script,
        &objects,
        &[
            load_constant(3, 2, 0),
            load_constant(3, 3, 4),
            load_constant(3, 4, 8),
        ],
        &[2, 3, 4],
    );
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferBindUniformBuffer",
            &[buffer, Value(0), Value(0), Address(uniform), Value(0x100)],
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Address(copied),
                Address(uniform + 8),
                Value(4),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferUpdateUniformBuffer",
            &[
                buffer,
                Address(uniform),
                Value(0x100),
                Value(4),
                Value(4),
                Address(payload),
            ],
        )
        .call(
            "nvnCommandBufferBindStorageBuffer",
            &[buffer, Value(0), Value(0), Address(output), Value(12)],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        );
    script.submit_and_wait(&objects);

    let finished = run(&script);
    assert_eq!(finished.bytes(output, 12), words(&[1, 20, 30]));
    assert_eq!(finished.bytes(uniform, 12), words(&[1, 20, 30]));
}

/// Each of several draws that read a uniform buffer at fixed and at computed offsets sees the
/// updates before it and none after it, for a bound range a version copies whole and for a larger
/// one, whose updates reach the draws through an update window: one past the bytes read at fixed
/// offsets, one that includes them, and none once the updates lie too far apart for a version.
#[test]
#[ignore = "requires headless Vulkan"]
fn uniform_updates_reach_reads_at_computed_offsets() {
    const FIRST: u64 = 0xa4;
    const SECOND: u64 = 0xf0;
    const THIRD: u64 = 0xf8;
    for bound in [0x100, 0x2000] {
        let (mut script, objects, _) = scene(1.0);
        let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x4000);
        let (uniform, outputs, payloads) = (data, data + 0x3000, data + 0x3100);
        let last = bound - 4;
        // The words at 0x80 and 0x84 hold the offsets of the two words the program stores.
        script
            .data(uniform + 0x80, &words(&[FIRST as u32, SECOND as u32]))
            .data(uniform + FIRST, &words(&[1]))
            .data(uniform + SECOND, &words(&[2]))
            .data(uniform + THIRD, &words(&[3]))
            .data(uniform + last, &words(&[4]));
        // `ldc r<to>, c[3][r<from>]`
        let computed = |to: u64, from: u64| {
            0xef90_0000_0000_0000 | (4 << 48) | (3 << 36) | (from << 8) | (7 << 16) | to
        };
        store_words_program(
            &mut script,
            &objects,
            &[
                load_constant(3, 5, 0x80),
                load_constant(3, 6, 0x84),
                computed(7, 5),
                computed(8, 6),
            ],
            &[7, 8],
        );
        let buffer = Address(objects.command_buffer);
        script.call(
            "nvnCommandBufferBindUniformBuffer",
            &[buffer, Value(0), Value(0), Address(uniform), Value(bound)],
        );
        // The updates before each draw, as an offset and a word, and the words the draw stores.
        let draws = [
            (vec![], [1, 2]),
            (vec![(FIRST, 11)], [11, 2]),
            (vec![(0x84, THIRD)], [11, 3]),
            (vec![(THIRD, 13)], [11, 13]),
            (vec![(last, 14), (0x84, last)], [11, 14]),
        ];
        let mut payload = payloads;
        for (index, (updates, _)) in draws.iter().enumerate() {
            for &(offset, word) in updates {
                script.data(payload, &words(&[word as u32])).call(
                    "nvnCommandBufferUpdateUniformBuffer",
                    &[
                        buffer,
                        Address(uniform),
                        Value(bound),
                        Value(offset),
                        Value(4),
                        Address(payload),
                    ],
                );
                payload += 4;
            }
            let output = outputs + index as u64 * 0x20;
            script
                .call(
                    "nvnCommandBufferBindStorageBuffer",
                    &[buffer, Value(0), Value(0), Address(output), Value(8)],
                )
                .call(
                    "nvnCommandBufferDrawArrays",
                    &[buffer, Value(0), Value(0), Value(1)],
                );
        }
        script.submit_and_wait(&objects);

        let finished = run(&script);
        for (index, (_, stored)) in draws.iter().enumerate() {
            assert_eq!(
                finished.bytes(outputs + index as u64 * 0x20, 8),
                words(stored),
                "bound {bound:#x}, draw {index}"
            );
        }
        for (offset, word) in [(FIRST, 11), (0x84, last as u32), (THIRD, 13), (last, 14)] {
            assert_eq!(
                finished.bytes(uniform + offset, 4),
                words(&[word]),
                "bound {bound:#x}, offset {offset:#x}"
            );
        }
    }
}

/// Binds outlive their pool. A program that chooses its bank at run time draws while a uniform
/// buffer it does not reach is in no pool, then reads that buffer once a pool too small for all of
/// it is over its start. A store through a storage buffer in no pool changes no unbound bank.
#[test]
#[ignore = "requires headless Vulkan"]
fn buffer_binds_can_outlive_their_pool() {
    const SMALL_POOL: u64 = 0x1000;
    let (mut script, objects, _) = scene(1.0);
    let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    // No other pool shares a unit of address space with the released pool.
    script.align_storage(SEGMENT_UNIT_BYTES);
    let flags = CPU_UNCACHED | GPU_CACHED;
    let (released_pool, released) = script.pool(objects.device, flags, 2 * SMALL_POOL);
    script.align_storage(SEGMENT_UNIT_BYTES);
    let selectors = [data, data + 0x100];
    let outputs = data + 0x200;
    let leftover = released + SMALL_POOL - 0x100;
    // The word at 0x80 names a bank in its high half: bank 3, then the leftover bank 4.
    script
        .data(selectors[0], &words(&[5]))
        .data(selectors[0] + 0x80, &words(&[3 << 16]))
        .data(selectors[1] + 0x80, &words(&[4 << 16]))
        .data(outputs, &words(&[!0; 8]))
        .data(leftover, &words(&[7]));
    // r5 = c[3][0x80], `ldc.is r6, c[0][r5]`, r7 = c[5][0], where no buffer is bound.
    let computed_bank = 0xef90_0000_0000_0000 | (4 << 48) | (2 << 44) | (5 << 8) | (7 << 16) | 6;
    store_words_program(
        &mut script,
        &objects,
        &[
            load_constant(3, 5, 0x80),
            computed_bank,
            load_constant(5, 7, 0),
        ],
        &[6, 7],
    );
    let buffer = Address(objects.command_buffer);
    let uniform = |script: &mut Script, binding, address, size| {
        script.call(
            "nvnCommandBufferBindUniformBuffer",
            &[
                buffer,
                Value(0),
                Value(binding),
                Address(address),
                Value(size),
            ],
        );
    };
    let draw = |script: &mut Script, storage| {
        script
            .call(
                "nvnCommandBufferBindStorageBuffer",
                &[buffer, Value(0), Value(0), Address(storage), Value(8)],
            )
            .call(
                "nvnCommandBufferDrawArrays",
                &[buffer, Value(0), Value(0), Value(1)],
            );
    };
    uniform(&mut script, 0, selectors[0], 0x100);
    uniform(&mut script, 1, leftover, 0x200);
    script.submit_and_wait(&objects);
    script.call("nvnMemoryPoolFinalize", &[Address(released_pool)]);
    draw(&mut script, released);
    script.submit_and_wait(&objects);
    draw(&mut script, outputs);
    script.submit_and_wait(&objects);
    script.pool_over(objects.device, flags, released, SMALL_POOL);
    uniform(&mut script, 0, selectors[1], 0x100);
    draw(&mut script, outputs + 0x10);
    script.submit_and_wait(&objects);

    let memory = run(&script);
    assert_eq!(memory.bytes(outputs, 8), words(&[5, 0]));
    assert_eq!(memory.bytes(outputs + 0x10, 8), words(&[7, 0]));
}

#[test]
#[ignore = "requires headless Vulkan with drawIndirectCount"]
fn gpu_count_selects_indexed_records_with_distinct_instances() {
    let (mut script, objects, target) = scene(1.0);
    let (_, records) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let buffer = Address(objects.command_buffer);
    program_with_vertex(
        &mut script,
        &objects,
        &[
            load_constant(0, 0, 0x644),
            MOV_ZERO | 1,
            MOV_ZERO | 2,
            MOV_ONE | 3,
            0xeff1_8000_0707_ff00,
            EXIT,
        ],
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    let stride = 24;
    for (index, x) in [-0.75f32, 0.25, 0.75].into_iter().enumerate() {
        script.data(
            records + index as u64 * stride,
            &[1, 1, 0, 0, x.to_bits()].map(u32::to_le_bytes).concat(),
        );
    }
    script.data(records + 128, &2u32.to_le_bytes());
    let count = records + 256;
    copy(&mut script, &objects, records + 128, count, 4);
    script
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(4), Value(1)],
        )
        .call(
            "nvnCommandBufferMultiDrawElementsIndirectCount",
            &[
                buffer,
                Value(0),
                Value(1),
                Address(records + 512),
                Address(records),
                Address(count),
                Value(3),
                Value(stride),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(target, observed)
        .observe(target + 8, observed + 8);
    assert_eq!(
        run(&script).bytes(observed, 16),
        [RED, BLUE, RED, BLUE].concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan with drawIndirectCount"]
fn gpu_count_selects_array_records_with_distinct_instances() {
    let (mut script, objects, target) = scene(1.0);
    let (_, records) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let buffer = Address(objects.command_buffer);
    program_with_vertex(
        &mut script,
        &objects,
        &[
            load_constant(0, 0, 0x644),
            MOV_ZERO | 1,
            MOV_ZERO | 2,
            MOV_ONE | 3,
            0xeff1_8000_0707_ff00,
            EXIT,
        ],
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    let stride = 20;
    for (index, x) in [-0.75f32, 0.25, 0.75].into_iter().enumerate() {
        script.data(
            records + index as u64 * stride,
            &[1, 1, 0, x.to_bits()].map(u32::to_le_bytes).concat(),
        );
    }
    script.data(records + 128, &2u32.to_le_bytes());
    let count = records + 256;
    copy(&mut script, &objects, records + 128, count, 4);
    script
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(4), Value(1)],
        )
        .call(
            "nvnCommandBufferMultiDrawArraysIndirectCount",
            &[
                buffer,
                Value(0),
                Address(records),
                Address(count),
                Value(3),
                Value(stride),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(target, observed)
        .observe(target + 8, observed + 8);
    assert_eq!(
        run(&script).bytes(observed, 16),
        [RED, BLUE, RED, BLUE].concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn empty_draws_skip_indirect_reads_and_mesh_programs() {
    let mut script = Script::api_231();
    let objects = script.device();
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferDrawMeshTasks",
        &[buffer, Value(8), Value(0)],
    );
    for maximum in [0, u64::from(u32::MAX)] {
        script.call(
            "nvnCommandBufferMultiDrawElementsIndirectCount",
            &[
                buffer,
                Value(0),
                Value(1),
                Value(0),
                Value(0),
                Value(0),
                Value(maximum),
                Value(0),
            ],
        );
    }
    let wait = script.submit_and_wait(&objects);
    let result = run(&script).u64(wait);
    assert!(matches!(
        result,
        super::fixture::ALREADY_SIGNALED | super::fixture::CONDITION_SATISFIED
    ));
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn nonzero_mesh_base_fails_at_the_draw_in_submission() {
    use std::error::Error;
    let mut script = Script::api_231();
    let objects = script.device();
    script.call(
        "nvnCommandBufferDrawMeshTasks",
        &[Address(objects.command_buffer), Value(1), Value(1)],
    );
    script.submit_and_wait(&objects);
    let Some(jinnxd_gpu::ChannelError::HostDriver(error)) =
        super::fixture::run_on_host(|_| &script).err()
    else {
        panic!("expected a host-driver failure");
    };
    let refused = error
        .source()
        .unwrap()
        .downcast_ref::<jinnxd_gpu::HostDriverUnsupported>()
        .unwrap();
    assert_eq!(refused.entry, "nvnCommandBufferDrawMeshTasks");
}
