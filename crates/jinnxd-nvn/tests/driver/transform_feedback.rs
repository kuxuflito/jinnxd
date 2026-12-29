//! Transform feedback through its real entries: what a program's control section captures, and
//! the byte positions an end writes to the control buffer.
use super::{
    fixture::{Address, CPU_UNCACHED, GPU_CACHED, Objects, Script, Value, run},
    state::{
        RED, ampere, bind_ampere_program, pixels, point, position_bytes, positions,
        program_with_vertex, scene_targets,
    },
};

/// Vertex instructions that store attribute 0 to the position and to generic output 0.
const VERTEX: [u64; 4] = [
    0xefd9_8000_0807_ff00,
    0xeff1_8000_0707_ff00,
    0xeff1_8000_0807_ff00,
    0xe300_0000_0007_000f,
];
/// Fragment instructions that write opaque red.
const FRAGMENT: [u64; 5] = [
    0x0103_f800_0007_f000,
    0x0100_0000_0007_f001,
    0x0100_0000_0007_f002,
    0x0103_f800_0007_f003,
    0xe300_0000_0007_000f,
];
/// The control section's transform feedback fields: buffer 0's first entry, its component
/// count, its stride and its entry count.
const FIRST_OUTPUT: u64 = 0xdc;
const FIRST_COMPONENTS: u64 = 0x4dc;
const STRIDES: u64 = 0x6dc;
const COUNTS: u64 = 0x6e8;
/// The entry of generic output 0.
const GENERIC_0: u8 = 0x20;
/// Bytes transform feedback writes for one vertex.
pub(super) const VERTEX_BYTES: u64 = 16;
const UNWRITTEN: u8 = 0xaa;

/// The program a capture scene draws with, by the console its control section is for and the
/// form of its layout.
#[derive(Clone, Copy)]
pub(super) enum CaptureProgram {
    /// A Switch 1 control section, whose fields hold the layout.
    Switch1,
    /// A Switch 2 control section whose layout block lists output words.
    Switch2Words,
    /// A Switch 2 control section whose layout block names outputs.
    Switch2Outputs,
}

impl CaptureProgram {
    /// The Switch 2 programs, which need a device with task and mesh shaders.
    pub(super) const SWITCH2: [Self; 2] = [Self::Switch2Words, Self::Switch2Outputs];
}

/// A scene that draws `vertices` as points with a program whose control section captures each
/// vertex's position into transform feedback buffer 0.
pub(super) fn capture_scene(program: CaptureProgram, vertices: &[[f32; 4]]) -> (Script, Objects) {
    const GENERIC_0_WORDS: [u8; 4] = [GENERIC_0, GENERIC_0 + 1, GENERIC_0 + 2, GENERIC_0 + 3];
    const GENERIC_0_OUTPUT: u8 = 32;
    let control = match program {
        CaptureProgram::Switch1 => {
            let (mut script, objects, _) = scene_targets(Script::default(), None);
            positions(&mut script, &objects, vertices);
            let control = program_with_vertex(&mut script, &objects, &VERTEX, &FRAGMENT);
            script
                .data(control + FIRST_OUTPUT, &[GENERIC_0])
                .data(control + FIRST_COMPONENTS, &[4])
                .data(control + STRIDES, &(VERTEX_BYTES as u16).to_le_bytes())
                .data(control + COUNTS, &[1]);
            return (script, objects);
        }
        CaptureProgram::Switch2Words => ampere_capture_control(true, &GENERIC_0_WORDS),
        CaptureProgram::Switch2Outputs => ampere_capture_control(false, &[GENERIC_0_OUTPUT]),
    };
    let (script, objects, _) = ampere_scene(vertices, control);
    (script, objects)
}

/// Each begin captures from byte zero, consecutive draws capture one after another, and each
/// end writes every buffer's byte position from byte 4 of its control buffer.
#[test]
#[ignore = "requires headless Vulkan"]
fn captures_restart_at_each_begin_and_ends_write_byte_positions() {
    check_captures_and_end_positions(CaptureProgram::Switch1);
}

/// Switch 2 layouts in either form capture and write byte positions as Switch 1 layouts do.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn switch2_layouts_restart_captures_and_write_byte_positions() {
    for program in CaptureProgram::SWITCH2 {
        check_captures_and_end_positions(program);
    }
}

fn check_captures_and_end_positions(program: CaptureProgram) {
    let vertices = [
        [0.25, 0.5, 0.0, 1.0],
        [-0.5, 0.75, 0.0, 1.0],
        [0.125, -0.25, 0.0, 1.0],
    ];
    let (mut script, objects) = capture_scene(program, &vertices);
    let (_, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (captured, ends) = (storage, storage + 0x100);
    script.data(storage, &[UNWRITTEN; 0x200]);
    let buffer = Address(objects.command_buffer);
    let draw = |script: &mut Script, first: u64, count: u64| {
        script.call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(first), Value(count)],
        );
    };
    script.call(
        "nvnCommandBufferBindTransformFeedbackBuffer",
        &[buffer, Value(0), Address(captured), Value(0x100)],
    );
    script.call(
        "nvnCommandBufferBeginTransformFeedback",
        &[buffer, Address(ends)],
    );
    draw(&mut script, 0, 2);
    draw(&mut script, 2, 1);
    script.call(
        "nvnCommandBufferEndTransformFeedback",
        &[buffer, Address(ends)],
    );
    script.call(
        "nvnCommandBufferBeginTransformFeedback",
        &[buffer, Address(ends + 0x20)],
    );
    draw(&mut script, 1, 1);
    script.call(
        "nvnCommandBufferEndTransformFeedback",
        &[buffer, Address(ends + 0x20)],
    );
    script.submit_and_wait(&objects);
    let observed = script.object();
    let captured_bytes = 4 * VERTEX_BYTES;
    for offset in (0..captured_bytes).step_by(8) {
        script.observe(captured + offset, observed + offset);
    }
    for offset in (0..0x40).step_by(8) {
        script.observe(ends + offset, observed + captured_bytes + offset);
    }
    let finished = run(&script);
    let bytes = finished.bytes(observed, (captured_bytes + 0x40) as usize);
    let (captured, ends) = bytes.split_at(captured_bytes as usize);
    let expected = position_bytes(&[vertices[1], vertices[1], vertices[2]]);
    assert_eq!(&captured[..3 * VERTEX_BYTES as usize], expected);
    assert_eq!(captured[3 * VERTEX_BYTES as usize..], [UNWRITTEN; 16]);
    let positions = |end: &[u8]| -> Vec<u32> {
        end[4..20]
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    };
    assert_eq!(ends[..4], [UNWRITTEN; 4]);
    assert_eq!(positions(&ends[..0x20]), [3 * VERTEX_BYTES as u32, 0, 0, 0]);
    assert_eq!(positions(&ends[0x20..]), [VERTEX_BYTES as u32, 0, 0, 0]);
}

/// An Ampere vertex program that stores attribute 0 to the position and to generic output 0.
fn ampere_vertex() -> Vec<u64> {
    let mut vertex = vec![0; 16];
    vertex[0] = 0x481;
    vertex.extend(
        [
            [0x0000_80ff_ff00_7321, ampere::SCHEDULE | 0xc00], // ALD.128 R0, a[0x80]
            [0x0000_7000_ff00_7322, ampere::SCHEDULE | 0xcff], // AST.128 a[0x70], R0
            [0x0000_8000_ff00_7322, ampere::SCHEDULE | 0xcff], // AST.128 a[0x80], R0
            ampere::EXIT,
        ]
        .into_iter()
        .flatten(),
    );
    vertex
}

/// The fields of an Ampere control section that locate its transform feedback block: the
/// buffer count, whether the block lists output words, and the block's offset.
const AMPERE_BUFFERS: usize = 0x54;
const AMPERE_WORD_LISTS: usize = 0xa7;
const AMPERE_BLOCK: usize = 0xc4;
/// The bytes of the control's fields, after which the test places the block.
const AMPERE_FIELD_BYTES: usize = 0xd8;

/// A vertex control section whose block lays out buffer 0 with `entries` and a stride of one
/// position. `word_lists` makes each entry an output word; otherwise each entry names an output
/// whose four components the buffer captures.
fn ampere_capture_control(word_lists: bool, entries: &[u8]) -> Vec<u8> {
    let mut control = vec![0; AMPERE_FIELD_BYTES];
    control[AMPERE_BUFFERS] = 1;
    control[AMPERE_WORD_LISTS] = u8::from(word_lists);
    control[AMPERE_BLOCK..AMPERE_BLOCK + 4]
        .copy_from_slice(&(AMPERE_FIELD_BYTES as u32).to_le_bytes());
    let components = if word_lists { 0 } else { 4 };
    control.extend(1u32.to_le_bytes());
    control.extend((VERTEX_BYTES as u16).to_le_bytes());
    control.extend([0, entries.len() as u8]);
    control.extend(entries);
    control.extend(vec![0; entries.len()]);
    control.extend(vec![components; entries.len()]);
    control
}

/// An API 231 scene that draws `vertices` as points with the vertex program under `control` and
/// a red fragment program; returns the script, its objects and the colour target's storage.
fn ampere_scene(vertices: &[[f32; 4]], control: Vec<u8>) -> (Script, Objects, u64) {
    let (mut script, objects, target) = scene_targets(Script::api_231(), None);
    positions(&mut script, &objects, vertices);
    let mut fragment = vec![0; 16];
    fragment[0] = 0x1482;
    fragment[9] = 0xf;
    fragment.extend(ampere::red().into_iter().flatten());
    bind_ampere_program(
        &mut script,
        &objects,
        &[
            (0, ampere_vertex(), control),
            (1, fragment, vec![0; AMPERE_FIELD_BYTES]),
        ],
    );
    (script, objects, target)
}

/// A Switch 2 layout that lists a word no capture holds, here the layer, still draws outside a
/// capture.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn uncapturable_layout_words_leave_draws_outside_captures() {
    const LAYER_WORD: u8 = 0x19;
    let control =
        ampere_capture_control(true, &[LAYER_WORD, GENERIC_0, GENERIC_0 + 1, GENERIC_0 + 2]);
    let (mut script, objects, target) = ampere_scene(&[[0.0, 0.0, 0.0, 1.0]], control);
    point(&mut script, &objects, 0);
    assert_eq!(pixels(&mut script, &objects, target)[..4], RED);
}
