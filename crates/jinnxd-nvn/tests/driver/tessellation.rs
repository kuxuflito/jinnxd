//! Draws whose programs have tessellation stages.
use super::{
    fixture::{Address, CPU_UNCACHED, GPU_CACHED, Objects, Release, Script, Value},
    state::{
        CODE_OFFSET, CONSTANTS_OFFSET, CONTROL_BYTES, EXIT, FRAGMENT, FRAGMENT_COLOR_OUTPUTS,
        MOV_ONE, MOV_ZERO, RED, StageKind, TESSELLATION_CONTROL, TESSELLATION_EVALUATION, VERTEX,
        WIDTH, ampere, bind_ampere_program, control_section, pixels, positions, scene_targets,
        set_and_bind_program, shader_data, shader_storage,
    },
};

const BLUE: [u8; 4] = [0, 0, 255, 255];
/// `NVN_DRAW_PRIMITIVE_PATCHES`.
const PATCHES: u64 = 14;
/// `NVN_FRONT_FACE_CW` and `NVN_FRONT_FACE_CCW`.
const FRONT_CLOCKWISE: u64 = 0;
const FRONT_COUNTERCLOCKWISE: u64 = 1;

/// The OpenGL values of a control section's tessellation parameters.
const TRIANGLES: u32 = 4;
const QUADS: u32 = 7;
const EQUAL_SPACING: u32 = 0x202;
const CLOCKWISE: u32 = 0x900;
const COUNTERCLOCKWISE: u32 = 0x901;

/// A tessellation stage's patch type, spacing, point mode and winding, and which of them the
/// stage sets.
type Parameters = ([u32; 4], [u32; 4]);
const NONE_SET: Parameters = ([0; 4], [0; 4]);

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().copied().flat_map(u32::to_le_bytes).collect()
}

/// Sets the viewport and scissor to the whole target and culls back faces.
fn cover_target_culling_back(script: &mut Script, objects: &Objects, front: u64) {
    const CULL_BACK: u64 = 2;
    let buffer = Address(objects.command_buffer);
    let polygon = Address(script.object());
    script
        .call("nvnPolygonStateSetDefaults", &[polygon])
        .call("nvnPolygonStateSetCullFace", &[polygon, Value(CULL_BACK)])
        .call("nvnPolygonStateSetFrontFace", &[polygon, Value(front)])
        .call("nvnCommandBufferBindPolygonState", &[buffer, polygon])
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(WIDTH), Value(1)],
        );
}

/// `ALD`: loads `count` words from `register` on, from attribute `offset` of the vertex in
/// `vertex`, or of the patch.
fn ampere_load((register, count): (u64, u64), offset: u64, vertex: Option<u64>) -> [u64; 2] {
    let vertex = vertex.unwrap_or(ZERO_REGISTER);
    [
        0x7321 | register << 16 | ZERO_REGISTER << 24 | vertex << 32 | offset << 40,
        ampere::SCHEDULE | (count - 1) << 10,
    ]
}
/// `AST`: stores `count` words from `register` on to attribute `offset` of the vertex, or of the
/// patch for `patch`.
fn ampere_store((register, count): (u64, u64), offset: u64, patch: bool) -> [u64; 2] {
    [
        0x7322 | ZERO_REGISTER << 24 | register << 32 | offset << 40,
        ampere::SCHEDULE | (count - 1) << 10 | u64::from(patch) << 12 | ZERO_REGISTER,
    ]
}

const ZERO_REGISTER: u64 = 0xff;
const POSITION: u64 = 0x70;
const FIRST_GENERIC: u64 = 0x80;
const INNER_LEVELS: u64 = 0x10;
const TESSELLATION_COORDINATES: u64 = 0x2f0;

/// An indexed indirect draw of two patches of four vertices takes each patch's own vertices
/// through a control and an evaluation stage. The first three vertices of a patch are its axes
/// and the fourth its origin, so another patch size leaves the right half blue. The Ampere
/// evaluation stage sets only its patch type and the control stage also the winding: with the
/// control stage's patch type the draw covers half of each patch, and with the default winding it
/// is culled.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn indexed_indirect_patches_take_their_own_vertices() {
    let (mut script, objects, target) = scene_targets(Script::api_231(), None);
    let one = 1f32.to_bits();
    let vertex = [
        ampere_load((0, 4), FIRST_GENERIC, None),
        ampere_store((0, 4), POSITION, false),
        ampere::EXIT,
    ];
    let control = [
        // `S2R R0, SR_INVOCATION_ID`.
        [0x7919, ampere::SCHEDULE | 0x11 << 8],
        ampere_load((4, 4), POSITION, Some(0)),
        ampere_store((4, 4), POSITION, false),
        ampere::mov(8, one),
        ampere::mov(9, one),
        ampere::mov(10, one),
        ampere::mov(11, one),
        ampere_store((8, 4), 0, true),
        ampere_store((8, 2), INNER_LEVELS, true),
        ampere::EXIT,
    ];
    // The position is the origin plus each coordinate times its axis.
    let mut evaluation = Vec::new();
    for (vertex, register) in [(0, 0), (1, 4), (3, 8)] {
        evaluation.extend([
            ampere::mov(20, vertex),
            ampere_load((register, 4), POSITION, Some(20)),
        ]);
    }
    evaluation.push(ampere_load((12, 2), TESSELLATION_COORDINATES, None));
    for (coordinate, axis, start) in [(12, 0, 8), (13, 4, 16)] {
        // `FFMA R16+c, coordinate, axis+c, start+c`.
        evaluation.extend((0..4).map(|c| {
            [
                0x7223 | (16 + c) << 16 | coordinate << 24 | (axis + c) << 32,
                ampere::SCHEDULE | (start + c),
            ]
        }));
    }
    evaluation.extend([ampere_store((16, 4), POSITION, false), ampere::EXIT]);

    let stage = |header: u64, code: &[[u64; 2]]| {
        let mut words = vec![0; 16];
        words[0] = header;
        words.extend(code.iter().flatten());
        words
    };
    let control_fields = |(values, set): Parameters| {
        let mut fields = [0; 0xd8];
        fields[0x58..0x78].copy_from_slice(&bytes(&[values, set].concat()));
        fields
    };
    let mut control = stage(0x881, &control);
    const OUTPUT_VERTICES: u64 = 4;
    control[1] = OUTPUT_VERTICES << 24;
    let mut fragment = stage(0x1482, &ampere::red());
    fragment[9] = FRAGMENT_COLOR_OUTPUTS;
    bind_ampere_program(
        &mut script,
        &objects,
        &[
            (0, stage(0x481, &vertex), [0; 0xd8]),
            (
                3,
                control,
                control_fields(([TRIANGLES, 0, 0, CLOCKWISE], [1, 0, 0, 1])),
            ),
            (
                4,
                stage(0xc81, &evaluation),
                control_fields(([QUADS, 0, 0, COUNTERCLOCKWISE], [1, 0, 0, 0])),
            ),
            (1, fragment, [0; 0xd8]),
        ],
    );

    let across = [1.0, 0.0, 0.0, 0.0];
    let up = [0.0, 2.0, 0.0, 0.0];
    let unused = [9.0; 4];
    positions(
        &mut script,
        &objects,
        &[
            unused,
            across,
            up,
            [-1.0, -1.0, 0.0, 1.0],
            [0.0, -1.0, 0.0, 1.0],
        ],
    );
    let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (indices, record) = (data, data + 0x100);
    script
        .data(
            indices,
            &[0u16, 1, 0, 2, 0, 1, 0, 3].map(u16::to_le_bytes).concat(),
        )
        // Eight indices, one instance, vertices from the second.
        .data(record, &bytes(&[8, 1, 0, 1, 0]));
    cover_target_culling_back(&mut script, &objects, FRONT_CLOCKWISE);
    let buffer = Address(objects.command_buffer);
    script
        .call("nvnCommandBufferSetPatchSize", &[buffer, Value(4)])
        .call(
            "nvnCommandBufferDrawElementsIndirect",
            &[
                buffer,
                Value(PATCHES),
                Value(1),
                Address(indices),
                Address(record),
            ],
        );
    assert_eq!(
        pixels(&mut script, &objects, target),
        RED.repeat(WIDTH as usize)
    );
}

/// A Maxwell stage's code and, for a tessellation stage, its parameters.
type MaxwellStage<'a> = (StageKind, &'a [u64], Parameters);

/// Sets a program of `stages` whose control sections are of version 1.`minor`, binds it to all
/// graphics stages of `mask` and returns it.
fn bind_maxwell_program(
    script: &mut Script,
    objects: &Objects,
    stages: &[MaxwellStage<'_>],
    minor: u32,
) -> (u64, u64) {
    let (code, controls) = shader_storage(script, objects, stages.len() as u64);
    let shaders = script.object();
    let mut mask = 0;
    for (index, &(stage, instructions, (values, set))) in stages.iter().enumerate() {
        let index = index as u64;
        let control = controls + index * CONTROL_BYTES;
        let code = code + index * u64::from(CONSTANTS_OFFSET);
        control_section(
            script,
            control,
            stage.control_word,
            CODE_OFFSET,
            CONSTANTS_OFFSET,
        );
        let (values_at, set_at) = if stage.control_word == TESSELLATION_CONTROL.control_word {
            (0x848, 0x858)
        } else {
            (0x738, 0x868)
        };
        script
            .data(control + 8, &minor.to_le_bytes())
            .data(control + values_at, &bytes(&values))
            .data(control + set_at, &bytes(&set))
            .data(
                code,
                &shader_data(stage, instructions, (FRAGMENT_COLOR_OUTPUTS, 0)),
            )
            .pointer(shaders + index * 16, code)
            .pointer(shaders + index * 16 + 8, control);
        mask |= 1 << stage.control_word;
    }
    let program = set_and_bind_program(script, objects, shaders, stages.len() as u64, mask, None);
    (program, mask)
}

/// A vertex stage without outputs, a control stage that sets every level to one, an evaluation
/// stage that spans the viewport with its coordinates and a red fragment stage.
const NO_OUTPUTS: [u64; 1] = [EXIT];
const UNIT_LEVELS: [u64; 7] = [
    MOV_ONE,
    MOV_ONE | 1,
    MOV_ONE | 2,
    MOV_ONE | 3,
    0xeff1_ff80_8007_ff00, // ast.p.128 a[outer levels], r0
    0xeff0_ff80_8107_ff00, // ast.p.64 a[inner levels], r0
    EXIT,
];
const SPAN_VIEWPORT: [u64; 9] = [
    0xefd8_ff80_2f07_ff04, // ald.64 r4, a[tessellation coordinates]
    0x0104_0000_0007_f008, // mov r8, 2.0
    0x010b_f800_0007_f009, // mov r9, -1.0
    0x5980_0480_0087_0400, // ffma r0, r4, r8, r9
    0x5980_0480_0087_0501, // ffma r1, r5, r8, r9
    MOV_ZERO | 2,
    MOV_ONE | 3,
    0xeff1_ff80_0707_ff00, // ast.128 a[position], r0
    EXIT,
];
const RED_FRAGMENT: [u64; 5] = [MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT];

fn draw_patch(script: &mut Script, objects: &Objects) {
    script.call(
        "nvnCommandBufferDrawArrays",
        &[
            Address(objects.command_buffer),
            Value(PATCHES),
            Value(0),
            Value(3),
        ],
    );
}

/// Each parameter of a Maxwell program comes from the evaluation stage where it sets one, else
/// from the control stage, else is the default; control sections before minor 16 set none in
/// the control stage and all in the evaluation stage. A wrong patch type covers half the
/// target, a wrong winding is culled, and points of two pixels cover only the ends.
#[test]
#[ignore = "requires headless Vulkan"]
fn stages_and_defaults_supply_tessellation_parameters() {
    let all = [RED; 4].concat();
    let half = [RED, RED, BLUE, BLUE].concat();
    let ends = [RED, BLUE, BLUE, RED].concat();
    let quads = |winding| [QUADS, EQUAL_SPACING, 0, winding];
    let triangles = |winding| [TRIANGLES, EQUAL_SPACING, 0, winding];
    for (minor, control, evaluation, front, expected) in [
        (
            15,
            (triangles(COUNTERCLOCKWISE), [1; 4]),
            (quads(CLOCKWISE), [0; 4]),
            FRONT_CLOCKWISE,
            &all,
        ),
        (
            16,
            NONE_SET,
            (quads(CLOCKWISE), [0; 4]),
            FRONT_COUNTERCLOCKWISE,
            &half,
        ),
        (
            16,
            ([0, 0, 1, 0], [0, 0, 1, 0]),
            (quads(CLOCKWISE), [1, 0, 0, 0]),
            FRONT_COUNTERCLOCKWISE,
            &ends,
        ),
    ] {
        let (mut script, objects, target) =
            scene_targets(Script::with_release(Release::V11_4_3), None);
        bind_maxwell_program(
            &mut script,
            &objects,
            &[
                (VERTEX, &NO_OUTPUTS, NONE_SET),
                (TESSELLATION_CONTROL, &UNIT_LEVELS, control),
                (TESSELLATION_EVALUATION, &SPAN_VIEWPORT, evaluation),
                (FRAGMENT, &RED_FRAGMENT, NONE_SET),
            ],
            minor,
        );
        cover_target_culling_back(&mut script, &objects, front);
        script.call_with(
            "nvnCommandBufferSetPointSize",
            &[Address(objects.command_buffer)],
            &[2.0],
            None,
        );
        draw_patch(&mut script, &objects);
        assert_eq!(
            &pixels(&mut script, &objects, target),
            expected,
            "minor {minor}, control {control:x?}, evaluation {evaluation:x?}"
        );
    }
}

/// The parameters of the program bound last apply to stages of programs bound apart, and a
/// program bound again applies its own although every stage it has is still bound.
#[test]
#[ignore = "requires headless Vulkan"]
fn the_last_program_bind_sets_tessellation_parameters() {
    for (bound_again, expected) in [
        (false, [RED, RED, BLUE, BLUE].concat()),
        (true, [RED; 4].concat()),
    ] {
        let (mut script, objects, target) =
            scene_targets(Script::with_release(Release::V11_4_3), None);
        let set = [1; 4];
        let (first, mask) = bind_maxwell_program(
            &mut script,
            &objects,
            &[
                (VERTEX, &NO_OUTPUTS, NONE_SET),
                (
                    TESSELLATION_EVALUATION,
                    &SPAN_VIEWPORT,
                    ([QUADS, EQUAL_SPACING, 0, COUNTERCLOCKWISE], set),
                ),
                (FRAGMENT, &RED_FRAGMENT, NONE_SET),
            ],
            16,
        );
        bind_maxwell_program(
            &mut script,
            &objects,
            &[(
                TESSELLATION_CONTROL,
                &UNIT_LEVELS,
                ([TRIANGLES, EQUAL_SPACING, 0, COUNTERCLOCKWISE], set),
            )],
            16,
        );
        if bound_again {
            script.call(
                "nvnCommandBufferBindProgram",
                &[Address(objects.command_buffer), Address(first), Value(mask)],
            );
        }
        cover_target_culling_back(&mut script, &objects, FRONT_COUNTERCLOCKWISE);
        draw_patch(&mut script, &objects);
        assert_eq!(pixels(&mut script, &objects, target), expected);
    }
}
