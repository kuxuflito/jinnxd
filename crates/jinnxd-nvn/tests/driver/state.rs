//! Fixed-function state through its real entries.
use super::{
    fixture::{
        Address, Argument, CPU_CACHED, CPU_NO_ACCESS, CPU_UNCACHED, Finished, GPU_CACHED,
        GPU_NO_ACCESS, Objects, PHYSICAL, Release, Script, Value, run, run_on_host, texture,
    },
    texels::{
        FORMAT_DEPTH32F, FORMAT_RGBA8, TARGET_2D, TARGET_2D_ARRAY, TARGET_3D, read_back,
        texture_at, texture_at_offset,
    },
};
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;

#[path = "../../../jinnxd-vulkan/tests/common/mesh_instructions.rs"]
pub(super) mod ampere;

pub(super) const WIDTH: u64 = 4;
const BLUE: [u8; 4] = [0, 0, 255, 255];
pub(super) const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
/// `NVN_MEMORY_POOL_FLAGS_SHADER_CODE`.
const SHADER_CODE: u64 = 0x40;
const FRAGMENT_STAGE_MASK: u64 = 1 << 1;
const VERTEX_FRAGMENT_MASK: u64 = (1 << 0) | FRAGMENT_STAGE_MASK;
const GEOMETRY_STAGE_MASK: u64 = 1 << 2;
pub(super) const FRAGMENT_COLOR_OUTPUTS: u64 = 0xf;
const BIND_PROGRAM: &str = "nvnCommandBufferBindProgram";
pub(super) const MOV_ZERO: u64 = 0x0100_0000_0007_f000;
pub(super) const MOV_ONE: u64 = 0x0103_f800_0007_f000;
pub(super) const EXIT: u64 = 0xe300_0000_0007_000f;
/// `NVN_SHADER_STAGE_VERTEX` and `NVN_SHADER_STAGE_FRAGMENT`.
const VERTEX_STAGE: u64 = 0;
const FRAGMENT_STAGE: u64 = 1;

/// Vertex instructions that place a point at the viewport's center.
const POINT_VERTEX: [u64; 6] = [
    MOV_ZERO,
    MOV_ZERO | 1,
    MOV_ZERO | 2,
    MOV_ONE | 3,
    0xeff1_8000_0707_ff00,
    EXIT,
];

/// A point at the viewport's center, with the supplied fragment instructions.
pub(super) fn program(script: &mut Script, objects: &Objects, fragment: &[u64]) {
    program_with_vertex(script, objects, &POINT_VERTEX, fragment);
}

/// A stage's type in the program header and its stage word in the control section.
#[derive(Clone, Copy)]
pub(super) struct StageKind {
    pub(super) header_type: u64,
    pub(super) control_word: u32,
}
pub(super) const VERTEX: StageKind = StageKind {
    header_type: 1,
    control_word: 0,
};
pub(super) const FRAGMENT: StageKind = StageKind {
    header_type: 5,
    control_word: 1,
};
const GEOMETRY: StageKind = StageKind {
    header_type: 4,
    control_word: 2,
};
pub(super) const TESSELLATION_CONTROL: StageKind = StageKind {
    header_type: 2,
    control_word: 3,
};
pub(super) const TESSELLATION_EVALUATION: StageKind = StageKind {
    header_type: 3,
    control_word: 4,
};
const COMPUTE_CONTROL_WORD: u32 = 5;
/// The bytes of a control section: minor 16's last field ends at 0x878.
pub(super) const CONTROL_BYTES: u64 = 0x880;

/// How a graphics program's code reaches the pool its shaders name.
#[derive(Clone, Copy)]
enum CodeUpload {
    /// The CPU writes the code into a CPU-uncached shader code pool.
    Cpu,
    /// A GPU copy writes the code into a shader code pool the CPU cannot access.
    GpuCopy,
}

/// A graphics program with the supplied vertex and fragment instructions, and the address of
/// its vertex stage's control section.
pub(super) fn program_with_vertex(
    script: &mut Script,
    objects: &Objects,
    vertex: &[u64],
    fragment: &[u64],
) -> u64 {
    bind_graphics_program(
        script,
        objects,
        &[(VERTEX, vertex), (FRAGMENT, fragment)],
        (FRAGMENT_COLOR_OUTPUTS, 0),
        VERTEX_FRAGMENT_MASK,
        CodeUpload::Cpu,
    )
}

/// A program whose vertex stage places each point at the viewport's center, with the supplied
/// `geometry` instructions, which take and emit single points, and `fragment` instructions.
pub(super) fn program_with_geometry(
    script: &mut Script,
    objects: &Objects,
    geometry: &[u64],
    fragment: &[u64],
) {
    bind_graphics_program(
        script,
        objects,
        &[
            (VERTEX, &POINT_VERTEX),
            (GEOMETRY, geometry),
            (FRAGMENT, fragment),
        ],
        (FRAGMENT_COLOR_OUTPUTS, 0),
        VERTEX_FRAGMENT_MASK | GEOMETRY_STAGE_MASK,
        CodeUpload::Cpu,
    );
}

/// The compiler's bytes before the program header, the program header's offset in a shader's data.
pub(super) const CODE_OFFSET: u32 = 0x30;
/// The offset of a shader's constant data in its data, which bounds its code.
pub(super) const CONSTANTS_OFFSET: u32 = 0x200;

/// A graphics shader's data: the compiler's bytes, the program header and `instructions`.
pub(super) fn shader_data(
    stage: StageKind,
    instructions: &[u64],
    (fragment_outputs, interpolation): (u64, u64),
) -> Vec<u8> {
    let mut bytes = vec![0; CODE_OFFSET as usize];
    let mut header = [0u64; jinnxd_shader::GRAPHICS_HEADER_WORDS];
    header[0] = stage.header_type << 10;
    if stage.header_type == FRAGMENT.header_type {
        header[3] = interpolation;
        header[9] = fragment_outputs;
    }
    if stage.header_type == TESSELLATION_CONTROL.header_type {
        const OUTPUT_VERTICES: u64 = 1;
        header[1] = OUTPUT_VERTICES << 24;
    }
    if stage.header_type == GEOMETRY.header_type {
        const INVOCATIONS: u64 = 1;
        const POINTS: u64 = 1;
        const OUTPUT_VERTICES: u64 = 1;
        header[1] = INVOCATIONS << 24 | POINTS << 56;
        header[2] = OUTPUT_VERTICES;
    }
    bytes.extend(header.into_iter().flat_map(u64::to_le_bytes));
    for chunk in instructions.chunks(3) {
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend(chunk.iter().copied().flat_map(u64::to_le_bytes));
    }
    bytes
}

/// The stage hash of the fragment stage `program` binds with `fragment`: the SHA-256 of its
/// bytes from its program header through the end of its constant data, which has no bytes.
pub(super) fn fragment_stage_hash(fragment: &[u64]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut bytes = shader_data(FRAGMENT, fragment, (FRAGMENT_COLOR_OUTPUTS, 0));
    bytes.resize(CONSTANTS_OFFSET as usize, 0);
    Sha256::digest(&bytes[CODE_OFFSET as usize..]).into()
}

/// Binds a program of `stages`, and returns the address of their control sections, one each.
fn bind_graphics_program(
    script: &mut Script,
    objects: &Objects,
    stages: &[(StageKind, &[u64])],
    outputs: (u64, u64),
    mask: u64,
    upload: CodeUpload,
) -> u64 {
    let (code_storage, controls) = shader_storage(script, objects, stages.len() as u64);
    let code_base = match upload {
        CodeUpload::Cpu => code_storage,
        CodeUpload::GpuCopy => {
            let (_, base) = script.pool(
                objects.device,
                CPU_NO_ACCESS | GPU_CACHED | SHADER_CODE,
                0x1000,
            );
            base
        }
    };
    let shaders = script.object();
    for (index, &(stage, instructions)) in stages.iter().enumerate() {
        let control = controls + index as u64 * CONTROL_BYTES;
        control_section(
            script,
            control,
            stage.control_word,
            CODE_OFFSET,
            CONSTANTS_OFFSET,
        );
        let offset = index as u64 * u64::from(CONSTANTS_OFFSET);
        let bytes = shader_data(stage, instructions, outputs);
        script.data(code_storage + offset, &bytes);
        script.pointer(shaders + index as u64 * 16, code_base + offset);
        script.pointer(shaders + index as u64 * 16 + 8, control);
    }
    if let CodeUpload::GpuCopy = upload {
        let size = stages.len() as u64 * u64::from(CONSTANTS_OFFSET);
        script.call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                Address(objects.command_buffer),
                Address(code_storage),
                Address(code_base),
                Value(size),
                Value(0),
            ],
        );
        script.submit_and_wait(objects);
    }
    set_and_bind_program(script, objects, shaders, stages.len() as u64, mask, None);
    controls
}

/// A shader code pool and the storage of `count` control sections.
pub(super) fn shader_storage(script: &mut Script, objects: &Objects, count: u64) -> (u64, u64) {
    let (_, code) = script.pool(
        objects.device,
        CPU_UNCACHED | GPU_CACHED | SHADER_CODE,
        0x1000,
    );
    (code, script.storage(count * CONTROL_BYTES))
}

/// Writes a control section: its version words, the constants and code offsets in the data,
/// and the stage word.
pub(super) fn control_section(
    script: &mut Script,
    control: u64,
    stage_word: u32,
    code_offset: u32,
    constants_offset: u32,
) {
    let mut fields = vec![0; CONTROL_BYTES as usize];
    for (offset, value) in [
        (0, 0x9876_1234u32),
        (4, 1),
        (8, 15),
        (0x700, constants_offset),
        (0x708, code_offset),
        (0x714, stage_word),
    ] {
        fields[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    script.data(control, &fields);
}

pub(super) fn set_and_bind_program(
    script: &mut Script,
    objects: &Objects,
    shaders: u64,
    count: u64,
    mask: u64,
    result: Option<u64>,
) -> u64 {
    let address = script.object();
    let program = Address(address);
    script
        .call("nvnProgramInitialize", &[program, Address(objects.device)])
        .call_with(
            "nvnProgramSetShaders",
            &[program, Value(count), Address(shaders)],
            &[],
            result,
        )
        .call(
            BIND_PROGRAM,
            &[Address(objects.command_buffer), program, Value(mask)],
        );
    address
}

/// Four blue texels in a linear render target, with a point program and an unclipped scissor.
pub(super) fn scene(alpha: f32) -> (Script, Objects, u64) {
    let (mut script, objects, storage) = scene_targets(Script::default(), None);
    program(
        &mut script,
        &objects,
        &[
            MOV_ONE,
            MOV_ZERO | 1,
            MOV_ZERO | 2,
            MOV_ZERO | 3 | (u64::from(alpha.to_bits()) << 20),
            EXIT,
        ],
    );
    (script, objects, storage)
}

pub(super) fn scene_targets(script: Script, depth_format: Option<u64>) -> (Script, Objects, u64) {
    scene_targets_with_width(script, depth_format, WIDTH)
}

fn scene_targets_with_width(
    mut script: Script,
    depth_format: Option<u64>,
    width: u64,
) -> (Script, Objects, u64) {
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(storage, &BLUE.repeat(width as usize));
    let texture = texture(&mut script, &objects, pool, 0, width, 1);
    let depth = depth_format.map_or(Value(0), |format| {
        let (target, _) = depth_target(&mut script, &objects, width, format);
        Address(target)
    });
    let targets = script.object();
    script.pointer(targets, texture);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                buffer,
                Value(1),
                Address(targets),
                Value(0),
                depth,
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(1), Value(1)],
        )
        .call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(0), Value(0), Value(width), Value(1)],
        );
    (script, objects, storage)
}

fn depth_target(script: &mut Script, objects: &Objects, width: u64, format: u64) -> (u64, u64) {
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let target = texture_at(
        script,
        objects,
        pool,
        (TARGET_2D, format, [width, 1, 1]),
        (0, 0),
    );
    (target, storage)
}

pub(super) fn clear_depth(script: &mut Script, objects: &Objects, depth: f32) {
    script.call_with(
        "nvnCommandBufferClearDepthStencil",
        &[
            Address(objects.command_buffer),
            Value(1),
            Value(0),
            Value(0),
        ],
        &[depth],
        None,
    );
}

pub(super) fn point(script: &mut Script, objects: &Objects, column: u64) {
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(column), Value(0), Value(1), Value(1)],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        );
}

pub(super) fn pixels(script: &mut Script, objects: &Objects, storage: u64) -> Vec<u8> {
    finished_pixels(script, objects, storage).1
}

/// The program's result, with the first texels of the target at `storage`.
pub(super) fn finished_pixels(
    script: &mut Script,
    objects: &Objects,
    storage: u64,
) -> (Finished, Vec<u8>) {
    script.submit_and_wait(objects);
    let observed = script.object();
    script.observe(storage, observed);
    script.observe(storage + 8, observed + 8);
    let finished = run(script);
    let pixels = finished
        .bytes(observed, WIDTH as usize * BLUE.len())
        .to_vec();
    (finished, pixels)
}

pub(super) fn positions(script: &mut Script, objects: &Objects, vertices: &[[f32; 4]]) {
    positions_on_stream(script, objects, vertices, 0);
}

fn positions_on_stream(
    script: &mut Script,
    objects: &Objects,
    vertices: &[[f32; 4]],
    stream_index: u64,
) {
    let (_, position) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let bytes = position_bytes(vertices);
    script.data(position, &bytes);
    bind_positions(
        script,
        objects,
        (Address(position), bytes.len() as u64),
        stream_index,
    );
}

/// The bytes of `vertices` as RGBA32F positions.
pub(super) fn position_bytes(vertices: &[[f32; 4]]) -> Vec<u8> {
    vertices
        .iter()
        .flatten()
        .copied()
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// Binds the RGBA32F positions at `(address, size)` to attribute 0 on vertex stream
/// `stream_index`.
pub(super) fn bind_positions(
    script: &mut Script,
    objects: &Objects,
    (address, size): (Argument, u64),
    stream_index: u64,
) {
    const RGBA32F: u64 = 0x2e;
    const POSITION_BYTES: u64 = size_of::<[f32; 4]>() as u64;
    let buffer = Address(objects.command_buffer);
    let attribute = Address(script.object());
    let streams = script.object();
    script
        .call("nvnVertexAttribStateSetDefaults", &[attribute])
        .call(
            "nvnVertexAttribStateSetFormat",
            &[attribute, Value(RGBA32F), Value(0)],
        )
        .call(
            "nvnVertexAttribStateSetStreamIndex",
            &[attribute, Value(stream_index)],
        )
        .call(
            "nvnCommandBufferBindVertexAttribState",
            &[buffer, Value(1), attribute],
        );
    for slot in 0..=stream_index {
        let entry = Address(streams + slot * 8);
        script.call("nvnVertexStreamStateSetDefaults", &[entry]);
    }
    let stream_count = stream_index + 1;
    script
        .call(
            "nvnVertexStreamStateSetStride",
            &[Address(streams + stream_index * 8), Value(POSITION_BYTES)],
        )
        .call(
            "nvnCommandBufferBindVertexStreamState",
            &[buffer, Value(stream_count), Address(streams)],
        )
        .call(
            "nvnCommandBufferBindVertexBuffer",
            &[buffer, Value(stream_index), address, Value(size)],
        );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn omitted_vertex_attribute_supplies_zero_xyz_and_one_w() {
    const LOAD_POSITION: u64 = 0xefd9_8000_0807_ff00;
    const STORE_POSITION: u64 = 0xeff1_8000_0707_ff00;
    const LOAD_OMITTED_ATTRIBUTE: u64 = 0xefd9_8000_0907_ff00;
    const STORE_VARYING: u64 = 0xeff1_8000_0807_ff00;
    const INTERPOLATE_VARYING: u64 = 0xe003_ff88_0ff7_ff00;
    let (mut script, objects, target) = scene_targets(Script::default(), None);
    positions(&mut script, &objects, &[[0.0, 0.0, 0.0, 1.0]]);
    program_with_vertex(
        &mut script,
        &objects,
        &[
            LOAD_POSITION,
            STORE_POSITION,
            LOAD_OMITTED_ATTRIBUTE,
            STORE_VARYING,
            EXIT,
        ],
        &[
            INTERPOLATE_VARYING,
            INTERPOLATE_VARYING | (4 << 28) | 1,
            INTERPOLATE_VARYING | (8 << 28) | 2,
            INTERPOLATE_VARYING | (12 << 28) | 3,
            EXIT,
        ],
    );
    point(&mut script, &objects, 1);
    assert_eq!(
        pixels(&mut script, &objects, target),
        [BLUE, [0, 0, 0, 255], BLUE, BLUE].concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn vertex_buffer_and_stream_16_feed_vertex_attribute() {
    let (mut script, objects, target) = scene_targets(Script::default(), None);
    positions_on_stream(&mut script, &objects, &[[0.0, 0.0, 0.0, 1.0]], 16);
    program_with_vertex(
        &mut script,
        &objects,
        &[0xefd9_8000_0807_ff00, 0xeff1_8000_0707_ff00, EXIT],
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    point(&mut script, &objects, 1);
    assert_eq!(
        pixels(&mut script, &objects, target),
        [BLUE, RED, BLUE, BLUE].concat()
    );
}

/// Attribute 1 names vertex stream 0, which has no buffer. The program reads only attribute 0,
/// from stream 1.
#[test]
#[ignore = "requires headless Vulkan"]
fn unread_attribute_of_an_unbound_stream_leaves_the_draw() {
    const RGBA32F: u64 = 0x2e;
    let (mut script, objects, target) = scene_targets(Script::default(), None);
    positions_on_stream(&mut script, &objects, &[[0.0, 0.0, 0.0, 1.0]], 1);
    let attributes = script.object();
    for (location, stream) in [(0, 1), (1, 0)] {
        let attribute = Address(attributes + location * 4);
        script
            .call("nvnVertexAttribStateSetDefaults", &[attribute])
            .call(
                "nvnVertexAttribStateSetFormat",
                &[attribute, Value(RGBA32F), Value(0)],
            )
            .call(
                "nvnVertexAttribStateSetStreamIndex",
                &[attribute, Value(stream)],
            );
    }
    script.call(
        "nvnCommandBufferBindVertexAttribState",
        &[
            Address(objects.command_buffer),
            Value(2),
            Address(attributes),
        ],
    );
    program_with_vertex(
        &mut script,
        &objects,
        &POINT_VERTEX,
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    point(&mut script, &objects, 1);
    assert_eq!(
        pixels(&mut script, &objects, target),
        [BLUE, RED, BLUE, BLUE].concat()
    );
}

/// An indexed draw reads its indices and vertices from pools that no program reached through
/// addresses: index 1 selects the second vertex, inside the viewport, and the first lies
/// outside the clip volume.
#[test]
#[ignore = "requires headless Vulkan"]
fn indexed_draws_read_indices_and_vertices_of_their_pools() {
    const UNSIGNED_INT: u64 = 2;
    let (mut script, objects, target) = scene_targets(Script::default(), None);
    positions(
        &mut script,
        &objects,
        &[[4.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
    );
    program_with_vertex(
        &mut script,
        &objects,
        &[0xefd9_8000_0807_ff00, 0xeff1_8000_0707_ff00, EXIT],
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    let (_, indices) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let buffer = Address(objects.command_buffer);
    script
        .data(indices, &1u32.to_le_bytes())
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(1), Value(0), Value(1), Value(1)],
        )
        .call(
            "nvnCommandBufferDrawElements",
            &[
                buffer,
                Value(0),
                Value(UNSIGNED_INT),
                Value(1),
                Address(indices),
            ],
        );
    assert_eq!(
        pixels(&mut script, &objects, target),
        [BLUE, RED, BLUE, BLUE].concat()
    );
}

/// The driver translates program code that a GPU copy wrote into a shader code pool the CPU
/// cannot access.
#[test]
#[ignore = "requires headless Vulkan"]
fn program_code_copied_by_the_gpu_draws() {
    let (mut script, objects, target) = scene_targets(Script::default(), None);
    bind_graphics_program(
        &mut script,
        &objects,
        &[
            (VERTEX, &POINT_VERTEX),
            (
                FRAGMENT,
                &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
            ),
        ],
        (FRAGMENT_COLOR_OUTPUTS, 0),
        VERTEX_FRAGMENT_MASK,
        CodeUpload::GpuCopy,
    );
    point(&mut script, &objects, 1);
    assert_eq!(
        pixels(&mut script, &objects, target),
        [BLUE, RED, BLUE, BLUE].concat()
    );
}

/// A draw reads its vertices from a virtual pool, at the physical page the vertex buffer's
/// unit maps to, and a later draw reads the page a remap maps there: the first vertex lies
/// inside the viewport, the second outside the clip volume.
/// The physical pool lies off the 64 KiB unit grid, which a device whose units bind device memory
/// only refuses to map.
#[test]
#[ignore = "requires headless Vulkan"]
fn draws_read_vertices_through_virtual_remaps() {
    use super::virtual_pools::{
        GENERIC_STORAGE_CLASS, PAGE, Request, map_pool, reserve_virtual_pool,
    };
    use std::error::Error;
    let (mut script, objects, target) = scene_targets(Script::default(), None);
    script.align_storage(SEGMENT_UNIT_BYTES).storage(PAGE / 2);
    let (physical, backing) = script.pool(
        objects.device,
        PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS,
        2 * PAGE,
    );
    let inside = position_bytes(&[[0.0, 0.0, 0.0, 1.0]]);
    script
        .data(backing, &inside)
        .data(backing + PAGE, &position_bytes(&[[4.0, 0.0, 0.0, 1.0]]));
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, PAGE);
    let pool_address = script.object();
    script.call_with(
        "nvnMemoryPoolGetBufferAddress",
        &[Address(virtual_pool)],
        &[],
        Some(pool_address),
    );
    let vertices = 1 << 39;
    program_with_vertex(
        &mut script,
        &objects,
        &[0xefd9_8000_0807_ff00, 0xeff1_8000_0707_ff00, EXIT],
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    let mut accepted = Vec::new();
    for (physical_offset, column) in [(0, 1), (PAGE, 2)] {
        accepted.push(map_pool(
            &mut script,
            virtual_pool,
            &[Request {
                physical,
                physical_offset,
                virtual_offset: 0,
            }],
            GENERIC_STORAGE_CLASS,
        ));
        bind_positions(
            &mut script,
            &objects,
            (Value(vertices), inside.len() as u64),
            0,
        );
        point(&mut script, &objects, column);
        script.submit_and_wait(&objects);
    }
    let observed = script.object();
    script.observe(target, observed);
    script.observe(target + 8, observed + 8);
    let mut whole_units_only = false;
    let finished = run_on_host(|renderer| {
        whole_units_only = renderer.device().segment_unit_homes();
        &script
    });
    if whole_units_only {
        let Some(jinnxd_gpu::ChannelError::HostDriver(error)) = finished.err() else {
            panic!("a mapping off the unit grid was not refused");
        };
        let refused = error
            .source()
            .and_then(|error| error.downcast_ref::<jinnxd_gpu::HostDriverUnsupported>())
            .unwrap();
        assert_eq!(refused.entry, "nvnMemoryPoolMapVirtual");
        return;
    }
    let finished = finished.unwrap();
    assert_eq!(finished.u64(pool_address), vertices);
    assert!(accepted.iter().all(|&result| finished.u64(result) == 1));
    assert_eq!(
        finished.bytes(observed, WIDTH as usize * BLUE.len()),
        [BLUE, RED, BLUE, BLUE].concat()
    );
}

/// An update of one half of a virtual unit reaches a draw that reads it after a draw that read
/// the unit's other half, which does not commit the update.
#[test]
#[ignore = "requires headless Vulkan"]
fn draws_read_updates_anywhere_in_a_virtual_unit() {
    use super::virtual_pools::{
        GENERIC_STORAGE_CLASS, PAGE, Request, map_pool, reserve_virtual_pool,
    };
    const HALF: u64 = PAGE / 2;
    let (mut script, objects, target) = scene_targets(Script::default(), None);
    // On the unit grid the physical pool's chunk arrives through the virtual pool.
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (physical, backing) =
        script.pool(objects.device, PHYSICAL | CPU_CACHED | GPU_NO_ACCESS, PAGE);
    let inside = position_bytes(&[[0.0, 0.0, 0.0, 1.0]]);
    let written = script.object();
    script
        .data(backing, &inside)
        .data(backing + HALF, &position_bytes(&[[4.0, 0.0, 0.0, 1.0]]))
        .data(written, &inside);
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, PAGE);
    let vertices = 1 << 39;
    program_with_vertex(
        &mut script,
        &objects,
        &[0xefd9_8000_0807_ff00, 0xeff1_8000_0707_ff00, EXIT],
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    let accepted = map_pool(
        &mut script,
        virtual_pool,
        &[Request {
            physical,
            physical_offset: 0,
            virtual_offset: 0,
        }],
        GENERIC_STORAGE_CLASS,
    );
    let draw = |script: &mut Script, offset: u64, column: u64| {
        bind_positions(
            script,
            &objects,
            (Value(vertices + offset), inside.len() as u64),
            0,
        );
        point(script, &objects, column);
    };
    draw(&mut script, 0, 1);
    script.submit_and_wait(&objects);
    script.call(
        "nvnCommandBufferUpdateUniformBuffer",
        &[
            Address(objects.command_buffer),
            Value(vertices),
            Value(PAGE),
            Value(HALF),
            Value(inside.len() as u64),
            Address(written),
        ],
    );
    draw(&mut script, 0, 3);
    draw(&mut script, HALF, 2);
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(target, observed);
    script.observe(target + 8, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.u64(accepted), 1);
    assert_eq!(
        finished.bytes(observed, WIDTH as usize * BLUE.len()),
        [BLUE, RED, RED, RED].concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn fragment_bind_keeps_vertex_and_null_bind_disables_fragment() {
    const FRAGMENT_DEPTH_OUTPUT: u64 = 2 << 32;
    const DEPTH_READBACK_OFFSET: u64 = 0x800;
    let (mut script, objects, color) = scene(1.0);
    let buffer = Address(objects.command_buffer);
    // The fragment writes green and replaces the fragment depth with zero.
    bind_graphics_program(
        &mut script,
        &objects,
        &[(
            FRAGMENT,
            &[
                MOV_ZERO,
                MOV_ONE | 1,
                MOV_ZERO | 2,
                MOV_ONE | 3,
                MOV_ZERO | 5,
                EXIT,
            ],
        )],
        (FRAGMENT_COLOR_OUTPUTS | FRAGMENT_DEPTH_OUTPUT, 0),
        FRAGMENT_STAGE_MASK,
        CodeUpload::Cpu,
    );
    point(&mut script, &objects, 0);

    let (depth, storage) = depth_target(&mut script, &objects, 2, FORMAT_DEPTH32F);
    let state = Address(script.object());
    script
        .call(
            BIND_PROGRAM,
            &[buffer, Value(0), Value(VERTEX_FRAGMENT_MASK)],
        )
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                buffer,
                Value(0),
                Value(0),
                Value(0),
                Address(depth),
                Value(0),
            ],
        );
    clear_depth(&mut script, &objects, 1.0);
    script
        .call("nvnDepthStencilStateSetDefaults", &[state])
        .call("nvnDepthStencilStateSetDepthTestEnable", &[state, Value(1)])
        .call("nvnCommandBufferBindDepthStencilState", &[buffer, state])
        .call_with(
            "nvnCommandBufferSetDepthRange",
            &[buffer],
            &[0.5, 0.5],
            None,
        );
    point(&mut script, &objects, 0);
    let observed = script.object();
    script.observe(color, observed);
    read_back(
        &mut script,
        &objects,
        (depth, [0, 0, 0, 2, 1, 1]),
        storage + DEPTH_READBACK_OFFSET,
        observed + 8,
    );
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 8), [GREEN, BLUE].concat());
    assert_eq!(
        finished.bytes(observed + 8, 8),
        [0.5f32, 1.0].map(f32::to_le_bytes).concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn depth_bounds_test_uses_the_depth_attachment() {
    use std::error::Error;

    const SET_DEPTH_BOUNDS: &str = "nvnCommandBufferSetDepthBounds";
    let (mut script, objects, storage) = scene_targets(Script::default(), Some(FORMAT_DEPTH32F));
    let buffer = Address(objects.command_buffer);
    for (column, depth) in [(0, 0.25), (1, 0.75)] {
        script.call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(column), Value(0), Value(1), Value(1)],
        );
        clear_depth(&mut script, &objects, depth);
    }
    // The vertex ID toggles the sign of X, placing one point at each texel center.
    program_with_vertex(
        &mut script,
        &objects,
        &[
            0xefd8_0000_0007_ff00 | (0x2fc << 20) | (255 << 39),
            (0xe12 << 50) | (31 << 20) | (7 << 16),
            (0x100 << 50) | (2 << 53) | (0xbf00_0000 << 20) | (7 << 16),
            MOV_ZERO | 1,
            MOV_ZERO | 2,
            MOV_ONE | 3,
            0xeff1_8000_0707_ff00,
            EXIT,
        ],
        &[MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
    );
    script
        .call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(0), Value(0), Value(2), Value(1)],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(2), Value(1)],
        )
        .call_with(SET_DEPTH_BOUNDS, &[buffer, Value(1)], &[0.125, 0.375], None)
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(2)],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(storage, observed);
    let mut supported = false;
    let finished = run_on_host(|renderer| {
        supported = renderer.device().enabled_features().depth_bounds;
        &script
    });
    if supported {
        assert_eq!(finished.unwrap().bytes(observed, 8), [RED, BLUE].concat());
    } else {
        let Err(jinnxd_gpu::ChannelError::HostDriver(failure)) = finished else {
            panic!("depth bounds requires the Vulkan feature");
        };
        let fault = failure
            .source()
            .and_then(|error| error.downcast_ref::<jinnxd_gpu::HostDriverUnsupported>())
            .expect("depth bounds must fail through the host driver");
        assert_eq!(fault.entry, SET_DEPTH_BOUNDS);
    }
}

#[test]
#[ignore = "requires headless Vulkan"]
fn compute_bind_preserves_the_graphics_program() {
    const COMPUTE_STAGE_MASK: u64 = 1 << 5;
    const COMPUTE_CONSTANTS_OFFSET: u32 = 0x20;
    const CONTROL_LOCAL_SIZE: u64 = 0x748;
    let (mut script, objects, storage) = scene(1.0);
    let (code, control) = shader_storage(&mut script, &objects, 1);
    control_section(
        &mut script,
        control,
        COMPUTE_CONTROL_WORD,
        0,
        COMPUTE_CONSTANTS_OFFSET,
    );
    let shader = script.object();
    let accepted = script.object();
    script
        .data(code, &[0, EXIT].map(u64::to_le_bytes).concat())
        .data(
            control + CONTROL_LOCAL_SIZE,
            &[1u32; 3].map(u32::to_le_bytes).concat(),
        )
        .pointer(shader, code)
        .pointer(shader + 8, control);
    set_and_bind_program(
        &mut script,
        &objects,
        shader,
        1,
        COMPUTE_STAGE_MASK,
        Some(accepted),
    );
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(storage, observed);
    let finished = run(&script);
    assert_eq!(finished.u64(accepted), 1);
    assert_eq!(finished.bytes(observed, 8), [RED, BLUE].concat());
}

/// A Maxwell compute program keeps a value in the local memory its control section states and
/// stores it to a storage buffer.
#[test]
#[ignore = "requires headless Vulkan"]
fn maxwell_compute_programs_use_local_memory() {
    const CONTROL_LOCAL_SIZE: u64 = 0x748;
    const CONTROL_LOCAL_MEMORY_LOW: u64 = 0x758;
    const LOCAL_BYTES: u32 = 16;
    const VALUE: u32 = 0x5a5a_a5a5;
    const STORE_LOCAL_R2: u64 = 0xef54_0000_0047_ff02; // STL [4], R2
    const LOAD_LOCAL_R3: u64 = 0xef44_0000_0047_ff03; // LDL R3, [4]
    use super::draws::{load_constant, store_word};
    let (mut script, objects, _) = scene(1.0);
    let (code, control) = shader_storage(&mut script, &objects, 1);
    control_section(&mut script, control, COMPUTE_CONTROL_WORD, 0, 0x100);
    let instructions = [
        load_constant(0, 0, 0x310),
        load_constant(0, 1, 0x314),
        load_constant(3, 2, 0),
        STORE_LOCAL_R2,
        LOAD_LOCAL_R3,
        store_word(3, 4),
        EXIT,
    ];
    let words: Vec<u64> = instructions
        .chunks(3)
        .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied()))
        .collect();
    let shader = script.object();
    let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let output = data + 0x100;
    script
        .data(
            code,
            &words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .data(
            control + CONTROL_LOCAL_SIZE,
            &[1u32; 3].map(u32::to_le_bytes).concat(),
        )
        .data(
            control + CONTROL_LOCAL_MEMORY_LOW,
            &LOCAL_BYTES.to_le_bytes(),
        )
        .data(data, &VALUE.to_le_bytes())
        .pointer(shader, code)
        .pointer(shader + 8, control);
    set_and_bind_program(
        &mut script,
        &objects,
        shader,
        1,
        1 << COMPUTE_CONTROL_WORD,
        None,
    );
    let buffer = Address(objects.command_buffer);
    let stage = Value(COMPUTE_CONTROL_WORD.into());
    script
        .call(
            "nvnCommandBufferBindUniformBuffer",
            &[buffer, stage, Value(0), Address(data), Value(0x100)],
        )
        .call(
            "nvnCommandBufferBindStorageBuffer",
            &[buffer, stage, Value(0), Address(output), Value(16)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(1), Value(1), Value(1)],
        );
    script.submit_and_wait(&objects);
    let finished = run(&script);
    assert_eq!(finished.bytes(output + 4, 4), VALUE.to_le_bytes());
}

/// A raw access moves the bytes at its x times its own size, whatever the image's texel size: a
/// 128-bit load from a 3D image of 64-bit texels, as Final Fantasy Resonance makes it, returns
/// two texels, and a 32-bit store keeps the rest of its texel and the texel no whole load covers.
#[test]
#[ignore = "requires headless Vulkan"]
fn raw_image_accesses_move_the_bytes_at_their_own_size() {
    const IMAGE_FLAG: u64 = 4;
    const RGBA16_FLOAT: u64 = 0x29;
    const IMAGE_ID: u64 = 256;
    const STORED: u32 = 0x5a5a_a5a5;
    const HANDLES: u64 = 2;
    const IMAGE_HANDLE: u64 = 0x120;
    const SIZE: [u64; 3] = [5, 2, 2];
    const ROW: [u32; 6] = [0, 1, 1, 5, 1, 1];
    // The handle is in R11 and the coordinates (1, 1, 1) are in R4 to R6.
    const LOAD_128_TO_R12: u64 = 0xeb10_058a_0067_040c; // SULD.D.3D.128
    const STORE_32_FROM_R7: u64 = 0xeb30_058a_0047_0407; // SUST.D.3D.32
    use super::draws::{load_constant, store_word};
    let (mut script, objects, _) = scene(1.0);
    let (code, control) = shader_storage(&mut script, &objects, 1);
    control_section(&mut script, control, COMPUTE_CONTROL_WORD, 0, 0x100);
    let instructions = [
        load_constant(0, 0, 0x310),
        load_constant(0, 1, 0x314),
        load_constant(3, 4, 0),
        load_constant(3, 5, 0),
        load_constant(3, 6, 0),
        load_constant(3, 7, 4),
        load_constant(HANDLES, 11, IMAGE_HANDLE),
        LOAD_128_TO_R12,
        store_word(12, 0),
        store_word(13, 4),
        store_word(14, 8),
        store_word(15, 12),
        STORE_32_FROM_R7,
        EXIT,
    ];
    let words: Vec<u64> = instructions
        .chunks(3)
        .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied()))
        .collect();
    let shader = script.object();
    let (pool, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x20000);
    let (output, readback) = (data + 0x100, data + 0x200);
    let region = script.object();
    let row: Vec<u8> = (1..=40).collect();
    let texels = script.storage(row.len() as u64);
    script
        .data(
            code,
            &words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .data(control + 0x748, &[1u32; 3].map(u32::to_le_bytes).concat())
        .data(data, &[1, STORED].map(u32::to_le_bytes).concat())
        .data(region, &ROW.map(u32::to_le_bytes).concat())
        .data(texels, &row)
        .pointer(shader, code)
        .pointer(shader + 8, control);
    set_and_bind_program(
        &mut script,
        &objects,
        shader,
        1,
        1 << COMPUTE_CONTROL_WORD,
        None,
    );
    let image = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x10000),
        (TARGET_3D, RGBA16_FLOAT, SIZE),
        (IMAGE_FLAG, 0),
    );
    let descriptors = Address(script.object());
    let buffer = Address(objects.command_buffer);
    let stage = Value(COMPUTE_CONTROL_WORD.into());
    script
        .call(
            "nvnTextureWriteTexels",
            &[Address(image), Value(0), Address(region), Address(texels)],
        )
        .call(
            "nvnTexturePoolInitialize",
            &[
                descriptors,
                Address(pool),
                Value(0x4000),
                Value(IMAGE_ID + 1),
            ],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID), Address(image), Value(0)],
        )
        .call("nvnCommandBufferSetTexturePool", &[buffer, descriptors])
        .call(
            "nvnCommandBufferBindImage",
            &[buffer, stage, Value(0), Value(IMAGE_ID)],
        )
        .call(
            "nvnCommandBufferBindUniformBuffer",
            &[buffer, stage, Value(0), Address(data), Value(0x100)],
        )
        .call(
            "nvnCommandBufferBindStorageBuffer",
            &[buffer, stage, Value(0), Address(output), Value(16)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(1), Value(1), Value(1)],
        );
    let observed = script.storage(40);
    read_back(&mut script, &objects, (image, ROW), readback, observed);
    script.observe(readback + 32, observed + 32);
    let finished = run(&script);
    assert_eq!(finished.bytes(output, 16), &row[16..32]);
    let mut stored = row;
    stored[4..8].copy_from_slice(&STORED.to_le_bytes());
    assert_eq!(finished.bytes(observed, 40), stored);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn render_enable_skips_draws_and_color_clears() {
    let (mut script, objects, storage) = scene(1.0);
    let buffer = Address(objects.command_buffer);
    let color = script.object();
    script.data(
        color,
        &[0.0f32, 1.0, 0.0, 1.0].map(f32::to_le_bytes).concat(),
    );
    script
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(0)])
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(color), Value(0xf)],
        );
    point(&mut script, &objects, 0);
    script.call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)]);
    point(&mut script, &objects, 1);
    script
        .call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(2), Value(0), Value(1), Value(1)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(color), Value(0xf)],
        );
    assert_eq!(
        pixels(&mut script, &objects, storage),
        [BLUE, RED, GREEN, BLUE].concat()
    );
}

/// A texture clear runs while rendering is disabled, and it leaves the bound target and the
/// scissor as they were: it clears through a target and scissor of its own, so a draw after it
/// must still reach the scene's target outside the cleared texture's extent.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_texture_clear_ignores_render_enable_and_keeps_targets() {
    let (mut script, objects, storage) = scene(1.0);
    let buffer = Address(objects.command_buffer);
    let (pool, cleared_storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let cleared = texture(&mut script, &objects, pool, 0, 1, 1);
    let region = script.object();
    let color = script.object();
    script.data(
        region,
        &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
    script.data(
        color,
        &[0.0f32, 1.0, 0.0, 1.0].map(f32::to_le_bytes).concat(),
    );
    script
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(0)])
        .call(
            "nvnCommandBufferClearTexture",
            &[
                buffer,
                Address(cleared),
                Value(0),
                Address(region),
                Address(color),
                Value(0xf),
            ],
        )
        .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)]);
    point(&mut script, &objects, 1);
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(storage, observed)
        .observe(cleared_storage, observed + 8);

    assert_eq!(
        run(&script).bytes(observed, 12),
        [BLUE, RED, GREEN].concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn sample_mask_and_multisample_binds_preserve_each_other() {
    let (mut script, objects, storage) = scene(0.0);
    let buffer = Address(objects.command_buffer);
    let state = Address(script.object());
    script
        .call("nvnMultisampleStateSetDefaults", &[state])
        .call(
            "nvnMultisampleStateSetAlphaToCoverageDither",
            &[state, Value(0)],
        )
        .call("nvnCommandBufferSetSampleMask", &[buffer, Value(0)])
        .call("nvnCommandBufferBindMultisampleState", &[buffer, state]);
    point(&mut script, &objects, 0);
    script
        .call(
            "nvnMultisampleStateSetAlphaToCoverageEnable",
            &[state, Value(1)],
        )
        .call("nvnCommandBufferBindMultisampleState", &[buffer, state])
        .call("nvnCommandBufferSetSampleMask", &[buffer, Value(0xffff)]);
    point(&mut script, &objects, 1);
    script
        .call(
            "nvnMultisampleStateSetAlphaToCoverageEnable",
            &[state, Value(0)],
        )
        .call("nvnCommandBufferBindMultisampleState", &[buffer, state]);
    point(&mut script, &objects, 2);
    script.call("nvnCommandBufferSetSampleMask", &[buffer, Value(0)]);
    point(&mut script, &objects, 3);
    let red = [255, 0, 0, 0];
    assert_eq!(
        pixels(&mut script, &objects, storage),
        [BLUE, BLUE, red, BLUE].concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn multisample_resolve_preserves_per_sample_color() {
    const TARGET_2D_MULTISAMPLE: u64 = 5;
    const FORMAT_RGBA8: u64 = 0x25;
    const SAMPLES: u64 = 4;
    let (mut script, objects, _) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x4000);
    let destination = texture(&mut script, &objects, pool, 0x1000, 1, 1);
    let source = script.object();
    let builder = Address(script.object());
    let targets = script.object();
    let blue = script.object();
    let multisample = Address(script.object());
    let buffer = Address(objects.command_buffer);
    script.pointer(targets, source);
    script.data(
        blue,
        &[0.0f32, 0.0, 1.0, 1.0].map(f32::to_le_bytes).concat(),
    );
    script
        .call("nvnTextureBuilderSetDefaults", &[builder])
        .call(
            "nvnTextureBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call(
            "nvnTextureBuilderSetTarget",
            &[builder, Value(TARGET_2D_MULTISAMPLE)],
        )
        .call(
            "nvnTextureBuilderSetFormat",
            &[builder, Value(FORMAT_RGBA8)],
        )
        .call("nvnTextureBuilderSetSize2D", &[builder, Value(1), Value(1)])
        .call("nvnTextureBuilderSetSamples", &[builder, Value(SAMPLES)])
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(0)],
        )
        .call("nvnTextureInitialize", &[Address(source), builder])
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                buffer,
                Value(1),
                Address(targets),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call("nvnMultisampleStateSetDefaults", &[multisample])
        .call(
            "nvnMultisampleStateSetSamples",
            &[multisample, Value(SAMPLES)],
        )
        .call(
            "nvnCommandBufferBindMultisampleState",
            &[buffer, multisample],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(blue), Value(0xf)],
        )
        .call("nvnCommandBufferSetSampleMask", &[buffer, Value(1)]);
    point(&mut script, &objects, 0);
    script.call(
        "nvnCommandBufferDownsample",
        &[buffer, Address(source), Address(destination)],
    );
    let observed = script.object();
    read_back(
        &mut script,
        &objects,
        (destination, [0, 0, 0, 1, 1, 1]),
        storage + 0x2000,
        observed,
    );
    let mut samples = ash::vk::SampleCountFlags::empty();
    let finished = run_on_host(|renderer| {
        samples = renderer.device().capabilities().sample_counts;
        &script
    });
    if samples.contains(ash::vk::SampleCountFlags::TYPE_4) {
        assert_eq!(finished.unwrap().bytes(observed, 4), [64, 0, 191, 255]);
    } else {
        let Err(jinnxd_gpu::ChannelError::HostDriver(failure)) = finished else {
            panic!("a four-sample target requires host sample support");
        };
        assert!(
            std::error::Error::source(&failure)
                .is_some_and(|error| error.is::<jinnxd_gpu::HostDriverUnsupported>())
        );
    }
}

/// A registered green 2D texture and sampler, with their pools bound for the point draw.
fn sampled_scene() -> (Script, Objects, u64, u64) {
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let source = texture(&mut script, &objects, pool, 0, 1, 1);
    script.data(storage, &GREEN);
    bind_sampled_texture(&mut script, &objects, pool, source);
    (script, objects, target, storage)
}

/// Registers a texture and sampler in their pools and binds them to the draw; returns the texture
/// pool.
pub(super) fn bind_sampled_texture(
    script: &mut Script,
    objects: &Objects,
    pool: u64,
    source: u64,
) -> u64 {
    bind_sampled_texture_at(script, objects, pool, source, 256, None)
}

/// As [`bind_sampled_texture`], at `texture_slot`, with the sampler's minification and
/// magnification filters `filters` where given.
fn bind_sampled_texture_at(
    script: &mut Script,
    objects: &Objects,
    pool: u64,
    source: u64,
    texture_slot: u64,
    filters: Option<[u64; 2]>,
) -> u64 {
    const SAMPLER_SLOT: u64 = 256;
    let texture_pool = script.object();
    let sampler_pool = script.object();
    for (entry, object, offset, slot) in [
        (
            "nvnTexturePoolInitialize",
            texture_pool,
            0x6000,
            texture_slot,
        ),
        (
            "nvnSamplerPoolInitialize",
            sampler_pool,
            0x2000,
            SAMPLER_SLOT,
        ),
    ] {
        script.call(
            entry,
            &[
                Address(object),
                Address(pool),
                Value(offset),
                Value(slot + 1),
            ],
        );
    }
    let builder = script.object();
    let sampler = script.object();
    script
        .call("nvnSamplerBuilderSetDefaults", &[Address(builder)])
        .call(
            "nvnSamplerBuilderSetDevice",
            &[Address(builder), Address(objects.device)],
        );
    if let Some([minification, magnification]) = filters {
        script.call(
            "nvnSamplerBuilderSetMinMagFilter",
            &[Address(builder), Value(minification), Value(magnification)],
        );
    }
    script
        .call(
            "nvnSamplerInitialize",
            &[Address(sampler), Address(builder)],
        )
        .call(
            "nvnTexturePoolRegisterTexture",
            &[
                Address(texture_pool),
                Value(texture_slot),
                Address(source),
                Value(0),
            ],
        )
        .call(
            "nvnSamplerPoolRegisterSampler",
            &[Address(sampler_pool), Value(SAMPLER_SLOT), Address(sampler)],
        );
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetTexturePool",
            &[buffer, Address(texture_pool)],
        )
        .call(
            "nvnCommandBufferSetSamplerPool",
            &[buffer, Address(sampler_pool)],
        );
    texture_pool
}

#[test]
#[ignore = "requires headless Vulkan"]
fn a_draw_samples_the_last_entry_of_a_large_texture_pool() {
    const SLOTS: u64 = 1 << 17;
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(
        objects.device,
        CPU_UNCACHED | GPU_CACHED,
        0x6000 + SLOTS * 32,
    );
    let source = texture(&mut script, &objects, pool, 0, 1, 1);
    script.data(storage, &GREEN);
    bind_sampled_texture_at(&mut script, &objects, pool, source, SLOTS - 1, None);
    bind_texture_handle(&mut script, &objects, (256 << 20) | (SLOTS - 1));
    program(&mut script, &objects, &SAMPLE_ORIGIN);
    point(&mut script, &objects, 0);
    assert_eq!(&pixels(&mut script, &objects, target)[..4], &GREEN);
}

/// Breath of the Wild builds each photo's texture in a new memory pool, mostly at the storage of
/// the last one, and keeps the earlier texture object and its slot when the two compare equal.
/// The slot also shows a texture made over the storage before the pool of its own ends.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_kept_texture_and_slot_serve_again_over_a_new_pool() {
    const SIZE: u64 = 0x1000;
    const FLAGS: u64 = CPU_UNCACHED | GPU_CACHED;
    let (mut script, objects, target) = scene(1.0);
    let (kept_pool, output) = script.pool(objects.device, FLAGS, 0x10000);
    let (pool, storage) = script.pool(objects.device, FLAGS, SIZE);
    script.data(storage, &GREEN);
    let [equal, copied, drawn, region] = std::array::from_fn(|_| script.object());
    script.data(
        region,
        &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
    let earlier = texture(&mut script, &objects, pool, 0, 1, 1);
    bind_sampled_texture(&mut script, &objects, kept_pool, earlier);
    bind_texture_handle(&mut script, &objects, (256 << 20) | 256);
    program(&mut script, &objects, &SAMPLE_ORIGIN);

    script.call("nvnMemoryPoolFinalize", &[Address(pool)]);
    // Takes the id of the texture that ended.
    texture(&mut script, &objects, kept_pool, 0xf000, 2, 1);
    script.initialize_pool(pool, objects.device, FLAGS, (storage, SIZE));
    let again = texture(&mut script, &objects, pool, 0, 1, 1);
    script
        .call_with(
            "nvnTextureCompare",
            &[Address(again), Address(earlier)],
            &[],
            Some(equal),
        )
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                Address(objects.command_buffer),
                Address(earlier),
                Value(0),
                Address(region),
                Address(output),
                Value(0),
            ],
        );
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    script.observe(output, copied).observe(target, drawn);

    let overlapping = script.pool_over(objects.device, FLAGS, storage, SIZE);
    texture(&mut script, &objects, overlapping, 0, 1, 1);
    script.call("nvnMemoryPoolFinalize", &[Address(pool)]);
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);

    let finished = run(&script);
    assert_eq!(finished.u64(equal) as u8, 1);
    assert_eq!(finished.bytes(copied, 4), GREEN);
    assert_eq!(finished.bytes(drawn, 4), GREEN);
    assert_eq!(finished.bytes(target, 4), GREEN);
}

/// With a Texture filtering level forced, the translated program and the driver agree on the
/// sampler heap that holds each sampler twice: a draw sampling a 2D texture with its full mip
/// chain at its origin, through a linear repeating sampler, blends the texture's two texels,
/// where an element the driver did not write would read the first.
#[test]
#[ignore = "requires headless Vulkan"]
fn paired_sampler_heaps_agree_with_the_program() {
    const LINEAR_MIPMAP_LINEAR: u64 = 5;
    const LINEAR: u64 = 1;
    const BLOCK_LINEAR: u64 = 0;
    let (mut script, objects, target) = scene(1.0);
    script.force_anisotropy(16.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let builder = Address(script.object());
    let source = script.object();
    script
        .call("nvnTextureBuilderSetDefaults", &[builder])
        .call(
            "nvnTextureBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call("nvnTextureBuilderSetFlags", &[builder, Value(BLOCK_LINEAR)])
        .call("nvnTextureBuilderSetTarget", &[builder, Value(TARGET_2D)])
        .call("nvnTextureBuilderSetSize2D", &[builder, Value(2), Value(1)])
        .call("nvnTextureBuilderSetLevels", &[builder, Value(2)])
        .call(
            "nvnTextureBuilderSetFormat",
            &[builder, Value(FORMAT_RGBA8)],
        )
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(0)],
        )
        .call("nvnTextureInitialize", &[Address(source), builder]);
    // The two texels of level 0 are the first eight bytes of its first block.
    script.data(storage, &[GREEN, BLUE].concat());
    let filters = Some([LINEAR_MIPMAP_LINEAR, LINEAR]);
    bind_sampled_texture_at(&mut script, &objects, pool, source, 256, filters);
    bind_texture_handle(&mut script, &objects, (256 << 20) | 256);
    program(&mut script, &objects, &SAMPLE_ORIGIN_FROM_HEAP);
    point(&mut script, &objects, 0);
    let pixel = pixels(&mut script, &objects, target);
    let blended = |channel: u8| (120..=135).contains(&channel);
    assert!(
        pixel[0] == 0 && blended(pixel[1]) && blended(pixel[2]),
        "{:?}",
        &pixel[..4]
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn bc1_rgb_srgb_samples_opaque_texel() {
    const BC1_RGB_SRGB: u64 = 0x45;
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let source = texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D, BC1_RGB_SRGB, [4, 4, 1]),
        (0, 0),
    );
    // In BC1 with c0 <= c1 and selector bits all 3, BC1_RGBA decodes to transparent black;
    // BC1_RGB_SRGB forces the alpha channel to one.
    script.data(storage, &[0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff]);
    bind_sampled_texture(&mut script, &objects, pool, source);
    bind_texture_handle(&mut script, &objects, (256 << 20) | 256);
    program(&mut script, &objects, &SAMPLE_ORIGIN);
    point(&mut script, &objects, 0);
    assert_eq!(&pixels(&mut script, &objects, target)[..4], &[0, 0, 0, 255]);
}

/// A CPU write to storage that a newer texture was placed over does not reach the older texture,
/// which a draw keeps sampling; registering the older texture again loads the storage into it.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_texture_placed_over_loads_again_when_registered_again() {
    let pixels = placed_over_then(|script, _, texture_pool, older| {
        register_texture(script, texture_pool, PLACED_DESCRIPTOR, older);
    });
    assert_eq!(pixels, [GREEN, GREEN, RED, BLUE].concat());
}

/// As above, with the handle that names the older texture's slot bound again instead.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_texture_placed_over_loads_again_when_bound_again() {
    let pixels = placed_over_then(|script, objects, _, _| {
        bind_texture_slot(script, objects, PLACED_DESCRIPTOR);
    });
    assert_eq!(pixels, [GREEN, GREEN, RED, BLUE].concat());
}

/// A texture made again takes its bytes back from a texture placed over them since: the other one
/// follows no writes until a handle naming it is bound again, and the texture made again shows
/// the writes at its next use. A game that streams textures through one range of memory otherwise
/// has every texture it ever placed there load each write. The second point's stale texel is not
/// the console's result, only the sign that the other texture loaded nothing.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_texture_made_again_displaces_the_one_placed_over_it() {
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    script.data(storage, &GREEN);
    let older = texture(&mut script, &objects, pool, 0, 1, 1);
    let texture_pool = bind_sampled_texture(&mut script, &objects, pool, older);
    bind_texture_slot(&mut script, &objects, PLACED_DESCRIPTOR);
    program(&mut script, &objects, &SAMPLE_ORIGIN);
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    let newer = texture(&mut script, &objects, pool, 0, 2, 1);
    register_texture(&mut script, texture_pool, NEIGHBOUR_DESCRIPTOR, newer);
    bind_texture_slot(&mut script, &objects, NEIGHBOUR_DESCRIPTOR);
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    texture(&mut script, &objects, pool, 0, 1, 1);
    let red = script.object();
    script.data(red, &RED.repeat(256)).copy_object(red, storage);
    point(&mut script, &objects, 1);
    script.submit_and_wait(&objects);
    for (vertex, slot) in [(2, PLACED_DESCRIPTOR), (3, NEIGHBOUR_DESCRIPTOR)] {
        bind_texture_slot(&mut script, &objects, slot);
        point(&mut script, &objects, vertex);
    }
    assert_eq!(
        pixels(&mut script, &objects, target),
        [GREEN, GREEN, RED, RED].concat()
    );
}

/// A texture placed over before its first use still loads later writes once a handle naming it is
/// bound: its slot wakes it although it had no host image when it was placed over.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_texture_placed_over_unused_follows_writes_once_bound() {
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    script.data(storage, &GREEN);
    let older = texture(&mut script, &objects, pool, 0, 1, 1);
    let texture_pool = bind_sampled_texture(&mut script, &objects, pool, older);
    let newer = texture(&mut script, &objects, pool, 0, 2, 1);
    register_texture(&mut script, texture_pool, NEIGHBOUR_DESCRIPTOR, newer);
    bind_texture_slot(&mut script, &objects, PLACED_DESCRIPTOR);
    program(&mut script, &objects, &SAMPLE_ORIGIN);
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    let red = script.object();
    script.data(red, &RED.repeat(256)).copy_object(red, storage);
    point(&mut script, &objects, 1);
    assert_eq!(
        pixels(&mut script, &objects, target)[..8],
        [GREEN, RED].concat()
    );
}

/// A layer made again takes back its own bytes only: a texture placed over another layer of the
/// same array goes on following writes.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_layer_made_again_leaves_the_texture_over_another_layer() {
    const LAYER_SIZE: u64 = 0x200;
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    script.data(storage + LAYER_SIZE, &GREEN);
    let first_layer = |script: &mut Script| {
        texture_at(
            script,
            &objects,
            pool,
            (TARGET_2D, FORMAT_RGBA8, [1, 1, 1]),
            (0, 0),
        )
    };
    texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D_ARRAY, FORMAT_RGBA8, [1, 1, 2]),
        (0, 0),
    );
    first_layer(&mut script);
    let other = super::texels::texture_at_offset(
        &mut script,
        &objects,
        (pool, LAYER_SIZE),
        (TARGET_2D, FORMAT_RGBA8, [2, 1, 1]),
        (0, 0),
    );
    bind_sampled_texture(&mut script, &objects, pool, other);
    bind_texture_slot(&mut script, &objects, PLACED_DESCRIPTOR);
    program(&mut script, &objects, &SAMPLE_ORIGIN);
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    first_layer(&mut script);
    let red = script.object();
    script
        .data(red, &RED.repeat(128))
        .copy_object(red, storage + LAYER_SIZE);
    point(&mut script, &objects, 1);
    assert_eq!(
        pixels(&mut script, &objects, target)[..8],
        [GREEN, RED].concat()
    );
}

/// A layered texture created over a sampled texture's storage takes it as its first layer:
/// a draw through the handle bound before samples the layered texture's texels, here a CPU
/// write made after the layered texture was created.
#[test]
#[ignore = "requires headless Vulkan"]
fn an_absorbed_texture_samples_the_absorbing_texture() {
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let older = texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D, FORMAT_RGBA8, [1, 1, 1]),
        (0, 0),
    );
    script.data(storage, &GREEN);
    bind_sampled_texture(&mut script, &objects, pool, older);
    bind_texture_handle(
        &mut script,
        &objects,
        PLACED_DESCRIPTOR | (PLACED_DESCRIPTOR << 20),
    );
    program(&mut script, &objects, &SAMPLE_ORIGIN);
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D_ARRAY, FORMAT_RGBA8, [1, 1, 2]),
        (0, 0),
    );
    let red = script.object();
    script.data(red, &RED.repeat(256)).copy_object(red, storage);
    point(&mut script, &objects, 1);
    assert_eq!(
        pixels(&mut script, &objects, target)[..8],
        [GREEN, RED].concat()
    );
}

/// Draws that sample through the texture pool's heap each see the registrations made before
/// their submission: one submitted before its slot is registered again, one after, and one
/// sampling a slot first registered after both.
#[test]
#[ignore = "requires headless Vulkan"]
fn heap_draws_sample_the_registrations_before_their_submission() {
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let green = texture(&mut script, &objects, pool, 0, 1, 1);
    let red = texture(&mut script, &objects, pool, 0x1000, 1, 1);
    script.data(storage, &GREEN).data(storage + 0x1000, &RED);
    let texture_pool = bind_sampled_texture(&mut script, &objects, pool, green);
    let submit_and_record = |script: &mut Script| {
        super::sync::submit(script, &objects);
        script.call(
            "nvnCommandBufferBeginRecording",
            &[Address(objects.command_buffer)],
        );
    };
    bind_texture_slot(&mut script, &objects, PLACED_DESCRIPTOR);
    program(&mut script, &objects, &SAMPLE_ORIGIN_FROM_HEAP);
    point(&mut script, &objects, 0);
    submit_and_record(&mut script);
    register_texture(&mut script, texture_pool, PLACED_DESCRIPTOR, red);
    point(&mut script, &objects, 1);
    submit_and_record(&mut script);
    register_texture(&mut script, texture_pool, NEIGHBOUR_DESCRIPTOR, green);
    bind_texture_slot(&mut script, &objects, NEIGHBOUR_DESCRIPTOR);
    point(&mut script, &objects, 2);
    assert_eq!(
        pixels(&mut script, &objects, target)[..12],
        [GREEN, RED, GREEN].concat()
    );
}

/// A game that changes a texture of a large pool between draws many times before the GPU catches
/// up: more changes than the driver keeps versions of the pool's heap for, so that later changes
/// reuse versions. Each draw samples the texture registered before it.
#[test]
#[ignore = "requires headless Vulkan"]
fn draws_past_the_heap_version_limit_keep_their_textures() {
    const SLOTS: u64 = 1 << 19;
    const DRAWS: u64 = 9;
    // More than two, as two versions used in turn would show two colours right by chance.
    const COLORS: [[u8; 4]; 3] = [GREEN, RED, [255; 4]];
    let (mut script, objects, target) = scene_targets_with_width(Script::default(), None, DRAWS);
    let (pool, storage) = script.pool(
        objects.device,
        CPU_UNCACHED | GPU_CACHED,
        0x6000 + SLOTS * 32,
    );
    let textures =
        [0, 0x1000, 0x2000].map(|offset| texture(&mut script, &objects, pool, offset, 1, 1));
    for (offset, color) in [0, 0x1000, 0x2000].into_iter().zip(&COLORS) {
        script.data(storage + offset, color);
    }
    let slot = SLOTS - 1;
    let texture_pool =
        bind_sampled_texture_at(&mut script, &objects, pool, textures[0], slot, None);
    bind_texture_slot(&mut script, &objects, slot);
    program(&mut script, &objects, &SAMPLE_ORIGIN_FROM_HEAP);
    let (_, long) = script.pool(
        objects.device,
        CPU_UNCACHED | GPU_CACHED,
        2 * super::virtual_pools::LONG_BYTES,
    );
    super::virtual_pools::submit_long_copies(&mut script, &objects, long);
    for column in 0..DRAWS {
        if column > 0 {
            let shown = textures[column as usize % textures.len()];
            register_texture(&mut script, texture_pool, slot, shown);
        }
        point(&mut script, &objects, column);
        super::sync::submit(&mut script, &objects);
        script.call(
            "nvnCommandBufferBeginRecording",
            &[Address(objects.command_buffer)],
        );
    }
    script.submit_and_wait(&objects);
    let finished = run(&script);
    assert_eq!(
        finished.bytes(target, DRAWS as usize * GREEN.len()),
        COLORS.concat().repeat(DRAWS as usize / COLORS.len())
    );
}

const PLACED_DESCRIPTOR: u64 = 256;
/// Another slot of that pool.
const NEIGHBOUR_DESCRIPTOR: u64 = PLACED_DESCRIPTOR - 1;
/// Registers `texture` at `slot` of `texture_pool`.
fn register_texture(script: &mut Script, texture_pool: u64, slot: u64, texture: u64) {
    script.call(
        "nvnTexturePoolRegisterTexture",
        &[
            Address(texture_pool),
            Value(slot),
            Address(texture),
            Value(0),
        ],
    );
}
/// Binds the texture at `slot` with the scene's sampler.
fn bind_texture_slot(script: &mut Script, objects: &Objects, slot: u64) {
    bind_texture_handle(script, objects, slot | (PLACED_DESCRIPTOR << 20));
}
/// TEX samples (0, 0) at level zero through the bound texture handle at CB2 word 8; the host
/// reads the texture from the texture pool's heap.
const SAMPLE_ORIGIN_FROM_HEAP: [u64; 4] = [
    MOV_ZERO | 1,
    MOV_ZERO | 2,
    (0x3000u64 << 50)
        | (1 << 55)
        | (2 << 28)
        | (15 << 31)
        | (8 << 36)
        | (255 << 20)
        | (1 << 8)
        | (7 << 16),
    EXIT,
];
/// TLD reads texel (0, 0) through the bound texture handle at CB2 word 8.
pub(super) const SAMPLE_ORIGIN: [u64; 4] = [
    MOV_ZERO | 1,
    MOV_ZERO | 2,
    (0x3700u64 << 50) | (2 << 28) | (15 << 31) | (8 << 36) | (1 << 8) | (7 << 16),
    EXIT,
];

/// The target's pixels after a draw samples a green 1x1 texture into pixel 0, a wider texture
/// is placed over its storage and the CPU writes red there, a draw samples into pixel 1, and
/// `name_again` (given the texture pool and the older texture) precedes a draw into pixel 2.
fn placed_over_then(name_again: impl FnOnce(&mut Script, &Objects, u64, u64)) -> Vec<u8> {
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let older = texture(&mut script, &objects, pool, 0, 1, 1);
    script.data(storage, &GREEN);
    let texture_pool = bind_sampled_texture(&mut script, &objects, pool, older);
    bind_texture_slot(&mut script, &objects, PLACED_DESCRIPTOR);
    program(&mut script, &objects, &SAMPLE_ORIGIN);
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    texture(&mut script, &objects, pool, 0, 2, 1);
    let red = script.object();
    script.data(red, &RED.repeat(256)).copy_object(red, storage);
    point(&mut script, &objects, 1);
    script.submit_and_wait(&objects);
    name_again(&mut script, &objects, texture_pool, older);
    point(&mut script, &objects, 2);
    pixels(&mut script, &objects, target)
}

/// Draws that read their own target's storage through a buffer texture end, and each reads what
/// the draws before it rendered.
#[test]
#[ignore = "requires headless Vulkan"]
fn draws_read_their_targets_storage_through_a_buffer() {
    const TARGET_BUFFER: u64 = 10;
    const DESCRIPTOR: u64 = 256;
    /// `NVN_BARRIER_ORDER_FRAGMENTS` and `NVN_BARRIER_INVALIDATE_TEXTURE`.
    const RENDERED_BEFORE_TEXTURES: u64 = 0x2 | 0x10;
    // TLD reads texel 0 of a buffer texture through the bound handle at CB2 word 8.
    let read_first = [
        MOV_ZERO | 1,
        (0x3700u64 << 50) | (15 << 31) | (8 << 36) | (1 << 8) | (7 << 16),
        EXIT,
    ];
    let (mut script, objects, _) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    script.data(storage, &BLUE.repeat(WIDTH as usize));
    let target = texture(&mut script, &objects, pool, 0, WIDTH, 1);
    let layout = (TARGET_BUFFER, FORMAT_RGBA8, [WIDTH, 1, 1]);
    let buffer_texture = texture_at_offset(&mut script, &objects, (pool, 0), layout, (0, 0));
    bind_sampled_texture(&mut script, &objects, pool, buffer_texture);
    bind_texture_handle(&mut script, &objects, DESCRIPTOR | (DESCRIPTOR << 20));
    let targets = script.object();
    let buffer = Address(objects.command_buffer);
    script.pointer(targets, target).call(
        "nvnCommandBufferSetRenderTargets",
        &[
            buffer,
            Value(1),
            Address(targets),
            Value(0),
            Value(0),
            Value(0),
        ],
    );
    point(&mut script, &objects, 0);
    program(&mut script, &objects, &read_first);
    for column in [1, 2] {
        script.call(
            "nvnCommandBufferBarrier",
            &[buffer, Value(RENDERED_BEFORE_TEXTURES)],
        );
        point(&mut script, &objects, column);
    }
    let read = pixels(&mut script, &objects, storage);
    assert_eq!(read, [RED, RED, RED, BLUE].concat());
}

/// Binds `handle` to texture binding 0 of the fragment stage.
pub(super) fn bind_texture_handle(script: &mut Script, objects: &Objects, handle: u64) {
    script.call(
        "nvnCommandBufferBindTexture",
        &[
            Address(objects.command_buffer),
            Value(1),
            Value(0),
            Value(handle),
        ],
    );
}

/// A scalar shader's split texture/sampler CB key selects the registered image at execution,
/// using the same encoding as translation and specialization-cache checks.
#[test]
#[ignore = "requires headless Vulkan"]
fn split_shader_handles_select_the_registered_texture() {
    let (mut script, objects, target, storage) = sampled_scene();
    const DESCRIPTOR: u32 = 256;
    script.data(storage + 0xa010, &DESCRIPTOR.to_le_bytes());
    script.data(storage + 0xb030, &(DESCRIPTOR << 20).to_le_bytes());
    let buffer = Address(objects.command_buffer);
    for (index, address) in [(0, storage + 0xa000), (1, storage + 0xb000)] {
        script.call(
            "nvnCommandBufferBindUniformBuffer",
            &[buffer, Value(1), Value(index), Address(address), Value(256)],
        );
    }
    // MOV from CB3 word4 and CB4 word12, OR the words into R6, then fetch texel(0,0).
    let fragment = [
        (0x1326u64 << 50) | (3 << 34) | (4 << 20) | (7 << 16) | 6,
        (0x1326u64 << 50) | (4 << 34) | (12 << 20) | (7 << 16) | 7,
        (0x1710u64 << 50) | (1 << 41) | (7 << 48) | (7 << 20) | (6 << 8) | (7 << 16) | 6,
        0x0100_0000_0007_f001,
        0x0100_0000_0007_f002,
        (0x3740u64 << 50) | (2 << 28) | (6 << 20) | (15 << 31) | (1 << 8) | (7 << 16),
        0xe300_0000_0007_000f,
    ];
    program(&mut script, &objects, &fragment);
    point(&mut script, &objects, 0);
    let result = pixels(&mut script, &objects, target);
    assert_eq!(result, [GREEN, BLUE, BLUE, BLUE].concat());
}

/// A uniform buffer bound to the vertex and the fragment stage holds the handle the fragment
/// stage fetches through. An update of the handle between two draws reaches the fragment stage
/// of the second draw after the vertex stage committed it. The vertex stage reads the buffer at
/// a computed offset, and a second update lies too far from the handle for one version to hold
/// both.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_handle_update_reaches_each_stage_reading_the_buffer() {
    const GREEN_SLOT: u64 = 256;
    const RED_SLOT: u64 = 257;
    const SAMPLER_SLOT: u64 = 256;
    const BOUND: u64 = 0x2000;
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let green = texture(&mut script, &objects, pool, 0, 1, 1);
    let red = texture(&mut script, &objects, pool, 0x1000, 1, 1);
    let texture_pool = bind_sampled_texture_at(&mut script, &objects, pool, red, RED_SLOT, None);
    script.call(
        "nvnTexturePoolRegisterTexture",
        &[
            Address(texture_pool),
            Value(GREEN_SLOT),
            Address(green),
            Value(0),
        ],
    );
    let (uniform, update, vertex_output) = (storage + 0x8000, storage + 0xa000, storage + 0xa100);
    script
        .data(storage, &GREEN)
        .data(storage + 0x1000, &RED)
        .data(uniform, &(GREEN_SLOT | SAMPLER_SLOT << 20).to_le_bytes())
        .data(update, &(RED_SLOT | SAMPLER_SLOT << 20).to_le_bytes());
    // The vertex stage stores `c[3][c[3][0x80]]` to storage buffer 0, whose address the
    // driver's constants hold at 0x110, and places the point.
    let vertex = [
        (0x1326u64 << 50) | ((0x110 / 4) << 20) | (7 << 16),
        (0x1326u64 << 50) | ((0x114 / 4) << 20) | (7 << 16) | 1,
        (0x1326u64 << 50) | (3 << 34) | ((0x80 / 4) << 20) | (7 << 16) | 5,
        0xef90_0000_0000_0000 | (4 << 48) | (3 << 36) | (5 << 8) | (7 << 16) | 6,
        (0x3bb6u64 << 50) | (4 << 48) | (1 << 45) | (7 << 16) | 6,
        MOV_ZERO,
        MOV_ZERO | 1,
        MOV_ZERO | 2,
        MOV_ONE | 3,
        0xeff1_8000_0707_ff00,
        EXIT,
    ];
    // The fragment stage fetches texel (0, 0) through the handle at CB3 word 0.
    let fragment = [
        (0x1326u64 << 50) | (3 << 34) | (7 << 16) | 6,
        MOV_ZERO | 1,
        MOV_ZERO | 2,
        (0x3740u64 << 50) | (2 << 28) | (6 << 20) | (15 << 31) | (1 << 8) | (7 << 16),
        EXIT,
    ];
    program_with_vertex(&mut script, &objects, &vertex, &fragment);
    let buffer = Address(objects.command_buffer);
    for stage in [VERTEX_STAGE, FRAGMENT_STAGE] {
        script.call(
            "nvnCommandBufferBindUniformBuffer",
            &[
                buffer,
                Value(stage),
                Value(0),
                Address(uniform),
                Value(BOUND),
            ],
        );
    }
    script.call(
        "nvnCommandBufferBindStorageBuffer",
        &[buffer, Value(0), Value(0), Address(vertex_output), Value(4)],
    );
    point(&mut script, &objects, 0);
    for offset in [0, BOUND - 4] {
        script.call(
            "nvnCommandBufferUpdateUniformBuffer",
            &[
                buffer,
                Address(uniform),
                Value(BOUND),
                Value(offset),
                Value(4),
                Address(update),
            ],
        );
    }
    point(&mut script, &objects, 1);
    assert_eq!(
        pixels(&mut script, &objects, target),
        [GREEN, RED, BLUE, BLUE].concat()
    );
}

/// An array fetch from 2D storage binds a one-layer array view rather than a missing texture.
#[test]
#[ignore = "requires headless Vulkan"]
fn array_shader_samples_layer_zero_of_a_2d_texture() {
    let (mut script, objects, target, _) = sampled_scene();
    const DESCRIPTOR: u64 = 256;
    script.call(
        "nvnCommandBufferBindTexture",
        &[
            Address(objects.command_buffer),
            Value(1),
            Value(0),
            Value(DESCRIPTOR | (DESCRIPTOR << 20)),
        ],
    );
    // Layer, X and Y are zero in R1..R3; TLD uses the bound handle at CB2 word 8.
    let fragment = [
        0x0100_0000_0007_f001,
        0x0100_0000_0007_f002,
        0x0100_0000_0007_f003,
        (0x3700u64 << 50) | (3 << 28) | (15 << 31) | (8 << 36) | (1 << 8) | (7 << 16),
        0xe300_0000_0007_000f,
    ];
    program(&mut script, &objects, &fragment);
    point(&mut script, &objects, 0);
    assert_eq!(
        pixels(&mut script, &objects, target),
        [GREEN, BLUE, BLUE, BLUE].concat()
    );
}

/// Programs whose pool heap sets differ draw in turn, and each samples the texture through the
/// heaps the program change kept or bound: a 2D sample through the shared texture and sampler
/// heaps, and an array fetch through a heap of its own.
#[test]
#[ignore = "requires headless Vulkan"]
fn programs_with_other_heap_sets_sample_in_turn() {
    let (mut script, objects, target, _) = sampled_scene();
    bind_texture_handle(
        &mut script,
        &objects,
        PLACED_DESCRIPTOR | (PLACED_DESCRIPTOR << 20),
    );
    // Layer, X and Y are zero in R1..R3; TLD with an array shape reads layer zero.
    let array_fetch = [
        0x0100_0000_0007_f001,
        0x0100_0000_0007_f002,
        0x0100_0000_0007_f003,
        (0x3700u64 << 50) | (3 << 28) | (15 << 31) | (8 << 36) | (1 << 8) | (7 << 16),
        EXIT,
    ];
    for (column, fragment) in [
        (0, &SAMPLE_ORIGIN_FROM_HEAP[..]),
        (1, &array_fetch[..]),
        (2, &SAMPLE_ORIGIN_FROM_HEAP[..]),
    ] {
        program(&mut script, &objects, fragment);
        point(&mut script, &objects, column);
    }
    assert_eq!(
        pixels(&mut script, &objects, target),
        [GREEN, GREEN, GREEN, BLUE].concat()
    );
}

/// The alpha test compares with the value each draw pushes: of three draws of one program, the
/// one whose value is above the fragment's alpha value is discarded.
#[test]
#[ignore = "requires headless Vulkan"]
fn alpha_test_values_change_between_draws_of_one_program() {
    const GREATER: u64 = 5;
    let (mut script, objects, target) = scene(0.5);
    let buffer = Address(objects.command_buffer);
    let color = script.object();
    script
        .call("nvnColorStateSetDefaults", &[Address(color)])
        .call(
            "nvnColorStateSetAlphaTest",
            &[Address(color), Value(GREATER)],
        )
        .call("nvnCommandBufferBindColorState", &[buffer, Address(color)]);
    for (column, value) in [(0, 0.25), (1, 0.75), (2, 0.25)] {
        script.call_with("nvnCommandBufferSetAlphaRef", &[buffer], &[value], None);
        point(&mut script, &objects, column);
    }
    let pixels = pixels(&mut script, &objects, target);
    let pixel = |column: usize| &pixels[column * BLUE.len()..(column + 1) * BLUE.len()];
    assert_ne!(pixel(0), BLUE);
    assert_eq!(pixel(1), BLUE);
    assert_eq!(pixel(2), pixel(0));
}

/// A deferred texture bind reads its array at submission: the handle the game writes after the
/// bind is the one the draw samples.
#[test]
#[ignore = "requires headless Vulkan"]
fn deferred_texture_binds_read_their_array_at_submit() {
    const DESCRIPTOR: u64 = 256;
    let (mut script, objects, target, _) = sampled_scene();
    let array = script.object();
    let submitted = script.object();
    script.data(submitted, &(DESCRIPTOR | (DESCRIPTOR << 20)).to_le_bytes());
    script
        .call(
            "nvnCommandBufferBindTexturesDeferred",
            &[
                Address(objects.command_buffer),
                Value(1),
                Value(0),
                Value(1),
                Address(array),
            ],
        )
        .copy_object(submitted, array);
    // TLD reads texel (0, 0) through the bound texture handle at CB2 word 8.
    program(
        &mut script,
        &objects,
        &[
            0x0100_0000_0007_f001,
            0x0100_0000_0007_f002,
            (0x3700u64 << 50) | (2 << 28) | (15 << 31) | (8 << 36) | (1 << 8) | (7 << 16),
            0xe300_0000_0007_000f,
        ],
    );
    point(&mut script, &objects, 0);
    assert_eq!(
        pixels(&mut script, &objects, target),
        [GREEN, BLUE, BLUE, BLUE].concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn image_arrays_supply_recorded_and_deferred_handle_words() {
    const FRAGMENT: u64 = 1;
    const FIRST: u64 = 2;
    const IMAGE_WORD: u64 = 0x120 / 4 + FIRST * 2;
    let (mut script, objects, target) = scene_targets(Script::default(), None);
    let buffer = Address(objects.command_buffer);
    let immediate = script.object();
    let deferred = script.object();
    let replacement = script.object();
    let one = u64::from(1.0f32.to_bits());
    script
        .data(immediate, &[one, one << 32].map(u64::to_le_bytes).concat())
        .data(replacement, &one.to_le_bytes())
        .call(
            "nvnCommandBufferBindImages",
            &[
                buffer,
                Value(FRAGMENT),
                Value(FIRST),
                Value(2),
                Address(immediate),
            ],
        )
        .call(
            "nvnCommandBufferBindImagesDeferred",
            &[
                buffer,
                Value(FRAGMENT),
                Value(FIRST + 2),
                Value(1),
                Address(deferred),
            ],
        )
        .copy_object(replacement, deferred)
        .copy_object(replacement, immediate);
    // Move the first low word, the second high word and the deferred low word from CB2.
    let read_handle_word =
        |register: u64, word: u64| 0x4c98_0780_0007_0000 | (2 << 34) | (word << 20) | register;
    program(
        &mut script,
        &objects,
        &[
            read_handle_word(0, IMAGE_WORD),
            read_handle_word(1, IMAGE_WORD + 3),
            read_handle_word(2, IMAGE_WORD + 4),
            MOV_ONE | 3,
            EXIT,
        ],
    );
    point(&mut script, &objects, 0);
    assert_eq!(
        pixels(&mut script, &objects, target),
        [[255; 4], BLUE, BLUE, BLUE].concat()
    );
}

/// Each separate texture bind supplies its own CB2 slot. The deferred bind reads the
/// handle written after recording it.
#[test]
#[ignore = "requires headless Vulkan"]
fn separate_texture_binds_supply_their_shader_words() {
    const HANDLE: u64 = (1 << 32) | PLACED_DESCRIPTOR;
    const SEPARATE_TEXTURE_FIRST_WORD: u64 = 0x168 / 4;
    let (mut script, objects, target, _) = sampled_scene();
    let buffer = Address(objects.command_buffer);
    let fragment = Value(1);
    let handles = script.object();
    let deferred = script.object();
    script
        .data(handles, &HANDLE.to_le_bytes())
        .call(
            "nvnCommandBufferBindSeparateTexture",
            &[buffer, fragment, Value(0), Value(HANDLE)],
        )
        .call(
            "nvnCommandBufferBindSeparateTextures",
            &[buffer, fragment, Value(1), Value(1), Address(handles)],
        )
        .call(
            "nvnCommandBufferBindSeparateTexturesDeferred",
            &[buffer, fragment, Value(2), Value(1), Address(deferred)],
        )
        .copy_object(handles, deferred);
    for pixel in 0..3 {
        let word = SEPARATE_TEXTURE_FIRST_WORD + pixel * 2;
        // TLD reads texel (0, 0) through the separate texture handle at CB2[word].
        program(
            &mut script,
            &objects,
            &[
                MOV_ZERO | 1,
                MOV_ZERO | 2,
                (0x3700_u64 << 50) | (2 << 28) | (15 << 31) | (word << 36) | (1 << 8) | (7 << 16),
                EXIT,
            ],
        );
        point(&mut script, &objects, pixel);
    }
    assert_eq!(
        pixels(&mut script, &objects, target),
        [GREEN, GREEN, GREEN, BLUE].concat()
    );
}

/// Both separate bind ranges supply low words to CB2. Deferred binds read the handles written
/// after recording, and the neighboring texture words retain their fill.
#[test]
#[ignore = "requires headless Vulkan"]
fn separate_binds_supply_words_at_their_shader_offsets() {
    const TEXTURE_HANDLE: u64 = (1 << 32) | PLACED_DESCRIPTOR;
    // A sampler ID whose encoded handle word is the bit pattern for 1.0f32.
    const SAMPLER_HANDLE: u64 = 0x3f8 << 20;
    const FIRST_TEXTURE_WORD: u64 = 0x168 / 4;
    const FIRST_SAMPLER_WORD: u64 = 0x568 / 4;
    const YELLOW: [u8; 4] = [255, 255, 0, 255];
    let (mut script, objects, target, _) = sampled_scene();
    let buffer = Address(objects.command_buffer);
    let fragment = Value(1);
    for (single, array, submit_time, handle) in [
        (
            "nvnCommandBufferBindSeparateTexture",
            "nvnCommandBufferBindSeparateTextures",
            "nvnCommandBufferBindSeparateTexturesDeferred",
            TEXTURE_HANDLE,
        ),
        (
            "nvnCommandBufferBindSeparateSampler",
            "nvnCommandBufferBindSeparateSamplers",
            "nvnCommandBufferBindSeparateSamplersDeferred",
            SAMPLER_HANDLE,
        ),
    ] {
        let handles = script.object();
        let deferred = script.object();
        script
            .data(handles, &handle.to_le_bytes())
            .call(single, &[buffer, fragment, Value(0), Value(handle)])
            .call(
                array,
                &[buffer, fragment, Value(1), Value(1), Address(handles)],
            )
            .call(
                submit_time,
                &[buffer, fragment, Value(2), Value(1), Address(deferred)],
            )
            .copy_object(handles, deferred);
    }
    for pixel in 0..3 {
        let texture_word = FIRST_TEXTURE_WORD + pixel * 2;
        let sampler_word = FIRST_SAMPLER_WORD + pixel * 2;
        // TLD fetches the green texel. MOV reads the sampler word into red, and I2F converts
        // the texture's neighboring word to the blue component.
        program(
            &mut script,
            &objects,
            &[
                MOV_ZERO | 1,
                MOV_ZERO | 2,
                (0x3700_u64 << 50)
                    | (2 << 28)
                    | (15 << 31)
                    | (texture_word << 36)
                    | (1 << 8)
                    | (7 << 16),
                (0x1326_u64 << 50) | (2 << 34) | (sampler_word << 20) | (7 << 16),
                (0x132e_u64 << 50) | (2 << 34) | ((texture_word + 1) << 20) | (7 << 16) | 0xa02,
                EXIT,
            ],
        );
        point(&mut script, &objects, pixel);
    }
    assert_eq!(
        pixels(&mut script, &objects, target),
        [YELLOW, YELLOW, YELLOW, BLUE].concat()
    );
}

/// Compressed sRGB texels reach a linear target through the shared ASTC upload and sampler.
#[test]
#[ignore = "requires headless Vulkan"]
fn astc_srgb_texels_are_decoded_and_sampled_in_linear_space() {
    const ASTC_8X8_SRGB: u64 = 0x8e;
    const DESCRIPTOR: u64 = 256;
    const BLOCK_HEIGHT_LOG2: u32 = 3;
    // LDR void extent with unspecified coordinates. UNORM16 channels are
    // 0x8080 for RGB and 0xffff for the alpha channel.
    const BLOCK: [u8; 16] = [
        0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0xff,
        0xff,
    ];
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    script.data(storage, &BLOCK);
    let builder = Address(script.object());
    let source = script.object();
    let layout = script.object();
    script
        .data(layout, &BLOCK_HEIGHT_LOG2.to_le_bytes())
        .call("nvnTextureBuilderSetDefaults", &[builder])
        .call(
            "nvnTextureBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call("nvnTextureBuilderSetSize2D", &[builder, Value(8), Value(8)])
        .call(
            "nvnTextureBuilderSetFormat",
            &[builder, Value(ASTC_8X8_SRGB)],
        )
        .call(
            "nvnTextureBuilderSetPackagedTextureLayout",
            &[builder, Address(layout)],
        )
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(0)],
        )
        .call("nvnTextureInitialize", &[Address(source), builder]);
    bind_sampled_texture(&mut script, &objects, pool, source);
    script.call(
        "nvnCommandBufferBindTexture",
        &[
            Address(objects.command_buffer),
            Value(1),
            Value(0),
            Value(DESCRIPTOR | (DESCRIPTOR << 20)),
        ],
    );
    // TLD reads texel (0, 0) through the bound texture handle at CB2 word 8.
    program(
        &mut script,
        &objects,
        &[
            0x0100_0000_0007_f001,
            0x0100_0000_0007_f002,
            (0x3700u64 << 50) | (2 << 28) | (15 << 31) | (8 << 36) | (1 << 8) | (7 << 16),
            0xe300_0000_0007_000f,
        ],
    );
    point(&mut script, &objects, 0);
    assert_eq!(
        pixels(&mut script, &objects, target),
        [[55, 55, 55, 255], BLUE, BLUE, BLUE].concat()
    );
}

/// An ASTC region `nvnTextureWriteTexels` writes into a sampled image converts into it.
#[test]
#[ignore = "requires headless Vulkan"]
fn astc_texel_writes_reach_a_sampled_image() {
    const ASTC_8X8_SRGB: u64 = 0x8e;
    // LDR void extents with unspecified coordinates: grey, then opaque red.
    const GREY: [u8; 16] = [
        0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0xff,
        0xff,
    ];
    const RED_BLOCK: [u8; 16] = [
        0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0xff, 0xff,
    ];
    assert_eq!(
        sampled_before_and_after_texel_writes(ASTC_8X8_SRGB, &GREY, &RED_BLOCK),
        [[55, 55, 55, 255], [255, 0, 0, 255], BLUE, BLUE].concat()
    );
}

/// Texels `nvnTextureWriteTexels` writes into a sampled uncompressed image reach a later draw.
#[test]
#[ignore = "requires headless Vulkan"]
fn uncompressed_texel_writes_reach_a_sampled_image() {
    const RGBA8: u64 = 0x25;
    const GREY: [u8; 4] = [128, 128, 128, 255];
    let red = [255u8, 0, 0, 255].repeat(64);
    assert_eq!(
        sampled_before_and_after_texel_writes(RGBA8, &GREY, &red),
        [[128, 128, 128, 255], [255, 0, 0, 255], BLUE, BLUE].concat()
    );
}

/// The target's pixels after a draw samples texel (0, 0) of an 8x8 texture of `format` whose
/// storage starts with `stored` into pixel 0, `nvnTextureWriteTexels` writes `written` over the
/// whole texture, and a second draw samples it into pixel 1.
fn sampled_before_and_after_texel_writes(format: u64, stored: &[u8], written: &[u8]) -> Vec<u8> {
    const DESCRIPTOR: u64 = 256;
    const BLOCK_HEIGHT_LOG2: u32 = 3;
    let (mut script, objects, target) = scene(1.0);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    script.data(storage, stored);
    let builder = Address(script.object());
    let source = script.object();
    let layout = script.object();
    script
        .data(layout, &BLOCK_HEIGHT_LOG2.to_le_bytes())
        .call("nvnTextureBuilderSetDefaults", &[builder])
        .call(
            "nvnTextureBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call("nvnTextureBuilderSetSize2D", &[builder, Value(8), Value(8)])
        .call("nvnTextureBuilderSetFormat", &[builder, Value(format)])
        .call(
            "nvnTextureBuilderSetPackagedTextureLayout",
            &[builder, Address(layout)],
        )
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(0)],
        )
        .call("nvnTextureInitialize", &[Address(source), builder]);
    bind_sampled_texture(&mut script, &objects, pool, source);
    script.call(
        "nvnCommandBufferBindTexture",
        &[
            Address(objects.command_buffer),
            Value(1),
            Value(0),
            Value(DESCRIPTOR | (DESCRIPTOR << 20)),
        ],
    );
    // TLD reads texel (0, 0) through the bound texture handle at CB2 word 8.
    program(
        &mut script,
        &objects,
        &[
            0x0100_0000_0007_f001,
            0x0100_0000_0007_f002,
            (0x3700u64 << 50) | (2 << 28) | (15 << 31) | (8 << 36) | (1 << 8) | (7 << 16),
            0xe300_0000_0007_000f,
        ],
    );
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    let region = script.object();
    let texels = script.object();
    script
        .data(
            region,
            &[0u32, 0, 0, 8, 8, 1].map(u32::to_le_bytes).concat(),
        )
        .data(texels, written)
        .call(
            "nvnTextureWriteTexels",
            &[Address(source), Value(0), Address(region), Address(texels)],
        );
    point(&mut script, &objects, 1);
    pixels(&mut script, &objects, target)
}

/// Installs Ampere shader words with each stage's version-201 control and returns the program.
/// A control longer than its fields carries data the fields locate after them.
pub(super) fn bind_ampere_program<Control: AsRef<[u8]>>(
    script: &mut Script,
    objects: &Objects,
    stages: &[(u8, Vec<u64>, Control)],
) -> u64 {
    let count = stages.len() as u64;
    let (mut code, controls) = shader_storage(script, objects, count);
    let shaders = script.object();
    let mut mask = 0;
    for (index, (stage, words, control)) in stages.iter().enumerate() {
        let mut fields = control.as_ref().to_vec();
        assert!(fields.len() <= CONTROL_BYTES as usize);
        let bytes: Vec<_> = words.iter().copied().flat_map(u64::to_le_bytes).collect();
        if fields[0x38..0x3c] == [0; 4] {
            fields[0x38..0x3c].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        }
        for (at, value) in [
            (4, 201u32),
            (8, script.ampere_control_minor()),
            (0xc, 0xe0170),
            (0x44, bytes.len() as u32),
        ] {
            fields[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        fields[0x56] = *stage;
        let control = controls + index as u64 * CONTROL_BYTES;
        let record = shaders + index as u64 * 16;
        script
            .data(code, &bytes)
            .data(control, &fields)
            .pointer(record, code)
            .pointer(record + 8, control);
        code += (bytes.len() as u64).next_multiple_of(256);
        mask |= 1 << stage;
    }
    set_and_bind_program(script, objects, shaders, count, mask, None)
}

/// Sets the version-201 compute control fields of a dispatch that reads uniform and storage
/// addresses from the packed bank.
pub(super) fn dispatch_control_fields(fields: &mut [u8; 0xd8]) {
    for at in [0x58, 0x5c, 0x60] {
        fields[at] = 1;
    }
    fields[0xa8] = 1;
    fields[0xa9] = 1;
    fields[0xb1] = 5;
    fields[0xb2] = 1;
    fields[0xb6] = 1;
    fields[0xba] = 136;
}

/// A compute shader reads its group count, pushed word, storage address and image handle
/// from one packed bank. The queue publishes both the buffer and surface writes.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn packed_compute_reads_push_data_and_gpu_written_counts() {
    let mut script = Script::api_231();
    let objects = script.device();
    // Only workgroup Y=0 writes the shared result and image.
    let mut words = vec![
        0x0000_0000_0006_7919,
        0x000e_2200_0000_2600, // S2R R6, SR_CTAID.Y
        0x0000_0000_0600_780c,
        0x000f_c800_03f0_5070, // ISETP.NE.U32.AND P0, PT, R6, 0, PT
        0x094d,
        ampere::EXIT[1], // @P0 EXIT
        0x0000_1c00_0000_7a02,
        0x000f_c800_0000_0f00, // MOV R0, c[0][0x70]
        0x0000_1d00_0001_7a02,
        0x000f_c800_0000_0f00, // MOV R1, c[0][0x74]
    ];
    // Copy the bank size, all three group counts and the pushed word to the storage range.
    for offset in [0_u64, 4, 8, 12, 16] {
        words.extend([
            (offset << 38) | 0x0002_7a02,
            0x000f_c800_0000_0f00, // MOV R2, c[0][offset]
            (offset << 40) | 0x0000_0002_0000_7986,
            0x000f_c800_0c10_093f, // STG.E [R0.64+offset], R2
        ]);
    }
    words.extend([
        0x0000_0001_000c_7882,
        0x000f_e200_0000_0000, // UMOV UR12, 1
        0x0040_0000_000a_7ab9,
        0x000f_e200_0000_0a00, // ULDC.64 UR10, c[1][0] (byte offset 16)
        0x0000_1800_000e_7ab9,
        0x000f_e200_0000_0a00, // ULDC.64 UR14, c[0][0x60] (uniform binding 4)
        0x0000_000e_0c0a_72a5,
        0x000f_e200_0f8e_000a, // UIMAD.WIDE.U32 UR10, UR12, UR14, UR10
        0x0000_000f_0c0c_72a4,
        0x000f_e200_0f8e_023f, // UIMAD UR12, UR12, UR15, URZ
        0x0000_000c_0b0b_7290,
        0x000f_e200_0fff_e03f, // UIADD3 UR11, UR11, UR12, URZ
        0x0000_000a_ff03_7981,
        0x000e_a800_0c1e_a900, // LDG.E.STRONG.GPU R3, [RZ+UR10.64]
        0x0000_1403_0000_7986,
        0x000f_c800_0c10_093f, // STG.E [R0.64+0x14], R3
        0x0000_0500_0004_7a02,
        0x000f_c800_0000_0f00, // MOV R4, c[0][0x14] (zero push padding)
        0x0000_0500_0005_7a02,
        0x000f_c800_0000_0f00, // MOV R5, c[0][0x14]
        0x7000_2002_0400_7b9b,
        0x000f_e200_0010_a100, // SUST.P c[0][0x80], (R4,R5), R2, .R
    ]);
    words.extend(ampere::EXIT);
    let mut fields = [0u8; 0xd8];
    let code_bytes = (words.len() * size_of::<u64>()) as u32;
    let constants = code_bytes.next_multiple_of(256);
    fields[0x38..0x3c].copy_from_slice(&code_bytes.to_le_bytes());
    fields[0x3c..0x40].copy_from_slice(&8u32.to_le_bytes());
    fields[0x40..0x44].copy_from_slice(&constants.to_le_bytes());
    words.resize(constants as usize / size_of::<u64>(), 0);
    words.push(16);
    dispatch_control_fields(&mut fields);
    bind_ampere_program(&mut script, &objects, &[(5, words, fields)]);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let buffer = Address(objects.command_buffer);
    const IMAGE_FLAG: u64 = 4;
    const R8_UNORM: u64 = 0x01;
    const R32_UINT: u64 = 0x0b;
    const IMAGE_ID: u64 = 256;
    let (pool, texels) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x8000);
    let [image, changed_format, replacement] =
        [(0, R32_UINT), (0x1000, R8_UNORM), (0x2000, R32_UINT)].map(|(offset, format)| {
            texture_at_offset(
                &mut script,
                &objects,
                (pool, offset),
                (TARGET_2D, format, [1; 3]),
                (IMAGE_FLAG, 0),
            )
        });
    let descriptors = Address(script.object());
    script.call(
        "nvnTexturePoolInitialize",
        &[
            descriptors,
            Address(pool),
            Value(0x4000),
            Value(IMAGE_ID + 2),
        ],
    );
    for (id, texture) in [(IMAGE_ID, image), (IMAGE_ID + 1, changed_format)] {
        script.call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(id), Address(texture), Value(0)],
        );
    }
    script
        .call("nvnCommandBufferSetTexturePool", &[buffer, descriptors])
        .call(
            "nvnCommandBufferBindImage",
            &[buffer, Value(5), Value(0), Value(IMAGE_ID)],
        );
    let sample = (128.0_f32 / 255.0).to_bits();
    let push = script.object();
    let commands = output + 0x300;
    let uniform = output + 0x400;
    let marker = 0x89ab_cdef_u32;
    script.data(uniform + 16, &marker.to_le_bytes()).call(
        "nvnCommandBufferBindUniformBuffer",
        &[buffer, Value(5), Value(4), Address(uniform), Value(256)],
    );
    script
        .data(push, &[17u32, sample].map(u32::to_le_bytes).concat())
        .data(commands + 16, &[1u32, 3, 1].map(u32::to_le_bytes).concat());
    for i in 0..2 {
        script
            .call(
                "nvnCommandBufferBindStorageBuffer",
                &[
                    buffer,
                    Value(5),
                    Value(0),
                    Address(output + i * 256),
                    Value(256),
                ],
            )
            .call(
                "nvnCommandBufferPushComputeConstants",
                &[buffer, Value(0), Value(0), Value(4), Address(push + i * 4)],
            );
        if i == 0 {
            script.call(
                "nvnCommandBufferDispatchCompute",
                &[buffer, Value(1), Value(2), Value(1)],
            );
        } else {
            script
                .call(
                    "nvnCommandBufferCopyBufferToBuffer",
                    &[
                        buffer,
                        Address(commands + 16),
                        Address(commands),
                        Value(12),
                        Value(0),
                    ],
                )
                .call(
                    "nvnCommandBufferDispatchComputeIndirect",
                    &[buffer, Address(commands)],
                );
        }
    }
    script.submit_and_wait(&objects);
    // Only the handle bind, then only the registration, changes the image format.
    let dispatch = [buffer, Value(1), Value(3), Value(1)];
    script
        .call(
            "nvnCommandBufferBindImage",
            &[buffer, Value(5), Value(0), Value(IMAGE_ID + 1)],
        )
        .call("nvnCommandBufferDispatchCompute", &dispatch);
    script.submit_and_wait(&objects);
    script
        .call(
            "nvnTexturePoolRegisterImage",
            &[
                descriptors,
                Value(IMAGE_ID + 1),
                Address(replacement),
                Value(0),
            ],
        )
        .call("nvnCommandBufferDispatchCompute", &dispatch);
    script.submit_and_wait(&objects);
    let observed = script.object();
    for i in 0..2 {
        for offset in [0, 8, 16] {
            script.observe(output + i * 256 + offset, observed + i * 24 + offset);
        }
    }
    script.observe(texels, observed + 48);
    script.observe(texels + 0x1000, observed + 56);
    script.observe(texels + 0x2000, observed + 64);
    let finished = run(&script);
    for (i, expected) in [
        [144u32, 1, 2, 1, 17, marker],
        [144, 1, 3, 1, sample, marker],
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(
            finished.bytes(observed + i as u64 * 24, 24),
            expected.map(u32::to_le_bytes).concat()
        );
    }
    assert_eq!(finished.u64(observed + 48) as u32, sample);
    assert_eq!(finished.bytes(observed + 56, 1), &[128]);
    assert_eq!(finished.u64(observed + 64) as u32, sample);
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn storage_texel_buffer_writes_in_compute() {
    const TARGET_BUFFER: u64 = 10;
    const IMAGE_FLAG: u64 = 4;
    const R32_UINT: u64 = 0x0b;
    const IMAGE_ID: u64 = 256;
    const FIRST_WORD: u32 = 0x1122_3344;
    const SECOND_WORD: u32 = 0x5566_7788;
    let mut script = Script::api_231();
    let objects = script.device();
    let mut words = vec![
        0x0000_0400_0004_7a02,
        0x000f_c800_0000_0f00, // MOV R4, c[0][0x10] (texel coordinate)
        0x0000_0500_0002_7a02,
        0x000f_c800_0000_0f00, // MOV R2, c[0][0x14] (texel value)
        0x3000_2002_0400_7b9b,
        0x000f_e200_0010_a100, // SUST.P c[0][0x80], R4, R2, .R (DimBuffer)
    ];
    words.extend(ampere::EXIT);
    let mut fields = [0u8; 0xd8];
    let code_bytes = (words.len() * size_of::<u64>()) as u32;
    fields[0x38..0x3c].copy_from_slice(&code_bytes.to_le_bytes());
    for at in [0x58, 0x5c, 0x60] {
        fields[at] = 1;
    }
    fields[0xa8] = 1;
    fields[0xa9] = 2; // push words at c[0][0x10]..0x18
    fields[0xb1] = 6; // 6 uniform entries place image 0 at c[0][0x80]
    fields[0xb6] = 1;
    fields[0xba] = 136;
    bind_ampere_program(&mut script, &objects, &[(5, words, fields)]);
    let (pool, texels) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x8000);
    let make_buffer = |script: &mut Script, offset| {
        let builder = Address(script.object());
        let tex = script.object();
        script
            .call("nvnTextureBuilderSetDefaults", &[builder])
            .call(
                "nvnTextureBuilderSetDevice",
                &[builder, Address(objects.device)],
            )
            .call("nvnTextureBuilderSetFlags", &[builder, Value(IMAGE_FLAG)])
            .call(
                "nvnTextureBuilderSetTarget",
                &[builder, Value(TARGET_BUFFER)],
            )
            .call("nvnTextureBuilderSetSize1D", &[builder, Value(4)])
            .call("nvnTextureBuilderSetFormat", &[builder, Value(R32_UINT)])
            .call(
                "nvnTextureBuilderSetStorage",
                &[builder, Address(pool), Value(offset)],
            )
            .call("nvnTextureInitialize", &[Address(tex), builder]);
        tex
    };
    let first = make_buffer(&mut script, 0);
    let second = make_buffer(&mut script, 0x1000);
    let descriptors = Address(script.object());
    let buffer = Address(objects.command_buffer);
    let push = script.object();
    script.data(
        push,
        &[1u32, FIRST_WORD, 2, SECOND_WORD]
            .map(u32::to_le_bytes)
            .concat(),
    );
    script
        .call(
            "nvnTexturePoolInitialize",
            &[
                descriptors,
                Address(pool),
                Value(0x4000),
                Value(IMAGE_ID + 1),
            ],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID), Address(first), Value(0)],
        )
        .call("nvnCommandBufferSetTexturePool", &[buffer, descriptors])
        .call(
            "nvnCommandBufferBindImage",
            &[buffer, Value(5), Value(0), Value(IMAGE_ID)],
        )
        .call(
            "nvnCommandBufferPushComputeConstants",
            &[buffer, Value(0), Value(0), Value(8), Address(push)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(1), Value(1), Value(1)],
        );
    script.submit_and_wait(&objects);
    script
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID), Address(second), Value(0)],
        )
        .call(
            "nvnCommandBufferPushComputeConstants",
            &[buffer, Value(0), Value(0), Value(8), Address(push + 8)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(1), Value(1), Value(1)],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(texels + 4, observed)
        .observe(texels + 0x1008, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.u64(observed) as u32, FIRST_WORD);
    assert_eq!(finished.u64(observed + 8) as u32, SECOND_WORD);
}

/// Binds a compute program for one workgroup of one thread that stores push word `c[0][0x14]`
/// at texel (0, 0) of the storage image whose pool handle is push word `c[0][0x10]`, the
/// workgroup's Y index added; push word `c[0][0x18]` is zero.
pub(super) fn bind_pool_image_store(script: &mut Script, objects: &Objects) {
    let mut words = vec![
        0x0000_0400_0006_7a02,
        0x000f_c800_0000_0f00, // MOV R6, c[0][0x10] (base pool handle)
        0x0000_0000_0007_7919,
        0x000e_2200_0000_2600, // S2R R7, SR_CTAID.Y (0 at 1x1x1 dispatch)
        0x0000_0001_0606_7824,
        ampere::SCHEDULE | 0x078e_0007, // IMAD.U32 R6, R6, 1, R7
        0x0000_0500_0002_7a02,
        0x000f_c800_0000_0f00, // MOV R2, c[0][0x14] (texel value)
        0x0000_0600_0004_7a02,
        0x000f_c800_0000_0f00, // MOV R4, c[0][0x18] (x = 0)
        0x0000_0600_0005_7a02,
        0x000f_c800_0000_0f00, // MOV R5, c[0][0x18] (y = 0)
        0x7000_0002_0400_799c,
        0x000f_e200_0010_a106, // SUST.P R6, (R4,R5), R2, .R
    ];
    words.extend(ampere::EXIT);
    let mut fields = [0u8; 0xd8];
    let code_bytes = (words.len() * size_of::<u64>()) as u32;
    fields[0x38..0x3c].copy_from_slice(&code_bytes.to_le_bytes());
    for at in [0x58, 0x5c, 0x60] {
        fields[at] = 1;
    }
    fields[0xa8] = 1;
    fields[0xa9] = 3; // push words at c[0][0x10..0x1c]
    fields[0xba] = 32;
    bind_ampere_program(script, objects, &[(5, words, fields)]);
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn pool_storage_image_array_writes_in_compute() {
    const TARGET_BUFFER: u64 = 10;
    const IMAGE_FLAG: u64 = 4;
    const R32_UINT: u64 = 0x0b;
    const IMAGE_ID: u64 = 256;
    const FIRST_WORD: u32 = 0x1357_2468;
    const SECOND_WORD: u32 = 0x2468_ace0;
    let mut script = Script::api_231();
    let objects = script.device();
    bind_pool_image_store(&mut script, &objects);
    let (pool, texels) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x8000);
    let first = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0),
        (TARGET_2D, R32_UINT, [1; 3]),
        (IMAGE_FLAG, 0),
    );
    let second = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x1000),
        (TARGET_2D, R32_UINT, [1; 3]),
        (IMAGE_FLAG, 0),
    );
    let buffer_tex = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x2000),
        (TARGET_BUFFER, R32_UINT, [4, 1, 1]),
        (0, 0),
    );
    let descriptors = Address(script.object());
    let buffer = Address(objects.command_buffer);
    let push = script.object();
    script.data(
        push,
        &[
            IMAGE_ID as u32,
            FIRST_WORD,
            0,
            (IMAGE_ID + 1) as u32,
            SECOND_WORD,
            0,
        ]
        .map(u32::to_le_bytes)
        .concat(),
    );
    script
        .call(
            "nvnTexturePoolInitialize",
            &[
                descriptors,
                Address(pool),
                Value(0x4000),
                Value(IMAGE_ID + 3),
            ],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID), Address(first), Value(0)],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID + 1), Address(second), Value(0)],
        )
        .call(
            "nvnTexturePoolRegisterTexture",
            &[
                descriptors,
                Value(IMAGE_ID + 2),
                Address(buffer_tex),
                Value(0),
            ],
        )
        .call("nvnCommandBufferSetTexturePool", &[buffer, descriptors])
        .call(
            "nvnCommandBufferPushComputeConstants",
            &[buffer, Value(0), Value(0), Value(12), Address(push)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(1), Value(1), Value(1)],
        );
    script.submit_and_wait(&objects);
    script
        .call(
            "nvnCommandBufferPushComputeConstants",
            &[buffer, Value(0), Value(0), Value(12), Address(push + 12)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(1), Value(1), Value(1)],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(texels, observed)
        .observe(texels + 0x1000, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.u64(observed) as u32, FIRST_WORD);
    assert_eq!(finished.u64(observed + 8) as u32, SECOND_WORD);
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn constant_buffer_storage_image_array_writes_in_compute() {
    const IMAGE_FLAG: u64 = 4;
    const R32_UINT: u64 = 0x0b;
    const IMAGE_ID: u64 = 256;
    const BASE_WORD: u32 = 0x3344_5566;
    let mut script = Script::api_231();
    let objects = script.device();
    let mut words = vec![
        0x0000_0000_0007_7919,
        0x000e_2200_0000_2500, // S2R R7, SR_CTAID.X (0 or 1)
        0x0000_0003_0707_7819,
        ampere::SCHEDULE | 0x06ff, // SHF.L.U32 R7, R7, 3, RZ (u64 byte offset)
        0x00c0_0000_0706_7b82,
        ampere::SCHEDULE | 0x0800, // LDC.U32 R6, c[3][R7]
        0x0000_0000_0008_7919,
        0x000e_2200_0000_2500, // S2R R8, SR_CTAID.X
        0x0000_0400_0002_7a02,
        0x000f_c800_0000_0f00, // MOV R2, c[0][0x10] (base value)
        0x0000_0001_0202_7824,
        ampere::SCHEDULE | 0x078e_0008, // IMAD.U32 R2, R2, 1, R8 (BASE_WORD + ctaid.x)
        0x0000_0500_0004_7a02,
        0x000f_c800_0000_0f00, // MOV R4, c[0][0x14] (x = 0)
        0x0000_0500_0005_7a02,
        0x000f_c800_0000_0f00, // MOV R5, c[0][0x14] (y = 0)
        0x7000_0002_0400_799c,
        0x000f_e200_0010_a106, // SUST.P R6, (R4,R5), R2, .R
    ];
    words.extend(ampere::EXIT);
    let mut fields = [0u8; 0xd8];
    let code_bytes = (words.len() * size_of::<u64>()) as u32;
    fields[0x38..0x3c].copy_from_slice(&code_bytes.to_le_bytes());
    for at in [0x58, 0x5c, 0x60] {
        fields[at] = 1;
    }
    fields[0xa8] = 1;
    fields[0xa9] = 2; // push words at c[0][0x10..0x18]
    fields[0xb1] = 1; // 1 uniform binding
    fields[0xba] = 48; // header(16) + push(16) + 1 uniform descriptor(16)
    bind_ampere_program(&mut script, &objects, &[(5, words, fields)]);
    let (pool, texels) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x8000);
    let first = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0),
        (TARGET_2D, R32_UINT, [1; 3]),
        (IMAGE_FLAG, 0),
    );
    let second = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x1000),
        (TARGET_2D, R32_UINT, [1; 3]),
        (IMAGE_FLAG, 0),
    );
    let (_, handles) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(
        handles,
        &[IMAGE_ID, IMAGE_ID + 1].map(u64::to_le_bytes).concat(),
    );
    let descriptors = Address(script.object());
    let buffer = Address(objects.command_buffer);
    let push = script.object();
    script.data(push, &[BASE_WORD, 0].map(u32::to_le_bytes).concat());
    script
        .call(
            "nvnTexturePoolInitialize",
            &[
                descriptors,
                Address(pool),
                Value(0x4000),
                Value(IMAGE_ID + 2),
            ],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID), Address(first), Value(0)],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID + 1), Address(second), Value(0)],
        )
        .call("nvnCommandBufferSetTexturePool", &[buffer, descriptors])
        .call(
            "nvnCommandBufferBindUniformBuffer",
            &[buffer, Value(5), Value(0), Address(handles), Value(16)],
        )
        .call(
            "nvnCommandBufferPushComputeConstants",
            &[buffer, Value(0), Value(0), Value(8), Address(push)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(2), Value(1), Value(1)],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(texels, observed)
        .observe(texels + 0x1000, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.u64(observed) as u32, BASE_WORD);
    assert_eq!(finished.u64(observed + 8) as u32, BASE_WORD + 1);
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn pool_texel_buffer_array_writes_in_compute() {
    const TARGET_BUFFER: u64 = 10;
    const IMAGE_FLAG: u64 = 4;
    const R32_UINT: u64 = 0x0b;
    const IMAGE_ID: u64 = 256;
    const FIRST_WORD: u32 = 0x1357_9bdf;
    const SECOND_WORD: u32 = 0x2468_ace1;
    let mut script = Script::api_231();
    let objects = script.device();
    let mut words = vec![
        0x0000_0400_0006_7a02,
        0x000f_c800_0000_0f00, // MOV R6, c[0][0x10] (base pool handle)
        0x0000_0000_0007_7919,
        0x000e_2200_0000_2600, // S2R R7, SR_CTAID.Y (0 at 1x1x1 dispatch)
        0x0000_0001_0606_7824,
        ampere::SCHEDULE | 0x078e_0007, // IMAD.U32 R6, R6, 1, R7
        0x0000_0500_0004_7a02,
        0x000f_c800_0000_0f00, // MOV R4, c[0][0x14] (texel coordinate)
        0x0000_0600_0002_7a02,
        0x000f_c800_0000_0f00, // MOV R2, c[0][0x18] (texel value)
        0x3000_0002_0400_799c,
        0x000f_e200_0010_a106, // SUST.P R6, R4, R2, .R (DimBuffer)
    ];
    words.extend(ampere::EXIT);
    let mut fields = [0u8; 0xd8];
    let code_bytes = (words.len() * size_of::<u64>()) as u32;
    fields[0x38..0x3c].copy_from_slice(&code_bytes.to_le_bytes());
    for at in [0x58, 0x5c, 0x60] {
        fields[at] = 1;
    }
    fields[0xa8] = 1;
    fields[0xa9] = 3; // push words at c[0][0x10..0x1c]
    fields[0xba] = 32;
    bind_ampere_program(&mut script, &objects, &[(5, words, fields)]);
    let (pool, texels) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x8000);
    let first = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0),
        (TARGET_BUFFER, R32_UINT, [4, 1, 1]),
        (IMAGE_FLAG, 0),
    );
    let second = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x1000),
        (TARGET_BUFFER, R32_UINT, [4, 1, 1]),
        (IMAGE_FLAG, 0),
    );
    let image_2d = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x2000),
        (TARGET_2D, R32_UINT, [1; 3]),
        (IMAGE_FLAG, 0),
    );
    let descriptors = Address(script.object());
    let buffer = Address(objects.command_buffer);
    let push = script.object();
    script.data(
        push,
        &[
            IMAGE_ID as u32,
            1,
            FIRST_WORD,
            (IMAGE_ID + 1) as u32,
            2,
            SECOND_WORD,
        ]
        .map(u32::to_le_bytes)
        .concat(),
    );
    script
        .call(
            "nvnTexturePoolInitialize",
            &[
                descriptors,
                Address(pool),
                Value(0x4000),
                Value(IMAGE_ID + 3),
            ],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID), Address(first), Value(0)],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID + 1), Address(second), Value(0)],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[
                descriptors,
                Value(IMAGE_ID + 2),
                Address(image_2d),
                Value(0),
            ],
        )
        .call("nvnCommandBufferSetTexturePool", &[buffer, descriptors])
        .call(
            "nvnCommandBufferPushComputeConstants",
            &[buffer, Value(0), Value(0), Value(12), Address(push)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(1), Value(1), Value(1)],
        );
    script.submit_and_wait(&objects);
    script
        .call(
            "nvnCommandBufferPushComputeConstants",
            &[buffer, Value(0), Value(0), Value(12), Address(push + 12)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(1), Value(1), Value(1)],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(texels + 4, observed)
        .observe(texels + 0x1008, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.u64(observed) as u32, FIRST_WORD);
    assert_eq!(finished.u64(observed + 8) as u32, SECOND_WORD);
}

/// Enough single-invocation groups store two words at the start of a 4 KiB storage range that
/// the dispatch writes through a device-local stand-in. A copy after the dispatch and the pool
/// both see the stored words, and the bytes the dispatch did not store keep their values. The
/// same dispatch again, after a clear of the stored words, stores them through the same block.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn a_dispatch_through_a_stand_in_keeps_its_pool_range_exact() {
    const RANGE: u64 = 0x1000;
    const GROUPS: u64 = 32768;
    let [first, second, kept] = [0x1234_5678_u32, 0x9abc_def0, 0x5a5a_5a5a];
    let mut script = Script::api_231();
    let objects = script.device();
    let mut words = vec![
        0x0000_1c00_0000_7a02,
        0x000f_c800_0000_0f00, // MOV R0, c[0][0x70]
        0x0000_1d00_0001_7a02,
        0x000f_c800_0000_0f00, // MOV R1, c[0][0x74]
    ];
    words.extend(ampere::mov(2, first));
    words.extend(ampere::mov(3, second));
    words.extend([
        0x0000_0002_0000_7986,
        0x000f_c800_0c10_093f, // STG.E [R0.64], R2
        0x0000_0403_0000_7986,
        0x000f_c800_0c10_093f, // STG.E [R0.64+0x4], R3
    ]);
    words.extend(ampere::EXIT);
    let mut fields = [0u8; 0xd8];
    dispatch_control_fields(&mut fields);
    bind_ampere_program(&mut script, &objects, &[(5, words, fields)]);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 2 * RANGE);
    let buffer = Address(objects.command_buffer);
    script
        .data(output, &kept.to_le_bytes().repeat(RANGE as usize / 4))
        .call(
            "nvnCommandBufferBindStorageBuffer",
            &[buffer, Value(5), Value(0), Address(output), Value(RANGE)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(GROUPS), Value(1), Value(1)],
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Address(output),
                Address(output + RANGE),
                Value(RANGE),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferClearBuffer",
            &[buffer, Address(output), Value(8), Value(0)],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(GROUPS), Value(1), Value(1)],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    for (i, from) in [0, 8, RANGE - 8].into_iter().enumerate() {
        script.observe(output + from, observed + i as u64 * 8);
        script.observe(output + RANGE + from, observed + 24 + i as u64 * 8);
    }
    let finished = run(&script);
    let expected = [first, second, kept, kept, kept, kept]
        .map(u32::to_le_bytes)
        .concat();
    assert_eq!(finished.bytes(observed, 24), expected, "the pool");
    assert_eq!(finished.bytes(observed + 24, 24), expected, "the copy");
}

/// Two neighboring guest rate tiles shade an X gradient at different frequencies. A full-rate
/// host shades each pixel independently. A rate attachment broadcasts one result to four pixels.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_rate_image_selects_the_fragment_size_of_each_tile() {
    rate_image_pixels(Script::default(), 0, 1, |script, objects| {
        // ALD FragCoord.x; MOV32I R1, 1/32; FMUL R0, R0, R1.
        program_with_vertex(
            script,
            objects,
            &[0xefd9_8000_0807_ff00, 0xeff1_8000_0707_ff00, EXIT],
            &[
                0xefd8_0000_0707_ff00,
                MOV_ZERO | 1 | (u64::from((1.0 / 32.0f32).to_bits()) << 20),
                0x5c68_0000_0017_0000,
                MOV_ZERO | 1,
                MOV_ZERO | 2,
                MOV_ONE | 3,
                EXIT,
            ],
        );
    });
}

/// A vertex shader selects palette four while palette zero shades every pixel independently.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn a_vertex_shader_selects_the_rate_image_palette() {
    rate_image_pixels(Script::api_231(), 4, 0, |script, objects| {
        bind_palette_gradient(script, objects, 4);
    });
}

/// Draws of one target alternate between an indexed palette and a uniform coarse palette, and
/// each shades at its own rates.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn alternating_indexed_and_uniform_palettes_keep_their_rates() {
    const WIDTH: u64 = 32;
    const DRAW_ROWS: u64 = 2;
    // Palette 4 shades the left tile per pixel and the right tile per 2x2 quad; palette 5 shades
    // both per quad.
    const DRAWS: [(u32, bool); 3] = [(4, false), (5, true), (4, false)];
    let mut script = Script::api_231();
    let objects = script.device();
    let cmd = Address(objects.command_buffer);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let target = texture(&mut script, &objects, pool, 0, WIDTH, 3 * DRAW_ROWS);
    let targets = script.object();
    script.pointer(targets, target);
    let rate = rate_indices(&mut script, &objects);
    bind_rate_image(
        &mut script,
        &objects,
        rate,
        0,
        &[(4, &[5, 8]), (5, &[8; 16])],
    );
    script
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                cmd,
                Value(1),
                Address(targets),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[cmd, Value(0), Value(0), Value(WIDTH), Value(3 * DRAW_ROWS)],
        );
    positions(
        &mut script,
        &objects,
        &[[-1., -1., 0., 1.], [3., -1., 0., 1.], [-1., 3., 0., 1.]],
    );
    let observed = script.object();
    for (draw, (palette, _)) in DRAWS.into_iter().enumerate() {
        let row = draw as u64 * DRAW_ROWS;
        bind_palette_gradient(&mut script, &objects, palette);
        script
            .call(
                "nvnCommandBufferSetScissor",
                &[cmd, Value(0), Value(row), Value(WIDTH), Value(DRAW_ROWS)],
            )
            .call(
                "nvnCommandBufferDrawArrays",
                &[cmd, Value(4), Value(0), Value(3)],
            );
    }
    script.submit_and_wait(&objects);
    for draw in 0..DRAWS.len() as u64 {
        let row = storage + draw * DRAW_ROWS * WIDTH * 4;
        script
            .observe(row + 4 * 4, observed + draw * 16)
            .observe(row + 20 * 4, observed + draw * 16 + 8);
    }
    let mut coarse = false;
    let result = run_on_host(|renderer| {
        coarse = renderer.device().capabilities().shading_rate_tile.is_some();
        &script
    })
    .unwrap();
    for (draw, (_, left_coarse)) in DRAWS.into_iter().enumerate() {
        let pixels = result.bytes(observed + draw as u64 * 16, 16);
        assert_eq!(
            pixels[0] == pixels[4],
            left_coarse && coarse,
            "draw {draw} left"
        );
        assert_eq!(pixels[8] == pixels[12], coarse, "draw {draw} right");
    }
}

/// Binds a program whose vertex shader selects `palette` and whose fragment shader shades an X
/// gradient.
fn bind_palette_gradient(script: &mut Script, objects: &Objects, palette: u32) {
    // Pass through the position and store the palette index to a[0x5c].
    let mut vertex = vec![0; 16];
    vertex[0] = 0x481;
    vertex.extend(
        [
            [0x0000_80ff_ff00_7321, ampere::SCHEDULE | 0xc00],
            [0x0000_7000_ff00_7322, ampere::SCHEDULE | 0xcff],
            ampere::mov(10, palette),
            [0x0000_5c0a_ff00_7322, ampere::SCHEDULE | 0xff],
            ampere::EXIT,
        ]
        .into_iter()
        .flatten(),
    );
    // ALD FragCoord.x and multiply by 1/32 for the red output.
    let mut fragment = vec![0; 16];
    fragment[0] = 0x1482;
    fragment[9] = FRAGMENT_COLOR_OUTPUTS;
    fragment.extend(
        [
            [0x0000_70ff_ff00_7321, ampere::SCHEDULE],
            [0x3d00_0000_0000_7820, ampere::SCHEDULE | 0x0040_0000],
            ampere::mov(1, 0),
            ampere::mov(2, 0),
            ampere::mov(3, 1.0f32.to_bits()),
            ampere::EXIT,
        ]
        .into_iter()
        .flatten(),
    );
    bind_ampere_program(
        script,
        objects,
        &[(0, vertex, [0; 0xd8]), (1, fragment, [0; 0xd8])],
    );
}

/// A 2 by 1 rate image whose texels select palette entries 0 and 1.
fn rate_indices(script: &mut Script, objects: &Objects) -> u64 {
    const R8_UINT: u64 = 3;
    let (pool, indices) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let rate = texture_at(
        script,
        objects,
        pool,
        (TARGET_2D, R8_UINT, [2, 1, 1]),
        (0, 0),
    );
    script.data(indices, &[0, 1]);
    rate
}

/// Binds `rate` as the rate image with palettes selected by `mode`, each `(table, rates)` setting
/// the first rates of its table.
fn bind_rate_image(
    script: &mut Script,
    objects: &Objects,
    rate: u64,
    mode: u64,
    palettes: &[(u64, &[u32])],
) {
    let cmd = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferBindShadingRateImage",
            &[cmd, Value(0), Value(0)],
        )
        .call(
            "nvnCommandBufferSetShadingRatePaletteMode",
            &[cmd, Value(mode)],
        );
    for &(table, rates) in palettes {
        let palette = script.object();
        let bytes: Vec<u8> = rates.iter().flat_map(|rate| rate.to_le_bytes()).collect();
        script.data(palette, &bytes).call(
            "nvnCommandBufferShadingRateImagePalette",
            &[
                cmd,
                Value(table),
                Value(rates.len() as u64),
                Address(palette),
            ],
        );
    }
    script.call(
        "nvnCommandBufferBindShadingRateImage",
        &[cmd, Address(rate), Value(0)],
    );
}

fn rate_image_pixels(
    mut script: Script,
    table: u64,
    mode: u64,
    bind_gradient: fn(&mut Script, &Objects),
) {
    const WIDTH: u64 = 32;
    let objects = script.device();
    let cmd = Address(objects.command_buffer);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let target = texture(&mut script, &objects, pool, 0, WIDTH, 2);
    let rate = rate_indices(&mut script, &objects);
    let targets = script.object();
    let used = script.object();
    script.pointer(targets, target).call_with(
        "nvnCommandBufferGetCommandMemoryUsed",
        &[cmd],
        &[],
        Some(used),
    );
    bind_rate_image(&mut script, &objects, rate, mode, &[(table, &[5, 8])]);
    script.call_with(
        "nvnCommandBufferGetCommandMemoryUsed",
        &[cmd],
        &[],
        Some(used + 8),
    );
    script.submit_and_wait(&objects);
    script
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                cmd,
                Value(1),
                Address(targets),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[cmd, Value(0), Value(0), Value(WIDTH), Value(2)],
        )
        .call(
            "nvnCommandBufferSetScissor",
            &[cmd, Value(0), Value(0), Value(WIDTH), Value(2)],
        );
    positions(
        &mut script,
        &objects,
        &[[-1., -1., 0., 1.], [3., -1., 0., 1.], [-1., 3., 0., 1.]],
    );
    bind_gradient(&mut script, &objects);
    script.call(
        "nvnCommandBufferDrawArrays",
        &[cmd, Value(4), Value(0), Value(3)],
    );
    script.submit_and_wait(&objects);
    // Reuse the draw recording on a queue that has never received a shading-rate command.
    let first = script.object();
    let builder = Address(script.object());
    let second = Objects {
        queue: script.object(),
        ..objects
    };
    script
        .copy_object(storage, first)
        .call("nvnQueueBuilderSetDefaults", &[builder])
        .call(
            "nvnQueueBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call("nvnQueueInitialize", &[Address(second.queue), builder])
        .call(
            "nvnQueueSubmitCommands",
            &[Address(second.queue), Value(1), Address(objects.handles)],
        );
    script.fence_and_wait(&second);
    let observed = script.object();
    script
        .observe(first + 4 * 4, observed)
        .observe(first + 20 * 4, observed + 8)
        .observe(storage + 20 * 4, observed + 16);
    let mut coarse = false;
    let result = run_on_host(|renderer| {
        coarse = renderer.device().capabilities().shading_rate_tile.is_some();
        &script
    })
    .unwrap();
    assert_eq!(result.u64(used + 8) - result.u64(used), 28 + 4 + 16 + 40);
    let pixels = result.bytes(observed, 24);
    assert_eq!([pixels[3], pixels[7], pixels[11], pixels[15]], [255; 4]);
    assert!(pixels[0] < pixels[4]);
    assert!(pixels[4] < pixels[8]);
    assert_eq!(pixels[8] == pixels[12], coarse);
    assert_eq!([pixels[19], pixels[23]], [255; 2]);
    assert!(pixels[16] < pixels[20]);
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn two_draws_keep_their_vertex_and_fragment_root_table_contents() {
    let (mut script, objects, target) = scene_targets(Script::api_231(), None);
    let stages =
        [(0, 0x481, 25u64, 0), (1, 0x1482, 26, 16)].map(|(stage, header, bank, offset)| {
            let mut words = vec![0u64; 16];
            words[0] = header;
            if stage == 1 {
                words[9] = FRAGMENT_COLOR_OUTPUTS;
            }
            // MOV R0..R3 from the table. The vertex exports position and the fragment exports color.
            for r in 0..4 {
                words.extend([
                    (bank << 54) | ((offset + 4 * r) << 38) | (r << 16) | 0x7a02,
                    ampere::SCHEDULE | 0xf00,
                ]);
            }
            if stage == 0 {
                words.extend([0x0000_7000_ff00_7322, ampere::SCHEDULE | 0xcff]);
            }
            words.extend(ampere::EXIT);
            (stage, words, [0; 0xd8])
        });
    bind_ampere_program(&mut script, &objects, &stages);
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferSetViewport",
        &[buffer, Value(0), Value(0), Value(4), Value(1)],
    );
    for (x, color) in [(-0.75f32, [1f32, 0., 0., 1.]), (0.25, [0., 1., 0., 1.])] {
        for (table, offset, data) in [(1, 0, [x, 0., 0., 1.]), (2, 16, color)] {
            let bytes = script.object();
            script
                .data(bytes, &data.map(f32::to_le_bytes).concat())
                .call(
                    "nvnCommandBufferPushGraphicsConstants",
                    &[
                        buffer,
                        Value(table),
                        Value(offset),
                        Value(16),
                        Address(bytes),
                    ],
                );
        }
        script.call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        );
    }
    assert_eq!(
        pixels(&mut script, &objects, target),
        [RED, BLUE, GREEN, BLUE].concat()
    );
}

pub(super) fn bind_mesh_triangle(script: &mut Script, objects: &Objects) {
    bind_mesh_triangle_with_task(script, objects, &[ampere::EXIT]);
}

fn bind_mesh_triangle_with_task(script: &mut Script, objects: &Objects, task: &[[u64; 2]]) {
    bind_mesh_triangle_stages(script, objects, task, &[]);
}

/// Binds the mesh triangle whose fragment stage runs `fragment_prefix` before writing red.
pub(super) fn bind_mesh_triangle_after(
    script: &mut Script,
    objects: &Objects,
    fragment_prefix: &[[u64; 2]],
) {
    bind_mesh_triangle_stages(script, objects, &[ampere::EXIT], fragment_prefix);
}

fn bind_mesh_triangle_stages(
    script: &mut Script,
    objects: &Objects,
    task: &[[u64; 2]],
    fragment_prefix: &[[u64; 2]],
) {
    let mut mesh = ampere::triangle();
    // R3 holds 1.0. The first per-primitive output follows the four position lines.
    mesh.insert(
        mesh.len() - 1,
        ampere::write(0x200, 3, ampere::WORD | ampere::ATTRIBUTES),
    );
    let mut red = ampere::red();
    red[0] = [0x0000_00ff_0000_7326, ampere::SCHEDULE | 0x000e_0000 | 0x20];
    let fragment = [fragment_prefix, &red].concat();
    bind_mesh_program(script, objects, [task, &mesh, &fragment], 1);
}

fn bind_mesh_program(
    script: &mut Script,
    objects: &Objects,
    [task, mesh, fragment]: [&[[u64; 2]]; 3],
    primitive_components: u64,
) {
    let mut stages = Vec::new();
    for (stage, header, code) in [
        (6, ampere::TASK_HEADER, task),
        (7, ampere::MESH_HEADER, mesh),
        (1, 0x1482, fragment),
    ] {
        let mut words = vec![0; 16];
        let mut control = [0; 0xd8];
        words[0] = header;
        words.extend(code.iter().flatten().copied());
        match stage {
            6 => control[0x58] = 1,
            7 => {
                words[6] = ampere::POSITION_OUTPUTS;
                control[0x58] = 1;
                control[0x60] = 3;
                control[0x62] = 1;
                // The package stores its secondary SPH after the aligned executable.
                let code_size = (words.len() * 8) as u32;
                let offset = code_size.next_multiple_of(256);
                control[0x38..0x3c].copy_from_slice(&code_size.to_le_bytes());
                control[0x64..0x68].copy_from_slice(&offset.to_le_bytes());
                control[0x68] = 128;
                let first = offset as usize / 8;
                words.resize(first + 16, 0);
                words[first + 6] = primitive_components << 48;
            }
            _ => {
                // Each exported generic component is flat.
                for component in 0..4 {
                    words[3] |= ((primitive_components >> component) & 1) << (2 * component);
                }
                words[9] = FRAGMENT_COLOR_OUTPUTS;
            }
        }
        stages.push((stage, words, control));
    }
    bind_ampere_program(script, objects, &stages);
}

/// An empty task shader launches zero groups. Switching the same bound program to mesh-only
/// runs the mesh stage over the right half of the target.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn mesh_only_draw_fills_pixels_an_empty_task_draw_skips() {
    let (mut script, objects, target) = scene_targets(Script::api_231(), None);
    bind_mesh_triangle(&mut script, &objects);
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferSetViewport",
        &[buffer, Value(0), Value(0), Value(WIDTH), Value(1)],
    );
    for (mode, left) in [(1, 0), (2, 2)] {
        script
            .call(
                "nvnCommandBufferSetGeometryProcessingMode",
                &[buffer, Value(mode)],
            )
            .call(
                "nvnCommandBufferSetScissor",
                &[buffer, Value(left), Value(0), Value(2), Value(1)],
            )
            .call(
                "nvnCommandBufferDrawMeshTasks",
                &[buffer, Value(0), Value(1)],
            );
    }
    assert_eq!(
        pixels(&mut script, &objects, target),
        [BLUE, BLUE, RED, RED].concat()
    );
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn indirect_mesh_draw_reads_each_gpu_written_count() {
    let (mut script, objects, target) =
        scene_targets(Script::with_release(Release::Api231_40), None);
    bind_mesh_triangle(&mut script, &objects);
    let (_, record) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetGeometryProcessingMode",
            &[buffer, Value(2)],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(WIDTH), Value(1)],
        );
    for (left, count) in [(0, 1), (2, 0)] {
        script
            .call(
                "nvnCommandBufferSetScissor",
                &[buffer, Value(left), Value(0), Value(2), Value(1)],
            )
            .call(
                "nvnCommandBufferClearBuffer",
                &[buffer, Address(record), Value(4), Value(count)],
            )
            .call(
                "nvnCommandBufferDrawMeshTasksIndirect",
                &[buffer, Address(record)],
            );
    }
    assert_eq!(
        pixels(&mut script, &objects, target),
        [RED, RED, BLUE, BLUE].concat()
    );
}

/// Counts that no GPU work writes are read inside the open pass, each from its own record.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn indirect_mesh_draw_reads_each_cpu_written_count() {
    let (mut script, objects, target) =
        scene_targets(Script::with_release(Release::Api231_40), None);
    bind_mesh_triangle(&mut script, &objects);
    let (_, records) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(records, &[1, 0, 0, 0, 0, 0, 0, 0]);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetGeometryProcessingMode",
            &[buffer, Value(2)],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(WIDTH), Value(1)],
        );
    for (left, record) in [(0, records), (2, records + 4)] {
        script
            .call(
                "nvnCommandBufferSetScissor",
                &[buffer, Value(left), Value(0), Value(2), Value(1)],
            )
            .call(
                "nvnCommandBufferDrawMeshTasksIndirect",
                &[buffer, Address(record)],
            );
    }
    assert_eq!(
        pixels(&mut script, &objects, target),
        [RED, RED, BLUE, BLUE].concat()
    );
}

/// A task stage that writes a constant count launches that many mesh groups.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn task_draw_launches_the_written_mesh_group_count() {
    let (mut script, objects, target) = scene_targets(Script::api_231(), None);
    let task = [
        ampere::mov(0, 1),
        ampere::write(4, 0, ampere::WORD | ampere::ATTRIBUTES),
        ampere::EXIT,
    ];
    bind_mesh_triangle_with_task(&mut script, &objects, &task);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(WIDTH), Value(1)],
        )
        .call(
            "nvnCommandBufferSetGeometryProcessingMode",
            &[buffer, Value(1)],
        )
        .call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(0), Value(0), Value(2), Value(1)],
        )
        .call(
            "nvnCommandBufferDrawMeshTasks",
            &[buffer, Value(0), Value(1)],
        );
    assert_eq!(
        pixels(&mut script, &objects, target),
        [RED, RED, BLUE, BLUE].concat()
    );
}

/// A condition on two counter reports of an earlier task draw in the same submission gates a
/// later task draw, in both comparison senses. A driver that runs task shaders on its own
/// command stream reads the condition from that stream as well.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn conditions_on_reports_in_flight_gate_task_draws() {
    const NOT_EQUAL: u64 = 1;
    const EQUAL: u64 = 0;
    for (mode, gated) in [(NOT_EQUAL, RED), (EQUAL, BLUE)] {
        let (mut script, objects, target) = scene_targets(Script::api_231(), None);
        let task = [
            ampere::mov(0, 1),
            ampere::write(4, 0, ampere::WORD | ampere::ATTRIBUTES),
            ampere::EXIT,
        ];
        bind_mesh_triangle_with_task(&mut script, &objects, &task);
        let (_, reports) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
        let buffer = Address(objects.command_buffer);
        script
            .call(
                "nvnCommandBufferSetViewport",
                &[buffer, Value(0), Value(0), Value(WIDTH), Value(1)],
            )
            .call(
                "nvnCommandBufferSetGeometryProcessingMode",
                &[buffer, Value(1)],
            )
            .call(
                "nvnCommandBufferSetScissor",
                &[buffer, Value(0), Value(0), Value(2), Value(1)],
            )
            .call("nvnCommandBufferResetCounter", &[buffer, Value(1)])
            .call(
                "nvnCommandBufferReportCounter",
                &[buffer, Value(1), Address(reports)],
            )
            .call(
                "nvnCommandBufferDrawMeshTasks",
                &[buffer, Value(0), Value(1)],
            )
            .call(
                "nvnCommandBufferReportCounter",
                &[buffer, Value(1), Address(reports + 16)],
            )
            .call(
                "nvnCommandBufferSetScissor",
                &[buffer, Value(2), Value(0), Value(2), Value(1)],
            )
            // The first draw passed samples, so the totals differ.
            .call(
                "nvnCommandBufferSetRenderEnableConditional",
                &[buffer, Value(mode), Address(reports)],
            )
            .call(
                "nvnCommandBufferDrawMeshTasks",
                &[buffer, Value(0), Value(1)],
            )
            .call("nvnCommandBufferSetRenderEnable", &[buffer, Value(1)]);
        assert_eq!(
            pixels(&mut script, &objects, target),
            [RED, RED, gated, gated].concat()
        );
    }
}

const TASK_COUNT_OFFSET: u64 = 0xc10;
const TASK_COUNT_MASK_OFFSET: u64 = 0x3400;
const TASK_PAYLOAD_OFFSET: u64 = 0x10;
const MESH_SLOT3_OFFSET: u64 = 0x20;
const MESH_SLOT4_OFFSET: u64 = 0x28;

fn bind_mesh_uniform_program(script: &mut Script, objects: &Objects) {
    let uniform = |register: u64, slot: u64, offset: u64| {
        // MOV Rdst, c[slot][offset]
        [
            (slot << 54) | (offset << 38) | (register << 16) | 0x7a02,
            ampere::SCHEDULE | 0xf00,
        ]
    };
    let stage_word = |register: u64, offset: u64| {
        // ISBERD.32 Rdst, [RZ + offset], attributes
        [
            (offset << 40) | (0xff << 24) | (register << 16) | 0x7923,
            ampere::SCHEDULE | ampere::WORD | ampere::ATTRIBUTES,
        ]
    };
    let ffma = |destination: u64, left: u64, factor: f32, addend: u64| {
        [
            (u64::from(factor.to_bits()) << 32) | (left << 24) | (destination << 16) | 0x7823,
            ampere::SCHEDULE | addend,
        ]
    };
    let attributes = ampere::WORD | ampere::ATTRIBUTES;
    let task = [
        uniform(0, 3, TASK_COUNT_OFFSET),
        uniform(2, 3, TASK_COUNT_MASK_OFFSET),
        // LOP3.LUT R0, R0, 7, R2, 0x80, !PT computes R0 & 7 & R2.
        [0x0000_0007_0000_7812, ampere::SCHEDULE | 0x078e_8002],
        ampere::write(4, 0, attributes),
        uniform(1, 4, TASK_PAYLOAD_OFFSET),
        ampere::write(0x10, 1, attributes),
        ampere::EXIT,
    ];
    let mut mesh = vec![
        stage_word(0, 0),                         // Mesh workgroup X.
        [0x7245, ampere::SCHEDULE | 0x0020_1000], // I2FP.F32.U32 R0, R0
        stage_word(1, 0x10),                      // Task payload.
        uniform(2, 3, MESH_SLOT3_OFFSET),
        uniform(3, 4, MESH_SLOT4_OFFSET),
        ampere::mov(4, (-1f32).to_bits()),
        ampere::mov(5, 1f32.to_bits()),
        // Two columns per group in a 16-pixel viewport, plus all three inputs.
        ffma(0, 0, 0.25, 4),
        ffma(0, 1, 1.0, 0),
        ffma(0, 2, 1.0, 0),
        ffma(0, 3, 1.0, 0),
        ampere::mov(6, 0.125f32.to_bits()),
        ampere::mov(7, 0.0625f32.to_bits()),
        ffma(6, 0, 1.0, 6),
        ffma(7, 0, 1.0, 7),
    ];
    // A one-column triangle. Position components occupy 32-word lines.
    for (vertex, position) in [[0, 4, 0xff, 5], [6, 4, 0xff, 5], [7, 5, 0xff, 5]]
        .into_iter()
        .enumerate()
    {
        for (component, register) in position.into_iter().enumerate() {
            mesh.push(ampere::write(
                (4 * (32 * component + vertex)) as u64,
                register,
                attributes,
            ));
        }
    }
    mesh.extend([
        ampere::write(0x200, 1, attributes),
        ampere::write(0x280, 2, attributes),
        ampere::write(0x300, 3, attributes),
        ampere::mov(8, 1),
        ampere::write(3, 8, ampere::WORD),
        ampere::write(4, 0xff, 0),
        ampere::write(5, 8, 0),
        ampere::mov(8, 2),
        ampere::write(6, 8, 0),
        ampere::EXIT,
    ]);
    let interpolate = |component: u64| {
        // IPA Rdst, a[0x80 + 4 * component]
        [
            0x0000_00ff_0000_7326 | (component << 16),
            ampere::SCHEDULE | 0x000e_0000 | (0x20 + component),
        ]
    };
    let fragment = [
        interpolate(0),
        interpolate(1),
        interpolate(2),
        ampere::mov(3, 1f32.to_bits()),
        ampere::EXIT,
    ];
    bind_mesh_program(script, objects, [&task, &mesh, &fragment], 0b0111);
}

fn update_mesh_uniform(
    script: &mut Script,
    objects: &Objects,
    (base, size, offset): (u64, u64, u64),
    word: u32,
) {
    let source = script.object();
    script.data(source, &word.to_le_bytes()).call(
        "nvnCommandBufferUpdateUniformBuffer",
        &[
            Address(objects.command_buffer),
            Address(base),
            Value(size),
            Value(offset),
            Value(4),
            Address(source),
        ],
    );
}

/// Each viewport shows its draw's task count and separately bound task and mesh inputs.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn task_and_mesh_uniforms_follow_each_draws_offsets() {
    const VIEWPORT: usize = 16;
    const LARGE: u64 = 0x3500;
    const SMALL: u64 = 0x100;
    const COUNT_MASK: u32 = 7;
    let draws = [
        (1u32, [32u8, 64, 96]),
        (2, [128, 32, 64]),
        (3, [96, 128, 32]),
    ];
    let (mut script, objects, target) =
        scene_targets_with_width(Script::with_release(Release::Api231_40), None, 64);
    bind_mesh_uniform_program(&mut script, &objects);
    let (_, large_pool) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let (_, small_pool) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0xa000);
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferSetGeometryProcessingMode",
        &[buffer, Value(1)],
    );

    let mut cpu_writes = Vec::new();
    for (index, (groups, rgb)) in draws.into_iter().enumerate() {
        let task3 = large_pool + (index as u64 + 1) * 0x4000;
        let task4 = small_pool + 0x1000 + index as u64 * 0x3000;
        let mesh3 = task4 + 0x1000;
        let mesh4 = mesh3 + 0x1000;
        let [red, green, blue] = rgb.map(|value| (f32::from(value) / 255.0).to_bits());
        for (base, size, offset, word) in [
            (task3, LARGE, TASK_COUNT_OFFSET, groups),
            (task3, LARGE, TASK_COUNT_MASK_OFFSET, COUNT_MASK),
            (mesh3, SMALL, MESH_SLOT3_OFFSET, green),
        ] {
            match index {
                1 => update_mesh_uniform(&mut script, &objects, (base, size, offset), word),
                2 => {
                    let source = script.object();
                    script.data(source, &u64::from(word).to_le_bytes());
                    cpu_writes.push((source, base + offset));
                }
                _ => {
                    script.data(base + offset, &word.to_le_bytes());
                }
            }
        }
        // Keep the small update on its own draw so the large binding's commit cannot
        // consume it before its uniform version is made.
        if index == 0 {
            update_mesh_uniform(
                &mut script,
                &objects,
                (task4, SMALL, TASK_PAYLOAD_OFFSET),
                red,
            );
        } else {
            script.data(task4 + TASK_PAYLOAD_OFFSET, &red.to_le_bytes());
        }
        script.data(mesh4 + MESH_SLOT4_OFFSET, &blue.to_le_bytes());
        for (stage, slot, address, size) in [
            (6, 0, task3, LARGE),
            (6, 1, task4, SMALL),
            (7, 0, mesh3, SMALL),
            (7, 1, mesh4, SMALL),
        ] {
            script.call(
                "nvnCommandBufferBindUniformBuffer",
                &[
                    buffer,
                    Value(stage),
                    Value(slot),
                    Address(address),
                    Value(size),
                ],
            );
        }
        script
            .call(
                "nvnCommandBufferSetViewport",
                &[
                    buffer,
                    Value((index * VIEWPORT) as u64),
                    Value(0),
                    Value(VIEWPORT as u64),
                    Value(1),
                ],
            )
            .call(
                "nvnCommandBufferDrawMeshTasks",
                &[buffer, Value(0), Value(1)],
            );
    }
    for (source, destination) in cpu_writes {
        script.copy_words(source, destination, 1);
    }
    script.submit_and_wait(&objects);
    let observed = script.object();
    let bytes_per_viewport = VIEWPORT * BLUE.len();
    let observed_bytes = draws.len() * bytes_per_viewport;
    for offset in (0..observed_bytes as u64).step_by(8) {
        script.observe(target + offset, observed + offset);
    }
    let finished = run(&script);
    let actual = finished.bytes(observed, observed_bytes);
    for (index, (groups, [r, g, b])) in draws.into_iter().enumerate() {
        let mut expected = [BLUE; VIEWPORT];
        let first = [r, g, b]
            .into_iter()
            .map(|value| usize::from(value) / 32)
            .sum::<usize>();
        for group in 0..groups as usize {
            expected[first + 2 * group] = [r, g, b, 255];
        }
        let start = index * bytes_per_viewport;
        assert_eq!(
            &actual[start..start + bytes_per_viewport],
            expected.as_flattened(),
            "viewport {index}",
        );
    }
}

/// API 231 disables a vertex stage named in a null program bind. A subsequent
/// classic draw cannot reuse the vertex program it used before the bind.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn null_program_can_disable_the_ampere_vertex_stage() {
    use std::error::Error;

    let (mut script, objects, _) = scene_targets(Script::api_231(), None);
    let mut vertex = vec![0; 16];
    vertex[0] = 0x481;
    vertex.extend(ampere::EXIT);
    bind_ampere_program(&mut script, &objects, &[(0, vertex, [0; 0xd8])]);
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferDrawArraysInstanced",
        &[buffer, Value(0), Value(0), Value(1), Value(0), Value(1)],
    );
    script.submit_and_wait(&objects);
    script.call(BIND_PROGRAM, &[buffer, Value(0), Value(1)]);
    point(&mut script, &objects, 1);
    script.submit_and_wait(&objects);
    let Some(jinnxd_gpu::ChannelError::HostDriver(failure)) = run_on_host(|_| &script).err() else {
        panic!("the second draw requires a bound vertex stage");
    };
    let fault = failure
        .source()
        .and_then(|error| error.downcast_ref::<jinnxd_gpu::HostDriverUnsupported>())
        .expect("the draw must report the disabled vertex stage");
    assert_eq!(fault.entry, "nvnCommandBufferDrawArrays");
}

/// A nonzero first vertex and GPU-written index records with different first-index
/// alignments each select the quad at their own position.
#[test]
#[ignore = "requires headless Vulkan with drawIndirectCount"]
fn array_and_gpu_counted_quads_draw_their_own_vertices() {
    let (mut script, objects, target) = scene_targets(Script::default(), None);
    let mut vertices = vec![[3.0, 3.0, 0.0, 1.0]];
    for (left, right) in [(-1.0, -0.5), (0.0, 0.5), (0.5, 1.0)] {
        for (x, y, red) in [
            (left, -1.0, 0.0),
            (right, -1.0, 0.0),
            (right, 1.0, 0.0),
            (left, 1.0, 1.0),
        ] {
            vertices.push([x, y, red, 1.0]);
        }
    }
    positions(&mut script, &objects, &vertices);
    // Each quad's final vertex exports red. Both triangles must take that
    // flat value, including when the draw uses a negative vertex offset.
    bind_graphics_program(
        &mut script,
        &objects,
        &[
            (
                VERTEX,
                &[
                    0xefd9_8000_0807_ff00,
                    0xeff1_8000_0707_ff00,
                    0xeff0_0000_0807_ff02,
                    EXIT,
                ],
            ),
            (
                FRAGMENT,
                &[
                    0xe003_ff88_0ff7_ff00,
                    MOV_ZERO | 1,
                    MOV_ZERO | 2,
                    MOV_ONE | 3,
                    EXIT,
                ],
            ),
        ],
        (FRAGMENT_COLOR_OUTPUTS, 1),
        VERTEX_FRAGMENT_MASK,
        CodeUpload::Cpu,
    );
    let (_, data) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let records = data + 0x200;
    let indices = data + 0x300;
    let count = data + 0x400;
    script
        .data(
            data,
            &[4, 1, 1, u32::MAX, 0, 4, 1, 6, 0, 0]
                .map(u32::to_le_bytes)
                .concat(),
        )
        .data(
            data + 0x40,
            &[0, 6, 7, 8, 9, 0, 9, 10, 11, 12]
                .map(u16::to_le_bytes)
                .concat(),
        )
        .data(data + 0x80, &2u32.to_le_bytes());
    super::copy(&mut script, &objects, data, records, 40);
    super::copy(&mut script, &objects, data + 0x40, indices, 20);
    super::copy(&mut script, &objects, data + 0x80, count, 4);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(WIDTH), Value(1)],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(7), Value(1), Value(4)],
        )
        .call(
            "nvnCommandBufferMultiDrawElementsIndirectCount",
            &[
                buffer,
                Value(7),
                Value(1),
                Address(indices),
                Address(records),
                Address(count),
                Value(2),
                Value(0),
            ],
        );
    assert_eq!(
        pixels(&mut script, &objects, target),
        [RED, BLUE, RED, RED].concat()
    );
}
