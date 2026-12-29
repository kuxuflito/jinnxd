// Ampere task and mesh program captures, for translation and native draws.
use jinnxd_shader::{
    BindingPolicy, CompilationInput, CompileOptions, GraphicsState, HostCapabilities, MeshStage,
    MeshState, ResourceCapture, ShaderIsa, StageCapture, TransformFeedback,
};

mod instructions {
    include!("mesh_instructions.rs");
}
pub use instructions::*;
pub const ALONE_MESH_HEADER: u64 = TASK_HEADER;

/// One Ampere stage: `header` starts the program header, `code` follows it.
pub fn stage(
    header: &[u64],
    code: &[[u64; 2]],
    mesh: Option<MeshStage>,
    state: GraphicsState,
) -> StageCapture {
    let mut words = vec![0; 16];
    words[..header.len()].copy_from_slice(header);
    words.extend(code.iter().flatten());
    let resources = ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[],
        TransformFeedback::Disabled,
    )
    .unwrap();
    match mesh {
        Some(mesh) => StageCapture::mesh(ShaderIsa::Ampere, &words, &[], state, mesh, resources),
        None => StageCapture::graphics(ShaderIsa::Ampere, &words, &[], state, resources),
    }
    .unwrap()
}

/// `state` with mesh control: `vertices` vertices, one triangle and
/// `threads` threads in each stage, with one stage buffer line.
pub fn mesh_state(state: GraphicsState, vertices: u32, threads: u32) -> GraphicsState {
    GraphicsState {
        mesh: Some(MeshState {
            shader_a: 4 | (vertices << 4) | (1 << 13),
            shader_b: threads << 20,
            init_shader: threads | (1 << 12) | (1 << 22),
        }),
        ..state
    }
}

/// A fragment stage writing opaque red to color target 0.
pub fn red_fragment(state: GraphicsState) -> StageCapture {
    let mut header = [0; 10];
    header[0] = (5 << 10) | (4 << 5) | 2;
    header[9] = 0xf;
    stage(&header, &red(), None, state)
}

pub fn group(
    stages: Vec<StageCapture>,
    host: HostCapabilities,
    policy: BindingPolicy,
) -> CompilationInput {
    CompilationInput::graphics(
        stages,
        None,
        host,
        policy,
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap()
}

/// A mesh program without a task program, one thread drawing a triangle
/// that covers the viewport, and a red fragment stage.
pub fn red_triangle(
    state: GraphicsState,
    host: HostCapabilities,
    policy: BindingPolicy,
) -> CompilationInput {
    let state = mesh_state(state, 3, 1);
    let mesh = stage(
        &[ALONE_MESH_HEADER, 0, 0, 0, 0, 0, POSITION_OUTPUTS],
        &triangle(),
        Some(MeshStage::Mesh {
            primitive_header: None,
        }),
        state.clone(),
    );
    group(vec![mesh, red_fragment(state)], host, policy)
}
