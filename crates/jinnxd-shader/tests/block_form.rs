use crate::blocks::{BlockWord, BufferForm, PoolHeaps};
use crate::tests::common::{constant_capture, graphics_capture, system_capture};
use crate::{CompilationInput, CompileOptions, HostCapabilities, ShaderIsa, Stage, StageCapture};
use rspirv::{
    dr::{Module, Operand, load_words},
    spirv::{Op, StorageClass},
};

const SCHEDULE: u64 = 0x000f_c800_0000_0f00;
// MOV R0, c[0][0]; MOV R1, c[0][4]: the storage buffer's address.
const ADDRESS: [[u64; 2]; 2] = [[0x7a02, SCHEDULE], [0x0000_0100_0001_7a02, SCHEDULE]];
// MOV R2, c[1][0x10], a constant bank word.
const BANK: [u64; 2] = [(1 << 54) | (0x10 << 38) | (2 << 16) | 0x7a02, SCHEDULE];
// MOV R3, c[2][0x20], word 8 of the handle bank.
const HANDLE: [u64; 2] = [(2 << 54) | (0x20 << 38) | (3 << 16) | 0x7a02, SCHEDULE];
// STG.E [R0.64+URZ], R2 and STG.E [R0.64+URZ], R3
const STORES: [[u64; 2]; 2] = [
    [0x0000_0002_0000_7986, 0x000f_c800_0c10_093f],
    [0x0000_0003_0000_7986, 0x000f_c800_0c10_093f],
];
const EXIT: [u64; 2] = [0x794d, 0x000f_c800_0380_0000];
const VERTEX_HEADER: u64 = (4 << 5) | (1 << 10) | 1;
const FRAGMENT_HEADER: u64 = (4 << 5) | (5 << 10) | 2;

fn stage(header: u64, code: &[[u64; 2]]) -> StageCapture {
    let mut words = vec![0; 16];
    words[0] = header;
    words.extend(code.iter().flatten());
    StageCapture::graphics(
        ShaderIsa::Ampere,
        &words,
        &[],
        graphics_capture::state(),
        constant_capture::resources(1 | (1 << 1) | (1 << 2)),
    )
    .unwrap()
}

/// The block words and the module of a vertex stage in the block form for `host`: a bank load, a
/// storage store and a handle bank read.
fn block_form_vertex(host: HostCapabilities) -> (Vec<BlockWord>, Module) {
    let vertex = stage(
        VERTEX_HEADER,
        &[
            ADDRESS[0], ADDRESS[1], BANK, HANDLE, STORES[0], STORES[1], EXIT,
        ],
    );
    let fragment = stage(FRAGMENT_HEADER, &[EXIT]);
    let input = CompilationInput::graphics(
        vec![vertex, fragment],
        None,
        host,
        graphics_capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: Some(2),
            buffers: BufferForm::Blocks(PoolHeaps::within(u32::MAX, u32::MAX, u32::MAX, u32::MAX)),
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let program = crate::spirv::compile_graphics(&input).unwrap();
    let vertex = program
        .stages()
        .iter()
        .find(|stage| stage.stage() == Stage::Vertex)
        .unwrap();
    (
        vertex.metadata().block.clone(),
        load_words(vertex.words()).unwrap(),
    )
}

/// A bank load, a storage store and a handle bank read of a stage in the block form reach their
/// memory through the words the stage block lists, named by the pushed block, with no buffer
/// descriptor.
#[test]
fn block_form_reads_banks_storage_and_handles_by_word() {
    let (block, module) = block_form_vertex(system_capture::host(32));
    assert_eq!(
        block,
        [
            BlockWord::Bank(1),
            BlockWord::Storage(0),
            BlockWord::Handle(8)
        ]
    );
    let classes: Vec<StorageClass> = module
        .types_global_values
        .iter()
        .filter(|instruction| instruction.class.opcode == Op::Variable)
        .filter_map(|instruction| match instruction.operands[0] {
            Operand::StorageClass(class) => Some(class),
            _ => None,
        })
        .collect();
    assert!(classes.contains(&StorageClass::PushConstant));
    assert!(
        !classes
            .iter()
            .any(|class| matches!(class, StorageClass::Uniform | StorageClass::StorageBuffer))
    );
}

/// RADV can load past the end of the pushed words a stage reads and lose the device
/// (`words_from_stage_blocks`), so a stage translated for it reads none of them.
#[test]
fn stages_can_leave_the_pushed_words_unread() {
    let pushed_word_reads = |words_from_stage_blocks| {
        let (_, module) = block_form_vertex(HostCapabilities {
            words_from_stage_blocks,
            ..system_capture::host(32)
        });
        let pushed = module
            .types_global_values
            .iter()
            .find(|instruction| {
                instruction.class.opcode == Op::Variable
                    && instruction.operands[0] == Operand::StorageClass(StorageClass::PushConstant)
            })
            .and_then(|instruction| instruction.result_id)
            .unwrap();
        // Of the block's members only the arrays take two indices: the stage block addresses,
        // which a stage reads once here, and the words.
        module
            .all_inst_iter()
            .filter(|instruction| {
                instruction.class.opcode == Op::AccessChain
                    && instruction.operands[0] == Operand::IdRef(pushed)
                    && instruction.operands.len() == 3
            })
            .count()
    };
    assert_eq!(pushed_word_reads(false), 3);
    assert_eq!(pushed_word_reads(true), 1);
}

/// A cube map sampled through the texture pool takes a heap as long as the shared 2D heap on a
/// device whose stages and layouts reach 1,048,576 sampled images, samplers and storage images
/// in 32 bound sets (an RTX 4090), so a pool the shared heap holds fits the program's other heap
/// as well.
#[test]
fn block_form_other_heap_fits_the_pool_the_shared_heap_holds() {
    use crate::{ResourceCapture, TextureKey, TransformFeedback};
    const SAMPLED_IMAGES: u32 = 1_048_576;
    const SAMPLERS: u32 = 1_048_576;
    const STORAGE_IMAGES: u32 = 1_048_576;
    const RESOURCES: u32 = u32::MAX;
    const BOUND_SETS: u32 = 32;
    // TEX of four components into R0, which color target 0 takes, of a cube map (shape 6)
    // through a bound handle.
    const TEX_CUBE: u64 =
        (0x3000 << 50) | (1 << 55) | (6 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16);
    let resources = ResourceCapture::capture(
        1 << 2,
        false,
        &[Some(65_536); 18],
        1,
        1,
        &[],
        TransformFeedback::Disabled,
    )
    .unwrap();
    let heaps = PoolHeaps::within(SAMPLED_IMAGES, SAMPLERS, STORAGE_IMAGES, RESOURCES);
    let input = CompilationInput::graphics(
        vec![
            graphics_capture::stage(
                Stage::Vertex,
                &[graphics_capture::EXIT],
                graphics_capture::state(),
                0,
                0,
            ),
            graphics_capture::stage_with_resources(
                Stage::Fragment,
                &[TEX_CUBE, graphics_capture::EXIT],
                graphics_capture::state(),
                1,
                0,
                resources,
            ),
        ],
        None,
        system_capture::host(32),
        crate::BindingPolicy::vulkan(BOUND_SETS),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: Some(2),
            buffers: BufferForm::Blocks(heaps),
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let program = crate::spirv::compile_graphics(&input).unwrap();
    let fragment = program
        .stages()
        .iter()
        .find(|stage| stage.stage() == Stage::Fragment)
        .unwrap();
    let cube = fragment
        .metadata()
        .textures
        .iter()
        .find(|descriptor| {
            descriptor.key == TextureKey::POOL_INDEXED
                && descriptor
                    .shape
                    .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::DimCube)
        })
        .unwrap();
    assert!(cube.array_length >= heaps.shared_textures);
    assert!(heaps.shared_textures + cube.array_length <= SAMPLED_IMAGES);
}

/// A layer count query of a texture the program also samples selects from the pool with the
/// sampled shape, so a program prepared from the game's files, which name no textures,
/// translates and serves every texture the game binds.
#[test]
fn block_form_size_query_takes_the_sampled_shape() {
    use crate::{ResourceCapture, TextureKey};
    // TXQ of the layer count into R0, through the same bound handle as the sample.
    const LAYERS: u64 = (0x37d2 << 50) | (1 << 22) | (4 << 31) | (255 << 8) | (7 << 16);
    // TEX of four components into R0 from a 2D array (shape 3), at the layer R0 names.
    const TEX_ARRAY: u64 =
        (0x3000 << 50) | (1 << 55) | (3 << 28) | (1 << 31) | (255 << 20) | (7 << 16);
    let input = CompilationInput::graphics(
        vec![
            graphics_capture::stage(
                Stage::Vertex,
                &[graphics_capture::EXIT],
                graphics_capture::state(),
                0,
                0,
            ),
            graphics_capture::stage_with_resources(
                Stage::Fragment,
                &[LAYERS, TEX_ARRAY, graphics_capture::EXIT],
                graphics_capture::state(),
                1,
                0,
                ResourceCapture::static_prewarm(false),
            ),
        ],
        None,
        system_capture::host(32),
        graphics_capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: Some(2),
            buffers: BufferForm::Blocks(PoolHeaps::within(u32::MAX, u32::MAX, u32::MAX, u32::MAX)),
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let program = crate::spirv::compile_graphics(&input).unwrap();
    let fragment = program
        .stages()
        .iter()
        .find(|stage| stage.stage() == Stage::Fragment)
        .unwrap();
    let textures = &fragment.metadata().textures;
    assert!(textures.iter().any(|texture| texture.usage.texture_query));
    assert!(
        textures
            .iter()
            .all(|texture| texture.key == TextureKey::POOL_INDEXED)
    );
}
