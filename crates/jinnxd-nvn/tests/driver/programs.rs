//! Shader control acceptance through the program entries, and stages a mod's module replaces.
use super::{
    fixture::{Address, CPU_UNCACHED, GPU_CACHED, Objects, Script, Value, run},
    state::{self, RED},
};
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv::{
        AddressingModel, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel,
        MemoryAccess, MemoryModel, SelectionControl, StorageClass,
    },
};

#[test]
#[ignore = "requires headless Vulkan"]
fn shader_control_rejection_returns_zero_and_keeps_running() {
    let mut script = Script::default();
    let objects = script.device();
    let (_, code) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED | 0x40, 0x1000);
    let program = Address(script.object());
    let results = script.object();
    script.call("nvnProgramInitialize", &[program, Address(objects.device)]);
    for (index, minor) in [15u32, 16].into_iter().enumerate() {
        let control = script.storage(0x1000);
        let mut bytes = [0u8; 0x754];
        for (offset, value) in [
            (0, 0xfeed_beef),
            (4, 1),
            (8, minor),
            (0x6fc, 4),
            (0x700, 0x20),
            (0x714, 5),
            (0x748, 1),
            (0x74c, 2),
            (0x750, 3),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        script.data(control, &bytes);
        let shader = script.object();
        script.pointer(shader, code).pointer(shader + 8, control);
        script.call_with(
            "nvnProgramSetShaders",
            &[program, Value(1), Address(shader)],
            &[],
            Some(results + index as u64 * 8),
        );
    }
    let finished = run(&script);
    assert_eq!(finished.u64(results), 1);
    assert_eq!(finished.u64(results + 8), 0);
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn builder_and_extended_shader_data_dereference_debug_hashes() {
    let mut script = Script::api_231();
    let device = script.device().device;
    let (_, code) = script.pool(device, CPU_UNCACHED | GPU_CACHED | 0x40, 0x1000);
    let program = Address(script.object());
    let builder = Address(script.object());
    let results = script.object();
    let control = script.object();
    let mut bytes = [0; 0xd8];
    for (at, word) in [(4, 201u32), (8, 11), (0xc, 0xe0170), (0x38, 0x100)] {
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    script.data(control, &bytes);
    let mut code_bytes = [0; 0x100];
    code_bytes[0x70..0x78].copy_from_slice(&0x947u64.to_le_bytes());
    for inst in code_bytes[0x80..].chunks_exact_mut(16) {
        inst[..8].copy_from_slice(&0x918u64.to_le_bytes());
    }
    for offset in [0, 0x100] {
        script.data(code + offset, &code_bytes);
    }
    let hash = script.object();
    let low = 0xa872a929u32;
    let high = 0xee976f71u32;
    script
        .data(hash + 16, &low.to_le_bytes())
        .data(hash + 20, &high.to_le_bytes());
    let regular = script.object();
    let extended = script.object();
    script.pointer(regular, code).pointer(regular + 8, control);
    script
        .pointer(extended, code + 0x100)
        .pointer(extended + 8, control)
        .pointer(extended + 16, hash);
    script
        .call("nvnProgramBuilderSetDevice", &[builder, Address(device)])
        .call("nvnProgramBuilderSetDefaults", &[builder])
        .call(
            "nvnProgramBuilderSetShaders",
            &[builder, Value(1), Address(regular)],
        )
        .call(
            "nvnProgramBuilderSetDebugDataHashes",
            &[builder, Value(1), Address(hash)],
        )
        .call_with(
            "nvnProgramInitializeFromBuilder",
            &[program, builder],
            &[],
            Some(results),
        )
        .call_with(
            "nvnProgramSetShadersExt",
            &[program, Value(1), Address(extended)],
            &[],
            Some(results + 8),
        );
    let finished = run(&script);
    assert_eq!((finished.u64(results), finished.u64(results + 8)), (1, 1));
    for start in [code, code + 0x100] {
        assert_eq!(finished.u64(start + 0xa0) >> 32, u64::from(low));
        assert_eq!(finished.u64(start + 0xb0) >> 32, u64::from(high));
    }
}

const MOV_ZERO: u64 = 0x0100_0000_0007_f000;
const MOV_ONE: u64 = 0x0103_f800_0007_f000;
const EXIT: u64 = 0xe300_0000_0007_000f;
const BLUE: [u8; 4] = [0, 0, 255, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];

/// What a test fragment module declares and writes beyond the test fragment stage's
/// translation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Beyond {
    Nothing,
    /// A vector input at location 5.
    Input,
    /// A store through a device address, in a branch no fragment takes.
    AddressStore,
    /// The sample mask.
    SampleMask,
    /// The sample mask, declared and never stored to.
    UnwrittenSampleMask,
}

/// A fragment module that writes opaque green to location 0 with early fragment tests, as the
/// translation of the test's fragment stage declares them, and declares or writes `beyond`.
fn green_fragment(beyond: Beyond) -> Vec<u8> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    let addressing = if beyond == Beyond::AddressStore {
        b.capability(Capability::PhysicalStorageBufferAddresses);
        b.capability(Capability::Int64);
        AddressingModel::PhysicalStorageBuffer64
    } else {
        AddressingModel::Logical
    };
    b.memory_model(addressing, MemoryModel::GLSL450);
    let void = b.type_void();
    let function = b.type_function(void, vec![]);
    let float = b.type_float(32, None);
    let vector = b.type_vector(float, 4);
    let output_pointer = b.type_pointer(None, StorageClass::Output, vector);
    let output = b.variable(output_pointer, None, StorageClass::Output, None);
    b.decorate(output, Decoration::Location, [Operand::LiteralBit32(0)]);
    let input_pointer = b.type_pointer(None, StorageClass::Input, vector);
    let [zero, one] = [0.0, 1.0].map(|value| b.constant_bit32(float, f32::to_bits(value)));
    let green = b.constant_composite(vector, [zero, one, zero, one]);
    let int = b.type_int(32, 1);
    let mask_length = b.constant_bit32(int, 1);
    let mask_type = b.type_array(int, mask_length);
    // The variable `beyond` declares, with its decoration, before the function.
    let (pointer, decoration) = match beyond {
        Beyond::Nothing => (None, Operand::LiteralBit32(0)),
        Beyond::Input => (Some(input_pointer), Operand::LiteralBit32(5)),
        Beyond::AddressStore => (Some(input_pointer), Operand::BuiltIn(BuiltIn::FragCoord)),
        Beyond::SampleMask | Beyond::UnwrittenSampleMask => {
            let pointer = b.type_pointer(None, StorageClass::Output, mask_type);
            (Some(pointer), Operand::BuiltIn(BuiltIn::SampleMask))
        }
    };
    let extra = pointer.map(|pointer| {
        let class = if matches!(beyond, Beyond::SampleMask | Beyond::UnwrittenSampleMask) {
            StorageClass::Output
        } else {
            StorageClass::Input
        };
        let variable = b.variable(pointer, None, class, None);
        let kind = match decoration {
            Operand::BuiltIn(_) => Decoration::BuiltIn,
            _ => Decoration::Location,
        };
        b.decorate(variable, kind, [decoration]);
        variable
    });
    let interface: Vec<_> = [output].into_iter().chain(extra).collect();
    let main = b
        .begin_function(void, None, rspirv::spirv::FunctionControl::NONE, function)
        .unwrap();
    b.begin_block(None).unwrap();
    match (beyond, extra) {
        (Beyond::AddressStore, Some(coordinate)) => {
            let boolean = b.type_bool();
            let ulong = b.type_int(64, 0);
            let address = b.constant_bit64(ulong, 0);
            let device_pointer = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, vector);
            let position = b.load(vector, None, coordinate, None, []).unwrap();
            let x = b.composite_extract(float, None, position, [0]).unwrap();
            let negative = b.f_ord_less_than(boolean, None, x, zero).unwrap();
            let (store, merge) = (b.id(), b.id());
            b.selection_merge(merge, SelectionControl::NONE).unwrap();
            b.branch_conditional(negative, store, merge, []).unwrap();
            b.begin_block(Some(store)).unwrap();
            let pointer = b.convert_u_to_ptr(device_pointer, None, address).unwrap();
            let aligned = [Operand::LiteralBit32(16)];
            b.store(pointer, green, Some(MemoryAccess::ALIGNED), aligned)
                .unwrap();
            b.branch(merge).unwrap();
            b.begin_block(Some(merge)).unwrap();
        }
        (Beyond::SampleMask, Some(mask)) => {
            let all = b.constant_bit32(int, u32::MAX);
            let value = b.constant_composite(mask_type, [all]);
            b.store(mask, value, None, []).unwrap();
        }
        _ => {}
    }
    b.store(output, green, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Fragment, main, "main", interface);
    b.execution_mode(main, ExecutionMode::OriginUpperLeft, []);
    b.execution_mode(main, ExecutionMode::EarlyFragmentTests, []);
    b.module()
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// The first texels of the point a fragment stage writes red into, with a mod whose `shader`
/// rule replaces that stage with `module`, read by the mod loader from a mods directory.
fn point_with_module(module: &[u8]) -> Vec<u8> {
    let (mut script, objects, target) = script_with_module(module);
    state::pixels(&mut script, &objects, target)
}

/// The script that draws `point_with_module`'s point, with its objects and target.
fn script_with_module(module: &[u8]) -> (Script, Objects, u64) {
    const APPLICATION: u64 = 0x0100_0000_0001_0000;
    let fragment = [MOV_ONE, MOV_ZERO | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT];
    let hash: String = state::fragment_stage_hash(&fragment)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let mods = tempfile::tempdir().unwrap();
    let shaders = mods
        .path()
        .join(format!("contents/{APPLICATION:016x}/green/shaders"));
    std::fs::create_dir_all(&shaders).unwrap();
    std::fs::write(shaders.join("green.spv"), module).unwrap();
    let rule = format!(
        "[[programs]]\nstage = \"fragment\"\nhash = \"{hash}\"\naction = \"shader\"\n\
         module = \"green.spv\"\ninterface = {}\n",
        jinnxd_shader::SHADER_INTERFACE_VERSION
    );
    std::fs::write(shaders.join("replacements.toml"), rule).unwrap();
    let mut loader = jinnxd_mods::ModLoader::new(jinnxd_mods::ModSettings::default());
    loader
        .collect_mods([APPLICATION], &[mods.path().to_path_buf()])
        .unwrap();

    let (mut script, objects, target) = state::scene_targets(Script::default(), None);
    script.replace_programs(loader.program_replacements(APPLICATION));
    state::program(&mut script, &objects, &fragment);
    state::point(&mut script, &objects, 0);
    (script, objects, target)
}

/// A mod's module that matches the translation's interface runs in place of the translated
/// fragment stage, also with a built-in output it declares and never stores to. One that reads
/// an input the translation lacks, stores through a device address where the translation stores
/// nothing, or writes a built-in output the translation does not leaves the translation to run.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_mod_module_replaces_a_matching_fragment_stage() {
    for beyond in [Beyond::Nothing, Beyond::UnwrittenSampleMask] {
        assert_eq!(
            point_with_module(&green_fragment(beyond)),
            [GREEN, BLUE, BLUE, BLUE].concat()
        );
    }
    for beyond in [Beyond::Input, Beyond::AddressStore, Beyond::SampleMask] {
        assert_eq!(
            point_with_module(&green_fragment(beyond)),
            [RED, BLUE, BLUE, BLUE].concat()
        );
    }
}

/// A program created from the shader cache runs the mod's module in place of its fragment stage,
/// as the program the first start translated for the draw does.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_program_loaded_at_start_runs_the_mod_module() {
    let cache = tempfile::tempdir().unwrap();
    // The second start creates the program with its own fragment stage and with the module.
    for loaded_programs in [0, 2] {
        let (mut script, objects, target) = script_with_module(&green_fragment(Beyond::Nothing));
        script.cache_shaders(cache.path().to_path_buf());
        let (finished, pixels) = state::finished_pixels(&mut script, &objects, target);
        assert_eq!(finished.loaded_programs, loaded_programs);
        assert_eq!(pixels, [GREEN, BLUE, BLUE, BLUE].concat());
    }
}
