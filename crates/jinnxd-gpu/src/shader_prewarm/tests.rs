use super::StaticProgramFile;
use super::archive::parse_nvn_control;
use super::scanner::{
    ScanLimits, ScanProgress, ShaderScanFile, ShaderScanner, StaticProgram, StaticStage,
};
use jinnxd_shader::{ComputeState, GRAPHICS_HEADER_WORDS, MeshState, ShaderIsa, Stage};

fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Scans `file` as one game file through `ShaderScanner::build`.
fn build_file(
    scanner: &mut ShaderScanner,
    file: std::io::Cursor<Vec<u8>>,
    output: &std::path::Path,
) -> ScanProgress {
    let mut file = Some(file);
    let mut files = [ShaderScanFile {
        path: "data".into(),
        open: Box::new(move || Ok(Box::new(file.take().expect("the file is read once")))),
    }];
    let progress = scanner.build(&mut files, output).unwrap();
    assert_eq!(progress.failed_files, 0);
    progress
}

fn make_ampere_sph_blob(sph_stage: u32, cb1: &[u8]) -> (Vec<u8>, u32, u32) {
    let code_end = 0x100u32;
    let cb1_off = code_end;
    let total = (cb1_off as usize + cb1.len()).next_multiple_of(16);
    let mut blob = vec![0u8; total];
    // Version 4 SPH at offset 0: bits 5..10 = 4, bits 10..14 = sph_stage.
    let w0 = (4u32 << 5) | (sph_stage << 10);
    write_u32(&mut blob, 0, w0);
    blob[cb1_off as usize..cb1_off as usize + cb1.len()].copy_from_slice(cb1);
    (blob, code_end, cb1_off)
}

fn make_ampere_ctrl(
    size: usize,
    stage_byte: u8,
    code_offset: u32,
    code_end: u32,
    cb1_offset: u32,
    cb1_size: u32,
    package_size: u32,
) -> Vec<u8> {
    let mut ctrl = vec![0u8; size];
    write_u32(&mut ctrl, 0x00, 0x9876_1234);
    write_u32(&mut ctrl, 0x04, 201);
    write_u32(&mut ctrl, 0x08, 20);
    write_u32(&mut ctrl, 0x0c, 0x000e_0170);
    write_u32(&mut ctrl, 0x30, size as u32);
    write_u32(&mut ctrl, 0x38, code_end);
    write_u32(&mut ctrl, 0x3c, cb1_size);
    write_u32(&mut ctrl, 0x40, cb1_offset);
    write_u32(&mut ctrl, 0x44, package_size);
    write_u32(&mut ctrl, 0x48, code_offset);
    ctrl[0x56] = stage_byte;
    ctrl
}

const GL_QUADS: u32 = 7;
const GL_CLOCKWISE: u32 = 0x900;
/// The `SET_TESSELLATION_PARAMETERS` word of clockwise quads with equal spacing.
const CLOCKWISE_QUADS: u32 = 0x302;

#[test]
fn ampere_nvn2_control_and_bnsh_roundtrip() {
    let (vs_blob, vs_end, vs_cb1_off) = make_ampere_sph_blob(1, b"AVSC");
    let (gs_blob, gs_end, gs_cb1_off) = make_ampere_sph_blob(4, b"AGSC");
    let (fs_blob, fs_end, fs_cb1_off) = make_ampere_sph_blob(5, b"AFSC");
    // Cover both 0xd8 (minor 11) and 0xe0/0xf8 (minor 20) Ampere control sizes.
    let mut vs_ctrl = make_ampere_ctrl(0xd8, 0, 0, vs_end, vs_cb1_off, 4, vs_blob.len() as u32);
    write_u32(&mut vs_ctrl, 0x08, 11);
    let gs_ctrl = make_ampere_ctrl(0xf8, 2, 0, gs_end, gs_cb1_off, 4, gs_blob.len() as u32);
    let fs_ctrl = make_ampere_ctrl(0xe0, 1, 0, fs_end, fs_cb1_off, 4, fs_blob.len() as u32);

    // The evaluation stage sets the patch type and the control stage the winding.
    let (tcs_blob, tcs_end, tcs_cb1_off) = make_ampere_sph_blob(2, b"ATCC");
    let (tes_blob, tes_end, tes_cb1_off) = make_ampere_sph_blob(3, b"ATEC");
    let mut tcs_ctrl = make_ampere_ctrl(0xe0, 3, 0, tcs_end, tcs_cb1_off, 4, tcs_blob.len() as u32);
    write_u32(&mut tcs_ctrl, 0x64, GL_CLOCKWISE);
    write_u32(&mut tcs_ctrl, 0x74, 1);
    let mut tes_ctrl = make_ampere_ctrl(0xe0, 4, 0, tes_end, tes_cb1_off, 4, tes_blob.len() as u32);
    write_u32(&mut tes_ctrl, 0x58, GL_QUADS);
    write_u32(&mut tes_ctrl, 0x68, 1);

    // Invalid device id is rejected.
    let mut bad_dev = vs_ctrl.clone();
    write_u32(&mut bad_dev, 0x0c, 0xdead_beef);
    assert!(parse_nvn_control(&bad_dev).is_none());

    // Compute shader with packed compute bank at +0xa8.
    let mut cs_blob = vec![0u8; 0x90];
    write_u64(&mut cs_blob, 0, 0x0000_0000_0003_7919);
    cs_blob[0x80..0x84].copy_from_slice(b"ACSC");
    let mut cs_ctrl = make_ampere_ctrl(0xe0, 5, 0, 0x80, 0x80, 4, cs_blob.len() as u32);
    write_u32(&mut cs_ctrl, 0x58, 64);
    write_u32(&mut cs_ctrl, 0x5c, 2);
    write_u32(&mut cs_ctrl, 0x60, 1);
    write_u32(&mut cs_ctrl, 0x64, 0x90); // Rounds up to 0x100.
    write_u32(&mut cs_ctrl, 0x68, 0x20);
    write_u32(&mut cs_ctrl, 0x6c, 0x10);
    // Packed bank: 28 push words (0x70 bytes) -> uniforms@0x80 (2), storage@0xa0 (5), images@0xf0 (1), end=0xf8.
    cs_ctrl[0xa8] = 1;
    cs_ctrl[0xa9] = 0x1c;
    cs_ctrl[0xb1] = 2;
    cs_ctrl[0xb2] = 5;
    cs_ctrl[0xb6] = 1;
    write_u16(&mut cs_ctrl, 0xba, 0x00f8);

    let parsed_cs = parse_nvn_control(&cs_ctrl).expect("valid ampere compute control");
    assert_eq!(parsed_cs.isa, ShaderIsa::Ampere);
    assert_eq!(parsed_cs.stage, Some(Stage::Compute));
    let memory = parsed_cs
        .memory
        .expect("a compute control states its memory");
    assert_eq!((memory.shared_bytes, memory.local_bytes), (0x100, 0x30));
    assert_eq!(parsed_cs.packed_buffer_bytes, Some((0x80, 0xf0)));

    // Build a BNSH with grsc[0] = VS+TCS+TES+GS+FS and grsc[1] = Compute.
    let mut bnsh = vec![0u8; 0x2000];
    bnsh[..4].copy_from_slice(b"BNSH");
    bnsh[12..14].copy_from_slice(&[0xff, 0xfe]);
    write_u32(&mut bnsh, 0x1c, 0x2000);
    bnsh[0x40..0x44].copy_from_slice(b"grsc");
    write_u32(&mut bnsh, 0x40 + 0x1c, 1);
    write_u64(&mut bnsh, 0x40 + 0x20, 0x100);
    write_u64(&mut bnsh, 0x100 + 0x10, 0x200);
    bnsh[0x80..0x84].copy_from_slice(b"grsc");
    write_u32(&mut bnsh, 0x80 + 0x1c, 1);
    write_u64(&mut bnsh, 0x80 + 0x20, 0x180);
    write_u64(&mut bnsh, 0x180 + 0x10, 0x2a0);

    let mut cursor = 0x400usize;
    for (slot_off, blob, ctrl) in [
        (0x200 + 8, &vs_blob, &vs_ctrl),
        (0x200 + 8 + 8, &tcs_blob, &tcs_ctrl),
        (0x200 + 8 + 2 * 8, &tes_blob, &tes_ctrl),
        (0x200 + 8 + 3 * 8, &gs_blob, &gs_ctrl),
        (0x200 + 8 + 4 * 8, &fs_blob, &fs_ctrl),
        (0x2a0 + 8 + 5 * 8, &cs_blob, &cs_ctrl),
    ] {
        let entry_off = cursor;
        cursor += 0x28;
        let ctrl_off = cursor;
        bnsh[ctrl_off..ctrl_off + ctrl.len()].copy_from_slice(ctrl);
        cursor += ctrl.len();
        let code_off = cursor;
        bnsh[code_off..code_off + blob.len()].copy_from_slice(blob);
        cursor += blob.len();
        write_u64(&mut bnsh, slot_off, entry_off as u64);
        write_u64(&mut bnsh, entry_off + 0x08, ctrl_off as u64);
        write_u64(&mut bnsh, entry_off + 0x10, code_off as u64);
        write_u32(&mut bnsh, entry_off + 0x18, blob.len() as u32);
        write_u32(&mut bnsh, entry_off + 0x1c, ctrl.len() as u32);
    }

    // Append a raw NVN2 compute shader after BNSH to verify raw Ampere scanning.
    let mut raw_cs_blob = vec![0u8; 0x80];
    write_u64(&mut raw_cs_blob, 0, 0x0000_0000_0003_7919);
    let mut raw_cs_ctrl = make_ampere_ctrl(0xe0, 5, 0, 0x80, 0x80, 0, 0x80);
    write_u32(&mut raw_cs_ctrl, 0x58, 32);
    write_u32(&mut raw_cs_ctrl, 0x5c, 1);
    write_u32(&mut raw_cs_ctrl, 0x60, 1);
    let mut mixed = bnsh;
    mixed.extend_from_slice(&[0u8; 16]);
    mixed.extend_from_slice(&raw_cs_ctrl);
    mixed.extend_from_slice(&raw_cs_blob);

    let path = std::env::temp_dir().join(format!("jdx-ampere-bnsh-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    scanner.scan(&mixed).unwrap();
    let progress = scanner.build(&mut [], &path).unwrap();
    assert_eq!(progress.programs, 3);
    assert!(StaticProgramFile::validate(&path, StaticProgramFile::FORMAT_VERSION).unwrap());

    let mut file = StaticProgramFile::open(&path).unwrap();
    let programs: Vec<_> = (0..file.program_count())
        .map(|i| file.read_program(i).unwrap())
        .collect();
    std::fs::remove_file(&path).unwrap();

    assert!(programs.iter().any(|p| matches!(
        p,
        StaticProgram::Graphics {
            isa: ShaderIsa::Ampere,
            vertex_a: None,
            stages,
            tessellation: Some(CLOCKWISE_QUADS),
            mesh: None,
            primitive_header: None,
        } if stages.len() == 5
            && stages[0].stage == Stage::Vertex
            && stages[0].cb1.as_ref() == b"AVSC"
            && stages[3].stage == Stage::Geometry
            && stages[3].cb1.as_ref() == b"AGSC"
            && stages[4].stage == Stage::Fragment
            && stages[4].cb1.as_ref() == b"AFSC"
    )));
    assert!(programs.iter().any(|p| matches!(
        p,
        StaticProgram::Compute {
            isa: ShaderIsa::Ampere,
            stage,
            state,
            packed_buffer_bytes: Some((0x80, 0xf0)),
        } if stage.cb1.as_ref() == b"ACSC"
            && *state == ComputeState {
                local_size: [64, 2, 1],
                local_memory_bytes: 0x30,
                shared_memory_bytes: 0x100,
            }
    )));
    assert!(programs.iter().any(|p| matches!(
        p,
        StaticProgram::Compute {
            isa: ShaderIsa::Ampere,
            stage,
            state,
            packed_buffer_bytes: None,
        } if stage.cb1.is_empty() && state.local_size == [32, 1, 1]
    )));
}

#[test]
fn ampere_vertex_ab_and_mesh_pipeline_roundtrip() {
    // Vertex A+B in a single Ampere vertex blob.
    let mut vab_blob = vec![0u8; 0x210];
    write_u32(&mut vab_blob, 0x000, 4u32 << 5); // Vertex A (raw 0, v4)
    write_u32(&mut vab_blob, 0x100, (4u32 << 5) | (1u32 << 10)); // Vertex B (raw 1, v4)
    vab_blob[0x200..0x204].copy_from_slice(b"VAB!");
    let mut vab_ctrl = make_ampere_ctrl(0xe0, 0, 0, 0x200, 0x200, 4, vab_blob.len() as u32);
    write_u32(&mut vab_ctrl, 0x58, 0x000);
    write_u32(&mut vab_ctrl, 0x5c, 0x100);
    write_u32(&mut vab_ctrl, 0x64, 0x100);
    write_u32(&mut vab_ctrl, 0x68, 0x100);

    let (fs_blob, fs_end, fs_cb1_off) = make_ampere_sph_blob(5, b"MFS!");
    let fs_ctrl = make_ampere_ctrl(0xe0, 1, 0, fs_end, fs_cb1_off, 4, fs_blob.len() as u32);

    // Task + Mesh (with primitive pass-through header at +0x100) + Fragment.
    let (task_blob, task_end, task_cb1_off) = make_ampere_sph_blob(1, b"TSK!");
    let mut task_ctrl = make_ampere_ctrl(
        0xe0,
        6,
        0,
        task_end,
        task_cb1_off,
        4,
        task_blob.len() as u32,
    );
    write_u16(&mut task_ctrl, 0x58, 32); // threads
    write_u16(&mut task_ctrl, 0x5a, 256); // payload bytes -> 2 lines
    write_u16(&mut task_ctrl, 0x5c, 128); // extra bytes -> 1 line

    let mut mesh_blob = vec![0u8; 0x200];
    write_u32(&mut mesh_blob, 0x000, (4u32 << 5) | (3u32 << 10)); // Primary mesh SPH (v4)
    let mut expected_prim = [0u64; GRAPHICS_HEADER_WORDS];
    expected_prim[0] = u64::from((4u32 << 5) | (4u32 << 10) | (1u32 << 24));
    expected_prim[7] = 0x1122_3344_5566_7788;
    for (i, &w) in expected_prim.iter().enumerate() {
        write_u64(&mut mesh_blob, 0x100 + i * 8, w);
    }
    let mut mesh_ctrl = make_ampere_ctrl(0xe0, 7, 0, 0x100, 0x100, 0, mesh_blob.len() as u32);
    write_u16(&mut mesh_ctrl, 0x58, 32); // threads
    write_u16(&mut mesh_ctrl, 0x5c, 256); // extra bytes -> 2 lines
    mesh_ctrl[0x5f] = 3; // triangles -> topology 4
    write_u16(&mut mesh_ctrl, 0x60, 64); // max vertices
    write_u16(&mut mesh_ctrl, 0x62, 126); // max primitives
    write_u32(&mut mesh_ctrl, 0x64, 0x100); // primitive header displacement (+0x100)
    write_u16(&mut mesh_ctrl, 0x68, 0x80); // primitive header size (128 bytes)

    let mut bnsh = vec![0u8; 0x2400];
    bnsh[..4].copy_from_slice(b"BNSH");
    bnsh[12..14].copy_from_slice(&[0xff, 0xfe]);
    write_u32(&mut bnsh, 0x1c, 0x2400);
    bnsh[0x40..0x44].copy_from_slice(b"grsc");
    write_u32(&mut bnsh, 0x40 + 0x1c, 2);
    write_u64(&mut bnsh, 0x40 + 0x20, 0x100);
    write_u64(&mut bnsh, 0x100 + 0x10, 0x200);
    write_u64(&mut bnsh, 0x140 + 0x10, 0x300);

    let mut cursor = 0x400usize;
    for (field_off, blob, ctrl) in [
        (0x200 + 0x08, &vab_blob, &vab_ctrl),
        (0x200 + 0x28, &fs_blob, &fs_ctrl),
        (0x300 + 0x80, &task_blob, &task_ctrl),
        (0x300 + 0x88, &mesh_blob, &mesh_ctrl),
        (0x300 + 0x28, &fs_blob, &fs_ctrl),
    ] {
        let entry_off = cursor;
        cursor += 0x28;
        let ctrl_off = cursor;
        bnsh[ctrl_off..ctrl_off + ctrl.len()].copy_from_slice(ctrl);
        cursor += ctrl.len();
        let code_off = cursor;
        bnsh[code_off..code_off + blob.len()].copy_from_slice(blob);
        cursor += blob.len();
        write_u64(&mut bnsh, field_off, entry_off as u64);
        write_u64(&mut bnsh, entry_off + 0x08, ctrl_off as u64);
        write_u64(&mut bnsh, entry_off + 0x10, code_off as u64);
        write_u32(&mut bnsh, entry_off + 0x18, blob.len() as u32);
        write_u32(&mut bnsh, entry_off + 0x1c, ctrl.len() as u32);
    }

    let path = std::env::temp_dir().join(format!("jdx-ampere-mesh-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    scanner.scan(&bnsh).unwrap();
    let progress = scanner.build(&mut [], &path).unwrap();
    assert_eq!(progress.programs, 2);

    let mut file = StaticProgramFile::open(&path).unwrap();
    let programs: Vec<_> = (0..file.program_count())
        .map(|i| file.read_program(i).unwrap())
        .collect();
    std::fs::remove_file(&path).unwrap();

    assert!(programs.iter().any(|p| matches!(
        p,
        StaticProgram::Graphics {
            isa: ShaderIsa::Ampere,
            vertex_a: Some(va),
            stages,
            mesh: None,
            primitive_header: None,
            ..
        } if va.cb1.as_ref() == b"VAB!"
            && stages.len() == 2
            && stages[0].stage == Stage::Vertex
            && stages[0].cb1.as_ref() == b"VAB!"
            && stages[1].stage == Stage::Fragment
    )));
    assert!(programs.iter().any(|p| matches!(
        p,
        StaticProgram::Graphics {
            isa: ShaderIsa::Ampere,
            vertex_a: None,
            stages,
            mesh: Some(MeshState { shader_a, shader_b, init_shader }),
            primitive_header: Some(prim),
            ..
        } if stages.len() == 3
            && stages[0].stage == Stage::Task
            && stages[1].stage == Stage::Mesh
            && stages[2].stage == Stage::Fragment
            && *shader_a == (4 | (64 << 4) | (126 << 13))
            && *shader_b == ((32 << 20) | (2 << 8))
            && *init_shader == (32 | (3 << 12) | (2 << 22))
            && **prim == expected_prim
    )));
}

#[test]
fn ssp1_reads_legacy_v3_as_maxwell() {
    let mut vs_code = vec![0u8; 80];
    write_u32(&mut vs_code, 0, (3u32 << 5) | (1u32 << 10));
    let mut fs_code = vec![0u8; 80];
    write_u32(&mut fs_code, 0, (3u32 << 5) | (5u32 << 10));

    // Build a minimal valid SSP1 v3 file with 2 stages and 1 graphics program.
    let stage_off = 24u32;
    let prog_off = stage_off + 2 * 24;
    let data_off = prog_off + 48;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"SSP1");
    for w in [3u32, 2, 1, stage_off, prog_off] {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    for [off, sz, kind, coff, csz, res] in [
        [data_off, 80, 1, data_off + 80, 0, 0],
        [data_off + 80, 80, 5, data_off + 160, 0, 0],
    ] {
        for w in [off, sz, kind, coff, csz, res] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    bytes.extend_from_slice(&[1, 2, 0, 0]);
    for w in [0u32, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0] {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes.extend_from_slice(&vs_code);
    bytes.extend_from_slice(&fs_code);

    let path = std::env::temp_dir().join(format!("jdx-ssp1-v3-legacy-{}", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    assert!(!StaticProgramFile::validate(&path, StaticProgramFile::FORMAT_VERSION).unwrap());
    assert!(StaticProgramFile::validate(&path, 3).unwrap());
    let mut file = StaticProgramFile::open(&path).unwrap();
    assert_eq!(file.program_count(), 1);
    let program = file.read_program(0).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        program,
        StaticProgram::Graphics {
            isa: ShaderIsa::Maxwell,
            vertex_a: None,
            stages: vec![
                StaticStage {
                    stage: Stage::Vertex,
                    code: vs_code.into(),
                    cb1: [].into(),
                },
                StaticStage {
                    stage: Stage::Fragment,
                    code: fs_code.into(),
                    cb1: [].into(),
                },
            ],
            tessellation: None,
            mesh: None,
            primitive_header: None,
        }
    );
}

fn make_ampere_raw_compute_blob() -> Vec<u8> {
    let mut code = vec![0u8; 0x100];
    code[0..16].copy_from_slice(&[0x11; 16]);
    code[0x80..0x84].copy_from_slice(b"ZIP!");
    let mut ctrl = make_ampere_ctrl(0xe0, 5, 0, 0x80, 0x80, 4, code.len() as u32);
    write_u32(&mut ctrl, 0x58, 8);
    write_u32(&mut ctrl, 0x5c, 4);
    write_u32(&mut ctrl, 0x60, 1);
    let mut blob = Vec::new();
    blob.extend_from_slice(&0x1986_6891u32.to_le_bytes());
    blob.extend_from_slice(&(code.len() as u32).to_le_bytes());
    blob.extend_from_slice(&(ctrl.len() as u32).to_le_bytes());
    blob.extend_from_slice(&0u32.to_le_bytes());
    blob.extend_from_slice(&0xdead_beef_cafe_babeu64.to_le_bytes());
    blob.extend_from_slice(&code);
    blob.extend_from_slice(&ctrl);
    blob
}

fn build_zip(preamble: &[u8], entries: &[(&str, u16, &[u8], u32)]) -> Vec<u8> {
    let mut buf = preamble.to_vec();
    let mut cd = Vec::new();
    for &(name, method, payload, uncomp_size) in entries {
        let lh_off = buf.len() as u32;
        buf.extend_from_slice(b"PK\x03\x04");
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&method.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // time/date
        buf.extend_from_slice(&0u32.to_le_bytes()); // crc
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&uncomp_size.to_le_bytes());
        buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(payload);

        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        cd.extend_from_slice(&uncomp_size.to_le_bytes());
        cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&lh_off.to_le_bytes());
        cd.extend_from_slice(name.as_bytes());
    }
    let cd_off = buf.len() as u32;
    let cd_sz = cd.len() as u32;
    buf.extend_from_slice(&cd);
    buf.extend_from_slice(b"PK\x05\x06");
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    buf.extend_from_slice(&cd_sz.to_le_bytes());
    buf.extend_from_slice(&cd_off.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf
}

#[test]
fn zip_heuristic_reader_handles_preamble_and_lz4_entries() {
    let shader = make_ampere_raw_compute_blob();
    let block = lz4_flex::block::compress(&shader);
    let mut compressed_shader = (block.len() as u32).to_le_bytes().to_vec();
    compressed_shader.extend_from_slice(&block);
    assert!(compressed_shader.len() < shader.len());

    // An archive behind a preamble, with an ignored image and a shader without an extension.
    let zip = build_zip(
        b"preamble",
        &[
            ("ignored.png", 0, b"\x89PNG\r\n\x1a\n", 8),
            (
                "deadbeef01234567",
                0,
                &compressed_shader,
                shader.len() as u32,
            ),
        ],
    );
    let mut cursor = std::io::Cursor::new(zip);
    assert!(ShaderScanner::sniff_stream(&mut cursor).unwrap());

    let path = std::env::temp_dir().join(format!("jdx-zip-lz4-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    let progress = build_file(&mut scanner, cursor, &path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(progress.programs, 1);
}

#[test]
fn narc_archive_discovers_nested_ampere_shader() {
    let shader = make_ampere_raw_compute_blob();
    let mut narc_bytes = Vec::new();
    narc_bytes.extend_from_slice(b"NARC\xfe\xff\x00\x01");
    let total_size_pos = narc_bytes.len();
    narc_bytes.extend_from_slice(&0u32.to_le_bytes());
    narc_bytes.extend_from_slice(&16u16.to_le_bytes()); // header size
    narc_bytes.extend_from_slice(&2u16.to_le_bytes()); // 2 sections: BTAF + GMIF
    // BTAF: 1 entry (0..shader.len())
    narc_bytes.extend_from_slice(b"BTAF");
    narc_bytes.extend_from_slice(&20u32.to_le_bytes());
    narc_bytes.extend_from_slice(&1u32.to_le_bytes());
    narc_bytes.extend_from_slice(&0u32.to_le_bytes());
    narc_bytes.extend_from_slice(&(shader.len() as u32).to_le_bytes());
    // GMIF
    narc_bytes.extend_from_slice(b"GMIF");
    narc_bytes.extend_from_slice(&((8 + shader.len()) as u32).to_le_bytes());
    narc_bytes.extend_from_slice(&shader);
    let total_len = narc_bytes.len() as u32;
    narc_bytes[total_size_pos..total_size_pos + 4].copy_from_slice(&total_len.to_le_bytes());

    let path = std::env::temp_dir().join(format!("jdx-narc-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    scanner.scan(&narc_bytes).unwrap();
    let progress = scanner.build(&mut [], &path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(progress.programs, 1);
}

#[test]
fn ue_pak_legacy_zlib_discovers_shader_and_magic_sniffs() {
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write;

    let shader = make_ampere_raw_compute_blob();
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&shader).unwrap();
    let comp = enc.finish().unwrap();

    // Build a minimal UE Pak v7 archive with 1 Zlib-compressed GlobalShaderCache entry.
    let mut pak = Vec::new();
    let data_offset = 0u64;
    // FPakEntry header (53 bytes) + block_count(4) + 1 block(16) = 73 bytes
    let block_start = 73u64;
    let block_end = block_start + comp.len() as u64;
    pak.extend_from_slice(&[0u8; 53]);
    pak.extend_from_slice(&1u32.to_le_bytes());
    pak.extend_from_slice(&block_start.to_le_bytes());
    pak.extend_from_slice(&block_end.to_le_bytes());
    pak.extend_from_slice(&comp);

    let index_offset = pak.len() as u64;
    let mount = b"../../../\0";
    pak.extend_from_slice(&(mount.len() as i32).to_le_bytes());
    pak.extend_from_slice(mount);
    pak.extend_from_slice(&1u32.to_le_bytes()); // 1 entry
    let name = b"Engine/GlobalShaderCache-Test.bin\0";
    pak.extend_from_slice(&(name.len() as i32).to_le_bytes());
    pak.extend_from_slice(name);
    pak.extend_from_slice(&data_offset.to_le_bytes());
    pak.extend_from_slice(&(comp.len() as u64).to_le_bytes());
    pak.extend_from_slice(&(shader.len() as u64).to_le_bytes());
    pak.extend_from_slice(&1u32.to_le_bytes()); // codec 1 = Zlib
    pak.extend_from_slice(&[0u8; 20]); // sha1
    pak.extend_from_slice(&1u32.to_le_bytes()); // 1 block
    pak.extend_from_slice(&block_start.to_le_bytes());
    pak.extend_from_slice(&block_end.to_le_bytes());
    pak.push(0); // unencrypted
    pak.extend_from_slice(&65536u32.to_le_bytes());
    let index_size = pak.len() as u64 - index_offset;

    // 44-byte v7 footer
    pak.extend_from_slice(&0x5a6f_12e1u32.to_le_bytes());
    pak.extend_from_slice(&7u32.to_le_bytes());
    pak.extend_from_slice(&index_offset.to_le_bytes());
    pak.extend_from_slice(&index_size.to_le_bytes());
    pak.extend_from_slice(&[0u8; 20]); // index sha1

    let mut cursor = std::io::Cursor::new(pak);
    assert!(ShaderScanner::sniff_stream(&mut cursor).unwrap());
    let path = std::env::temp_dir().join(format!("jdx-ue-pak-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    let progress = build_file(&mut scanner, cursor, &path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(progress.programs, 1);
}

#[test]
fn ue_pak_v11_oodle_discovers_ampere_shader() {
    let shader = make_ampere_raw_compute_blob();
    // Uncompressed Oodle Kraken block (`0x4c 0x06` header + raw payload).
    let mut oodle_block = vec![0x4cu8, 0x06];
    oodle_block.extend_from_slice(&shader);

    let mut pak = Vec::new();
    let data_offset = 0u64;
    // FPakEntry header (53B) + block_count (4B) + 1 block (16B) = 73B
    let block_start = 73u64;
    let block_end = block_start + oodle_block.len() as u64;
    pak.extend_from_slice(&[0u8; 53]);
    pak.extend_from_slice(&1u32.to_le_bytes());
    pak.extend_from_slice(&block_start.to_le_bytes());
    pak.extend_from_slice(&block_end.to_le_bytes());
    pak.extend_from_slice(&oodle_block);

    // FullDirectoryIndex: 1 dir ("Engine/"), 1 file ("GlobalShaderCache-Oodle.bin") -> enc_off 0
    let fdi_offset = pak.len() as u64;
    pak.extend_from_slice(&1u32.to_le_bytes());
    let dir = b"Engine/\0";
    pak.extend_from_slice(&(dir.len() as i32).to_le_bytes());
    pak.extend_from_slice(dir);
    pak.extend_from_slice(&1u32.to_le_bytes());
    let fname = b"GlobalShaderCache-Oodle.bin\0";
    pak.extend_from_slice(&(fname.len() as i32).to_le_bytes());
    pak.extend_from_slice(fname);
    pak.extend_from_slice(&0i32.to_le_bytes());
    let fdi_size = pak.len() as u64 - fdi_offset;

    // Primary v11 index
    let index_offset = pak.len() as u64;
    let mount = b"../../../\0";
    pak.extend_from_slice(&(mount.len() as i32).to_le_bytes());
    pak.extend_from_slice(mount);
    pak.extend_from_slice(&1u32.to_le_bytes()); // record_count
    pak.extend_from_slice(&0u64.to_le_bytes()); // path_hash_seed
    pak.extend_from_slice(&0u32.to_le_bytes()); // has_path_hash = 0
    pak.extend_from_slice(&1u32.to_le_bytes()); // has_fdi = 1
    pak.extend_from_slice(&fdi_offset.to_le_bytes());
    pak.extend_from_slice(&fdi_size.to_le_bytes());
    pak.extend_from_slice(&[0u8; 20]); // fdi sha1

    // Encoded FPakEntry: offset32 | usize32 | csize32 | codec=1 | block_count=1 | block_size_bits=32
    let flags: u32 = (1 << 31) | (1 << 30) | (1 << 29) | (1 << 23) | (1 << 6) | 32;
    let mut enc = Vec::new();
    enc.extend_from_slice(&flags.to_le_bytes());
    enc.extend_from_slice(&(data_offset as u32).to_le_bytes());
    enc.extend_from_slice(&(shader.len() as u32).to_le_bytes());
    enc.extend_from_slice(&(oodle_block.len() as u32).to_le_bytes());
    pak.extend_from_slice(&(enc.len() as u32).to_le_bytes());
    pak.extend_from_slice(&enc);
    let index_size = pak.len() as u64 - index_offset;

    // 204-byte v11 footer (magic + version + idx_off + idx_sz + sha1(20) + 5*32B codec names)
    pak.extend_from_slice(&0x5a6f_12e1u32.to_le_bytes());
    pak.extend_from_slice(&11u32.to_le_bytes());
    pak.extend_from_slice(&index_offset.to_le_bytes());
    pak.extend_from_slice(&index_size.to_le_bytes());
    pak.extend_from_slice(&[0u8; 20]);
    let mut codecs = [0u8; 160];
    codecs[..5].copy_from_slice(b"Oodle");
    pak.extend_from_slice(&codecs);

    let cursor = std::io::Cursor::new(pak);
    let path = std::env::temp_dir().join(format!("jdx-ue-oodle-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    let progress = build_file(&mut scanner, cursor, &path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(progress.programs, 1);
}

#[test]
fn ue_shader_map_resource_code_with_len_prefixed_ctrl() {
    // Build a UE-style serialized Ampere compute shader:
    // `[prefix][u32 code_len][code][u32 ctrl_len][ctrl]`.
    let mut code = vec![0u8; 0x100];
    code[0..16].copy_from_slice(&[0x22; 16]);
    code[0x80..0x84].copy_from_slice(b"UE5!");
    let mut ctrl = make_ampere_ctrl(0xf0, 5, 0, 0x80, 0x80, 4, code.len() as u32);
    write_u32(&mut ctrl, 0x58, 8);
    write_u32(&mut ctrl, 0x5c, 8);
    write_u32(&mut ctrl, 0x60, 1);
    let mut entry_payload = vec![0u8; 32];
    entry_payload.extend_from_slice(&(code.len() as u32).to_le_bytes());
    entry_payload.extend_from_slice(&code);
    entry_payload.extend_from_slice(&(ctrl.len() as u32).to_le_bytes());
    entry_payload.extend_from_slice(&ctrl);
    entry_payload.extend_from_slice(&[0u8; 12]);

    // Wrap entry_payload inside an FShaderMapResourceCode table:
    // `[u32 count=1][20B hash][u32 count=1][u32 comp_len][comp_bytes][u32 uncomp_len][u8 freq=5]`.
    let mut gsc = vec![0u8; 16];
    gsc.extend_from_slice(&1u32.to_le_bytes());
    gsc.extend_from_slice(&[0xab; 20]);
    gsc.extend_from_slice(&1u32.to_le_bytes());
    gsc.extend_from_slice(&(entry_payload.len() as u32).to_le_bytes());
    gsc.extend_from_slice(&entry_payload);
    gsc.extend_from_slice(&(entry_payload.len() as u32).to_le_bytes());
    gsc.push(5); // SF_Compute

    // Wrap gsc inside an Oodle-compressed UE Pak v11.
    let mut oodle_block = vec![0x4cu8, 0x06];
    oodle_block.extend_from_slice(&gsc);
    let mut pak = Vec::new();
    let block_start = 73u64;
    let block_end = block_start + oodle_block.len() as u64;
    pak.extend_from_slice(&[0u8; 53]);
    pak.extend_from_slice(&1u32.to_le_bytes());
    pak.extend_from_slice(&block_start.to_le_bytes());
    pak.extend_from_slice(&block_end.to_le_bytes());
    pak.extend_from_slice(&oodle_block);

    let fdi_offset = pak.len() as u64;
    pak.extend_from_slice(&1u32.to_le_bytes());
    let dir = b"Engine/\0";
    pak.extend_from_slice(&(dir.len() as i32).to_le_bytes());
    pak.extend_from_slice(dir);
    pak.extend_from_slice(&1u32.to_le_bytes());
    let fname = b"GlobalShaderCache-Test.bin\0";
    pak.extend_from_slice(&(fname.len() as i32).to_le_bytes());
    pak.extend_from_slice(fname);
    pak.extend_from_slice(&0i32.to_le_bytes());
    let fdi_size = pak.len() as u64 - fdi_offset;

    let index_offset = pak.len() as u64;
    let mount = b"../../../\0";
    pak.extend_from_slice(&(mount.len() as i32).to_le_bytes());
    pak.extend_from_slice(mount);
    pak.extend_from_slice(&1u32.to_le_bytes());
    pak.extend_from_slice(&0u64.to_le_bytes());
    pak.extend_from_slice(&0u32.to_le_bytes());
    pak.extend_from_slice(&1u32.to_le_bytes());
    pak.extend_from_slice(&fdi_offset.to_le_bytes());
    pak.extend_from_slice(&fdi_size.to_le_bytes());
    pak.extend_from_slice(&[0u8; 20]);

    let flags: u32 = (1 << 31) | (1 << 30) | (1 << 29) | (1 << 23) | (1 << 6) | 32;
    let mut enc = Vec::new();
    enc.extend_from_slice(&flags.to_le_bytes());
    enc.extend_from_slice(&0u32.to_le_bytes());
    enc.extend_from_slice(&(gsc.len() as u32).to_le_bytes());
    enc.extend_from_slice(&(oodle_block.len() as u32).to_le_bytes());
    pak.extend_from_slice(&(enc.len() as u32).to_le_bytes());
    pak.extend_from_slice(&enc);
    let index_size = pak.len() as u64 - index_offset;

    pak.extend_from_slice(&0x5a6f_12e1u32.to_le_bytes());
    pak.extend_from_slice(&11u32.to_le_bytes());
    pak.extend_from_slice(&index_offset.to_le_bytes());
    pak.extend_from_slice(&index_size.to_le_bytes());
    pak.extend_from_slice(&[0u8; 20]);
    let mut codecs = [0u8; 160];
    codecs[..5].copy_from_slice(b"Oodle");
    pak.extend_from_slice(&codecs);

    let cursor = std::io::Cursor::new(pak);
    let path = std::env::temp_dir().join(format!("jdx-ue-smrc-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut scanner = ShaderScanner::new(ScanLimits::default());
    let progress = build_file(&mut scanner, cursor, &path);
    assert_eq!(progress.programs, 1);
    let mut file = StaticProgramFile::open(&path).unwrap();
    let program = file.read_program(0).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(matches!(
        program,
        StaticProgram::Compute {
            isa: ShaderIsa::Ampere,
            stage,
            state,
            ..
        } if stage.code.len() == 0x80
            && stage.code[..16] == [0x22; 16]
            && stage.cb1.as_ref() == b"UE5!"
            && state.local_size == [8, 8, 1]
    ));
}
