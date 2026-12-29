// Native/semantic strategy checks over retained FP inputs. Independent CPU
// correctness gates use hardware captures and live Unicorn, not this helper.
use jinnxd_cpu::{
    a64::Nzcv,
    guest::{DecodedInstruction, ExecutionMode, GuestState, SemanticOptions, SystemRegisters},
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};
fn hex(value: &str) -> u64 {
    u64::from_str_radix(value, 16).unwrap()
}
fn input(f: &[&str]) -> GuestState {
    let mut state = GuestState {
        pc: 0x1002,
        mode: match f[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        },
        ..Default::default()
    };
    let x: Vec<_> = f[3].split(',').map(hex).collect();
    let v: Vec<_> = f[4].split(',').map(hex).collect();
    state.registers.x.copy_from_slice(&x[..31]);
    state.registers.sp = x[31];
    state.registers.v = std::array::from_fn(|i| [v[i * 2], v[i * 2 + 1]]);
    let pstate = hex(f[2]) as u32;
    state.registers.set_nzcv(Nzcv::from_bits(pstate));
    state.a32.q = pstate & (1 << 27) != 0;
    state.a32.ge = ((pstate >> 16) & 15) as u8;
    state.a32.big_endian = pstate & 512 != 0;
    state.a32.fp_nzcv = Nzcv::from_bits(hex(f[7]) as u32);
    state.registers.set_fpcr(hex(f[5]) as u32);
    state.registers.fpsr = hex(f[6]) as u32;
    state
}

pub fn pair_add_architecture(data: &str, options: SemanticOptions) {
    let outputs = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-floating-pair-add-unicorn-deltas.tsv"
    ))
    .unwrap();
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 39).unwrap();
    let mut measured = 0;
    let mut gaps = 0;
    for (index, (row, output)) in data.lines().zip(outputs.lines()).enumerate() {
        let f: Vec<_> = row.split('\t').collect();
        let out: Vec<_> = output.split('\t').collect();
        if out[6] != "-" {
            gaps += 1;
            continue;
        }
        let initial = input(&f);
        let mut expected = initial.clone();
        for patch in out[0].split(',').filter(|v| *v != "-") {
            let (index, bits) = patch.split_once(':').unwrap();
            let index: usize = index.parse().unwrap();
            expected.registers.v[index / 2][index % 2] = hex(bits);
        }
        // The Unicorn replay starts at 0x1000; the recorded inputs use 0x1002.
        expected.pc = initial.pc + hex(out[1]) - 0x1000;
        expected
            .registers
            .set_nzcv(Nzcv::from_bits(hex(out[2]) as u32));
        expected.registers.set_fpcr(hex(out[3]) as u32);
        expected.registers.fpsr = hex(out[4]) as u32;
        expected.a32.fp_nzcv = Nzcv::from_bits(hex(out[5]) as u32);
        let mut actual = initial;
        DecodedInstruction::decode_with_options(actual.mode, hex(f[1]) as u32, options)
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(
            actual, expected,
            "pair-add architecture {index}/{options:?}"
        );
        measured += 1;
    }
    assert_eq!((measured, gaps), (2688, 384));
}
