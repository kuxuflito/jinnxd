use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

use crate::{AlphaTest, GraphicsState, Stage, spirv::compile_graphics};
use rspirv::{dr::Operand, spirv::ExecutionMode};

/// Whether the fragment stage writing `R0` to color target 0 under `state` declares
/// `EarlyFragmentTests`.
fn declares_early_tests(state: GraphicsState) -> bool {
    let fragment = [capture::mov(0, 1f32.to_bits()), capture::EXIT];
    let input = capture::group(
        system::host(32),
        capture::stage(Stage::Vertex, &[capture::EXIT], capture::state(), 0, 0),
        capture::stage(Stage::Fragment, &fragment, state, 1, 0),
    );
    let program = compile_graphics(&input).unwrap();
    let module = rspirv::dr::load_words(program.stages()[1].words()).unwrap();
    let mode = Operand::ExecutionMode(ExecutionMode::EarlyFragmentTests);
    module
        .execution_modes
        .iter()
        .any(|op| op.operands[1] == mode)
}

#[test]
fn fragment_tests_run_early_only_without_late_effects() {
    assert!(declares_early_tests(capture::state()));
    let mut discarding = capture::state();
    discarding.alpha_test = AlphaTest::Never;
    assert!(!declares_early_tests(discarding));
    let mut covered = capture::state();
    covered.alpha_to_coverage = true;
    assert!(!declares_early_tests(covered));
}
