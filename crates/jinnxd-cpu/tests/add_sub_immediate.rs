#[test]
fn decoded_operands_are_available_without_evaluating_state() {
    use jinnxd_cpu::a64::{AddSubImmediate, Operation, Width};
    let op = AddSubImmediate::decode(0xd17f_ffdd).unwrap(); // SUB X29, X30, #4095, LSL #12
    assert_eq!(op.width(), Width::X64);
    assert_eq!(op.operation(), Operation::Subtract);
    assert!(!op.sets_flags());
    assert_eq!(op.source(), 30);
    assert_eq!(op.destination(), 29);
    assert_eq!(op.immediate(), 0xfff000);
}
