use super::compiler::encoding::{self, R11, RAX, Size};
use super::{NativeAssembler, offset_of, register_offset};
use crate::a64::{A64State, TlsRead};

pub(super) fn emit(asm: &mut NativeAssembler, instruction: TlsRead) {
    if instruction.destination != 31 {
        let source = super::compiler::layout::registers(offset_of!(A64State, tpidrro_el0));
        let destination = register_offset(instruction.destination);
        encoding::load(asm, Size::Qword, RAX, R11, source);
        encoding::store(asm, Size::Qword, R11, destination, RAX);
    }
}
