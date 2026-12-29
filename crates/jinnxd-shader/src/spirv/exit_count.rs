//! The workgroup's count of exited invocations, which a loop holding a
//! workgroup barrier and a divergent exit compares with the workgroup's size
//! at the start of each iteration; see [`super::exited_invocations`].
use super::*;

impl Emitter {
    /// The workgroup variable that counts exited invocations, declared on
    /// first use. Functions are being emitted then, so the declaration goes
    /// to the module's globals directly, before entry points that list every
    /// global variable list them.
    fn exit_count(&mut self) -> u32 {
        if let Some(variable) = self.exit_count {
            return variable;
        }
        let class = spv::StorageClass::Workgroup;
        let pointer = self.b.type_pointer(None, class, self.uint);
        let variable = self.b.id();
        self.b
            .module_mut()
            .types_global_values
            .push(rspirv::dr::Instruction::new(
                spv::Op::Variable,
                Some(pointer),
                Some(variable),
                vec![Operand::StorageClass(class)],
            ));
        self.exit_count = Some(variable);
        variable
    }

    /// Each invocation's view of the count is ordered by the workgroup
    /// barriers around it, so the atomics themselves are relaxed.
    fn exit_count_scope(&mut self) -> (u32, u32) {
        let scope = self.constant(spv::Scope::Workgroup as u32);
        let relaxed = self.constant(spv::MemorySemantics::empty().bits());
        (scope, relaxed)
    }

    pub(super) fn reset_exit_count(&mut self) {
        let variable = self.exit_count();
        let (scope, relaxed) = self.exit_count_scope();
        let zero = self.constant(0);
        self.b.atomic_store(variable, scope, relaxed, zero).unwrap();
        self.workgroup_barrier();
    }

    pub(super) fn count_exit(&mut self) {
        let variable = self.exit_count();
        let (scope, relaxed) = self.exit_count_scope();
        self.b
            .atomic_i_increment(self.uint, None, variable, scope, relaxed)
            .unwrap();
    }

    /// Reads the count between two workgroup barriers, so every invocation
    /// reads the same count and none counts an exit before all have read it.
    pub(super) fn all_exited(&mut self, invocations: u32) -> u32 {
        let variable = self.exit_count();
        let (scope, relaxed) = self.exit_count_scope();
        self.workgroup_barrier();
        let count = self
            .b
            .atomic_load(self.uint, None, variable, scope, relaxed)
            .unwrap();
        let invocations = self.constant(invocations);
        let all = self
            .b
            .i_equal(self.boolean, None, count, invocations)
            .unwrap();
        self.known_types.insert(all, self.boolean);
        self.workgroup_barrier();
        all
    }
}
