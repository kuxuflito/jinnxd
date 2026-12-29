//! Ordered mutable-home operations for the baseline graph builder.
use super::{Builder, Home};
use crate::a64::A64State;
use regalloc2::VReg;

#[derive(Clone)]
pub(in crate::x86_64::compiler) enum LocalOperation {
    Read {
        home: Home,
        value: VReg,
        context: VReg,
    },
    Write {
        home: Home,
        value: VReg,
    },
    Synchronize {
        home: Option<Home>,
        context: VReg,
    },
    Snapshot {
        context: VReg,
    },
    Known {
        home: Home,
        value: VReg,
    },
    Invalidate(Invalidation),
}

#[derive(Clone)]
pub(in crate::x86_64::compiler) struct LocalEvent {
    pub point: usize,
    pub operation: LocalOperation,
}

impl Builder {
    pub fn with_locals(values: usize, abi: super::super::super::Abi, input: (Home, VReg)) -> Self {
        let mut builder = Self::new_for_abi(abi);
        builder.ir.values = values;
        builder.native_fp_mode = true;
        match input {
            (Home::Context, value) => builder.context = Some(value),
            _ => unreachable!("graph entry input"),
        }
        builder.local_events = Some(Vec::new());
        builder
    }

    pub(super) fn local_event(&mut self, operation: LocalOperation) {
        if let Some(events) = &mut self.local_events {
            events.push(LocalEvent {
                point: self.ir.nodes.len(),
                operation,
            });
        }
    }

    pub(super) fn local_read(&mut self, home: Home) -> Option<VReg> {
        self.local_events.as_ref()?;
        let context = self.context();
        let value = if home.class() == regalloc2::RegClass::Float {
            self.ir.vector_value()
        } else {
            self.ir.value()
        };
        self.local_event(LocalOperation::Read {
            home,
            value,
            context,
        });
        Some(value)
    }

    pub(super) fn local_write(&mut self, home: Home, value: VReg) {
        self.local_event(LocalOperation::Write { home, value });
    }

    pub(super) fn local_synchronize(&mut self, home: Option<Home>) -> bool {
        if self.local_events.is_none() {
            return false;
        }
        let context = self.context();
        self.local_event(LocalOperation::Synchronize { home, context });
        true
    }
}

#[derive(Clone, Copy)]
pub(in crate::x86_64::compiler) enum Invalidation {
    Scalar(i32),
    Vector(i32),
    Banks {
        general: bool,
        vectors: bool,
        flags: bool,
    },
    All,
}
impl Invalidation {
    pub fn affects(self, home: Home) -> bool {
        match self {
            Self::All => true,
            Self::Scalar(offset) => home == Builder::scalar_home(offset),
            Self::Vector(offset) => {
                home == Home::Vector(offset)
                    || home == Home::Scalar(offset)
                    || home == Home::Scalar(offset + 8)
            }
            Self::Banks {
                general,
                vectors,
                flags,
            } => match home {
                Home::Nzcv => flags,
                Home::Vector(_) => vectors,
                Home::Scalar(offset) if offset == super::super::a32::it_offset() => false,
                Home::Scalar(offset) if offset == Builder::flags_offset() => flags,
                Home::Scalar(offset) => {
                    let start = crate::x86_64::compiler::layout::registers(std::mem::offset_of!(
                        A64State, v
                    ));
                    if (start..start + 512).contains(&offset) {
                        vectors
                    } else {
                        general
                    }
                }
                Home::Context => false,
            },
        }
    }
}

impl Builder {
    pub fn merge_local(&mut self, home: Home) {
        let source = if let Home::Scalar(offset) = home {
            Self::scalar_home(offset)
        } else {
            home
        };
        let value = self.local_read(source).unwrap();
        match home {
            Home::Scalar(offset) => {
                if let Some(vector) = Self::scalar_vector_offset(offset) {
                    self.vectors.remove(&vector);
                    self.dirty_vectors.remove(&vector);
                }
                self.homes.insert(offset, value);
                self.dirty.insert(offset, value);
            }
            Home::Vector(offset) => {
                for half in [offset, offset + 8] {
                    self.homes.remove(&half);
                    self.dirty.remove(&half);
                }
                self.vectors.insert(offset, value);
                self.dirty_vectors.insert(offset, value);
            }
            _ => unreachable!(),
        }
    }
}
