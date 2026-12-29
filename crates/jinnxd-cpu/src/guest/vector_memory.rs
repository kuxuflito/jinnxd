use super::{ExecutionMode, GuestState, SemanticFault, decode::Entry};
use jinnxd_memory::GuestMemory;

#[derive(Clone, Copy, Debug)]
pub(crate) enum VectorMemory {
    A64Structure {
        rn: u8,
        rm: u8,
        rt: u8,
        size: u8,
        reps: u8,
        count: u8,
        elements: u8,
        index: u8,
        replicate: bool,
        multiple: bool,
        quad: bool,
        writeback: bool,
        load: bool,
    },
    A32Immediate {
        rn: u8,
        vd: u8,
        size: u8,
        offset: i32,
        load: bool,
    },
    A32Multiple {
        rn: u8,
        first: u8,
        double: bool,
        count: u8,
        offset: i32,
        post: i32,
        load: bool,
    },
    A32Structure {
        rn: u8,
        rm: u8,
        vd: u8,
        size: u8,
        increment: u8,
        count: u8,
        regs: u8,
        elements: u8,
        index: u8,
        replicate: bool,
        single: bool,
        load: bool,
    },
}
impl VectorMemory {
    pub(super) fn writes_pc(self) -> bool {
        matches!(self, Self::A32Multiple { rn: 15, post, .. } if post != 0)
            || matches!(self, Self::A32Structure { rn: 15, rm, .. } if rm != 15)
    }

    pub(super) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<Self> {
        if mode == ExecutionMode::A64 {
            let multiple = match entry.factory {
                "OpCodeSimdMemMs" => true,
                "OpCodeSimdMemSs" => false,
                _ => return None,
            };
            let (size, reps, count, index, replicate) = if multiple {
                let (reps, count) = match (word >> 12) & 15 {
                    0 => (1, 4),
                    2 => (4, 1),
                    4 => (1, 3),
                    6 => (3, 1),
                    7 => (1, 1),
                    8 => (1, 2),
                    10 => (2, 1),
                    _ => unreachable!("validated structure opcode"),
                };
                (((word >> 10) & 3) as u8, reps, count, 0, false)
            } else {
                let size = ((word >> 10) & 3) as u8;
                let s = ((word >> 12) & 1) as u8;
                let quad = ((word >> 30) & 1) as u8;
                let mut index = (quad << 3) | (s << 2) | size;
                let mut scale = ((word >> 14) & 3) as u8;
                let replicate = scale == 3;
                match scale {
                    1 => index >>= 1,
                    2 if size & 1 != 0 => {
                        index >>= 3;
                        scale = 3
                    }
                    2 => index >>= 2,
                    3 => scale = size,
                    _ => {}
                }
                (
                    scale,
                    1,
                    ((((word >> 12) & 2) | ((word >> 21) & 1)) + 1) as u8,
                    index,
                    replicate,
                )
            };
            let quad = word & (1 << 30) != 0;
            return Some(Self::A64Structure {
                rn: ((word >> 5) & 31) as u8,
                rm: ((word >> 16) & 31) as u8,
                rt: (word & 31) as u8,
                size,
                reps,
                count,
                elements: (if quad { 16 } else { 8 }) >> size,
                index,
                replicate,
                multiple,
                quad,
                writeback: word & (1 << 23) != 0,
                load: word & (1 << 22) != 0,
            });
        }
        let rn = ((word >> 16) & 15) as u8;
        let load = entry.name.starts_with("Vl");
        match entry.factory {
            "OpCode32SimdMemImm" => {
                let size = ((word >> 8) & 3) as u8;
                let vd = if size == 3 {
                    (((word >> 18) & 16) | ((word >> 12) & 15)) as u8
                } else {
                    (((word >> 22) & 1) | ((word >> 11) & 30)) as u8
                };
                let offset = ((word & 255) << if size == 1 { 1 } else { 2 }) as i32;
                Some(Self::A32Immediate {
                    rn,
                    vd,
                    size,
                    offset: if word & (1 << 23) != 0 {
                        offset
                    } else {
                        -offset
                    },
                    load,
                })
            }
            "OpCode32SimdMemMult" => {
                let double = word & 256 != 0;
                let vd = if double {
                    (((word >> 18) & 16) | ((word >> 12) & 15)) as u8
                } else {
                    (((word >> 22) & 1) | ((word >> 11) & 30)) as u8
                };
                let count = (word & 255) as u8;
                let post = if word & (1 << 23) != 0 {
                    i32::from(count) * 4
                } else {
                    -i32::from(count) * 4
                };
                Some(Self::A32Multiple {
                    rn,
                    first: if double { vd * 2 } else { vd },
                    double,
                    count,
                    offset: if post < 0 { post } else { 0 },
                    post: if word & (1 << 21) != 0 { post } else { 0 },
                    load,
                })
            }
            "OpCode32SimdMemSingle" | "OpCode32SimdMemPair" => {
                let vd = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
                let rm = (word & 15) as u8;
                let single = entry.factory == "OpCode32SimdMemSingle";
                let count = entry.name.as_bytes()[3] - b'0';
                let (size, increment, regs, elements, index, replicate) = if single {
                    let size = ((word >> 10) & 3) as u8;
                    let align = ((word >> 4) & 15) as u8;
                    if size == 3 {
                        (
                            if count == 4 && word & 0xd0 == 0xd0 {
                                2 // VLD4 size=11,a=1 encodes aligned 32-bit replication.
                            } else {
                                ((word >> 6) & 3) as u8
                            },
                            ((word >> 5) & 1) as u8 + 1,
                            1,
                            1,
                            0,
                            true,
                        )
                    } else {
                        (
                            size,
                            if size != 0 && (align >> size) & 1 != 0 {
                                2
                            } else {
                                1
                            },
                            1,
                            1,
                            align >> (1 + size),
                            false,
                        )
                    }
                } else {
                    let size = ((word >> 6) & 3) as u8;
                    let code = ((word >> 8) & 15) as usize;
                    (
                        size,
                        ((word >> 8) & 1) as u8 + 1,
                        [1, 1, 4, 2, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 1, 1][code],
                        8 >> size,
                        0,
                        false,
                    )
                };
                Some(Self::A32Structure {
                    rn,
                    rm,
                    vd,
                    size,
                    increment,
                    count,
                    regs,
                    elements,
                    index,
                    replicate,
                    single,
                    load,
                })
            }
            _ => None,
        }
    }
    pub(super) fn execute(
        self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
    ) -> Result<Option<u64>, SemanticFault> {
        let pc = state.pc;
        let mut access = Access { state, memory };
        match self {
            Self::A64Structure {
                rn,
                rm,
                rt,
                size,
                reps,
                count,
                elements,
                index,
                replicate,
                multiple,
                quad,
                writeback,
                load,
            } => {
                let n = access.integer64(rn, true);
                let mut offset = 0;
                for rep in 0..reps {
                    for elem in 0..if multiple { elements } else { 1 } {
                        for part in 0..count {
                            let register = (rt + rep + part) & 31;
                            let address = n.wrapping_add(offset);
                            if replicate {
                                for lane in 0..elements {
                                    access.transfer(address, register, lane, size, true)?;
                                }
                                if !quad {
                                    access.state.registers.v[usize::from(register)][1] = 0;
                                }
                            } else {
                                access.transfer(
                                    address,
                                    register,
                                    if multiple { elem } else { index },
                                    size,
                                    load,
                                )?;
                                if load && multiple && !quad && elem + 1 == elements {
                                    access.state.registers.v[usize::from(register)][1] = 0;
                                }
                            }
                            offset += 1u64 << size;
                        }
                    }
                }
                if writeback {
                    let value = n.wrapping_add(if rm == 31 {
                        offset
                    } else {
                        access.integer64(rm, false)
                    });
                    if rn == 31 {
                        access.state.registers.sp = value;
                    } else {
                        access.state.registers.x[usize::from(rn)] = value;
                    }
                }
            }
            Self::A32Immediate {
                rn,
                vd,
                size,
                offset,
                load,
            } => {
                let base = access.state.read_r(rn);
                let base = if load && rn == 15 { base & !3 } else { base };
                let address = base.wrapping_add_signed(offset);
                if size == 3 {
                    access.double32(u64::from(address), vd, load)?;
                } else {
                    access.transfer(
                        u64::from(address),
                        vd / 4,
                        (vd & 3) << (2 - size),
                        size,
                        load,
                    )?;
                }
            }
            Self::A32Multiple {
                rn,
                first,
                double,
                count,
                offset,
                post,
                load,
            } => {
                let n = access.state.read_r(rn);
                let base = n.wrapping_add_signed(offset);
                // The unpredictable PC base with writeback writes PC and exits before any transfer,
                // matching the recorded runs.
                if post != 0 && rn == 15 {
                    access.state.write_r(rn, n.wrapping_add_signed(post));
                    return Ok(Some(access.state.pc));
                }
                for item in (0..count).step_by(if double { 2 } else { 1 }) {
                    let register = first + item;
                    let address = u64::from(base.wrapping_add(u32::from(item) * 4));
                    if double {
                        access.double32(address, register / 2, load)?;
                    } else {
                        access.transfer(address, register / 4, register & 3, 2, load)?;
                    }
                }
                if post != 0 && rn != 15 {
                    access.state.write_r(rn, n.wrapping_add_signed(post));
                }
            }
            Self::A32Structure {
                rn,
                rm,
                vd,
                size,
                increment,
                count,
                regs,
                elements,
                index,
                replicate,
                single,
                load,
            } => {
                let n = access.state.read_r(rn);
                let mut offset = 0u32;
                for reg in 0..regs {
                    if load
                        && !single
                        && count == 1
                        && (matches!(size, 0 | 3) || !access.state.a32.big_endian)
                    {
                        access.load_double_elements(
                            u64::from(n.wrapping_add(offset)),
                            vd + reg,
                            size,
                        )?;
                        offset += 8;
                        continue;
                    }
                    for elem in 0..elements {
                        for part in 0..count {
                            let d =
                                vd + reg + part * if count > 1 || single { increment } else { 1 };
                            let address = u64::from(n.wrapping_add(offset));
                            if size == 3 {
                                access.double32(address, d, load)?;
                            } else if replicate {
                                let repeats = if count > 1 { 1 } else { increment };
                                for register in d..d + repeats {
                                    for lane in 0..8 >> size {
                                        access.transfer(
                                            address,
                                            register / 2,
                                            ((register & 1) << (3 - size)) + lane,
                                            size,
                                            true,
                                        )?;
                                    }
                                }
                            } else {
                                access.transfer(
                                    address,
                                    d / 2,
                                    ((d & 1) << (3 - size)) + if single { index } else { elem },
                                    size,
                                    load,
                                )?;
                            }
                            offset += 1u32 << size;
                        }
                    }
                }
                if rm != 15 {
                    access.state.write_r(
                        rn,
                        n.wrapping_add(if rm == 13 {
                            u32::from(count)
                                * if single {
                                    1u32 << size
                                } else {
                                    8 * u32::from(regs)
                                }
                        } else {
                            access.state.read_r(rm)
                        }),
                    );
                }
            }
        }
        Ok((access.state.pc != pc).then_some(access.state.pc))
    }
}

struct Access<'a> {
    state: &'a mut GuestState,
    memory: &'a dyn GuestMemory,
}

impl Access<'_> {
    fn integer64(&self, register: u8, stack: bool) -> u64 {
        if register == 31 {
            if stack { self.state.registers.sp } else { 0 }
        } else {
            self.state.registers.x[usize::from(register)]
        }
    }
    fn transfer(
        &mut self,
        address: u64,
        register: u8,
        index: u8,
        size: u8,
        load: bool,
    ) -> Result<(), SemanticFault> {
        let bits = 8u32 << size;
        let shift = u32::from(index) * bits;
        let vector = self.state.registers.v[usize::from(register)];
        let vector = u128::from(vector[0]) | (u128::from(vector[1]) << 64);
        let mask = if bits == 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        };
        let mut bytes = ((vector >> shift) & mask).to_le_bytes();
        self.element(address, size, load, &mut bytes)?;
        if load {
            let value = (u128::from_le_bytes(bytes) & mask) << shift;
            let result = (vector & !(mask << shift)) | value;
            self.state.registers.v[usize::from(register)] = [result as u64, (result >> 64) as u64];
        }
        Ok(())
    }
    fn element(
        &mut self,
        address: u64,
        size: u8,
        load: bool,
        bytes: &mut [u8; 16],
    ) -> Result<(), SemanticFault> {
        let width = 1u8 << size;
        let big_endian = self.state.mode != ExecutionMode::A64 && self.state.a32.big_endian;
        if !load && big_endian {
            bytes[..usize::from(width)].reverse();
        }
        let result = if load {
            self.memory.read(address, &mut bytes[..usize::from(width)])
        } else {
            self.memory.write(address, &bytes[..usize::from(width)])
        };
        result.map_err(|error| {
            SemanticFault::memory_access(self.memory, address, width, !load, error)
        })?;
        if load && big_endian {
            bytes[..usize::from(width)].reverse();
        }
        Ok(())
    }
    fn load_double_elements(
        &mut self,
        address: u64,
        register: u8,
        size: u8,
    ) -> Result<(), SemanticFault> {
        if size == 3 {
            return self.double32(address, register, true);
        }
        let mut value = 0u64;
        for lane in 0..8u8 >> size {
            let mut bytes = [0; 16];
            self.element(
                u64::from((address as u32).wrapping_add(u32::from(lane) << size)),
                size,
                true,
                &mut bytes,
            )?;
            value |= (u128::from_le_bytes(bytes) as u64) << (u32::from(lane) * (8u32 << size));
        }
        self.state.registers.v[usize::from(register / 2)][usize::from(register & 1)] = value;
        Ok(())
    }
    fn double32(&mut self, address: u64, register: u8, load: bool) -> Result<(), SemanticFault> {
        if load {
            let mut first = [0; 16];
            let mut second = [0; 16];
            self.element(address, 2, true, &mut first)?;
            self.element(
                u64::from((address as u32).wrapping_add(4)),
                2,
                true,
                &mut second,
            )?;
            let first = u128::from_le_bytes(first) as u64;
            let second = u128::from_le_bytes(second) as u64;
            let value = if self.state.a32.big_endian {
                (first << 32) | second
            } else {
                first | (second << 32)
            };
            self.state.registers.v[usize::from(register / 2)][usize::from(register & 1)] = value;
            return Ok(());
        }
        let lane = (register & 1) * 2;
        let endian = u8::from(self.state.a32.big_endian);
        self.transfer(address, register / 2, lane + endian, 2, load)?;
        self.transfer(
            u64::from((address as u32).wrapping_add(4)),
            register / 2,
            lane + (endian ^ 1),
            2,
            load,
        )
    }
}
