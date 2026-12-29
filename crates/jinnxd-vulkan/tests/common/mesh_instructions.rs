// Ampere instructions and headers shared by the host driver and shader tests.
pub const SCHEDULE: u64 = 0x000f_e200_0000_0000;
pub const EXIT: [u64; 2] = [0x794d, 0x000f_ea00_0380_0000];
/// Stage buffer access controls: `.32`, the attribute region and `.O`.
pub const WORD: u64 = 1 << 11;
pub const ATTRIBUTES: u64 = 3 << 12;
const OUTPUT: u64 = 1 << 15;
/// The program header types of a task program and of a mesh program with
/// and without one.
pub const TASK_HEADER: u64 = (4 << 5) | (1 << 10) | 1;
pub const MESH_HEADER: u64 = (4 << 5) | (3 << 10) | 1;
/// Header word 6 of a mesh program whose output map enables the position.
pub const POSITION_OUTPUTS: u64 = 0xf0 << 40;

/// `IMAD.MOV.U32 Rd, RZ, RZ, value`.
pub fn mov(register: u64, value: u32) -> [u64; 2] {
    [
        (u64::from(value) << 32) | 0xff00_7424 | (register << 16),
        SCHEDULE | 0x078e_00ff,
    ]
}

/// `ISBEWR [RZ + offset], Rdata` with `controls`.
pub fn write(offset: u64, data: u64, controls: u64) -> [u64; 2] {
    [
        0x7927 | (0xff << 24) | (data << 32) | (offset << 40),
        SCHEDULE | OUTPUT | controls,
    ]
}

/// A mesh stage that covers the viewport with one triangle.
pub fn triangle() -> Vec<[u64; 2]> {
    // R0..R3 hold -1, 3, 0 and 1; vertex v's component c is word v + 32c.
    let positions: [[u64; 4]; 3] = [[0, 0, 2, 3], [1, 0, 2, 3], [0, 1, 2, 3]];
    let mut code = vec![
        mov(0, (-1f32).to_bits()),
        mov(1, 3f32.to_bits()),
        mov(2, 0),
        mov(3, 1f32.to_bits()),
    ];
    for (vertex, components) in positions.iter().enumerate() {
        for (component, &register) in components.iter().enumerate() {
            let word = vertex as u64 + 32 * component as u64;
            code.push(write(4 * word, register, WORD | ATTRIBUTES));
        }
    }
    // One primitive, with vertex indices 0, 1 and 2 at map bytes 4 to 6.
    code.extend([
        mov(4, 1),
        write(3, 4, WORD),
        write(4, 2, 0),
        write(5, 4, 0),
        mov(4, 2),
        write(6, 4, 0),
        EXIT,
    ]);
    code
}

/// A fragment stage that exports opaque red.
pub fn red() -> [[u64; 2]; 5] {
    [
        mov(0, 1f32.to_bits()),
        mov(1, 0),
        mov(2, 0),
        mov(3, 1f32.to_bits()),
        EXIT,
    ]
}
