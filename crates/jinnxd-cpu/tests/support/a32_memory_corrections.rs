/// Categories where jinnxd departs from the recording to follow the architecture. The recorded rows
/// stay unchanged; these are checked against Unicorn outside the build instead.
pub fn corrected_policy(thumb: bool, word: u32, big_endian: bool) -> bool {
    if big_endian {
        return true;
    }
    let raw = if thumb { word.rotate_left(16) } else { word };
    let raw = if thumb && raw >> 24 == 0xf9 {
        raw ^ 0x0d000000
    } else {
        raw
    };
    let structure = raw & 0x0f000000 == 0x04000000 && raw & (1 << 23) != 0;
    let byte_lane_spacing =
        structure && (raw >> 10) & 3 == 0 && (raw >> 8) & 3 != 0 && raw & 16 != 0;
    let vld4_word_replication = structure && raw & 0x0fd0 == 0x0fd0;
    let vldr_literal = raw & 0x0f3f0e00 == 0x0d1f0a00;
    byte_lane_spacing || vld4_word_replication || vldr_literal
}
