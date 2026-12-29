vec3 to_linear(vec3 v) {
    return mix(v / 12.92, pow((v + 0.055) / 1.055, vec3(2.4)), greaterThan(v, vec3(0.04045)));
}
// Triangular-PDF Interleaved Gradient Noise dither spanning [-1, 1] sRGB LSBs
// to prevent banding when a dark slope quantizes to 8-bit output.
float dither_lsb(vec2 pos) {
    float u = fract(52.9829189 * fract(dot(pos, vec2(0.06711056, 0.00583715))));
    return (u < 0.5 ? sqrt(2.0 * u) - 1.0 : 1.0 - sqrt(2.0 - 2.0 * u)) / 255.0;
}
