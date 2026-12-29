// A random value from 0 to 1 for each cell. Whole numbers keep it exact at
// any distance.
float hash(ivec2 cell) {
    uvec2 q = uvec2(cell) * uvec2(1597334673u, 3812015801u);
    uint n = (q.x ^ q.y) * 1597334673u;
    n ^= n >> 15;
    return float(n) * (1.0 / 4294967295.0);
}
float noise(vec2 p) {
    ivec2 cell = ivec2(floor(p));
    vec2 f = fract(p);
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(hash(cell), hash(cell + ivec2(1, 0)), f.x),
               mix(hash(cell + ivec2(0, 1)), hash(cell + ivec2(1, 1)), f.x), f.y);
}
// Noise with `count` octaves of finer detail; its mean is near 0.5.
float octaves(vec2 p, int count) {
    float sum = 0.0, weight = 0.5;
    for (int i = 0; i < count; i++) {
        sum += weight * noise(p);
        p = mat2(1.6, 1.2, -1.2, 1.6) * p + 3.7;
        weight *= 0.5;
    }
    return sum;
}
