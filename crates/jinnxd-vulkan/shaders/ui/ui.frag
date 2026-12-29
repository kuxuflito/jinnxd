#version 450
layout(location=0) in vec4 vertex_color;
layout(location=1) in vec2 uv;
layout(location=0) out vec4 color;
layout(set=0,binding=0) uniform sampler2D image;
layout(push_constant) uniform Parameters { mat4 transform; vec2 translation; vec2 extent; vec4 target; vec4 effects; } p;
vec3 linear_rgb(vec3 encoded) {
    return mix(pow((encoded + 0.055) / 1.055, vec3(2.4)), encoded / 12.92, lessThanEqual(encoded, vec3(0.04045)));
}
void main() {
    vec4 sampled;
    if (p.target.y > 0.0) {
        vec2 step_uv = p.target.zw / vec2(textureSize(image, 0));
        float sigma = p.target.y;
        float inv_two_sigma2 = 0.5 / (sigma * sigma);
        int radius = int(ceil(3.0 * sigma));
        vec4 sum = textureLod(image, uv, 0.0);
        float total = 1.0;
        // Pair adjacent integer taps into single hardware bilinear samples.
        for (int i = 1; i <= radius; i += 2) {
            float w0 = exp(-float(i * i) * inv_two_sigma2);
            if (i + 1 <= radius) {
                float w1 = exp(-float((i + 1) * (i + 1)) * inv_two_sigma2);
                float w = w0 + w1;
                vec2 offset = (float(i) + w1 / w) * step_uv;
                sum += (textureLod(image, uv + offset, 0.0) + textureLod(image, uv - offset, 0.0)) * w;
                total += 2.0 * w;
            } else {
                vec2 offset = float(i) * step_uv;
                sum += (textureLod(image, uv + offset, 0.0) + textureLod(image, uv - offset, 0.0)) * w0;
                total += 2.0 * w0;
            }
        }
        sampled = sum / total;
    } else {
        sampled = texture(image, uv);
    }
    vec4 premultiplied = sampled * vertex_color;
    // sRGB attachments encode after blending. Unpremultiply before decoding
    // because decoding premultiplied channel bytes darkens translucent edges.
    if (p.effects.x == 0.0 && p.target.x != 0.0 && premultiplied.a > 0.0)
        premultiplied.rgb = linear_rgb(clamp(premultiplied.rgb / premultiplied.a, 0.0, 1.0)) * premultiplied.a;
    color = premultiplied;
}
