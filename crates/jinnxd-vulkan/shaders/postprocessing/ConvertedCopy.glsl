// Filtered copy of the host driver's image operations: scales `source` to the size of
// `destination` with bilinear filtering and converts between linear light and its square roots.
#version 430 core
layout (local_size_x = 8, local_size_y = 8) in;
layout (binding = 0) uniform parameters {
    // Nonzero when `source` holds linear light; zero when it holds square roots of linear light.
    uint linearSource;
    // Nonzero when `destination` holds linear light; zero when it holds square roots of it.
    uint linearDestination;
};
layout (binding = 1) uniform sampler2D source;
layout (binding = 2) uniform writeonly image2D destination;

void main() {
    ivec2 size = imageSize(destination);
    ivec2 position = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(position, size))) {
        return;
    }
    vec4 color = textureLod(source, (vec2(position) + 0.5) / vec2(size), 0.0);
    if (linearSource == 0u && linearDestination != 0u) {
        color.rgb *= color.rgb;
    } else if (linearSource != 0u && linearDestination == 0u) {
        color.rgb = sqrt(max(color.rgb, 0.0));
    }
    imageStore(destination, position, color);
}
