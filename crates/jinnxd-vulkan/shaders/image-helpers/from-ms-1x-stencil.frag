#version 450 core

// Native 1x host adapter: source sample index is zero; requested tile coordinates stay unchanged.

#extension GL_ARB_shader_stencil_export : require

layout (std140, binding = 0) uniform sample_counts_log2_in
{
    ivec4 sample_counts_log2;
};

layout (set = 2, binding = 0) uniform usampler2D srcMS;

void main()
{
    uvec2 coords = uvec2(gl_FragCoord.xy);

    ivec2 shiftedCoords = ivec2(int(coords.x) >> sample_counts_log2.x, int(coords.y) >> sample_counts_log2.y);

    gl_FragStencilRefARB = int(texelFetch(srcMS, shiftedCoords, 0).r);
}
