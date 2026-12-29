#version 450 core

// The clear value's bits, exactly (see ColorClearVertexShaderSource.vert).
layout (location = 1) flat in uvec4 clear_bits;
layout (location = 0) out ivec4 colour;

void main()
{
    colour = ivec4(clear_bits);
}
