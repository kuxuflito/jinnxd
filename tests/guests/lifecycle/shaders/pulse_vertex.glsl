#version 460

// The square's corners come from the vertex index: bit 0 picks the right
// side and bit 1 the top, so indices 0 to 3 form a strip.

layout (std140, binding = 0) uniform Pulse
{
    vec4 colour;
    // x: the square's horizontal centre; y: half its side.
    vec4 placement;
} pulse;

void main()
{
    vec2 corner = vec2(gl_VertexID & 1, (gl_VertexID >> 1) & 1) * 2.0 - 1.0;
    vec2 centre = vec2(pulse.placement.x, 0.0);
    gl_Position = vec4(centre + corner * pulse.placement.y, 0.0, 1.0);
}
