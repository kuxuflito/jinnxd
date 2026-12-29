#version 460

// The whole square takes the frame's colour.

layout (std140, binding = 0) uniform Pulse
{
    vec4 colour;
    vec4 placement;
} pulse;

layout (location = 0) out vec4 fragment_colour;

void main()
{
    fragment_colour = pulse.colour;
}
