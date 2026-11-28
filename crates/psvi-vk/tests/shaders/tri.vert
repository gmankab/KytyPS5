#version 460
#extension GL_EXT_buffer_reference : require
// Vertex positions (NDC) read through a buffer device address; RGBA8 colour from push constants.
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Verts { vec2 p[]; };
layout(push_constant) uniform PC { Verts verts; uint color; } pc;
layout(location = 0) flat out vec4 col;
void main() {
    gl_Position = vec4(pc.verts.p[gl_VertexIndex], 0.0, 1.0);
    uint c = pc.color;
    col = vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), float(c >> 24)) / 255.0;
}
