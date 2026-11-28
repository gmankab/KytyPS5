#version 460
// A tiny triangle from the vertex index, colour from push constants: no memory access, so
// recorded frames are trivially safe to submit on the real GPU (benchmark).
layout(push_constant) uniform PC { uvec4 v; } pc;
layout(location = 0) flat out vec4 col;
void main() {
    vec2 p = vec2(float(gl_VertexIndex == 1), float(gl_VertexIndex == 2)) * 0.05 - 0.9;
    gl_Position = vec4(p, 0.0, 1.0);
    uint c = pc.v.z;
    col = vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), 255.0) / 255.0;
}
