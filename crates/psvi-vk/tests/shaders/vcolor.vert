#version 460
layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 color;
layout(location = 0) flat out vec4 col;
void main() {
    gl_Position = vec4(pos, 1.0);
    col = color;
}
