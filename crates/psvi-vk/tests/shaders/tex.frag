#version 460
#extension GL_EXT_nonuniform_qualifier : require
// Set 0 (push descriptors): a combined image sampler and a tint uniform.
// Set 1 (update-after-bind heap): sampled images and one sampler, indexed from push constants.
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(set = 0, binding = 1) uniform Tint { vec4 a; vec4 b; } tint;
layout(set = 1, binding = 0) uniform texture2D heap[];
layout(set = 1, binding = 1) uniform sampler smp;
layout(push_constant) uniform PC { uint idx; } pc;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;
void main() {
    o = texture(tex, uv) * tint.a + texture(sampler2D(heap[nonuniformEXT(pc.idx)], smp), uv) * tint.b;
}
