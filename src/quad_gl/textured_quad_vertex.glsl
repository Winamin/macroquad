#version 430

layout(std430, set=0, binding=QUAD_STREAM_0) readonly buffer Corners01 { vec4 corners01[]; };
layout(std430, set=0, binding=QUAD_STREAM_1) readonly buffer Corners23 { vec4 corners23[]; };
layout(std430, set=0, binding=QUAD_STREAM_2) readonly buffer UvRects { vec4 uv_rects[]; };
layout(std430, set=0, binding=QUAD_STREAM_3) readonly buffer Objects { uvec4 objects[]; };

layout(location=0) out lowp vec2 uv;
layout(location=1) out lowp vec4 color;
layout(location=2) flat out int texture_slot;
uniform mat4 Projection;
uniform mat4 Model;

void main() {
    int note = gl_VertexID >> 2;
    int corner = gl_VertexID & 3;
    vec4 pair = corner < 2 ? corners01[note] : corners23[note];
    vec2 position = (corner & 1) == 0 ? pair.xy : pair.zw;
    vec4 rect = uv_rects[note];
    int u = ((corner ^ (corner >> 1)) & 1) * 2;
    int v = (corner & 2) + 1;
    uv = vec2(rect[u], rect[v]);
    uvec4 object = objects[note];
    uint rgba = object.x;
    texture_slot = int(object.y);
    color = vec4(rgba & 255u, (rgba >> 8) & 255u, (rgba >> 16) & 255u, rgba >> 24) / 255.0;
    gl_Position = Projection * Model * vec4(position, 0.0, 1.0);
}
