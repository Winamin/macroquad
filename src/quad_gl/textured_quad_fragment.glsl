#version 430

layout(location=0) in lowp vec2 uv;
layout(location=1) in lowp vec4 color;
layout(location=2) flat in int texture_slot;
layout(location=0) out vec4 frag_color;

TEXTURE_DECLARATIONS

void main() {
    vec2 dx = dFdx(uv);
    vec2 dy = dFdy(uv);
    vec4 sampled;
    switch (texture_slot) {
TEXTURE_CASES
        default: sampled = vec4(0.0); break;
    }
    frag_color = color * sampled;
}
