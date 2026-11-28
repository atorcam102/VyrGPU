#version 450
// vk_spin fragment shader: nearest-sampled texture times a push-constant tint.
layout(location = 0) in vec2 v_uv;
layout(set = 0, binding = 1) uniform sampler2D tex;
layout(push_constant) uniform Push {
  vec4 tint;
} pc;
layout(location = 0) out vec4 o_color;
void main() { o_color = texture(tex, v_uv) * pc.tint; }
