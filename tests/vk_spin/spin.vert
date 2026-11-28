#version 450
// vk_spin vertex shader: rotates and offsets a textured quad grid.
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
layout(set = 0, binding = 0) uniform Frame {
  vec4 rot;     // cos, sin, time, 0
  vec4 offset;  // xy
} u;
layout(location = 0) out vec2 v_uv;
void main() {
  vec2 p = vec2(u.rot.x * in_pos.x - u.rot.y * in_pos.y, u.rot.y * in_pos.x + u.rot.x * in_pos.y);
  gl_Position = vec4(p * 0.8 + u.offset.xy, 0.0, 1.0);
  v_uv = in_uv;
}
