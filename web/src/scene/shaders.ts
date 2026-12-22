/** GLSL for the 3D pictures. World units are image pixels; y is up. Layout constants are shared with scene.ts. */
export const LAYOUT = {
  /** Height of the tallest block. */
  tall: 4.8,
  /** Half the space between the four outputs. */
  gap: 1.8,
  /** Centres of the image, the qubits and the outputs. */
  image: [-1, 17, -5],
  qubits: [0.5, 0, 1],
  outputs: [2, -17, 6],
  /** Distance of each qubit from the middle of their group, and its radius. */
  spread: 7.4,
  radius: 4.2,
} as const

export const MAX_LINES = 64

const glsl = (v: number | readonly number[]) =>
  typeof v === 'number' ? v.toFixed(3) : `vec3(${v.map((n) => n.toFixed(3)).join(', ')})`

const HEAD = `#version 300 es
precision highp float;
precision highp int;
uniform mat4 camera;
uniform vec2 shift;
uniform vec3 eye;
uniform float range; // from the eye to what it looks at
const vec3 LIGHT = normalize(vec3(-.62, .74, .34));
const vec3 TEAL = vec3(.22, 1., .82);
vec4 project(vec3 p) {
  vec4 q = camera * vec4(p, 1);
  q.xy += shift * q.w;
  return q;
}
/** Things further back sink into the dark. */
float depthFade(vec3 p) { return clamp(1.12 - (distance(p, eye) - range) * .017, .3, 1.35); }
vec3 film(vec3 c) { return pow(c / (1. + .28 * c), vec3(1. / 2.2)); }`

/** Block heights live in one texture: rows 0-27 are the image, rows 28-55 the four outputs in a 2x2 arrangement. */
const FIELD = `${HEAD}
uniform highp sampler2D levels;
uniform int patchAt;
float level(ivec2 c, int plate) { return texelFetch(levels, c + ivec2(0, 28 * plate), 0).r; }
float height(ivec2 c, int plate) { return .3 + ${glsl(LAYOUT.tall)} * level(c, plate); }
bool inWindow(ivec2 c, int plate) {
  return patchAt >= 0 && (plate == 0 ? c / 2 : c % 14) == ivec2(patchAt % 14, patchAt / 14);
}`

export const BLOCK_VERTEX = `${FIELD}
in vec3 corner;
in vec3 normal;
flat out ivec2 cell;
flat out int plate;
flat out vec3 face;
out vec3 local;
out vec3 world;
out vec3 onBox;
void main() {
  plate = gl_InstanceID / 784;
  cell = ivec2(gl_InstanceID % 28, (gl_InstanceID / 28) % 28);
  face = normal;
  onBox = corner;
  local = vec3(vec2(cell) + .5 + corner.xz * .47, corner.y * height(cell, plate));
  vec2 gap = plate == 1 ? mix(vec2(-1), vec2(1), greaterThanEqual(cell, ivec2(14))) * ${glsl(LAYOUT.gap)} : vec2(0);
  vec3 centre = plate == 0 ? ${glsl(LAYOUT.image)} : ${glsl(LAYOUT.outputs)};
  float lift = inWindow(cell, plate) && plate == 0 ? 1. : 0.;
  world = centre + vec3(local.x - 14. + gap.x, local.z + lift, local.y - 14. + gap.y);
  gl_Position = project(world);
}`

export const BLOCK_FRAGMENT = `${FIELD}
flat in ivec2 cell;
flat in int plate;
flat in vec3 face;
in vec3 local;
in vec3 world;
in vec3 onBox;
out vec4 colour;

float heightAt(vec2 at) {
  ivec2 c = ivec2(floor(at));
  if (c.x < 0 || c.y < 0 || c.x > 27 || c.y > 27) return 0.;
  if (plate == 1 && c / 14 != cell / 14) return 0.;
  return height(c, plate);
}
/** Walk towards the light and see how closely a taller block is passed. */
float shadow() {
  float open = 1.;
  vec3 from = local + vec3(face.xz, face.y) * .04;
  for (int i = 1; i <= 24; i++) {
    float t = float(i) * .4;
    float clear = from.z + LIGHT.y * t - heightAt(from.xy + LIGHT.xz * t);
    open = min(open, .5 + clear * 2.2 / (.5 + .5 * t));
  }
  return clamp(open, 0., 1.);
}
/** Crevices are darker: tall neighbours hide part of the sky. */
float sky() {
  if (face.y < .5) return mix(.2, 1., smoothstep(-2., 3., local.z - heightAt(vec2(cell) + .5 + face.xz)));
  float hidden = 0.;
  for (int i = 0; i < 4; i++) {
    vec2 side = i < 2 ? vec2(float(i * 2 - 1), 0) : vec2(0, float(i * 2 - 5));
    hidden += clamp(heightAt(vec2(cell) + .5 + side) - local.z, 0., 3.);
  }
  return 1. - hidden * .07;
}
/** A small lamp travels with the window and lights the blocks it passes. */
vec3 lamp() {
  if (patchAt < 0) return vec3(0);
  vec2 at = vec2(patchAt % 14, patchAt / 14);
  at = plate == 0 ? at * 2. + 1. : at + .5 + vec2(cell / 14) * 14.;
  vec3 to = vec3(at.x, plate == 0 ? 8.5 : 6., at.y) - local.xzy;
  float d2 = dot(to, to);
  return TEAL * max(dot(face, normalize(to)) * .8 + .2, 0.) * (plate == 0 ? 26. : 16.) / (6. + d2);
}
void main() {
  float v = level(cell, plate);
  vec3 paint = plate == 0
    ? mix(vec3(.022), vec3(.92), v)
    : mix(mix(vec3(.012, .03, .03), vec3(.0, .30, .26), smoothstep(0., .5, v)), vec3(.80, 1., .95), smoothstep(.42, 1., v));
  float open = shadow();
  vec3 toEye = normalize(eye - world);
  float shine = pow(max(dot(face, normalize(LIGHT + toEye)), 0.), 36.) * open;
  // a worn edge catches the light along the top of every block
  float rim = face.y > .5 ? max(abs(onBox.x), abs(onBox.z)) : onBox.y;
  float edge = smoothstep(.86, .97, rim) * (.25 + v);
  vec3 c = paint * (max(dot(face, LIGHT), 0.) * open * vec3(1.35, 1.28, 1.18) + sky() * vec3(.13, .16, .2) + lamp());
  c += (shine * .35 + edge * .1 * open) * vec3(1., .98, .94) * (.15 + v);
  if (inWindow(cell, plate)) c = mix(c, TEAL * 1.3, plate == 0 ? .5 : .8);
  c *= depthFade(world);
  colour = vec4(film(c), 1);
}`

/** Glowing lines that keep their thickness in space. One instance per line; see \`lines\` in scene.ts. */
export const LINE_VERTEX = `${HEAD}
uniform vec4 ends[${2 * MAX_LINES}]; // from, to; w is the half width
uniform vec4 tints[${MAX_LINES}];
uniform vec2 focal;
out vec2 at;
flat out vec4 tint;
void main() {
  int line = gl_InstanceID;
  vec4 a = project(ends[2 * line].xyz);
  vec4 b = project(ends[2 * line + 1].xyz);
  vec2 along = (b.xy / b.w - a.xy / a.w) / focal;
  vec2 across = vec2(-along.y, along.x) / max(length(along), 1e-5) * focal;
  int corner = int[6](0, 1, 2, 2, 1, 3)[gl_VertexID];
  at = vec2(corner % 2, corner / 2);
  gl_Position = corner / 2 == 0 ? a : b;
  gl_Position.xy += across * (at.x * 2. - 1.) * ends[2 * line + corner / 2].w;
  tint = tints[line];
}`
export const LINE_FRAGMENT = `${HEAD}
uniform float seconds;
in vec2 at;
flat in vec4 tint; // w: 0 = solid, 1 = light running from start to end, 2 = a steady glow
out vec4 colour;
void main() {
  float x = at.x * 2. - 1.;
  float pulse = pow(.5 + .5 * cos(6.2832 * (at.y * 1.5 - seconds * 1.4)), 3.);
  if (tint.w > 1.5) pulse = .6;
  float light = tint.w > .5 ? exp(-x * x * 9.) * (.45 + .9 * pulse) + exp(-x * x * 2.5) * .12 : smoothstep(1., .6, abs(x));
  colour = vec4(tint.rgb * light, tint.w > .5 ? 0. : light);
}`

/** Balls drawn as one flat square each and shaded as if round: four glass qubits, then the four arrow tips. */
export const BALL_VERTEX = `${HEAD}
uniform vec4 balls[8]; // centre and radius
uniform vec3 right;
uniform vec3 up;
out vec2 at;
flat out int ball;
void main() {
  ball = gl_InstanceID;
  at = vec2(int[6](-1, 1, -1, -1, 1, 1)[gl_VertexID], int[6](-1, -1, 1, 1, -1, 1)[gl_VertexID]) * 1.03;
  gl_Position = project(balls[ball].xyz + (right * at.x + up * at.y) * balls[ball].w);
}`
export const BALL_FRAGMENT = `${HEAD}
uniform vec4 balls[8];
uniform vec4 glow; // how much each qubit is lit up
uniform vec3 right;
uniform vec3 up;
in vec2 at;
flat in int ball;
out vec4 colour;
/** The equator and two meridians. */
float grid(vec3 n) {
  vec3 w = fwidth(n) * 1.1 + .006;
  vec3 near = 1. - smoothstep(w * .5, w * 1.5, abs(n));
  return max(near.y, max(near.x, near.z) * .55);
}
void main() {
  float r = length(at);
  float inside = 1. - smoothstep(1. - fwidth(r) * 1.5, 1., r);
  if (inside <= 0.) discard;
  float z = sqrt(max(1. - r * r, 0.));
  vec3 out_ = normalize(cross(right, up));
  vec3 front = right * at.x + up * at.y + out_ * z;
  vec3 back = front - 2. * out_ * z;
  float shine = pow(max(dot(front, normalize(LIGHT + out_)), 0.), 160.) * .45;
  if (ball >= 4) {
    vec3 c = vec3(1., .98, .94) * (.35 + .9 * max(dot(front, LIGHT), 0.)) + shine;
    colour = vec4(film(c), 1) * inside;
    return;
  }
  float rim = pow(1. - z, 2.6);
  float glint = pow(max(dot(-back, normalize(LIGHT + out_)), 0.), 24.) * .12; // the far wall
  vec3 c = vec3(.55, .9, .86) * (rim * (.62 + .5 * glow[ball]) + .018) + TEAL * (grid(front) * .3 + grid(back) * .1) * (1. + 1.4 * glow[ball]) + shine * 1.1 + glint;
  colour = vec4(c, rim * .45 + shine * .6 + .06) * inside * depthFade(balls[ball].xyz);
}`
