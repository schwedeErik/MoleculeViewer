import { moleculePoints, rotation } from './molecule';
import type { Sample } from './pointCloud';

/** The model's spin when the page opens. */
export const MOLECULE_YAW0 = -0.35;
/** Perspective of the embedding space: 1 / camera distance, in units of its radius. */
const SPACE_PERSP_JS = 0.2;
/** The embedding space's tilt towards the viewer. */
export const SPACE_PITCH = 0.35;
/** Its spin when it appears. */
export const SPACE_YAW0 = 0.6;
/** Its spin when it flattens (scrolling turns it by this much): the 2D layout is aligned to this pose. */
export const SPACE_YAW_FLAT = SPACE_YAW0 + 1.6;
/** Its spin when it starts to dissolve (scrolling turns it): the model-to-chart pairing is made for this pose. */
export const MOLECULE_YAW_MORPH = MOLECULE_YAW0 + 0.6;

/**
 * WebGL2 renderer for the explainer's scroll stage.
 *
 * The points are uploaded to the GPU once. A frame is a handful of uniforms
 * and up to four draw calls, so scrolling costs the main thread next to
 * nothing: no per-point JavaScript, no canvas reallocation, no layout. All
 * motion happens in the vertex shaders: the molecule becoming its embedding,
 * collapsing to one point in a 3D embedding space, that space growing around
 * it and flattening into the map (VERT), and the map taking on the colours of
 * its groups, one of which is grouped again and arranged (GROUP_VERT).
 */

export type Frame = {
  /** Camera centre in map coordinates (0..1, y up) and zoom (1 = whole map). */
  cx: number;
  cy: number;
  zoom: number;
  /**
   * The opening story, five 0..1 steps in order: the points leave the
   * molecule model for its embedding chart; the chart collapses to the
   * molecule's point in a 3D embedding space; the space's other molecules
   * grow out around it, nearest first; the space flattens into a 2D map of
   * the same embeddings; and the points move from there to their places on
   * the app's own map while the rest of it fills in. All 1 = the plain map.
   */
  toChart: number;
  toPoint: number;
  toSpace: number;
  toFlat: number;
  toMap: number;
  /** The model's spin around its vertical axis, radians. */
  yaw: number;
  /** The embedding space's spin, radians. */
  spaceYaw: number;
  /** 0..1: the wireframe box around the space (it makes the depth readable). */
  boxAlpha: number;
  /** The sample of the whole map. */
  cloudSize: number;
  cloudAlpha: number;
  /** Alpha of the sparsest cloud points relative to the densest; below 0 the outskirts vanish. */
  sparse: number;
  /** Share of the cloud on screen (0..1), a random part of it. */
  keep: number;
  /** 0..1: the cloud takes on the colours of its groups, from the opening molecule outwards. */
  groups: number;
  /** 0..1: all groups but the molecule's own fade into the background. */
  focus: number;
  /** 0..1: a closer look at the molecule's own group, with more of its members, takes its place. */
  family: number;
  /** 0..1: those members take on the colours of the smaller groups they are in ... */
  split: number;
  /** ... and move to where arranging puts them. */
  arrange: number;
};

export type Layout = {
  /** CSS pixels of the canvas. */
  w: number;
  h: number;
  dpr: number;
  /** Where the camera centre sits on screen, CSS pixels. */
  anchorX: number;
  anchorY: number;
  /** CSS pixels one map unit spans at zoom 1. */
  base: number;
};

export type Palette = {
  /** Five colour stops, densest first. */
  stops: string[];
  background: string;
  /** Screen blending on dark backgrounds makes dense regions glow; normal blending on light. */
  glow: boolean;
  /** Structure colours for carbon, oxygen, nitrogen, hydrogen — the molecule model's atoms. */
  elements: string[];
  /** Embedding chart: colour of negative and of positive values. */
  vector: [string, string];
  /** The molecule's own point on the map. */
  accent: string;
  /** Thin strokes on the stage (the box around the embedding space). */
  line: string;
  /** Colours of the groups, as in the app. */
  groups: string[];
};

/** Colours handed to the shader; there are as many in theme.ts. */
const GROUP_INKS = 40;

/** What both vertex shaders need to thin out the cloud and to colour it from the molecule outwards. */
const SHARED = `
uniform float u_keep;      // share of the cloud on screen
uniform vec3 u_colored;    // how far the colours of the groups have come, and the point they start from

float hash(float n) { return fract(sin(n) * 43758.5453123); }

/** A fixed random number of each cloud point: the smaller it is, the longer the point stays. */
float place(float id) { return hash(id * 0.0613 + 2.9); }

float kept(float id) { return 1.0 - smoothstep(u_keep, u_keep * 1.3 + 0.004, place(id) * 1.004); }

float colored(vec2 p) {
  float e = clamp(u_colored.x * 1.8 - min(distance(p, u_colored.yz), 1.0) * 0.8, 0.0, 1.0);
  return e * e * (3.0 - 2.0 * e);
}
`;

const VERT = `#version 300 es
precision highp float;
const float SPACE_PERSP = ${SPACE_PERSP_JS.toFixed(3)};
in vec2 a_pos;
in float a_tone;
in vec4 a_mol;            // the point's place on the molecule model (x, y, z, element)
in vec3 a_norm;           // its surface normal there, for lighting
in vec3 a_vec;            // its place on the embedding chart (x, y) and its bar's value
in vec4 a_space;          // its place in the 3D embedding space; w = 1 if that place is its own
in vec2 a_flat;           // its place in the 2D layout of the same embeddings (map units)
uniform vec2 u_res;
uniform float u_dpr;
uniform vec3 u_cam;
uniform vec3 u_anchor;     // anchor x, anchor y, base span
uniform float u_size;
uniform float u_alpha;
uniform float u_gain;     // theme: glow on dark needs less alpha
uniform vec2 u_tone;       // slice of the palette that stays visible on this background
uniform float u_sparse;    // cloud: alpha of the sparsest points relative to the densest
uniform vec4 u_story;     // toChart, toPoint, toSpace, toFlat (see Frame)
uniform float u_toMap;    // ... and toMap
uniform vec2 u_aspirinFlat; // the molecule's place in the 2D layout
uniform mat3 u_spaceRot;  // the embedding space's orientation
uniform vec3 u_spaceFrame; // its centre (map units) and the map units one unit of it spans
uniform vec3 u_aspirin;   // the molecule's own place in that space
uniform float u_spaceAlpha;
uniform vec3 u_vecInk[2]; // chart: negative, positive
uniform vec3 u_dotInk;
uniform vec3 u_stops[5];
uniform vec3 u_elem[4];
uniform float u_thin;     // share of cloud points drawn; big points hide each other anyway
uniform float u_molAlpha;
uniform mat3 u_molRot;    // the model's current orientation
uniform vec3 u_molFrame;  // model centre (map units) and the map units one model radius spans
out vec4 v_color;
out float v_soft;
${SHARED}
vec3 palette(float t) {
  float x = clamp(t, 0.0, 0.999) * 4.0;
  int i = int(floor(x));
  float f = fract(x);
  // Indexing a uniform array with a dynamic int is fine in GLSL ES 3.
  return mix(u_stops[i], u_stops[min(i + 1, 4)], f);
}

void main() {
  float id = float(gl_VertexID);
  vec2 p = a_pos;
  float alpha = u_alpha;
  float size = u_size;
  float t = 1.0;           // 0 = still in the opening story, 1 = on the map
  vec3 ink = vec3(0.0);
  float depth = 0.0;

  if (u_toMap < 1.0) {
    // The model: rotate, add a touch of perspective, and light it like a
    // ball-and-stick model (diffuse, a specular highlight, far side darker).
    vec3 m = u_molRot * a_mol.xyz;
    vec3 n = u_molRot * a_norm;
    float persp = 1.0 / (1.0 - m.z * 0.22);
    vec2 from = u_molFrame.xy + m.xy * u_molFrame.z * persp;
    vec3 L = normalize(vec3(-0.45, 0.6, 0.75));
    float diff = max(dot(n, L), 0.0);
    float spec = pow(max(dot(reflect(-L, n), vec3(0.0, 0.0, 1.0)), 0.0), 22.0);
    float cue = mix(0.55, 1.0, m.z * 0.5 + 0.5);
    ink = u_elem[int(clamp(a_mol.w, 0.0, 3.0))] * (0.22 + 0.88 * diff) * cue + vec3(spec * 0.9);
    // Points on the far side of a ball are hidden, like a solid surface.
    float facing = smoothstep(-0.15, 0.2, n.z);

    // The embedding space, turned and in perspective: this point's place in
    // it, and the molecule's.
    vec3 sp = u_spaceRot * a_space.xyz;
    float sPersp = 1.0 / (1.0 - sp.z * SPACE_PERSP);
    vec2 S = u_spaceFrame.xy + sp.xy * u_spaceFrame.z * sPersp;
    vec3 ap = u_spaceRot * u_aspirin;
    vec2 A = u_spaceFrame.xy + ap.xy * u_spaceFrame.z / (1.0 - ap.z * SPACE_PERSP);
    float sCue = clamp(0.65 + 0.35 * sp.z, 0.3, 1.0); // nearer is brighter

    // Every step starts each point at its own moment, so each morph reads as
    // a flow rather than a jump.
    float h1 = hash(id * 0.1031 + 1.7);
    float h2 = hash(id * 0.2113 + 9.1);
    float h3 = hash(id * 0.0377 + 5.3);
    float e1 = clamp(u_story.x * 1.5 - h1 * 0.5, 0.0, 1.0);
    float e2 = clamp(u_story.y * 1.4 - h3 * 0.4, 0.0, 1.0);
    // The space grows outward from the molecule: its nearest neighbours first.
    float near = clamp(length(a_space.xyz - u_aspirin) / 2.2, 0.0, 1.0);
    float e3 = clamp(u_story.z * 1.7 - near * 0.55 - h1 * 0.15, 0.0, 1.0);
    float e4 = clamp(u_story.w * 1.3 - h3 * 0.3, 0.0, 1.0);
    float e5 = clamp(u_toMap * 1.6 - h2 * 0.6, 0.0, 1.0);
    e1 = e1 * e1 * (3.0 - 2.0 * e1);
    e2 = e2 * e2 * (3.0 - 2.0 * e2);
    e3 = e3 * e3 * (3.0 - 2.0 * e3);
    e4 = e4 * e4 * (3.0 - 2.0 * e4);
    e5 = e5 * e5 * (3.0 - 2.0 * e5);

    // Model -> embedding chart: bars of the molecule's 768 numbers, coloured
    // by sign, brighter the larger the value.
    float v = a_vec.z;
    vec3 barInk = u_vecInk[v < 0.0 ? 0 : 1];
    float barAlpha = 0.3 + 0.7 * min(abs(v), 1.0);
    vec2 q = mix(from, a_vec.xy, e1);
    vec3 c = mix(ink, barInk, e1);
    float a = mix(u_molAlpha * facing, barAlpha, e1);
    float s = mix(2.6 * persp, 2.1, e1);

    // Chart -> one point: the molecule's place in the embedding space. A few
    // of the points stay lit there as its marker (stacked on one spot, a few
    // look the same as all and cost far less to blend).
    bool own = a_space.w > 0.5;
    bool marker = !own && hash(id * 0.0919 + 7.1) < 0.08;
    vec2 jitter = vec2(h1 - 0.5, h3 - 0.5) * 0.003;
    q = mix(q, A + jitter, e2);
    c = mix(c, u_dotInk, e2);
    a = mix(a, marker ? 0.55 : 0.0, e2);
    s = mix(s, 3.2, e2);

    // The space grows around it: each molecule embedded in it moves out to
    // its own place, coloured as it will be on the map. The others follow
    // unseen to a neighbour's place, to fly to the map from there.
    // In the space, colour runs along one of its axes, so the gradient wraps
    // around the shape as it turns and the depth reads even in a still frame.
    vec3 spaceInk = palette(mix(u_tone.x, u_tone.y, clamp(0.5 - 0.42 * (a_space.x * 0.8 + a_space.y * 0.6), 0.0, 1.0)));
    if (!marker) {
      q = mix(q, S, e3);
      if (own) {
        c = mix(c, spaceInk, e3);
        a = mix(a, u_spaceAlpha * sCue, e3);
        s = mix(s, 2.4 * sPersp, e3);
      }
    }

    // The space flattens: every point slides from its place in 3D to its
    // place in the 2D layout of the same embeddings. The marker follows the
    // molecule's own point.
    if (marker) q = mix(q, u_aspirinFlat + jitter, e4);
    else q = mix(q, a_flat, e4);
    if (own) s = mix(s, 2.0, e4);

    // On to the app's own map: every point flies to its place there and the
    // rest of the map fills in where it lands (not in mid-air). The marker
    // fades first, so it doesn't stream out of one spot.
    vec2 d = p - q;
    p = mix(q, p, e5) + vec2(-d.y, d.x) * sin(e5 * 3.14159265) * (h2 - 0.5) * 0.25;
    ink = c;
    float land = own ? e5 : (marker ? 1.0 - smoothstep(0.0, 0.1, u_toMap) : smoothstep(0.55, 1.0, e5));
    alpha = marker ? a * land : mix(a, alpha * (own ? 1.0 : land), own ? e5 : land);
    size = mix(s, size, e5);
    depth = -m.z * 0.5 * (1.0 - e1);
    t = e5;
  }

  // Sparse outskirts recede a little so the neighbourhoods read first.
  alpha *= mix(1.0, clamp(mix(1.0, u_sparse, a_tone), 0.0, 1.0), t);
  // Swollen points bury each other, so most of them can be skipped: a fixed
  // random subset stays, a little more opaque, and the look is unchanged.
  if (u_thin < 1.0) {
    if (place(id) > u_thin) alpha = 0.0;
    else alpha = min(1.0, alpha / sqrt(u_thin));
  }
  // Points that have the colour of their group are drawn by the other shader.
  alpha *= kept(id) * (1.0 - colored(p));

  // The dark theme's glow needs less alpha on the map, not on the lit model.
  float gain = mix(1.0, u_gain, t);
  // Invisible points still cost a full square of fragments (18 px wide at the
  // mush beat): drop them before rasterisation.
  if (alpha * gain < 0.004) { gl_Position = vec4(2.0, 2.0, 0.0, 1.0); gl_PointSize = 0.0; return; }

  float span = u_anchor.z * u_cam.z;
  vec2 screen = vec2(u_anchor.x + (p.x - u_cam.x) * span, u_anchor.y - (p.y - u_cam.y) * span);
  gl_Position = vec4(screen.x / u_res.x * 2.0 - 1.0, 1.0 - screen.y / u_res.y * 2.0, depth, 1.0);
  float px = max(size * u_dpr, 1.0);
  gl_PointSize = px;
  // Soft round edges only for points that are big on screen (in CSS pixels),
  // so a point looks the same on a 2x laptop (where this is the old 3 px
  // threshold) and on a 3x phone.
  v_soft = size > 1.5 ? 1.0 : 0.0;
  v_color = vec4(mix(ink, palette(mix(u_tone.x, u_tone.y, a_tone)), t), alpha * gain);
}`;

/**
 * Molecules in the colours of their groups: the cloud, and the members of the
 * opening molecule's group. Drawn over each other without the glow of the dark
 * theme, which would turn crowded colours into white.
 */
const GROUP_VERT = `#version 300 es
precision highp float;
in vec2 a_pos;
in vec2 a_to;             // members: place after arranging
in float a_group;
uniform vec2 u_res;
uniform float u_dpr;
uniform vec3 u_cam;
uniform vec3 u_anchor;
uniform float u_size;
uniform float u_alpha;
uniform bool u_members;   // the members, else the cloud
uniform float u_own;      // the group the members are from
uniform float u_focus;
uniform float u_family;
uniform float u_split;
uniform float u_arrange;
uniform vec3 u_inks[${GROUP_INKS}];
uniform vec3 u_dim;
out vec4 v_color;
out float v_soft;
${SHARED}
float ease(float e) { e = clamp(e, 0.0, 1.0); return e * e * (3.0 - 2.0 * e); }

void main() {
  float id = float(gl_VertexID);
  vec2 p = a_pos;
  vec3 ink = u_inks[int(a_group) % ${GROUP_INKS}];
  float alpha = u_alpha;
  float size = u_size;
  if (u_members) {
    // The first one is the opening molecule, whose label moves along (see aspirinAt).
    float late = id < 0.5 ? 0.5 : hash(id * 0.2113 + 9.1);
    ink = mix(u_inks[int(u_own) % ${GROUP_INKS}], ink, ease(u_split * 1.6 - hash(id * 0.0377 + 5.3) * 0.6));
    float e = ease(u_arrange * 1.5 - late * 0.5);
    vec2 d = a_to - p;
    p = mix(p, a_to, e) + vec2(-d.y, d.x) * sin(e * 3.14159265) * (late - 0.5) * 0.25;
    alpha *= u_family;
    size *= 1.15 + 0.35 * e; // arranged, they stand farther apart
  } else {
    alpha *= colored(p) * kept(id);
    if (abs(a_group - u_own) < 0.5) {
      size *= 1.0 + 0.4 * u_focus;
      alpha *= 1.0 - u_family;
    } else {
      ink = mix(ink, u_dim, u_focus);
      alpha *= mix(1.0, 0.3 - 0.08 * u_family - 0.12 * u_arrange, u_focus);
    }
  }
  if (alpha < 0.004) { gl_Position = vec4(2.0, 2.0, 0.0, 1.0); gl_PointSize = 0.0; return; }
  float span = u_anchor.z * u_cam.z;
  vec2 screen = vec2(u_anchor.x + (p.x - u_cam.x) * span, u_anchor.y - (p.y - u_cam.y) * span);
  gl_Position = vec4(screen.x / u_res.x * 2.0 - 1.0, 1.0 - screen.y / u_res.y * 2.0, 0.0, 1.0);
  gl_PointSize = max(size * u_dpr, 1.0);
  v_soft = size > 1.5 ? 1.0 : 0.0;
  v_color = vec4(ink, alpha);
}`;

/** The box around the embedding space: its 12 edges, turned and in perspective like the points. */
const BOX_VERT = `#version 300 es
precision highp float;
const float SPACE_PERSP = ${SPACE_PERSP_JS.toFixed(3)};
in vec3 a_corner;
uniform vec2 u_res;
uniform vec3 u_cam;
uniform vec3 u_anchor;
uniform mat3 u_spaceRot;
uniform vec3 u_spaceFrame;
out float v_depth;
void main() {
  vec3 sp = u_spaceRot * a_corner;
  vec2 p = u_spaceFrame.xy + sp.xy * u_spaceFrame.z / (1.0 - sp.z * SPACE_PERSP);
  float span = u_anchor.z * u_cam.z;
  vec2 screen = vec2(u_anchor.x + (p.x - u_cam.x) * span, u_anchor.y - (p.y - u_cam.y) * span);
  gl_Position = vec4(screen.x / u_res.x * 2.0 - 1.0, 1.0 - screen.y / u_res.y * 2.0, 0.0, 1.0);
  v_depth = clamp(0.55 + 0.35 * sp.z, 0.2, 1.0);
}`;

const BOX_FRAG = `#version 300 es
precision mediump float;
in float v_depth;
uniform vec4 u_line;
out vec4 o;
void main() {
  float a = u_line.a * v_depth;
  o = vec4(u_line.rgb * a, a);
}`;

/** The 12 edges of the box from `lo` to `hi`, as line-segment end points. */
function boxEdges(lo: number[], hi: number[]): Float32Array {
  const out: number[] = [];
  const c = (i: number) => [i & 1 ? hi[0] : lo[0], i & 2 ? hi[1] : lo[1], i & 4 ? hi[2] : lo[2]];
  for (let i = 0; i < 8; i += 1) {
    for (const bit of [1, 2, 4]) if (!(i & bit)) out.push(...c(i), ...c(i | bit));
  }
  return new Float32Array(out);
}

const FRAG = `#version 300 es
precision mediump float;
in vec4 v_color;
in float v_soft;
out vec4 o;
void main() {
  float a = v_color.a;
  if (v_soft > 0.5) {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    a *= 1.0 - smoothstep(0.45, 1.0, r2);
  }
  o = vec4(v_color.rgb * a, a);
}`;

function hexToRgb(hex: string): [number, number, number] {
  const m = hex.trim().replace('#', '');
  const full = m.length === 3 ? m.split('').map((c) => c + c).join('') : m;
  const n = parseInt(full.slice(0, 6), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error('shader');
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) ?? 'shader');
  return sh;
}

/** Map-space bounding box of the sample, for framing. */
export type Bounds = { x0: number; y0: number; x1: number; y1: number };

export type Prepared = {
  cloud: Float32Array; // x, y, tone (density: 0 = densest)
  mol: Float32Array; // per cloud point: x, y, z, element on the opening molecule model
  molNormal: Float32Array; // per cloud point: surface normal on the model
  molFrame: { cx: number; cy: number; scale: number };
  vec: Float32Array; // per cloud point: x, y on the embedding chart, and the bar's value
  /** The embedding chart's box and the molecule's map position, in map units, for labels. */
  chart: { x0: number; y0: number; x1: number; y1: number };
  dot: { x: number; y: number };
  space: Float32Array; // per cloud point: x, y, z in the embedding space, and 1 if that place is its own
  spaceFrame: { cx: number; cy: number; scale: number };
  flat: Float32Array; // per cloud point: x, y in the 2D layout, map units
  aspirinFlat: { x: number; y: number };
  /** Extent of the space's own points; null without space data. */
  spaceBox: { lo: number[]; hi: number[] } | null;
  aspirin: [number, number, number];
  group: Uint8Array; // per cloud point
  /** The opening molecule's group, and members of it: x, y on the map, x, y after arranging; null without them. */
  own: number;
  family: { places: Float32Array; group: Uint8Array } | null;
  bounds: Bounds;
};

/** One pass over the sample on load: normalised positions, density tones, framing. */
export function prepare(sample: Sample): Prepared {
  const n = sample.count;
  const s = sample.scale;
  const cells = 48;
  const grid = new Uint32Array(cells * cells);
  const cellOf = (x: number, y: number) =>
    Math.min(cells - 1, Math.floor(y * cells)) * cells + Math.min(cells - 1, Math.floor(x * cells));

  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (let i = 0; i < n; i += 1) {
    const x = sample.places[i * 2] / s;
    const y = sample.places[i * 2 + 1] / s;
    grid[cellOf(x, y)] += 1;
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  let max = 1;
  for (let i = 0; i < grid.length; i += 1) if (grid[i] > max) max = grid[i];
  const logMax = Math.log1p(max);

  const cloud = new Float32Array(n * 3);
  for (let i = 0; i < n; i += 1) {
    const x = sample.places[i * 2] / s;
    const y = sample.places[i * 2 + 1] / s;
    cloud[i * 3] = x;
    cloud[i * 3 + 1] = y;
    cloud[i * 3 + 2] = 1 - Math.log1p(grid[cellOf(x, y)]) / logMax;
  }
  const home = { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
  const molFrame = { ...home, scale: 0.52 * Math.min(x1 - x0, y1 - y0) };
  let mol: Float32Array;
  let molNormal: Float32Array;
  let vec: Float32Array;
  let chart = { x0: home.cx, y0: home.cy, x1: home.cx, y1: home.cy };
  let dot = { x: home.cx, y: home.cy };
  if (sample.molecule) {
    ({ pos: mol, normal: molNormal, vec, chart } = moleculePoints(sample.molecule, n, molFrame, MOLECULE_YAW_MORPH));
    dot = { x: sample.molecule.map.x, y: sample.molecule.map.y };
  } else {
    // No model: every point starts from the middle of the map and bursts out.
    mol = new Float32Array(n * 4);
    molNormal = new Float32Array(n * 3);
    vec = new Float32Array(n * 3);
    for (let i = 0; i < n; i += 1) {
      molNormal[i * 3 + 2] = 1;
      vec[i * 3] = home.cx;
      vec[i * 3 + 1] = home.cy;
    }
  }
  const spaceFrame = { ...home, scale: 0.4 * Math.min(x1 - x0, y1 - y0) };
  const { space, aspirin, parent } = spacePoints(sample, cloud, home, spaceFrame.scale);
  const { flat, aspirinFlat } = flatPoints(sample, cloud, parent, spaceFrame);
  let spaceBox: Prepared['spaceBox'] = null;
  if (sample.space) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const xyz = sample.space.xyz;
    for (let i = 0; i < xyz.length; i += 1) {
      lo[i % 3] = Math.min(lo[i % 3], xyz[i]);
      hi[i % 3] = Math.max(hi[i % 3], xyz[i]);
    }
    spaceBox = { lo, hi };
  }
  let family: Prepared['family'] = null;
  if (sample.family) {
    const { from, to, group, count } = sample.family;
    const places = new Float32Array(count * 4);
    for (let i = 0; i < count; i += 1) {
      for (const a of [0, 1]) {
        places[i * 4 + a] = from[i * 2 + a] / s;
        places[i * 4 + 2 + a] = to[i * 2 + a] / s;
      }
    }
    family = { places, group };
  }
  return {
    cloud,
    group: sample.group,
    own: sample.molecule?.map.group ?? 0,
    family,
    space,
    spaceFrame,
    spaceBox,
    aspirin,
    flat,
    aspirinFlat,
    mol,
    molNormal,
    molFrame,
    vec,
    chart,
    dot,
    bounds: { x0, y0, x1, y1 },
  };
}

/**
 * Every cloud point's place in the 3D embedding space. Points embedded there
 * have their own; every other point borrows the place of its nearest embedded
 * neighbour on the map (plus a little scatter), so when the space flattens it
 * flies to the map alongside that neighbour. Without space data the space is
 * the map itself, lying flat.
 */
function spacePoints(sample: Sample, cloud: Float32Array, home: { cx: number; cy: number }, scale: number) {
  const n = sample.count;
  const space = new Float32Array(n * 4);
  const src = sample.space;
  if (!src || src.index.length === 0) {
    for (let i = 0; i < n; i += 1) {
      space[i * 4] = (cloud[i * 3] - home.cx) / scale;
      space[i * 4 + 1] = (cloud[i * 3 + 1] - home.cy) / scale;
      space[i * 4 + 3] = 1;
    }
    const m = sample.molecule?.map;
    return {
      space,
      aspirin: [m ? (m.x - home.cx) / scale : 0, m ? (m.y - home.cy) / scale : 0, 0] as [number, number, number],
      parent: null,
    };
  }

  // Embedded points into a grid on the map, for the nearest-neighbour lookup.
  const cells = 64;
  const cellOf = (v: number) => Math.min(cells - 1, Math.max(0, Math.floor(v * cells)));
  const own = new Int32Array(n).fill(-1);
  const buckets: number[][] = Array.from({ length: cells * cells }, () => []);
  for (let k = 0; k < src.index.length; k += 1) {
    const i = src.index[k];
    if (i >= n) continue;
    own[i] = k;
    buckets[cellOf(cloud[i * 3 + 1]) * cells + cellOf(cloud[i * 3])].push(k);
  }
  const parent = new Int32Array(n);
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  for (let i = 0; i < n; i += 1) {
    let k = own[i];
    let scatter = 0;
    if (k < 0) {
      // Search rings of cells outwards until a neighbour turns up.
      const x = cloud[i * 3], y = cloud[i * 3 + 1];
      const cx = cellOf(x), cy = cellOf(y);
      let best = Infinity;
      for (let ring = 0; ring < cells && k < 0; ring += 1) {
        for (let gy = cy - ring; gy <= cy + ring; gy += 1) {
          if (gy < 0 || gy >= cells) continue;
          for (let gx = cx - ring; gx <= cx + ring; gx += 1) {
            if (gx < 0 || gx >= cells || (Math.abs(gx - cx) !== ring && Math.abs(gy - cy) !== ring)) continue;
            for (const j of buckets[gy * cells + gx]) {
              const o = src.index[j];
              const d = (cloud[o * 3] - x) ** 2 + (cloud[o * 3 + 1] - y) ** 2;
              if (d < best) {
                best = d;
                k = j;
              }
            }
          }
        }
      }
      scatter = 0.05;
    }
    space[i * 4] = src.xyz[k * 3] + rand() * scatter;
    space[i * 4 + 1] = src.xyz[k * 3 + 1] + rand() * scatter;
    space[i * 4 + 2] = src.xyz[k * 3 + 2] + rand() * scatter;
    space[i * 4 + 3] = own[i] >= 0 ? 1 : 0;
    parent[i] = k;
  }
  return { space, aspirin: src.aspirin, parent };
}

/**
 * Every cloud point's place in the 2D layout, in map units. The layout is
 * turned, scaled and (if need be) mirrored to match the 3D space as it looks
 * on screen when it flattens, so each neighbourhood squashes straight down
 * instead of swinging across. Points without an embedding of their own take
 * their parent's place, like in the 3D space. Without space data the layout
 * is the map itself.
 */
function flatPoints(
  sample: Sample,
  cloud: Float32Array,
  parent: Int32Array | null,
  frame: { cx: number; cy: number; scale: number }
) {
  const n = sample.count;
  const flat = new Float32Array(n * 2);
  const src = sample.space;
  const m = sample.molecule?.map;
  if (!src || !parent) {
    for (let i = 0; i < n; i += 1) {
      flat[i * 2] = cloud[i * 3];
      flat[i * 2 + 1] = cloud[i * 3 + 1];
    }
    return { flat, aspirinFlat: { x: m?.x ?? frame.cx, y: m?.y ?? frame.cy } };
  }

  // The space on screen at the moment it flattens (map units).
  const R = rotation(SPACE_YAW_FLAT, SPACE_PITCH);
  const count = src.index.length;
  const P = new Float32Array(count * 2);
  for (let k = 0; k < count; k += 1) {
    const x = src.xyz[k * 3], y = src.xyz[k * 3 + 1], z = src.xyz[k * 3 + 2];
    const rz = R[2] * x + R[5] * y + R[8] * z;
    const persp = frame.scale / (1 - rz * SPACE_PERSP_JS);
    P[k * 2] = (R[0] * x + R[3] * y + R[6] * z) * persp;
    P[k * 2 + 1] = (R[1] * x + R[4] * y + R[7] * z) * persp;
  }
  // Best similarity transform from the 2D layout onto that view (Procrustes;
  // for 2D the best rotation has a closed form). Both are centred first.
  let fx0 = 0, fy0 = 0, px0 = 0, py0 = 0;
  for (let k = 0; k < count; k += 1) {
    fx0 += src.flat[k * 2]; fy0 += src.flat[k * 2 + 1];
    px0 += P[k * 2]; py0 += P[k * 2 + 1];
  }
  fx0 /= count; fy0 /= count; px0 /= count; py0 /= count;
  let a = 0, b = 0, c = 0, d = 0, norm = 0;
  for (let k = 0; k < count; k += 1) {
    const fx = src.flat[k * 2] - fx0, fy = src.flat[k * 2 + 1] - fy0;
    const px = P[k * 2] - px0, py = P[k * 2 + 1] - py0;
    a += fx * px; b += fx * py; c += fy * px; d += fy * py;
    norm += fx * fx + fy * fy;
  }
  // x' = sx*fx*cos - fy*sin, y' = sx*fx*sin + fy*cos, with sx = -1 for the mirror.
  const plain = Math.hypot(a + d, b - c);
  const mirror = Math.hypot(d - a, -b - c);
  const sx = mirror > plain ? -1 : 1;
  const theta = sx > 0 ? Math.atan2(b - c, a + d) : Math.atan2(-b - c, d - a);
  const scale = Math.max(plain, mirror) / (norm || 1);
  const cos = Math.cos(theta) * scale, sin = Math.sin(theta) * scale;
  const place = (x: number, y: number) => {
    const fx = sx * (x - fx0), fy = y - fy0;
    return [frame.cx + px0 + fx * cos - fy * sin, frame.cy + py0 + fx * sin + fy * cos];
  };
  for (let i = 0; i < n; i += 1) {
    const k = parent[i];
    const [x, y] = place(src.flat[k * 2], src.flat[k * 2 + 1]);
    const jitter = src.index[k] === i ? 0 : 0.006;
    flat[i * 2] = x + (((i * 2654435761) % 1000) / 1000 - 0.5) * jitter;
    flat[i * 2 + 1] = y + (((i * 40503) % 997) / 997 - 0.5) * jitter;
  }
  const [ax, ay] = place(src.aspirinFlat[0], src.aspirinFlat[1]);
  return { flat, aspirinFlat: { x: ax, y: ay } };
}

type Set = { vao: WebGLVertexArrayObject; count: number };
type Program = { prog: WebGLProgram; u: Record<string, WebGLUniformLocation | null> };

/** A program with its attributes numbered in the order given. */
function program(gl: WebGL2RenderingContext, vertex: string, fragment: string, attributes: string[]): Program {
  const prog = gl.createProgram();
  if (!prog) throw new Error('program');
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, vertex));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, fragment));
  attributes.forEach((name, i) => gl.bindAttribLocation(prog, i, name));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? 'link');
  const u: Program['u'] = {};
  const count = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS) as number;
  for (let i = 0; i < count; i += 1) {
    const name = gl.getActiveUniform(prog, i)!.name.replace('[0]', '');
    u[name] = gl.getUniformLocation(prog, name);
  }
  return { prog, u };
}

export class GlStage {
  private gl: WebGL2RenderingContext;
  private prog: WebGLProgram;
  private u: Program['u'];
  private sets: { cloud: Set; groups: Set; family: Set | null } | null = null;
  private grouped: Program;
  private box: Program & { vao: WebGLVertexArrayObject; buf: WebGLBuffer };
  private hasSpace = false;
  private line: [number, number, number] = [0.5, 0.5, 0.5];
  private bg: [number, number, number] = [0, 0, 0];
  private glow = false;
  private layout: Layout | null = null;
  private molFrame = { cx: 0.5, cy: 0.5, scale: 0.4 };
  private spaceFrame = { cx: 0.5, cy: 0.5, scale: 0.3 };
  private aspirin: [number, number, number] = [0, 0, 0];
  private aspirinFlat = { x: 0.5, y: 0.5 };
  /** Where the opening molecule is on the map and after arranging, and its group. */
  private dot = { x: 0.5, y: 0.5 };
  private arranged = { x: 0.5, y: 0.5 };
  private own = 0;

  /** Returns null when WebGL2 is unavailable; the caller falls back to a still image. */
  static create(canvas: HTMLCanvasElement): GlStage | null {
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: true, // the molecule model is depth-tested; the map is flat
      stencil: false,
      premultipliedAlpha: true,
      powerPreference: 'low-power',
    });
    if (!gl) return null;
    try {
      return new GlStage(gl);
    } catch {
      return null;
    }
  }

  private constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    ({ prog: this.prog, u: this.u } = program(gl, VERT, FRAG, ['a_pos', 'a_tone', 'a_mol', 'a_norm', 'a_vec', 'a_space', 'a_flat']));
    this.grouped = program(gl, GROUP_VERT, FRAG, ['a_pos', 'a_to', 'a_group']);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);

    const vao = gl.createVertexArray();
    const buf = gl.createBuffer();
    if (!vao || !buf) throw new Error('box');
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, boxEdges([-1, -1, -1], [1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.bindVertexArray(null);
    this.box = { ...program(gl, BOX_VERT, BOX_FRAG, ['a_corner']), vao, buf };
  }

  setData(data: Prepared): void {
    const gl = this.gl;
    /** Points with these attributes: the values, and how many of each row belong to which attribute. */
    const upload = (count: number, ...arrays: [Float32Array | Uint8Array, number[], number[]][]): Set => {
      const vao = gl.createVertexArray();
      if (!vao) throw new Error('buffer');
      gl.bindVertexArray(vao);
      for (const [values, locations, sizes] of arrays) {
        const buf = gl.createBuffer();
        if (!buf) throw new Error('buffer');
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, values, gl.STATIC_DRAW);
        const type = values instanceof Uint8Array ? gl.UNSIGNED_BYTE : gl.FLOAT;
        const row = sizes.reduce((a, b) => a + b, 0) * values.BYTES_PER_ELEMENT;
        let offset = 0;
        locations.forEach((location, i) => {
          gl.enableVertexAttribArray(location);
          gl.vertexAttribPointer(location, sizes[i], type, false, row, offset);
          offset += sizes[i] * values.BYTES_PER_ELEMENT;
        });
      }
      gl.bindVertexArray(null);
      return { vao, count };
    };
    const { cloud, group, family } = data;
    this.sets = {
      cloud: upload(
        group.length,
        [cloud, [0, 1], [2, 1]],
        [data.mol, [2], [4]],
        [data.molNormal, [3], [3]],
        [data.vec, [4], [3]],
        [data.space, [5], [4]],
        [data.flat, [6], [2]]
      ),
      groups: upload(group.length, [cloud, [0], [3]], [group, [2], [1]]),
      family: family && upload(family.group.length, [family.places, [0, 1], [2, 2]], [family.group, [2], [1]]),
    };
    this.dot = data.dot;
    this.arranged = family ? { x: family.places[2], y: family.places[3] } : data.dot;
    this.own = data.own;
    this.molFrame = data.molFrame;
    this.spaceFrame = data.spaceFrame;
    this.hasSpace = data.spaceBox !== null;
    if (data.spaceBox) {
      // The box hugs the space's own points, with a little air.
      const pad = 0.08;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.box.buf);
      gl.bufferData(gl.ARRAY_BUFFER, boxEdges(data.spaceBox.lo.map((v) => v - pad), data.spaceBox.hi.map((v) => v + pad)), gl.STATIC_DRAW);
    }
    this.aspirin = data.aspirin;
    this.aspirinFlat = data.aspirinFlat;
  }

  setPalette(p: Palette): void {
    const gl = this.gl;
    gl.useProgram(this.prog);
    const flat = new Float32Array(15);
    p.stops.slice(0, 5).forEach((hex, i) => flat.set(hexToRgb(hex), i * 3));
    gl.uniform3fv(this.u.u_stops, flat);
    const elem = new Float32Array(12);
    p.elements.slice(0, 4).forEach((hex, i) => elem.set(hexToRgb(hex), i * 3));
    gl.uniform3fv(this.u.u_elem, elem);
    gl.uniform1f(this.u.u_molAlpha, p.glow ? 0.8 : 0.9);
    gl.uniform1f(this.u.u_spaceAlpha, p.glow ? 0.9 : 0.85);
    gl.uniform3fv(this.u.u_vecInk, new Float32Array([...hexToRgb(p.vector[0]), ...hexToRgb(p.vector[1])]));
    gl.uniform3fv(this.u.u_dotInk, new Float32Array(hexToRgb(p.accent)));
    this.bg = hexToRgb(p.background);
    this.line = hexToRgb(p.line);
    this.glow = p.glow;
    gl.uniform1f(this.u.u_gain, p.glow ? 0.42 : 0.8);
    const inks = new Float32Array(GROUP_INKS * 3);
    p.groups.slice(0, GROUP_INKS).forEach((hex, i) => inks.set(hexToRgb(hex), i * 3));
    gl.useProgram(this.grouped.prog);
    gl.uniform3fv(this.grouped.u.u_inks, inks);
    gl.uniform3fv(this.grouped.u.u_dim, new Float32Array(this.line));
    gl.useProgram(this.prog);
    // Dark: YlGnBu's deep-blue end disappears into the page. Light: viridis's yellow end does.
    gl.uniform2f(this.u.u_tone, p.glow ? 0.08 : 0, p.glow ? 0.8 : 0.72);
  }

  /** Called on resize only: reallocating the backing store every frame is what made the old stage slow. */
  resize(layout: Layout): void {
    const canvas = this.gl.canvas as HTMLCanvasElement;
    const w = Math.max(1, Math.round(layout.w * layout.dpr));
    const h = Math.max(1, Math.round(layout.h * layout.dpr));
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    this.layout = layout;
  }

  render(f: Frame): void {
    const { gl, layout, sets } = this;
    if (!layout) return;
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    gl.clearColor(this.bg[0], this.bg[1], this.bg[2], 1);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!sets) return;

    gl.useProgram(this.prog);
    if (this.glow) {
      // Screen blending: overlapping points brighten towards white instead of clipping.
      gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_COLOR, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    } else {
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    }
    gl.uniform2f(this.u.u_res, layout.w, layout.h);
    gl.uniform1f(this.u.u_dpr, layout.dpr);
    gl.uniform3f(this.u.u_cam, f.cx, f.cy, f.zoom);
    gl.uniform3f(this.u.u_anchor, layout.anchorX, layout.anchorY, layout.base);

    if (f.groups < 1) {
      gl.uniform1f(this.u.u_size, f.cloudSize);
      gl.uniform1f(this.u.u_alpha, f.cloudAlpha);
      gl.uniform4f(this.u.u_story, f.toChart, f.toPoint, f.toSpace, f.toFlat);
      gl.uniform1f(this.u.u_toMap, f.toMap);
      gl.uniform2f(this.u.u_aspirinFlat, this.aspirinFlat.x, this.aspirinFlat.y);
      gl.uniform1f(this.u.u_sparse, f.sparse);
      gl.uniform1f(this.u.u_thin, Math.min(1, (3.2 / f.cloudSize) ** 1.5));
      gl.uniform1f(this.u.u_keep, f.keep);
      gl.uniform3f(this.u.u_colored, f.groups, this.dot.x, this.dot.y);
      if (f.toMap < 1) {
        gl.uniformMatrix3fv(this.u.u_molRot, false, rotation(f.yaw));
        gl.uniform3f(this.u.u_molFrame, this.molFrame.cx, this.molFrame.cy, this.molFrame.scale);
        gl.uniformMatrix3fv(this.u.u_spaceRot, false, rotation(f.spaceYaw, SPACE_PITCH));
        gl.uniform3f(this.u.u_spaceFrame, this.spaceFrame.cx, this.spaceFrame.cy, this.spaceFrame.scale);
        gl.uniform3fv(this.u.u_aspirin, this.aspirin);
      }
      const model = f.toChart < 1; // the 3D model is on screen: depth-test it
      if (model) {
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
      }
      gl.bindVertexArray(sets.cloud.vao);
      gl.drawArrays(gl.POINTS, 0, sets.cloud.count);
      if (model) gl.disable(gl.DEPTH_TEST);
    }
    if (f.boxAlpha > 0.003 && this.hasSpace) {
      const b = this.box;
      gl.useProgram(b.prog);
      gl.uniform2f(b.u.u_res, layout.w, layout.h);
      gl.uniform3f(b.u.u_cam, f.cx, f.cy, f.zoom);
      gl.uniform3f(b.u.u_anchor, layout.anchorX, layout.anchorY, layout.base);
      gl.uniformMatrix3fv(b.u.u_spaceRot, false, rotation(f.spaceYaw, SPACE_PITCH));
      gl.uniform3f(b.u.u_spaceFrame, this.spaceFrame.cx, this.spaceFrame.cy, this.spaceFrame.scale);
      gl.uniform4f(b.u.u_line, this.line[0], this.line[1], this.line[2], f.boxAlpha * (this.glow ? 0.35 : 0.45));
      gl.bindVertexArray(b.vao);
      gl.drawArrays(gl.LINES, 0, 24);
      gl.useProgram(this.prog);
    }
    if (f.groups > 0) {
      const { prog, u } = this.grouped;
      gl.useProgram(prog);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.uniform2f(u.u_res, layout.w, layout.h);
      gl.uniform1f(u.u_dpr, layout.dpr);
      gl.uniform3f(u.u_cam, f.cx, f.cy, f.zoom);
      gl.uniform3f(u.u_anchor, layout.anchorX, layout.anchorY, layout.base);
      gl.uniform1f(u.u_keep, f.keep);
      gl.uniform3f(u.u_colored, f.groups, this.dot.x, this.dot.y);
      gl.uniform1f(u.u_own, this.own);
      gl.uniform1f(u.u_focus, f.focus);
      gl.uniform1f(u.u_family, sets.family ? f.family : 0);
      gl.uniform1f(u.u_split, f.split);
      gl.uniform1f(u.u_arrange, f.arrange);
      gl.uniform1f(u.u_size, f.cloudSize);
      gl.uniform1f(u.u_alpha, f.cloudAlpha);
      gl.uniform1i(u.u_members, 0);
      gl.bindVertexArray(sets.groups.vao);
      gl.drawArrays(gl.POINTS, 0, sets.groups.count);
      if (sets.family && f.family > 0) {
        gl.uniform1i(u.u_members, 1);
        gl.bindVertexArray(sets.family.vao);
        gl.drawArrays(gl.POINTS, 0, sets.family.count);
      }
    }
    gl.bindVertexArray(null);
  }

  /**
   * Where the molecule's point sits, in map units: in the turning 3D space,
   * then in the flat 2D layout, then on the app's map, and at last where
   * arranging puts it (as in GROUP_VERT).
   */
  aspirinAt(f: Frame): { x: number; y: number } {
    const { dot, arranged } = this;
    if (f.toMap >= 1) {
      const e = Math.min(1, Math.max(0, f.arrange * 1.5 - 0.25));
      const t = e * e * (3 - 2 * e);
      return { x: dot.x + (arranged.x - dot.x) * t, y: dot.y + (arranged.y - dot.y) * t };
    }
    const R = rotation(f.spaceYaw, SPACE_PITCH);
    const [x, y, z] = this.aspirin;
    const rx = R[0] * x + R[3] * y + R[6] * z;
    const ry = R[1] * x + R[4] * y + R[7] * z;
    const rz = R[2] * x + R[5] * y + R[8] * z;
    const k = this.spaceFrame.scale / (1 - rz * SPACE_PERSP_JS);
    const sx = this.spaceFrame.cx + rx * k;
    const sy = this.spaceFrame.cy + ry * k;
    const ease = (v: number) => v * v * (3 - 2 * v);
    const a = ease(f.toFlat), b = ease(f.toMap);
    const fx = sx + (this.aspirinFlat.x - sx) * a, fy = sy + (this.aspirinFlat.y - sy) * a;
    return { x: fx + (dot.x - fx) * b, y: fy + (dot.y - fy) * b };
  }

  get lost(): boolean {
    return this.gl.isContextLost();
  }
}
