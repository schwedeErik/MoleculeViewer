/**
 * The layout of layout.ts on the graphics card. There the dots move one pair after another, here
 * all at once: in a round every dot adds up the same pulls and pushes from where the others were
 * in the round before. That needs smaller steps, but a round takes a fraction of the time, and
 * every dot is pushed by all others instead of a few random ones, which sorts out the neighbours
 * better.
 *
 * Adding up the pushes of all dots one by one would take too long for many. As in the method of
 * Barnes and Hut, dots that are far away are taken together: they are counted into a fine grid,
 * four cells at a time are merged into coarser ones, and each dot looks at small cells nearby and
 * at larger ones the farther away they are.
 */
import { MIDDLE, edges, midNear, startScale, type Layout, type Pulls } from './layout';
import type { Neighbours } from './neighbours';

/** Share of its speed that a dot keeps from one round to the next, in the first rounds and later. */
const inertia = (round: number) => (round <= 20 ? 0.8 : 0.9);
/** Furthest a dot moves in a round, as a share of the layout's standard deviation; it keeps the start calm. */
const FASTEST = 0.05;
/** A dot whose neighbours are still far away is held loosely. It counts as held at least this firmly, from 0 to 1. */
const LEAST_HELD = 0.1;
/**
 * Width of the smallest cells, in the layout's units; pushes hardly change over less than that.
 * With this and at most ``MAX_GRID`` cells per side the pushes are 2 to 4 % off in total.
 */
const CELL = 1;
const MAX_GRID = 1024;
/** Names of programs that imitate a graphics card on the processor, slower than layout.ts. */
const IMITATED = /swiftshader|llvmpipe|softpipe|software|basic render/i;

const HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;
/** Covers the whole target. */
const EVERYWHERE = `${HEAD}
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }`;

/** Counts every dot into its cell: how many there are, and the sum of their places from the cell's centre. */
const COUNT_VERTEX = `${HEAD}
uniform sampler2D u_dots;
uniform int u_width;
uniform int u_grid;
uniform vec2 u_corner;
uniform float u_cell;
flat out vec4 v_sum;
void main() {
  vec2 p = texelFetch(u_dots, ivec2(gl_VertexID % u_width, gl_VertexID / u_width), 0).xy;
  vec2 c = clamp(floor((p - u_corner) / u_cell), 0.0, float(u_grid - 1));
  v_sum = vec4(p - u_corner - (c + 0.5) * u_cell, 1.0, 0.0);
  gl_Position = vec4((c + 0.5) / float(u_grid) * 2.0 - 1.0, 0.0, 1.0);
  gl_PointSize = 1.0;
}`;
const COUNT_FRAGMENT = `${HEAD}
flat in vec4 v_sum;
out vec4 o_sum;
void main() { o_sum = v_sum; }`;

/** Merges four cells into one of the next coarser grid. */
const MERGE = `${HEAD}
uniform sampler2D u_cells;
uniform int u_level;
uniform float u_cell;
out vec4 o_sum;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy) * 2;
  // From a small cell's centre to the large one's.
  float half_cell = 0.5 * u_cell * float(1 << (u_level - 1));
  o_sum = vec4(0.0);
  for (int k = 0; k < 4; k++) {
    ivec2 at = ivec2(k & 1, k >> 1);
    vec4 s = texelFetch(u_cells, c + at, 0); // levels count from the first one that may be read
    o_sum += vec4(s.xy + s.z * (vec2(at) * 2.0 - 1.0) * half_cell, s.z, 0.0);
  }
}`;

/** Adds up all forces on a dot and moves it. */
const MOVE = `${HEAD}
uniform sampler2D u_dots;   // place, speed
uniform sampler2D u_home;   // place on the map, first link, number of links
uniform sampler2D u_links;  // other dot, weight (negative: a mid-near pair)
uniform sampler2D u_cells;
uniform int u_width;
uniform int u_linkWidth;
uniform int u_grid;
uniform int u_top;
uniform vec2 u_corner;
uniform float u_cell;
uniform vec3 u_pulls;       // neighbours, mid-near pairs, back to the map
uniform float u_inertia;
uniform float u_leastHeld;
uniform float u_fastest;
out vec4 o_dot;

/** Push of all dots, and in z how near they are in sum. */
vec3 pushes(vec2 p) {
  vec3 sum = vec3(0.0);
  ivec2 cell = clamp(ivec2(floor((p - u_corner) / u_cell)), 0, u_grid - 1);
  for (int level = u_top; level >= 0; level--) {
    int size = u_grid >> level;
    float wide = u_cell * float(1 << level);
    ivec2 own = cell >> level;
    // The cells next to the one that contains this dot on the coarser grid are looked at here, but
    // on every grid the closest ones are left to the next finer one.
    ivec2 first = level == u_top ? ivec2(0) : max((own >> 1) * 2 - 2, 0);
    ivec2 last = level == u_top ? ivec2(size - 1) : min((own >> 1) * 2 + 3, size - 1);
    for (int y = first.y; y <= last.y; y++) {
      for (int x = first.x; x <= last.x; x++) {
        ivec2 c = ivec2(x, y);
        ivec2 away = abs(c - own);
        if (level > 0 && max(away.x, away.y) <= 1) continue;
        vec3 s = texelFetch(u_cells, c, level).xyz;
        vec2 centre = u_corner + (vec2(c) + 0.5) * wide;
        // The dot does not push itself.
        if (level == 0 && c == own) s -= vec3(p - centre, 1.0);
        if (s.z < 0.5) continue;
        vec2 d = p - centre - s.xy / s.z;
        float near = 1.0 / (1.0 + dot(d, d));
        sum += s.z * vec3(near * near * d, near);
      }
    }
  }
  return sum;
}

void main() {
  ivec2 uv = ivec2(gl_FragCoord.xy);
  vec4 dot_ = texelFetch(u_dots, uv, 0);
  vec4 home = texelFetch(u_home, uv, 0);
  vec2 p = dot_.xy;
  int first = int(home.z);
  int count = int(home.w);
  if (count == 0) { o_dot = dot_; return; }
  vec2 pull = vec2(0.0);
  vec2 middle = vec2(0.0);
  float held = 0.0;
  float weight = 0.0;
  float pairs = 0.0;
  for (int k = first; k < first + count; k++) {
    vec2 link = texelFetch(u_links, ivec2(k % u_linkWidth, k / u_linkWidth), 0).xy;
    int j = int(link.x);
    vec2 d = texelFetch(u_dots, ivec2(j % u_width, j / u_width), 0).xy - p;
    if (link.y < 0.0) {
      middle += d;
      pairs += 1.0;
    } else {
      float w = link.y / (1.0 + dot(d, d));
      pull += w * d;
      held += w;
      weight += link.y;
    }
  }
  vec3 push = pushes(p);
  vec2 force = 2.0 * u_pulls.x * (2.0 * pull + weight * push.xy / push.z) + u_pulls.y * middle + u_pulls.z * (home.xy - p);
  // The more firmly a dot is held, the smaller its steps, or it would swing back and forth.
  float firm = 4.0 * u_pulls.x * max(held, u_leastHeld * weight) + u_pulls.y * pairs + u_pulls.z;
  vec2 speed = u_inertia * dot_.zw + force / firm;
  speed *= min(1.0, u_fastest / max(length(speed), 1e-9));
  o_dot = vec4(p + speed, speed);
}`;

export class GpuArranger implements Layout {
  rounds = 0;
  private readonly gl: WebGL2RenderingContext;
  private readonly n: number;
  private readonly center: [number, number];
  /** Standard deviation of the layout at the start. */
  private readonly scale: number;
  /** Map units per layout unit. */
  private readonly unit: number;
  /** Size of the textures that hold one dot per pixel. */
  private readonly width: number;
  private readonly height: number;
  private readonly linkWidth: number;
  private readonly count: WebGLProgram;
  private readonly merge: WebGLProgram;
  private readonly move: WebGLProgram;
  /** The dots now, and room for the next round. */
  private dots: [WebGLTexture, WebGLTexture];
  private readonly home: WebGLTexture;
  private readonly links: WebGLTexture;
  private readonly cells: WebGLTexture;
  private readonly target: WebGLFramebuffer;
  /** Cells per side of the finest grid, and the number of the coarsest one, which has four. */
  private readonly grid: number;
  private readonly top: number;
  private readonly read: Float32Array;
  /** Half the side of the square that holds all dots. */
  private reach = 0;

  /** Throws when the browser cannot provide it. */
  constructor(neighbours: Neighbours, vec: Int8Array, dims: number, xy: Float32Array, private pulls: Pulls) {
    const n = (this.n = xy.length / 2);
    let mx = 0;
    let my = 0;
    for (let i = 0; i < n; i++) {
      mx += xy[2 * i] / n;
      my += xy[2 * i + 1] / n;
    }
    let variance = 0;
    for (let i = 0; i < n; i++) variance += ((xy[2 * i] - mx) ** 2 + (xy[2 * i + 1] - my) ** 2) / (2 * n);
    this.center = [mx, my];
    this.scale = startScale(n);
    this.unit = Math.sqrt(variance) / this.scale || 1;

    const gl = new OffscreenCanvas(1, 1).getContext('webgl2', { antialias: false, depth: false, failIfMajorPerformanceCaveat: true });
    if (!gl?.getExtension('EXT_color_buffer_float') || !gl.getExtension('EXT_float_blend')) throw new Error('no WebGL 2 with floats');
    // Chrome gives an imitation even when asked not to.
    const name = gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info')?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
    if (IMITATED.test(name)) throw new Error(`no graphics card, only ${name}`);
    this.gl = gl;
    gl.disable(gl.DITHER);
    const w = (this.width = Math.ceil(Math.sqrt(n)));
    const h = (this.height = Math.ceil(n / w));

    // Both ends of every link list it.
    const { from, to, chance } = edges(neighbours, n);
    const middle = midNear(vec, n, dims);
    const first = new Int32Array(n + 1);
    for (let e = 0; e < from.length; e++) {
      first[from[e] + 1]++;
      first[to[e] + 1]++;
    }
    for (let p = 0; p < middle.length; p++) {
      first[Math.floor(p / MIDDLE) + 1]++;
      first[middle[p] + 1]++;
    }
    for (let i = 0; i < n; i++) first[i + 1] += first[i];
    this.linkWidth = Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE));
    const links = new Float32Array(2 * this.linkWidth * Math.ceil(first[n] / this.linkWidth));
    const next = first.slice();
    const add = (i: number, j: number, weight: number) => {
      links[2 * next[i]] = j;
      links[2 * next[i]++ + 1] = weight;
    };
    for (let e = 0; e < from.length; e++) {
      const weight = chance[e] / 4294967296;
      add(from[e], to[e], weight);
      add(to[e], from[e], weight);
    }
    for (let p = 0; p < middle.length; p++) {
      add(Math.floor(p / MIDDLE), middle[p], -1);
      add(middle[p], Math.floor(p / MIDDLE), -1);
    }
    const home = new Float32Array(4 * w * h);
    const start = new Float32Array(4 * w * h);
    for (let i = 0; i < n; i++) {
      home[4 * i] = start[4 * i] = (xy[2 * i] - mx) / this.unit;
      home[4 * i + 1] = start[4 * i + 1] = (xy[2 * i + 1] - my) / this.unit;
      home[4 * i + 2] = first[i];
      home[4 * i + 3] = first[i + 1] - first[i];
    }
    this.read = start;
    this.measureReach();
    this.home = this.texture(gl.RGBA32F, w, h, gl.RGBA, home);
    this.links = this.texture(gl.RG32F, this.linkWidth, links.length / 2 / this.linkWidth, gl.RG, links);
    this.dots = [this.texture(gl.RGBA32F, w, h, gl.RGBA, start), this.texture(gl.RGBA32F, w, h, gl.RGBA, null)];

    this.grid = Math.min(MAX_GRID, 2 ** Math.max(2, Math.ceil(Math.log2((2 * this.reach) / CELL))));
    this.top = Math.log2(this.grid) - 2;
    this.cells = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.cells);
    gl.texStorage2D(gl.TEXTURE_2D, this.top + 1, gl.RGBA32F, this.grid, this.grid);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST_MIPMAP_NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

    this.target = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
    this.count = this.program(COUNT_VERTEX, COUNT_FRAGMENT);
    this.merge = this.program(EVERYWHERE, MERGE);
    this.move = this.program(EVERYWHERE, MOVE);
    gl.blendFunc(gl.ONE, gl.ONE);
  }

  weigh(pulls: Pulls) {
    this.pulls = pulls;
  }

  advance() {
    const { gl, n, grid, top, scale, pulls, width } = this;
    this.rounds++;
    // The grid lies differently every round, so that its small errors cancel out.
    const side = 2.1 * this.reach;
    const cell = side / (grid - 1);
    const shift = () => -side / 2 - Math.random() * cell;
    const corner = [shift(), shift()];

    const { count, merge, move } = this;
    gl.useProgram(count);
    this.use(count, 'u_dots', 0, this.dots[0]);
    this.common(count, corner, cell);
    this.into(this.cells, 0, grid, grid);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.drawArrays(gl.POINTS, 0, n);
    gl.disable(gl.BLEND);

    gl.useProgram(merge);
    this.use(merge, 'u_cells', 0, this.cells);
    gl.uniform1f(gl.getUniformLocation(merge, 'u_cell'), cell);
    for (let level = 1; level <= top; level++) {
      // A texture can be read and written at once only at different levels, and only when told so.
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_BASE_LEVEL, level - 1);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, level - 1);
      gl.uniform1i(gl.getUniformLocation(merge, 'u_level'), level);
      this.into(this.cells, level, grid >> level, grid >> level);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_BASE_LEVEL, 0);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, top);

    gl.useProgram(move);
    this.use(move, 'u_dots', 0, this.dots[0]);
    this.use(move, 'u_home', 1, this.home);
    this.use(move, 'u_links', 2, this.links);
    this.use(move, 'u_cells', 3, this.cells);
    this.common(move, corner, cell);
    const at = (name: string) => gl.getUniformLocation(move, name);
    gl.uniform1i(at('u_linkWidth'), this.linkWidth);
    gl.uniform1i(at('u_top'), top);
    gl.uniform3f(at('u_pulls'), pulls.near, pulls.middle / scale, pulls.spring / scale);
    gl.uniform1f(at('u_inertia'), inertia(this.rounds));
    gl.uniform1f(at('u_leastHeld'), LEAST_HELD);
    gl.uniform1f(at('u_fastest'), FASTEST * scale);
    this.into(this.dots[1], 0, width, this.height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.dots = [this.dots[1], this.dots[0]];
  }

  /** The dots move calmly enough to stop at any time. */
  settled(): Float32Array {
    return this.places();
  }

  /** Current places in map coordinates, spread as far as on the map. Throws when the graphics card has failed. */
  places(): Float32Array {
    const { gl, n, read, center, scale } = this;
    this.into(this.dots[0], 0, this.width, this.height);
    gl.readPixels(0, 0, this.width, this.height, gl.RGBA, gl.FLOAT, read);
    this.measureReach();
    let mx = 0;
    let my = 0;
    for (let i = 0; i < n; i++) {
      mx += read[4 * i] / n;
      my += read[4 * i + 1] / n;
    }
    let variance = 0;
    for (let i = 0; i < n; i++) variance += ((read[4 * i] - mx) ** 2 + (read[4 * i + 1] - my) ** 2) / (2 * n);
    if (gl.isContextLost() || !(variance > 0 && variance < Infinity)) throw new Error('the graphics card has lost the dots');
    const unit = (this.unit * scale) / Math.sqrt(variance);
    const out = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) {
      out[2 * i] = center[0] + (read[4 * i] - mx) * unit;
      out[2 * i + 1] = center[1] + (read[4 * i + 1] - my) * unit;
    }
    return out;
  }

  destroy() {
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }

  private measureReach() {
    let reach = 1;
    for (let i = 0; i < this.n; i++) reach = Math.max(reach, Math.abs(this.read[4 * i]), Math.abs(this.read[4 * i + 1]));
    this.reach = reach;
  }

  private common(program: WebGLProgram, corner: number[], cell: number) {
    const { gl } = this;
    gl.uniform1i(gl.getUniformLocation(program, 'u_width'), this.width);
    gl.uniform1i(gl.getUniformLocation(program, 'u_grid'), this.grid);
    gl.uniform2f(gl.getUniformLocation(program, 'u_corner'), corner[0], corner[1]);
    gl.uniform1f(gl.getUniformLocation(program, 'u_cell'), cell);
  }

  private use(program: WebGLProgram, name: string, unit: number, texture: WebGLTexture) {
    const { gl } = this;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform1i(gl.getUniformLocation(program, name), unit);
  }

  private into(texture: WebGLTexture, level: number, width: number, height: number) {
    const { gl } = this;
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, level);
    gl.viewport(0, 0, width, height);
  }

  private texture(internal: number, width: number, height: number, format: number, data: Float32Array | null): WebGLTexture {
    const { gl } = this;
    const texture = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internal, width, height);
    if (data) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, format, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return texture;
  }

  private program(vertex: string, fragment: string): WebGLProgram {
    const { gl } = this;
    const program = gl.createProgram()!;
    for (const [type, source] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment]
    ] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? 'shader');
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? 'program');
    return program;
  }
}
