/**
 * The search of neighbours.ts on the graphics card: it also sorts the molecules into cells and looks
 * among the neighbours' neighbours, but for many molecules at once.
 *
 * A pixel stands for a molecule. It goes through its candidates and keeps the nearest ones. What
 * takes the time is reading the vectors, so 16 numbers are packed into a texel, and the ones read
 * together lie together.
 */
import { EVERYWHERE, openGpu, programs, texture } from './gpu';
import { K, REFINE, cellCount, type Neighbours } from './neighbours';

/** Each molecule is compared with those in this many cells, at most 15. */
const PROBES = 14;
/** Smaller cells than on the processor, as finding the closest ones takes little time here. */
const CELLS = 2;
/** Molecules per draw in a view of 50,000 or fewer. Short draws leave time for the map, which shares the graphics card. */
const PER_DRAW = 2048;
/** Draws handed over at a time: one to work on and one to go on with. */
const AHEAD = 2;
/** Width of the textures with one pixel per molecule. */
const WIDTH = 256;
/** Width of the texture of links, with 32 pixels per molecule. */
const LINK_WIDTH = 4096;
/** Links of a molecule: its neighbours, and up to as many that have it as one. */
const LINKS = 2 * K;
/** A link is a number of 31 bits: the molecule, its cell, and whether it was not there in the last round. */
const MOLECULE_BITS = 17;
const CELL_BITS = 13;
const NEW = 1 << (MOLECULE_BITS + CELL_BITS);
const MOLECULE = (1 << MOLECULE_BITS) - 1;

/**
 * With SCAN it goes through ranges of molecules, else through links. BITS are fingerprints. A
 * vector has TEXELS texels, of which HEAD are read before a comparison is given up.
 */
const FRAGMENT = `
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp isampler2D;
precision highp usampler2D;
uniform usampler2D u_vec; // 16 bytes per texel
#ifdef SCAN
uniform isampler2D u_ranges; // first and last + 1 of each range
uniform int u_rangeCount;
uniform bool u_self;    // whether a molecule may find itself
#else
uniform isampler2D u_links;  // LINKS per molecule, -1 for none
uniform isampler2D u_cells;  // those that were searched for each molecule, 16 with -1 for none
uniform sampler2D u_found[8];
#endif
layout(location = 0) out vec4 o_d0;
layout(location = 1) out vec4 o_d1;
layout(location = 2) out vec4 o_d2;
layout(location = 3) out vec4 o_d3;
layout(location = 4) out vec4 o_i0;
layout(location = 5) out vec4 o_i1;
layout(location = 6) out vec4 o_i2;
layout(location = 7) out vec4 o_i3;

#ifdef BITS
float apart(uvec4 a, uvec4 b) {
  uvec4 v = a ^ b;
  v -= (v >> 1) & 0x55555555u;
  v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
  v = (((v + (v >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
  return float(v.x + v.y + v.z + v.w);
}
#else
#define BYTE(v, k) vec4(ivec4((v) << (24 - 8 * k)) >> 24)
float apart(uvec4 a, uvec4 b) {
  vec4 e0 = BYTE(a, 0) - BYTE(b, 0), e1 = BYTE(a, 1) - BYTE(b, 1), e2 = BYTE(a, 2) - BYTE(b, 2), e3 = BYTE(a, 3) - BYTE(b, 3);
  return dot(e0, e0) + dot(e1, e1) + dot(e2, e2) + dot(e3, e3);
}
#endif
#define TEXEL(at) texelFetch(u_vec, at, 0)

// The nearest so far, closest first: distances and molecules. The 16th is not used.
vec4 d0 = vec4(1e30), d1 = vec4(1e30), d2 = vec4(1e30), d3 = vec4(1e30);
vec4 i0 = vec4(-1.0), i1 = vec4(-1.0), i2 = vec4(-1.0), i3 = vec4(-1.0);

void add(float d, float i) {
  vec4 before, isBefore;
  bvec4 moves, takes;
  // Every place keeps its own, takes the one before it, or the new one.
  #define PLACE(D, I, LAST_D, LAST_I) \\
    before = vec4(LAST_D, D.xyz); isBefore = vec4(LAST_I, I.xyz); \\
    moves = greaterThan(before, vec4(d)); takes = greaterThan(D, vec4(d)); \\
    I = mix(I, mix(vec4(i), isBefore, moves), takes); \\
    D = mix(D, mix(vec4(d), before, moves), takes);
  PLACE(d3, i3, d2.w, i2.w)
  PLACE(d2, i2, d1.w, i1.w)
  PLACE(d1, i1, d0.w, i0.w)
  PLACE(d0, i0, -1.0, -1.0)
}

#ifdef SCAN
ivec2 at(int molecule) { return ivec2((molecule >> 12) * TEXELS, molecule & 4095); }

/** The rest of a comparison that is still open after HEAD texels. */
void finish(ivec2 mine, int j, float s) {
#if HEAD < TEXELS
  ivec2 other = at(j);
  for (int t = HEAD; t < TEXELS; t += 2) {
    for (int k = 0; k < 2; k++) s += apart(TEXEL(mine + ivec2(t + k, 0)), TEXEL(other + ivec2(t + k, 0)));
    if (s >= d3.z) return;
  }
#endif
  add(s, float(j));
}

void main() {
  int me = int(gl_FragCoord.x) + int(gl_FragCoord.y) * ${WIDTH};
  ivec2 mine = at(me);
  float own = u_self ? -1.0 : float(me);
  int range = -1, j = 0, first = 0, last = 0;
  for (;;) {
    if (j >= last) {
      range++;
      if (range == u_rangeCount) break;
      ivec2 r = texelFetch(u_ranges, u_rangeCount == 1 ? ivec2(0) : ivec2((me & 255) * u_rangeCount + range, me >> 8), 0).xy;
      first = r.x;
      last = r.y;
      j = first & ~7;
      if (first == last) { j = last; continue; }
    }
    // Eight at once, which lie next to each other.
    ivec2 q = at(j);
    vec4 s = vec4(0.0), u = vec4(0.0);
    for (int t = 0; t < HEAD; t++) {
      uvec4 a = TEXEL(mine + ivec2(t, 0));
      ivec2 b = q + ivec2(t, 0);
      s += vec4(apart(a, TEXEL(b)), apart(a, TEXEL(b + ivec2(0, 1))), apart(a, TEXEL(b + ivec2(0, 2))), apart(a, TEXEL(b + ivec2(0, 3))));
      u += vec4(apart(a, TEXEL(b + ivec2(0, 4))), apart(a, TEXEL(b + ivec2(0, 5))), apart(a, TEXEL(b + ivec2(0, 6))), apart(a, TEXEL(b + ivec2(0, 7))));
    }
    vec4 is = vec4(j) + vec4(0.0, 1.0, 2.0, 3.0), iu = is + 4.0;
    vec2 ends = vec2(first, last);
    #define SKIP(i) vec4(lessThan(i, ends.xxxx)) + vec4(greaterThanEqual(i, ends.yyyy)) + vec4(equal(i, vec4(own)))
    s += 1e30 * (SKIP(is));
    u += 1e30 * (SKIP(iu));
    if (min(min(min(s.x, s.y), min(s.z, s.w)), min(min(u.x, u.y), min(u.z, u.w))) < d3.z) {
      if (s.x < d3.z) finish(mine, j, s.x);
      if (s.y < d3.z) finish(mine, j + 1, s.y);
      if (s.z < d3.z) finish(mine, j + 2, s.z);
      if (s.w < d3.z) finish(mine, j + 3, s.w);
      if (u.x < d3.z) finish(mine, j + 4, u.x);
      if (u.y < d3.z) finish(mine, j + 5, u.y);
      if (u.z < d3.z) finish(mine, j + 6, u.z);
      if (u.w < d3.z) finish(mine, j + 7, u.w);
    }
    j += 8;
  }
  o_d0 = d0; o_d1 = d1; o_d2 = d2; o_d3 = d3;
  o_i0 = i0; o_i1 = i1; o_i2 = i2; o_i3 = i3;
}
#else
// Here every candidate is somewhere else, so a vector is a block, read column by column as it lies in the memory.
ivec2 at(int molecule) { return ivec2((molecule & 1023) * BLOCK_WIDTH, (molecule >> 10) * BLOCK_HEIGHT); }

bool known(int j) {
  vec4 v = vec4(float(j));
  return any(equal(i0, v)) || any(equal(i1, v)) || any(equal(i2, v)) || any(equal(i3, v));
}

void main() {
  int me = int(gl_FragCoord.x) + int(gl_FragCoord.y) * ${WIDTH};
  ivec2 mine = at(me);
  ivec2 uv = ivec2(gl_FragCoord.xy);
  d0 = texelFetch(u_found[0], uv, 0); d1 = texelFetch(u_found[1], uv, 0);
  d2 = texelFetch(u_found[2], uv, 0); d3 = texelFetch(u_found[3], uv, 0);
  i0 = texelFetch(u_found[4], uv, 0); i1 = texelFetch(u_found[5], uv, 0);
  i2 = texelFetch(u_found[6], uv, 0); i3 = texelFetch(u_found[7], uv, 0);
  d3.w = 1e30;
  i3.w = -1.0;
  ivec2 myLinks = ivec2((me & 127) << 5, me >> 7);
  ivec2 myCells = ivec2((me & 255) << 2, me >> 8);
  vec4 c0 = vec4(texelFetch(u_cells, myCells, 0)), c1 = vec4(texelFetch(u_cells, myCells + ivec2(1, 0), 0));
  vec4 c2 = vec4(texelFetch(u_cells, myCells + ivec2(2, 0), 0)), c3 = vec4(texelFetch(u_cells, myCells + ivec2(3, 0), 0));
  // Number of the link, and of the link's link; -1 is the link itself.
  int a = 0, b = -1;
  int link = texelFetch(u_links, myLinks, 0).x;
  int via = link & ${MOLECULE};
  ivec2 viaLinks = ivec2((via & 127) << 5, via >> 7);
  for (;;) {
    int j = b < 0 ? link : b == ${LINKS} ? -1 : texelFetch(u_links, viaLinks + ivec2(b, 0), 0).x;
    b++;
    if (j < 0) {
      a++;
      if (a == ${LINKS}) break;
      link = texelFetch(u_links, myLinks + ivec2(a, 0), 0).x;
      if (link < 0) break;
      via = link & ${MOLECULE};
      viaLinks = ivec2((via & 127) << 5, via >> 7);
      b = -1;
      continue;
    }
    // Two old links in a row were followed in the last round.
    if (((link | j) & ${NEW}) == 0) continue;
    // All molecules of the cells searched before are known.
    vec4 cell = vec4((j >> ${MOLECULE_BITS}) & ${(1 << CELL_BITS) - 1});
    if (any(equal(c0, cell)) || any(equal(c1, cell)) || any(equal(c2, cell)) || any(equal(c3, cell))) continue;
    j &= ${MOLECULE};
    if (j == me || known(j)) continue;
    ivec2 other = at(j);
    float s = 0.0;
    for (int x = 0; x < BLOCK_WIDTH; x++) {
      for (int y = 0; y < BLOCK_HEIGHT; y++) s += apart(TEXEL(mine + ivec2(x, y)), TEXEL(other + ivec2(x, y)));
      if (s >= d3.z) break;
    }
    if (s < d3.z) add(s, float(j));
  }
  o_d0 = d0; o_d1 = d1; o_d2 = d2; o_d3 = d3;
  o_i0 = i0; o_i1 = i1; o_i2 = i2; o_i3 = i3;
}
#endif`;

/** Outputs per pixel, of four numbers each. */
const OUTPUTS = 8;

export class GpuSearch {
  private readonly gl = openGpu();
  private readonly attachments: number[];
  /** Programs for each kind of vector: compare with all of a cell, stop early on the way, and follow links. */
  private readonly made = new Map<string, WebGLProgram[]>();
  private textures: WebGLTexture[] = [];

  /** Throws when the browser cannot provide it. */
  constructor() {
    const { gl } = this;
    if (gl.getParameter(gl.MAX_DRAW_BUFFERS) < OUTPUTS || gl.getParameter(gl.MAX_COLOR_ATTACHMENTS) < OUTPUTS) {
      throw new Error('too few outputs per pixel');
    }
    this.attachments = Array.from({ length: OUTPUTS }, (_, b) => gl.COLOR_ATTACHMENT0 + b);
    gl.bindFramebuffer(gl.FRAMEBUFFER, gl.createFramebuffer());
    gl.enable(gl.SCISSOR_TEST);
  }

  /** Finds about the same neighbours as ``nearest`` of neighbours.ts, for one request at a time. Throws when the graphics card fails. */
  async nearest(vec: Int8Array, n: number, dims: number): Promise<Neighbours> {
    try {
      return await this.search(vec, n, dims);
    } finally {
      for (const of of this.textures) this.gl.deleteTexture(of);
      this.textures = [];
    }
  }

  destroy() {
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }

  private async search(vec: Int8Array, n: number, dims: number): Promise<Neighbours> {
    const { gl } = this;
    if (n > MOLECULE) throw new Error('too many molecules');
    const { rows, bits, texels } = pack(vec, n, dims);
    const blockHeight = bits ? 1 : 4;
    const blockWidth = texels / blockHeight;
    const [scanAll, scan, refine] = this.programs(bits, texels, blockWidth, blockHeight);

    // The first molecules are the centres of the cells.
    const cells = Math.round(CELLS * cellCount(n));
    /** Two sets of outputs per molecule: four textures with distances, four with the molecules. */
    const height = Math.ceil(n / WIDTH);
    const sets = [0, 1].map(() => this.attachments.map(() => this.texture(gl.RGBA32F, WIDTH, height)));
    const all = this.texture(gl.RG32I, 1, 1, { format: gl.RG_INTEGER, type: gl.INT, data: new Int32Array([0, cells]) });
    await this.draw(scanAll, n, sets[0], { u_vec: this.columns(rows, n, texels), u_ranges: all }, { u_rangeCount: 1, u_self: 1 });
    const closest = this.read(new Int32Array(n * PROBES), n, 'molecules');

    // From here on the molecules lie one cell after another.
    const start = new Int32Array(cells + 1);
    for (let i = 0; i < n; i++) start[closest[i * PROBES] + 1]++;
    for (let c = 1; c <= cells; c++) start[c] += start[c - 1];
    const next = start.slice();
    const order = new Int32Array(n);
    const sorted = new Uint32Array(rows.length);
    const lines = Math.ceil(n / 256);
    const ranges = new Int32Array(2 * PROBES * 256 * lines);
    const searched = new Int32Array(16 * 256 * lines).fill(-1);
    /** The part of a link to each molecule that stays the same: itself and its cell. */
    const linkTo = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const p = next[closest[i * PROBES]]++;
      order[p] = i;
      linkTo[p] = p | (closest[i * PROBES] << MOLECULE_BITS);
      sorted.set(rows.subarray(4 * i * texels, 4 * (i + 1) * texels), 4 * p * texels);
      for (let a = 0; a < PROBES; a++) {
        const c = closest[i * PROBES + a];
        searched[16 * p + a] = c;
        ranges[2 * (p * PROBES + a)] = start[c];
        ranges[2 * (p * PROBES + a) + 1] = start[c + 1];
      }
    }
    await this.draw(
      scan,
      n,
      sets[1],
      {
        u_vec: this.columns(sorted, n, texels),
        u_ranges: this.texture(gl.RG32I, 256 * PROBES, lines, { format: gl.RG_INTEGER, type: gl.INT, data: ranges })
      },
      { u_rangeCount: PROBES, u_self: 0 }
    );
    let index = this.read(new Int32Array(n * K), n, 'molecules');
    let last: Int32Array | null = null;

    const blocks = this.blocks(sorted, n, texels, blockWidth, blockHeight);
    const u_cells = this.texture(gl.RGBA32I, 1024, lines, { format: gl.RGBA_INTEGER, type: gl.INT, data: searched });
    for (let r = 0; r < REFINE; r++) {
      const data = linksOf(index, last, n, linkTo);
      const u_links = this.texture(gl.R32I, LINK_WIDTH, data.length / LINK_WIDTH, { format: gl.RED_INTEGER, type: gl.INT, data });
      await this.draw(refine, n, sets[r % 2], { u_vec: blocks, u_links, u_cells, u_found: sets[(r + 1) % 2] });
      last = index;
      index = this.read(new Int32Array(n * K), n, 'molecules');
    }
    const dist2 = this.read(new Float64Array(n * K), n, 'distances');
    const error = gl.getError();
    if (error || gl.isContextLost()) throw new Error(`the graphics card has failed (${error})`);

    const out = { index: new Int32Array(n * K), dist2: new Float64Array(n * K), k: K };
    for (let p = 0; p < n; p++) {
      for (let a = 0; a < K; a++) {
        out.index[order[p] * K + a] = order[index[p * K + a]];
        out.dist2[order[p] * K + a] = dist2[p * K + a];
      }
    }
    return out;
  }

  private programs(bits: boolean, texels: number, blockWidth: number, blockHeight: number): WebGLProgram[] {
    const key = `${bits} ${texels}`;
    let made = this.made.get(key);
    if (!made) {
      const source = (scan: boolean, head: number): [string, string] => {
        const names = { TEXELS: texels, HEAD: head, BLOCK_WIDTH: blockWidth, BLOCK_HEIGHT: blockHeight };
        const defines = Object.entries(names).map(([name, value]) => `#define ${name} ${value}\n`);
        return [EVERYWHERE, `#version 300 es\n${bits ? '#define BITS\n' : ''}${scan ? '#define SCAN\n' : ''}${defines.join('')}${FRAGMENT}`];
      };
      // The numbers of a vector are sorted by importance: after three quarters almost all candidates are known to be too far.
      const head = bits ? texels : texels - 2 * Math.round(texels / 8);
      made = programs(this.gl, [source(true, texels), source(true, head), source(false, texels)]);
      this.made.set(key, made);
    }
    return made;
  }

  private texture(internal: number, width: number, height: number, content?: Parameters<typeof texture>[4]): WebGLTexture {
    const made = texture(this.gl, internal, width, height, content);
    this.textures.push(made);
    return made;
  }

  /** The vectors as rows, one below the other in columns of 4096, so that those of a cell are read together. */
  private columns(rows: Uint32Array, n: number, texels: number): WebGLTexture {
    const { gl } = this;
    const made = this.texture(gl.RGBA32UI, Math.ceil(n / 4096) * texels, 4096);
    for (let from = 0; from < n; from += 4096) {
      const to = Math.min(n, from + 4096);
      const part = rows.subarray(4 * from * texels, 4 * to * texels);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, (from / 4096) * texels, 0, texels, to - from, gl.RGBA_INTEGER, gl.UNSIGNED_INT, part);
    }
    return made;
  }

  /** The vectors as blocks, 1024 next to each other, so that a single one is read quickly. */
  private blocks(rows: Uint32Array, n: number, texels: number, width: number, height: number): WebGLTexture {
    const { gl } = this;
    const line = 4 * 1024 * width;
    const data = new Uint32Array(Math.ceil(n / 1024) * height * line);
    for (let i = 0; i < n; i++) {
      const block = (i >> 10) * height * line + 4 * (i & 1023) * width;
      for (let t = 0; t < texels; t++) {
        const to = block + (t % height) * line + 4 * Math.floor(t / height);
        for (let c = 0; c < 4; c++) data[to + c] = rows[4 * (i * texels + t) + c];
      }
    }
    return this.texture(gl.RGBA32UI, 1024 * width, data.length / line, { format: gl.RGBA_INTEGER, type: gl.UNSIGNED_INT, data });
  }

  /** Runs a program for all molecules. */
  private async draw(
    program: WebGLProgram,
    n: number,
    into: WebGLTexture[],
    textures: Record<string, WebGLTexture | WebGLTexture[]>,
    numbers: Record<string, number> = {}
  ): Promise<void> {
    const { gl, attachments } = this;
    into.forEach((of, b) => gl.framebufferTexture2D(gl.FRAMEBUFFER, attachments[b], gl.TEXTURE_2D, of, 0));
    gl.drawBuffers(attachments);
    gl.useProgram(program);
    let unit = 0;
    for (const [name, of] of Object.entries(textures)) {
      const units = [of].flat().map((one) => {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, one);
        return unit++;
      });
      gl.uniform1iv(gl.getUniformLocation(program, name), units);
    }
    // Later textures are made on a unit that is not in use.
    gl.activeTexture(gl.TEXTURE0 + unit);
    for (const [name, value] of Object.entries(numbers)) gl.uniform1i(gl.getUniformLocation(program, name), value);
    const height = Math.ceil(n / WIDTH);
    gl.viewport(0, 0, WIDTH, height);
    const lines = Math.max(1, Math.round((PER_DRAW / WIDTH) * Math.min(1, 50_000 / n)));
    const running: WebGLSync[] = [];
    for (let y = 0; y < height; y += lines) {
      if (running.length === AHEAD) await this.finished(running.shift()!);
      gl.scissor(0, y, WIDTH, Math.min(lines, height - y));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (!sync) throw new Error('the graphics card has failed');
      running.push(sync);
      gl.flush();
    }
    for (const sync of running) await this.finished(sync);
  }

  private async finished(sync: WebGLSync): Promise<void> {
    const { gl } = this;
    while (gl.clientWaitSync(sync, 0, 0) === gl.TIMEOUT_EXPIRED) await new Promise((resolve) => setTimeout(resolve, 1));
    gl.deleteSync(sync);
  }

  /** Fills ``out`` with the nearest molecules of all ``n``, or their distances, from the last ``draw``. */
  private read<T extends Int32Array | Float64Array>(out: T, n: number, what: 'distances' | 'molecules'): T {
    const { gl, attachments } = this;
    const k = out.length / n;
    const height = Math.ceil(n / WIDTH);
    const four = new Float32Array(4 * WIDTH * height);
    for (let b = 0; 4 * b < k; b++) {
      gl.readBuffer(attachments[b + (what === 'molecules' ? 4 : 0)]);
      gl.readPixels(0, 0, WIDTH, height, gl.RGBA, gl.FLOAT, four);
      for (let c = 0; c < 4 && 4 * b + c < k; c++) {
        for (let i = 0; i < n; i++) out[i * k + 4 * b + c] = four[4 * i + c];
      }
    }
    if (what === 'molecules' && out.includes(-1 as never)) throw new Error('a molecule has too few others in its cells');
    return out;
  }
}

/** The vectors as whole texels of 16 bytes. Fingerprints hold only 0 and 1 and get a bit per key. */
function pack(vec: Int8Array, n: number, dims: number): { rows: Uint32Array; bits: boolean; texels: number } {
  const bits = vec.every((v) => v === 0 || v === 1);
  const texels = bits ? Math.ceil(dims / 128) : 4 * Math.ceil(dims / 64);
  const bytes = new Uint8Array(16 * n * texels);
  for (let i = 0; i < n; i++) {
    const row = 16 * i * texels;
    if (!bits) bytes.set(vec.subarray(i * dims, (i + 1) * dims), row);
    else for (let d = 0; d < dims; d++) bytes[row + (d >> 3)] |= vec[i * dims + d] << (d & 7);
  }
  return { rows: new Uint32Array(bytes.buffer), bits, texels };
}

/** Whom each molecule is linked to, in 32 numbers each: its neighbours, and up to as many that have it as one. */
function linksOf(index: Int32Array, last: Int32Array | null, n: number, linkTo: Int32Array): Int32Array {
  const links = new Int32Array(LINK_WIDTH * Math.ceil((32 * n) / LINK_WIDTH)).fill(-1);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < K; a++) {
      const j = index[i * K + a];
      let fresh = NEW;
      if (last) for (let b = i * K; b < (i + 1) * K; b++) if (last[b] === j) fresh = 0;
      links[32 * i + a] = linkTo[j] | fresh;
    }
  }
  const linked = new Int32Array(n).fill(K);
  // The closest ones first, in case there are more.
  for (let a = 0; a < K; a++) {
    for (let i = 0; i < n; i++) {
      const j = index[i * K + a];
      if (linked[j] < LINKS) links[32 * j + linked[j]++] = linkTo[i] | (links[32 * i + a] & NEW);
    }
  }
  return links;
}
