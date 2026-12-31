/**
 * Splits molecules into groups of similar ones on the graphics card, after "Scalable Community
 * Detection via Parallel Correlation Clustering" (Shi et al., VLDB 2021), with the weights that make
 * its goal the modularity which Leiden optimises in groups.ts.
 *
 * All molecules look at their neighbours' groups at once and move to the one that gains most. Two
 * that move together can undo each other's gain; the paper lets processors work out of step, here a
 * random half rests in each pass. When little moves any more, the groups are grouped themselves (few
 * enough for the processor), and then the single molecules are corrected once more.
 */
import Random from 'java-random';
import { Clustering, LeidenAlgorithm, Network } from 'networkanalysis-ts';
import { EVERYWHERE, fence, finished, openGpu, programs, texture } from './gpu';
import type { Neighbours } from './neighbours';

/** Passes at most before and after the groups are grouped. More before leave less work for the processor, but slightly worse groups. */
const FIRST = 24;
const LAST = 16;
/** Look every this many passes how many molecules moved, and end when it is less than this share per pass. */
const CHECK = 4;
const SETTLED = 0.002;
/** Rounds of Leiden for the groups. */
const ROUNDS = 3;
/** The algorithm's default for how freely it explores. */
const RANDOMNESS = 0.01;
/** Gives a view the same groups every time. */
const SEED = 1;
/** Width of the textures with one pixel per molecule, and of the one with the links. */
const WIDTH = 256;
const LINK_WIDTH = 2048;

const COMMON = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp isampler2D;
ivec2 at(int i) { return ivec2(i & ${WIDTH - 1}, i >> ${Math.log2(WIDTH)}); }
`;

const MOVE = `${COMMON}
uniform sampler2D u_state;   // group, and the links of all its members
uniform isampler2D u_links;  // four per texel, -1 for none
uniform isampler2D u_rows;   // first texel and number of links
uniform float u_scale;       // 1 / links of all molecules
uniform int u_pass;
out vec4 o_group;

uint mixed(uint x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
vec4 L0 = vec4(-1), L1 = vec4(-1), L2 = vec4(-1), L3 = vec4(-1);
vec4 T0, T1, T2, T3, C0 = vec4(0), C1 = vec4(0), C2 = vec4(0), C3 = vec4(0);
float own = 0.0;
int from, texels, turn;

ivec4 link(int t) {
  t += turn;
  if (t >= texels) t -= texels;
  t += from;
  return texelFetch(u_links, ivec2(t & ${LINK_WIDTH - 1}, t >> ${Math.log2(LINK_WIDTH)}), 0);
}
void count(vec4 v, float me) {
#define ALL(L) (vec4(equal(L, v.xxxx)) + vec4(equal(L, v.yyyy)) + vec4(equal(L, v.zzzz)) + vec4(equal(L, v.wwww)))
  C0 += ALL(L0); C1 += ALL(L1); C2 += ALL(L2); C3 += ALL(L3);
  own += dot(vec4(equal(v, vec4(me))), vec4(1));
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 mine = texelFetch(u_state, p, 0).xy;
  o_group = vec4(mine.x, 0, 0, 0);
  // Neighbouring pixels are worked on together, so they move or rest together.
  uint chance = mixed(uint((p.y >> 2) * 32 + (p.x >> 3)) + mixed(uint(u_pass)));
  if ((chance & 1u) == 0u) return;
  ivec2 row = texelFetch(u_rows, p, 0).xy;
  from = row.x;
  texels = (row.y + 3) >> 2;
  // Which 16 neighbours' groups come into question changes from pass to pass; their links are always counted in full.
  turn = texels > 4 ? int((chance >> 8) % uint(texels)) : 0;
#define LOAD(t, L, T) if (texels > t) { ivec4 j = link(t); ivec4 k = max(j, 0); \\
    vec2 a = texelFetch(u_state, at(k.x), 0).xy, b = texelFetch(u_state, at(k.y), 0).xy, c = texelFetch(u_state, at(k.z), 0).xy, d = texelFetch(u_state, at(k.w), 0).xy; \\
    L = mix(vec4(a.x, b.x, c.x, d.x), vec4(-1), lessThan(j, ivec4(0))); T = vec4(a.y, b.y, c.y, d.y); }
  LOAD(0, L0, T0) LOAD(1, L1, T1) LOAD(2, L2, T2) LOAD(3, L3, T3)
  count(L0, mine.x); count(L1, mine.x); count(L2, mine.x); count(L3, mine.x);
  for (int t = 4; t < texels; t++) {
    ivec4 j = link(t), k = max(j, 0);
    vec4 v = vec4(texelFetch(u_state, at(k.x), 0).x, texelFetch(u_state, at(k.y), 0).x, texelFetch(u_state, at(k.z), 0).x, texelFetch(u_state, at(k.w), 0).x);
    count(mix(v, vec4(-1), lessThan(j, ivec4(0))), mine.x);
  }
  float links = float(row.y), pull = links * u_scale;
  float best = own - pull * (mine.y - links) + 1e-4, group = mine.x;
#define TRY(L, T, C, I) if (L.I >= 0.0 && L.I != mine.x) { float g = C.I - pull * T.I; if (g > best) { best = g; group = L.I; } }
#define TRY4(L, T, C) TRY(L, T, C, x) TRY(L, T, C, y) TRY(L, T, C, z) TRY(L, T, C, w)
  TRY4(L0, T0, C0) TRY4(L1, T1, C1) TRY4(L2, T2, C2) TRY4(L3, T3, C3)
  o_group.x = group;
}`;

/** Adds the links of every molecule to its group. */
const SUM = `${COMMON}
uniform sampler2D u_groups;
uniform isampler2D u_rows;
uniform vec2 u_size;
flat out float v_links;
void main() {
  ivec2 me = at(gl_VertexID);
  v_links = float(texelFetch(u_rows, me, 0).y);
  vec2 to = vec2(at(int(texelFetch(u_groups, me, 0).x))) + 0.5;
  gl_Position = vec4(to / u_size * 2.0 - 1.0, 0, 1);
  gl_PointSize = 1.0;
}`;
const SUM_FRAGMENT = `${COMMON}
flat in float v_links;
out vec4 o;
void main() { o = vec4(v_links, 0, 0, 0); }`;

/** Puts the sum next to each molecule's group, so that both are read at once. */
const STATE = `${COMMON}
uniform sampler2D u_groups;
uniform sampler2D u_sums;
out vec4 o;
void main() {
  float g = texelFetch(u_groups, ivec2(gl_FragCoord.xy), 0).x;
  o = vec4(g, texelFetch(u_sums, at(int(g)), 0).x, 0, 0);
}`;

/** ``first`` is the first link of each molecule, ``to`` where the links lead. */
type Graph = { n: number; first: Int32Array; to: Int32Array };

/** Each molecule linked to its ``k`` nearest ones and to those that have it as one, every pair once. */
function graphOf({ index, k }: Neighbours): Graph {
  const n = index.length / k;
  const mutual = new Uint8Array(n * k);
  const first = new Int32Array(n + 1);
  for (let i = 0, e = 0; i < n; i++) {
    first[i + 1] += k;
    for (let a = 0; a < k; a++, e++) {
      const j = index[e];
      let both = 0;
      for (let b = j * k; b < (j + 1) * k; b++) if (index[b] === i) both = 1;
      mutual[e] = both;
      if (!both) first[j + 1]++;
    }
  }
  for (let i = 0; i < n; i++) first[i + 1] += first[i];
  const next = first.slice();
  const to = new Int32Array(first[n]);
  for (let i = 0; i < n; i++) for (let a = 0; a < k; a++) to[next[i]++] = index[i * k + a];
  for (let i = 0, e = 0; i < n; i++) for (let a = 0; a < k; a++, e++) if (!mutual[e]) to[next[index[e]]++] = i;
  return { n, first, to };
}

/** Numbers the groups from 0 without gaps; returns how many there are. */
function renumber(groups: Int32Array): number {
  const n = groups.length;
  const name = new Int32Array(n).fill(-1);
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (name[groups[i]] < 0) name[groups[i]] = count++;
    groups[i] = name[groups[i]];
  }
  return count;
}

/** Groups the groups with Leiden. */
function groupGroups({ n, first, to }: Graph, groups: Int32Array) {
  const count = renumber(groups);
  const start = new Int32Array(count + 1);
  for (let i = 0; i < n; i++) start[groups[i] + 1]++;
  for (let c = 0; c < count; c++) start[c + 1] += start[c];
  const next = start.slice();
  const members = new Int32Array(n);
  for (let i = 0; i < n; i++) members[next[groups[i]]++] = i;
  const weight = new Float64Array(count);
  const nodeWeights = new Array<number>(count).fill(0);
  const firstNeighborIndices = [0];
  const neighbors: number[] = [];
  const edgeWeights: number[] = [];
  for (let c = 0; c < count; c++) {
    const others: number[] = [];
    for (let m = start[c]; m < start[c + 1]; m++) {
      const i = members[m];
      nodeWeights[c] += first[i + 1] - first[i];
      for (let e = first[i]; e < first[i + 1]; e++) {
        const d = groups[to[e]];
        if (d === c) continue;
        if (weight[d]++ === 0) others.push(d);
      }
    }
    others.sort((a, b) => a - b);
    for (const d of others) {
      neighbors.push(d);
      edgeWeights.push(weight[d]);
      weight[d] = 0;
    }
    firstNeighborIndices.push(neighbors.length);
  }
  const network = new Network({ nNodes: count, nodeWeights, firstNeighborIndices, neighbors, edgeWeights, checkIntegrity: false });
  const leiden = new LeidenAlgorithm();
  leiden.initializeBasedOnResolutionAndNIterationsAndRandomnessAndRandom(1 / to.length, ROUNDS, RANDOMNESS, new Random(SEED));
  const clustering = new Clustering({ nNodes: count });
  leiden.improveClustering(network, clustering);
  const of = clustering.getClusters();
  for (let i = 0; i < n; i++) groups[i] = of[groups[i]];
}

/**
 * Makes every group connected, which moving many at once does not promise: a piece without a link to
 * the rest of its group joins the group it has most links to.
 */
function mend({ n, first, to }: Graph, groups: Int32Array) {
  const piece = new Int32Array(n).fill(-1);
  const members = new Int32Array(n);
  const start = [0];
  /** The largest piece of each group. */
  const main = new Int32Array(n).fill(-1);
  let end = 0;
  for (let i = 0; i < n; i++) {
    if (piece[i] >= 0) continue;
    const p = start.length - 1;
    piece[i] = p;
    members[end++] = i;
    for (let m = start[p]; m < end; m++) {
      for (let e = first[members[m]]; e < first[members[m] + 1]; e++) {
        const j = to[e];
        if (piece[j] >= 0 || groups[j] !== groups[i]) continue;
        piece[j] = p;
        members[end++] = j;
      }
    }
    start.push(end);
    const before = main[groups[i]];
    if (before < 0 || end - start[p] > start[before + 1] - start[before]) main[groups[i]] = p;
  }
  let free = groups.reduce((a, b) => Math.max(a, b), 0) + 1;
  for (let p = 0; p + 1 < start.length; p++) {
    const own = groups[members[start[p]]];
    if (main[own] === p) continue;
    const links = new Map<number, number>();
    for (let m = start[p]; m < start[p + 1]; m++) {
      for (let e = first[members[m]]; e < first[members[m] + 1]; e++) {
        // Only the large pieces stay where they are.
        const g = groups[to[e]];
        if (g !== own && main[g] === piece[to[e]]) links.set(g, (links.get(g) ?? 0) + 1);
      }
    }
    // Without any link it stays a group of its own.
    const [best] = [...links].sort((a, b) => b[1] - a[1])[0] ?? [free++];
    for (let m = start[p]; m < start[p + 1]; m++) groups[members[m]] = best;
  }
}

export class GpuGroups {
  private readonly gl = openGpu();
  private readonly made: WebGLProgram[];

  /** Throws when the browser cannot provide it. */
  constructor() {
    const { gl } = this;
    this.made = programs(gl, [
      [EVERYWHERE, MOVE],
      [SUM, SUM_FRAGMENT],
      [EVERYWHERE, STATE]
    ]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, gl.createFramebuffer());
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.clearColor(0, 0, 0, 0);
  }

  /** The group of each molecule, for one request at a time. Throws when the graphics card fails. */
  async find(neighbours: Neighbours): Promise<Int32Array> {
    const { gl } = this;
    const graph = graphOf(neighbours);
    const { n } = graph;
    const height = Math.ceil(n / WIDTH);
    const { rows, links } = pack(graph, height);
    const integers = { type: gl.INT };
    const u_rows = texture(gl, gl.RG32I, WIDTH, height, { ...integers, format: gl.RG_INTEGER, data: rows });
    const u_links = texture(gl, gl.RGBA32I, LINK_WIDTH, links.length / 4 / LINK_WIDTH, { ...integers, format: gl.RGBA_INTEGER, data: links });
    const u_sums = texture(gl, gl.R32F, WIDTH, height);
    const u_state = texture(gl, gl.RG32F, WIDTH, height);
    /** The group of each molecule before and after a pass. */
    let [now, then] = [0, 1].map(() => texture(gl, gl.R32F, WIDTH, height));
    const [move, sum, state] = this.made;
    gl.useProgram(move);
    gl.uniform1f(gl.getUniformLocation(move, 'u_scale'), 1 / graph.to.length);
    gl.useProgram(sum);
    gl.uniform2f(gl.getUniformLocation(sum, 'u_size'), WIDTH, height);
    gl.viewport(0, 0, WIDTH, height);

    const groups = Int32Array.from({ length: n }, (_, i) => i);
    const pixels = new Float32Array(4 * WIDTH * height);
    let pass = 0;
    /** Moves the molecules, starting from ``groups`` and leaving the result there. */
    const run = async (most: number) => {
      const start = new Float32Array(WIDTH * height);
      start.set(groups);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, now);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, WIDTH, height, gl.RED, gl.FLOAT, start);
      let moved = n;
      for (let done = 0; done < most && moved > SETTLED * CHECK * n; done += CHECK) {
        for (let c = 0; c < CHECK; c++) {
          this.draw(sum, u_sums, { u_groups: now, u_rows }, n);
          this.draw(state, u_state, { u_groups: now, u_sums });
          gl.useProgram(move);
          gl.uniform1i(gl.getUniformLocation(move, 'u_pass'), pass++);
          this.draw(move, then, { u_state, u_links, u_rows });
          [now, then] = [then, now];
        }
        await finished(gl, fence(gl));
        gl.readPixels(0, 0, WIDTH, height, gl.RGBA, gl.FLOAT, pixels);
        moved = 0;
        for (let i = 0; i < n; i++) {
          if (groups[i] !== pixels[4 * i]) moved++;
          groups[i] = pixels[4 * i];
        }
      }
      const error = gl.getError();
      if (error || gl.isContextLost()) throw new Error(`the graphics card has failed (${error})`);
    };
    await run(FIRST);
    groupGroups(graph, groups);
    await run(LAST);
    for (const of of [u_rows, u_links, u_sums, u_state, now, then]) gl.deleteTexture(of);
    mend(graph, groups);
    renumber(groups);
    return groups;
  }

  destroy() {
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }

  /** Fills a texture; with ``points``, by adding up one point per molecule. */
  private draw(program: WebGLProgram, into: WebGLTexture, textures: Record<string, WebGLTexture>, points = 0) {
    const { gl } = this;
    gl.useProgram(program);
    Object.entries(textures).forEach(([name, of], unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, of);
      gl.uniform1i(gl.getUniformLocation(program, name), unit);
    });
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, into, 0);
    if (!points) {
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      return;
    }
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.drawArrays(gl.POINTS, 0, points);
    gl.disable(gl.BLEND);
  }
}

/** The links for the graphics card, four per texel: where those of each molecule start and how many there are, and the links. */
function pack({ n, first, to }: Graph, height: number): { rows: Int32Array; links: Int32Array } {
  const rows = new Int32Array(2 * WIDTH * height);
  let texels = 0;
  for (let i = 0; i < n; i++) {
    rows[2 * i] = texels;
    rows[2 * i + 1] = first[i + 1] - first[i];
    texels += Math.ceil(rows[2 * i + 1] / 4);
  }
  const links = new Int32Array(4 * LINK_WIDTH * Math.ceil(texels / LINK_WIDTH)).fill(-1);
  for (let i = 0; i < n; i++) links.set(to.subarray(first[i], first[i + 1]), 4 * rows[2 * i]);
  return { rows, links };
}
