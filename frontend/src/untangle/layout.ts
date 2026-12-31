/**
 * Rearranges the molecules of one view from their high-dimensional vectors.
 *
 * Neighbours pull each other close and random dots push each other away, with
 * the sampled t-SNE loss (InfoNC-t-SNE, Damrich et al. 2023, also used by the
 * fast variant of DREAMS, Kury et al. 2026): the push depends on how crowded a
 * dot's surroundings are. That sorts out who is next to whom. For the large
 * structure, molecules at a medium distance pull each other too, the mid-near
 * pairs of PaCMAP (Wang et al. 2021). Two things keep the map recognisable: the
 * layout starts from the map, and a spring pulls every dot back towards its
 * place there. Pure functions, run in layout.worker.ts.
 */

/** Neighbours per molecule. */
export const K = 15;
/** Standard deviation of the start layout; larger spreads clusters less and keeps the map's shape. */
const START_SCALE = 25;
/**
 * How much each goal matters, from 0 to 1: similar molecules side by side, an overall
 * arrangement by similarity, and dots that stay near their place on the map. The goals
 * compete, so only the differences between them count.
 */
export type Goals = { near: number; overall: number; stay: number };
export const BALANCED: Goals = { near: 0.5, overall: 0.5, stay: 0.5 };
/** Strength per round, relative to the step size: sorting out the neighbours, the pull between mid-near molecules, and the spring back to the map. */
export type Pulls = { near: number; middle: number; spring: number };
const BALANCED_PULLS: Pulls = { near: 1, middle: 0.01, spring: 0.03 };
/** The end of the scale is this many times stronger than its middle, and the start this many times weaker. */
const RANGE = 8;
/** Mid-near pairs per molecule, and how many random molecules each is chosen from (both as in PaCMAP). */
const MIDDLE = 5;
const CANDIDATES = 6;
/** Random dots that push per attraction. More come closer to exact t-SNE and take longer. */
const PUSHES = 20;
/** Rounds with shrinking steps that let the dots come to rest. */
const SETTLE_ROUNDS = 30;
/** Size of the steps in a round; smaller steps make the dots calmer. */
const stepSize = (round: number) => 1 / (1 + round / 50);
/** When the goals change, the steps are at least as large as in this round, so that the dots follow quickly. */
const FOLLOW_ROUND = 50;

/** Random triples of molecules used to judge the large-scale arrangement. */
const TRIPLES = 20_000;

/** The pulls that serve the goals, as strong as they can be without making the dots jump. */
export function pullsFor({ near, overall, stay }: Goals): Pulls {
  const [a, b, c] = [near, overall, stay].map((goal) => RANGE ** (2 * goal - 1));
  const most = Math.min(1 / a, RANGE / b, RANGE / c);
  return {
    near: BALANCED_PULLS.near * a * most,
    middle: BALANCED_PULLS.middle * b * most,
    spring: BALANCED_PULLS.spring * c * most
  };
}

export type Neighbours = { index: Int32Array; dist2: Float64Array; k: number };

/** Keep the k smallest of a stream of (distance, id) pairs, ascending. */
function insert(dist: Float64Array, ids: Int32Array, size: number, d: number, id: number): number {
  const k = dist.length;
  let p = size < k ? size : k - 1;
  while (p > 0 && dist[p - 1] > d) {
    dist[p] = dist[p - 1];
    ids[p] = ids[p - 1];
    p--;
  }
  dist[p] = d;
  ids[p] = id;
  return Math.min(k, size + 1);
}

/** Fingerprints, 32 keys to a number, or null when the vectors hold more than 0 and 1. */
function packed(vec: Int8Array, n: number, dims: number): Int32Array | null {
  const words = Math.ceil(dims / 32);
  const out = new Int32Array(n * words);
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < dims; d++) {
      const v = vec[i * dims + d];
      if (v === 1) out[i * words + (d >> 5)] |= 1 << (d & 31);
      else if (v !== 0) return null;
    }
  }
  return out;
}

/** How many keys differ between all pairs of fingerprints: their squared Euclidean distance. */
function distances(keys: Int32Array, n: number): Int32Array {
  const all = new Int32Array(n * n);
  const words = keys.length / n;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let s = 0;
      for (let a = i * words, b = j * words, end = a + words; a < end; a++, b++) {
        // Count the bits that differ.
        let v = keys[a] ^ keys[b];
        v -= (v >>> 1) & 0x55555555;
        v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
        s += Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
      }
      all[i * n + j] = all[j * n + i] = s;
    }
  }
  return all;
}

/** Numbers added to a distance before checking whether the pair can still be among the nearest. */
const STEP = 32;

/** Exact nearest neighbours by squared Euclidean distance between int8 vectors. */
export function nearest(vec: Int8Array, n: number, dims: number, k = Math.min(K, n - 1)): Neighbours {
  const index = new Int32Array(n * k);
  const dist2 = new Float64Array(n * k);
  const dist = new Float64Array(k);
  const ids = new Int32Array(k);
  const keys = packed(vec, n, dims);
  const all = keys && distances(keys, n);
  for (let i = 0; i < n; i++) {
    let size = 0;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const far = size < k ? Infinity : dist[k - 1];
      let s = 0;
      if (all) s = all[i * n + j];
      else {
        // PCA puts the numbers that differ most first, so most pairs are out after a few steps.
        for (let a = i * dims, b = j * dims, end = a + dims; a < end && s < far; ) {
          for (const stop = Math.min(end, a + STEP); a < stop; a++, b++) {
            const d = vec[a] - vec[b];
            s += d * d;
          }
        }
      }
      if (s < far) size = insert(dist, ids, size, s, j);
    }
    index.set(ids, i * k);
    dist2.set(dist, i * k);
  }
  return { index, dist2, k };
}

/** UMAP's symmetric edge weights: each point's neighbours, scaled to its own local distances. */
function edges({ index, dist2, k }: Neighbours, n: number) {
  const target = Math.log2(k);
  const weights = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    const gap = (a: number) => Math.max(0, Math.sqrt(dist2[i * k + a]) - Math.sqrt(dist2[i * k]));
    let lo = 0;
    let hi = Infinity;
    let sigma = 1;
    for (let t = 0; t < 40; t++) {
      let sum = 0;
      for (let a = 0; a < k; a++) sum += Math.exp(-gap(a) / sigma);
      if (sum > target) hi = sigma;
      else lo = sigma;
      sigma = hi === Infinity ? sigma * 2 : (lo + hi) / 2;
    }
    for (let a = 0; a < k; a++) {
      const j = index[i * k + a];
      const w = Math.exp(-gap(a) / sigma);
      const key = i < j ? i * n + j : j * n + i;
      const other = weights.get(key) ?? 0;
      weights.set(key, other + w - other * w);
    }
  }
  const from = new Int32Array(weights.size);
  const to = new Int32Array(weights.size);
  /** Chance of using the edge in a round, as a 32-bit threshold. */
  const chance = new Uint32Array(weights.size);
  let e = 0;
  for (const [key, w] of weights) {
    from[e] = Math.floor(key / n);
    to[e] = key % n;
    chance[e++] = Math.min(4294967295, w * 4294967296);
  }
  return { from, to, chance };
}

/** Squared distance between two molecules' vectors. */
function apart(vec: Int8Array, dims: number, i: number, j: number): number {
  let s = 0;
  for (let d = 0; d < dims; d++) s += (vec[i * dims + d] - vec[j * dims + d]) ** 2;
  return s;
}

/** Random whole numbers below ``n``; for preparations only, too slow for the rounds. */
function dice(n: number, seed: number) {
  return () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) % n;
  };
}

/** For each molecule ``MIDDLE`` partners, each the second most similar of a few random ones. */
function midNear(vec: Int8Array, n: number, dims: number): Int32Array {
  const roll = dice(n, 7);
  const pairs = new Int32Array(n * MIDDLE);
  const dist = new Float64Array(2);
  const ids = new Int32Array(2);
  for (let p = 0; p < pairs.length; p++) {
    const i = Math.floor(p / MIDDLE);
    let size = 0;
    for (let c = 0; c < CANDIDATES; c++) {
      let j = roll();
      while (j === i) j = roll();
      const s = apart(vec, dims, i, j);
      if (size < 2 || s < dist[1]) size = insert(dist, ids, size, s, j);
    }
    pairs[p] = ids[1];
  }
  return pairs;
}

/**
 * The layout of one view, computed round by round so that it can be watched and
 * stopped. The same input always gives the same places.
 */
export class Arranger {
  /** Rounds done, without those that let the dots settle. */
  rounds = 0;
  /** Sets the size of the steps: the rounds done, or fewer after a change of the pulls. */
  private cooled = 0;
  private seed = 1;
  private readonly n: number;
  private readonly center: [number, number];
  /** Map units per layout unit. */
  private readonly unit: number;
  private readonly home: Float64Array;
  private pos: Float64Array;
  private readonly links: ReturnType<typeof edges>;
  private readonly middle: Int32Array;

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
    this.unit = Math.sqrt(variance) / START_SCALE || 1;
    this.home = Float64Array.from(xy, (v, a) => (v - this.center[a % 2]) / this.unit);
    this.pos = this.home.slice();
    this.links = edges(neighbours, n);
    this.middle = midNear(vec, n, dims);
  }

  /** Go on with other pulls. */
  weigh(pulls: Pulls) {
    this.pulls = pulls;
    this.cooled = Math.min(this.cooled, FOLLOW_ROUND);
  }

  /** One more round. */
  advance() {
    this.rounds++;
    this.round(stepSize(this.cooled++));
  }

  /** Places after the dots have come to rest; the layout itself can go on from before that. */
  settled(): Float32Array {
    const { pos, seed } = this;
    this.pos = pos.slice();
    const step = stepSize(this.cooled);
    for (let r = 1; r <= SETTLE_ROUNDS; r++) this.round(step * (1 - r / (SETTLE_ROUNDS + 1)));
    const out = this.places();
    this.pos = pos;
    this.seed = seed;
    return out;
  }

  /** Current places in map coordinates. The pulls draw the dots together, so they are spread as far as on the map again. */
  places(): Float32Array {
    const { n, pos, center } = this;
    const mean = [0, 0];
    pos.forEach((v, a) => (mean[a % 2] += v / n));
    const spread = Math.sqrt(pos.reduce((s, v, a) => s + (v - mean[a % 2]) ** 2, 0) / (2 * n));
    const unit = (this.unit * START_SCALE) / (spread || START_SCALE);
    return Float32Array.from(pos, (v, a) => center[a % 2] + (v - mean[a % 2]) * unit);
  }

  private round(step: number) {
    const { n, pos, home, middle, pulls } = this;
    const { from, to, chance } = this.links;
    const awayX = new Float64Array(PUSHES);
    const awayY = new Float64Array(PUSHES);
    const near = new Float64Array(PUSHES);
    // The random numbers (xorshift32) are written out in the loop: a helper
    // function made this several times slower in Chromium.
    let seed = this.seed;
    const sort = 2 * step * pulls.near;
    for (let e = 0; e < from.length; e++) {
      seed ^= seed << 13;
      seed ^= seed >>> 17;
      seed ^= seed << 5;
      if (seed >>> 0 > chance[e]) continue;
      for (let side = 0; side < 2; side++) {
        const i = side ? to[e] : from[e];
        const j = side ? from[e] : to[e];
        let x = pos[2 * i];
        let y = pos[2 * i + 1];
        const dx = x - pos[2 * j];
        const dy = y - pos[2 * j + 1];
        // How near the neighbour and the random dots are, from 1 (same place) to 0.
        const q = 1 / (1 + dx * dx + dy * dy);
        let sum = q;
        for (let c = 0; c < PUSHES; c++) {
          seed ^= seed << 13;
          seed ^= seed >>> 17;
          seed ^= seed << 5;
          const r = (seed >>> 0) % n;
          const ax = x - pos[2 * r];
          const ay = y - pos[2 * r + 1];
          const a = r === i ? 0 : 1 / (1 + ax * ax + ay * ay);
          awayX[c] = ax;
          awayY[c] = ay;
          near[c] = a;
          sum += a;
        }
        const pull = sort * q * (1 - q / sum);
        x -= pull * dx;
        y -= pull * dy;
        pos[2 * j] += pull * dx;
        pos[2 * j + 1] += pull * dy;
        const push = sort / sum;
        for (let c = 0; c < PUSHES; c++) {
          const p = push * near[c] * near[c];
          x += p * awayX[c];
          y += p * awayY[c];
        }
        pos[2 * i] = x;
        pos[2 * i + 1] = y;
      }
    }
    this.seed = seed;
    const back = pulls.spring * step;
    for (let a = 0; a < 2 * n; a++) pos[a] += back * (home[a] - pos[a]);
    const together = pulls.middle * step;
    for (let p = 0; p < middle.length; p++) {
      const i = Math.floor(p / MIDDLE);
      const j = middle[p];
      const dx = together * (pos[2 * j] - pos[2 * i]);
      const dy = together * (pos[2 * j + 1] - pos[2 * i + 1]);
      pos[2 * i] += dx;
      pos[2 * i + 1] += dy;
      pos[2 * j] -= dx;
      pos[2 * j + 1] -= dy;
    }
  }
}

/** Share of each molecule's nearest neighbours that are also its nearest dots in ``xy``. */
export function neighboursShown({ index, k }: Neighbours, xy: Float32Array): number {
  const n = xy.length / 2;
  const dist = new Float64Array(k);
  const ids = new Int32Array(k);
  let hits = 0;
  for (let i = 0; i < n; i++) {
    let size = 0;
    for (let j = 0; j < n; j++) {
      const d = (xy[2 * i] - xy[2 * j]) ** 2 + (xy[2 * i + 1] - xy[2 * j + 1]) ** 2;
      if (j !== i && (size < k || d < dist[k - 1])) size = insert(dist, ids, size, d, j);
    }
    for (let a = 0; a < k; a++) if (index.subarray(i * k, (i + 1) * k).includes(ids[a])) hits++;
  }
  return hits / (n * k);
}

/** How far the dots are from their places ``from``: the median distance. */
export function moved(from: Float32Array, xy: Float32Array): number {
  const far = Float64Array.from({ length: xy.length / 2 }, (_, i) => Math.hypot(xy[2 * i] - from[2 * i], xy[2 * i + 1] - from[2 * i + 1]));
  return far.sort()[far.length >> 1];
}

/**
 * For judging the large-scale arrangement: a function that gives the share of
 * random triples in which the molecule more similar to the first is also the
 * nearer dot in ``xy``. Guessing gets half.
 */
export function overallShown(vec: Int8Array, n: number, dims: number): (xy: Float32Array) => number {
  const roll = dice(n, 11);
  const triples: [number, number, number][] = [];
  while (triples.length < TRIPLES) {
    const [i, j, k] = [roll(), roll(), roll()];
    const gap = apart(vec, dims, i, k) - apart(vec, dims, i, j);
    // The more similar one comes second.
    if (i !== j && i !== k && gap !== 0) triples.push(gap > 0 ? [i, j, k] : [i, k, j]);
  }
  return (xy) => {
    const far = (i: number, j: number) => (xy[2 * i] - xy[2 * j]) ** 2 + (xy[2 * i + 1] - xy[2 * j + 1]) ** 2;
    return triples.filter(([i, j, k]) => far(i, j) < far(i, k)).length / TRIPLES;
  };
}
