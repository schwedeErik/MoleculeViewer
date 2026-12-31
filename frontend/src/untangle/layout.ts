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
import { between, insert, type Neighbours } from './neighbours';

/**
 * Standard deviation of the start layout for ``n`` molecules. In a wider one the neighbours sort
 * themselves out better but need more rounds. More molecules need more room; growing with the
 * square root of their number would keep them as dense, but takes too long to get anywhere.
 */
export const startScale = (n: number) => 40 * (n / 2000) ** 0.3;
/**
 * How much each goal matters, from 0 to 1: similar molecules side by side, an overall
 * arrangement by similarity, and dots that stay near their place on the map. The goals
 * compete, so only the differences between them count.
 */
export type Goals = { near: number; overall: number; stay: number };
export const BALANCED: Goals = { near: 0.5, overall: 0.5, stay: 0.5 };
/**
 * Strength per round, relative to the step size: sorting out the neighbours, the pull between
 * mid-near molecules, and the spring back to the map. The last two grow with the distance, so they
 * are given for a layout with standard deviation 1.
 */
export type Pulls = { near: number; middle: number; spring: number };
const BALANCED_PULLS: Pulls = { near: 1, middle: 0.25, spring: 0.75 };
/** The end of the scale is this many times stronger than its middle, and the start this many times weaker. */
const RANGE = 8;
/**
 * The other two pulls never get weaker than this, compared with the balanced mix. Without them the dots
 * drift apart, and fewer similar molecules end up side by side: 18% instead of 28% in a view of 2,000.
 */
const LEAST_MIDDLE = 1 / 4;
const LEAST_SPRING = 1 / 2;
/** Mid-near pairs per molecule, and how many random molecules each is chosen from (both as in PaCMAP). */
export const MIDDLE = 5;
const CANDIDATES = 6;
/** Random dots that push per attraction. More come closer to exact t-SNE and take longer. */
const PUSHES = 20;
/**
 * How many dots each of those stands for. The more dots there are, the fewer of the random ones
 * are close enough to push; without this the dots of a large view pile up.
 */
const pushWeight = (n: number) => Math.max(1, n / 700);
/** Rounds with shrinking steps that let the dots come to rest; fewer for many, or it would take too long. */
const settleRounds = (n: number) => Math.round(Math.min(30, Math.max(8, 30 * Math.sqrt(2000 / n))));
/** Size of the steps in a round; smaller steps make the dots calmer. */
const stepSize = (round: number) => 1 / (1 + round / 50);
/** When the goals change, the steps are at least as large as in this round, so that the dots follow quickly. */
const FOLLOW_ROUND = 50;

/** Random triples of molecules used to judge the large-scale arrangement. */
const TRIPLES = 20_000;
/** Molecules whose neighbours are looked up to judge how many of them the layout shows. */
const JUDGED = 2000;

/** The pulls that serve the goals, as strong as they can be without making the dots jump. */
export function pullsFor({ near, overall, stay }: Goals): Pulls {
  const [a, b, c] = [near, overall, stay].map((goal) => RANGE ** (2 * goal - 1));
  const middle = Math.max(b / a, LEAST_MIDDLE);
  const spring = Math.max(c / a, LEAST_SPRING);
  const most = Math.min(1, RANGE / middle, RANGE / spring);
  return { near: BALANCED_PULLS.near * most, middle: BALANCED_PULLS.middle * middle * most, spring: BALANCED_PULLS.spring * spring * most };
}

/** UMAP's symmetric edge weights: each point's neighbours, scaled to its own local distances. */
export function edges({ index, dist2, k }: Neighbours, n: number) {
  const target = Math.log2(k);
  const weights = new Float64Array(n * k);
  const gaps = new Float64Array(k);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < k; a++) gaps[a] = Math.max(0, Math.sqrt(dist2[i * k + a]) - Math.sqrt(dist2[i * k]));
    let lo = 0;
    let hi = Infinity;
    let sigma = 1;
    for (let t = 0; t < 40; t++) {
      let sum = 0;
      for (let a = 0; a < k; a++) sum += Math.exp(-gaps[a] / sigma);
      if (Math.abs(sum - target) < 1e-5) break;
      if (sum > target) hi = sigma;
      else lo = sigma;
      sigma = hi === Infinity ? sigma * 2 : (lo + hi) / 2;
    }
    for (let a = 0; a < k; a++) weights[i * k + a] = Math.exp(-gaps[a] / sigma);
  }
  const from = new Int32Array(n * k);
  const to = new Int32Array(n * k);
  /** Chance of using the edge in a round, as a 32-bit threshold. */
  const chance = new Uint32Array(n * k);
  let e = 0;
  for (let i = 0; i < n; i++) {
    for (let a = i * k; a < (i + 1) * k; a++) {
      const j = index[a];
      let w = weights[a];
      for (let b = j * k; b < (j + 1) * k; b++) {
        // Each is a neighbour of the other: one edge, at the turn of the first of them.
        if (index[b] === i) w = j < i ? 0 : w + weights[b] - w * weights[b];
      }
      if (w === 0) continue;
      from[e] = Math.min(i, j);
      to[e] = Math.max(i, j);
      chance[e++] = Math.min(4294967295, w * 4294967296);
    }
  }
  return { from: from.subarray(0, e), to: to.subarray(0, e), chance: chance.subarray(0, e) };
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
export function midNear(vec: Int8Array, n: number, dims: number): Int32Array {
  const roll = dice(n, 7);
  const apart = between(vec, n, dims);
  const pairs = new Int32Array(n * MIDDLE);
  const dist = new Float64Array(2);
  const ids = new Int32Array(2);
  for (let p = 0; p < pairs.length; p++) {
    const i = Math.floor(p / MIDDLE);
    let size = 0;
    for (let c = 0; c < CANDIDATES; c++) {
      let j = roll();
      while (j === i) j = roll();
      const s = apart(i, j);
      if (size < 2 || s < dist[1]) size = insert(dist, ids, size, s, j);
    }
    pairs[p] = ids[1];
  }
  return pairs;
}

/** A layout of one view, computed round by round so that it can be watched and stopped. */
export interface Layout {
  /** Rounds done, without those that let the dots settle. */
  rounds: number;
  /** Go on with other pulls. */
  weigh(pulls: Pulls): void;
  /** One more round. */
  advance(): void;
  /** Current places in map coordinates. */
  places(): Float32Array;
  /** Places after the dots have come to rest; the layout itself can go on from before that. */
  settled(): Float32Array;
  destroy(): void;
}

/** Where a layout goes on: the places in map coordinates, and the rounds that led there. */
export type Stopped = { places: Float32Array; rounds: number };

/** The layout on the processor. The same input always gives the same places. */
export class Arranger implements Layout {
  rounds = 0;
  /** Sets the size of the steps: the rounds done, or fewer after a change of the pulls. */
  private cooled = 0;
  private seed = 1;
  private readonly n: number;
  private readonly center: [number, number];
  private readonly scale: number;
  /** Map units per layout unit. */
  private readonly unit: number;
  private readonly home: Float64Array;
  private pos: Float64Array;
  private readonly links: ReturnType<typeof edges>;
  private readonly middle: Int32Array;

  constructor(neighbours: Neighbours, vec: Int8Array, dims: number, xy: Float32Array, private pulls: Pulls, stopped?: Stopped) {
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
    this.home = Float64Array.from(xy, (v, a) => (v - this.center[a % 2]) / this.unit);
    this.pos = stopped ? Float64Array.from(stopped.places, (v, a) => (v - this.center[a % 2]) / this.unit) : this.home.slice();
    if (stopped) this.rounds = this.cooled = stopped.rounds;
    this.links = edges(neighbours, n);
    this.middle = midNear(vec, n, dims);
  }

  weigh(pulls: Pulls) {
    this.pulls = pulls;
    this.cooled = Math.min(this.cooled, FOLLOW_ROUND);
  }

  advance() {
    this.rounds++;
    this.round(stepSize(this.cooled++));
  }

  destroy() {}

  settled(): Float32Array {
    const { pos, seed } = this;
    this.pos = pos.slice();
    const step = stepSize(this.cooled);
    const rounds = settleRounds(this.n);
    for (let r = 1; r <= rounds; r++) this.round(step * (1 - r / (rounds + 1)));
    const out = this.places();
    this.pos = pos;
    this.seed = seed;
    return out;
  }

  /** Current places in map coordinates. The pulls draw the dots together, so they are spread as far as on the map again. */
  places(): Float32Array {
    const { n, pos, center, scale } = this;
    const mean = [0, 0];
    pos.forEach((v, a) => (mean[a % 2] += v / n));
    const spread = Math.sqrt(pos.reduce((s, v, a) => s + (v - mean[a % 2]) ** 2, 0) / (2 * n));
    const unit = (this.unit * scale) / (spread || scale);
    return Float32Array.from(pos, (v, a) => center[a % 2] + (v - mean[a % 2]) * unit);
  }

  private round(step: number) {
    const { n, pos, home, middle, pulls, scale } = this;
    const { from, to, chance } = this.links;
    const awayX = new Float64Array(PUSHES);
    const awayY = new Float64Array(PUSHES);
    const near = new Float64Array(PUSHES);
    const weight = pushWeight(n);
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
          sum += weight * a;
        }
        const pull = sort * q * (1 - q / sum);
        x -= pull * dx;
        y -= pull * dy;
        pos[2 * j] += pull * dx;
        pos[2 * j + 1] += pull * dy;
        const push = (weight * sort) / sum;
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
    const back = (pulls.spring / scale) * step;
    for (let a = 0; a < 2 * n; a++) pos[a] += back * (home[a] - pos[a]);
    const together = (pulls.middle / scale) * step;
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

/** Dots per cell of the grid in which the nearest dots are looked up, on average. */
const PER_CELL = 3;

/** Share of a molecule's nearest neighbours that are also its nearest dots in ``xy``, on average over up to ``JUDGED`` molecules. */
export function neighboursShown({ index, k }: Neighbours, xy: Float32Array): number {
  const n = xy.length / 2;
  let [x0, y0, x1, y1] = [Infinity, Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) {
    x0 = Math.min(x0, xy[2 * i]);
    x1 = Math.max(x1, xy[2 * i]);
    y0 = Math.min(y0, xy[2 * i + 1]);
    y1 = Math.max(y1, xy[2 * i + 1]);
  }
  // The dots sorted into the cells of a grid, so that only those around a dot are looked at.
  const side = Math.ceil(Math.sqrt(n / PER_CELL));
  const wide = Math.max(x1 - x0, y1 - y0) / side || 1;
  const column = (i: number) => Math.min(side - 1, Math.floor((xy[2 * i] - x0) / wide));
  const row = (i: number) => Math.min(side - 1, Math.floor((xy[2 * i + 1] - y0) / wide));
  const first = new Int32Array(side * side + 1);
  for (let i = 0; i < n; i++) first[row(i) * side + column(i) + 1]++;
  for (let c = 0; c < side * side; c++) first[c + 1] += first[c];
  const next = first.slice();
  const dots = new Int32Array(n);
  for (let i = 0; i < n; i++) dots[next[row(i) * side + column(i)]++] = i;

  const judged = Math.min(n, JUDGED);
  const dist = new Float64Array(k);
  const ids = new Int32Array(k);
  let hits = 0;
  for (let a = 0; a < judged; a++) {
    const i = Math.floor((a * n) / judged);
    const [x, y, cx, cy] = [xy[2 * i], xy[2 * i + 1], column(i), row(i)];
    let size = 0;
    let far = Infinity;
    // One ring of cells after another. All dots beyond ring ``r`` are at least ``r`` cells away.
    for (let r = 0; r < side && (size < k || ((r - 1) * wide) ** 2 < far); r++) {
      for (let v = Math.max(0, cy - r); v <= Math.min(side - 1, cy + r); v++) {
        const step = Math.abs(v - cy) === r ? 1 : 2 * r;
        for (let u = cx - r; u <= cx + r; u += step) {
          if (u < 0 || u >= side) continue;
          for (let e = first[v * side + u]; e < first[v * side + u + 1]; e++) {
            const j = dots[e];
            const dx = x - xy[2 * j];
            const dy = y - xy[2 * j + 1];
            const d = dx * dx + dy * dy;
            if (d >= far || j === i) continue;
            size = insert(dist, ids, size, d, j);
            if (size === k) far = dist[k - 1];
          }
        }
      }
    }
    const own = index.subarray(i * k, (i + 1) * k);
    for (const j of ids) if (own.includes(j)) hits++;
  }
  return hits / (judged * k);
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
  const apart = between(vec, n, dims);
  const triples: [number, number, number][] = [];
  while (triples.length < TRIPLES) {
    const [i, j, k] = [roll(), roll(), roll()];
    const gap = apart(i, k) - apart(i, j);
    // The more similar one comes second.
    if (i !== j && i !== k && gap !== 0) triples.push(gap > 0 ? [i, j, k] : [i, k, j]);
  }
  return (xy) => {
    const far = (i: number, j: number) => (xy[2 * i] - xy[2 * j]) ** 2 + (xy[2 * i + 1] - xy[2 * j + 1]) ** 2;
    return triples.filter(([i, j, k]) => far(i, j) < far(i, k)).length / TRIPLES;
  };
}
