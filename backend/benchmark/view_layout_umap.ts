/**
 * Rearranges the molecules of one view from their high-dimensional vectors.
 *
 * The viewer's first version, kept unchanged so that pilot_view_layout.py can be
 * repeated. The viewer now uses frontend/src/untangle/layout.ts.
 *
 * This is UMAP's sampled layout with two changes that keep the map
 * recognisable: it starts from the current map positions, and a spring pulls
 * every point back towards its own. Pure functions.
 */

/** Neighbours per molecule. */
export const K = 15;
/** Standard deviation of the start layout; larger spreads clusters less and keeps the map's shape. */
const START_SCALE = 15;
/** Pull back to the original position per round, fading with the step size. */
const SPRING = 0.3;
const ROUNDS = 200;
/** Random points pushed away per attraction, and the largest single push. */
const PUSHES = 5;
const MAX_PUSH = 4;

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

/** Exact nearest neighbours by squared Euclidean distance between int8 vectors. */
export function nearest(vec: Int8Array, n: number, dims: number, k = Math.min(K, n - 1)): Neighbours {
  const all = new Int32Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let s = 0;
      for (let a = i * dims, b = j * dims, end = a + dims; a < end; a++, b++) {
        const d = vec[a] - vec[b];
        s += d * d;
      }
      all[i * n + j] = all[j * n + i] = s;
    }
  }
  const index = new Int32Array(n * k);
  const dist2 = new Float64Array(n * k);
  const dist = new Float64Array(k);
  const ids = new Int32Array(k);
  for (let i = 0; i < n; i++) {
    let size = 0;
    for (let j = 0; j < n; j++) {
      const s = all[i * n + j];
      if (j !== i && (size < k || s < dist[k - 1])) size = insert(dist, ids, size, s, j);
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

/**
 * New positions in map coordinates. The same input always gives the same output.
 * ``spring`` and ``seed`` are only changed by backend/benchmark/pilot_view_layout.py.
 */
export function arrange(neighbours: Neighbours, xy: Float32Array, spring = SPRING, seed = 1): Float32Array {
  const n = xy.length / 2;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += xy[2 * i] / n;
    my += xy[2 * i + 1] / n;
  }
  let variance = 0;
  for (let i = 0; i < n; i++) variance += ((xy[2 * i] - mx) ** 2 + (xy[2 * i + 1] - my) ** 2) / (2 * n);
  const unit = Math.sqrt(variance) / START_SCALE || 1;

  const home = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) {
    home[2 * i] = (xy[2 * i] - mx) / unit;
    home[2 * i + 1] = (xy[2 * i + 1] - my) / unit;
  }
  const pos = home.slice();
  const { from, to, chance } = edges(neighbours, n);

  // The random numbers (xorshift32) are written out in the loop: as a helper
  // function, Chromium ran every call of `arrange` after the first 3-4x slower
  // (Node did not).
  for (let round = 0; round < ROUNDS; round++) {
    const step = 1 - round / ROUNDS;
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
        let dx = x - pos[2 * j];
        let dy = y - pos[2 * j + 1];
        const pull = (-2 * step) / (1 + dx * dx + dy * dy);
        x += pull * dx;
        y += pull * dy;
        pos[2 * j] -= pull * dx;
        pos[2 * j + 1] -= pull * dy;
        for (let c = 0; c < PUSHES; c++) {
          seed ^= seed << 13;
          seed ^= seed >>> 17;
          seed ^= seed << 5;
          const r = (seed >>> 0) % n;
          if (r === i) continue;
          dx = x - pos[2 * r];
          dy = y - pos[2 * r + 1];
          const d2 = dx * dx + dy * dy;
          const push = (2 * step) / ((0.001 + d2) * (1 + d2));
          const px = push * dx;
          const py = push * dy;
          x += px > MAX_PUSH ? MAX_PUSH : px < -MAX_PUSH ? -MAX_PUSH : px;
          y += py > MAX_PUSH ? MAX_PUSH : py < -MAX_PUSH ? -MAX_PUSH : py;
        }
        pos[2 * i] = x;
        pos[2 * i + 1] = y;
      }
    }
    for (let i = 0; i < 2 * n; i++) pos[i] += spring * step * (home[i] - pos[i]);
  }

  const out = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) {
    out[2 * i] = mx + pos[2 * i] * unit;
    out[2 * i + 1] = my + pos[2 * i + 1] * unit;
  }
  return out;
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
