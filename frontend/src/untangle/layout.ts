/** Finds the most similar molecules of one view from their high-dimensional vectors. Pure functions, run in layout.worker.ts. */

/** Neighbours per molecule. */
export const K = 15;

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
