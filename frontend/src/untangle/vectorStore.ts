/**
 * Reader for the small vector files behind "Show similar groups" (``vtile-v1``,
 * written by backend/scripts/build_vector_tiles.py): a quadtree in which every
 * node keeps the first rows of its square in the map's load order. Rows carry
 * their own position, rank and vector, so nothing is read from the map tiles.
 */
import { fetchGunzip } from '../compactTiles';

export type Bounds = { x: [number, number]; y: [number, number] };

/** Molecules picked for a view. */
export type Picked = {
  n: number;
  dims: number;
  rank: Uint32Array;
  /** x and y of each molecule, alternating. */
  xy: Float32Array;
  /** ``dims`` int8 numbers per molecule; 0 or 1 for fingerprints. */
  vec: Int8Array;
  /** Every dot drawn in the view was picked, not a random sample. */
  complete: boolean;
  /** Every molecule the map has in the view was picked: none is waiting for more detail. */
  whole: boolean;
  /** Not a random sample of all drawn dots: they were picked from the highest-ranked ones only. */
  top: boolean;
  /** The files hold only the first rows of the map, and the view draws more: only its first dots could be picked. */
  partly: boolean;
};

export type VectorStore = {
  /** Rough number of molecules inside ``bounds``, from the index alone. */
  estimate(bounds: Bounds): number;
  /**
   * Up to ``limit`` of the dots drawn inside ``bounds``, which are the molecules up to row ``maxIx``
   * of the load order: all of them, or a random sample (see ``Picked.top``). Without ``maxIx``
   * the first ``limit`` molecules there, which are the dots drawn when the map shows exactly that many.
   */
  collect(bounds: Bounds, maxIx: number | null, limit: number): Promise<Picked>;
};

type Index = {
  format: string;
  /** Molecules in the files, from the first row on, and on the map. */
  count: number;
  total?: number;
  /** Load order of the map that the rows follow. */
  order: 'ranked' | 'shuffled';
  dims: number;
  /** Per number: 8 (int8) or 1 (fingerprints). */
  bits: 1 | 8;
  path: string;
  origin: [number, number];
  side: number;
  /** z, x, y, rows, first row of the load order */
  nodes: [number, number, number, number, number][];
};

type Rows = { n: number; ix: Uint32Array; rank: Uint32Array; x: Float32Array; y: Float32Array; vec: Int8Array };

/** Files kept in memory (up to 270 kB each); 50,000 molecules can need 300. */
const MAX_CACHED = 600;
/** At least this many drawn dots of a ranked order are read to pick a random sample from. */
const POOL = 20_000;

function decode(raw: Uint8Array, { dims, bits }: Index, url: string): Rows {
  const magic = String.fromCharCode(raw[0], raw[1], raw[2], raw[3]);
  const head = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const n = head.getUint32(4, true);
  const column = bits === 1 ? Math.ceil(n / 8) : n;
  if (magic !== 'VTL1' || head.getUint32(8, true) !== dims || raw.byteLength !== 12 + 16 * n + dims * column) {
    throw new Error(`${url}: not a ${dims}-number vector file`);
  }
  // Copy so the typed arrays start on a 4-byte boundary whatever fetch returned.
  const buf = raw.slice().buffer;
  const vec = new Int8Array(n * dims);
  const columns = new Int8Array(buf, 12 + 16 * n);
  for (let d = 0; d < dims; d++) {
    for (let i = 0; i < n; i++) {
      vec[i * dims + d] = bits === 1 ? (columns[d * column + (i >> 3)] >> (i & 7)) & 1 : columns[d * column + i];
    }
  }
  return {
    n,
    ix: new Uint32Array(buf, 12, n),
    rank: new Uint32Array(buf, 12 + 4 * n, n),
    x: new Float32Array(buf, 12 + 8 * n, n),
    y: new Float32Array(buf, 12 + 12 * n, n),
    vec
  };
}

/** A fixed random number per molecule, so that nearby views pick the same ones. */
function lot(rank: number): number {
  let h = Math.imul(rank ^ (rank >>> 16), 0x45d9f3b);
  h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
  return (h ^ (h >>> 16)) >>> 0;
}

function createStore(indexUrl: string, index: Index): VectorStore {
  const { dims, side, origin, count, total = count } = index;
  const cache = new Map<number, Promise<Rows>>();

  const load = (i: number): Promise<Rows> => {
    let rows = cache.get(i);
    if (rows) {
      cache.delete(i); // re-insert: the map's order is the least-recently-used order
    } else {
      const [z, x, y] = index.nodes[i];
      const path = index.path.replace('{z}', String(z)).replace('{x}', String(x)).replace('{y}', String(y));
      const url = new URL(path, indexUrl).href;
      rows = fetchGunzip(url).then((raw) => decode(raw, index, url));
      rows.catch(() => cache.delete(i)); // let a later view retry
    }
    cache.set(i, rows);
    if (cache.size > MAX_CACHED) cache.delete(cache.keys().next().value!);
    return rows;
  };

  /** Share of node ``i``'s square that lies inside the bounds. */
  const overlap = (i: number, b: Bounds): number => {
    const [z, x, y] = index.nodes[i];
    const s = side / 2 ** z;
    const x0 = origin[0] + x * s;
    const y0 = origin[1] + y * s;
    const w = Math.min(b.x[1], x0 + s) - Math.max(b.x[0], x0);
    const h = Math.min(b.y[1], y0 + s) - Math.max(b.y[0], y0);
    return w < 0 || h < 0 ? -1 : (w * h) / (s * s);
  };

  return {
    estimate(b) {
      let sum = 0;
      for (let i = 0; i < index.nodes.length; i++) sum += Math.max(0, overlap(i, b)) * index.nodes[i][3];
      return (sum * total) / count;
    },

    async collect(b, lastRow, limit) {
      const first = lastRow === null;
      const maxIx = lastRow ?? Infinity;
      // The first rows of a shuffled order are a random sample already; of a ranked one, all drawn dots are needed to pick one.
      const enough = first || index.order === 'shuffled' ? limit : Math.max(limit, POOL);
      // Nodes touching the view, earliest rows first.
      const inView = index.nodes.map((node, i) => ({ i, first: node[4] })).filter(({ i }) => overlap(i, b) >= 0);
      const todo = inView.filter(({ first }) => first <= maxIx).sort((p, q) => p.first - q.first);
      let hidden = todo.length < inView.length;
      let hits: { ix: number; rows: Rows; row: number }[] = [];
      let next = 0;
      let target = 0; // read every node whose rows start at or before this index
      for (;;) {
        const batch: Promise<Rows>[] = [];
        while (next < todo.length && (batch.length === 0 || todo[next].first <= target)) {
          batch.push(load(todo[next++].i));
        }
        for (const rows of await Promise.all(batch)) {
          for (let row = 0; row < rows.n; row++) {
            const x = rows.x[row];
            const y = rows.y[row];
            if (x < b.x[0] || x > b.x[1] || y < b.y[0] || y > b.y[1]) continue;
            if (rows.ix[row] <= maxIx) hits.push({ ix: rows.ix[row], rows, row });
            else hidden = true;
          }
        }
        if (next >= todo.length) break;
        // Rows before the next unread file are all known; are there enough of them?
        const known = todo[next].first;
        let found = 0;
        for (const h of hits) if (h.ix < known) found++;
        if (found >= enough) break;
        target = found >= 20 ? known * (enough / found) * 1.1 : known * 6;
      }
      const all = next >= todo.length && hits.length <= limit;
      const partly = count < total && (first ? hits.length < limit : maxIx >= count);
      const complete = !partly && (first || all);
      const top = index.order === 'ranked' && !complete && (partly || next < todo.length || hits.length > enough);
      hits.sort((p, q) => p.ix - q.ix);
      if (enough > limit && hits.length > limit) {
        const drawn = hits.slice(0, enough).map((hit) => ({ hit, lot: lot(hit.rows.rank[hit.row]) }));
        hits = drawn.sort((p, q) => p.lot - q.lot).map(({ hit }) => hit);
      }
      const n = Math.min(limit, hits.length);
      const out: Picked = {
        n,
        dims,
        rank: new Uint32Array(n),
        xy: new Float32Array(2 * n),
        vec: new Int8Array(n * dims),
        complete,
        whole: all && !hidden && count === total,
        top,
        partly
      };
      for (let i = 0; i < n; i++) {
        const { rows, row } = hits[i];
        out.rank[i] = rows.rank[row];
        out.xy[2 * i] = rows.x[row];
        out.xy[2 * i + 1] = rows.y[row];
        out.vec.set(rows.vec.subarray(row * dims, (row + 1) * dims), i * dims);
      }
      return out;
    }
  };
}

const stores = new Map<string, Promise<VectorStore | null>>();

/** The store a tile manifest points to (``manifest.vector_store``), or null when the map has none. */
export function loadVectorStore(
  manifestUrl: string,
  manifest: { vector_store?: string } | null
): Promise<VectorStore | null> {
  const rel = manifest?.vector_store;
  if (!rel) return Promise.resolve(null);
  const url = new URL(rel, manifestUrl).href;
  let store = stores.get(url);
  if (!store) {
    store = fetch(url)
      .then(async (res) => {
        if (!res.ok) throw new Error(`vector index ${url}: HTTP ${res.status}`);
        const index = (await res.json()) as Index;
        if (index.format !== 'vtile-v1') throw new Error(`vector index ${url}: unknown format ${index.format}`);
        return createStore(url, index);
      })
      .catch((e) => {
        console.warn(e);
        stores.delete(url);
        return null;
      });
    stores.set(url, store);
  }
  return store;
}
