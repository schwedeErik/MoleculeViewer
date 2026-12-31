/**
 * Reader for the small vector files behind "Show similar groups" (``vtile-v2``,
 * written by backend/scripts/build_vector_tiles.py): a tree in which every node
 * keeps the first rows of its area in the map's load order. Rows carry their own
 * position, rank and vector, so nothing is read from the map tiles.
 */
import { fetchGunzip } from '../compactTiles';

export type Bounds = { x: [number, number]; y: [number, number] };

/** x0, y0, x1, y1 */
export type Box = [number, number, number, number];

/** Molecules picked for a view. */
export type Points = {
  n: number;
  rank: Uint32Array;
  /** x and y of each molecule, alternating. */
  xy: Float32Array;
  /** Every dot drawn in the view was picked, not a random sample. */
  complete: boolean;
  /** Every molecule the map has in the view was picked: none is waiting for more detail. */
  whole: boolean;
  /** Not a random sample of all drawn dots: they were picked from the highest-ranked ones only. */
  top: boolean;
  /** The files hold only the first rows of the map, and the view draws more: only its first dots could be picked. */
  partly: boolean;
};

/** ``dims`` int8 numbers per molecule; 0 or 1 for fingerprints. */
export type Vectors = { dims: number; vec: Int8Array };
export type Picked = Points & Vectors;

export type VectorStore = {
  /** Rough number of molecules inside ``bounds``, from the index alone. */
  estimate(bounds: Bounds): number;
  /**
   * Up to ``limit`` of the dots drawn inside ``bounds``, which are the molecules up to row ``maxIx``
   * of the load order: all of them, or a random sample (see ``Picked.top``). Without ``maxIx``
   * the first ``limit`` molecules there, which are the dots drawn when the map shows exactly that many.
   */
  collect(bounds: Bounds, maxIx: number | null, limit: number): Promise<Picked>;
  /** The vectors of known molecules inside ``bounds``, given by their rows in the load order, ascending. */
  vectorsOf(bounds: Bounds, ix: Uint32Array): Promise<Vectors>;
};

type Index = {
  /** Molecules in the files, from the first row on, and on the map. */
  count: number;
  total?: number;
  /** Load order of the map that the rows follow. */
  order: 'ranked' | 'shuffled';
  dims: number;
  /** Per number: 8 (int8) or 1 (fingerprints). */
  bits: 1 | 8;
  path: string;
} & (
  | {
      format: 'vtile-v2';
      /** rows, first row of the load order, box */
      nodes: [number, number, ...Box][];
    }
  | {
      /** A tree of squares, each a quarter of the one above. */
      format: 'vtile-v1';
      origin: [number, number];
      side: number;
      /** z, x, y, rows, first row of the load order */
      nodes: [number, number, number, number, number][];
    }
);
/** A file with ``n`` molecules inside ``box``, the first of which is row ``first`` of the load order. */
type Node = { path: string; n: number; first: number; box: Box };

type Rows = { n: number; ix: Uint32Array; rank: Uint32Array; x: Float32Array; y: Float32Array; vec: Int8Array };

/** Files kept in memory (up to 140 kB each, 270 kB for ``vtile-v1``); 50,000 molecules can need 300. */
const MAX_CACHED = 600;
/** At least this many drawn dots of a ranked order are read to pick a random sample from. */
export const POOL = 20_000;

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

/** Share of a box that lies inside the bounds; -1 if it is outside. */
export function overlap([x0, y0, x1, y1]: Box, b: Bounds): number {
  const w = Math.min(b.x[1], x1) - Math.max(b.x[0], x0);
  const h = Math.min(b.y[1], y1) - Math.max(b.y[0], y0);
  return w < 0 || h < 0 ? -1 : (w * h) / ((x1 - x0) * (y1 - y0));
}

/** Loads files by their number and keeps the ``most`` that were used last. */
export function keeping<T>(most: number, load: (i: number) => Promise<T>): (i: number) => Promise<T> {
  const cache = new Map<number, Promise<T>>();
  return (i) => {
    let file = cache.get(i);
    if (file) {
      cache.delete(i); // re-insert: the map's order is the least-recently-used order
    } else {
      file = load(i);
      file.catch(() => cache.delete(i)); // let a later view retry
    }
    cache.set(i, file);
    if (cache.size > most) cache.delete(cache.keys().next().value!);
    return file;
  };
}

function nodesOf(index: Index): Node[] {
  if (index.format === 'vtile-v2') {
    return index.nodes.map(([n, first, ...box], file) => ({ path: index.path.replace('{file}', String(file)), n, first, box }));
  }
  const { origin, side, path } = index;
  return index.nodes.map(([z, x, y, n, first]) => {
    const s = side / 2 ** z;
    const [x0, y0] = [origin[0] + x * s, origin[1] + y * s];
    return {
      path: path.replace('{z}', String(z)).replace('{x}', String(x)).replace('{y}', String(y)),
      n,
      first,
      box: [x0, y0, x0 + s, y0 + s]
    };
  });
}

function createStore(indexUrl: string, index: Index): VectorStore {
  const { dims, count, total = count } = index;
  const nodes = nodesOf(index);
  const load = keeping(MAX_CACHED, async (i) => {
    const url = new URL(nodes[i].path, indexUrl).href;
    return decode(await fetchGunzip(url), index, url);
  });

  return {
    estimate(b) {
      const sum = nodes.reduce((sum, { n, box }) => sum + Math.max(0, overlap(box, b)) * n, 0);
      return (sum * total) / count;
    },

    async collect(b, lastRow, limit) {
      const first = lastRow === null;
      const maxIx = lastRow ?? Infinity;
      // The first rows of a shuffled order are a random sample already; of a ranked one, all drawn dots are needed to pick one.
      const enough = first || index.order === 'shuffled' ? limit : Math.max(limit, POOL);
      // Nodes touching the view, earliest rows first.
      const inView = nodes.map(({ first, box }, i) => ({ i, first, box })).filter(({ box }) => overlap(box, b) >= 0);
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
    },

    async vectorsOf(b, ix) {
      const last = ix[ix.length - 1];
      const files = nodes.map((_, i) => i).filter((i) => nodes[i].first <= last && overlap(nodes[i].box, b) >= 0);
      const vec = new Int8Array(ix.length * dims);
      let found = 0;
      for (const rows of await Promise.all(files.map(load))) {
        // Both ascend.
        for (let row = 0, i = 0; row < rows.n && i < ix.length; ) {
          if (rows.ix[row] < ix[i]) row++;
          else if (rows.ix[row] > ix[i]) i++;
          else {
            vec.set(rows.vec.subarray(row * dims, (row + 1) * dims), i * dims);
            found++;
            row++;
            i++;
          }
        }
      }
      if (found < ix.length) throw new Error(`${ix.length - found} of ${ix.length} molecules have no vector`);
      return { dims, vec };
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
        if (index.format !== 'vtile-v1' && index.format !== 'vtile-v2') {
          throw new Error(`vector index ${url}: unknown format ${(index as { format: string }).format}`);
        }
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
