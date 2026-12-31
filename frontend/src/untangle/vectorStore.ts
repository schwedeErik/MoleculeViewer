/**
 * Reader for the small vector files behind "Group this view" (``vtile-v2``,
 * written by backend/scripts/build_vector_tiles.py): a tree in which every node
 * keeps the first rows of its area in the map's load order. Rows carry their own
 * position, rank and vector, so nothing is read from the map tiles.
 */
import { fetchGunzip } from '../compactTiles';
import { fetchFile } from '../fetchFile';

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

/**
 * Molecules that are known, with their places on the map, and which of them more are looked for.
 * ``refused`` are others that are not ``accept``ed, with theirs.
 */
export type AtHand = { rank: Uint32Array; xy: Float32Array; wanted: Uint8Array; refused: Map<number, [number, number]> };
/** Gives the place each of these molecules is to be drawn at, or NaN for those that were not asked for. */
export type Accept = (found: { n: number; rank: Uint32Array; xy: Float32Array } & Vectors) => Promise<Float32Array>;

export type VectorStore = {
  /** Rough number of molecules inside ``bounds``, from the index alone. */
  estimate(bounds: Bounds): number;
  /**
   * Up to ``limit`` of the dots drawn inside ``bounds``, which are the molecules up to row ``maxIx``
   * of the load order: all of them, or a random sample (see ``Picked.top``). Without ``maxIx``
   * the first ``limit`` molecules there, which are the dots drawn when the map shows exactly that many.
   */
  collect(bounds: Bounds, maxIx: number | null, limit: number): Promise<Picked>;
  /**
   * The first molecules of the load order that ``has`` accepts by their rank, up to ``limit``, from anywhere
   * on the map. ``total`` is how many there are. A few that lie far from all others may be missing,
   * as finding them could take the files of the whole map. Reads no more files once ``stopped``.
   */
  gather(has: (rank: number) => boolean, total: number, limit: number, stopped: () => boolean): Promise<Picked>;
  /**
   * Further molecules like some of those at hand, up to ``limit``, first ones of the load order first.
   * Reads the files from where these are on the map, as long as many of the molecules there are ``accept``ed.
   */
  more(at: AtHand, accept: Accept, limit: number, stopped: () => boolean): Promise<Picked & { places: Float32Array }>;
  /** The vectors of known molecules inside ``bounds``, given by their rows in the load order, ascending. */
  vectorsOf(bounds: Bounds, ix: Uint32Array): Promise<Vectors>;
  /**
   * The vectors of most of the molecules given by their rows in the load order, ascending, and their places
   * on the map: the last few can be scattered over most of the files. ``at`` says which ones these are.
   */
  vectorsOfMost(ix: Uint32Array, xy: Float32Array): Promise<Vectors & { at: Int32Array }>;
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

/** A molecule in a file that was read. */
type Hit = { ix: number; rows: Rows; row: number };

type Rows = { n: number; ix: Uint32Array; rank: Uint32Array; x: Float32Array; y: Float32Array; vec: Int8Array };

/** Files kept in memory (up to 140 kB each, 270 kB for ``vtile-v1``); 50,000 molecules can need 300. */
const MAX_CACHED = 600;
/** At least this many drawn dots of a ranked order are read to pick a random sample from. */
export const POOL = 20_000;

/** ``gather`` counts the molecules it has seen in this many cells along each side of the map. */
const CELLS = 256;
/** It and ``vectorsOfMost`` look for this share of the molecules asked for, and for the rest only while fewer files than this are read (up to 140 kB each). */
const MOST = 0.9;
const CHEAP = 200;
/** ``more`` reads files in which at least this share of the molecules is expected to be accepted, and when there are no more of them this. */
const WORTH = [0.1, 0.02];
/** It reads this many files at first, to learn from them. */
const FIRST = 12;
/** The most by which the rows read grow from one step to the next, so that each step can learn from the last. */
const GROWTH = 4;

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

/** For each corner of the cells: how many molecules lie in the cells left of and below it. */
function sums(cells: Float64Array): Float64Array {
  const side = CELLS + 1;
  const out = new Float64Array(side * side);
  for (let i = 0; i < CELLS; i++) {
    for (let j = 0; j < CELLS; j++) {
      out[(i + 1) * side + j + 1] = cells[i * CELLS + j] + out[i * side + j + 1] + out[(i + 1) * side + j] - out[i * side + j];
    }
  }
  return out;
}

/** Molecules in a box of cells, from the ``sums``. */
function inside(sums: Float64Array, [i0, j0, i1, j1]: Box): number {
  const at = (i: number, j: number) => sums[i * (CELLS + 1) + j];
  return at(i1, j1) - at(i0, j1) - at(i1, j0) + at(i0, j0);
}

/** Chrome refuses to load more than about 1,300 files at once, and a million dots need more. */
const AT_ONCE = 64;
let loading = 0;
const waiting: (() => void)[] = [];
/** Loads when it is its turn. */
async function inTurn<T>(load: () => Promise<T>): Promise<T> {
  if (loading >= AT_ONCE) await new Promise<void>((next) => waiting.push(next));
  else loading++;
  try {
    return await load();
  } finally {
    // The last one takes this place: those before it may be for a view that the user has left.
    const next = waiting.pop();
    if (next) next();
    else loading--;
  }
}

/** Loads files by their number and keeps the ``most`` that were used last. */
export function keeping<T>(most: number, load: (i: number) => Promise<T>): (i: number) => Promise<T> {
  const cache = new Map<number, Promise<T>>();
  return (i) => {
    let file = cache.get(i);
    if (file) {
      cache.delete(i); // re-insert: the map's order is the least-recently-used order
    } else {
      file = inTurn(() => load(i));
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
  /** The box around all molecules. */
  const outer: Box = [
    Math.min(...nodes.map(({ box }) => box[0])),
    Math.min(...nodes.map(({ box }) => box[1])),
    Math.max(...nodes.map(({ box }) => box[2])),
    Math.max(...nodes.map(({ box }) => box[3]))
  ];
  /** Cell of a place along x (0) or y (1). */
  const cell = (v: number, axis: 0 | 1) =>
    Math.min(CELLS - 1, Math.max(0, Math.floor(((v - outer[axis]) / (outer[axis + 2] - outer[axis])) * CELLS)));
  const load = keeping(MAX_CACHED, async (i) => {
    const url = new URL(nodes[i].path, indexUrl).href;
    return decode(await fetchGunzip(url), index, url);
  });

  /**
   * Which of the molecules, given by their rows in the load order and places on the map, are in which file. A file
   * has the first rows inside its box, and later ones are in the smaller boxes within, so it is the last file that
   * has begun by then.
   */
  const whereabouts = (ix: Uint32Array, xy: Float32Array): Map<number, number[]> => {
    const byCell = Array.from({ length: CELLS * CELLS }, () => [] as number[]);
    for (let i = 0; i < ix.length; i++) byCell[cell(xy[2 * i], 0) * CELLS + cell(xy[2 * i + 1], 1)].push(i);
    const file = new Int32Array(ix.length).fill(-1);
    const inOrder = nodes.map(({ first }, f) => ({ first, f })).sort((p, q) => p.first - q.first);
    for (const { first, f } of inOrder) {
      if (first > ix[ix.length - 1]) break;
      const [x0, y0, x1, y1] = nodes[f].box;
      for (let c = cell(x0, 0); c <= cell(x1, 0); c++) {
        for (let d = cell(y0, 1); d <= cell(y1, 1); d++) {
          for (const i of byCell[c * CELLS + d]) {
            const [x, y] = [xy[2 * i], xy[2 * i + 1]];
            if (ix[i] >= first && x >= x0 && x <= x1 && y >= y0 && y <= y1) file[i] = f;
          }
        }
      }
    }
    const out = new Map<number, number[]>();
    file.forEach((f, i) => {
      if (f < 0) return;
      const some = out.get(f);
      if (some) some.push(i);
      else out.set(f, [i]);
    });
    return out;
  };

  /** The first ``limit`` of the molecules found, with their vectors. */
  const take = (hits: Hit[], limit: number) => {
    const n = Math.min(limit, hits.length);
    const out = { n, dims, rank: new Uint32Array(n), xy: new Float32Array(2 * n), vec: new Int8Array(n * dims) };
    for (let i = 0; i < n; i++) {
      const { rows, row } = hits[i];
      out.rank[i] = rows.rank[row];
      out.xy[2 * i] = rows.x[row];
      out.xy[2 * i + 1] = rows.y[row];
      out.vec.set(rows.vec.subarray(row * dims, (row + 1) * dims), i * dims);
    }
    return out;
  };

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
      let hits: Hit[] = [];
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
      return { ...take(hits, limit), complete, whole: all && !hidden && count === total, top, partly };
    },

    async gather(has, wanted, limit, stopped) {
      let unread = nodes.map((node, i) => ({ ...node, i })).sort((p, q) => p.first - q.first);
      const hits: Hit[] = [];
      let files = 0;
      /** Molecules seen so far in each cell, and those of them that were asked for. */
      const seen = new Float64Array(CELLS * CELLS);
      const right = new Float64Array(CELLS * CELLS);
      while (unread.length > 0 && hits.length < wanted && !stopped()) {
        const most = hits.length >= MOST * wanted;
        if (most && (wanted > limit || files >= CHEAP)) break;
        // Where many of the molecules read so far were asked for, more of them can be expected.
        const [allSeen, allRight] = [sums(seen), sums(right)];
        const best = unread
          .map((node) => {
            const [x0, y0, x1, y1] = node.box;
            const cells: Box = [cell(x0, 0), cell(y0, 1), cell(x1, 0) + 1, cell(y1, 1) + 1];
            return { node, share: inside(allRight, cells) / (inside(allSeen, cells) + 1) };
          })
          .sort((p, q) => q.share - p.share);
        let batch: Set<(typeof unread)[number]>;
        if (most) {
          batch = new Set(best.slice(0, CHEAP - files).map(({ node }) => node));
        } else {
          // The fewest files that should have all that is missing.
          let missing = hits.length > 0 ? MOST * wanted - hits.length : Infinity;
          const chosen = new Set<(typeof unread)[number]>();
          for (const { node, share } of best) {
            if (missing <= 0) break;
            chosen.add(node);
            missing -= share * node.n;
          }
          const todo = unread.filter((node) => chosen.has(node));
          // All rows before the first of them are known, except in places that hold hardly any.
          const known = todo[0].first;
          const found = hits.reduce((sum, { ix }) => sum + Number(ix < known), 0);
          if (found >= limit) break;
          const target = known * Math.min(GROWTH, found >= 20 ? (limit / found) * 1.1 : GROWTH);
          batch = new Set(todo.filter(({ first }) => first <= target));
        }
        unread = unread.filter((node) => !batch.has(node));
        files += batch.size;
        for (const rows of await Promise.all([...batch].map(({ i }) => load(i)))) {
          for (let row = 0; row < rows.n; row++) {
            const at = cell(rows.x[row], 0) * CELLS + cell(rows.y[row], 1);
            seen[at]++;
            if (!has(rows.rank[row])) continue;
            right[at]++;
            hits.push({ ix: rows.ix[row], rows, row });
          }
        }
      }
      hits.sort((p, q) => p.ix - q.ix);
      const complete = hits.length <= limit;
      return {
        ...take(hits, limit),
        complete,
        whole: hits.length === wanted && complete,
        top: index.order === 'ranked' && !complete,
        partly: false
      };
    },

    async more({ rank, xy, wanted, refused }, accept, limit, stopped) {
      let unread = nodes.map((node, i) => ({ ...node, i })).sort((p, q) => p.first - q.first);
      const known = new Set(rank);
      const hits: (Hit & { x: number; y: number })[] = [];
      let files = 0;
      let complete = count === total;
      const seen = new Float64Array(CELLS * CELLS);
      const right = new Float64Array(CELLS * CELLS);
      for (let i = 0; i < rank.length; i++) {
        const at = cell(xy[2 * i], 0) * CELLS + cell(xy[2 * i + 1], 1);
        seen[at]++;
        right[at] += wanted[i];
      }
      for (const [x, y] of refused.values()) seen[cell(x, 0) * CELLS + cell(y, 1)]++;
      for (let most = FIRST; hits.length < limit && !stopped(); most *= GROWTH) {
        const [allSeen, allRight] = [sums(seen), sums(right)];
        /** Share of the molecules in and near a file that were accepted, those in it counting more. */
        const share = ({ box: [x0, y0, x1, y1] }: Node) => {
          const [i0, j0, i1, j1] = [cell(x0, 0), cell(y0, 1), cell(x1, 0) + 1, cell(y1, 1) + 1];
          const [w, h] = [i1 - i0, j1 - j0];
          const around: Box = [Math.max(0, i0 - w), Math.max(0, j0 - h), Math.min(CELLS, i1 + w), Math.min(CELLS, j1 + h)];
          const nearby = inside(allRight, around) / (inside(allSeen, around) || 1);
          return (inside(allRight, [i0, j0, i1, j1]) + nearby) / (inside(allSeen, [i0, j0, i1, j1]) + 1);
        };
        const rated = unread.map((node) => ({ node, share: share(node) }));
        const worth = WORTH.map((least) => rated.filter((file) => file.share >= least)).find((some) => some.length > 0);
        if (!worth) break;
        if (files >= CHEAP) {
          complete = false;
          break;
        }
        // The first files of the load order hold a sample of all places, the later ones all of a small area.
        const batch = new Set<Node & { i: number }>();
        let missing = 1.1 * (limit - hits.length);
        for (const { node, share } of worth) {
          if (missing <= 0 || batch.size >= Math.min(most, CHEAP - files)) break;
          batch.add(node);
          missing -= share * node.n;
        }
        unread = unread.filter((node) => !batch.has(node));
        files += batch.size;
        const found: Hit[] = [];
        for (const rows of await Promise.all([...batch].map(({ i }) => load(i)))) {
          for (let row = 0; row < rows.n; row++) {
            const rank = rows.rank[row];
            if (!known.has(rank) && !refused.has(rank)) found.push({ ix: rows.ix[row], rows, row });
          }
        }
        if (stopped()) break;
        const places = await accept(take(found, found.length));
        found.forEach((hit, a) => {
          const at = cell(hit.rows.x[hit.row], 0) * CELLS + cell(hit.rows.y[hit.row], 1);
          seen[at]++;
          if (Number.isNaN(places[2 * a])) return;
          right[at]++;
          hits.push({ ...hit, x: places[2 * a], y: places[2 * a + 1] });
        });
      }
      hits.sort((p, q) => p.ix - q.ix);
      const picked = take(hits, limit);
      complete &&= hits.length <= limit;
      const places = Float32Array.from({ length: 2 * picked.n }, (_, a) => (a % 2 ? hits[a >> 1].y : hits[a >> 1].x));
      return { ...picked, places, complete, whole: complete, top: false, partly: false };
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
    },

    async vectorsOfMost(ix, xy) {
      const wanted = whereabouts(ix, xy);
      const files = [...wanted.keys()].sort((a, b) => wanted.get(b)!.length - wanted.get(a)!.length);
      const found: [at: number, rows: Rows, row: number][] = [];
      const chosen: number[] = [];
      for (let sum = 0; chosen.length < files.length && (sum < MOST * ix.length || chosen.length < CHEAP); ) {
        const file = files[chosen.length];
        chosen.push(file);
        sum += wanted.get(file)!.length;
      }
      const read = await Promise.all(chosen.map(load));
      read.forEach((rows, f) => {
        const row = new Map(Array.from(rows.ix, (ix, row) => [ix, row] as const));
        for (const i of wanted.get(chosen[f])!) if (row.has(ix[i])) found.push([i, rows, row.get(ix[i])!]);
      });
      found.sort((p, q) => p[0] - q[0]);
      const vec = new Int8Array(found.length * dims);
      found.forEach(([, rows, row], a) => vec.set(rows.vec.subarray(row * dims, (row + 1) * dims), a * dims));
      return { dims, vec, at: Int32Array.from(found, ([i]) => i) };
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
    store = fetchFile(url)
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
