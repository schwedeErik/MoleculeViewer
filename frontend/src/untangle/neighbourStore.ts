/**
 * Reader for the prepared lists of similar molecules (``near-v1``, written by
 * backend/scripts/build_neighbour_lists.py). They are about a fifth of the download of the vectors and
 * need no search, so a view with many dots is grouped from them first.
 *
 * There is a set of lists for several densities of dots. The one for a view must have all its dots,
 * and not many more, or most of the similar molecules it lists are not on screen.
 */
import { fetchGunzip } from '../compactTiles';
import { fetchFile } from '../fetchFile';
import { EXACT } from './neighbours';
import { POOL, keeping, overlap, type Bounds, type Box, type Points } from './vectorStore';

/** Molecules picked for a view, in load order, and which of them are similar. */
export type Listed = Points & {
  /** Row of each molecule in the load order. */
  ix: Uint32Array;
  /** Similar molecules, two and two; every pair once. */
  links: Int32Array;
};

export type NeighbourStore = {
  /** Molecules on the map. */
  count: number;
  /**
   * The same molecules as from ``VectorStore.collect``. Null for a view that has to be grouped from
   * the vectors: a small one in which few of the listed molecules are on screen, or one for
   * which only few of the drawn dots are picked.
   */
  collect(bounds: Bounds, maxIx: number | null, limit: number): Promise<Listed | null>;
};

type Index = {
  format: string;
  order: 'ranked' | 'shuffled';
  count: number;
  per_file: number;
  path: string;
  /** For the first ``rows`` molecules of the load order each, fewest first, with the box of each file. */
  densities: { rows: number; boxes: Box[] }[];
};

/** Molecule ``i`` of file ``f`` has the number ``per_file * f + i`` in the lists. */
type Rows = {
  n: number;
  x: Float32Array;
  y: Float32Array;
  rank: Uint32Array;
  ix: Uint32Array;
  /** The pairs of molecule ``i`` are those from ``first[i]`` on: numbers of the other one. */
  first: Uint32Array;
  to: Uint32Array;
};

/** Files kept in memory (about 100 kB each). */
const MAX_CACHED = 400;
/** Molecules expected in a view must be this many times those needed, as the expectation is rough. */
const SPARE = 1.1;
/**
 * In a close-up with few dots, most of the listed molecules are off screen. With fewer than this
 * many on screen per dot the groups get worse (modularity up to 0.037 lower on ZINC 250k, else at
 * most 0.02), and up to so many dots are compared quickly.
 */
const FEW_LISTED = 20;
const QUICK = 10_000;

function decode(raw: Uint8Array, from: number, url: string): Rows {
  const head = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  if (String.fromCharCode(...raw.subarray(0, 4)) !== 'NTL1') throw new Error(`${url}: not a list of neighbours`);
  const n = head.getUint32(4, true);
  const pairs = head.getUint32(8, true);
  const [x0, y0, x1, y1] = [12, 16, 20, 24].map((at) => head.getFloat32(at, true));
  let at = 28;
  /** ``n`` numbers of ``width`` bytes: all lowest bytes first, and so on. */
  const planes = (width: number) => {
    const out = new Uint32Array(n);
    for (let b = 0; b < width; b++) for (let i = 0; i < n; i++) out[i] |= raw[at++] << (8 * b);
    return out;
  };
  /** Seven bits per byte, lowest first; the top bit says that more follow. */
  const varint = () => {
    let value = 0;
    for (let shift = 0; ; shift += 7) {
      const byte = raw[at++];
      value |= (byte & 127) << shift;
      if (byte < 128) return value;
      if (at >= raw.length) throw new Error(`${url}: ends too early`);
    }
  };
  const x = Float32Array.from(planes(2), (q) => x0 + (q / 65535) * (x1 - x0));
  const y = Float32Array.from(planes(2), (q) => y0 + (q / 65535) * (y1 - y0));
  const rank = planes(4);
  const count = planes(2);
  const ix = new Uint32Array(n);
  for (let i = 0; i < n; i++) ix[i] = (i > 0 ? ix[i - 1] : 0) + varint();
  const first = new Uint32Array(n + 1);
  const to = new Uint32Array(pairs);
  for (let i = 0, e = 0; i < n; i++) {
    let other = from + i;
    for (const end = e + count[i]; e < end; e++) to[e] = other += varint();
    first[i + 1] = e;
  }
  if (first[n] !== pairs || at !== raw.length) throw new Error(`${url}: has a wrong length`);
  return { n, x, y, rank, ix, first, to };
}

function createStore(indexUrl: string, index: Index): NeighbourStore {
  const { densities, per_file: size, count } = index;
  /** The files of all densities one after another, and where those of each density start. */
  const all = densities.flatMap(({ rows, boxes }) => boxes.map((_, file) => ({ rows, file })));
  const start = densities.map(({ rows }) => all.findIndex((file) => file.rows === rows));
  const load = keeping(MAX_CACHED, async (i) => {
    const { rows, file } = all[i];
    const path = index.path.replace('{rows}', String(rows)).replace('{file}', String(file));
    const url = new URL(path, indexUrl).href;
    return decode(await fetchGunzip(url), file * size, url);
  });
  /** Rough number of molecules of a density inside the bounds. */
  const about = (d: number, b: Bounds) => {
    const { rows, boxes } = densities[d];
    return boxes.reduce((sum, box, f) => sum + Math.max(0, overlap(box, b)) * Math.min(size, rows - f * size), 0);
  };

  return {
    count,

    async collect(b, lastRow, limit) {
      const first = lastRow === null;
      const maxIx = lastRow ?? Infinity;
      const drawn = Math.min(count, maxIx + 1);
      // Of a ranked order the first dots are no random sample, so then they would be picked from many more.
      const sample = index.order === 'ranked' && !first && limit < POOL;
      let d = densities.findIndex(({ rows }, d) => rows >= drawn || (!sample && about(d, b) >= SPARE * limit));
      const expected = about(d, b) * Math.min(1, drawn / densities[d].rows);
      if (Math.min(limit, expected) <= EXACT || (sample && expected > SPARE * limit)) return null;

      for (; ; d++) {
        const { rows, boxes } = densities[d];
        const files = boxes.map((_, f) => f).filter((f) => overlap(boxes[f], b) >= 0);
        const read = await Promise.all(files.map((f) => load(start[d] + f)));
        // Row of the load order and place among the molecules read, as one number that sorts by row.
        const places = files.length * size;
        const hits: number[] = [];
        let hidden = rows < count;
        read.forEach(({ n, x, y, ix }, r) => {
          for (let i = 0; i < n; i++) {
            if (x[i] < b.x[0] || x[i] > b.x[1] || y[i] < b.y[0] || y[i] > b.y[1]) continue;
            if (ix[i] <= maxIx) hits.push(ix[i] * places + r * size + i);
            else hidden = true;
          }
        });
        if (hits.length < limit && rows < drawn) continue;
        if (sample && hits.length > limit) return null;

        const n = Math.min(limit, hits.length);
        const complete = first || hits.length <= limit;
        const picked = Float64Array.from(hits).sort().subarray(0, n);
        const out = {
          n,
          ix: new Uint32Array(n),
          rank: new Uint32Array(n),
          xy: new Float32Array(2 * n),
          complete,
          whole: hits.length <= limit && !hidden,
          top: index.order === 'ranked' && !complete,
          partly: false
        };
        /** Which of the picked molecules is at a place, or -1. */
        const at = new Int32Array(places).fill(-1);
        picked.forEach((hit, i) => {
          const place = hit % places;
          const { x, y, rank } = read[Math.floor(place / size)];
          const row = place % size;
          at[place] = i;
          out.ix[i] = Math.floor(hit / places);
          out.rank[i] = rank[row];
          out.xy[2 * i] = x[row];
          out.xy[2 * i + 1] = y[row];
        });
        /** Where the molecules of each file are, or -1 if it was not read. */
        const from = new Int32Array(boxes.length).fill(-1);
        files.forEach((f, r) => (from[f] = r * size));
        const links = new Int32Array(2 * read.reduce((sum, { to }) => sum + to.length, 0));
        let end = 0;
        read.forEach(({ n: rows, first, to }, r) => {
          for (let i = 0; i < rows; i++) {
            const one = at[r * size + i];
            if (one < 0) continue;
            for (let e = first[i]; e < first[i + 1]; e++) {
              const file = Math.floor(to[e] / size);
              const other = from[file] < 0 ? -1 : at[from[file] + to[e] - file * size];
              if (other < 0) continue;
              links[end++] = one;
              links[end++] = other;
            }
          }
        });
        if (n <= QUICK && end < FEW_LISTED * n) return null;
        // Not a copy: the links of a million molecules take 200 MB.
        return { ...out, links: links.subarray(0, end) };
      }
    }
  };
}

/** The lists a tile manifest points to (``manifest.neighbour_store``), or null when the map has none. */
export async function loadNeighbourStore(
  manifestUrl: string,
  manifest: { neighbour_store?: string } | null
): Promise<NeighbourStore | null> {
  const rel = manifest?.neighbour_store;
  if (!rel) return null;
  const url = new URL(rel, manifestUrl).href;
  try {
    const res = await fetchFile(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const index = (await res.json()) as Index;
    if (index.format !== 'near-v1') throw new Error(`unknown format ${index.format}`);
    return createStore(url, index);
  } catch (e) {
    // Then the groups come from the vectors.
    console.warn(`lists of neighbours ${url}`, e);
    return null;
  }
}
