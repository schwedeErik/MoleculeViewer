/**
 * The most similar molecules of each molecule in a view.
 *
 * Up to ``EXACT`` molecules every pair is compared. Beyond that the effort would grow with the
 * square of their number, so this is NN-descent (Dong et al. 2011), with a start from random trees
 * as in PyNNDescent, which UMAP uses. A tree halves the molecules again and again by which of two
 * random ones they are closer to, and those that end up in the same small leaf are compared. After
 * that, whoever is similar to my similar ones is probably similar to me: every round looks among
 * the neighbours of the neighbours. The effort per molecule hardly depends on their number.
 *
 * If many similar pairs are known already (see neighbourStore.ts), these are the start instead of
 * the trees, and a single round is enough.
 *
 * Several workers can share the work: a team, of which every member holds all vectors.
 */
import { DISTANCE_WASM } from './distance.wasm';

/** Neighbours per molecule. */
export const K = 15;
/** Up to this many molecules all pairs are compared. */
export const EXACT = 4000;
/** With more molecules than this their vectors are not all fetched and compared: for so many the page takes 3 GB of memory already. */
export const MOST_COMPARED = 250_000;
/** More trees or rounds find more of the true neighbours; these find about 93 %. A team has at most as many members as there are trees. */
const TREES = 12;
const ROUNDS = 3;
/** A molecule with fewer known pairs than this is compared with all others, as its neighbours' neighbours may not lead to the true ones. */
const FEW = 3;
/** Molecules in a leaf at most. */
const LEAF = 64;
/** Links followed from each molecule: to its neighbours, and up to as many that have it as one. */
const LINKS = 2 * K;
/** Compare this many at a time, so that later ones can be given up sooner. */
const BATCH = 24;
/** Marks a neighbour that was not there in the last round. */
const NEW = 1 << 30;
const PLACE = NEW - 1;
/** Farther than any distance. */
const FAR = 0x7fffffff;
const PAGE = 65536;

/** Neighbours of some molecules, ``k`` for each, closest first, with their squared Euclidean distances. */
export type Neighbours = { index: Int32Array; dist2: Float64Array; k: number };
/** The same on the way there. An index can be marked as ``NEW``. */
type Found = { index: Int32Array; dist2: Int32Array };
/** Vectors one after another, ``width`` bytes each. Those of fingerprints have a bit per key. */
type Rows = { bytes: Uint8Array; width: number; bits: boolean; n: number };

/** The steps of a search. Every member of a team gets the same ones and does its part. */
export type Step =
  /** Answered with the neighbours of the molecules in this part when all pairs are compared, else with those of all molecules that are found in this part of the trees. */
  | { step: 'start'; rows: Rows }
  /** Some similar molecules are known; answered with neighbours of the molecules in this part, chosen from those. */
  | { step: 'known'; rows: Rows; links: Links }
  /** The neighbours of all molecules found so far; answered with better ones of the molecules in this part. */
  | { step: 'refine'; found: Found };
export type Answer = Found;
/** Gives a step to all members and returns their answers in the order of their parts. */
export type Team = (step: Step) => Promise<Answer[]>;

/** Molecules linked to each other: those of ``i`` are ``to[first[i]]`` up to ``to[first[i + 1]]``. Every link is in the lists of both. */
export type Links = { first: Int32Array; to: Int32Array };

/** From pairs of ``n`` molecules, two and two, each pair once. */
export function linksOf(pairs: Int32Array, n: number): Links {
  const first = new Int32Array(n + 1);
  for (const i of pairs) first[i + 1]++;
  for (let i = 0; i < n; i++) first[i + 1] += first[i];
  const next = first.slice();
  const to = new Int32Array(pairs.length);
  for (let e = 0; e < pairs.length; e += 2) {
    to[next[pairs[e]]++] = pairs[e + 1];
    to[next[pairs[e + 1]]++] = pairs[e];
  }
  return { first, to };
}

/** Keep the k smallest of a stream of (distance, id) pairs, ascending. */
export function insert(dist: Float64Array, ids: Int32Array, size: number, d: number, id: number): number {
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

/** Compares the row at ``query`` with ``count`` rows from ``rows`` on; all are byte addresses. */
type Compare = (query: number, rows: number, count: number, width: number, out: number) => void;
/** The same for the rows whose numbers are at ``ids``. A comparison ends when the distance has reached ``far``, and gives any number from there on. */
type CompareListed = (query: number, ids: number, count: number, width: number, out: number, far: number) => void;
type Comparers = { row: Compare; listed: CompareListed };

function comparers(memory: WebAssembly.Memory, bits: boolean): Comparers {
  const code = Uint8Array.from(atob(DISTANCE_WASM), (c) => c.charCodeAt(0));
  if (WebAssembly.validate(code)) {
    const made = new WebAssembly.Instance(new WebAssembly.Module(code), { env: { memory } }).exports as Record<string, Compare & CompareListed>;
    return bits ? { row: made.bits, listed: made.bitsListed } : { row: made.int8, listed: made.int8Listed };
  }
  // Browsers from before 2023 cannot compare several numbers at once.
  const bytes = new Int8Array(memory.buffer);
  const words = new Int32Array(memory.buffer);
  const ones = Uint8Array.from({ length: 256 }, (_, v) => v.toString(2).replaceAll('0', '').length);
  const block = bits ? 16 : 64;
  const apart = (p: number, q: number, width: number, far: number) => {
    let s = 0;
    for (let from = 0; from < width && (from === 0 || s < far); from += block) {
      if (bits) for (let b = from; b < from + block; b++) s += ones[(bytes[p + b] ^ bytes[q + b]) & 255];
      else for (let b = from; b < from + block; b++) s += (bytes[p + b] - bytes[q + b]) ** 2;
    }
    return s;
  };
  return {
    row: (query, rows, count, width, out) => {
      for (let r = 0; r < count; r++) words[out / 4 + r] = apart(query, rows + r * width, width, FAR);
    },
    listed: (query, ids, count, width, out, far) => {
      for (let r = 0; r < count; r++) words[out / 4 + r] = apart(query, words[ids / 4 + r] * width, width, far);
    }
  };
}

/** Fingerprints hold only 0 and 1. */
export const isFingerprints = (vec: Int8Array) => vec.every((v) => v === 0 || v === 1);

function pack(vec: Int8Array, n: number, dims: number): Rows {
  const bits = isFingerprints(vec);
  // As many bytes as are compared at once.
  const width = bits ? 16 * Math.ceil(dims / 128) : 64 * Math.ceil(dims / 64);
  const bytes = new Uint8Array(n * width);
  for (let i = 0; i < n; i++) {
    const row = i * width;
    if (!bits) bytes.set(vec.subarray(i * dims, (i + 1) * dims), row);
    else for (let d = 0; d < dims; d++) bytes[row + (d >> 3)] |= vec[i * dims + d] << (d & 7);
  }
  return { bytes, width, bits, n };
}

/** Vectors in the memory of the fast code. */
class Vectors {
  readonly n: number;
  /** Where distances go. */
  readonly results: Int32Array;
  /** Where the rows to compare with are listed. */
  readonly ids: Int32Array;
  private readonly width: number;
  private readonly bytes: Uint8Array;
  private readonly compare: Comparers;
  /** Address after the vectors, with room for those of a leaf. */
  private readonly spare: number;

  constructor({ bytes, width, bits, n }: Rows) {
    this.n = n;
    this.width = width;
    this.spare = n * width;
    const results = this.spare + LEAF * width;
    const memory = new WebAssembly.Memory({ initial: Math.ceil((results + 8 * n) / PAGE) });
    this.bytes = new Uint8Array(memory.buffer);
    this.bytes.set(bytes);
    this.results = new Int32Array(memory.buffer, results, n);
    this.ids = new Int32Array(memory.buffer, results + 4 * n, n);
    this.compare = comparers(memory, bits);
  }

  /** Distances of one molecule to all. */
  toAll(p: number) {
    this.compare.row(p * this.width, 0, this.n, this.width, this.results.byteOffset);
  }

  /** Distances of one molecule to the first ``count`` in ``ids``. */
  toListed(p: number, count: number, far = FAR) {
    this.compare.listed(p * this.width, this.ids.byteOffset, count, this.width, this.results.byteOffset, far);
  }

  distance(p: number, q: number): number {
    this.compare.row(p * this.width, q * this.width, 1, this.width, this.results.byteOffset);
    return this.results[0];
  }

  /** Goes through all pairs of a leaf. Brought together first, as reading scattered vectors takes longer than comparing them. */
  pairs(leaf: Int32Array, found: (p: number, q: number, d: number) => void) {
    const { width, spare, bytes, results } = this;
    leaf.forEach((p, a) => bytes.copyWithin(spare + a * width, p * width, (p + 1) * width));
    for (let a = 0; a + 1 < leaf.length; a++) {
      const count = leaf.length - a - 1;
      this.compare.row(spare + a * width, spare + (a + 1) * width, count, width, results.byteOffset);
      for (let b = 0; b < count; b++) found(leaf[a], leaf[a + 1 + b], results[b]);
    }
  }

  /** A random tree: all molecules, one leaf after another, and where each leaf starts. */
  tree(seed: number): { order: Int32Array; starts: number[] } {
    const { n, results, ids } = this;
    const random = randoms(seed);
    const order = Int32Array.from({ length: n }, (_, p) => p);
    const starts: number[] = [];
    const side = new Int32Array(n);
    const halve = (from: number, to: number) => {
      const count = to - from;
      if (count <= LEAF) {
        starts.push(from);
        return;
      }
      const a = Math.floor(random() * count);
      const b = (a + 1 + Math.floor(random() * (count - 1))) % count;
      const [one, other] = [order[from + a], order[from + b]];
      ids.set(order.subarray(from, to));
      // The first 64 numbers are enough for this, as they are the most important ones. That is where giving up at once ends.
      this.toListed(one, count, 0);
      side.set(results.subarray(0, count));
      this.toListed(other, count, 0);
      for (let p = 0; p < count; p++) side[p] -= results[p];
      const middle = count >> 1;
      split(side, order, from, count, middle);
      halve(from, from + middle);
      halve(from + middle, to);
    };
    halve(0, n);
    starts.push(n);
    return { order, starts };
  }
}

/** Sorts just enough that the ``middle`` smallest of ``count`` sides come first, and the molecules from ``from`` on with them. */
function split(side: Int32Array, order: Int32Array, from: number, count: number, middle: number) {
  let lo = 0;
  let hi = count - 1;
  while (lo < hi) {
    const pivot = side[(lo + hi) >> 1];
    let a = lo;
    let b = hi;
    while (a <= b) {
      while (side[a] < pivot) a++;
      while (side[b] > pivot) b--;
      if (a > b) break;
      const s = side[a];
      side[a] = side[b];
      side[b] = s;
      const p = order[from + a];
      order[from + a++] = order[from + b];
      order[from + b--] = p;
    }
    if (middle <= b) hi = b;
    else if (middle >= a) lo = a;
    else return;
  }
}

/** The same random numbers for the same seed (mulberry32), so that a view always gets the same neighbours. */
function randoms(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

/** The nearest found so far, for ``n`` molecules. */
class Lists {
  readonly index: Int32Array;
  readonly dist2: Int32Array;
  constructor(
    n: number,
    private k: number
  ) {
    this.index = new Int32Array(n * k).fill(-1);
    this.dist2 = new Int32Array(n * k).fill(FAR);
  }

  /** The distance from which on a molecule is no longer among the nearest. */
  far(row: number): number {
    return this.dist2[(row + 1) * this.k - 1];
  }

  /** ``p`` must be closer than ``far``. */
  add(row: number, p: number, d: number) {
    const { index, dist2, k } = this;
    const first = row * k;
    let at = first + k - 1;
    for (let a = first; a <= at; a++) if ((index[a] & PLACE) === (p & PLACE) && index[a] >= 0) return;
    for (; at > first && dist2[at - 1] > d; at--) {
      dist2[at] = dist2[at - 1];
      index[at] = index[at - 1];
    }
    dist2[at] = d;
    index[at] = p;
  }
}

/** One member of a team: does part ``part`` of ``parts``. */
export class Member {
  private vectors: Vectors | null = null;

  constructor(
    private part = 0,
    private parts = 1
  ) {}

  work(step: Step): Answer {
    if (step.step === 'refine') return this.refine(step.found);
    this.vectors = new Vectors(step.rows);
    if (step.step === 'known') return this.choose(step.links);
    return step.rows.n <= EXACT ? this.compareAll() : this.growTrees();
  }

  private range(): [number, number] {
    const { n } = this.vectors!;
    return [Math.floor((n * this.part) / this.parts), Math.floor((n * (this.part + 1)) / this.parts)];
  }

  private compareAll(): Found {
    const vectors = this.vectors!;
    const { n, results } = vectors;
    const [from, to] = this.range();
    const lists = new Lists(to - from, Math.min(K, n - 1));
    for (let p = from; p < to; p++) {
      vectors.toAll(p);
      results[p] = FAR;
      let far = FAR;
      for (let q = 0; q < n; q++) {
        if (results[q] >= far) continue;
        lists.add(p - from, q, results[q]);
        far = lists.far(p - from);
      }
    }
    return lists;
  }

  private choose({ first, to }: Links): Found {
    const vectors = this.vectors!;
    const { n, ids, results } = vectors;
    const random = randoms(this.part);
    const [from, end] = this.range();
    const lists = new Lists(end - from, K);
    for (let p = from; p < end; p++) {
      const row = p - from;
      const known = to.subarray(first[p], first[p + 1]);
      if (known.length < FEW) {
        vectors.toAll(p);
        for (let q = 0; q < n; q++) if (q !== p && results[q] < lists.far(row)) lists.add(row, q | NEW, results[q]);
        continue;
      }
      ids.set(known);
      vectors.toListed(p, known.length);
      for (let a = 0; a < known.length; a++) if (results[a] < lists.far(row)) lists.add(row, known[a] | NEW, results[a]);
      // Every molecule needs a full list; any others do for the start.
      while (lists.far(row) === FAR) {
        const q = Math.floor(random() * n);
        if (q !== p) lists.add(row, q | NEW, vectors.distance(p, q));
      }
    }
    return lists;
  }

  private growTrees(): Found {
    const vectors = this.vectors!;
    const lists = new Lists(vectors.n, K);
    for (let t = this.part; t < TREES; t += this.parts) {
      const { order, starts } = vectors.tree(t + 1);
      for (let l = 0; l + 1 < starts.length; l++) {
        vectors.pairs(order.subarray(starts[l], starts[l + 1]), (p, q, d) => {
          if (d < lists.far(p)) lists.add(p, q | NEW, d);
          if (d < lists.far(q)) lists.add(q, p | NEW, d);
        });
      }
    }
    return lists;
  }

  private refine({ index, dist2 }: Found): Found {
    const vectors = this.vectors!;
    const { n, ids, results } = vectors;
    // Whom each molecule is linked to: its neighbours, and those that have it as one, the closest ones first in case there are more.
    const links = new Int32Array(n * LINKS);
    const linked = new Int32Array(n).fill(K);
    for (let p = 0; p < n; p++) for (let a = 0; a < K; a++) links[p * LINKS + a] = index[p * K + a];
    for (let a = 0; a < K; a++) {
      for (let p = 0; p < n; p++) {
        const link = index[p * K + a];
        const q = link & PLACE;
        if (linked[q] < LINKS) links[q * LINKS + linked[q]++] = p | (link & NEW);
      }
    }
    const [from, to] = this.range();
    const lists = new Lists(to - from, K);
    for (let a = from * K; a < to * K; a++) lists.index[a - from * K] = index[a] & PLACE;
    lists.dist2.set(dist2.subarray(from * K, to * K));
    /** The last molecule each one was compared with. */
    const seen = new Int32Array(n).fill(-1);
    for (let p = from; p < to; p++) {
      const row = p - from;
      seen[p] = p;
      for (let a = p * K; a < (p + 1) * K; a++) seen[index[a] & PLACE] = p;
      let count = 0;
      const last = p * LINKS + linked[p];
      for (let a = p * LINKS; a < last; a++) {
        const via = links[a];
        const q = via & PLACE;
        if (seen[q] !== p) {
          seen[q] = p;
          ids[count++] = q;
        }
        const end = q * LINKS + linked[q];
        for (let b = q * LINKS; b < end; b++) {
          // Two old links in a row were followed in the last round.
          if (((via | links[b]) & NEW) === 0) continue;
          const other = links[b] & PLACE;
          if (seen[other] === p) continue;
          seen[other] = p;
          ids[count++] = other;
        }
        if (count < BATCH && a + 1 < last) continue;
        vectors.toListed(p, count, lists.far(row));
        for (let c = 0; c < count; c++) if (results[c] < lists.far(row)) lists.add(row, ids[c] | NEW, results[c]);
        count = 0;
      }
    }
    return lists;
  }
}

/** Squared distance between any two molecules. */
export function between(vec: Int8Array, n: number, dims: number): (i: number, j: number) => number {
  const vectors = new Vectors(pack(vec, n, dims));
  return (i, j) => vectors.distance(i, j);
}

/** Calls ``each`` for every one of the ``m`` molecules ``more`` with the numbers of the ``k`` most similar to it among the ``n`` in ``vec``, closest first. */
export function nearestAmong(
  vec: Int8Array,
  n: number,
  more: Int8Array,
  m: number,
  dims: number,
  k: number,
  each: (q: number, ids: Int32Array) => void
) {
  const all = new Int8Array((n + m) * dims);
  all.set(vec);
  all.set(more, n * dims);
  const vectors = new Vectors(pack(all, n + m, dims));
  const dist = new Float64Array(k);
  const ids = new Int32Array(k);
  for (let q = 0; q < m; q++) {
    let size = 0;
    for (let r = 0; r < n; r += BATCH) {
      const count = Math.min(BATCH, n - r);
      const far = size < k ? FAR : dist[k - 1];
      for (let c = 0; c < count; c++) vectors.ids[c] = r + c;
      vectors.toListed(n + q, count, far);
      for (let c = 0; c < count; c++) {
        const d = vectors.results[c];
        if (size < k || d < dist[k - 1]) size = insert(dist, ids, size, d, r + c);
      }
    }
    each(q, ids.subarray(0, size));
  }
}

/** A team of one, on the current thread. */
export function alone(): Team {
  const member = new Member();
  return async (step) => [member.work(step)];
}

/** ``pairs`` are similar molecules that are known already, two and two, each pair once. */
export async function nearest(
  vec: Int8Array,
  n: number,
  dims: number,
  team: Team = alone(),
  pairs: Int32Array | null = null
): Promise<Neighbours> {
  const rows = pack(vec, n, dims);
  if (n <= EXACT) {
    const { index, dist2 } = join(await team({ step: 'start', rows }));
    return { index, dist2: Float64Array.from(dist2), k: Math.min(K, n - 1) };
  }
  // Similar molecules next to each other are read faster, so the search goes by places in the order of a tree.
  const { order } = new Vectors(rows).tree(0);
  const { bytes, width } = rows;
  const sorted = new Uint8Array(bytes.length);
  order.forEach((i, p) => sorted.set(bytes.subarray(i * width, (i + 1) * width), p * width));
  const start = { ...rows, bytes: sorted };
  let found: Found;
  if (pairs) {
    const place = new Int32Array(n);
    order.forEach((i, p) => (place[i] = p));
    const links = linksOf(pairs.map((i) => place[i]), n);
    found = join(await team({ step: 'refine', found: join(await team({ step: 'known', rows: start, links })) }));
  } else {
    found = merge(await team({ step: 'start', rows: start }));
    for (let r = 0; r < ROUNDS; r++) found = join(await team({ step: 'refine', found }));
  }

  const out = { index: new Int32Array(n * K), dist2: new Float64Array(n * K), k: K };
  for (let p = 0; p < n; p++) {
    for (let a = 0; a < K; a++) {
      out.index[order[p] * K + a] = order[found.index[p * K + a] & PLACE];
      out.dist2[order[p] * K + a] = found.dist2[p * K + a];
    }
  }
  return out;
}

/** Puts the answers for the parts of the molecules one after another. */
function join(parts: Found[]): Found {
  if (parts.length === 1) return parts[0];
  const length = parts.reduce((s, { index }) => s + index.length, 0);
  const out = { index: new Int32Array(length), dist2: new Int32Array(length) };
  let at = 0;
  for (const { index, dist2 } of parts) {
    out.index.set(index, at);
    out.dist2.set(dist2, at);
    at += index.length;
  }
  return out;
}

/** The nearest from several answers for the same molecules. */
function merge(parts: Found[]): Found {
  return parts.reduce((one, other) => {
    const { length } = one.index;
    const out = { index: new Int32Array(length), dist2: new Int32Array(length) };
    for (let row = 0; row < length; row += K) {
      let a = row;
      let b = row;
      next: for (let at = row; at < row + K; ) {
        const first = one.dist2[a] <= other.dist2[b];
        const d = first ? one.dist2[a] : other.dist2[b];
        const p = first ? one.index[a++] : other.index[b++];
        // One that is in both comes twice, at the same distance.
        for (let c = at - 1; c >= row && out.dist2[c] === d; c--) if (out.index[c] === p) continue next;
        out.index[at] = p;
        out.dist2[at++] = d;
      }
    }
    return out;
  });
}
