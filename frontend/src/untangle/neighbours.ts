/**
 * The most similar molecules of each molecule in a view.
 *
 * Up to ``EXACT`` molecules every pair is compared. Beyond that the effort would grow with the
 * square of their number, so they are first sorted into cells around a few of them, and each is
 * compared only with those in the cells closest to it (an inverted file index, as in FAISS).
 * What that misses is mostly found among the neighbours of its neighbours (the idea behind
 * NN-descent, which UMAP uses). Several workers can share the work: a team, of which every
 * member holds all vectors and answers for its own part of the molecules.
 */
import { DISTANCE_WASM } from './distance.wasm';

/** Neighbours per molecule. */
export const K = 15;
/** Up to this many molecules all pairs are compared. */
export const EXACT = 4000;
/** Each molecule is compared with those in this many cells; there are twice the square root of the molecules. */
const PROBES = 10;
export const cellCount = (n: number) => Math.round(2 * Math.sqrt(n));
/** Rounds of looking among the neighbours' neighbours. With these settings about 95 % of the true neighbours are found. */
export const REFINE = 2;
/** Rows start at addresses that are a multiple of this, as many bytes as are compared at once. */
const BLOCK = 16;
const PAGE = 65536;

/** Neighbours of some molecules, ``k`` for each, closest first, with their squared Euclidean distances. */
export type Neighbours = { index: Int32Array; dist2: Float64Array; k: number };

/** The steps of a search. Every member of a team gets the same ones and answers for its part. */
export type Step =
  /** Answered with neighbours when all pairs are compared, else with the ``PROBES`` closest cells of each molecule. */
  | { step: 'start'; vec: Int8Array; n: number; dims: number }
  /** The closest cells of all molecules. */
  | { step: 'cells'; closest: Int32Array }
  /** The neighbours of all molecules found so far. */
  | { step: 'refine'; found: Neighbours };
export type Answer = Neighbours | Int32Array;
/** Gives a step to all members and returns their answers in the order of their parts. */
export type Team = (step: Step) => Promise<Answer[]>;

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

function comparers(memory: WebAssembly.Memory): { int8: Compare; bits: Compare } {
  const code = Uint8Array.from(atob(DISTANCE_WASM), (c) => c.charCodeAt(0));
  if (WebAssembly.validate(code)) {
    return new WebAssembly.Instance(new WebAssembly.Module(code), { env: { memory } }).exports as { int8: Compare; bits: Compare };
  }
  // Browsers from before 2023 cannot compare several numbers at once.
  const slowly =
    (apart: (a: number, b: number) => number): Compare =>
    (query, rows, count, width, out) => {
      const bytes = new Int8Array(memory.buffer);
      const results = new Int32Array(memory.buffer, out, count);
      for (let r = 0; r < count; r++, rows += width) {
        let s = 0;
        for (let p = 0; p < width; p++) s += apart(bytes[query + p], bytes[rows + p]);
        results[r] = s;
      }
    };
  const ones = Uint8Array.from({ length: 256 }, (_, v) => v.toString(2).replaceAll('0', '').length);
  return { int8: slowly((a, b) => (a - b) ** 2), bits: slowly((a, b) => ones[(a ^ b) & 255]) };
}

/** One member of a team: finds the neighbours of the molecules in part ``part`` of ``parts``. */
export class Member {
  private n = 0;
  private k = 0;
  /** The part, as places in the memory. */
  private from = 0;
  private to = 0;
  private memory = new WebAssembly.Memory({ initial: 1 });
  private compare: Compare | null = null;
  /** Bytes per row. */
  private width = 0;
  /** Where the distances go, after the rows. */
  private results = new Int32Array(0);
  /** Molecule at each place in the memory, and the place of each; the cells lie one after another. */
  private order = new Int32Array(0);
  private place = new Int32Array(0);
  /** The nearest found so far for the molecule at hand. */
  private dist = new Float64Array(0);
  private ids = new Int32Array(0);
  private size = 0;

  constructor(
    private part = 0,
    private parts = 1
  ) {}

  work(step: Step): Answer {
    if (step.step === 'start') return this.start(step.vec, step.n, step.dims);
    if (step.step === 'cells') return this.searchCells(step.closest);
    return this.refine(step.found);
  }

  /** Squared distance between any two molecules of ``vec``. */
  static between(vec: Int8Array, n: number, dims: number): (i: number, j: number) => number {
    const member = new Member();
    member.load(vec, n, dims);
    return (i, j) => member.distance(i, j);
  }

  private start(vec: Int8Array, n: number, dims: number): Answer {
    this.load(vec, n, dims);
    this.k = Math.min(K, n - 1);
    this.from = Math.floor((n * this.part) / this.parts);
    this.to = Math.floor((n * (this.part + 1)) / this.parts);
    this.order = Int32Array.from({ length: n }, (_, i) => i);
    this.place = this.order.slice();
    if (n <= EXACT) return this.lists((p) => this.scan(p, 0, n));
    // The first molecules are the centres of the cells: in a random order any are as good as others.
    const closest = new Int32Array((this.to - this.from) * PROBES);
    this.collect(PROBES);
    for (let i = this.from; i < this.to; i++) {
      this.size = 0;
      this.scan(i, 0, cellCount(n), -1);
      closest.set(this.ids, (i - this.from) * PROBES);
    }
    return closest;
  }

  /** Puts the vectors into the memory of the fast code. */
  private load(vec: Int8Array, n: number, dims: number) {
    this.n = n;
    // Fingerprints hold only 0 and 1 and are packed, eight keys to a byte.
    const bits = vec.every((v) => v === 0 || v === 1);
    const used = bits ? Math.ceil(dims / 8) : dims;
    this.width = Math.ceil(used / BLOCK) * BLOCK;
    const bytes = n * this.width + 4 * n;
    // A fresh memory each time: it can grow but not shrink, and starts out as zeros.
    this.memory = new WebAssembly.Memory({ initial: Math.ceil(bytes / PAGE) });
    const functions = comparers(this.memory);
    this.compare = bits ? functions.bits : functions.int8;
    this.results = new Int32Array(this.memory.buffer, n * this.width, n);
    const rows = this.rows();
    for (let i = 0; i < n; i++) {
      const row = i * this.width;
      if (!bits) rows.set(vec.subarray(i * dims, (i + 1) * dims), row);
      else for (let d = 0; d < dims; d++) rows[row + (d >> 3)] |= vec[i * dims + d] << (d & 7);
    }
  }

  private searchCells(closest: Int32Array): Neighbours {
    const { n, width } = this;
    const start = new Int32Array(cellCount(n) + 1);
    for (let i = 0; i < n; i++) start[closest[i * PROBES] + 1]++;
    for (let c = 1; c < start.length; c++) start[c] += start[c - 1];
    const next = start.slice();
    const rows = this.rows();
    const old = rows.slice();
    for (let i = 0; i < n; i++) {
      const p = next[closest[i * PROBES]]++;
      this.order[p] = i;
      this.place[i] = p;
      rows.set(old.subarray(i * width, (i + 1) * width), p * width);
    }
    return this.lists((p) => {
      const mine = this.order[p] * PROBES;
      for (let a = mine; a < mine + PROBES; a++) this.scan(p, start[closest[a]], start[closest[a] + 1]);
    });
  }

  private refine({ index, dist2, k }: Neighbours): Neighbours {
    const { order, place, n } = this;
    // Whom each molecule is linked to: its neighbours, and up to as many that have it as one.
    const links = new Int32Array(n * 2 * k);
    const linked = new Int32Array(n).fill(k);
    for (let i = 0; i < n; i++) links.set(index.subarray(i * k, (i + 1) * k), i * 2 * k);
    // The closest ones first, in case there are more.
    for (let a = 0; a < k; a++) {
      for (let i = 0; i < n; i++) {
        const j = index[i * k + a];
        if (linked[j] < 2 * k) links[j * 2 * k + linked[j]++] = i;
      }
    }
    /** The last molecule each one was compared with. */
    const seen = new Int32Array(n).fill(-1);
    return this.lists((p) => {
      const i = order[p];
      seen[i] = i;
      for (let a = i * k; a < (i + 1) * k; a++) {
        seen[index[a]] = i;
        this.offer(dist2[a], place[index[a]]);
      }
      const compare = (j: number) => {
        if (seen[j] === i) return;
        seen[j] = i;
        this.offer(this.distance(p, place[j]), place[j]);
      };
      const own = i * 2 * k;
      for (let a = own; a < own + linked[i]; a++) {
        compare(links[a]);
        const other = links[a] * 2 * k;
        for (let b = other; b < other + linked[links[a]]; b++) compare(links[b]);
      }
    });
  }

  private rows(): Uint8Array {
    return new Uint8Array(this.memory.buffer, 0, this.n * this.width);
  }

  private collect(k: number) {
    this.dist = new Float64Array(k);
    this.ids = new Int32Array(k);
    this.size = 0;
  }

  private offer(d: number, id: number) {
    const { dist, ids, size } = this;
    if (size < dist.length || d < dist[dist.length - 1]) this.size = insert(dist, ids, size, d, id);
  }

  private distance(p: number, q: number): number {
    const { width, results } = this;
    this.compare!(p * width, q * width, 1, width, results.byteOffset);
    return results[0];
  }

  /** Compare the molecule at place ``p`` with those from ``from`` to ``to``, except the one at ``skip``. */
  private scan(p: number, from: number, to: number, skip = p) {
    const { width, dist, ids, results } = this;
    this.compare!(p * width, from * width, to - from, width, results.byteOffset);
    const k = dist.length;
    let { size } = this;
    let far = size < k ? Infinity : dist[k - 1];
    for (let a = 0; a < to - from; a++) {
      const d = results[a];
      if (d >= far || from + a === skip) continue;
      size = insert(dist, ids, size, d, from + a);
      if (size === k) far = dist[k - 1];
    }
    this.size = size;
  }

  /** The neighbours that ``find`` offers for every molecule of this part, as molecules, not places. */
  private lists(find: (place: number) => void): Neighbours {
    const { k, from, to, order } = this;
    const index = new Int32Array((to - from) * k);
    const dist2 = new Float64Array((to - from) * k);
    this.collect(k);
    for (let p = from; p < to; p++) {
      this.size = 0;
      find(p);
      const row = (p - from) * k;
      for (let a = 0; a < k; a++) index[row + a] = order[this.ids[a]];
      dist2.set(this.dist, row);
    }
    return { index, dist2, k };
  }
}

/** A team of one, on the current thread. */
export function alone(): Team {
  const member = new Member();
  return async (step) => [member.work(step)];
}

export async function nearest(vec: Int8Array, n: number, dims: number, team: Team = alone()): Promise<Neighbours> {
  const first = await team({ step: 'start', vec, n, dims });
  if (!(first[0] instanceof Int32Array)) return join(first as Neighbours[]);
  const closest = new Int32Array(n * PROBES);
  let at = 0;
  for (const part of first as Int32Array[]) {
    closest.set(part, at);
    at += part.length;
  }
  // From here on the parts are places in the cells' order, which is also how the answers come back.
  const start = new Int32Array(cellCount(n) + 1);
  for (let i = 0; i < n; i++) start[closest[i * PROBES] + 1]++;
  for (let c = 1; c < start.length; c++) start[c] += start[c - 1];
  const place = Int32Array.from({ length: n }, (_, i) => start[closest[i * PROBES]]++);
  let found = join((await team({ step: 'cells', closest })) as Neighbours[], place);
  for (let r = 0; r < REFINE; r++) found = join((await team({ step: 'refine', found })) as Neighbours[], place);
  return found;
}

/** Puts the parts together, sorted by molecule when ``place`` says where each one is. */
function join(parts: Neighbours[], place?: Int32Array): Neighbours {
  const { k } = parts[0];
  const length = parts.reduce((s, { index }) => s + index.length, 0);
  const index = new Int32Array(length);
  const dist2 = new Float64Array(length);
  let at = 0;
  for (const part of parts) {
    index.set(part.index, at);
    dist2.set(part.dist2, at);
    at += part.index.length;
  }
  if (!place) return { index, dist2, k };
  const out = { index: new Int32Array(length), dist2: new Float64Array(length), k };
  place.forEach((p, i) => {
    out.index.set(index.subarray(p * k, (p + 1) * k), i * k);
    out.dist2.set(dist2.subarray(p * k, (p + 1) * k), i * k);
  });
  return out;
}
