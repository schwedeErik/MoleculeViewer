/**
 * The explainer opens on one molecule (aspirin, PubChem CID 2244) built out of
 * the map's own points: a ball-and-stick model, lit and slowly turning. The
 * points then become its embedding (drawn as bars), collapse to its place on
 * the map, and burst out into the whole map.
 *
 * molecule.json (from backend/scripts/build_explainer_molecule.py) holds a 3D
 * conformer with hydrogens, the molecule's real MoLFormer embedding and its
 * position on the map. This file turns those into one position per map point
 * for each stage: on the model (with a surface normal, for lighting) and on
 * the embedding chart.
 */

export type Molecule = {
  name: string;
  cid: number;
  atoms: { x: number; y: number; z: number; el: string }[];
  bonds: { a: number; b: number; order: number }[];
  embedding: { model: string; values: number[] };
  /** Where the molecule sits on the map, in the sample's 0..1 frame (y up), and its group there. */
  map: { dataset: string; rank: number; x: number; y: number; group: number };
};

/** Bars per row of the embedding chart; 768 values make four rows. */
export const BARS_PER_ROW = 192;

/** Element index used for colour: 0 = carbon, 1 = oxygen, 2 = nitrogen, 3 = hydrogen. */
const ELEMENT: Record<string, number> = { C: 0, O: 1, N: 2, H: 3 };
/** Ball radii in angstrom: scaled-down van der Waals, the usual ball-and-stick look. */
const RADIUS: Record<string, number> = { H: 0.24, C: 0.4, N: 0.38, O: 0.37 };
const STICK = 0.12;
const DOUBLE_STICK = 0.075;
const DOUBLE_OFFSET = 0.13;

/** Initial tilt of the model, radians around x (applied after the spin around y). */
export const MOLECULE_PITCH = 0.5;

/** Column-major mat3 for GLSL: tilt (around x) after spin (around y). */
export function rotation(yaw: number, pitch = MOLECULE_PITCH): Float32Array {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  // R = Rx(pitch) * Ry(yaw), rows:
  // [ cy,      0,   sy     ]
  // [ sp*sy,   cp, -sp*cy  ]
  // [ -cp*sy,  sp,  cp*cy  ]
  return new Float32Array([cy, sp * sy, -cp * sy, 0, cp, sp, sy, -sp * cy, cp * cy]);
}

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3): V3 => mul(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));

/** A surface to scatter points on: a sphere, or a stick (cylinder) between two points. */
type Shape =
  | { kind: 'ball'; c: V3; r: number; el: number; area: number }
  | { kind: 'stick'; a: V3; b: V3; r: number; el: number; area: number };

function shapes(mol: Molecule): Shape[] {
  const out: Shape[] = [];
  const pos = mol.atoms.map((a) => [a.x, a.y, a.z] as V3);
  const rad = mol.atoms.map((a) => RADIUS[a.el] ?? 0.4);
  const el = mol.atoms.map((a) => ELEMENT[a.el] ?? 0);

  mol.atoms.forEach((_, i) => {
    out.push({ kind: 'ball', c: pos[i], r: rad[i], el: el[i], area: 4 * Math.PI * rad[i] ** 2 });
  });

  for (const b of mol.bonds) {
    const A = pos[b.a];
    const B = pos[b.b];
    const d = norm(sub(B, A));
    // A double bond is two thinner sticks side by side, in the plane of a neighbour.
    let offsets: { o: V3; r: number }[] = [{ o: [0, 0, 0], r: STICK }];
    if (b.order >= 2) {
      const nb = mol.bonds.find((x) => (x.a === b.a || x.b === b.a) && x !== b);
      const other = nb ? pos[nb.a === b.a ? nb.b : nb.a] : add(A, [0, 0, 1]);
      let v = sub(other, A);
      v = sub(v, mul(d, dot(v, d)));
      if (Math.hypot(...v) < 1e-6) v = cross(d, [0, 0, 1]);
      const p = norm(v);
      offsets = [
        { o: mul(p, DOUBLE_OFFSET), r: DOUBLE_STICK },
        { o: mul(p, -DOUBLE_OFFSET), r: DOUBLE_STICK },
      ];
    }
    // Each half of the stick takes its atom's colour, as in most molecule viewers.
    const start = add(A, mul(d, rad[b.a] * 0.8));
    const end = sub(B, mul(d, rad[b.b] * 0.8));
    const mid = mul(add(start, end), 0.5);
    for (const { o, r } of offsets) {
      for (const [p0, p1, e] of [
        [start, mid, el[b.a]],
        [mid, end, el[b.b]],
      ] as [V3, V3, number][]) {
        const len = Math.hypot(...sub(p1, p0));
        out.push({ kind: 'stick', a: add(p0, o), b: add(p1, o), r, el: e, area: 2 * Math.PI * r * len });
      }
    }
  }
  return out;
}

/** Small deterministic RNG, so the drawing is the same on every visit. */
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Counting-sort index order by one coordinate: a comparator sort of 50k indices is the slow part of setup. */
function orderBy(values: Float32Array, stride: number, offset: number, count: number): Uint32Array {
  const bins = 8192;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < count; i += 1) {
    const v = values[i * stride + offset];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const k = (bins - 1) / (hi - lo || 1);
  const bin = new Uint16Array(count);
  const start = new Uint32Array(bins + 1);
  for (let i = 0; i < count; i += 1) {
    bin[i] = Math.floor((values[i * stride + offset] - lo) * k);
    start[bin[i] + 1] += 1;
  }
  for (let b = 0; b < bins; b += 1) start[b + 1] += start[b];
  const idx = new Uint32Array(count);
  for (let i = 0; i < count; i += 1) idx[start[bin[i]]++] = i;
  return idx;
}

export type MoleculePoints = {
  /** Per map point: x, y, z (model space, unit radius, y up) and element. */
  pos: Float32Array;
  /** Per map point: surface normal in model space. */
  normal: Float32Array;
  /** Per map point: x, y (map units) on the embedding chart, and its bar's value (-1..1, scaled). */
  vec: Float32Array;
  /** The chart's box in map units, for labelling it. */
  chart: { x0: number; y0: number; x1: number; y1: number };
};

/**
 * The embedding as a bar chart: four rows of 192 bars, each bar a value going
 * up or down from its row's baseline. Point i belongs to bar i % 768, so every
 * bar gets the same share of points, spread along its height.
 */
function chartPoints(values: number[], count: number, frame: { cx: number; cy: number; scale: number }) {
  const dims = values.length;
  const rows = Math.ceil(dims / BARS_PER_ROW);
  // Scale by a high percentile, not the max: one or two outliers would flatten the rest.
  const mags = values.map(Math.abs).sort((a, b) => a - b);
  const ref = mags[Math.floor(mags.length * 0.98)] || 1;
  const w = frame.scale * 2.1;
  const h = frame.scale * 1.25;
  const x0 = frame.cx - w / 2;
  const y1 = frame.cy + h / 2;
  const pitch = h / rows;
  const half = pitch * 0.42;
  const bw = w / BARS_PER_ROW;
  const rand = rng(768);
  const vec = new Float32Array(count * 3);
  for (let i = 0; i < count; i += 1) {
    const d = i % dims;
    const row = Math.floor(d / BARS_PER_ROW);
    const col = d % BARS_PER_ROW;
    const v = Math.max(-1.15, Math.min(1.15, values[d] / ref));
    const base = y1 - pitch * (row + 0.5);
    vec[i * 3] = x0 + (col + 0.5 + (rand() - 0.5) * 0.4) * bw;
    vec[i * 3 + 1] = base + v * half * ((Math.floor(i / dims) + rand()) / Math.ceil(count / dims));
    vec[i * 3 + 2] = v;
  }
  return { vec, chart: { x0, y0: y1 - h, x1: x0 + w, y1 } };
}

/**
 * One surface point of the model and one chart point per map point, in map order.
 *
 * Model and chart are paired coherently (both sorted into matching columns,
 * then by height inside each column, with the model as seen when it starts to
 * dissolve), so the left of the molecule flows to the left of the chart and
 * the morph reads as one motion rather than a scramble.
 */
export function moleculePoints(
  mol: Molecule,
  count: number,
  frame: { cx: number; cy: number; scale: number },
  yawAtMorph: number
): MoleculePoints {
  const { vec, chart } = chartPoints(mol.embedding.values, count, frame);
  const list = shapes(mol);
  const total = list.reduce((s, x) => s + x.area, 0);
  const rand = rng(2244);

  // Model space is normalised to unit radius so the shader can place and scale it.
  let radius = 0;
  for (const a of mol.atoms) radius = Math.max(radius, Math.hypot(a.x, a.y, a.z) + (RADIUS[a.el] ?? 0.4));

  const pts = new Float32Array(count * 4);
  const nrm = new Float32Array(count * 3);
  let i = 0;
  let carry = 0;
  list.forEach((s, si) => {
    const exact = (s.area / total) * count + carry;
    let n = si === list.length - 1 ? count - i : Math.round(exact);
    carry = exact - n;
    n = Math.min(n, count - i);
    for (let k = 0; k < n; k += 1, i += 1) {
      let p: V3;
      let nv: V3;
      if (s.kind === 'ball') {
        const z = 2 * rand() - 1;
        const phi = 2 * Math.PI * rand();
        const rr = Math.sqrt(1 - z * z);
        nv = [rr * Math.cos(phi), rr * Math.sin(phi), z];
        p = add(s.c, mul(nv, s.r));
      } else {
        const d = sub(s.b, s.a);
        const axis = norm(d);
        const u = norm(cross(axis, Math.abs(axis[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]));
        const v = cross(axis, u);
        const th = 2 * Math.PI * rand();
        nv = add(mul(u, Math.cos(th)), mul(v, Math.sin(th)));
        p = add(add(s.a, mul(d, rand())), mul(nv, s.r));
      }
      pts[i * 4] = p[0] / radius;
      pts[i * 4 + 1] = p[1] / radius;
      pts[i * 4 + 2] = p[2] / radius;
      pts[i * 4 + 3] = s.el;
      nrm.set(nv, i * 3);
    }
  });

  // Screen-space x, y of the model as it starts to dissolve, for the pairing.
  const R = rotation(yawAtMorph);
  const seen = new Float32Array(count * 2);
  for (let j = 0; j < count; j += 1) {
    const x = pts[j * 4], y = pts[j * 4 + 1], z = pts[j * 4 + 2];
    seen[j * 2] = R[0] * x + R[3] * y + R[6] * z;
    seen[j * 2 + 1] = R[1] * x + R[4] * y + R[7] * z;
  }

  const cols = 64;
  const mapIdx = orderBy(vec, 3, 0, count);
  const molIdx = orderBy(seen, 2, 0, count);
  const pos = new Float32Array(count * 4);
  const normal = new Float32Array(count * 3);
  for (let c = 0; c < cols; c += 1) {
    const lo = Math.floor((c * count) / cols);
    const hi = Math.floor(((c + 1) * count) / cols);
    const mapCol = mapIdx.slice(lo, hi).sort((a, b) => vec[a * 3 + 1] - vec[b * 3 + 1]);
    const molCol = molIdx.slice(lo, hi).sort((a, b) => seen[a * 2 + 1] - seen[b * 2 + 1]);
    for (let j = 0; j < mapCol.length; j += 1) {
      const to = mapCol[j];
      const from = molCol[j];
      pos.set(pts.subarray(from * 4, from * 4 + 4), to * 4);
      normal.set(nrm.subarray(from * 3, from * 3 + 3), to * 3);
    }
  }
  return { pos, normal, vec, chart };
}
