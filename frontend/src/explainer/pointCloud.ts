/**
 * The explainer page draws real molecules: a 60,000-molecule sample of PubChem's
 * nine million, with real map coordinates and the real deployed rank (see
 * backend/scripts/build_explainer_data.py). Points arrive ordered by rank, so
 * "the best 2,000" is simply the first 2,000 of the array.
 */

import type { Molecule } from './molecule';

export type Sample = {
  /** The real first `count` molecules by rank — what the map draws first. */
  ranked: Int16Array;
  /** A uniform random sample of the whole dataset — the baseline to beat. */
  random: Int16Array;
  count: number;
  scale: number;
  moleculesTotal: number;
  examples: string[];
  /** The molecule the opening is drawn with; null if it failed to load. */
  molecule: Molecule | null;
  /** Some of the cloud's molecules placed in a 3D embedding space; null if it failed to load. */
  space: Space | null;
};

/**
 * A 3D view of embedding space (backend/scripts/build_explainer_space.py):
 * `index` names cloud points (indices into `random`), `xyz` is where each sits
 * in 3D, and `aspirin` is the opening molecule's own place there.
 */
export type Space = {
  index: Uint16Array;
  xyz: Float32Array;
  /** The same molecules in a 2D UMAP of the same embeddings, started from the 3D layout. */
  flat: Float32Array;
  aspirin: [number, number, number];
  aspirinFlat: [number, number];
  model: string;
};

type SpaceMeta = { count: number; scale: number; aspirin: [number, number, number]; aspirin_flat: [number, number]; model: string };

async function loadSpace(base: string, dataset: string): Promise<Space | null> {
  try {
    const [meta, buf] = await Promise.all([
      fetch(`${base}explainer/${dataset}-space.json`).then((r) => (r.ok ? (r.json() as Promise<SpaceMeta>) : Promise.reject())),
      fetch(`${base}explainer/${dataset}-space.bin`).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject())),
    ]);
    const index = new Uint16Array(buf, 0, meta.count);
    const raw = new Int16Array(buf, meta.count * 2, meta.count * 3);
    const xyz = new Float32Array(meta.count * 3);
    for (let i = 0; i < xyz.length; i += 1) xyz[i] = raw[i] / meta.scale;
    const raw2 = new Int16Array(buf, meta.count * 8, meta.count * 2);
    const flat = new Float32Array(meta.count * 2);
    for (let i = 0; i < flat.length; i += 1) flat[i] = raw2[i] / meta.scale;
    return { index, xyz, flat, aspirin: meta.aspirin, aspirinFlat: meta.aspirin_flat, model: meta.model };
  } catch {
    return null;
  }
}

type Meta = {
  points: number;
  scale: number;
  molecules_total: number;
  examples: string[];
};

/** Viridis, the scale the map uses for rank, sampled at five stops. */
const VIRIDIS: [number, number, number][] = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

export function viridis(t: number): string {
  const x = Math.min(0.999, Math.max(0, t)) * (VIRIDIS.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  const [r1, g1, b1] = VIRIDIS[i];
  const [r2, g2, b2] = VIRIDIS[i + 1];
  const mix = (a: number, b: number) => Math.round(a + (b - a) * f);
  return `rgb(${mix(r1, r2)},${mix(g1, g2)},${mix(b1, b2)})`;
}

export async function loadSample(base: string, dataset: string): Promise<Sample> {
  const [meta, buf, molecule, space] = await Promise.all([
    fetch(`${base}explainer/${dataset}-sample.json`).then((r) => r.json() as Promise<Meta>),
    fetch(`${base}explainer/${dataset}-sample.bin`).then((r) => r.arrayBuffer()),
    fetch(`${base}explainer/molecule.json`)
      .then((r) => (r.ok ? (r.json() as Promise<Molecule>) : null))
      .catch(() => null),
    loadSpace(base, dataset),
  ]);
  const all = new Int16Array(buf);
  const count = Math.min(meta.points, all.length / 4); // two arrays of `count` points
  return {
    ranked: all.subarray(0, count * 2),
    random: all.subarray(count * 2, count * 4),
    count,
    scale: meta.scale,
    moleculesTotal: meta.molecules_total,
    examples: meta.examples,
    molecule,
    space,
  };
}

export type DrawOptions = {
  /** How many molecules may be drawn. */
  budget: number;
  /** Ranked order draws the best first; random order draws an arbitrary subset. */
  order: 'ranked' | 'random';
  /** Point radius in CSS pixels. */
  size?: number;
  /** Colour every point the same instead of by rank. */
  flat?: string;
  /** Slice of the viridis scale to use, so dark-purple ranks stay visible on a dark page. */
  ramp?: [number, number];
  /** Draw only the first `progress` share of the budget (used for the one load animation). */
  progress?: number;
  /** Camera: centre in 0..1 map coordinates and a zoom factor (1 = whole map). */
  view?: { cx: number; cy: number; zoom: number };
  /** 0..1, multiplies the point alpha. */
  opacity?: number;
};

/** Size the backing store to the device's pixels and return the CSS-pixel box. */
export function fitCanvas(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } | null {
  const ctx = canvas.getContext('2d');
  const rect = canvas.getBoundingClientRect();
  if (!ctx || rect.width === 0 || rect.height === 0) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

export function draw(canvas: HTMLCanvasElement, sample: Sample, opts: DrawOptions): void {
  const fitted = fitCanvas(canvas);
  if (!fitted) return;
  const { ctx, w, h } = fitted;
  const { budget, order, size = 1.6, flat, progress = 1, ramp = [0.25, 1], view, opacity = 1 } = opts;

  ctx.clearRect(0, 0, w, h);
  if (opacity <= 0) return;
  ctx.globalAlpha = opacity;
  // Square aspect, centred, with a small margin so points never touch the edge.
  const pad = size * 2;
  const base = Math.min(w, h) - pad * 2;
  const zoom = view?.zoom ?? 1;
  const span = base * zoom;
  // Keep the camera centre fixed in the middle of the canvas as the zoom grows.
  const cx = view?.cx ?? 0.5;
  const cy = view?.cy ?? 0.5;
  const ox = w / 2 - cx * span;
  const oy = h / 2 - (1 - cy) * span;

  const n = Math.min(Math.round(budget * progress), sample.count);
  const s = sample.scale;
  const pts = order === 'ranked' ? sample.ranked : sample.random;
  for (let i = 0; i < n; i += 1) {
    const x = ox + (pts[i * 2] / s) * span;
    const y = oy + span - (pts[i * 2 + 1] / s) * span; // y up
    ctx.fillStyle = flat ?? viridis(ramp[0] + (i / sample.count) * (ramp[1] - ramp[0]));
    if (x < -size || x > w + size || y < -size || y > h + size) continue;
    ctx.fillRect(x - size / 2, y - size / 2, size, size);
  }
  ctx.globalAlpha = 1;
}

/** Share of a grid that holds at least one drawn point — the page's own coverage read-out. */
export function gridCoverage(sample: Sample, budget: number, order: 'ranked' | 'random', cells = 48): number {
  const seen = new Uint8Array(cells * cells);
  const n = Math.min(budget, sample.count);
  const s = sample.scale;
  const pts = order === 'ranked' ? sample.ranked : sample.random;
  let filled = 0;
  for (let i = 0; i < n; i += 1) {
    const cx = Math.min(cells - 1, Math.floor((pts[i * 2] / s) * cells));
    const cy = Math.min(cells - 1, Math.floor((pts[i * 2 + 1] / s) * cells));
    const k = cy * cells + cx;
    if (!seen[k]) {
      seen[k] = 1;
      filled += 1;
    }
  }
  // Cells the full sample reaches at all — the rest is empty space outside the map's shape.
  return filled / occupiedCells(sample, cells);
}

let occupiedCache: { cells: number; value: number } | null = null;

function occupiedCells(sample: Sample, cells: number): number {
  if (occupiedCache?.cells === cells) return occupiedCache.value;
  const seen = new Uint8Array(cells * cells);
  const s = sample.scale;
  let filled = 0;
  // Both arrays together: the cells the dataset reaches at all.
  for (let i = 0; i < sample.count * 2; i += 1) {
    const pts = i < sample.count ? sample.ranked : sample.random;
    const j = i < sample.count ? i : i - sample.count;
    const cx = Math.min(cells - 1, Math.floor((pts[j * 2] / s) * cells));
    const cy = Math.min(cells - 1, Math.floor((pts[j * 2 + 1] / s) * cells));
    const k = cy * cells + cx;
    if (!seen[k]) {
      seen[k] = 1;
      filled += 1;
    }
  }
  occupiedCache = { cells, value: filled };
  return filled;
}
