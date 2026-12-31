/**
 * The explainer page draws real molecules: a random sample of the PubChem map the
 * app shows, with each molecule's place on it and its group, and aspirin's group
 * from closer up (see backend/scripts/build_explainer_data.py).
 */

import type { Molecule } from './molecule';

/** The map the tour ends on. */
export const DATASET = 'pubchem9m_molformer';

export type Sample = {
  /** x, y of each molecule on the map, in units of 1 / `scale` of the map's side. */
  places: Int16Array;
  /** Its group; 0 is the largest. */
  group: Uint8Array;
  count: number;
  scale: number;
  /** The molecule the opening is drawn with; null if it failed to load. */
  molecule: Molecule | null;
  /** Some of the cloud's molecules placed in a 3D embedding space; null if it failed to load. */
  space: Space | null;
  /** Molecules of aspirin's group; null if they failed to load. */
  family: Family | null;
};

/**
 * What "Group selected" and "Arrange" make of aspirin's group
 * (backend/scripts/build_explainer_family.py). Aspirin is the first molecule.
 */
export type Family = {
  /** x, y of each molecule on the map and after arranging, in the units of the sample. */
  from: Int16Array;
  to: Int16Array;
  /** The smaller group it is in; 0 is the largest. */
  group: Uint8Array;
  count: number;
};

/**
 * A 3D view of embedding space (backend/scripts/build_explainer_space.py):
 * `index` names cloud points (indices into the sample), `xyz` is where each sits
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

async function loadFamily(base: string, dataset: string): Promise<Family | null> {
  try {
    const [{ count }, buf] = await Promise.all([
      fetch(`${base}explainer/${dataset}-family.json`).then((r) => (r.ok ? (r.json() as Promise<{ count: number }>) : Promise.reject())),
      fetch(`${base}explainer/${dataset}-family.bin`).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject())),
    ]);
    return {
      from: new Int16Array(buf, 0, count * 2),
      to: new Int16Array(buf, count * 4, count * 2),
      group: new Uint8Array(buf, count * 8, count),
      count,
    };
  } catch {
    return null;
  }
}

export async function loadSample(base: string, dataset: string): Promise<Sample> {
  const [meta, buf, molecule, space, family] = await Promise.all([
    fetch(`${base}explainer/${dataset}-sample.json`).then((r) => r.json() as Promise<{ points: number; scale: number }>),
    fetch(`${base}explainer/${dataset}-sample.bin`).then((r) => r.arrayBuffer()),
    fetch(`${base}explainer/molecule.json`)
      .then((r) => (r.ok ? (r.json() as Promise<Molecule>) : null))
      .catch(() => null),
    loadSpace(base, dataset),
    loadFamily(base, dataset),
  ]);
  const count = meta.points;
  return {
    places: new Int16Array(buf, 0, count * 2),
    group: new Uint8Array(buf, count * 4, count),
    count,
    scale: meta.scale,
    molecule,
    space,
    family,
  };
}

/** Draw molecules on a 2D canvas, framed by the whole map; ``colors`` has one for each group. */
export function draw(canvas: HTMLCanvasElement, places: Int16Array, scale: number, group: Uint8Array, colors: string[], size: number): void {
  const ctx = canvas.getContext('2d');
  const { width: w, height: h } = canvas.getBoundingClientRect();
  if (!ctx || w === 0 || h === 0) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const side = Math.min(w, h) - size * 4;
  for (let i = 0; i < group.length; i += 1) {
    ctx.fillStyle = colors[group[i] % colors.length];
    const x = w / 2 + (places[i * 2] / scale - 0.5) * side;
    const y = h / 2 - (places[i * 2 + 1] / scale - 0.5) * side; // y up
    ctx.fillRect(x - size / 2, y - size / 2, size, size);
  }
}
