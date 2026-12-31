import { tableFromIPC } from 'apache-arrow';
import { useEffect, useRef, useState } from 'react';
import { decodeCompactTile, fetchGunzip } from './compactTiles';
import { deepscatterTilesUrl } from './config';
import { fetchFile } from './fetchFile';
import { MAP_COLORS, RANK_SCALE, useTheme, type Theme } from './theme';

type PreviewPoints = { x: Float32Array; y: Float32Array; rank: Float32Array };

const cache = new Map<string, Promise<PreviewPoints | null>>();

/** The root tile (~1,000 top-ranked points) of a dataset's tile tree. */
export function loadRootTile(slug: string, order: string): Promise<PreviewPoints | null> {
  const key = `${slug}/${order}`;
  let p = cache.get(key);
  if (!p) {
    p = (async () => {
      const base = deepscatterTilesUrl(slug, order);
      const manifest = await fetchFile(`${base}/manifest.json`).then((r) => (r.ok ? r.json() : null));
      let bytes: Uint8Array;
      if (manifest?.tile_format === 'ctile-v1') {
        bytes = decodeCompactTile(await fetchGunzip(`${base}/0/0/0${manifest.tile_suffix ?? '.ctile.gz'}`));
      } else {
        const res = await fetch(`${base}/0/0/0.feather`);
        if (!res.ok) return null;
        bytes = new Uint8Array(await res.arrayBuffer());
      }
      const table = tableFromIPC(bytes);
      const col = (name: string) => Float32Array.from(table.getChild(name)?.toArray() ?? [], Number);
      return {
        x: col('x'),
        y: col('y'),
        rank: col('rank')
      };
    })().catch(() => null);
    cache.set(key, p);
  }
  return p;
}

function hexToRgb(hex: string): number[] {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Colour at t in [0, 1] along the theme's rank scale (rank 1 at t = 0). */
function rankColor(theme: Theme, t: number): string {
  const stops = RANK_SCALE[theme].stops.map(hexToRgb);
  const s = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  const f = s - i;
  const c = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function quantile(sorted: Float32Array, q: number): number {
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))))];
}

/**
 * Bounding box of the bulk of the map, from the root tile: the q..1-q
 * quantiles plus padding (3% by default: the top-ranked points include
 * many outliers). Used to frame the first view so a few far outliers
 * do not shrink the clusters to a dot.
 */
export function coreBounds(
  pts: PreviewPoints,
  q = 0.03,
  pad = 0.15
): { x: [number, number]; y: [number, number] } | null {
  if (pts.x.length < 20) return null;
  const xs = Float32Array.from(pts.x).sort();
  const ys = Float32Array.from(pts.y).sort();
  const x0 = quantile(xs, q);
  const x1 = quantile(xs, 1 - q);
  const y0 = quantile(ys, q);
  const y1 = quantile(ys, 1 - q);
  const px = (x1 - x0) * pad;
  const py = (y1 - y0) * pad;
  if (!(x1 > x0 && y1 > y0)) return null;
  return { x: [x0 - px, x1 + px], y: [y0 - py, y1 + py] };
}

function draw(canvas: HTMLCanvasElement, pts: PreviewPoints, theme: Theme) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.scale(dpr, dpr);
  ctx.fillStyle = MAP_COLORS[theme].background;
  ctx.fillRect(0, 0, w, h);

  // Frame the central 90% of points: outliers would otherwise shrink the map to a dot.
  const xs = Float32Array.from(pts.x).sort();
  const ys = Float32Array.from(pts.y).sort();
  const x0 = quantile(xs, 0.05);
  const x1 = quantile(xs, 0.95);
  const y0 = quantile(ys, 0.05);
  const y1 = quantile(ys, 0.95);
  const pad = 6;
  const scale = Math.min((w - 2 * pad) / Math.max(x1 - x0, 1e-9), (h - 2 * pad) / Math.max(y1 - y0, 1e-9));
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;

  // The root tile holds only the top ~1,000 ranks, so colour by rank order
  // within the preview. Draw high ranks first so the top-ranked end up on top.
  const order = Array.from(pts.rank.keys()).sort((a, b) => pts.rank[b] - pts.rank[a]);
  const n = Math.max(1, order.length - 1);
  for (let k = 0; k < order.length; k++) {
    const i = order[k];
    const t = 1 - k / n;
    ctx.fillStyle = rankColor(theme, t);
    const px = w / 2 + (pts.x[i] - cx) * scale;
    const py = h / 2 - (pts.y[i] - cy) * scale;
    ctx.fillRect(px - 0.9, py - 0.9, 1.8, 1.8);
  }
}

/** Small static map of a dataset, drawn from its root tile. */
export function DatasetPreview({ slug, order }: { slug: string; order: string }) {
  const theme = useTheme();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [pts, setPts] = useState<PreviewPoints | null>(null);

  useEffect(() => {
    let live = true;
    void loadRootTile(slug, order).then((p) => live && setPts(p));
    return () => {
      live = false;
    };
  }, [slug, order]);

  useEffect(() => {
    if (pts && canvasRef.current) draw(canvasRef.current, pts, theme);
  }, [pts, theme]);

  return <canvas ref={canvasRef} className="dataset-preview" aria-hidden />;
}
