/**
 * Automatic point size and opacity for Deepscatter, from what is on screen.
 *
 * Deepscatter's own opacity assumes the points are spread evenly over the
 * whole data extent. UMAP maps are dense clusters with empty space between
 * them, so clusters saturate and the point size has to be tuned by hand.
 * Here we measure the loaded points inside the viewport instead: how many
 * there are, how much of the screen they occupy, and how deep they pile up in
 * the densest places. Point size targets a fixed coverage of the occupied
 * area; opacity is chosen so that the densest cells just saturate.
 */

/**
 * Size multiplier by rank: the most representative molecules are drawn larger.
 * On a map without a ranking (``maxRank`` 0) all have the same size.
 */
export const RANK_SIZE_RANGE: [number, number] = [2.4, 0.8];

export function rankSizeEncoding(maxRank: number) {
  return {
    field: 'rank',
    domain: [1, Math.max(2, maxRank)],
    range: maxRank ? RANK_SIZE_RANGE : [1, 1],
    transform: 'log'
  };
}

/** ``maxRank`` as ``rankMultiplier`` wants it; 0 without a ranking. */
export function logMaxRank(maxRank: number): number {
  return maxRank ? Math.log(Math.max(2, maxRank)) : 0;
}

export function rankMultiplier(rank: number, logMax: number): number {
  if (!logMax) return 1;
  const t = Math.log(Math.max(1, rank)) / logMax;
  return RANK_SIZE_RANGE[0] + (RANK_SIZE_RANGE[1] - RANK_SIZE_RANGE[0]) * Math.min(1, t);
}

/** Share of the occupied screen area covered by point discs (before overlap). */
const TARGET_COVERAGE = 0.55;
/** Base point diameter limits in CSS pixels (before the rank multiplier). */
const MIN_DIAMETER = 1.2;
const MAX_DIAMETER = 9;
/** Per-point opacity limits; isolated points must stay visible. */
const MIN_OPACITY = 0.22;
const MAX_OPACITY = 1;
/** Grid cell size in CSS pixels for the occupancy and depth estimate. */
const CELL = 8;
/** Upper bound on points inspected per measurement (larger views are sampled). */
const MAX_INSPECTED = 400_000;
/** Deepscatter's zoom_balance: how much points grow with zoom. */
export const ZOOM_BALANCE = 0.2;

/* Deepscatter internals used here (not part of its typed API). */
type Column = { toArray(): ArrayLike<number | bigint> } | null;
type Tile = {
  download_state?: string;
  min_ix?: number;
  extent?: { x: [number, number]; y: [number, number] };
  record_batch: { numRows: number; getChild(name: string): Column };
};
type Renderer = {
  canvas?: HTMLCanvasElement;
  max_ix: number;
  width: number;
  height: number;
  discard_share?: number;
  zoom: {
    transform: { k: number };
    scales(): { x_: (v: number) => number; y_: (v: number) => number };
    current_corners(): { x: [number, number]; y: [number, number] } | undefined;
  };
  dataset: { highest_known_ix?: number; map<T>(cb: (t: Tile) => T): T[] };
};

export type AutoPrefs = {
  point_size: number;
  alpha: number;
  max_points?: number;
  /** Loaded molecules currently inside the viewport (estimate when sampled). */
  in_view: number;
  /** Tiles the view needs are still on their way, so ``in_view`` is too low. */
  loading: boolean;
};

/** A sample of the map's points (the root tile), used to estimate what share is in view. */
export type Sample = { x: Float32Array; y: Float32Array };

/** How many molecules to show in the view: about ``points``, or exactly that many if the map has them there. */
export type Budget = { points: number; sample: Sample | null; exact?: boolean };

function numbers(col: Column): ArrayLike<number> | null {
  if (!col) return null;
  const arr = col.toArray();
  if (arr instanceof BigInt64Array || arr instanceof BigUint64Array) {
    return Float64Array.from(arr as ArrayLike<bigint>, (v) => Number(v));
  }
  return arr as ArrayLike<number>;
}

/** The last measurement of each renderer, and what it was made from. */
const lastMeasured = new WeakMap<object, { from: unknown[]; prefs: AutoPrefs | null }>();

/**
 * Measure the viewport and return Deepscatter prefs (point_size, alpha), or
 * null when nothing is loaded yet. `sizeScale` is the user's fine-tune factor.
 */
export function computeAutoPrefs(
  plot: unknown,
  maxRank: number,
  sizeScale: number,
  budget?: Budget
): AutoPrefs | null {
  const r = (plot as { _renderer?: Renderer })?._renderer;
  if (!r?.zoom || !r.dataset) return null;
  // The WebGL canvas may be drawn at a higher resolution than its CSS size
  // (see enableHiDpiCanvas); the viewport and bins are measured in CSS px.
  const scale = r.canvas?.clientWidth ? r.canvas.width / r.canvas.clientWidth : 1;
  const width = r.width / scale;
  const height = r.height / scale;
  const corners = r.zoom.current_corners();
  if (!corners || !width || !height) return null;
  const { x_, y_ } = r.zoom.scales();
  const k = r.zoom.transform.k || 1;
  const dpr = window.devicePixelRatio || 1;

  const xlo = Math.min(corners.x[0], corners.x[1]);
  const xhi = Math.max(corners.x[0], corners.x[1]);
  const ylo = Math.min(corners.y[0], corners.y[1]);
  const yhi = Math.max(corners.y[0], corners.y[1]);

  const touching = r.dataset
    .map((t) => t)
    .filter(({ extent: e }) => !e || !(e.x[0] > xhi || e.x[1] < xlo || e.y[0] > yhi || e.y[1] < ylo));
  // This runs on a timer. As long as nothing has changed, the last answer still holds.
  const complete = touching.filter((t) => t.download_state === 'Complete').length;
  const from = [
    ...[xlo, xhi, ylo, yhi, width, height, scale, k, dpr, r.max_ix, r.discard_share, r.dataset.highest_known_ix],
    ...[maxRank, sizeScale, budget?.points, budget?.exact, budget?.sample, touching.length, complete]
  ];
  const last = lastMeasured.get(r);
  if (last?.from.every((v, i) => Object.is(v, from[i]))) return last.prefs;
  const answer = (prefs: AutoPrefs | null) => {
    lastMeasured.set(r, { from, prefs });
    return prefs;
  };
  // Deepscatter's max_ix is max_points · k² / sizeAdjust².
  const sizeAdjust = Math.exp(Math.log(k) * ZOOM_BALANCE);
  const perPoint = (k * k) / (sizeAdjust * sizeAdjust);
  const cut = budget?.exact ? lastRowFor(budget.points, touching, { x: [xlo, xhi], y: [ylo, yhi] }, r.max_ix) : null;
  const maxIx = cut ?? r.max_ix;
  const needed = touching.filter((t) => (t.min_ix ?? 0) <= maxIx);
  const tiles = needed.filter((t) => t.download_state === 'Complete');
  let candidates = 0;
  for (const t of tiles) candidates += t.record_batch.numRows;
  if (candidates === 0) return answer(null);
  const stride = budget?.exact ? 1 : Math.max(1, Math.ceil(candidates / MAX_INSPECTED));

  const cols = Math.ceil(width / CELL);
  const rows = Math.ceil(height / CELL);
  const cellWeight = new Float32Array(cols * rows); // Σ multiplier² per cell
  const logMax = logMaxRank(maxRank);
  let sumM2 = 0;
  let inView = 0;

  for (const t of tiles) {
    const b = t.record_batch;
    const xs = numbers(b.getChild('x'));
    const ys = numbers(b.getChild('y'));
    const ix = numbers(b.getChild('ix'));
    if (!xs || !ys || !ix) continue;
    const rank = numbers(b.getChild('rank'));
    for (let i = 0; i < b.numRows; i += stride) {
      if (ix[i] > maxIx) continue;
      const px = x_(xs[i]);
      const py = y_(ys[i]);
      if (px < 0 || py < 0 || px >= width || py >= height) continue;
      const m = rankMultiplier(rank ? rank[i] : ix[i] + 1, logMax);
      const m2 = m * m * stride;
      cellWeight[Math.floor(py / CELL) * cols + Math.floor(px / CELL)] += m2;
      sumM2 += m2;
      inView += stride;
    }
  }
  if (sumM2 === 0) return answer(null);

  let occupied = 0;
  const weights: number[] = [];
  for (let c = 0; c < cellWeight.length; c++) {
    if (cellWeight[c] > 0) {
      occupied++;
      weights.push(cellWeight[c]);
    }
  }
  const occupiedArea = occupied * CELL * CELL;

  // Σ π/4 · (d·mᵢ)² = coverage · occupied area  →  base diameter d (CSS px).
  let d = Math.sqrt((4 * TARGET_COVERAGE * occupiedArea) / (Math.PI * sumM2));
  d = Math.min(MAX_DIAMETER, Math.max(MIN_DIAMETER, d)) * sizeScale;

  // Overlap depth per cell; let the 90th-percentile cell just saturate.
  weights.sort((a, b) => a - b);
  const w90 = weights[Math.min(weights.length - 1, Math.floor(weights.length * 0.9))];
  const depth90 = (w90 * Math.PI * d * d) / 4 / (CELL * CELL);
  const opacity = Math.min(MAX_OPACITY, Math.max(MIN_OPACITY, 2 / Math.max(1e-6, depth90)));

  // gl_PointSize is in canvas pixels.
  const pointSize = (d * scale) / sizeAdjust;

  let maxPoints: number | undefined;
  if (cut !== null) maxPoints = cut / perPoint;
  else if (budget) maxPoints = maxPointsFor(budget.points, budget.sample, xlo, xhi, ylo, yhi, k);
  // Use the max_ix this update sets, not the current one, when inverting alpha.
  const nextMaxIx = maxPoints != null ? maxPoints * perPoint : r.max_ix;

  return answer({
    point_size: pointSize,
    alpha: alphaPrefFor(r, opacity, pointSize, k, dpr, nextMaxIx),
    max_points: maxPoints,
    in_view: inView,
    loading: tiles.length < needed.length
  });
}

/**
 * The row of the load order up to which exactly ``points`` molecules lie in the view. While the
 * loaded tiles cannot tell yet, a later row that makes Deepscatter load more of them. When the
 * map has fewer molecules in the view, a row after all of these.
 */
function lastRowFor(
  points: number,
  /** All known tiles that touch the view. */
  tiles: Tile[],
  view: { x: [number, number]; y: [number, number] },
  /** Last row drawn at present. */
  now: number
): number {
  // Tiles still to load hold no rows before their first one, so up to there all molecules are known.
  const missing = tiles.filter((t) => t.download_state !== 'Complete').map((t) => t.min_ix ?? 0);
  const known = missing.reduce((a, b) => Math.min(a, b), Infinity);
  const loaded = tiles
    .filter((t) => t.download_state === 'Complete' && (t.min_ix ?? 0) < known)
    .sort((a, b) => (a.min_ix ?? 0) - (b.min_ix ?? 0));
  let rows: number[] = [];
  /** Later rows are not needed: enough molecules come before. */
  let end = known;
  const trim = () => {
    rows = Array.from(Float64Array.from(rows).sort().subarray(0, points));
    end = rows[points - 1];
  };
  for (const t of loaded) {
    if ((t.min_ix ?? 0) >= end) break;
    const b = t.record_batch;
    const xs = numbers(b.getChild('x'));
    const ys = numbers(b.getChild('y'));
    const ix = numbers(b.getChild('ix'));
    if (!xs || !ys || !ix) continue;
    for (let i = 0; i < b.numRows; i++) {
      if (ix[i] >= end || xs[i] < view.x[0] || xs[i] > view.x[1] || ys[i] < view.y[0] || ys[i] > view.y[1]) continue;
      rows.push(ix[i]);
    }
    // Not after every tile, as sorting takes longer than reading a few more rows.
    if (rows.length > (end === known ? 1 : 2) * points) trim();
  }
  if (rows.length >= points) {
    trim();
    // A little more than the row itself, against rounding on the way to the graphics card.
    return end + 0.25;
  }
  if (known === Infinity) return Math.max(now, rows.reduce((a, b) => Math.max(a, b), 0) + 1);
  // Some are on their way already.
  if (known <= now) return now;
  return Math.max(known + 1, rows.length < 20 ? 4 * known : (1.1 * known * points) / rows.length);
}

/**
 * Deepscatter derives per-point opacity from its `alpha` pref (Renderer.optimal_alpha);
 * invert that formula so the shader ends up with the opacity we want.
 */
function alphaPrefFor(
  r: Renderer,
  opacity: number,
  pointSize: number,
  k: number,
  dpr: number,
  maxIx: number
) {
  const pixelArea = (r.width * r.height) / dpr;
  const totalIntended = Math.min(maxIx, r.dataset.highest_known_ix || 1e10);
  const totalPoints = totalIntended * (1 - (r.discard_share ?? 0));
  const sizeAdjust = Math.exp(Math.log(k) * ZOOM_BALANCE);
  const areaOfPoint = Math.PI * ((sizeAdjust * pointSize) / dpr / 2) ** 2;
  return (opacity * 100 * totalPoints * (1 / (k * k)) * areaOfPoint) / pixelArea;
}

/**
 * Deepscatter loads max_points · k² / zoom_adjust² points in load order,
 * assuming the data fills its extent evenly, so 1/k² of it is in view. On a
 * clustered map that is badly off (framing the clusters of PubChem at k≈12
 * would load millions of points). Measure the share in view from a sample and
 * pick max_points so that about `points` molecules land on screen.
 */
function maxPointsFor(
  points: number,
  sample: Sample | null,
  xlo: number,
  xhi: number,
  ylo: number,
  yhi: number,
  k: number
): number | undefined {
  if (!sample || sample.x.length === 0) return undefined;
  let inView = 0;
  for (let i = 0; i < sample.x.length; i++) {
    const x = sample.x[i];
    const y = sample.y[i];
    if (x >= xlo && x <= xhi && y >= ylo && y <= yhi) inView++;
  }
  // Floor the share so a view with no sampled points does not ask for everything.
  const share = Math.max(inView / sample.x.length, 1 / sample.x.length, 0.002);
  const sizeAdjust = Math.exp(Math.log(k) * ZOOM_BALANCE);
  return (points / share) * (sizeAdjust * sizeAdjust) / (k * k);
}

/** Base point diameter on screen (CSS pixels) for a Deepscatter ``point_size``; undoes the sizing above. */
export function pointDiameter(plot: unknown, pointSize: number | undefined): number {
  const r = (plot as { _renderer?: Renderer } | null)?._renderer;
  if (!r?.zoom || !pointSize) return MIN_DIAMETER;
  const scale = r.canvas?.clientWidth ? r.canvas.width / r.canvas.clientWidth : 1;
  return (pointSize * Math.exp(Math.log(r.zoom.transform.k || 1) * ZOOM_BALANCE)) / scale;
}

/** Starting max_points for a view framed on `view` within the full extent `full`. */
export function initialMaxPoints(
  points: number,
  full: { x: [number, number]; y: [number, number] },
  view: { x: [number, number]; y: [number, number] }
): number {
  const k = Math.max(
    1,
    Math.min((full.x[1] - full.x[0]) / (view.x[1] - view.x[0]), (full.y[1] - full.y[0]) / (view.y[1] - view.y[0]))
  );
  const sizeAdjust = Math.exp(Math.log(k) * ZOOM_BALANCE);
  return (points * sizeAdjust * sizeAdjust) / (k * k);
}

/** Highest canvas resolution used for the map; 3× phone screens are capped to save GPU memory. */
const MAX_RENDER_SCALE = 2;

/**
 * Deepscatter 2.x sizes its WebGL canvas in CSS pixels, so on high-density
 * screens (phones, retina laptops) the map is upscaled and looks blurry.
 * Enlarge the canvas backing store to device pixels before the renderer is
 * created (it reads the canvas size once), keeping its CSS size unchanged.
 * Returns the scale; pass it to `adaptRendererToScale` once the renderer exists.
 * Called again when the map is resized (see deepscatterResize.ts).
 */
export function enableHiDpiCanvas(container: HTMLElement, width: number, height: number): number {
  const scale = Math.min(MAX_RENDER_SCALE, Math.max(1, window.devicePixelRatio || 1));
  const canvas = container.querySelector<HTMLCanvasElement>('#container-for-webgl-canvas canvas');
  if (!canvas) return 1;
  canvas.setAttribute('width', String(Math.round(width * scale)));
  canvas.setAttribute('height', String(Math.round(height * scale)));
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  return scale;
}

/**
 * Adapt a renderer drawing to an enlarged canvas (enableHiDpiCanvas):
 * Deepscatter positions points in CSS pixels and converts them to clip space
 * with the canvas size, so scale its zoom matrix to canvas pixels; mouse
 * picking passes CSS-pixel offsets, so scale those too. Calling it again
 * replaces the scale.
 */
export function adaptRendererToScale(plot: unknown, scale: number) {
  type R = { props: { zoom_matrix: number[] }; color_pick(x: number, y: number): unknown; __hiDpiScale?: number };
  const r = (plot as { _renderer?: R })?._renderer;
  if (!r) return;
  const adapted = r.__hiDpiScale !== undefined;
  if (!adapted && scale === 1) return;
  r.__hiDpiScale = scale;
  if (adapted) return;
  const current = () => r.__hiDpiScale ?? 1;
  const proto = Object.getPrototypeOf(r);
  const desc = Object.getOwnPropertyDescriptor(proto, 'props');
  if (desc?.get) {
    const getProps = desc.get;
    Object.defineProperty(r, 'props', {
      configurable: true,
      get() {
        const props = getProps.call(r);
        const m = props.zoom_matrix; // row-major [k, 0, tx, 0, k, ty, 0, 0, 1]
        for (let i = 0; i < 6; i++) m[i] *= current();
        return props;
      }
    });
  }
  const pick = r.color_pick.bind(r);
  r.color_pick = (x: number, y: number) => (y === 0 ? null : pick(Math.round(x * current()), Math.round(y * current())));
}
