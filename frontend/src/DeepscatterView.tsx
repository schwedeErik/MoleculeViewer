import Scatterplot from 'deepscatter';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { apiBase, deepscatterTilesUrl, isStatic, loadDatasetsCatalog } from './config';
import {
  DEFAULT_LOD_LEVEL,
  LOD_STEP_COUNT,
  clampLodLevel,
  lodLevelFromBudget,
  maxPointsForLodLevel
} from './deepscatterLod';
import { installDeepscatterBigIntFix } from './deepscatterBigIntFix';
import { isViewMoving, resizePlot } from './deepscatterResize';
import { drawLessWhile } from './drawLess';
import { fetchFile } from './fetchFile';
import { SmilesStructure } from './SmilesStructure';
import { compactTileProxy, groupNames } from './compactTiles';
import { loadSmilesStore, type SmilesStore } from './smilesStore';
import { useAppStore } from './store';
import { MAP_COLORS, PLAIN_COLOR, RANK_SCALE, rankGradient, useTheme, type Theme } from './theme';
import { BackIcon, CloseIcon, Slider, ThemeToggle, Wordmark } from './ui';
import {
  computeAutoPrefs,
  enableHiDpiCanvas,
  adaptRendererToScale,
  initialMaxPoints, pointDiameter, rankSizeEncoding, ZOOM_BALANCE, type Sample } from './autoDensity';
import { coreBounds, loadRootTile } from './DatasetPreview';
import type { DatasetInfo } from './types';
import { Dock } from './untangle/Dock';
import { GroupsPanel, summaryOf } from './untangle/GroupsPanel';
import { loadOverview, overviewColors, type Overview } from './untangle/overview';
import { LIMITS, mostOn, useUntangle } from './untangle/useUntangle';
import { loadNeighbourStore } from './untangle/neighbourStore';
import { readMapView } from './untangle/overlay';
import { loadVectorStore, type Bounds } from './untangle/vectorStore';

export type DeepscatterViewProps = {
  onBack: () => void;
  /** Switch to legacy deck.gl MVT viewer (full stack only; kept for comparison). */
  onOpenLegacyMvt?: () => void;
};

type MoleculeDetail = {
  id: number;
  rank: number;
  lng: number;
  lat: number;
  smiles: string | null;
  name: string | null;
};

type TileOrder = 'ranked' | 'shuffled';
/** What the colours of the map mean: the groups of the whole map (where it has them) or the rank. */
type ColorBy = 'groups' | 'rank';

/** Point under the cursor; x / y are pixels relative to the map area. */
type HoverInfo = {
  /** Molecule id; null until fetched from the SMILES store (compact tiles). */
  id: number | null;
  /** Deepscatter row index: identifies the point even before its id is known. */
  key: number;
  rank: number;
  x: number;
  y: number;
  smiles: string | null;
  /** SMILES not in the tile; being fetched from the dataset's SMILES store. */
  smilesPending?: boolean;
};

/** Point under the cursor as read from the tile (compact tiles carry no id / SMILES). */
type HoverPoint = { key: number; id: number | null; rank: number; x: number; y: number; smiles: string | null };

/** The pointer must rest on a point this long before the tooltip is shown. */
const HOVER_DELAY_MS = 120;
/** Mouse movement below this (px) counts as a click, not a pan. */
const CLICK_MOVE_PX = 6;
/** The map area must keep its size this long before the map is resized to it. */
const RESIZE_DELAY_MS = 120;
/** The pointer must stay on a group's drawing this long before the map shows only that group. */
const FOCUS_DELAY_MS = 120;
const TOOLTIP_IMG_W = 220;
const TOOLTIP_IMG_H = 165;
const TOOLTIP_W = TOOLTIP_IMG_W + 18;
const TOOLTIP_H = TOOLTIP_IMG_H + 44;
const TOOLTIP_TEXT_H = 48;
const TOOLTIP_OFFSET = 16;
const DETAIL_IMG_W = 280;
const DETAIL_IMG_H = 210;

/** Deepscatter's zoom-scaled index cutoff (not the same as the slider budget). */
/** 71663 → "72k", 2000000 → "2M", 905 → "905". */
function formatCount(n: number): string {
  if (n < 1000) return String(Math.round(n));
  if (n < 995_000) return `${+(n / 1000).toPrecision(2)}k`;
  return `${+(n / 1_000_000).toPrecision(2)}M`;
}

/** Round to two significant digits so the in-view count does not flicker. */
function compactCount(n: number): number {
  if (n < 100) return Math.round(n);
  const p = 10 ** (Math.floor(Math.log10(n)) - 1);
  return Math.round(n / p) * p;
}

function readLiveMaxIx(plot: InstanceType<typeof Scatterplot> | null): number | null {
  const v = plot?._renderer?.max_ix;
  return typeof v === 'number' && Number.isFinite(v) ? Math.round(v) : null;
}

/**
 * Colours of the map: by group, the ``chosen`` ones standing out, or by rank when there is
 * no overview. A map without a ranking (``maxRank`` 0) then has one colour.
 */
function colorEncoding(theme: Theme, maxRank: number, overview: Overview | null, chosen: number[] = []) {
  if (overview) return { field: 'group', domain: groupNames(overview), range: overviewColors(overview, theme, chosen) };
  const range = maxRank ? RANK_SCALE[theme].range : [PLAIN_COLOR[theme], PLAIN_COLOR[theme]];
  return { field: 'rank', domain: [1, Math.max(2, maxRank)], range, transform: 'log' };
}

/**
 * Deepscatter paints its background once, at startup, onto a 2D canvas under
 * the WebGL layer; repaint it when the theme changes.
 */
function paintMapBackground(container: HTMLElement | null, theme: Theme) {
  const canvas = container?.querySelector<HTMLCanvasElement>(
    '#container-for-canvas-2d-background canvas'
  );
  const ctx = canvas?.getContext('2d');
  if (!canvas || !ctx) return;
  ctx.fillStyle = MAP_COLORS[theme].background;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

/** Shown instead of regl's message when the browser gives no (or no longer a) WebGL context. */
const NO_GRAPHICS = 'no graphics';
/** The map restarts by itself this often within this time; after that something is wrong for good. */
const MAX_RESTARTS = 2;
const RESTARTS_WITHIN_MS = 120_000;
/** From when on the page says that the graphics are missing, and until when it keeps trying. Chrome holds them back for two minutes after repeated crashes. */
const GRAPHICS_SLOW_MS = 8_000;
const GRAPHICS_WAIT_MS = 150_000;

/** Wait until the browser gives WebGL contexts (again), as after a crash of its graphics process. */
async function graphicsBack(onSlow: () => void, cancelled: () => boolean): Promise<boolean> {
  const start = performance.now();
  let slow = false;
  while (!cancelled() && performance.now() - start < GRAPHICS_WAIT_MS) {
    await new Promise((resolve) => setTimeout(resolve, slow ? 3_000 : 500));
    const gl = document.createElement('canvas').getContext('webgl');
    const given = gl !== null && !gl.isContextLost();
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    if (given) return true;
    if (!slow && performance.now() - start > GRAPHICS_SLOW_MS) {
      slow = true;
      onSlow();
    }
  }
  return false;
}

/** Deepscatter leaves this much room around a box it is told to show. */
const ZOOM_MARGIN = 1.111;
const withoutMargin = ([a, b]: [number, number]): [number, number] => {
  const half = (b - a) / 2 / ZOOM_MARGIN;
  return [(a + b) / 2 - half, (a + b) / 2 + half];
};

/**
 * Close a map and give its WebGL context back. Deepscatter's own destroy keeps
 * the context, about 140 MB each, until the page is reloaded; after a few
 * switches between maps that can crash the browser's graphics process.
 */
function closePlot(plot: InstanceType<typeof Scatterplot> | null) {
  const gl = (plot as unknown as { _renderer?: { regl?: { _gl?: WebGLRenderingContext } } } | null)?._renderer?.regl?._gl;
  try {
    plot?.destroy?.();
  } catch {
    /* ignore */
  }
  gl?.getExtension('WEBGL_lose_context')?.loseContext();
}

function structureSvgUrl(slug: string, moleculeId: number, width: number, height: number): string | null {
  if (isStatic || !apiBase) return null;
  return (
    `${apiBase}/molecules/${moleculeId}/structure.svg` +
    `?dataset=${encodeURIComponent(slug)}` +
    `&width=${width}&height=${height}`
  );
}

/** Hover tooltip: RDKit SVG from backend, or client-side SmilesDrawer when tiles include SMILES. */
function MoleculeTooltip({
  hover,
  ranked,
  structureUrl,
  areaWidth,
  areaHeight
}: {
  hover: HoverInfo;
  ranked: boolean;
  structureUrl: string | null;
  areaWidth: number;
  areaHeight: number;
}) {
  const [state, setState] = useState<'loading' | 'ready' | 'error'>('loading');
  const smiles = hover.smiles?.trim() || null;
  const showStructure = Boolean(structureUrl || smiles || hover.smilesPending);
  const boxH = showStructure ? TOOLTIP_H : TOOLTIP_TEXT_H;
  const boxW = showStructure ? TOOLTIP_W : 160;

  let left = hover.x + TOOLTIP_OFFSET;
  if (left + boxW > areaWidth) left = hover.x - TOOLTIP_OFFSET - boxW;
  let top = hover.y + TOOLTIP_OFFSET;
  if (top + boxH > areaHeight) top = hover.y - TOOLTIP_OFFSET - boxH;

  return (
    <div
      className="float-panel tooltip-card"
      style={{ left: Math.max(4, left), top: Math.max(4, top), width: boxW }}
    >
      {showStructure && (
        <div className="tooltip-structure" style={{ width: TOOLTIP_IMG_W, height: TOOLTIP_IMG_H }}>
          {structureUrl ? (
            state === 'error' ? (
              <span>No structure available</span>
            ) : (
              <img
                src={structureUrl}
                width={TOOLTIP_IMG_W}
                height={TOOLTIP_IMG_H}
                alt={`Structure of molecule ${hover.id ?? ''}`}
                style={{ display: 'block', opacity: state === 'ready' ? 1 : 0, background: '#fff' }}
                onLoad={() => setState('ready')}
                onError={() => setState('error')}
              />
            )
          ) : smiles ? (
            <SmilesStructure
              smiles={smiles}
              width={TOOLTIP_IMG_W}
              height={TOOLTIP_IMG_H}
              alt={`Structure of molecule ${hover.id ?? ''}`}
            />
          ) : hover.smilesPending ? (
            <span>Loading structure…</span>
          ) : (
            <span>No structure available</span>
          )}
        </div>
      )}
      <div className="tooltip-meta">
        {ranked && <span>Rank {hover.rank.toLocaleString()}</span>}
        {hover.id != null && <span className="mono">id {hover.id}</span>}
      </div>
    </div>
  );
}

export function DeepscatterView({ onBack, onOpenLegacyMvt }: DeepscatterViewProps) {
  const datasetSlug = useAppStore((s) => s.datasetSlug);
  const setDatasetSlug = useAppStore((s) => s.setDatasetSlug);

  const theme = useTheme();
  const themeRef = useRef(theme);
  themeRef.current = theme;
  const maxRankRef = useRef(1);
  const [liveIx, setLiveIx] = useState<number | null>(null);
  const [inView, setInView] = useState<number | null>(null);
  const [tilesLoading, setTilesLoading] = useState(true);
  const [copied, setCopied] = useState(false);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapAreaRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<InstanceType<typeof Scatterplot> | null>(null);
  const readyRef = useRef(false);

  const [hover, setHover] = useState<HoverInfo | null>(null);
  const pointerRef = useRef({ x: 0, y: 0, buttons: 0 });
  const hoverIdRef = useRef<number | null>(null);
  const hoverTimerRef = useRef<number | null>(null);
  /** Present for slim tiles, whose SMILES are fetched on hover / click. */
  const smilesStoreRef = useRef<SmilesStore | null>(null);
  const highlitRef = useRef<HoverPoint | null>(
    null
  );
  /**
   * Snapshot taken on pointerdown. Deepscatter's d3-zoom registers a capturing
   * window ``mouseup`` that calls stopPropagation, so React ``onMouseUp`` on the
   * map never runs — we finish the click from a window ``pointerup`` listener.
   */
  const pendingClickRef = useRef<{
    x: number;
    y: number;
    point: HoverPoint | null;
  } | null>(null);
  const datasetSlugRef = useRef(datasetSlug);
  datasetSlugRef.current = datasetSlug;

  const clearHover = useCallback(() => {
    if (hoverTimerRef.current !== null) {
      window.clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
    hoverIdRef.current = null;
    setHover(null);
  }, []);

  const selectMolecule = useCallback(
    async (datum: {
      id: number | null;
      rank: number;
      x: number;
      y: number;
      smiles?: string | null;
    }) => {
      const slug = datasetSlugRef.current;
      let id = datum.id != null && Number.isFinite(datum.id) && datum.id >= 0 ? datum.id : null;
      let smiles = datum.smiles?.trim() || null;
      if (slug && id != null && !isStatic && apiBase) {
        try {
          const res = await fetch(
            `${apiBase}/molecules/${id}?dataset=${encodeURIComponent(slug)}`
          );
          if (res.ok) {
            setSelected(await res.json());
            return;
          }
        } catch {
          /* tile fields fallback */
        }
      }
      const store = smilesStoreRef.current;
      if (store && (id == null || !smiles)) {
        const found = await store.lookup(datum);
        id ??= found?.id ?? null;
        smiles ||= found?.smiles ?? null;
      }
      setSelected({
        id: id ?? -1,
        rank: datum.rank,
        lng: datum.x,
        lat: datum.y,
        smiles,
        name: null
      });
    },
    []
  );
  /** Tells the groups about a click on the map. */
  const clickGroupRef = useRef<(x: number, y: number, point: HoverPoint | null) => void>(() => {});
  const selectMoleculeRef = useRef(selectMolecule);
  selectMoleculeRef.current = selectMolecule;

  useEffect(() => {
    const onPointerUp = (e: PointerEvent) => {
      if (e.button !== 0) return;
      const pending = pendingClickRef.current;
      pendingClickRef.current = null;
      if (!pending) return;
      const dx = e.clientX - pending.x;
      const dy = e.clientY - pending.y;
      if (dx * dx + dy * dy > CLICK_MOVE_PX * CLICK_MOVE_PX) return;
      const area = mapAreaRef.current?.getBoundingClientRect();
      if (area) clickGroupRef.current(e.clientX - area.left, e.clientY - area.top, pending.point);
      if (pending.point) void selectMoleculeRef.current(pending.point);
    };
    window.addEventListener('pointerup', onPointerUp, true);
    return () => window.removeEventListener('pointerup', onPointerUp, true);
  }, []);

  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [lodLevel, setLodLevel] = useState(DEFAULT_LOD_LEVEL);
  const [order, setOrder] = useState<TileOrder>('ranked');
  const activeDataset = datasets.find((d) => d.slug === datasetSlug);
  const ordersAvailable = activeDataset?.deepscatter_orders ?? [];
  const tilesReady = Boolean(datasetSlug && ordersAvailable.includes(order));
  /** Without a ranking the molecules only come in one random order; their rank is just a number. */
  const ranked = ordersAvailable.includes('ranked');
  const [pointSize, setPointSize] = useState(1);
  const pointSizeRef = useRef(pointSize);
  pointSizeRef.current = pointSize;
  const lastAutoRef = useRef<{ point_size: number; alpha: number; max_points?: number } | null>(null);
  const sampleRef = useRef<Sample | null>(null);
  const autoTimerRef = useRef<number | null>(null);
  /** Set once Deepscatter runs: reacts to the point under the cursor. */
  const pointUnderCursorRef = useRef<((point: Record<string, unknown> | undefined) => void) | null>(null);
  /** Whether molecules are being compared, grouped or arranged. */
  const computingRef = useRef(false);
  /** Most dots that are grouped at once: what the user chose, unless this map allows fewer. */
  const [wantedLimit, setWantedLimit] = useState(LIMITS[0]);
  const [mostLimit, setMostLimit] = useState(() => mostOn(null));
  const groupLimit = Math.min(wantedLimit, mostLimit);
  /** The map shows exactly so many, instead of what Detail says. */
  const [exact, setExact] = useState(false);
  const maxPoints = exact ? groupLimit : maxPointsForLodLevel(lodLevel);
  const maxPointsRef = useRef(maxPoints);
  maxPointsRef.current = maxPoints;
  const exactRef = useRef(exact);
  exactRef.current = exact;
  const [colorBy, setColorBy] = useState<ColorBy>('groups');
  const colorByRef = useRef(colorBy);
  colorByRef.current = colorBy;
  /** Groups of the whole map, for the maps that have them. */
  const [overview, setOverview] = useState<Overview | null>(null);
  const shownOverview = colorBy === 'groups' || !ranked ? overview : null;
  /** Group of the whole map whose drawing is under the pointer (or -1), and the ones the user selected. */
  const [focusedGroup, setFocusedGroup] = useState(-1);
  const [selectedGroups, setSelectedGroups] = useState<number[]>([]);
  const untangle = useUntangle({
    plot: plotRef,
    host: mapAreaRef,
    theme,
    maxRank: maxRankRef,
    budget: maxPoints,
    exact,
    limit: groupLimit,
    inView,
    loading: tilesLoading,
    diameter: () => pointDiameter(plotRef.current, lastAutoRef.current?.point_size),
    mapColor: (rank) => shownOverview?.groups[shownOverview.groupOf(rank)].color
  });
  const { phase, result: shownStep, move } = untangle.state;
  computingRef.current = phase === 'working' || shownStep?.details === 'loading' || move === 'running';
  clickGroupRef.current = (x, y, point) => {
    if (untangle.active.current) untangle.clickAt(x, y);
    else if (shownOverview && point) {
      const group = shownOverview.groupOf(point.rank);
      setSelectedGroups((groups) => (groups.includes(group) ? groups : [...groups, group]));
    }
  };
  const { active: untangleActive, setStore: setUntangleStore, onViewChange: onUntangleViewChange } = untangle;
  const lookupSmiles = useCallback(
    async (rank: number) => (await smilesStoreRef.current?.lookup({ rank }))?.smiles?.trim() || null,
    []
  );
  const [status, setStatus] = useState<string>('Loading…');
  const [error, setError] = useState<string | null>(null);
  const [plotReady, setPlotReady] = useState(false);
  /** Goes up to start the map again after the graphics have stopped, at the view it had. */
  const [restart, setRestart] = useState(0);
  const restartsRef = useRef<number[]>([]);
  const resumeRef = useRef<{ map: string; view: Bounds } | null>(null);
  const [selected, setSelected] = useState<MoleculeDetail | null>(null);
  const [bounds, setBounds] = useState<{
    min_x: number;
    max_x: number;
    min_y: number;
    max_y: number;
    max_rank: number;
  } | null>(null);


  const refreshStatus = useCallback(() => {
    setLiveIx(readLiveMaxIx(plotRef.current));
  }, []);

  /** Re-measure the viewport and update point size and opacity when they drift. */
  const applyAutoDensity = useCallback(() => {
    const plot = plotRef.current;
    if (!plot || !readyRef.current) return;
    const measure = () => {
      try {
        const prefs = computeAutoPrefs(plot, maxRankRef.current, pointSizeRef.current, {
          points: maxPointsRef.current,
          sample: sampleRef.current,
          exact: exactRef.current
        });
        if (prefs) {
          setInView(exactRef.current ? prefs.in_view : compactCount(prefs.in_view));
          setTilesLoading(prefs.loading);
        }
        return prefs;
      } catch (e) {
        console.warn('Auto density failed', e);
        return null;
      }
    };
    const next = measure();
    if (!next) return;
    const last = lastAutoRef.current;
    const drift = (a: number, b: number) => Math.abs(a - b) / Math.max(1e-9, b);
    if (
      last &&
      drift(next.point_size, last.point_size) < 0.06 &&
      drift(next.alpha, last.alpha) < 0.1 &&
      (next.max_points == null ||
        last.max_points == null ||
        drift(next.max_points, last.max_points) < (exactRef.current ? 1e-12 : 0.1))
    ) {
      return;
    }
    lastAutoRef.current = next;
    void plot
      .plotAPI({
        point_size: next.point_size,
        alpha: next.alpha,
        ...(next.max_points != null ? { max_points: next.max_points } : {}),
        // No transition: Deepscatter applies max_points at once but would tween
        // alpha, so for a moment the opacity would not match the new budget.
        duration: 0
      })
      .then(() => {
        // The count above was for the dots drawn before this update.
        if (plotRef.current === plot && readyRef.current) measure();
      })
      .catch((e) => console.warn('Deepscatter auto density update failed', e));
  }, []);

  const scheduleAutoDensity = useCallback(() => {
    if (autoTimerRef.current != null) window.clearTimeout(autoTimerRef.current);
    autoTimerRef.current = window.setTimeout(() => {
      autoTimerRef.current = null;
      applyAutoDensity();
    }, 180);
  }, [applyAutoDensity]);

  useEffect(() => {
    const ac = new AbortController();
    (async () => {
      try {
        setDatasets(await loadDatasetsCatalog(ac.signal));
      } catch (e) {
        if ((e as Error).name === 'AbortError') return;
      }
    })();
    return () => ac.abort();
  }, []);

  useEffect(() => {
    if (!activeDataset) return;
    const available = activeDataset.deepscatter_orders ?? [];
    if (available.length === 0) return;
    if (!available.includes(order)) {
      setOrder(available.includes('ranked') ? 'ranked' : (available[0] as TileOrder));
    }
  }, [activeDataset, order]);

  useEffect(() => {
    if (!datasetSlug || !tilesReady) {
      readyRef.current = false;
      setPlotReady(false);
      plotRef.current = null;
      return;
    }

    const el = containerRef.current;
    if (!el) return;

    let cancelled = false;
    let recovering = false;
    let plot: InstanceType<typeof Scatterplot> | null = null;
    const map = `${datasetSlug}/${order}`;
    const resume = resumeRef.current?.map === map ? resumeRef.current.view : null;

    /** The browser gives no (or no longer) graphics: start the map again once it does. */
    const recover = async () => {
      if (recovering) return;
      recovering = true;
      const giveUp = () => {
        setStatus('');
        setError(NO_GRAPHICS);
      };
      const now = Date.now();
      restartsRef.current = restartsRef.current.filter((t) => now - t < RESTARTS_WITHIN_MS);
      if (restartsRef.current.length >= MAX_RESTARTS) return giveUp();
      setStatus("Waiting for the browser's graphics…");
      const back = await graphicsBack(giveUp, () => cancelled);
      if (!back || cancelled) return;
      restartsRef.current.push(Date.now());
      setRestart((n) => n + 1);
    };

    const run = async () => {
      setError(null);
      setPlotReady(false);
      readyRef.current = false;
      smilesStoreRef.current = null;
      setUntangleStore(null);
      sampleRef.current = null;
      setStatus('Loading map tiles…');
      setLiveIx(null);
      setInView(null);
      setTilesLoading(true);
      if (!resume) setExact(false);
      setSelected(null);
      setOverview(null);
      setFocusedGroup(-1);
      setSelectedGroups([]);

      await new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r())));
      if (cancelled) return;

      const rect = el.getBoundingClientRect();
      const width = Math.max(Math.floor(rect.width), 320);
      const height = Math.max(Math.floor(rect.height), 240);

      try {
        const sourceUrl = deepscatterTilesUrl(datasetSlug, order);
        const manifestUrl = `${sourceUrl}/manifest.json`;
        const fetches: Promise<Response>[] = [fetchFile(manifestUrl)];
        if (!isStatic && apiBase) {
          fetches.push(fetch(`${apiBase}/bounds?dataset=${encodeURIComponent(datasetSlug)}`));
        }
        const responses = await Promise.all(fetches);
        if (cancelled) return;

        const manifestRes = responses[0];
        const boundsRes = responses[1];

        let zoomBbox: { x: [number, number]; y: [number, number] } | undefined;
        let maxRank = 1;
        let tileFormat: string | undefined;
        let tileSuffix: string | undefined;
        let groups: Overview | null = null;

        if (manifestRes.ok) {
          const manifest = await manifestRes.json();
          tileFormat = manifest.tile_format;
          tileSuffix = manifest.tile_suffix;
          [smilesStoreRef.current, groups] = await Promise.all([
            loadSmilesStore(manifestUrl, manifest),
            tileFormat === 'ctile-v1' ? loadOverview(manifestUrl, manifest) : null
          ]);
          if (cancelled) return;
          setOverview(groups);
          void Promise.all([loadVectorStore(manifestUrl, manifest), loadNeighbourStore(manifestUrl, manifest)]).then(([store, lists]) => {
            if (cancelled || !store) return;
            setMostLimit(mostOn(lists));
            setUntangleStore(store, lists);
            onUntangleViewChange();
          });
          if (manifest.bounds) {
            zoomBbox = {
              x: [manifest.bounds.min_x, manifest.bounds.max_x],
              y: [manifest.bounds.min_y, manifest.bounds.max_y]
            };
            setBounds({
              min_x: manifest.bounds.min_x,
              max_x: manifest.bounds.max_x,
              min_y: manifest.bounds.min_y,
              max_y: manifest.bounds.max_y,
              max_rank: manifest.max_rank ?? 1
            });
            maxRank = manifest.max_rank ?? 1;
          }
        }

        if (boundsRes?.ok) {
          const b = await boundsRes.json();
          maxRank = b.max_rank ?? maxRank;
          if (!zoomBbox && b.count) {
            zoomBbox = {
              x: [b.min_lng, b.max_lng],
              y: [b.min_lat, b.max_lat]
            };
            setBounds({
              min_x: b.min_lng,
              max_x: b.max_lng,
              min_y: b.min_lat,
              max_y: b.max_lat,
              max_rank: maxRank
            });
          }
        }

        // Start framed on the bulk of the map rather than the full extent,
        // which far outliers can stretch to many times the cluster size.
        const root = await loadRootTile(datasetSlug, order);
        sampleRef.current = root;
        let startMaxPoints = maxPoints;
        if (zoomBbox) {
          const core = root ? coreBounds(root) : null;
          if (core) {
            const fullArea = (zoomBbox.x[1] - zoomBbox.x[0]) * (zoomBbox.y[1] - zoomBbox.y[0]);
            const coreArea = (core.x[1] - core.x[0]) * (core.y[1] - core.y[0]);
            if (coreArea < fullArea * 0.5) {
              startMaxPoints = initialMaxPoints(maxPoints, zoomBbox, core);
              zoomBbox = core;
            }
          }
        }

        if (cancelled) return;

        el.replaceChildren();
        plot = new Scatterplot(el, width, height);
        plotRef.current = plot;
        const renderScale = enableHiDpiCanvas(el, width, height);
        el.querySelector('#container-for-webgl-canvas canvas')?.addEventListener('webglcontextlost', () => {
          if (cancelled) return; // closed on purpose
          const view = readyRef.current && readMapView(plot)?.bounds;
          if (view) resumeRef.current = { map, view: { x: withoutMargin(view.x), y: withoutMargin(view.y) } };
          readyRef.current = false;
          setPlotReady(false);
          setUntangleStore(null);
          void recover();
        });
        if (tileFormat === 'ctile-v1') {
          // Compact gzip tiles: decoded to ordinary Arrow tiles before Deepscatter sees them.
          (plot as unknown as { tileProxy: unknown }).tileProxy = compactTileProxy(sourceUrl, tileSuffix, groups);
        }

        if (!ranked) maxRank = 0;
        await plot.plotAPI({
          source_url: sourceUrl,
          max_points: startMaxPoints,
          alpha: 18,
          zoom_balance: ZOOM_BALANCE,
          point_size: 2,
          background_color: MAP_COLORS[themeRef.current].background,
          duration: 600,
          ...(resume || zoomBbox ? { zoom: { bbox: resume ?? zoomBbox } } : {}),
          encoding: {
            x: { field: 'x', transform: 'literal' },
            y: { field: 'y', transform: 'literal' },
            color: colorEncoding(themeRef.current, maxRank, colorByRef.current === 'groups' || !ranked ? groups : null),
            size: rankSizeEncoding(maxRank)
          }
        });
        if (cancelled) {
          closePlot(plot); // its renderer may not have existed yet when the map was left
          return;
        }
        maxRankRef.current = maxRank;
        lastAutoRef.current = null;

        installDeepscatterBigIntFix(plot);
        adaptRendererToScale(plot, renderScale);

        plot.click_function = (datum: Record<string, unknown>) => {
          if (untangleActive.current) return; // the overlay's points are clicked instead
          const id = Number(datum.id ?? datum.molecule_id);
          void selectMolecule({
            id: Number.isFinite(id) ? id : null,
            rank: Number(datum.rank ?? 0),
            x: Number(datum.x ?? 0),
            y: Number(datum.y ?? 0),
            smiles: typeof datum.smiles === 'string' ? datum.smiles : null
          });
        };

        plot.tooltip_html = () => '';
        plot.highlit_point_change = (points: Record<string, unknown>[]) => {
          if (!untangleActive.current) pointUnderCursorRef.current?.(points?.[0]);
        };
        pointUnderCursorRef.current = (point) => {
          const rawId = point ? Number(point.id ?? point.molecule_id) : NaN;
          const id = Number.isFinite(rawId) ? rawId : null;
          const ix = point ? Number(point.ix) : NaN;
          const key = Number.isFinite(ix) ? ix : (id ?? NaN);
          if (!point || !Number.isFinite(key)) {
            highlitRef.current = null;
            clearHover();
            return;
          }
          highlitRef.current = {
            key,
            id,
            rank: Number(point.rank ?? 0),
            x: Number(point.x ?? 0),
            y: Number(point.y ?? 0),
            smiles: typeof point.smiles === 'string' ? point.smiles : null
          };
          if (pointerRef.current.buttons !== 0) {
            clearHover();
            return;
          }
          if (hoverIdRef.current === key) return;
          clearHover();
          hoverIdRef.current = key;
          const { x, y } = pointerRef.current;
          hoverTimerRef.current = window.setTimeout(() => {
            hoverTimerRef.current = null;
            const point = highlitRef.current;
            const tileSmiles = point?.smiles?.trim() || null;
            const store = smilesStoreRef.current;
            const pending = !tileSmiles && Boolean(store && point);
            setHover({
              id,
              key,
              rank: point?.rank ?? 0,
              x,
              y,
              smiles: tileSmiles,
              smilesPending: pending
            });
            if (pending && store && point) {
              void store.lookup(point).then((found) => {
                setHover((h) =>
                  h && h.key === key
                    ? {
                        ...h,
                        id: h.id ?? found?.id ?? null,
                        smiles: found?.smiles ?? null,
                        smilesPending: false
                      }
                    : h
                );
              });
            }
          }, HOVER_DELAY_MS);
        };

        drawLessWhile(plot, () => computingRef.current);
        plot.on_zoom = () => {
          refreshStatus();
          scheduleAutoDensity();
          onUntangleViewChange();
        };

        readyRef.current = true;
        resumeRef.current = null;
        setPlotReady(true);
        onUntangleViewChange();
        setStatus('');
        setLiveIx(readLiveMaxIx(plot));
      } catch (e) {
        if (cancelled) {
          closePlot(plot);
        } else {
          console.error('Deepscatter load failed', e);
          const msg = e instanceof Error ? e.message : String(e);
          if (recovering) return;
          if (/webgl/i.test(msg)) void recover();
          else {
            setError(msg || 'Unknown Deepscatter error');
            setStatus('');
          }
        }
      }
    };

    void run();

    return () => {
      cancelled = true;
      readyRef.current = false;
      setPlotReady(false);
      setUntangleStore(null);
      pointUnderCursorRef.current = null;
      clearHover();
      closePlot(plot);
      if (plotRef.current === plot) plotRef.current = null;
      el.replaceChildren();
    };
    // Intentionally omit maxPoints/pointSize — those update in the next effect.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetSlug, order, tilesReady, restart, selectMolecule, clearHover, refreshStatus, scheduleAutoDensity, setUntangleStore, onUntangleViewChange, untangleActive]);

  // Detail or size slider moved: re-derive point budget, size and opacity.
  useEffect(() => {
    if (!plotReady || !readyRef.current) return;
    lastAutoRef.current = null;
    applyAutoDensity();
    refreshStatus();
  }, [maxPoints, exact, pointSize, plotReady, refreshStatus, applyAutoDensity]);

  // Recolour the map when the theme or what the colours mean changes, or a group is to stand out.
  // Under the groups of a single view it goes back to the rank (or to one colour): two sets of
  // groups would mix.
  const viewGrouped = untangle.state.path.length > 0;
  const chosenGroups = useMemo(() => (focusedGroup >= 0 ? [focusedGroup] : selectedGroups), [focusedGroup, selectedGroups]);
  useEffect(() => {
    const plot = plotRef.current;
    if (!plot || !plotReady || !readyRef.current) return;
    paintMapBackground(containerRef.current, theme);
    void plot
      .plotAPI({
        background_color: MAP_COLORS[theme].background,
        duration: 0,
        encoding: { color: colorEncoding(theme, maxRankRef.current, viewGrouped ? null : shownOverview, chosenGroups) }
      })
      .catch((e) => console.warn('Deepscatter recolouring failed', e));
  }, [theme, plotReady, shownOverview, viewGrouped, chosenGroups]);

  /** The selected groups, of the view when that is grouped and else of the whole map, and all their molecules. */
  const grouped = untangle.state.result;
  const shownGroups = viewGrouped ? grouped : plotReady ? shownOverview : null;
  const picked = viewGrouped ? untangle.state.selected : selectedGroups;
  const selection =
    shownGroups && picked.length > 0
      ? { groups: picked.length, molecules: picked.reduce((sum, g) => sum + shownGroups.groups[g].size, 0) }
      : null;
  /** Group of the dot under the pointer, or -1. */
  const pointedGroup = !hover ? -1 : viewGrouped ? untangle.groupWith(hover.rank) : (shownOverview?.groupOf(hover.rank) ?? -1);
  /** The dots change or move then, so the molecule under the pointer is another one. */
  const quietly =
    <Args extends unknown[]>(act: (...args: Args) => unknown) =>
    (...args: Args) => {
      clearHover();
      void act(...args);
    };

  const focusTimerRef = useRef<number | undefined>(undefined);
  const focusOverviewGroup = useCallback((group: number) => {
    window.clearTimeout(focusTimerRef.current);
    focusTimerRef.current = window.setTimeout(() => setFocusedGroup(group), FOCUS_DELAY_MS);
  }, []);
  useEffect(() => () => window.clearTimeout(focusTimerRef.current), []);

  // Fit the map to its area when that changes size. Observing also reports the
  // size once at the start, which covers a change while the map was loading.
  useEffect(() => {
    const el = containerRef.current;
    const plot = plotRef.current;
    if (!plotReady || !el || !plot) return;
    let timer: number | undefined;
    const schedule = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(resize, RESIZE_DELAY_MS);
    };
    const resize = () => {
      if (isViewMoving(plot)) return schedule();
      const rect = el.getBoundingClientRect();
      const width = Math.floor(rect.width);
      const height = Math.floor(rect.height);
      if (!width || !height || !resizePlot(plot, el, width, height)) return;
      paintMapBackground(el, themeRef.current);
      highlitRef.current = null;
      clearHover();
      applyAutoDensity();
    };
    const observer = new ResizeObserver(schedule);
    observer.observe(el);
    return () => {
      observer.disconnect();
      window.clearTimeout(timer);
    };
  }, [plotReady, clearHover, applyAutoDensity]);

  useEffect(() => setCopied(false), [selected]);

  // Keep the shown-points count current while tiles stream in after zoom / LOD changes.
  useEffect(() => {
    if (!plotReady) return;
    const id = window.setInterval(() => {
      refreshStatus();
      applyAutoDensity();
    }, 750);
    return () => window.clearInterval(id);
  }, [plotReady, refreshStatus, applyAutoDensity]);

  const stopMapGesture: React.DOMAttributes<HTMLInputElement> = {
    onPointerDown: (e) => e.stopPropagation(),
    onPointerMove: (e) => e.stopPropagation(),
    onMouseDown: (e) => e.stopPropagation(),
    onTouchStart: (e) => e.stopPropagation()
  };

  // Draw from the tile SMILES when present: Deepscatter-only datasets have no
  // Postgres rows, so the backend structure endpoint would return 404.
  const selectedStructureUrl =
    selected && selected.id > 0 && datasetSlug && !selected.smiles
      ? structureSvgUrl(datasetSlug, selected.id, DETAIL_IMG_W, DETAIL_IMG_H)
      : null;

  const maxRankShown = bounds?.max_rank ?? 0;

  async function copySmiles(smiles: string) {
    try {
      await navigator.clipboard.writeText(smiles);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  }

  /** Heads the legend of the maps that can be coloured in two ways. */
  const colorSwitch = overview && ranked && (
    <div
      className="color-switch"
      title="Groups: molecules that are really similar share a colour, worked out for the whole map. Rank: how representative a molecule is."
    >
      <span id="color-label">Colours show</span>
      <div className="segmented" role="group" aria-labelledby="color-label">
        {(['groups', 'rank'] as const).map((by) => (
          <button key={by} type="button" aria-pressed={colorBy === by} onClick={() => setColorBy(by)}>
            {by === 'groups' ? 'Groups' : 'Rank'}
          </button>
        ))}
      </div>
    </div>
  );

  /** While the groups are shown, their dots, not the map's, are the ones under the cursor. */
  const trackGroupedPoint = (e: React.PointerEvent<HTMLElement>) => {
    if (!untangleActive.current) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const overUi = (e.target as HTMLElement | null)?.closest?.('[data-ds-ui]');
    const point = overUi ? null : untangle.pointAt(e.clientX - rect.left, e.clientY - rect.top);
    // Tiles identify a point by its row; here the rank does the same job.
    pointUnderCursorRef.current?.(point ? { ...point, ix: point.rank } : undefined);
  };

  return (
    <div className="mapview">
      <header className="toolbar">
        <div className="toolbar-group">
          <button
            type="button"
            className="btn btn-ghost icon-btn"
            onClick={onBack}
            aria-label="Back to datasets"
            title="Back to datasets"
          >
            <BackIcon />
          </button>
          <Wordmark />
          <span className="toolbar-divider" aria-hidden />
          {datasetSlug && (
            <select
              className="select"
              aria-label="Dataset"
              value={datasetSlug}
              onChange={(e) => setDatasetSlug(e.target.value)}
              disabled={datasets.length === 0}
            >
              {datasets.map((d) => (
                <option key={d.slug} value={d.slug}>
                  {d.name}
                  {(d.deepscatter_orders?.length ?? 0) === 0 ? ' (no map tiles)' : ''}
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="toolbar-settings">
          {ranked && (
            <div
              className="toolbar-group"
              title="Ranked: representative molecules load first. Shuffled: the same molecules in random order, as a baseline for comparison."
            >
              <span className="toolbar-label" id="order-label">
                Load order
              </span>
              <div className="segmented" role="group" aria-labelledby="order-label">
                <button
                  type="button"
                  aria-pressed={order === 'ranked'}
                  disabled={!ordersAvailable.includes('ranked')}
                  onClick={() => setOrder('ranked')}
                >
                  Ranked
                </button>
                <button
                  type="button"
                  aria-pressed={order === 'shuffled'}
                  disabled={!ordersAvailable.includes('shuffled')}
                  onClick={() => setOrder('shuffled')}
                >
                  Shuffled
                </button>
              </div>
            </div>
          )}

          <label
            className="toolbar-group"
            title={
              'How many molecules to show in the current view. ' +
              (ranked
                ? 'Molecules load in rank order, so a low target shows only the most representative ones.'
                : 'Molecules load in random order, so a low target shows a fair sample.')
            }
          >
            <span className="toolbar-label">Detail</span>
            <Slider
              min={1}
              max={LOD_STEP_COUNT}
              step={1}
              value={exact ? lodLevelFromBudget(groupLimit) : lodLevel}
              onChange={(e) => {
                setExact(false);
                setLodLevel(clampLodLevel(Number(e.target.value)));
              }}
              {...stopMapGesture}
            />
            <span className="toolbar-value">
              {exact ? `Exactly ${maxPoints.toLocaleString()}` : `Target ${formatCount(maxPoints)}`}
              {inView != null && (!exact || inView < maxPoints) && (
                <span className="toolbar-muted">, {exact ? inView.toLocaleString() : formatCount(inView)} in view</span>
              )}
            </span>
          </label>

          <label
            className="toolbar-group"
            title={
              'Point size and opacity adapt to how densely points fill the screen' +
              (ranked ? '; top-ranked molecules are drawn larger' : '') +
              '. Use this to fine-tune.'
            }
          >
            <span className="toolbar-label">Point size</span>
            <Slider
              min={0.5}
              max={2}
              step={0.25}
              value={pointSize}
              onChange={(e) => setPointSize(Number(e.target.value))}
              style={{ width: 80 }}
              {...stopMapGesture}
            />
            <span className="toolbar-value" style={{ minWidth: '3.6em' }}>
              {pointSize === 1 ? 'Auto' : `Auto ×${pointSize}`}
            </span>
          </label>
        </div>

        <div className="toolbar-spacer" />

        {onOpenLegacyMvt && !isStatic && (
          <button type="button" className="btn" onClick={onOpenLegacyMvt}>
            Legacy view
          </button>
        )}
        <ThemeToggle />
      </header>

      <div
        ref={mapAreaRef}
        className="map-area"
        onPointerMoveCapture={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          pointerRef.current = {
            x: e.clientX - rect.left,
            y: e.clientY - rect.top,
            buttons: e.buttons
          };
          trackGroupedPoint(e);
        }}
        onPointerDownCapture={(e) => {
          if (e.button !== 0) return;
          if ((e.target as HTMLElement | null)?.closest?.('[data-ds-ui]')) {
            pendingClickRef.current = null;
            return;
          }
          trackGroupedPoint(e); // a tap comes without a move before it
          pendingClickRef.current = {
            x: e.clientX,
            y: e.clientY,
            point: highlitRef.current
          };
          clearHover();
        }}
        onWheelCapture={clearHover}
        onPointerLeave={() => {
          highlitRef.current = null;
          clearHover();
          if (untangleActive.current) untangle.pointAt(-1e6, -1e6);
        }}
      >
        {!tilesReady && (
          <div className="map-message">
            <div className="map-message-body">
              <h2 style={{ fontSize: 16, marginBottom: 8 }}>This dataset has no map tiles yet</h2>
              <div className="hint">
                {isStatic ? (
                  <>
                    Add tiles under <code>frontend/public/deepscatter/{datasetSlug ?? 'slug'}/</code>.
                  </>
                ) : (
                  <>
                    Build them from <code>backend/</code>:
                    <pre>{`python -m scripts.build_deepscatter_tiles --dataset ${datasetSlug ?? 'zinc10k'}
python -m scripts.build_deepscatter_tiles --dataset ${datasetSlug ?? 'zinc10k'} --order shuffled`}</pre>
                  </>
                )}
              </div>
            </div>
          </div>
        )}

        {error && (
          <div data-ds-ui className="map-error" role="alert">
            {error === NO_GRAPHICS ? (
              <>
                The browser's 3D graphics (WebGL) stopped working or are switched off, so the map cannot be drawn. It can
                take two minutes until the browser gives them back. If the map does not return by then, reload the page or
                restart the browser.{' '}
                <button type="button" className="btn" onClick={() => window.location.reload()}>
                  Reload page
                </button>
              </>
            ) : (
              <>The map could not be loaded: {error}</>
            )}
          </div>
        )}

        {tilesReady && !error && status && (
          <div className="float-panel map-loading" role="status">
            {status}
          </div>
        )}

        <div ref={containerRef} className="map-canvas" />

        {hover && datasetSlug && (
          <MoleculeTooltip
            key={hover.key}
            hover={hover}
            ranked={ranked}
            structureUrl={
              hover.smiles?.trim() || hover.id == null
                ? null
                : structureSvgUrl(datasetSlug, hover.id, TOOLTIP_IMG_W, TOOLTIP_IMG_H)
            }
            areaWidth={mapAreaRef.current?.clientWidth ?? 0}
            areaHeight={mapAreaRef.current?.clientHeight ?? 0}
          />
        )}

        {selected && (
          <aside data-ds-ui className="float-panel detail-panel" aria-label="Selected molecule">
            <div className="detail-head">
              <h2>{selected.id > 0 ? `Molecule ${selected.id}` : 'Molecule'}</h2>
              <button
                type="button"
                className="btn btn-ghost icon-btn"
                onClick={() => setSelected(null)}
                aria-label="Close details"
                title="Close details"
              >
                <CloseIcon />
              </button>
            </div>
            {selectedStructureUrl ? (
              <div className="detail-structure">
                <img
                  key={selected.id}
                  src={selectedStructureUrl}
                  width={DETAIL_IMG_W}
                  height={DETAIL_IMG_H}
                  alt={`Structure of molecule ${selected.id}`}
                />
              </div>
            ) : selected.smiles ? (
              <div className="detail-structure">
                <SmilesStructure
                  key={selected.id}
                  smiles={selected.smiles}
                  width={DETAIL_IMG_W}
                  height={DETAIL_IMG_H}
                  alt={`Structure of molecule ${selected.id}`}
                />
              </div>
            ) : null}
            <dl className="detail-facts">
              {ranked && (
                <>
                  <dt>Rank</dt>
                  <dd>{selected.rank.toLocaleString()}</dd>
                </>
              )}
              {selected.id > 0 && (
                <>
                  <dt>Id</dt>
                  <dd className="mono">{selected.id}</dd>
                </>
              )}
              <dt>Position</dt>
              <dd className="mono">
                {selected.lng.toFixed(4)}, {selected.lat.toFixed(4)}
              </dd>
              {selected.name && (
                <>
                  <dt>Name</dt>
                  <dd>{selected.name}</dd>
                </>
              )}
            </dl>
            {selected.smiles ? (
              <div className="detail-smiles">
                <div className="detail-smiles-head">
                  <span>SMILES</span>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={() => void copySmiles(selected.smiles!)}
                  >
                    {copied ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <div className="mono">{selected.smiles}</div>
              </div>
            ) : (
              !selectedStructureUrl && (
                <p className="hint" style={{ margin: 14 }}>
                  These map tiles carry no SMILES, so the structure cannot be shown.
                </p>
              )
            )}
          </aside>
        )}

        <div className="group-ui">
          {shownGroups && (
            <GroupsPanel
              groups={shownGroups.groups}
              summary={
                viewGrouped
                  ? summaryOf(untangle.state)
                  : `${shownGroups.groups.reduce((sum, { size }) => sum + size, 0).toLocaleString()} molecules in the whole map`
              }
              details={grouped && viewGrouped ? `Loaded in ${Math.round(grouped.loadMs)} ms, computed in ${Math.round(grouped.computeMs)} ms` : undefined}
              selected={picked}
              pointed={pointedGroup}
              head={colorSwitch}
              path={untangle.state.path}
              busy={untangle.state.phase !== 'on'}
              apart={!viewGrouped && shownOverview?.apart}
              loading={viewGrouped && grouped?.details === 'loading'}
              lookupSmiles={lookupSmiles}
              onFocus={viewGrouped ? untangle.focusGroup : focusOverviewGroup}
              onSelect={viewGrouped ? untangle.selectGroups : setSelectedGroups}
              onGoTo={quietly(untangle.goTo)}
            />
          )}

          {plotReady && ranked && maxRankShown > 0 && !viewGrouped && !shownOverview && (
            <div data-ds-ui={colorSwitch ? '' : undefined} className="float-panel map-legend" aria-label="Colour legend">
              {colorSwitch}
              <div className="legend-body">
                <div className="legend-title">
                  <span>Rank (log scale)</span>
                  <span>1 is most representative</span>
                </div>
                <div className="legend-bar" style={{ background: rankGradient(theme) }} />
                <div className="legend-ends">
                  <span>1</span>
                  {maxRankShown >= 1000 && <span>{Math.round(Math.sqrt(maxRankShown)).toLocaleString()}</span>}
                  <span>{maxRankShown.toLocaleString()}</span>
                </div>
                {liveIx != null && (
                  <div style={{ marginTop: 8 }}>
                    {order === 'shuffled' ? (
                      <>
                        Loaded: first {Math.min(liveIx, maxRankShown).toLocaleString()} of{' '}
                        {maxRankShown.toLocaleString()} in shuffled order
                      </>
                    ) : (
                      <>
                        Loaded: top {Math.min(liveIx, maxRankShown).toLocaleString()} of{' '}
                        {maxRankShown.toLocaleString()} by rank
                      </>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {plotReady && (
            <Dock
              state={untangle.state}
              inView={inView}
              limit={groupLimit}
              most={mostLimit}
              onLimit={setWantedLimit}
              exact={exact}
              onExact={setExact}
              selection={selection}
              onView={quietly((from: 'map' | 'step') => (from === 'map' ? untangle.showGroups() : untangle.groupPart('view')))}
              onSelected={quietly(() => {
                if (viewGrouped) void untangle.groupPart('selected');
                else if (shownOverview && selection) {
                  const chosen = new Set(selectedGroups);
                  const { groupOf, groups } = shownOverview;
                  const colors = selectedGroups.map((g) => groups[g].color);
                  void untangle.groupPicked((rank) => chosen.has(groupOf(rank)), colors, selection.molecules);
                }
              })}
              onRegroup={quietly(untangle.showGroups)}
              onCancel={untangle.cancel}
              onArrange={quietly(untangle.setArrange)}
              onContinue={quietly(() => untangle.startMoving('here'))}
              onStop={untangle.stopMoving}
              onScrub={quietly(untangle.scrub)}
              onGoals={quietly(untangle.setGoals)}
              slider={untangle.slider}
              trails={untangle.trails}
              onTrails={untangle.setTrails}
            />
          )}
        </div>
      </div>
    </div>
  );
}
