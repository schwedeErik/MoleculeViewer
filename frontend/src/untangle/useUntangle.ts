import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { rankMultiplier } from '../autoDensity';
import { GROUP_COLORS, type Theme } from '../theme';
import { chooseColors } from './groupColors';
import LayoutWorker from './layout.worker?worker';
import type { GroupsReply, WorkerReply, WorkerRequest } from './layout.worker';
import { UntangleOverlay, readMapView } from './overlay';
import type { Bounds, Picked, VectorStore } from './vectorStore';

/** Most molecules grouped at once; a fuller view uses a random sample of this size. */
export const MAX_POINTS = 2000;
/** Above this many molecules in view the sample is too thin to show much. */
export const MAX_IN_VIEW = 20_000;
const MIN_POINTS = 30;
/** Wait this long after the last pan or zoom before reacting to the new view. */
const SETTLE_MS = 250;

/** A group: how many molecules, the rank of its most typical one, the number of its colour, and the groups most similar to it. */
export type GroupInfo = { size: number; rank: number; color: number; similar: number[] };

export type UntangleState = {
  /** Null when this map has no vectors. */
  inView: number | null;
  phase: 'off' | 'working' | 'on' | 'returning';
  /** The view has moved on since it was grouped. */
  stale: boolean;
  error: string | null;
  result: {
    shown: number;
    /** All molecules in view were used, not a sample. */
    complete: boolean;
    /** All groups, largest first. */
    groups: GroupInfo[];
    loadMs: number;
    computeMs: number;
  } | null;
  /** Group that is kept standing out, or -1. */
  pinned: number;
};

export type GroupedPoint = { rank: number; x: number; y: number };

const IDLE: UntangleState = {
  inView: null,
  phase: 'off',
  stale: false,
  error: null,
  result: null,
  pinned: -1
};
const OFF = { phase: 'off', stale: false, result: null, pinned: -1 } as const;

const area = (b: Bounds) => (b.x[1] - b.x[0]) * (b.y[1] - b.y[0]);
function shared(a: Bounds, b: Bounds): number {
  const w = Math.min(a.x[1], b.x[1]) - Math.max(a.x[0], b.x[0]);
  const h = Math.min(a.y[1], b.y[1]) - Math.max(a.y[0], b.y[0]);
  return w > 0 && h > 0 ? w * h : 0;
}

export function groupColor(theme: Theme, number: number): string {
  return GROUP_COLORS[theme][number % GROUP_COLORS[theme].length];
}

/**
 * Shows which molecules in view are really similar. The dots stay where they
 * are and are coloured by group.
 */
export function useUntangle({
  plot,
  host,
  theme,
  maxRank,
  diameter
}: {
  plot: RefObject<unknown>;
  /** Element the overlay canvas is added to. */
  host: RefObject<HTMLElement | null>;
  theme: Theme;
  maxRank: RefObject<number>;
  /** Base point diameter of the map in CSS pixels. */
  diameter: () => number;
}) {
  const [state, setState] = useState<UntangleState>(IDLE);
  const store = useRef<VectorStore | null>(null);
  const overlay = useRef<UntangleOverlay | null>(null);
  const worker = useRef<Worker | null>(null);
  /** Goes up whenever running work should be dropped. */
  const run = useRef(0);
  const current = useRef<{ points: Picked; group: Int32Array; colors: number[]; bounds: Bounds } | null>(null);
  const pinned = useRef(-1);
  const settle = useRef<number | undefined>(undefined);
  /** True while the overlay, not the map, answers hover and click. */
  const active = useRef(false);
  const diameterRef = useRef(diameter);
  diameterRef.current = diameter;

  const patch = useCallback((next: Partial<UntangleState>) => setState((s) => ({ ...s, ...next })), []);

  const drop = useCallback(() => {
    run.current++;
    active.current = false;
    current.current = null;
    pinned.current = -1;
    overlay.current?.destroy();
    overlay.current = null;
    host.current?.removeAttribute('data-untangled');
  }, [host]);

  /** Call when a map is loaded (or gone: null). */
  const setStore = useCallback(
    (next: VectorStore | null) => {
      drop();
      store.current = next;
      setState(IDLE);
    },
    [drop]
  );

  const ask = useCallback(<T extends WorkerReply>(request: WorkerRequest): Promise<T> => {
    const w = (worker.current ??= new LayoutWorker());
    return new Promise((resolve, reject) => {
      const onMessage = ({ data }: MessageEvent<WorkerReply>) => {
        if (data.id !== request.id) return;
        w.removeEventListener('message', onMessage);
        if (data.type === 'error') reject(new Error(data.error));
        else resolve(data as T);
      };
      w.addEventListener('message', onMessage);
      w.postMessage(request);
    });
  }, []);

  /** Call on every pan and zoom step. */
  const onViewChange = useCallback(() => {
    window.clearTimeout(settle.current);
    settle.current = window.setTimeout(() => {
      const view = readMapView(plot.current);
      if (!view || !store.current) return;
      const inView = store.current.estimate(view.bounds);
      const from = current.current;
      const stale =
        from !== null &&
        (shared(view.bounds, from.bounds) < 0.75 * area(view.bounds) ||
          // Zoomed into a sample: there are more molecules here than it shows.
          (!from.points.complete && area(view.bounds) < 0.4 * area(from.bounds)));
      patch({ inView, stale });
      // Fetch ahead so the button answers quickly.
      if (inView <= MAX_IN_VIEW) store.current.collect(view.bounds, MAX_POINTS).catch(() => {});
    }, SETTLE_MS);
  }, [patch, plot]);

  /** Colour the molecules in view by group, in place. */
  const showGroups = useCallback(async () => {
    const view = readMapView(plot.current);
    const el = host.current;
    if (!view || !el || !store.current) return;
    const id = ++run.current;
    patch({ phase: 'working', error: null });
    try {
      const t0 = performance.now();
      const points = await store.current.collect(view.bounds, MAX_POINTS);
      if (id !== run.current) return;
      if (points.n < MIN_POINTS) throw new Error('Too few molecules in view to group.');
      const t1 = performance.now();
      const { n, dims, vec, xy } = points;
      const reply = await ask<GroupsReply>({ id, type: 'groups', n, dims, vec });
      if (id !== run.current) return;
      const t2 = performance.now();
      const { groups, neighbours, k } = reply;
      const old = current.current;
      /** Earlier group of a molecule. */
      const before = new Map(old ? Array.from(old.points.rank, (rank, i) => [rank, old.group[i]] as const) : []);
      const colors = chooseColors(groups, (i) => old?.colors[before.get(points.rank[i]) ?? -1]);

      // Follow the pinned group: it is now the group that most of its molecules still in view are in.
      const count = new Array<number>(groups.sizes.length).fill(0);
      points.rank.forEach((rank, i) => {
        if (pinned.current >= 0 && before.get(rank) === pinned.current) count[groups.of[i]]++;
      });
      const most = Math.max(...count);
      pinned.current = 2 * most > count.reduce((a, b) => a + b, 0) ? count.indexOf(most) : -1;

      current.current = { points, group: groups.of, colors, bounds: view.bounds };
      overlay.current ??= new UntangleOverlay(
        el,
        () => readMapView(plot.current),
        () => diameterRef.current()
      );
      const logMax = Math.log(Math.max(2, maxRank.current ?? 2));
      overlay.current.show({
        xy,
        colors: colors.map((c) => groupColor(theme, c)),
        sizes: Float32Array.from(points.rank, (rank) => rankMultiplier(rank, logMax)),
        group: groups.of,
        similar: groups.similar,
        neighbours,
        k
      });
      overlay.current.pin(pinned.current);
      el.setAttribute('data-untangled', 'groups');
      active.current = true;
      patch({
        phase: 'on',
        stale: false,
        pinned: pinned.current,
        result: {
          shown: n,
          complete: points.complete,
          groups: groups.sizes.map((size, g) => ({
            size,
            rank: points.rank[groups.typical[g]],
            color: colors[g],
            similar: groups.similar[g]
          })),
          loadMs: t1 - t0,
          computeMs: t2 - t1
        }
      });
      onViewChange(); // the view may have moved while this was computed
    } catch (e) {
      if (id !== run.current) return;
      console.warn('Grouping failed', e);
      drop();
      patch({ ...OFF, error: e instanceof Error ? e.message : String(e) });
    }
  }, [ask, drop, host, maxRank, onViewChange, patch, plot, theme]);

  const restore = useCallback(async () => {
    const id = ++run.current;
    active.current = false;
    host.current?.removeAttribute('data-untangled');
    const layer = overlay.current;
    if (layer) {
      patch({ phase: 'returning' });
      layer.highlight(-1);
      layer.focus(-1);
      layer.pin(-1);
      await layer.fadeOut();
      if (id !== run.current) return;
    }
    drop();
    patch(OFF);
  }, [drop, host, patch]);

  /** The grouped molecule under a pixel position; also marks it. Null when there is none. */
  const pointAt = useCallback((x: number, y: number): GroupedPoint | null => {
    const from = current.current;
    if (!active.current || !overlay.current || !from) return null;
    const i = overlay.current.hit(x, y);
    overlay.current.highlight(i);
    if (i < 0) return null;
    return { rank: from.points.rank[i], x: from.points.xy[2 * i], y: from.points.xy[2 * i + 1] };
  }, []);

  /** Keep one group standing out (-1: none). */
  const pinGroup = useCallback(
    (group: number) => {
      pinned.current = group;
      overlay.current?.pin(group);
      patch({ pinned: group });
    },
    [patch]
  );

  /** A click on the map while the groups are shown: keep the dot's group, or none on empty space. */
  const clickAt = useCallback(
    (x: number, y: number) => {
      const layer = overlay.current;
      if (active.current && layer) pinGroup(layer.groupOf(layer.hit(x, y)));
    },
    [pinGroup]
  );

  /** Make one group stand out while its card is under the pointer; -1 clears. */
  const focusGroup = useCallback((group: number) => overlay.current?.focus(group), []);

  useEffect(() => {
    if (state.result) overlay.current?.recolor(state.result.groups.map(({ color }) => groupColor(theme, color)));
  }, [theme, state.result]);

  useEffect(() => {
    if (state.phase !== 'on') return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') void restore();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [state.phase, restore]);

  useEffect(
    () => () => {
      window.clearTimeout(settle.current);
      drop();
      worker.current?.terminate();
      worker.current = null;
    },
    [drop]
  );

  return { state, active, setStore, onViewChange, showGroups, restore, pointAt, clickAt, pinGroup, focusGroup };
}
