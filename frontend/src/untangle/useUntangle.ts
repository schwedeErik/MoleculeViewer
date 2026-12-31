import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { logMaxRank, rankMultiplier } from '../autoDensity';
import { GROUP_COLORS, type Theme } from '../theme';
import { chooseColors } from './groupColors';
import { BALANCED, type Goals } from './layout';
import LayoutWorker from './layout.worker?worker';
import type { GroupsReply, MoveReply, WorkerReply, WorkerRequest } from './layout.worker';
import { UntangleOverlay, readMapView } from './overlay';
import { MAX_DRAWN, type Bounds, type Picked, type VectorStore } from './vectorStore';

/** Most molecules grouped at once; a fuller view uses a random sample of this size. */
export const MAX_POINTS = 2000;
/** Above this many dots in view the sample is too thin to show much. */
export const MAX_IN_VIEW = MAX_DRAWN;
const MIN_POINTS = 30;
/** Wait this long after the last pan or zoom before reacting to the new view. */
const SETTLE_MS = 250;

/** A group: how many molecules, the rank of its most typical one, the number of its colour, and the groups most similar to it. */
export type GroupInfo = { size: number; rank: number; color: number; similar: number[] };

export type UntangleState = {
  /** This map has vectors. */
  available: boolean;
  phase: 'off' | 'working' | 'on' | 'returning';
  /** The view has moved on since it was grouped. */
  stale: boolean;
  error: string | null;
  result: {
    shown: number;
    /** All dots in view were used, not a sample. */
    complete: boolean;
    /** No more molecules appear in view with more detail. */
    whole: boolean;
    /** Only the first dots of the view have vectors. */
    partly: boolean;
    /** All groups, largest first. */
    groups: GroupInfo[];
    loadMs: number;
    computeMs: number;
  } | null;
  /** Group that is kept standing out, or -1. */
  pinned: number;
  /** Rearranged so that similar molecules sit together. */
  move: 'off' | 'running' | 'settling' | 'on';
  /** Rounds of the layout done so far. */
  rounds: number;
  /** How much each goal matters when the dots move. */
  goals: Goals;
  /** How well the map and the rearranged dots meet the goals. */
  shares: MoveReply['shares'];
};

export type GroupedPoint = { rank: number; x: number; y: number };

const IDLE: UntangleState = {
  available: false,
  phase: 'off',
  stale: false,
  error: null,
  result: null,
  pinned: -1,
  move: 'off',
  rounds: 0,
  goals: BALANCED,
  shares: null
};
const OFF = { phase: 'off', stale: false, result: null, pinned: -1, move: 'off', shares: null } as const;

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
 * are and are coloured by group; rearranging them is optional.
 */
export function useUntangle({
  plot,
  host,
  theme,
  maxRank,
  budget,
  inView,
  loading,
  diameter,
  mapColor
}: {
  plot: RefObject<unknown>;
  /** Element the overlay canvas is added to. */
  host: RefObject<HTMLElement | null>;
  theme: Theme;
  maxRank: RefObject<number>;
  /** How many dots the map aims to draw in a view, from its detail slider. */
  budget: number;
  /** How many it draws in this view; null when not known yet. */
  inView: number | null;
  /** Tiles of this view are still on their way, so ``inView`` is too low. */
  loading: boolean;
  /** Base point diameter of the map in CSS pixels. */
  diameter: () => number;
  /** Number of the group colour a molecule has on the map itself, if the map shows groups. */
  mapColor: (rank: number) => number | undefined;
}) {
  const [state, setState] = useState<UntangleState>(IDLE);
  const store = useRef<VectorStore | null>(null);
  const overlay = useRef<UntangleOverlay | null>(null);
  const worker = useRef<Worker | null>(null);
  /** Goes up whenever running work should be dropped. */
  const run = useRef(0);
  const current = useRef<{ points: Picked; group: Int32Array; colors: number[]; bounds: Bounds; budget: number } | null>(null);
  const pinned = useRef(-1);
  const settle = useRef<number | undefined>(undefined);
  /** Slider that shows the place in the movement; set directly, not through React, as it changes every frame. */
  const slider = useRef<HTMLInputElement>(null);
  const goals = useRef<Goals>(IDLE.goals);
  /** True while the overlay, not the map, answers hover and click. */
  const active = useRef(false);
  const diameterRef = useRef(diameter);
  diameterRef.current = diameter;
  const mapColorRef = useRef(mapColor);
  mapColorRef.current = mapColor;
  const budgetRef = useRef(budget);
  budgetRef.current = budget;
  const inViewRef = useRef(inView);
  inViewRef.current = inView;
  const loadingRef = useRef(loading);
  loadingRef.current = loading;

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
      setState({ ...IDLE, available: next !== null, goals: goals.current });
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

  /** Call on every pan and zoom step, and when the detail changes. */
  const onViewChange = useCallback(() => {
    window.clearTimeout(settle.current);
    settle.current = window.setTimeout(() => {
      const view = readMapView(plot.current);
      if (!view || !store.current) return;
      const from = current.current;
      const budget = budgetRef.current;
      const stale =
        from !== null &&
        (shared(view.bounds, from.bounds) < 0.75 * area(view.bounds) ||
          // Zoomed in, and there are more molecules here than were grouped.
          (!from.points.whole && area(view.bounds) < 0.4 * area(from.bounds)) ||
          // The detail slider now draws other dots than were grouped.
          (budget !== from.budget && store.current.estimate(view.bounds) > Math.min(budget, from.budget)));
      patch({ stale, error: null }); // an error was about the earlier view
      // Fetch ahead so the button answers quickly.
      if (!loadingRef.current && (inViewRef.current ?? Infinity) <= MAX_IN_VIEW) {
        store.current.collect(view.bounds, view.maxIx, MAX_POINTS).catch(() => {});
      }
    }, SETTLE_MS);
  }, [patch, plot]);

  // The count follows the detail slider a moment later, and it decides whether to fetch ahead.
  useEffect(onViewChange, [budget, inView, loading, onViewChange]);

  /** Colour the molecules in view by group, in place. */
  const showGroups = useCallback(async () => {
    const view = readMapView(plot.current);
    const el = host.current;
    if (!view || !el || !store.current) return;
    const id = ++run.current;
    const budget = budgetRef.current;
    patch({ phase: 'working', error: null });
    try {
      const t0 = performance.now();
      const points = await store.current.collect(view.bounds, view.maxIx, MAX_POINTS);
      if (id !== run.current) return;
      if (points.n < MIN_POINTS) {
        throw new Error(points.partly ? 'Too few dots here have fingerprints yet: zoom out a little.' : 'Too few dots in view to group.');
      }
      const t1 = performance.now();
      const { n, dims, vec, xy } = points;
      const reply = await ask<GroupsReply>({ id, type: 'groups', n, dims, vec, xy, width: view.bounds.x[1] - view.bounds.x[0] });
      if (id !== run.current) return;
      const t2 = performance.now();
      const { groups, neighbours, k } = reply;
      const old = current.current;
      /** Earlier group of a molecule. */
      const before = new Map(old ? Array.from(old.points.rank, (rank, i) => [rank, old.group[i]] as const) : []);
      const colors = chooseColors(
        groups,
        (i) => old?.colors[before.get(points.rank[i]) ?? -1] ?? mapColorRef.current(points.rank[i])
      );

      // Follow the pinned group: it is now the group that most of its molecules still in view are in.
      const count = new Array<number>(groups.sizes.length).fill(0);
      points.rank.forEach((rank, i) => {
        if (pinned.current >= 0 && before.get(rank) === pinned.current) count[groups.of[i]]++;
      });
      const most = Math.max(...count);
      pinned.current = 2 * most > count.reduce((a, b) => a + b, 0) ? count.indexOf(most) : -1;

      current.current = { points, group: groups.of, colors, bounds: view.bounds, budget };
      overlay.current ??= new UntangleOverlay(
        el,
        () => readMapView(plot.current),
        () => diameterRef.current(),
        (t) => {
          if (slider.current) slider.current.value = String(t);
        }
      );
      const logMax = logMaxRank(maxRank.current ?? 2);
      overlay.current.show({
        from: xy,
        to: xy,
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
        move: 'off',
        shares: null,
        pinned: pinned.current,
        result: {
          shown: n,
          complete: points.complete,
          whole: points.whole,
          partly: points.partly,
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

  /**
   * Rearrange the grouped molecules so similar ones sit together, live until
   * ``stopMoving`` or the layout's own end, from the map or from where it was stopped.
   */
  const startMoving = useCallback(
    (from: 'map' | 'here') => {
      const w = worker.current;
      if (!overlay.current || !active.current || !w) return;
      const id = ++run.current;
      const onMessage = ({ data }: MessageEvent<WorkerReply>) => {
        if (id !== run.current) w.removeEventListener('message', onMessage);
        if (id !== run.current || data.id !== id) return;
        if (data.type === 'error') {
          w.removeEventListener('message', onMessage);
          console.warn('Rearranging failed', data.error);
          void overlay.current?.moveTo(0);
          patch({ move: 'off', shares: null, error: data.error });
        } else if (data.type === 'move') {
          overlay.current?.follow(data.xy, data.done);
          if (data.done) w.removeEventListener('message', onMessage);
          // Not on every round: each change draws the whole page again.
          if (data.shares) patch({ shares: data.shares, rounds: data.rounds, ...(data.done && { move: 'on' }) });
        }
      };
      w.addEventListener('message', onMessage);
      w.postMessage({ id, type: 'move', from, goals: goals.current } satisfies WorkerRequest);
      host.current?.setAttribute('data-untangled', 'moved');
      patch({ move: 'running', error: null, ...(from === 'map' && { rounds: 0, shares: null }) });
    },
    [host, patch]
  );

  /** Stop the running layout; the dots settle first. */
  const stopMoving = useCallback(() => {
    worker.current?.postMessage({ id: run.current, type: 'stop' } satisfies WorkerRequest);
    patch({ move: 'settling' });
  }, [patch]);

  /** Put the dots back to their places on the map. */
  const moveBack = useCallback(() => {
    const id = ++run.current;
    worker.current?.postMessage({ id, type: 'cancel' } satisfies WorkerRequest);
    host.current?.setAttribute('data-untangled', 'groups');
    patch({ move: 'off', shares: null });
    void overlay.current?.moveTo(0);
  }, [host, patch]);

  /** Change how much each goal matters. Dots that have moved go on from where they are, also after a stop. */
  const setGoals = useCallback(
    (next: Goals) => {
      goals.current = next;
      patch({ goals: next });
      if (state.move === 'off') return;
      if (state.move !== 'running') startMoving('here');
      worker.current?.postMessage({ id: run.current, type: 'weigh', goals: next } satisfies WorkerRequest);
    },
    [patch, startMoving, state.move]
  );

  const restore = useCallback(async () => {
    const id = ++run.current;
    worker.current?.postMessage({ id, type: 'cancel' } satisfies WorkerRequest);
    active.current = false;
    host.current?.removeAttribute('data-untangled');
    const layer = overlay.current;
    if (layer) {
      patch({ phase: 'returning' });
      layer.highlight(-1);
      layer.focus(-1);
      layer.pin(-1);
      if (state.move !== 'off') await layer.moveTo(0);
      if (id !== run.current) return;
      await layer.fadeOut();
      if (id !== run.current) return;
    }
    drop();
    patch(OFF);
  }, [drop, host, patch, state.move]);

  /** The grouped molecule under a pixel position; also marks it. Null when there is none. */
  const pointAt = useCallback((x: number, y: number): GroupedPoint | null => {
    const from = current.current;
    if (!active.current || !overlay.current || !from) return null;
    const i = overlay.current.hit(x, y);
    overlay.current.highlight(i);
    if (i < 0) return null;
    // Always the molecule's place on the map, even when it is drawn elsewhere.
    return { rank: from.points.rank[i], x: from.points.xy[2 * i], y: from.points.xy[2 * i + 1] };
  }, []);

  /** Go to any place in the movement, from 0 (map) to 1 (together). */
  const scrub = useCallback((t: number) => overlay.current?.scrubTo(t), []);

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
      if (active.current && layer && !layer.moving) pinGroup(layer.groupOf(layer.hit(x, y)));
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

  return { state, active, setStore, onViewChange, showGroups, startMoving, stopMoving, moveBack, setGoals, scrub, slider, restore, pointAt, clickAt, pinGroup, focusGroup };
}
