import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { logMaxRank, rankMultiplier } from '../autoDensity';
import { GROUP_COLORS, type Theme } from '../theme';
import { chooseColors } from './groupColors';
import type { Groups } from './groups';
import { BALANCED, type Goals } from './layout';
import LayoutWorker from './layout.worker?worker';
import type { GroupsReply, MoveReply, PairsReply, WorkerReply, WorkerRequest } from './layout.worker';
import type { NeighbourStore } from './neighbourStore';
import { UntangleOverlay, readMapView } from './overlay';
import type { Bounds, Points, VectorStore } from './vectorStore';

/** The user's choices for how many molecules are grouped at once at most; a fuller view uses a sample of this size. */
export const LIMITS = [2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 250_000];
/** Fewer molecules than this are not grouped. */
export const MIN_POINTS = 30;
/** Vectors of up to this many molecules are fetched before the user asks for them, in views with up to so many dots. */
const AHEAD = 2_000;
const AHEAD_IN_VIEW = 20_000;
/** Wait this long after the last pan or zoom before reacting to the new view. */
const SETTLE_MS = 250;
/** Rounds between two updates of the round's number in the panel. */
const SHOW_EVERY = 10;

/** A group: how many molecules, the rank of its most typical one (null while that is not known), the number of its colour, and the groups most similar to it. */
export type GroupInfo = { size: number; rank: number | null; color: number; similar: number[] };

/** What is grouped: the dots in view, all molecules of some groups of the whole map, or some groups of the last result. */
type Scope =
  | { from: 'view' }
  | { from: 'map'; has: (rank: number) => boolean; groups: number; molecules: number }
  | { from: 'result'; of: Int32Array; groups: number; molecules: number };
const VIEW: Scope = { from: 'view' };
/** What the dots on screen were picked by. */
type Origin = { bounds: Bounds; budget: number; limit: number; scope: Scope };

export type UntangleState = {
  /** This map has vectors. */
  available: boolean;
  phase: 'off' | 'working' | 'on' | 'returning';
  /** What is being done while ``working``. */
  step: 'lists' | 'loading' | 'comparing' | 'grouping';
  /** Molecules being grouped, once they are loaded. */
  working: number;
  /** The view has moved on since it was grouped. */
  stale: boolean;
  error: string | null;
  result: {
    shown: number;
    /** Only the molecules of groups the user selected, wherever they are: how many groups and molecules that were. */
    selection: { by: 'map' | 'result'; groups: number; molecules: number } | null;
    /** All dots in view were used, not a sample. */
    complete: boolean;
    /** No more molecules appear in view with more detail. */
    whole: boolean;
    /** They were picked from the highest-ranked dots, not from all in view. */
    top: boolean;
    /** All groups, largest first. */
    groups: GroupInfo[];
    loadMs: number;
    computeMs: number;
    /**
     * Groups from prepared lists are shown before the vectors are there. Until then the typical
     * molecules, the similar groups and the way to rearrange the dots are missing.
     */
    details: 'loading' | 'ready' | 'missing';
    /** Until they were ready, from the start. */
    detailsMs: number;
  } | null;
  /** Groups the user selected, in this order. */
  selected: number[];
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
  step: 'loading',
  working: 0,
  stale: false,
  error: null,
  result: null,
  selected: [],
  move: 'off',
  rounds: 0,
  goals: BALANCED,
  shares: null
};
const OFF: Partial<UntangleState> = { phase: 'off', stale: false, result: null, selected: [], move: 'off', shares: null };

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
  exact,
  limit,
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
  /** How many dots the map aims to draw in a view. */
  budget: number;
  /** It draws exactly that many (or all there are). */
  exact: boolean;
  /** Most molecules to group at once. */
  limit: number;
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
  /** Moved dots are drawn with trails from their places on the map. */
  const [trails, setTrails] = useState(false);
  const trailsRef = useRef(trails);
  trailsRef.current = trails;
  const store = useRef<VectorStore | null>(null);
  /** Prepared lists of similar molecules, if the map has them. */
  const lists = useRef<NeighbourStore | null>(null);
  const overlay = useRef<UntangleOverlay | null>(null);
  const worker = useRef<Worker | null>(null);
  /** The worker is finding groups and would not hear a request to stop. */
  const busy = useRef(false);
  /** Goes up whenever running work should be dropped. */
  const run = useRef(0);
  const current = useRef<({ points: Points; group: Int32Array; colors: number[] } & Origin) | null>(null);
  const selected = useRef<number[]>([]);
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
  const exactRef = useRef(exact);
  exactRef.current = exact;
  const limitRef = useRef(limit);
  limitRef.current = limit;
  const inViewRef = useRef(inView);
  inViewRef.current = inView;
  const loadingRef = useRef(loading);
  loadingRef.current = loading;
  const themeRef = useRef(theme);
  themeRef.current = theme;

  const patch = useCallback((next: Partial<UntangleState>) => setState((s) => ({ ...s, ...next })), []);

  /** Make sure that the worker listens to the next request. */
  const interrupt = useCallback(() => {
    if (!busy.current) return;
    worker.current?.terminate();
    worker.current = null;
    busy.current = false;
  }, []);

  const drop = useCallback(() => {
    run.current++;
    interrupt();
    active.current = false;
    current.current = null;
    selected.current = [];
    overlay.current?.destroy();
    overlay.current = null;
    host.current?.removeAttribute('data-untangled');
  }, [host, interrupt]);

  /** Call when a map is loaded (or gone: null). */
  const setStore = useCallback(
    (next: VectorStore | null, nextLists: NeighbourStore | null = null) => {
      drop();
      store.current = next;
      lists.current = nextLists;
      setState({ ...IDLE, available: next !== null, goals: goals.current });
    },
    [drop]
  );

  const ask = useCallback(
    <Request extends WorkerRequest & { type: 'groups' | 'part' | 'pairs' | 'details' }>(
      request: Request,
      onProgress?: () => void
    ): Promise<Request['type'] extends 'pairs' ? PairsReply : GroupsReply> => {
      const w = (worker.current ??= new LayoutWorker());
      busy.current = true;
      return new Promise((resolve, reject) => {
        const onMessage = ({ data }: MessageEvent<WorkerReply>) => {
          if (data.id !== request.id) return;
          if (data.type === 'progress') return onProgress?.();
          w.removeEventListener('message', onMessage);
          busy.current = false;
          if (data.type === 'error') reject(new Error(data.error));
          else resolve(data as Awaited<ReturnType<typeof ask<Request>>>);
        };
        w.addEventListener('message', onMessage);
        // The vectors of many molecules are large, and only the worker needs them.
        w.postMessage(request, 'vec' in request ? [request.vec.buffer] : []);
      });
    },
    []
  );

  /** Call on every pan and zoom step, and when the detail changes. */
  const onViewChange = useCallback(() => {
    window.clearTimeout(settle.current);
    settle.current = window.setTimeout(() => {
      const view = readMapView(plot.current);
      if (!view || !store.current) return;
      const from = current.current;
      const budget = budgetRef.current;
      /** The view decides what is grouped; selected groups are shown wherever it is. */
      const byView = from?.scope.from === 'view';
      const stale =
        from !== null &&
        ((byView &&
          (shared(view.bounds, from.bounds) < 0.75 * area(view.bounds) ||
            // Zoomed in, and there are more molecules here than were grouped.
            (!from.points.whole && area(view.bounds) < 0.4 * area(from.bounds)) ||
            // The map now draws other dots than were grouped.
            (budget !== from.budget && store.current.estimate(view.bounds) > Math.min(budget, from.budget)))) ||
          // Another number of them would be grouped now.
          (from.scope.from !== 'result' &&
            limitRef.current !== from.limit &&
            (limitRef.current < from.points.n || !from.points.complete)));
      patch({ stale, error: null }); // an error was about the earlier view
      // Fetch ahead so the button answers quickly.
      if (!loadingRef.current && (inViewRef.current ?? Infinity) <= AHEAD_IN_VIEW) {
        const ahead = async (vectors: VectorStore) => {
          const listed = await lists.current?.collect(view.bounds, exactRef.current ? null : view.maxIx, limitRef.current);
          if (!listed) await vectors.collect(view.bounds, view.maxIx, Math.min(AHEAD, limitRef.current));
        };
        ahead(store.current).catch(() => {});
      }
    }, SETTLE_MS);
  }, [patch, plot]);

  // The count follows the detail slider a moment later, and it decides whether to fetch ahead.
  useEffect(onViewChange, [budget, limit, inView, loading, onViewChange]);

  /** Draw the groups, with the details that are known. */
  const present = useCallback(
    (
      points: Points,
      groups: Omit<Groups, 'typical'> & { typical: number[] | null },
      { neighbours, k }: Pick<GroupsReply, 'neighbours' | 'k'>,
      from: Origin,
      times: Pick<NonNullable<UntangleState['result']>, 'loadMs' | 'computeMs' | 'details' | 'detailsMs'>
    ) => {
      const el = host.current;
      if (!el) return;
      const old = current.current;
      /** Earlier group of a molecule. */
      const before = new Map(old ? Array.from(old.points.rank, (rank, i) => [rank, old.group[i]] as const) : []);
      const colors = chooseColors(
        groups,
        (i) => old?.colors[before.get(points.rank[i]) ?? -1] ?? mapColorRef.current(points.rank[i])
      );

      // Follow the selected groups: each is now the group that most of its molecules still shown are in.
      const count = selected.current.map(() => new Array<number>(groups.sizes.length).fill(0));
      points.rank.forEach((rank, i) => {
        const s = selected.current.indexOf(before.get(rank) ?? -1);
        if (s >= 0) count[s][groups.of[i]]++;
      });
      const now = count.map((of) => {
        const most = Math.max(...of);
        return 2 * most > of.reduce((a, b) => a + b, 0) ? of.indexOf(most) : -1;
      });
      selected.current = [...new Set(now)].filter((group) => group >= 0);

      current.current = { points, group: groups.of, colors, ...from };
      overlay.current ??= new UntangleOverlay(
        el,
        () => readMapView(plot.current),
        () => diameterRef.current(),
        (t) => {
          if (slider.current) slider.current.value = String(t);
        }
      );
      const logMax = logMaxRank(maxRank.current ?? 2);
      overlay.current.select(selected.current);
      overlay.current.showTrails(trailsRef.current);
      overlay.current.show({
        from: points.xy,
        to: points.xy,
        colors: colors.map((c) => groupColor(themeRef.current, c)),
        sizes: Float32Array.from(points.rank, (rank) => rankMultiplier(rank, logMax)),
        group: groups.of,
        similar: groups.similar,
        neighbours,
        k
      });
      el.setAttribute('data-untangled', 'groups');
      active.current = true;
      patch({
        phase: 'on',
        move: 'off',
        shares: null,
        selected: selected.current,
        result: {
          shown: points.n,
          selection: from.scope.from === 'view' ? null : { by: from.scope.from, groups: from.scope.groups, molecules: from.scope.molecules },
          complete: points.complete,
          whole: points.whole,
          top: points.top,
          groups: groups.sizes.map((size, g) => ({
            size,
            rank: groups.typical && points.rank[groups.typical[g]],
            color: colors[g],
            similar: groups.similar[g] ?? []
          })),
          ...times
        }
      });
    },
    [host, maxRank, patch, plot]
  );

  /** Colour the molecules of the ``scope`` by group, in place. */
  const group = useCallback(async (scope: Scope) => {
    const view = readMapView(plot.current);
    const vectors = store.current;
    if (!view || !host.current || !vectors) return;
    const id = ++run.current;
    interrupt(); // details of the last view may still be on their way
    const { bounds } = view;
    const width = bounds.x[1] - bounds.x[0];
    const from: Origin = { bounds, budget: budgetRef.current, limit: limitRef.current, scope };
    const maxIx = exactRef.current ? null : view.maxIx;
    const near = scope.from === 'view' ? lists.current : null;
    patch({ phase: 'working', step: near ? 'lists' : 'loading', error: null });
    /** The groups are on screen, and only details are missing. */
    let shown = false;
    try {
      const start = performance.now();
      const listed = await near?.collect(bounds, maxIx, from.limit).catch((e) => {
        console.warn('Grouping without the prepared lists', e);
        return null;
      });
      if (id !== run.current) return;
      if (listed) {
        const { n, xy, links: pairs, ix } = listed;
        const loadMs = performance.now() - start;
        patch({ step: 'grouping', working: n });
        const { of, sizes } = await ask({ id, type: 'pairs', n, pairs });
        if (id !== run.current) return;
        const times = { loadMs, computeMs: performance.now() - start - loadMs };
        const nothing = { neighbours: new Int32Array(0), k: 0 };
        patch({ stale: false });
        present(listed, { of, sizes, typical: null, similar: [] }, nothing, from, { ...times, details: 'loading', detailsMs: 0 });
        shown = true;
        onViewChange(); // the view may have moved while this was computed
        const { dims, vec } = await vectors.vectorsOf(bounds, ix);
        if (id !== run.current) return;
        const reply = await ask({ id, type: 'details', n, dims, vec, xy, width });
        if (id !== run.current) return;
        present(listed, reply.groups, reply, from, { ...times, details: 'ready', detailsMs: performance.now() - start });
        return;
      }
      const onProgress = () => {
        if (id === run.current) patch({ step: 'grouping' });
      };
      if (scope.from === 'result') {
        const { of } = scope;
        const { rank, xy } = current.current!.points;
        const points: Points = {
          n: of.length,
          rank: Uint32Array.from(of, (i) => rank[i]),
          xy: Float32Array.from({ length: 2 * of.length }, (_, a) => xy[2 * of[a >> 1] + (a % 2)]),
          complete: true,
          whole: true,
          top: false,
          partly: false
        };
        patch({ step: 'comparing', working: points.n });
        const reply = await ask({ id, type: 'part', of, width }, onProgress);
        if (id !== run.current) return;
        const computeMs = performance.now() - start;
        selected.current = []; // they are taken apart now
        patch({ stale: false });
        present(points, reply.groups, reply, from, { loadMs: 0, computeMs, details: 'ready', detailsMs: computeMs });
        return;
      }
      patch({ step: 'loading' });
      const points = await (scope.from === 'map'
        ? vectors.gather(scope.has, scope.molecules, from.limit, () => id !== run.current)
        : vectors.collect(bounds, maxIx, from.limit));
      if (id !== run.current) return;
      if (points.n < MIN_POINTS) {
        throw new Error(points.partly ? 'Too few dots here have fingerprints yet: zoom out a little.' : 'Too few dots in view to group.');
      }
      const loadMs = performance.now() - start;
      const { n, dims, vec, xy } = points;
      patch({ step: 'comparing', working: n });
      const reply = await ask({ id, type: 'groups', n, dims, vec, xy, width }, onProgress);
      if (id !== run.current) return;
      const detailsMs = performance.now() - start;
      patch({ stale: false });
      present(points, reply.groups, reply, from, { loadMs, computeMs: detailsMs - loadMs, details: 'ready', detailsMs });
      onViewChange();
    } catch (e) {
      if (id !== run.current) return;
      console.warn('Grouping failed', e);
      if (shown) {
        setState((s) => ({ ...s, result: s.result && { ...s.result, details: 'missing' } }));
        return;
      }
      drop();
      patch({ ...OFF, error: e instanceof Error ? e.message : String(e) });
    }
  }, [ask, drop, host, interrupt, onViewChange, patch, plot, present]);

  /** Group the dots in view, or the selected groups again after another number of dots was chosen. */
  const showGroups = useCallback(() => {
    const scope = active.current ? current.current?.scope : undefined;
    return group(scope?.from === 'map' ? scope : VIEW);
  }, [group]);

  /** Group only the molecules of some groups of the whole map, wherever they are. */
  const groupPicked = useCallback(
    (has: (rank: number) => boolean, groups: number, molecules: number) => group({ from: 'map', has, groups, molecules }),
    [group]
  );

  /** Group only the molecules of the selected groups on screen. */
  const groupSelected = useCallback(async () => {
    const from = current.current;
    const groups = selected.current;
    if (!from || groups.length === 0) return;
    const of = Int32Array.from(from.group.keys()).filter((i) => groups.includes(from.group[i]));
    await group({ from: 'result', of, groups: groups.length, molecules: of.length });
  }, [group]);

  /** Give up finding groups. */
  const cancel = useCallback(() => {
    drop();
    patch(OFF);
  }, [drop, patch]);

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
          if (data.shares || data.rounds % SHOW_EVERY === 0) {
            patch({ rounds: data.rounds, ...(data.shares && { shares: data.shares }), ...(data.done && { move: 'on' }) });
          }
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
      layer.select([]);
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

  /** Select these groups; they stay standing out. */
  const selectGroups = useCallback(
    (groups: number[]) => {
      selected.current = groups;
      overlay.current?.select(groups);
      patch({ selected: groups });
    },
    [patch]
  );

  /** A click on the map while the groups are shown: select the dot's group too. */
  const clickAt = useCallback(
    (x: number, y: number) => {
      const layer = overlay.current;
      if (!active.current || !layer || layer.moving) return;
      const group = layer.groupOf(layer.hit(x, y));
      if (group >= 0 && !selected.current.includes(group)) selectGroups([...selected.current, group]);
    },
    [selectGroups]
  );

  /** Make one group stand out while its card is under the pointer; -1 clears. */
  const focusGroup = useCallback((group: number) => overlay.current?.focus(group), []);

  useEffect(() => {
    if (state.result) overlay.current?.recolor(state.result.groups.map(({ color }) => groupColor(theme, color)));
  }, [theme, state.result]);

  useEffect(() => overlay.current?.showTrails(trails), [trails]);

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

  return { state, active, setStore, onViewChange, showGroups, groupPicked, groupSelected, cancel, startMoving, stopMoving, moveBack, setGoals, scrub, slider, trails, setTrails, restore, pointAt, clickAt, selectGroups, focusGroup };
}
