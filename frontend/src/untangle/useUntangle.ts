import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { logMaxRank, rankMultiplier } from '../autoDensity';
import { GROUP_COLORS, type Theme } from '../theme';
import { chooseColors } from './groupColors';
import type { Groups } from './groups';
import { BALANCED, type Goals } from './layout';
import LayoutWorker from './layout.worker?worker';
import type { CutReply, GroupsReply, MoveReply, PairsReply, SortReply, WorkerReply, WorkerRequest } from './layout.worker';
import { MOST_COMPARED } from './neighbours';
import type { Listed, NeighbourStore } from './neighbourStore';
import { UntangleOverlay, flyTo, readMapView, viewOf, type OverlayPoints } from './overlay';
import type { Accept, Bounds, Picked, Points, VectorStore } from './vectorStore';

/**
 * The most that can be chosen on any map. From prepared lists a million works too (15 to 25 s and 2 GB), but then
 * the dots cannot be rearranged: raise this to offer it again on the maps that have lists.
 */
const MOST_OFFERED = 250_000;
/** The user's choices for how many molecules are grouped at once at most, all of them round numbers; a fuller view uses a sample of this size. */
export const LIMITS = [1_000, 10_000, 100_000, 1_000_000]
  .flatMap((ten) => [10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90].map((v) => (v * ten) / 10))
  .filter((limit) => limit >= 2_000 && limit <= MOST_OFFERED);
/** Most molecules that can be grouped at once on a map: many can only be grouped from prepared lists. */
export const mostOn = (lists: NeighbourStore | null) =>
  LIMITS.find((limit) => limit >= Math.max(MOST_COMPARED, lists?.count ?? 0)) ?? LIMITS[LIMITS.length - 1];
/** Of more molecules than can be compared, the first ones stand for all: the typical molecules are chosen from this many. */
const STAND_INS = 50_000;
/** Fewer molecules than this are not grouped. */
export const MIN_POINTS = 30;
/** Vectors of up to this many molecules are fetched before the user asks for them, in views with up to so many dots. */
const AHEAD = 2_000;
const AHEAD_IN_VIEW = 20_000;
/** Wait this long after the last pan or zoom before reacting to the new view. */
const SETTLE_MS = 250;
/** A step can start from fewer dots than ``MIN_POINTS`` when the map has more molecules like them, but not from fewer than this. */
export const MIN_START = 10;
/** With a larger share of the dots in view than this, a step into the view would change little. */
const ALL_IN_VIEW = 0.9;
/** The view moves to the dots of a step this much later, when the panels have the size they need then. */
const PANELS_MS = 100;
/** Rounds between two updates of the round's number in the panel. */
const SHOW_EVERY = 10;

/** A group: how many molecules, the rank of its most typical one (null while that is not known), the number of its colour, and the groups most similar to it. */
export type GroupInfo = { size: number; rank: number | null; color: number; similar: number[] };

/** A step from grouped dots into a part of them, so that every step can be followed by another one. */
type Step = {
  from: 'step';
  parent: Level;
  /** The part, by the numbers of the dots in the parent. */
  part: Int32Array;
  /** Where all dots of the parent are drawn as the step begins. */
  places: Float32Array;
  /** These are their places on the map. */
  inPlace: boolean;
  /** Numbers of the colours of the groups that were selected; none when the part is what was in view. */
  colors: number[];
  /** The view then. */
  bounds: Bounds;
  /** What is known already of further molecules, by their ranks: that they belong to the part, or not, with their places on the map. */
  fit: Set<number>;
  refused: Map<number, [number, number]>;
};
/** What is grouped: the dots in view, all molecules of some groups of the whole map, or a part of the dots shown. */
type Scope = { from: 'view' } | { from: 'map'; has: (rank: number) => boolean; colors: number[]; molecules: number } | Step;
const VIEW: Scope = { from: 'view' };
/** One of the steps that led to what is shown: into the view, or into groups with these colours. */
export type PathStep = { colors: number[]; molecules: number };
/** What the dots on screen were picked by; the view is that at the time. */
type Origin = { bounds: Bounds; maxIx: number | null; budget: number; limit: number; scope: Scope };

/** Molecules that were grouped together. */
type Level = Origin & {
  /** It has their vectors. Null when it had to be ended. */
  worker: Worker | null;
  /** With their places on the map. */
  points: Points | Listed;
  /** It has the vectors of this many of them, the first ones. */
  known: number;
  /** So many of them were already among the dots of the step before. */
  own: number;
  /** The map has no more molecules of this kind. */
  full: boolean;
  /** Where the dots were when they were grouped, and whether that is on the map. */
  home: Float32Array;
  inPlace: boolean;
  group: Int32Array;
  /** Number of each group's colour. */
  colors: number[];
  drawn: Omit<OverlayPoints, 'from' | 'to' | 'colors'>;
  /** How it was left for the next step. */
  left: { to: Float32Array; t: number; state: Partial<UntangleState> } | null;
};

export type UntangleState = {
  /** This map has vectors. */
  available: boolean;
  phase: 'off' | 'working' | 'on' | 'returning';
  /** What is being done while ``working``. */
  step: 'lists' | 'loading' | 'comparing' | 'grouping';
  /** Molecules being grouped, once they are loaded. */
  working: number;
  /** Steps from the map to what is shown; none for the map itself. */
  path: PathStep[];
  /** The view on the map has moved on since it was grouped. */
  stale: boolean;
  /** Another number of dots is asked for than was grouped. */
  relimit: boolean;
  /** Dots in view, when that is only a part of those shown and can be grouped in a further step. */
  part: number | null;
  error: string | null;
  result: {
    shown: number;
    /** Only the molecules of groups the user selected on the map, wherever they are: how many groups and molecules that were. */
    selection: { groups: number; molecules: number } | null;
    /** In a further step: how many molecules were chosen for it, and how many of those shown are from there. The others were added from the map. */
    chosen: number;
    own: number;
    /** There are no more molecules of this kind on the map, so a further step cannot add any. */
    full: boolean;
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
     * molecules, the similar groups and the way to rearrange the dots are missing. So many dots that
     * they cannot be compared have a ``sketch``: the typical molecules and similar groups of a sample.
     */
    details: 'loading' | 'ready' | 'sketch' | 'missing';
    /** Until they were ready, from the start. */
    detailsMs: number;
  } | null;
  /** Groups the user selected, in this order. */
  selected: number[];
  /** The user wants the dots rearranged, in this step and the next ones. */
  arrange: boolean;
  /** Rearranged so that similar molecules sit together. */
  move: 'off' | 'running' | 'settling' | 'on';
  /** Rounds of the layout done so far. */
  rounds: number;
  /** How much each goal matters when the dots move. */
  goals: Goals;
  /** How well the dots met the goals before they were rearranged, and now. */
  shares: MoveReply['shares'];
  /** How the share of similar molecules side by side has changed: after how many rounds it was how high. */
  course: { rounds: number; near: number }[];
};

export type GroupedPoint = { rank: number; x: number; y: number };

const IDLE: UntangleState = {
  available: false,
  phase: 'off',
  step: 'loading',
  working: 0,
  path: [],
  stale: false,
  relimit: false,
  part: null,
  error: null,
  result: null,
  selected: [],
  arrange: false,
  move: 'off',
  rounds: 0,
  goals: BALANCED,
  shares: null,
  course: []
};
const OFF: Partial<UntangleState> = {
  phase: 'off',
  path: [],
  stale: false,
  relimit: false,
  part: null,
  result: null,
  selected: [],
  move: 'off',
  shares: null,
  course: []
};

const area = (b: Bounds) => (b.x[1] - b.x[0]) * (b.y[1] - b.y[0]);
function shared(a: Bounds, b: Bounds): number {
  const w = Math.min(a.x[1], b.x[1]) - Math.max(a.x[0], b.x[0]);
  const h = Math.min(a.y[1], b.y[1]) - Math.max(a.y[0], b.y[0]);
  return w > 0 && h > 0 ? w * h : 0;
}

const isIn = ({ x, y }: Bounds, places: Float32Array, i: number) =>
  places[2 * i] >= x[0] && places[2 * i] <= x[1] && places[2 * i + 1] >= y[0] && places[2 * i + 1] <= y[1];

/** The rows ``of`` a list with ``width`` numbers in each. */
function pick<T extends Float32Array | Int8Array | Uint32Array>(list: T, width: number, of: ArrayLike<number>): T {
  const out = new (list.constructor as new (length: number) => T)(of.length * width);
  for (let p = 0; p < of.length; p++) out.set(list.subarray(of[p] * width, (of[p] + 1) * width), p * width);
  return out;
}
/** One list after the other. */
function append<T extends Float32Array | Int8Array | Uint32Array>(one: T, other: T): T {
  const out = new (one.constructor as new (length: number) => T)(one.length + other.length);
  out.set(one);
  out.set(other, one.length);
  return out;
}

/** Only what is in view can be grouped from prepared lists, all else needs the vectors. */
const allowed = ({ from }: Scope, limit: number) => (from === 'view' ? limit : Math.min(limit, MOST_COMPARED));

/** The step before, if there was one. */
const parentOf = ({ scope }: Origin) => (scope.from === 'step' ? scope.parent : null);
/** An error with a message that is written for the user. */
class Told extends Error {}

/** All levels from the first groups to this one. */
function chainOf(level: Level): Level[] {
  const chain = [level];
  for (let up = parentOf(level); up; up = parentOf(up)) chain.unshift(up);
  return chain;
}
const pathOf = (level: Level): PathStep[] =>
  chainOf(level).map(({ scope, points }) => ({ colors: scope.from === 'view' ? [] : scope.colors, molecules: points.n }));

export function groupColor(theme: Theme, number: number): string {
  return GROUP_COLORS[theme][number % GROUP_COLORS[theme].length];
}

/**
 * Shows which molecules in view are really similar. The dots stay where they
 * are and are coloured by group; rearranging them is optional. What is shown then
 * is a level of its own, and a part of it can be grouped and rearranged again, from
 * where the dots are, as often as there are enough molecules.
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
  /** The worker that is finding groups. It would not hear a request to stop. */
  const pending = useRef<Worker | null>(null);
  /** A worker that is not needed now, kept as it is ready to start. */
  const spare = useRef<Worker | null>(null);
  /** Goes up whenever running work should be dropped. */
  const run = useRef(0);
  /** What is shown; the steps that led there hang on it. */
  const current = useRef<Level | null>(null);
  const selected = useRef<number[]>([]);
  const settle = useRef<number | undefined>(undefined);
  /** Slider that shows the place in the movement; set directly, not through React, as it changes every frame. */
  const slider = useRef<HTMLInputElement>(null);
  const goals = useRef<Goals>(IDLE.goals);
  /** The user has asked to rearrange, which then also goes for the next steps. */
  const together = useRef(false);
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
  const stateRef = useRef(state);
  stateRef.current = state;

  const patch = useCallback((next: Partial<UntangleState>) => setState((s) => ({ ...s, ...next })), []);

  /** A worker to find groups with. It counts as busy until ``pending`` is cleared. */
  const hire = useCallback(() => {
    const w = (pending.current = spare.current ?? new LayoutWorker());
    spare.current = null;
    return w;
  }, []);

  const dismiss = useCallback((w: Worker | null) => {
    if (!w) return;
    if (spare.current) return w.terminate();
    w.postMessage({ id: run.current, type: 'rest' } satisfies WorkerRequest);
    spare.current = w;
  }, []);

  /** Give up what is being computed. */
  const interrupt = useCallback(() => {
    const w = pending.current;
    if (!w) return;
    pending.current = null;
    w.terminate();
    if (current.current?.worker !== w) return;
    // Only the groups on screen are known, and no more will be.
    current.current.worker = null;
    setState((s) => ({ ...s, result: s.result && { ...s.result, details: 'missing' } }));
  }, []);

  const drop = useCallback(() => {
    run.current++;
    interrupt();
    active.current = false;
    for (let level = current.current; level; level = parentOf(level)) dismiss(level.worker);
    current.current = null;
    selected.current = [];
    overlay.current?.destroy();
    overlay.current = null;
    host.current?.removeAttribute('data-untangled');
  }, [dismiss, host, interrupt]);

  /** Call when a map is loaded (or gone: null). */
  const setStore = useCallback(
    (next: VectorStore | null, nextLists: NeighbourStore | null = null) => {
      drop();
      store.current = next;
      lists.current = nextLists;
      setState({ ...IDLE, available: next !== null, goals: goals.current, arrange: together.current });
    },
    [drop]
  );

  const ask = useCallback(
    <Request extends WorkerRequest & { type: 'groups' | 'pairs' | 'details' | 'outline' | 'cut' | 'sort' }>(
      w: Worker,
      request: Request,
      onProgress?: () => void
    ) => {
      type Replies = { groups: GroupsReply; details: GroupsReply; outline: GroupsReply; pairs: PairsReply; cut: CutReply; sort: SortReply };
      type Reply = Replies[Request['type']];
      return new Promise<Reply>((resolve, reject) => {
        const onMessage = ({ data }: MessageEvent<WorkerReply>) => {
          if (data.id !== request.id) return;
          if (data.type === 'progress') return onProgress?.();
          w.removeEventListener('message', onMessage);
          if (pending.current === w) pending.current = null;
          if (data.type === 'error') reject(new Error(data.error));
          else resolve(data as Reply);
        };
        w.addEventListener('message', onMessage);
        // The vectors and pairs of many molecules are large, and only the worker needs them.
        w.postMessage(request, 'vec' in request ? [request.vec.buffer] : 'pairs' in request ? [request.pairs.buffer] : []);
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
      /** The dots are at their places on the map, so when the view changes the map has others to group. */
      const byView = from?.scope.from === 'view' && stateRef.current.move === 'off';
      const stale =
        from !== null &&
        byView &&
        (shared(view.bounds, from.bounds) < 0.75 * area(view.bounds) ||
          // Zoomed in, and there are more molecules here than were grouped.
          (!from.points.whole && area(view.bounds) < 0.4 * area(from.bounds)) ||
          // The map now draws other dots than were grouped.
          (budget !== from.budget && store.current.estimate(view.bounds) > Math.min(budget, from.budget)));
      const limit = from ? allowed(from.scope, limitRef.current) : 0;
      const relimit = from !== null && limit !== from.limit && (limit < from.points.n || !from.points.complete);
      let part: number | null = null;
      if (from && !byView && overlay.current) {
        const places = overlay.current.places();
        part = 0;
        for (let i = 0; i < from.points.n; i++) part += Number(isIn(view.bounds, places, i));
        if (part > ALL_IN_VIEW * from.points.n) part = null;
      }
      patch({ stale, relimit, part, error: null }); // an error was about the earlier view
      if (from && !byView) return;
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
  useEffect(onViewChange, [budget, limit, inView, loading, state.move, state.path, onViewChange]);

  /** Draw a level, at the place ``t`` in the movement ``to`` where its dots were rearranged. */
  const draw = useCallback(
    (level: Level, to = level.home, t = 0) => {
      const el = host.current!;
      current.current = level;
      overlay.current ??= new UntangleOverlay(
        el,
        () => readMapView(plot.current),
        () => diameterRef.current(),
        (t) => {
          if (!slider.current) return;
          slider.current.value = String(t);
          slider.current.style.setProperty('--fill', String(t));
        }
      );
      overlay.current.select(selected.current);
      overlay.current.showTrails(trailsRef.current);
      overlay.current.show(
        { ...level.drawn, from: level.home, to, colors: level.colors.map((c) => groupColor(themeRef.current, c)) },
        t
      );
      // The map behind the dots helps only as long as they are on it.
      el.setAttribute('data-untangled', !level.inPlace ? 'apart' : to === level.home ? 'groups' : 'moved');
      active.current = true;
    },
    [host, plot]
  );

  /** Show new groups, with the details that are known. */
  const present = useCallback(
    (
      made: Pick<Level, 'worker' | 'points' | 'known' | 'own' | 'full' | 'home' | 'inPlace'> & Origin,
      groups: Omit<Groups, 'typical'> & { typical: number[] | null },
      { neighbours, k }: Pick<GroupsReply, 'neighbours' | 'k'>,
      times: Pick<NonNullable<UntangleState['result']>, 'loadMs' | 'computeMs' | 'details' | 'detailsMs'>
    ) => {
      const { points, scope } = made;
      const old = current.current;
      /** A step into the level on screen, not other groups in its place. */
      const deeper = old !== null && parentOf(made) === old;
      const groupBefore = new Map<number, number>();
      if (old && old.points !== points) old.points.rank.forEach((rank, i) => groupBefore.set(rank, old.group[i]));
      /** Earlier group of a molecule, or -1. */
      const before = (i: number) => (old?.points === points ? old.group[i] : (groupBefore.get(points.rank[i]) ?? -1));
      const colors = chooseColors(groups, (i) => old?.colors[before(i)] ?? mapColorRef.current(points.rank[i]));

      if (deeper) {
        const { result, selected: groupsLeft, move, rounds, shares, course } = stateRef.current;
        const state = { result, selected: groupsLeft, move, rounds, shares, course };
        old.left = { ...overlay.current!.halt(), state };
        old.worker?.postMessage({ id: run.current, type: 'rest' } satisfies WorkerRequest);
        selected.current = []; // they are taken apart now
      } else {
        // Follow the selected groups: each is now the group that most of its molecules still shown are in.
        const count = selected.current.map(() => new Array<number>(groups.sizes.length).fill(0));
        for (let i = 0; count.length > 0 && i < points.n; i++) {
          const s = selected.current.indexOf(before(i));
          if (s >= 0) count[s][groups.of[i]]++;
        }
        const now = count.map((of) => {
          const most = Math.max(...of);
          return 2 * most > of.reduce((a, b) => a + b, 0) ? of.indexOf(most) : -1;
        });
        selected.current = [...new Set(now)].filter((group) => group >= 0);
        if (old && old.worker !== made.worker) dismiss(old.worker);
      }

      const logMax = logMaxRank(maxRank.current ?? 2);
      const level: Level = {
        ...made,
        group: groups.of,
        colors,
        drawn: {
          sizes: Float32Array.from(points.rank, (rank) => rankMultiplier(rank, logMax)),
          group: groups.of,
          similar: groups.similar,
          neighbours,
          k
        },
        left: null
      };
      draw(level);
      patch({
        phase: 'on',
        path: pathOf(level),
        stale: false,
        relimit: false,
        part: null,
        move: 'off',
        shares: null,
        course: [],
        selected: selected.current,
        result: {
          shown: points.n,
          selection: scope.from === 'map' ? { groups: scope.colors.length, molecules: scope.molecules } : null,
          chosen: scope.from === 'step' ? scope.part.length : points.n,
          own: made.own,
          complete: points.complete,
          whole: points.whole,
          top: points.top,
          full: level.full,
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
    [dismiss, draw, maxRank, patch]
  );

  /** Stop the dots where they are; the layout can go on from there. */
  const pause = useCallback(() => {
    const { move } = stateRef.current;
    if (move === 'off' || !current.current) return;
    current.current.worker?.postMessage({ id: run.current, type: 'cancel' } satisfies WorkerRequest);
    overlay.current?.halt();
    patch({ move: 'on' });
  }, [patch]);

  /**
   * Rearrange the grouped molecules so similar ones sit together, live until ``stopMoving``
   * or the layout's own end, from their places at the start or from where they are.
   */
  const startMoving = useCallback(
    (from: 'start' | 'here') => {
      const w = current.current?.worker;
      if (!overlay.current || !active.current || !w) return;
      const id = ++run.current;
      const onMessage = ({ data }: MessageEvent<WorkerReply>) => {
        if (id !== run.current) w.removeEventListener('message', onMessage);
        if (id !== run.current || data.id !== id) return;
        if (data.type === 'error') {
          w.removeEventListener('message', onMessage);
          console.warn('Rearranging failed', data.error);
          void overlay.current?.moveTo(0);
          together.current = false;
          patch({ arrange: false, move: 'off', shares: null, course: [], error: `Arranging failed (${data.error}). Switch it on to try again.` });
        } else if (data.type === 'move') {
          overlay.current?.follow(data.xy, data.done);
          if (data.done) w.removeEventListener('message', onMessage);
          // Not on every round: each change draws the whole page again.
          if (data.shares || data.rounds % SHOW_EVERY === 0) {
            const { rounds, shares, done } = data;
            setState((s) => ({
              ...s,
              rounds,
              ...(shares && {
                shares,
                course: [...(s.course.length ? s.course : [{ rounds: 0, near: shares.before.near }]), { rounds, near: shares.now.near }]
              }),
              ...(done && { move: 'on' })
            }));
          }
        }
      };
      w.addEventListener('message', onMessage);
      const stopped = from === 'here' ? { places: overlay.current.places(), rounds: stateRef.current.rounds } : null;
      w.postMessage({ id, type: 'move', from: stopped, goals: goals.current } satisfies WorkerRequest);
      together.current = true;
      if (current.current!.inPlace) host.current?.setAttribute('data-untangled', 'moved');
      patch({ arrange: true, move: 'running', error: null, ...(from === 'start' && { rounds: 0, shares: null, course: [] }) });
    },
    [host, patch]
  );

  /**
   * Which of the molecules found belong to the part that a step is about, and where they start: it asks
   * the same of every step on the way from the map, as each knows only molecules that passed the one before.
   * They remember the answers.
   */
  const belong = useCallback(
    async (step: Step, id: number, { n, rank, xy, dims, vec }: Parameters<Accept>[0]) => {
      const steps = [step];
      for (let { scope } = step.parent; scope.from === 'step'; scope = scope.parent.scope) steps.unshift(scope);
      const { scope, bounds } = steps[0].parent;
      let left = Array.from({ length: n }, (_, i) => i).filter((i) => (scope.from === 'map' ? scope.has(rank[i]) : isIn(bounds, xy, i)));
      let places: Float32Array = new Float32Array(0);
      for (const { parent, inPlace, colors, bounds, fit, refused } of steps) {
        const last = parent === step.parent;
        // Only the last one says where they start.
        const open = last ? left : left.filter((i) => !fit.has(rank[i]));
        if (open.length === 0) continue;
        places = pick(xy, 2, open);
        let fits = (at: number) => isIn(bounds, places, at);
        if (!inPlace || colors.length > 0) {
          if (!parent.worker) throw new Told('The step before is no longer there.');
          const next = (await ask(parent.worker, { id, type: 'sort', n: open.length, vec: pick(vec, dims, open) })).places;
          fits = (at) => !Number.isNaN(next[2 * at]);
          if (!inPlace) places = next;
        }
        const kept = Array.from(open.keys()).filter((at) => {
          const i = open[at];
          if (fits(at)) fit.add(rank[i]);
          else refused.set(rank[i], [xy[2 * i], xy[2 * i + 1]]);
          return fit.has(rank[i]);
        });
        left = last ? kept.map((at) => open[at]) : left.filter((i) => fit.has(rank[i]));
        places = pick(places, 2, kept);
      }
      const out = new Float32Array(2 * n).fill(NaN);
      left.forEach((i, at) => out.set(places.subarray(2 * at, 2 * at + 2), 2 * i));
      return out;
    },
    [ask]
  );

  /** The molecules a step starts with: those of its part, and more like them when the map has some and the limit allows. */
  const gatherStep = useCallback(
    async (step: Step, vectors: VectorStore, limit: number, id: number): Promise<{ points: Picked; own: number; home: Float32Array }> => {
      const { parent, part, places } = step;
      if (!parent.worker) throw new Told('What these molecules look like is not known.');
      const stopped = () => id !== run.current;
      const { rank, xy } = parent.points;
      /** The worker has the vectors of only some of them, which can tell all the same what else belongs to the part. */
      const sketched = 'links' in parent.points && parent.known < parent.points.n ? parent.points : null;
      const seen = sketched ? part.filter((i) => i < parent.known) : part;
      const cut =
        seen.length > 0
          ? await ask(parent.worker, { id, type: 'cut', part: seen, most: sketched ? 0 : limit, places: places.subarray(0, 2 * parent.known) })
          : null;
      let own = part.subarray(0, limit);
      let { dims, vec } = cut ?? { dims: 0, vec: new Int8Array(0) };
      if (sketched) {
        // The last few of them would take most of the time, as they are scattered over many files.
        const found = await vectors.vectorsOfMost(pick(sketched.ix, 1, own), pick(xy, 2, own));
        own = found.at.map((a) => own[a]);
        ({ dims, vec } = found);
      }
      const points = { n: own.length, dims, vec, rank: pick(rank, 1, own), xy: pick(xy, 2, own), top: false, partly: false };
      const home = pick(places, 2, own);
      const all = part.length <= limit;
      if (parent.full || part.length >= limit || !cut) {
        // Without a ``cut`` nothing can be added in later steps either.
        const full = all && (parent.full || !cut);
        return { points: { ...points, complete: full, whole: full }, own: own.length, home };
      }
      const wanted = new Uint8Array(parent.points.n);
      for (const i of part) wanted[i] = 1;
      const refused = new Map(step.refused);
      for (let up = parent.scope; up.from === 'step'; up = up.parent.scope) up.refused.forEach((at, rank) => refused.set(rank, at));
      const more = await vectors.more({ rank, xy, wanted, refused }, (found) => belong(step, id, found), limit - own.length, stopped);
      return {
        points: {
          ...more,
          n: own.length + more.n,
          vec: append(vec, more.vec),
          rank: append(points.rank, more.rank),
          xy: append(points.xy, more.xy)
        },
        own: own.length,
        home: append(home, more.places)
      };
    },
    [ask, belong]
  );

  /** Colour the molecules of the ``scope`` by group, in place: those now in view, or in the view ``at`` an earlier time. */
  const group = useCallback(async (scope: Scope, at?: Pick<Origin, 'bounds' | 'maxIx'>) => {
    const view = readMapView(plot.current);
    const vectors = store.current;
    if (!view || !host.current || !vectors) return;
    pause();
    const id = ++run.current;
    interrupt(); // details of the last view may still be on their way
    const { bounds } = at ?? view;
    const maxIx = at ? at.maxIx : exactRef.current ? null : view.maxIx;
    const from: Origin = { bounds, maxIx, budget: budgetRef.current, limit: allowed(scope, limitRef.current), scope };
    const near = scope.from === 'view' ? lists.current : null;
    patch({ phase: 'working', step: near ? 'lists' : 'loading', error: null, ...(scope.from === 'step' && !at && { stale: false }) });
    /** The groups are on screen, and only details are missing. */
    let shown = false;
    /** Rearrange these too, if the user has asked for that before. */
    const goOn = () => {
      if (together.current) startMoving('start');
      else onViewChange(); // the view may have moved while this was computed
    };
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
        const worker = hire();
        /** Too many to compare: a sample of them has to do. */
        const known = n > MOST_COMPARED ? STAND_INS : n;
        const made = { ...from, worker, points: listed, known, own: n, full: listed.whole, home: xy, inPlace: true };
        const { of, sizes } = await ask(worker, { id, type: 'pairs', n, pairs, xy });
        if (id !== run.current) return;
        pending.current = worker; // it goes on with the details
        const times = { loadMs, computeMs: performance.now() - start - loadMs };
        const nothing = { neighbours: new Int32Array(0), k: 0 };
        present(made, { of, sizes, typical: null, similar: [] }, nothing, { ...times, details: 'loading', detailsMs: 0 });
        shown = true;
        onViewChange();
        const { dims, vec } = await vectors.vectorsOf(bounds, ix.subarray(0, known));
        if (id !== run.current) return;
        const reply =
          known < n
            ? await ask(worker, { id, type: 'outline', n: known, dims, vec })
            : await ask(worker, { id, type: 'details', n, dims, vec, xy, width: bounds.x[1] - bounds.x[0] });
        if (id !== run.current) return;
        const details = known < n ? 'sketch' : 'ready';
        present(made, reply.groups, reply, { ...times, details, detailsMs: performance.now() - start });
        if (details === 'ready') goOn();
        else onViewChange();
        return;
      }
      patch({ step: 'loading' });
      let found: { points: Picked; own: number; home: Float32Array };
      if (scope.from === 'step') {
        found = await gatherStep(scope, vectors, from.limit, id);
      } else {
        const points = await (scope.from === 'map'
          ? vectors.gather(scope.has, scope.molecules, from.limit, () => id !== run.current)
          : vectors.collect(bounds, maxIx, Math.min(from.limit, MOST_COMPARED)));
        found = { points, own: points.n, home: points.xy };
      }
      if (id !== run.current) return;
      const { points, own, home } = found;
      if (points.n < MIN_POINTS) {
        if (scope.from === 'step') throw new Told('There are too few molecules here for another step.');
        throw new Told(points.partly ? 'Too few dots here have fingerprints yet: zoom out a little.' : 'Too few dots in view to group.');
      }
      const loadMs = performance.now() - start;
      const { n, dims, vec, ...rest } = points;
      patch({ step: 'comparing', working: n });
      /** Selected groups can be anywhere, and small. */
      const aim = () => (scope.from === 'step' && scope.colors.length > 0 && host.current ? viewOf(plot.current, host.current, home) : null);
      const { x } = aim() ?? bounds;
      const worker = hire();
      const onProgress = () => {
        if (id === run.current) patch({ step: 'grouping' });
      };
      const reply = await ask(worker, { id, type: 'groups', n, dims, vec, xy: home, width: x[1] - x[0] }, onProgress);
      if (id !== run.current) return;
      const detailsMs = performance.now() - start;
      present(
        {
          ...from,
          worker,
          points: { n, ...rest },
          known: n,
          own,
          // Of selected groups of the map, those that were not found are too far off to look for.
          full: scope.from === 'view' ? points.whole : points.complete,
          home,
          inPlace: scope.from !== 'step' || scope.inPlace
        },
        reply.groups,
        reply,
        { loadMs, computeMs: detailsMs - loadMs, details: 'ready', detailsMs }
      );
      const level = current.current;
      window.setTimeout(() => {
        const to = level === current.current && active.current && aim();
        if (to) flyTo(plot.current, to);
      }, PANELS_MS);
      goOn();
    } catch (e) {
      if (id !== run.current) return;
      console.warn('Grouping failed', e);
      interrupt();
      if (shown) {
        setState((s) => ({ ...s, result: s.result && { ...s.result, details: 'missing' } }));
        return;
      }
      const error =
        e instanceof Told ? e.message : `Finding groups failed (${e instanceof Error ? e.message : e}). Check your connection and try again.`;
      if (current.current) return patch({ phase: 'on', error });
      drop();
      patch({ ...OFF, error });
    }
  }, [ask, drop, gatherStep, hire, host, interrupt, onViewChange, patch, pause, plot, present, startMoving]);

  /** Group the dots in view, or what is shown again when only another number of dots was chosen. */
  const showGroups = useCallback(() => {
    const from = active.current ? current.current : null;
    if (!from || (from.scope.from === 'view' && stateRef.current.move === 'off')) return group(VIEW);
    return group(from.scope, from);
  }, [group]);

  /** Group only the molecules of some groups of the whole map, wherever they are. */
  const groupPicked = useCallback(
    (has: (rank: number) => boolean, colors: number[], molecules: number) => group({ from: 'map', has, colors, molecules }),
    [group]
  );

  /** One step further, from where the dots are now: group only those of the selected groups, or only those in view. */
  const groupPart = useCallback(
    async (by: 'selected' | 'view') => {
      const parent = current.current;
      const view = readMapView(plot.current);
      if (!parent || !view || !overlay.current) return;
      pause();
      const places = overlay.current.places();
      const inPlace = parent.inPlace && places.every((v, a) => v === parent.home[a]);
      const { bounds } = view;
      const groups = new Set(selected.current);
      const part = Int32Array.from(parent.group.keys()).filter((i) =>
        by === 'selected' ? groups.has(parent.group[i]) : isIn(bounds, places, i)
      );
      const colors = by === 'selected' ? selected.current.map((g) => parent.colors[g]) : [];
      const step = { parent, part, places, inPlace, colors, bounds };
      await group({ from: 'step', ...step, fit: new Set(), refused: new Map() });
    },
    [group, pause, plot]
  );

  /** Give up finding groups; what was shown before stays. */
  const cancel = useCallback(() => {
    if (!current.current) {
      drop();
      return patch(OFF);
    }
    run.current++;
    interrupt();
    patch({ phase: 'on' });
    onViewChange();
  }, [drop, interrupt, onViewChange, patch]);

  /** Stop the running layout; the dots settle first. */
  const stopMoving = useCallback(() => {
    current.current?.worker?.postMessage({ id: run.current, type: 'stop' } satisfies WorkerRequest);
    patch({ move: 'settling' });
  }, [patch]);

  /** Put the dots back to where they were before they were rearranged. */
  const moveBack = useCallback(() => {
    const level = current.current;
    const id = ++run.current;
    level?.worker?.postMessage({ id, type: 'cancel' } satisfies WorkerRequest);
    if (level?.inPlace) host.current?.setAttribute('data-untangled', 'groups');
    together.current = false;
    patch({ arrange: false, move: 'off', shares: null, course: [] });
    void overlay.current?.moveTo(0);
  }, [host, patch]);

  /** Rearrange the dots or put them back; without groups yet, it goes for those to come. */
  const setArrange = useCallback(
    (on: boolean) => {
      together.current = on;
      patch({ arrange: on });
      const { result, move } = stateRef.current;
      if (!on && move !== 'off') moveBack();
      if (on && move === 'off' && result?.details === 'ready') startMoving('start');
    },
    [moveBack, patch, startMoving]
  );

  /** Change how much each goal matters. Dots that have moved go on from where they are, also after a stop. */
  const setGoals = useCallback(
    (next: Goals) => {
      goals.current = next;
      patch({ goals: next });
      if (state.move === 'off') return;
      if (state.move !== 'running') startMoving('here');
      current.current?.worker?.postMessage({ id: run.current, type: 'weigh', goals: next } satisfies WorkerRequest);
    },
    [patch, startMoving, state.move]
  );

  /** Back to the map, from any step. */
  const restore = useCallback(async () => {
    const level = current.current;
    const layer = overlay.current;
    const id = ++run.current;
    interrupt();
    active.current = false;
    if (level && layer) {
      patch({ phase: 'returning', path: [] });
      level.worker?.postMessage({ id, type: 'cancel' } satisfies WorkerRequest);
      const [root] = chainOf(level);
      selected.current = [];
      const { move } = stateRef.current;
      if (move !== 'off' || !level.inPlace) {
        const places = layer.places();
        draw({ ...level, home: level.points.xy, inPlace: true }, places, 1);
        active.current = false;
        host.current?.removeAttribute('data-untangled');
        // Where the last steps were looked at means nothing on the map.
        if (root !== level) flyTo(plot.current, root.bounds);
        await layer.moveTo(0);
      } else {
        host.current?.removeAttribute('data-untangled');
        layer.highlight(-1);
        layer.focus(-1);
        layer.select([]);
      }
      if (id !== run.current) return;
      await layer.fadeOut();
      if (id !== run.current) return;
    }
    drop();
    patch(OFF);
  }, [draw, drop, host, interrupt, patch, plot]);

  /** Go back to an earlier step, by the number of steps that led to it: everything is as it was left. 0 is the map. */
  const goTo = useCallback(async (depth: number) => {
    const level = current.current;
    const layer = overlay.current;
    const chain = level ? chainOf(level) : [];
    const target = chain[depth - 1];
    if (!level || !target?.left || !layer) return restore();
    const next = chain[depth];
    const id = ++run.current;
    interrupt();
    active.current = false;
    patch({ phase: 'returning' });
    level.worker?.postMessage({ id, type: 'cancel' } satisfies WorkerRequest);
    layer.halt();
    flyTo(plot.current, next.bounds);
    // The dots of the last step go back to where it began, which is where they are in the one before.
    if (next !== level) await layer.fadeOut();
    else if (stateRef.current.move !== 'off') await layer.moveTo(0);
    if (id !== run.current) return;
    const { to, t, state } = target.left;
    for (const { worker } of chain.slice(depth)) dismiss(worker);
    selected.current = state.selected ?? [];
    together.current = state.move !== 'off';
    draw(target, state.move === 'off' ? target.home : to, t);
    patch({ ...state, phase: 'on', path: pathOf(target), arrange: together.current, stale: false, relimit: false, part: null, error: null });
    onViewChange();
  }, [dismiss, draw, interrupt, onViewChange, patch, plot, restore]);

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

  /** Go to any place in the movement, from 0 (before) to 1 (together). */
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

  /** Group of the molecule with this rank, or -1. */
  const groupWith = useCallback((rank: number) => current.current?.group[current.current.points.rank.indexOf(rank)] ?? -1, []);

  /** Make one group stand out while its card is under the pointer; -1 clears. */
  const focusGroup = useCallback((group: number) => overlay.current?.focus(group), []);

  useEffect(() => {
    if (state.result) overlay.current?.recolor(state.result.groups.map(({ color }) => groupColor(theme, color)));
  }, [theme, state.result]);

  useEffect(() => overlay.current?.showTrails(trails), [trails]);

  useEffect(() => {
    if (state.phase !== 'on') return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') void goTo(stateRef.current.path.length - 1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [state.phase, goTo]);

  useEffect(
    () => () => {
      window.clearTimeout(settle.current);
      drop();
      spare.current?.terminate();
      spare.current = null;
    },
    [drop]
  );

  return { state, active, setStore, onViewChange, showGroups, groupPicked, groupPart, cancel, startMoving, stopMoving, setArrange, setGoals, scrub, slider, trails, setTrails, goTo, pointAt, clickAt, selectGroups, focusGroup, groupWith };
}
