/** Finds the groups, and rearranges on request, off the main thread so the map stays responsive. */
import { bySize, describe, findGroups, groupPairs, joinClosest, joinSmall, type Groups } from './groups';
import { GpuArranger } from './gpuArranger';
import { GpuGroups, mutualLinks } from './gpuGroups';
import { GpuSearch } from './gpuNeighbours';
import { cutOut } from './cut';
import { Arranger, BALANCED, moved, neighboursShown, overallShown, pullsFor, type Goals, type Layout, type Stopped } from './layout';
import { EXACT, K, MOST_COMPARED, alone, linksOf, nearest, type Answer, type Links, type Neighbours, type Team } from './neighbours';
import type { HelperReply, HelperRequest } from './neighbours.worker';

/** Time per round at least, so that every round can be seen. */
const ROUND_MS = 30;
/** Rounds after a start or a change of the goals until it stops by itself; more hardly change anything. */
const MAX_ROUNDS = 400;
/** Measure the layout every this many rounds, or less often if that would take more than this share of the time. */
const COUNT_EVERY = 10;
const COUNT_SHARE = 0.2;
/** Helpers that search for neighbours together; some processors are left for the map. */
const HELPERS = Math.min(6, Math.max(1, (navigator.hardwareConcurrency || 4) - 2));
/** Fewer molecules than this are not worth their while. */
const WORTH_HELP = 1000;
/** With more molecules than this the helpers end after a search, as each of them holds all vectors. */
const KEEP_HELP = 20_000;

/** All that is known of the molecules in a view. */
type View = { n: number; dims: number; vec: Int8Array; xy: Float32Array; /** Of the view, in map units. */ width: number };

export type WorkerRequest =
  /** One of these four at a time: end the worker to start another one before the answer. */
  | ({ id: number; type: 'groups' } & View)
  /**
   * A step into a part of the molecules of the last ``groups``, ``details`` or ``outline`` request, given by their numbers there,
   * while all of them are drawn at ``places``; answered with the vectors of the first ``most`` of the part.
   */
  | { id: number; type: 'cut'; part: Int32Array; most: number; places: Float32Array }
  /** Which further molecules belong to the part of the last ``cut`` request? */
  | { id: number; type: 'sort'; n: number; vec: Int8Array }
  /** Only the groups, by pairs of similar molecules that are known already, two and two, each pair once. */
  | { id: number; type: 'pairs'; n: number; pairs: Int32Array; xy: Float32Array }
  /** The rest for the groups of the last ``pairs`` request; answered like ``groups``. */
  | ({ id: number; type: 'details' } & View)
  /**
   * The same for more molecules than can be compared, by the first ``n`` of them, which stand for all: only
   * the typical molecules and the similar groups. After that these ``n`` can be ``cut``, but not moved.
   */
  | { id: number; type: 'outline'; n: number; dims: number; vec: Int8Array }
  /** Rearrange the molecules of the last ``groups`` or ``details`` request, from their places in it or from where it was stopped. */
  | { id: number; type: 'move'; from: Stopped | null; goals: Goals }
  /** Change the goals of the running layout. */
  | { id: number; type: 'weigh'; goals: Goals }
  /** Let the dots settle and send the last ``MoveReply``. */
  | { id: number; type: 'stop' }
  /** Stop without an answer. */
  | { id: number; type: 'cancel' }
  /** The same, and give the graphics card back: the next request may come much later. */
  | { id: number; type: 'rest' };

/**
 * How well the goals are met, from 0 to 1: true neighbours that are also nearest dots, random
 * triples in the right order, and how far the dots typically moved, as a share of the view's width.
 */
export type Shown = { near: number; overall: number; moved: number };

export type GroupsReply = {
  id: number;
  type: 'groups';
  groups: Groups;
  /** ``k`` nearest neighbours of each molecule, closest first. */
  neighbours: Int32Array;
  k: number;
};
export type PairsReply = {
  id: number;
  type: 'pairs';
  /** Group of each molecule; 0 is the largest group. */
  of: Int32Array;
  sizes: number[];
};
/** To a ``cut`` request. */
export type CutReply = { id: number; type: 'cut'; dims: number; vec: Int8Array };
/** To a ``sort`` request: a place for each molecule next to a similar one, NaN for those that do not belong to the part. */
export type SortReply = { id: number; type: 'sort'; places: Float32Array };
/** Sent after every round, and once more when the dots have settled. */
export type MoveReply = {
  id: number;
  type: 'move';
  xy: Float32Array;
  rounds: number;
  done: boolean;
  /** What the places before the first round show, and the layout now; not measured every round. */
  shares: { before: Shown; now: Shown } | null;
};
/** Sent on the way to a ``GroupsReply``: all neighbours are known, the groups come next. */
export type ProgressReply = { id: number; type: 'progress' };
export type WorkerReply = GroupsReply | PairsReply | ProgressReply | CutReply | SortReply | MoveReply | { id: number; type: 'error'; error: string };

let last: {
  n: number;
  dims: number;
  vec: Int8Array;
  start: (goals: Goals, from?: Stopped) => Layout;
  shown: (xy: Float32Array) => Shown;
  /** Places before the first round. */
  home: Float32Array;
  /** Measured when it is needed first. */
  before: Shown | null;
  /** For the part of the last ``cut`` request. */
  sort: ReturnType<typeof cutOut> | null;
  /** Null until the first ``move``. */
  arranger: Layout | null;
  goals: Goals;
} | null = null;
/** The last ``pairs`` request, until its details are known. The pairs of too many molecules are not kept. */
let grouped: { pairs: Int32Array | null; of: Int32Array } | null = null;
let timer = 0;
/** Round in which the layout stops by itself. */
let end = 0;
/** No measuring before this time. */
let countAfter = 0;
/** False once the graphics card has failed. */
let useGpu = true;
const send = (reply: WorkerReply, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(reply, transfer);

let helpers: Worker[] = [];
const team: Team = (step) => {
  if (helpers.length === 0) {
    helpers = Array.from({ length: HELPERS }, () => new Worker(new URL('./neighbours.worker.ts', import.meta.url), { type: 'module' }));
  }
  return Promise.all(
    helpers.map(
      (helper, part) =>
        new Promise<Answer>((resolve, reject) => {
          helper.onmessage = ({ data }: MessageEvent<HelperReply>) =>
            'error' in data ? reject(new Error(data.error)) : resolve(data.answer);
          helper.onerror = (e) => reject(new Error(e.message || 'a helper could not be started'));
          helper.postMessage({ part, parts: helpers.length, step } satisfies HelperRequest);
        })
    )
  );
};

/** False once the browser has refused to start helpers, as some do inside a worker. */
let canHelp = true;
function dismiss() {
  for (const helper of helpers) helper.terminate();
  helpers = [];
}

let search: GpuSearch | null = null;
/** False once the search on the graphics card has failed. */
let canSearch = true;

/** With known ``pairs`` little is left to search, so the graphics card is not needed. */
async function findNeighbours(vec: Int8Array, n: number, dims: number, pairs: Int32Array | null = null): Promise<Neighbours> {
  // For fewer, getting the graphics card ready takes longer than the search.
  if (canSearch && n > EXACT && !pairs) {
    try {
      search ??= new GpuSearch();
      return await search.nearest(vec, n, dims);
    } catch (e) {
      console.warn('Searching without the graphics card', e);
      canSearch = false;
      search?.destroy();
      search = null;
    }
  }
  if (canHelp && n >= WORTH_HELP) {
    try {
      const found = await nearest(vec, n, dims, team, pairs);
      if (n > KEEP_HELP) dismiss();
      return found;
    } catch (e) {
      console.warn('Searching without helpers', e);
      canHelp = false;
      dismiss();
    }
  }
  return nearest(vec, n, dims, alone(), pairs);
}

let grouper: GpuGroups | null = null;
/** False once the grouping on the graphics card has failed. */
let canGroup = true;

/** The group of each molecule, or null when the graphics card cannot find them. */
async function onCard(n: number, links: () => Links): Promise<Int32Array | null> {
  if (canGroup && n > EXACT) {
    try {
      grouper ??= new GpuGroups();
      return await grouper.find(links());
    } catch (e) {
      console.warn('Grouping without the graphics card', e);
      canGroup = false;
      grouper?.destroy();
      grouper = null;
    }
  }
  return null;
}

function report(id: number, xy: Float32Array, done: boolean) {
  const { shown, home } = last!;
  const { rounds } = last!.arranger!;
  const start = performance.now();
  const count = done || (rounds % COUNT_EVERY === 0 && start > countAfter);
  const shares = count ? { before: (last!.before ??= shown(home)), now: shown(xy) } : null;
  if (count) countAfter = performance.now() + (performance.now() - start) / COUNT_SHARE;
  send({ id, type: 'move', xy, rounds, done, shares }, [xy.buffer]);
}

function round(id: number) {
  const arranger = last!.arranger!;
  const start = performance.now();
  const done = arranger.rounds + 1 >= end;
  let places: Float32Array;
  try {
    arranger.advance();
    places = done ? arranger.settled() : arranger.places();
  } catch (e) {
    if (!useGpu) throw e;
    console.warn('Rearranging without the graphics card', e);
    useGpu = false;
    begin();
    return round(id);
  }
  report(id, places, done);
  if (done) return;
  // Always a pause, however short, so that a stop request can get through.
  const pause = Math.max(0, ROUND_MS - (performance.now() - start));
  timer = self.setTimeout(() => void attempt(id, () => round(id)), pause);
}

/** Start the layout. */
function begin(from?: Stopped) {
  last!.arranger?.destroy();
  last!.arranger = null;
  last!.arranger = last!.start(last!.goals, from);
  end = last!.arranger.rounds + MAX_ROUNDS;
}

async function answer(request: WorkerRequest) {
  const { id } = request;
  if (request.type === 'weigh') {
    if (!last?.arranger) return;
    last.goals = request.goals;
    last.arranger.weigh(pullsFor(request.goals));
    end = last.arranger.rounds + MAX_ROUNDS;
    return;
  }
  self.clearTimeout(timer);
  if (request.type === 'pairs') {
    const { n, pairs, xy } = request;
    last?.arranger?.destroy();
    last = null;
    const many = n > MOST_COMPARED;
    const links = linksOf(pairs, n);
    const of = (await onCard(n, () => links)) ?? groupPairs(pairs, n);
    // Of so many no more neighbours will be known.
    if (many) {
      joinSmall(of, (i) => links.to.subarray(links.first[i], links.first[i + 1]), K);
      joinClosest(of, xy, K);
    }
    const sizes = bySize(of);
    grouped = { pairs: many ? null : pairs, of };
    send({ id, type: 'pairs', of, sizes });
  } else if (request.type === 'groups' || request.type === 'details') {
    const { n, dims, vec, xy, width } = request;
    last?.arranger?.destroy();
    last = null;
    const known = request.type === 'details' ? grouped : null;
    grouped = null;
    if (request.type === 'details' && known?.of.length !== n) throw new Error('these molecules were not grouped yet');
    const neighbours = await findNeighbours(vec, n, dims, known?.pairs);
    send({ id, type: 'progress' });
    const overall = overallShown(vec, n, dims);
    const shown = (places: Float32Array) => ({
      near: neighboursShown(neighbours, places),
      overall: overall(places),
      moved: moved(xy, places) / width
    });
    const start = (goals: Goals, from?: Stopped) => {
      if (useGpu) {
        try {
          return new GpuArranger(neighbours, vec, dims, xy, pullsFor(goals), from);
        } catch (e) {
          console.warn('Rearranging without the graphics card', e);
          useGpu = false;
        }
      }
      return new Arranger(neighbours, vec, dims, xy, pullsFor(goals), from);
    };
    last = { n, dims, vec, start, shown, home: xy, before: null, sort: null, arranger: null, goals: BALANCED };
    let groups: Groups;
    if (known) {
      const { index, k } = neighbours;
      joinSmall(known.of, (i) => index.subarray(i * k, (i + 1) * k), k);
      groups = describe(known.of, vec, dims);
    } else {
      const of = await onCard(n, () => mutualLinks(neighbours));
      groups = of ? describe(of, vec, dims) : findGroups(neighbours, vec, dims);
    }
    send({ id, type: 'groups', groups, neighbours: neighbours.index, k: neighbours.k });
  } else if (request.type === 'outline') {
    if (!grouped) throw new Error('these molecules were not grouped yet');
    const { n, dims, vec } = request;
    const groups = describe(grouped.of, vec, dims);
    grouped = null;
    const never = () => {
      throw new Error('too many dots to rearrange');
    };
    last = { n, dims, vec, start: never, shown: never, home: new Float32Array(0), before: null, sort: null, arranger: null, goals: BALANCED };
    send({ id, type: 'groups', groups, neighbours: new Int32Array(0), k: 0 });
  } else if (request.type === 'cancel' || request.type === 'rest') {
    // Gives the memory of the graphics card back.
    last?.arranger?.destroy();
    if (last) last.arranger = null;
    if (request.type === 'cancel') return;
    search?.destroy();
    grouper?.destroy();
    search = grouper = null;
    dismiss();
  } else if (request.type === 'cut') {
    if (!last) throw new Error('these molecules were not grouped yet');
    const { n, dims, vec } = last;
    last.sort = cutOut(vec, n, dims, request.part, request.places);
    const part = request.part.subarray(0, request.most);
    const own = new Int8Array(part.length * dims);
    part.forEach((i, p) => own.set(vec.subarray(i * dims, (i + 1) * dims), p * dims));
    send({ id, type: 'cut', dims, vec: own }, [own.buffer]);
  } else if (request.type === 'sort') {
    if (!last?.sort) throw new Error('no part was chosen yet');
    const places = last.sort(request.vec, request.n);
    send({ id, type: 'sort', places }, [places.buffer]);
  } else {
    if (!last) throw new Error('nothing to rearrange yet');
    if (request.type === 'stop') {
      if (last.arranger) report(id, last.arranger.settled(), true);
      return;
    }
    last.goals = request.goals;
    if (!request.from || !last.arranger) begin(request.from ?? undefined);
    end = last.arranger!.rounds + MAX_ROUNDS;
    round(id);
  }
}

async function attempt(id: number, work: () => void | Promise<void>) {
  try {
    await work();
  } catch (e) {
    send({ id, type: 'error', error: e instanceof Error ? e.message : String(e) });
  }
}

self.onmessage = ({ data }: MessageEvent<WorkerRequest>) => void attempt(data.id, () => answer(data));
