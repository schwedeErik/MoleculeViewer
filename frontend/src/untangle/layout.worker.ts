/** Finds the groups, and rearranges on request, off the main thread so the map stays responsive. */
import { describe, findGroups, type Groups } from './groups';
import { GpuArranger } from './gpuArranger';
import { GpuGroups } from './gpuGroups';
import { GpuSearch } from './gpuNeighbours';
import { Arranger, BALANCED, moved, neighboursShown, overallShown, pullsFor, type Goals, type Layout } from './layout';
import { EXACT, alone, nearest, type Answer, type Neighbours, type Team } from './neighbours';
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

export type WorkerRequest =
  /** One at a time: end the worker to start another one before the answer. */
  | { id: number; type: 'groups'; n: number; dims: number; vec: Int8Array; xy: Float32Array; /** Of the view, in map units. */ width: number }
  /** Rearrange the molecules of the last ``groups`` request, from the map or from where it was stopped. */
  | { id: number; type: 'move'; from: 'map' | 'here'; goals: Goals }
  /** Change the goals of the running layout. */
  | { id: number; type: 'weigh'; goals: Goals }
  /** Let the dots settle and send the last ``MoveReply``. */
  | { id: number; type: 'stop' }
  /** Stop without an answer. */
  | { id: number; type: 'cancel' };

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
/** Sent after every round, and once more when the dots have settled. */
export type MoveReply = {
  id: number;
  type: 'move';
  xy: Float32Array;
  rounds: number;
  done: boolean;
  /** What the map shows, and the layout now; not measured every round. */
  shares: { map: Shown; now: Shown } | null;
};
/** Sent on the way to a ``GroupsReply``: all neighbours are known, the groups come next. */
export type ProgressReply = { id: number; type: 'progress' };
export type WorkerReply = GroupsReply | ProgressReply | MoveReply | { id: number; type: 'error'; error: string };

let last: {
  start: (goals: Goals) => Layout;
  shown: (xy: Float32Array) => Shown;
  onMap: Shown;
  /** Null until the first ``move``. */
  arranger: Layout | null;
  goals: Goals;
} | null = null;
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

let search: GpuSearch | null = null;
/** False once the search on the graphics card has failed. */
let canSearch = true;

async function findNeighbours(vec: Int8Array, n: number, dims: number): Promise<Neighbours> {
  // For fewer, getting the graphics card ready takes longer than the search.
  if (canSearch && n > EXACT) {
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
      return await nearest(vec, n, dims, team);
    } catch (e) {
      console.warn('Searching without helpers', e);
      canHelp = false;
      for (const helper of helpers) helper.terminate();
      helpers = [];
    }
  }
  return nearest(vec, n, dims, alone());
}

let grouper: GpuGroups | null = null;
/** False once the grouping on the graphics card has failed. */
let canGroup = true;

async function groupsOf(neighbours: Neighbours, vec: Int8Array, dims: number): Promise<Groups> {
  if (canGroup && vec.length / dims > EXACT) {
    try {
      grouper ??= new GpuGroups();
      return describe(await grouper.find(neighbours), vec, dims);
    } catch (e) {
      console.warn('Grouping without the graphics card', e);
      canGroup = false;
      grouper?.destroy();
      grouper = null;
    }
  }
  return findGroups(neighbours, vec, dims);
}

function report(id: number, xy: Float32Array, done: boolean) {
  const { arranger, onMap, shown } = last!;
  const { rounds } = arranger!;
  const start = performance.now();
  const count = done || (rounds % COUNT_EVERY === 0 && start > countAfter);
  const shares = count ? { map: onMap, now: shown(xy) } : null;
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

/** Start the layout from the map. */
function begin() {
  last!.arranger?.destroy();
  last!.arranger = null;
  last!.arranger = last!.start(last!.goals);
  end = MAX_ROUNDS;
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
  if (request.type === 'groups') {
    last?.arranger?.destroy();
    last = null;
    const { n, dims, vec, xy, width } = request;
    const neighbours = await findNeighbours(vec, n, dims);
    send({ id, type: 'progress' });
    const overall = overallShown(vec, n, dims);
    const shown = (places: Float32Array) => ({
      near: neighboursShown(neighbours, places),
      overall: overall(places),
      moved: moved(xy, places) / width
    });
    const start = (goals: Goals) => {
      if (useGpu) {
        try {
          return new GpuArranger(neighbours, vec, dims, xy, pullsFor(goals));
        } catch (e) {
          console.warn('Rearranging without the graphics card', e);
          useGpu = false;
        }
      }
      return new Arranger(neighbours, vec, dims, xy, pullsFor(goals));
    };
    last = { start, shown, onMap: shown(xy), arranger: null, goals: BALANCED };
    send({ id, type: 'groups', groups: await groupsOf(neighbours, vec, dims), neighbours: neighbours.index, k: neighbours.k });
  } else if (request.type === 'cancel') {
    // Gives the memory of the graphics card back; the next layout starts from the map.
    last?.arranger?.destroy();
    if (last) last.arranger = null;
  } else {
    if (!last) throw new Error('nothing to rearrange yet');
    if (request.type === 'stop') {
      if (last.arranger) report(id, last.arranger.settled(), true);
      return;
    }
    last.goals = request.goals;
    if (request.from === 'map' || !last.arranger) begin();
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
