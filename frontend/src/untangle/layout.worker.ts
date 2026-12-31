/** Finds the groups, and rearranges on request, off the main thread so the map stays responsive. */
import { findGroups, type Groups } from './groups';
import { Arranger, moved, neighboursShown, overallShown, pullsFor, type Goals } from './layout';
import { alone, nearest, type Answer, type Neighbours, type Team } from './neighbours';
import type { HelperReply, HelperRequest } from './neighbours.worker';

/** Time per round, so that every round can be seen. */
const ROUND_MS = 30;
/** Rounds after a start or a change of the goals until it stops by itself; more hardly change anything. */
const MAX_ROUNDS = 400;
/** Measure the layout every this many rounds. */
const COUNT_EVERY = 10;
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
  start: (goals: Goals) => Arranger;
  shown: (xy: Float32Array) => Shown;
  onMap: Shown;
  /** Null until the first ``move``. */
  arranger: Arranger | null;
} | null = null;
let timer = 0;
/** Round in which the layout stops by itself. */
let end = 0;
const send = (reply: WorkerReply) => (self as unknown as Worker).postMessage(reply);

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

async function findNeighbours(vec: Int8Array, n: number, dims: number): Promise<Neighbours> {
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

function report(id: number, xy: Float32Array, done: boolean) {
  const { arranger, onMap, shown } = last!;
  const { rounds } = arranger!;
  const count = done || rounds % COUNT_EVERY === 0;
  send({
    id,
    type: 'move',
    xy,
    rounds,
    done,
    shares: count ? { map: onMap, now: shown(xy) } : null
  });
}

function round(id: number) {
  const arranger = last!.arranger!;
  const start = performance.now();
  arranger.advance();
  if (arranger.rounds >= end) {
    report(id, arranger.settled(), true);
    return;
  }
  report(id, arranger.places(), false);
  // Always a pause, however short, so that a stop request can get through.
  const pause = Math.max(0, ROUND_MS - (performance.now() - start));
  timer = self.setTimeout(() => void attempt(id, () => round(id)), pause);
}

async function answer(request: WorkerRequest) {
  const { id } = request;
  if (request.type === 'weigh') {
    if (!last?.arranger) return;
    last.arranger.weigh(pullsFor(request.goals));
    end = last.arranger.rounds + MAX_ROUNDS;
    return;
  }
  self.clearTimeout(timer);
  if (request.type === 'groups') {
    const { n, dims, vec, xy, width } = request;
    const neighbours = await findNeighbours(vec, n, dims);
    send({ id, type: 'progress' });
    const overall = overallShown(vec, n, dims);
    const shown = (places: Float32Array) => ({
      near: neighboursShown(neighbours, places),
      overall: overall(places),
      moved: moved(xy, places) / width
    });
    last = { start: (goals) => new Arranger(neighbours, vec, dims, xy, pullsFor(goals)), shown, onMap: shown(xy), arranger: null };
    send({ id, type: 'groups', groups: findGroups(neighbours, vec, dims), neighbours: neighbours.index, k: neighbours.k });
  } else if (request.type !== 'cancel') {
    if (!last) throw new Error('nothing to rearrange yet');
    if (request.type === 'stop') {
      if (last.arranger) report(id, last.arranger.settled(), true);
      return;
    }
    if (request.from === 'map' || !last.arranger) last.arranger = last.start(request.goals);
    end = last.arranger.rounds + MAX_ROUNDS;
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
