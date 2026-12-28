/** Finds the groups off the main thread so the map stays responsive. */
import { findGroups, type Groups } from './groups';
import { nearest } from './layout';

export type WorkerRequest = { id: number; type: 'groups'; n: number; dims: number; vec: Int8Array };

export type GroupsReply = {
  id: number;
  type: 'groups';
  groups: Groups;
  /** ``k`` nearest neighbours of each molecule, closest first. */
  neighbours: Int32Array;
  k: number;
};
export type WorkerReply = GroupsReply | { id: number; type: 'error'; error: string };

const send = (reply: WorkerReply) => (self as unknown as Worker).postMessage(reply);

self.onmessage = ({ data: { id, n, dims, vec } }: MessageEvent<WorkerRequest>) => {
  try {
    const neighbours = nearest(vec, n, dims);
    send({ id, type: 'groups', groups: findGroups(neighbours, vec, dims), neighbours: neighbours.index, k: neighbours.k });
  } catch (e) {
    send({ id, type: 'error', error: e instanceof Error ? e.message : String(e) });
  }
};
