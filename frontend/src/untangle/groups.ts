/**
 * Splits molecules into groups of similar ones: Leiden community detection on
 * the graph of high-dimensional nearest neighbours. The map itself is not used,
 * so a group can be scattered over it. Pure functions, run by
 * backend/scripts/build_overview_groups.py for a whole map and in layout.worker.ts
 * for one view, if gpuGroups.ts cannot do it on the graphics card.
 */
import Random from 'java-random';
import { Clustering, LeidenAlgorithm, Network } from 'networkanalysis-ts';
import type { Neighbours } from './neighbours';

export type Groups = {
  /** Group of each molecule; 0 is the largest group. */
  of: Int32Array;
  sizes: number[];
  /** Most central molecule of each group. */
  typical: number[];
  /** The groups most similar to each group, closest first. */
  similar: number[][];
};

/** Rounds of Leiden; more hardly changed the result. */
const ROUNDS = 10;
/** The algorithm's default for how freely it explores while refining groups. */
const RANDOMNESS = 0.01;
/** How many similar groups are given for each group. */
const SIMILAR = 3;

/**
 * The neighbour graph as an undirected network. Given as finished neighbour lists, since the
 * library's own way from single links takes several times the memory, too much for a large map.
 */
function toNetwork({ index, k }: Neighbours): Network {
  const n = index.length / k;
  const links = new Float64Array(n * k);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < k; a++) {
      const j = index[i * k + a];
      links[i * k + a] = Math.min(i, j) * n + Math.max(i, j);
    }
  }
  links.sort();
  // Two molecules that list each other still share a single link.
  const each = (use: (i: number, j: number) => void) =>
    links.forEach((link, a) => {
      if (a === 0 || link !== links[a - 1]) use(Math.floor(link / n), link % n);
    });
  const first = new Int32Array(n + 1);
  each((i, j) => {
    first[i + 1]++;
    first[j + 1]++;
  });
  for (let i = 0; i < n; i++) first[i + 1] += first[i];
  const next = first.slice();
  const neighbors = new Int32Array(first[n]);
  // In this order every list ends up sorted, as the library needs it.
  each((i, j) => {
    neighbors[next[i]++] = j;
    neighbors[next[j]++] = i;
  });
  return new Network({
    nNodes: n,
    setNodeWeightsToTotalEdgeWeights: true,
    // The library only reads and copies them, which typed arrays do as well.
    firstNeighborIndices: first as unknown as number[],
    neighbors: neighbors as unknown as number[],
    checkIntegrity: false
  });
}

/**
 * With ``most``, the smallest groups join the group they are linked to most until no more
 * than that are left (a group without any links to others stays).
 */
export function findGroups(neighbours: Neighbours, vec: Int8Array, dims: number, most = Infinity): Groups {
  const n = neighbours.index.length / neighbours.k;
  const network = toNetwork(neighbours);
  const leiden = new LeidenAlgorithm();
  // This resolution makes the quality it optimises the standard modularity. The
  // fixed seed gives a view the same groups every time.
  leiden.initializeBasedOnResolutionAndNIterationsAndRandomnessAndRandom(
    1 / (2 * network.getTotalEdgeWeight()),
    ROUNDS,
    RANDOMNESS,
    new Random(1)
  );
  const clustering = new Clustering({ nNodes: n });
  leiden.improveClustering(network, clustering);
  for (let left = Infinity; clustering.getNClusters() > most && clustering.getNClusters() < left; ) {
    left = clustering.getNClusters();
    const sizes = Array.from(clustering.getNNodesPerCluster()).sort((a, b) => a - b);
    leiden.removeSmallClustersBasedOnNNodes(network, clustering, sizes[left - most - 1] + 1);
    clustering.removeEmptyClusters();
  }
  return describe(Int32Array.from(clustering.getClusters()), vec, dims);
}

/** Orders the groups by size and finds what is typical of them, given the group of each molecule. */
export function describe(of: Int32Array, vec: Int8Array, dims: number): Groups {
  const n = of.length;
  // Largest group first.
  const count = of.reduce((a, b) => Math.max(a, b), 0) + 1;
  const size = new Int32Array(count);
  for (const g of of) size[g]++;
  const order = Array.from(size.keys()).sort((a, b) => size[b] - size[a] || a - b);
  const place = new Int32Array(count);
  order.forEach((g, i) => (place[g] = i));
  for (let i = 0; i < n; i++) of[i] = place[of[i]];

  // The member closest to its group's average vector stands for the group.
  const mean = new Float64Array(count * dims);
  for (let i = 0; i < n; i++) {
    const members = size[order[of[i]]];
    for (let d = 0; d < dims; d++) mean[of[i] * dims + d] += vec[i * dims + d] / members;
  }
  const typical = new Array<number>(count).fill(-1);
  const closest = new Float64Array(count).fill(Infinity);
  for (let i = 0; i < n; i++) {
    const g = of[i];
    let s = 0;
    for (let d = 0; d < dims; d++) s += (vec[i * dims + d] - mean[g * dims + d]) ** 2;
    if (s < closest[g]) {
      closest[g] = s;
      typical[g] = i;
    }
  }

  // Groups are similar when their average vectors are close. On 24 views this
  // agreed better with the full embeddings than counting links between groups.
  const apart = (g: number, h: number) => {
    let s = 0;
    for (let d = 0; d < dims; d++) s += (mean[g * dims + d] - mean[h * dims + d]) ** 2;
    return s;
  };
  const all = Array.from(size.keys());
  const similar = all.map((g) =>
    all
      .filter((h) => h !== g)
      .map((h) => ({ h, s: apart(g, h) }))
      .sort((a, b) => a.s - b.s)
      .slice(0, SIMILAR)
      .map(({ h }) => h)
  );
  return { of, sizes: order.map((g) => size[g]), typical, similar };
}
