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

/** A link between two of ``n`` molecules as one number. */
const linkOf = (i: number, j: number, n: number) => Math.min(i, j) * n + Math.max(i, j);

/**
 * The links as an undirected network. Given as finished neighbour lists, since the library's
 * own way from single links takes several times the memory, too much for a large map.
 */
function toNetwork(links: Float64Array, n: number): Network {
  links.sort();
  // A link given twice counts once: two molecules can both have each other as a neighbour.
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
 * Groups by the neighbours of each molecule. With ``most``, the smallest groups join the group they
 * are linked to most until no more than that are left (a group without any links to others stays).
 */
export function findGroups({ index, k }: Neighbours, vec: Int8Array, dims: number, most = Infinity): Groups {
  const n = index.length / k;
  const links = new Float64Array(n * k);
  for (let i = 0; i < n; i++) for (let a = i * k; a < (i + 1) * k; a++) links[a] = linkOf(i, index[a], n);
  return describe(split(links, n, most), vec, dims);
}

/** The group of each of ``n`` molecules by pairs of similar ones, two and two. */
export function groupPairs(pairs: Int32Array, n: number): Int32Array {
  const links = new Float64Array(pairs.length / 2);
  for (let e = 0; e < links.length; e++) links[e] = linkOf(pairs[2 * e], pairs[2 * e + 1], n);
  return split(links, n);
}

function split(links: Float64Array, n: number, most = Infinity): Int32Array {
  const network = toNetwork(links, n);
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
  return Int32Array.from(clustering.getClusters());
}

/** Numbers the groups so that the largest comes first; returns their sizes. */
export function bySize(of: Int32Array): number[] {
  const count = of.reduce((a, b) => Math.max(a, b), 0) + 1;
  const size = new Int32Array(count);
  for (const g of of) size[g]++;
  const order = Array.from(size.keys()).sort((a, b) => size[b] - size[a] || a - b);
  const place = new Int32Array(count);
  order.forEach((g, i) => (place[g] = i));
  for (let i = 0; i < of.length; i++) of[i] = place[of[i]];
  return order.map((g) => size[g]);
}

/**
 * Groups found from few links can leave out molecules whose neighbours were unknown. Those in a group
 * of fewer than ``least`` join the group that most of their ``neighbours`` known by now are in.
 */
export function joinSmall(of: Int32Array, neighbours: (i: number) => Int32Array, least: number) {
  const size = new Int32Array(of.length);
  for (const g of of) size[g]++;
  const before = of.slice();
  before.forEach((own, i) => {
    if (size[own] >= least) return;
    const near = Array.from(neighbours(i), (j) => before[j]).filter((g) => size[g] >= least);
    let most = 0;
    for (const g of near) {
      const count = near.filter((h) => h === g).length;
      if (count > most) [most, of[i]] = [count, g];
    }
  });
}

/**
 * Those still in a group of fewer than ``least`` join the group of the dot closest on the map: all their
 * similar molecules are out of view. In a view of PubChem with a million dots, 83 of 100 dots are in the
 * same group as the closest one.
 */
export function joinClosest(of: Int32Array, xy: Float32Array, least: number) {
  const n = of.length;
  const size = new Int32Array(n);
  for (const g of of) size[g]++;
  const lone: number[] = [];
  for (let i = 0; i < n; i++) if (size[of[i]] < least) lone.push(i);
  if (lone.length === 0 || lone.length === n) return;

  // The other dots, sorted into square cells of a grid, about four in each.
  const [low, high] = [[Infinity, Infinity], [-Infinity, -Infinity]];
  for (let i = 0; i < 2 * n; i++) {
    low[i % 2] = Math.min(low[i % 2], xy[i]);
    high[i % 2] = Math.max(high[i % 2], xy[i]);
  }
  const side = Math.ceil(Math.sqrt(n / 4));
  const width = Math.max(high[0] - low[0], high[1] - low[1]) / side || 1;
  const cell = (i: number, axis: 0 | 1) => Math.min(side - 1, Math.floor((xy[2 * i + axis] - low[axis]) / width));
  const first = new Int32Array(side * side + 1);
  const others = new Int32Array(n - lone.length);
  for (let i = 0; i < n; i++) if (size[of[i]] >= least) first[cell(i, 1) * side + cell(i, 0) + 1]++;
  for (let c = 0; c < side * side; c++) first[c + 1] += first[c];
  const next = first.slice();
  for (let i = 0; i < n; i++) if (size[of[i]] >= least) others[next[cell(i, 1) * side + cell(i, 0)]++] = i;

  for (const i of lone) {
    const [cx, cy] = [cell(i, 0), cell(i, 1)];
    let best = Infinity;
    let group = of[i];
    // Ring after ring around its cell, until no closer one can follow.
    for (let r = 0; r < side && best > ((r - 1) * width) ** 2; r++) {
      for (let y = Math.max(0, cy - r); y <= Math.min(side - 1, cy + r); y++) {
        const step = Math.abs(y - cy) === r ? 1 : 2 * r;
        for (let x = cx - r; x <= cx + r; x += step) {
          if (x < 0 || x >= side) continue;
          for (let e = first[y * side + x]; e < first[y * side + x + 1]; e++) {
            const j = others[e];
            const d = (xy[2 * i] - xy[2 * j]) ** 2 + (xy[2 * i + 1] - xy[2 * j + 1]) ** 2;
            if (d < best) [best, group] = [d, of[j]];
          }
        }
      }
    }
    of[i] = group;
  }
}

/**
 * Orders the groups by size and finds what is typical of them, given the group of each molecule. When
 * ``vec`` has only the first of the molecules, these stand for all. A group with none of them has its
 * first molecule as the typical one, and no similar groups.
 */
export function describe(of: Int32Array, vec: Int8Array, dims: number): Groups {
  const n = vec.length / dims;
  const sizes = bySize(of);
  const count = sizes.length;
  const known = new Int32Array(count);
  for (let i = 0; i < n; i++) known[of[i]]++;
  // The member closest to its group's average vector stands for the group.
  const mean = new Float64Array(count * dims);
  for (let i = 0; i < n; i++) {
    const members = known[of[i]];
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
  for (let i = n; i < of.length; i++) if (typical[of[i]] < 0) typical[of[i]] = i;

  // Groups are similar when their average vectors are close. On 24 views this
  // agreed better with the full embeddings than counting links between groups.
  const apart = (g: number, h: number) => {
    let s = 0;
    for (let d = 0; d < dims; d++) s += (mean[g * dims + d] - mean[h * dims + d]) ** 2;
    return s;
  };
  const all = Array.from(sizes.keys());
  const some = all.filter((g) => known[g] > 0);
  const similar = all.map((g) =>
    (known[g] > 0 ? some : [])
      .filter((h) => h !== g)
      .map((h) => ({ h, s: apart(g, h) }))
      .sort((a, b) => a.s - b.s)
      .slice(0, SIMILAR)
      .map(({ h }) => h)
  );
  return { of, sizes, typical, similar };
}
