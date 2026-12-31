/**
 * Finds out which further molecules belong to a part of those at hand: to some of their groups, or
 * to the dots in view. A step into that part can then show more molecules than were in it so far.
 * Places in a rearranged view mean nothing for a molecule that was not there, so it goes by
 * similarity: it belongs where most of its most similar molecules are. Pure functions, run in
 * layout.worker.ts.
 */
import { nearestAmong } from './neighbours';

/** At most this many molecules of the part, and as many others, are compared with. */
const COMPARED = 1000;
/** The most similar of them that decide. */
const VOTES = 5;

/** ``most`` of the numbers, evenly spread. */
function spread(of: Int32Array, most: number): Int32Array {
  if (of.length <= most) return of;
  return Int32Array.from({ length: most }, (_, a) => of[Math.floor((a * of.length) / most)]);
}

/**
 * For the ``part`` of ``n`` molecules, which are drawn at ``places``: a function that gives further
 * molecules their places next to the most similar one in the part, or NaN when they do not belong to it.
 */
export function cutOut(vec: Int8Array, n: number, dims: number, part: Int32Array, places: Float32Array) {
  const isIn = new Uint8Array(n);
  for (const i of part) isIn[i] = 1;
  const others = Int32Array.from({ length: n }, (_, i) => i).filter((i) => !isIn[i]);
  const [some, rest] = [spread(part, COMPARED), spread(others, COMPARED)];
  const chosen = Int32Array.from([...some, ...rest]);
  const rows = new Int8Array(chosen.length * dims);
  chosen.forEach((i, r) => rows.set(vec.subarray(i * dims, (i + 1) * dims), r * dims));
  /** How many molecules each one stands for. */
  const weight = [part.length / some.length, others.length / (rest.length || 1)];

  let [mx, my, variance] = [0, 0, 0];
  for (const i of part) {
    mx += places[2 * i] / part.length;
    my += places[2 * i + 1] / part.length;
  }
  for (const i of part) variance += ((places[2 * i] - mx) ** 2 + (places[2 * i + 1] - my) ** 2) / (2 * part.length);
  /** About as far as from one dot to the next, so that no two dots are at the same place. */
  const near = 2 * Math.sqrt(variance / part.length);

  return (more: Int8Array, m: number): Float32Array => {
    const out = new Float32Array(2 * m).fill(NaN);
    nearestAmong(rows, chosen.length, more, m, dims, VOTES, (q, ids) => {
      const votes = ids.reduce((sum, r) => sum + (r < some.length ? weight[0] : -weight[1]), 0);
      if (votes <= 0) return;
      const closest = ids.find((r) => r < some.length)!;
      const angle = Math.random() * 2 * Math.PI;
      const far = near * Math.sqrt(Math.random());
      out[2 * q] = places[2 * chosen[closest]] + far * Math.cos(angle);
      out[2 * q + 1] = places[2 * chosen[closest] + 1] + far * Math.sin(angle);
    });
    return out;
  };
}
