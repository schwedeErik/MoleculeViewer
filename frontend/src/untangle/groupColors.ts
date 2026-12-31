import type { Groups } from './groups';

/**
 * Number of the colour of each group. A group keeps the colour it had in the
 * previous view or on the map, judged by the molecules they share; the others
 * get the first free colours, largest group first. ``previous`` gives the
 * earlier colour of a molecule, if it had one.
 */
export function chooseColors(groups: Pick<Groups, 'of' | 'sizes'>, previous: (i: number) => number | undefined): number[] {
  const shared = new Map<string, { group: number; color: number; count: number }>();
  groups.of.forEach((group, i) => {
    const color = previous(i);
    if (color === undefined) return;
    const pair = shared.get(`${group} ${color}`);
    if (pair) pair.count++;
    else shared.set(`${group} ${color}`, { group, color, count: 1 });
  });
  const colors = new Array<number>(groups.sizes.length).fill(-1);
  const taken = new Set<number>();
  for (const { group, color } of [...shared.values()].sort((a, b) => b.count - a.count)) {
    if (colors[group] >= 0 || taken.has(color)) continue;
    colors[group] = color;
    taken.add(color);
  }
  let free = 0;
  return colors.map((color) => {
    if (color >= 0) return color;
    while (taken.has(free)) free++;
    return free++;
  });
}
