/**
 * Groups of similar molecules in a whole map, worked out beforehand by
 * backend/scripts/build_overview_groups.py. They colour the map while a view
 * holds too many dots to group them in the browser; closer views can still be
 * grouped on their own (see useUntangle.ts).
 */
import { fetchGunzip } from '../compactTiles';
import { fetchFile } from '../fetchFile';
import { GROUP_COLORS, MAP_COLORS, type Theme } from '../theme';
import type { GroupInfo } from './useUntangle';

export type Overview = {
  /** All groups, largest first. */
  groups: GroupInfo[];
  /** The map was laid out with these groups pulled apart, so its gaps are wider than in the data. */
  apart: boolean;
  /** Group of the molecule with this rank. */
  groupOf(rank: number): number;
};

type Index = {
  format: string;
  /** First rank in the file, and how many follow. */
  base: number;
  count: number;
  path: string;
  /** Set for maps from backend/benchmark/pilot_map_settings.py that weaken the links between groups. */
  apart?: boolean;
  groups: { size: number; rank: number; similar: number[] }[];
};

/** How much colour the groups similar to the chosen one keep, and all others. */
const RELATED = 0.6;
const DIMMED = 0.13;

/** Colour of every group on the map; with ``chosen`` groups the others fade into the background. */
export function overviewColors({ groups }: Overview, theme: Theme, chosen: number[]): string[] {
  const channels = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const back = channels(MAP_COLORS[theme].background);
  return groups.map(({ color }, g) => {
    const related = chosen.length === 1 && groups[chosen[0]].similar.includes(g);
    const share = chosen.length === 0 || chosen.includes(g) ? 1 : related ? RELATED : DIMMED;
    const own = channels(GROUP_COLORS[theme][color % GROUP_COLORS[theme].length]);
    return '#' + own.map((v, i) => Math.round(back[i] + (v - back[i]) * share).toString(16).padStart(2, '0')).join('');
  });
}

async function load(url: string): Promise<Overview> {
  const res = await fetchFile(url);
  if (!res.ok) throw new Error(`group index ${url}: HTTP ${res.status}`);
  const { format, base, count, path, apart = false, groups } = (await res.json()) as Index;
  if (format !== 'groups-v1') throw new Error(`group index ${url}: unknown format ${format}`);
  const of = await fetchGunzip(new URL(path, url).href);
  if (of.length !== count) throw new Error(`${path}: ${of.length} molecules, not ${count}`);
  return {
    groups: groups.map((group, color) => ({ ...group, color })),
    apart,
    groupOf: (rank) => of[rank - base]
  };
}

const overviews = new Map<string, Promise<Overview | null>>();

/** The groups a tile manifest points to (``manifest.group_store``), or null when the map has none. */
export function loadOverview(manifestUrl: string, manifest: { group_store?: string } | null): Promise<Overview | null> {
  const rel = manifest?.group_store;
  if (!rel) return Promise.resolve(null);
  const url = new URL(rel, manifestUrl).href;
  let overview = overviews.get(url);
  if (!overview) {
    overview = load(url).catch((e) => {
      console.warn(e);
      overviews.delete(url);
      return null;
    });
    overviews.set(url, overview);
  }
  return overview;
}
