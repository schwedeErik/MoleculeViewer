import { useSyncExternalStore } from 'react';

export type Theme = 'light' | 'dark';

const STORAGE_KEY = 'chemmaps-theme';
const listeners = new Set<() => void>();

/** Theme until the person picks one with the switch. */
const DEFAULT_THEME: Theme = 'dark';

function storedTheme(): Theme | null {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    return v === 'light' || v === 'dark' ? v : null;
  } catch {
    return null;
  }
}

let current: Theme =
  (document.documentElement.dataset.theme as Theme | undefined) ?? storedTheme() ?? DEFAULT_THEME;

function apply(theme: Theme) {
  current = theme;
  document.documentElement.dataset.theme = theme;
  listeners.forEach((l) => l());
}

apply(current);

export function setTheme(theme: Theme) {
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    /* private mode: theme still applies for this visit */
  }
  apply(theme);
}

export function useTheme(): Theme {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current
  );
}

/** Map colours per theme; must match --map-bg / --surface in styles.css. */
export const MAP_COLORS: Record<Theme, { background: string; surface: string }> = {
  light: { background: '#ffffff', surface: '#ffffff' },
  dark: { background: '#0c0f13', surface: '#161b22' }
};

/**
 * Rank colour scale per theme. `range` is a Deepscatter palette name (lowercase
 * d3-chromatic interpolator names); `stops` approximate it for the CSS legend.
 * Rank 1 sits at the start of the scale and must stand out from the map
 * background: deep purple on white (viridis), pale yellow on near-black
 * (YlGnBu), with high ranks receding into the background in dark mode.
 */
export const RANK_SCALE: Record<Theme, { range: string; stops: string[] }> = {
  light: { range: 'viridis', stops: ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'] },
  dark: { range: 'ylgnbu', stops: ['#ffffd9', '#c7e9b4', '#41b6c4', '#225ea8', '#0b2a6f'] }
};

/** Colour of all molecules where neither groups nor a rank give them one. */
export const PLAIN_COLOR: Record<Theme, string> = { light: '#5b6673', dark: '#8a96a3' };

/**
 * Colours for the groups of similar molecules in a view, enough for every group.
 * The first six are from the Okabe-Ito palette (distinguishable with colour
 * vision deficiency; yellow is unreadable on white and dark blue on near-black,
 * so each theme skips one). The others were added with the Python package
 * ``glasbey``, which picks each new colour as different as possible from those
 * before it: extend_palette(first six, palette_size=40, chroma_bounds=(30, 100),
 * lightness_bounds=(25, 70) for light and (45, 90) for dark). So many colours
 * include look-alikes; pointing at a group makes it stand out.
 */
export const GROUP_COLORS: Record<Theme, string[]> = {
  light: [
    '#0072b2', '#d55e00', '#009e73', '#cc79a7', '#e69f00', '#56b4e9', '#7d00b2', '#595110',
    '#65df00', '#9e75ff', '#7d8e00', '#006159', '#b20886', '#5104fb', '#96ce9e', '#e304ff',
    '#c6b6eb', '#007108', '#8e3d00', '#6d6192', '#00dbd7', '#713d5d', '#96713d', '#ff7deb',
    '#558e9a', '#d29671', '#10b235', '#ff2dbe', '#b6c245', '#558aff', '#a255aa', '#8a92be',
    '#8a28ff', '#597d4d', '#a29e5d', '#c27ddb', '#6db2a6', '#00df79', '#395575', '#eba6ca'
  ],
  dark: [
    '#56b4e9', '#d55e00', '#009e73', '#cc79a7', '#f0e442', '#e69f00', '#86ffdb', '#9669ff',
    '#00d700', '#dbc6ff', '#759200', '#df00ff', '#96c67d', '#ffbe96', '#b6e7ff', '#00c6ce',
    '#ff8ae7', '#92ff8e', '#aa7939', '#7586ae', '#ff1cbe', '#0c8aff', '#2d96a2', '#ae96ca',
    '#aabe00', '#00df8e', '#ffbadf', '#8e9eff', '#00aa35', '#dff3ae', '#e38e59', '#00f7ff',
    '#d7c671', '#759a65', '#b265be', '#a6c2f7', '#69ba9e', '#baff00', '#aaa249', '#d782ff'
  ]
};

/** CSS gradient of the rank scale, from rank 1 to the last rank. */
export function rankGradient(theme: Theme): string {
  return `linear-gradient(90deg, ${RANK_SCALE[theme].stops.join(', ')})`;
}

/** smiles-drawer themes whose background matches the panel surface. */
export const STRUCTURE_THEMES = {
  light: {
    FOREGROUND: '#222a33',
    BACKGROUND: MAP_COLORS.light.surface,
    C: '#222a33',
    O: '#d93b2b',
    N: '#2f7fc9',
    F: '#2a9d5c',
    CL: '#16a085',
    BR: '#c0581b',
    I: '#8e44ad',
    P: '#c0581b',
    S: '#c9a20a',
    B: '#d9771f',
    SI: '#d9771f',
    H: '#6f7987'
  },
  dark: {
    FOREGROUND: '#e7ebf0',
    BACKGROUND: MAP_COLORS.dark.surface,
    C: '#e7ebf0',
    O: '#ff7a6b',
    N: '#6cb4f5',
    F: '#5fd28f',
    CL: '#3fd0b3',
    BR: '#f09a5a',
    I: '#c48ae0',
    P: '#f09a5a',
    S: '#f3d34a',
    B: '#f0a35a',
    SI: '#f0a35a',
    H: '#a5afbc'
  }
};
