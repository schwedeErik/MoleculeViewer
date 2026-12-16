import { useSyncExternalStore } from 'react';

export type Theme = 'light' | 'dark';

const STORAGE_KEY = 'chemmaps-theme';
const listeners = new Set<() => void>();

function systemTheme(): Theme {
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function storedTheme(): Theme | null {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    return v === 'light' || v === 'dark' ? v : null;
  } catch {
    return null;
  }
}

let current: Theme =
  (document.documentElement.dataset.theme as Theme | undefined) ?? storedTheme() ?? systemTheme();

function apply(theme: Theme) {
  current = theme;
  document.documentElement.dataset.theme = theme;
  listeners.forEach((l) => l());
}

apply(current);

// Follow the system setting until the person picks a theme themselves.
window.matchMedia?.('(prefers-color-scheme: dark)').addEventListener('change', () => {
  if (!storedTheme()) apply(systemTheme());
});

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
