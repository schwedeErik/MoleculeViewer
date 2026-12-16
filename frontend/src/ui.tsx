import { setTheme, useTheme } from './theme';

/** Small inline icons (no icon library dependency). */
const iconProps = {
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 2,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true
};

export function SunIcon() {
  return (
    <svg {...iconProps}>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
    </svg>
  );
}

export function MoonIcon() {
  return (
    <svg {...iconProps}>
      <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" />
    </svg>
  );
}

export function BackIcon() {
  return (
    <svg {...iconProps}>
      <path d="M15 18l-6-6 6-6" />
    </svg>
  );
}

export function CloseIcon() {
  return (
    <svg {...iconProps}>
      <path d="M18 6L6 18M6 6l12 12" />
    </svg>
  );
}

export function ChevronIcon() {
  return (
    <svg {...iconProps}>
      <path d="M9 6l6 6-6 6" />
    </svg>
  );
}

/** Wordmark: three points of a scatter, in viridis colours. */
export function Wordmark() {
  return (
    <span className="wordmark">
      <svg className="wordmark-mark" viewBox="0 0 22 22" aria-hidden>
        <circle cx="6" cy="15" r="3.2" fill="var(--mark-1)" />
        <circle cx="11.5" cy="7" r="3.2" fill="#21918c" />
        <circle cx="16.5" cy="14" r="3.2" fill="#5ec962" />
      </svg>
      ChemMaps
    </span>
  );
}

export function ThemeToggle() {
  const theme = useTheme();
  return (
    <div className="segmented theme-switch" role="group" aria-label="Colour theme">
      <button type="button" aria-pressed={theme === 'light'} onClick={() => setTheme('light')}>
        <SunIcon />
        Light
      </button>
      <button type="button" aria-pressed={theme === 'dark'} onClick={() => setTheme('dark')}>
        <MoonIcon />
        Dark
      </button>
    </div>
  );
}
