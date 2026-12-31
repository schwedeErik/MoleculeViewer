import { useEffect, useRef, useState, type ComponentPropsWithoutRef, type CSSProperties, type ReactNode } from 'react';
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

/** The part of the map on screen. */
export function ViewIcon() {
  return (
    <svg {...iconProps}>
      <path d="M4 9V5.5A1.5 1.5 0 0 1 5.5 4H9M15 4h3.5A1.5 1.5 0 0 1 20 5.5V9M20 15v3.5a1.5 1.5 0 0 1-1.5 1.5H15M9 20H5.5A1.5 1.5 0 0 1 4 18.5V15" />
      <circle cx="12" cy="12" r="2.5" />
    </svg>
  );
}

/** Some dots with a line around them. */
export function SelectedIcon() {
  return (
    <svg {...iconProps}>
      <circle cx="12" cy="12" r="9" strokeDasharray="3.2 3.87" />
      <circle cx="9.5" cy="10" r="1.6" fill="currentColor" stroke="none" />
      <circle cx="14.6" cy="10.8" r="1.6" fill="currentColor" stroke="none" />
      <circle cx="11.6" cy="15" r="1.6" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function StopIcon() {
  return (
    <svg {...iconProps}>
      <rect x="6" y="6" width="12" height="12" rx="1.5" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function PlayIcon() {
  return (
    <svg {...iconProps}>
      <path d="M8 5.5v13l10.5-6.5z" fill="currentColor" />
    </svg>
  );
}

/** An on/off switch with its name beside it, and what it does below that. */
export function Switch({
  checked,
  onChange,
  disabled,
  title,
  sub,
  children
}: {
  checked: boolean;
  onChange: (on: boolean) => void;
  disabled?: boolean;
  title?: string;
  sub?: ReactNode;
  children: ReactNode;
}) {
  return (
    <label className="switch" title={title}>
      <input type="checkbox" role="switch" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="two-lines">
        <span>{children}</span>
        {sub && <small>{sub}</small>}
      </span>
    </label>
  );
}

/** A range input whose track is filled up to the thumb. Set ``--fill`` (0 to 1) on it when it is moved without React. */
export function Slider({ style, ...props }: Omit<ComponentPropsWithoutRef<'input'>, 'type'>) {
  const [min, max] = [Number(props.min ?? 0), Number(props.max ?? 100)];
  const fill = (Number(props.value ?? min) - min) / (max - min);
  return <input {...props} type="range" style={{ '--fill': fill, ...style } as CSSProperties} />;
}

/** A button that opens a small panel above it. A click elsewhere or Escape closes it. */
export function Popover({ label, name, title, children }: { label: ReactNode; name: string; title?: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onPointer = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.stopPropagation(); // it also leaves a step
      setOpen(false);
      ref.current?.querySelector('button')?.focus();
    };
    window.addEventListener('pointerdown', onPointer, true);
    window.addEventListener('keydown', onKey, true);
    return () => {
      window.removeEventListener('pointerdown', onPointer, true);
      window.removeEventListener('keydown', onKey, true);
    };
  }, [open]);
  return (
    <div className="popover" ref={ref}>
      <button type="button" className="popover-button" aria-expanded={open} aria-haspopup="dialog" title={title} onClick={() => setOpen(!open)}>
        {label}
        <ChevronIcon />
      </button>
      {open && (
        <div className="float-panel popover-panel" role="dialog" aria-label={name}>
          {children}
        </div>
      )}
    </div>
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
      <button type="button" aria-pressed={theme === 'light'} aria-label="Light" title="Light" onClick={() => setTheme('light')}>
        <SunIcon />
        <span>Light</span>
      </button>
      <button type="button" aria-pressed={theme === 'dark'} aria-label="Dark" title="Dark" onClick={() => setTheme('dark')}>
        <MoonIcon />
        <span>Dark</span>
      </button>
    </div>
  );
}
