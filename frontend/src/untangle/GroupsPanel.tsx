import { useEffect, useRef, useState, type CSSProperties, type MouseEvent, type ReactNode } from 'react';
import { SmilesStructure } from '../SmilesStructure';
import { useTheme } from '../theme';
import { BackIcon, ChevronIcon, ViewIcon } from '../ui';
import { groupColor, type GroupInfo, type PathStep, type UntangleState } from './useUntangle';

/** After a click on a card the pointer has to move this far (CSS px) before it points at a card again. */
const MOVED_ON = 10;
/** Drawings are made when their cards come this close to the visible part of the list. */
const AHEAD = '200px';
/** Colours shown for a step or a selection at most. */
const DOTS = 4;

const count = (n: number, one: string) => `${n.toLocaleString()} ${n === 1 ? one : `${one}s`}`;

/** What the groups on screen consist of. */
export function summaryOf({ result, path }: UntangleState): string {
  if (!result) return '';
  const { shown, chosen, own, selection, complete, whole, top, details } = result;
  const n = shown.toLocaleString();
  if (details === 'missing') return 'The drawings could not be loaded';
  if (path.length > 1) {
    const added = shown > own ? ` and ${(shown - own).toLocaleString()} from the map` : '';
    return `${own < chosen ? `${own.toLocaleString()} of ` : ''}${chosen.toLocaleString()} molecules${added}`;
  }
  if (selection) return shown < selection.molecules ? `${n} of ${selection.molecules.toLocaleString()} molecules` : `All ${n} molecules`;
  if (whole) return `All ${n} molecules in this view`;
  if (complete) return `${n} dots in this view`;
  return top ? `The ${n} highest-ranked dots in this view` : `${n} random dots in this view`;
}

function Dots({ colors }: { colors: number[] }) {
  const theme = useTheme();
  return (
    <span className="color-dots" aria-hidden>
      {colors.slice(0, DOTS).map((color, i) => (
        <span key={i} style={{ background: groupColor(theme, color) }} />
      ))}
    </span>
  );
}

/** The steps from the map to what is shown. Each one can be gone back to. */
function Path({ path, disabled, onGoTo }: { path: PathStep[]; disabled: boolean; onGoTo: (depth: number) => void }) {
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    list.current?.scrollTo({ left: list.current.scrollWidth });
  }, [path.length]);
  return (
    <nav className="path" aria-label="Steps">
      <button
        type="button"
        className="btn btn-ghost icon-btn"
        onClick={() => onGoTo(path.length - 1)}
        disabled={disabled}
        aria-label={path.length > 1 ? 'One step back' : 'Back to the map'}
        title={path.length > 1 ? 'One step back (Escape)' : 'Back to the map (Escape)'}
      >
        <BackIcon />
      </button>
      <ol ref={list}>
        <li>
          <button type="button" onClick={() => onGoTo(0)} disabled={disabled} title="Leave the groups and show the map again">
            Map
          </button>
        </li>
        {path.map(({ colors, molecules }, i) => {
          const last = i === path.length - 1;
          return (
            <li key={i}>
              <ChevronIcon />
              <button
                type="button"
                aria-current={last ? 'step' : undefined}
                onClick={() => !last && onGoTo(i + 1)}
                disabled={disabled}
                title={`Step ${i + 1}: ${count(molecules, 'molecule')}${last ? '' : '. Click to go back to it'}`}
              >
                {colors.length > 0 ? <Dots colors={colors} /> : <ViewIcon />}
                {colors.length > 0 ? count(colors.length, 'group') : 'View'}
              </button>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

function GroupCard({
  group,
  label,
  color,
  share,
  selected,
  pointed,
  small,
  loading,
  lookupSmiles,
  onPoint,
  onLeave,
  onSelect
}: {
  group: GroupInfo;
  label: string;
  color: string;
  /** Its size compared with the largest group. */
  share: number;
  selected: boolean;
  /** One of its dots is under the pointer. */
  pointed: boolean;
  small: boolean;
  /** Its typical molecule is not known yet. */
  loading: boolean;
  lookupSmiles: (rank: number) => Promise<string | null>;
  onPoint: (e: MouseEvent) => void;
  onLeave: () => void;
  onSelect: (e: MouseEvent) => void;
}) {
  const card = useRef<HTMLButtonElement>(null);
  /** The list can be long, so a drawing is made only when its card comes into sight. */
  const [seen, setSeen] = useState(false);
  const [smiles, setSmiles] = useState<string | null>(null);
  useEffect(() => {
    const watch = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        setSeen(true);
        watch.disconnect();
      },
      { root: card.current!.closest('.groups-list'), rootMargin: AHEAD }
    );
    watch.observe(card.current!);
    return () => watch.disconnect();
  }, []);
  useEffect(() => {
    let cancelled = false;
    setSmiles(null);
    if (group.rank === null || !seen) return;
    void lookupSmiles(group.rank).then((found) => {
      if (!cancelled) setSmiles(found);
    });
    return () => {
      cancelled = true;
    };
  }, [group.rank, seen, lookupSmiles]);
  const [width, height] = small ? [80, 52] : [122, 76];

  return (
    <button
      ref={card}
      type="button"
      className="group-card"
      style={{ '--group-color': color, '--share': share } as CSSProperties}
      aria-pressed={selected}
      data-pointed={pointed || undefined}
      aria-label={`${label}, ${count(group.size, 'molecule')}`}
      onPointerMove={onPoint}
      onPointerLeave={onLeave}
      onClick={onSelect}
    >
      <span className="group-drawing" style={{ height }}>
        {smiles ? (
          <SmilesStructure smiles={smiles} width={width} height={height} alt={`Typical molecule of ${label}`} crop />
        ) : (
          loading && 'Loading…'
        )}
      </span>
      <span className="group-size">
        <span className="group-mark" />
        {group.size.toLocaleString()}
      </span>
    </button>
  );
}

/**
 * All groups with a typical structure of each, largest first: the legend for their colours, and the
 * place to select them. On top the steps that led to them, or a choice of what the colours mean.
 */
export function GroupsPanel({
  groups,
  summary,
  details,
  selected,
  pointed,
  head,
  path,
  busy,
  apart = false,
  loading = false,
  lookupSmiles,
  onFocus,
  onSelect,
  onGoTo
}: {
  /** All groups, largest first. */
  groups: GroupInfo[];
  /** What they consist of. */
  summary: string;
  /** More about that, for the pointer. */
  details?: string;
  /** Groups the user selected, in this order; they stay standing out. */
  selected: number[];
  /** Group of the dot under the pointer, or -1. */
  pointed: number;
  /** Shown on top while the map itself is coloured. */
  head: ReactNode;
  path: PathStep[];
  /** No other step can be gone to now. */
  busy: boolean;
  /** The layout pulls the groups apart (see Overview.apart). */
  apart?: boolean;
  /** The typical molecules are still on their way. */
  loading?: boolean;
  lookupSmiles: (rank: number) => Promise<string | null>;
  /** Group to make stand out while the pointer is on its card, or -1. */
  onFocus: (group: number) => void;
  onSelect: (groups: number[]) => void;
  /** Go back to a step, 0 for the map. */
  onGoTo: (depth: number) => void;
}) {
  const theme = useTheme();
  const [open, setOpen] = useState(true);
  const list = useRef<HTMLDivElement>(null);
  const last = selected[selected.length - 1];
  const similar = groups[last]?.similar ?? [];
  /** Where a card was clicked. Others may move then, and one that ends up under the pointer was not pointed at. */
  const clicked = useRef<{ x: number; y: number } | null>(null);

  // Other groups: start at the largest ones again.
  useEffect(() => {
    list.current?.scrollTo({ top: 0 });
  }, [path.length, groups.length]);
  // Selected by a click on a dot or on a similar group: bring its card into sight.
  useEffect(() => {
    if (last !== undefined) list.current?.children[last]?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [last]);

  const point = (g: number, { clientX: x, clientY: y }: MouseEvent) => {
    if (clicked.current && Math.hypot(x - clicked.current.x, y - clicked.current.y) < MOVED_ON) return;
    clicked.current = null;
    onFocus(g);
  };
  const select = (next: number[], { clientX: x, clientY: y }: MouseEvent) => {
    clicked.current = { x, y };
    onFocus(-1);
    onSelect(next);
  };
  const card = (g: number, small = false) => (
    <GroupCard
      key={`${path.length} ${g}`}
      group={groups[g]}
      label={`Group ${g + 1}`}
      color={groupColor(theme, groups[g].color)}
      share={groups[g].size / groups[0].size}
      selected={selected.includes(g)}
      pointed={pointed === g}
      small={small}
      loading={loading}
      lookupSmiles={lookupSmiles}
      onPoint={(e) => point(g, e)}
      onLeave={() => onFocus(-1)}
      onSelect={(e) => select(selected.includes(g) ? selected.filter((other) => other !== g) : [...selected, g], e)}
    />
  );

  return (
    <section data-ds-ui className="float-panel groups-panel" aria-label="Groups of similar molecules" data-open={open}>
      {path.length > 0 ? <Path path={path} disabled={busy} onGoTo={onGoTo} /> : head}
      <header className="groups-head">
        <div title={details}>
          <h2>{count(groups.length, 'group')}</h2>
          <p>{summary}</p>
        </div>
        <button
          type="button"
          className="btn btn-ghost icon-btn"
          aria-expanded={open}
          aria-label={open ? 'Hide the groups' : 'Show the groups'}
          title={open ? 'Hide the groups' : 'Show the groups'}
          onClick={() => setOpen(!open)}
        >
          <ChevronIcon />
        </button>
      </header>
      {open && (
        <>
          <div className="groups-selection" aria-live="polite">
            {selected.length > 0 ? (
              <>
                <Dots colors={selected.map((g) => groups[g].color)} />
                <span>{selected.length} selected</span>
                <button type="button" className="link-btn" onClick={(e) => select([], e)}>
                  Clear
                </button>
              </>
            ) : (
              'Click groups or dots to select them'
            )}
          </div>
          <div className="groups-list" ref={list}>
            {groups.map((_, g) => card(g))}
            {apart && <p>This map pulls the groups apart: the gaps between them are wider than in the data.</p>}
          </div>
          {similar.length > 0 && (
            <footer className="groups-similar">
              <h3 title="Closest first. The map cannot show this: groups side by side there may be unrelated.">
                Most similar to the last one selected
              </h3>
              <div>{similar.map((g) => card(g, true))}</div>
            </footer>
          )}
        </>
      )}
    </section>
  );
}
