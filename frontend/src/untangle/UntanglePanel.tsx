import { useEffect, useRef, useState, type CSSProperties, type MouseEvent, type ReactNode, type RefObject } from 'react';
import { SmilesStructure } from '../SmilesStructure';
import { useTheme } from '../theme';
import { BALANCED, type Goals } from './layout';
import { K } from './neighbours';
import type { Shown } from './layout.worker';
import { LIMITS, MIN_POINTS, MIN_START, groupColor, type GroupInfo, type UntangleState } from './useUntangle';

/** Groups with a drawing in the legend, largest first. */
const DRAWN = 6;
/** After a click on a card the pointer has to move this far (CSS px) before it points at a card again. */
const MOVED_ON = 10;

const percent = (v: number) => `${Math.round(v * 100)}%`;

/** The goals the user can weigh, and how well they are met. */
const GOALS: { goal: keyof Goals; label: string; met: (now: Shown, before: Shown) => string; title: string }[] = [
  {
    goal: 'near',
    label: 'Similar ones side by side',
    met: (now, before) => `${percent(now.near)} (before ${percent(before.near)})`,
    title: `How many of a molecule's ${K} most similar molecules in view are also its ${K} nearest dots`
  },
  {
    goal: 'overall',
    label: 'Groups by similarity',
    met: (now, before) => `${percent(now.overall)} (before ${percent(before.overall)})`,
    title: 'Take three random molecules: how often is the one more similar to the first also nearer to it? Guessing gets 50%'
  },
  {
    goal: 'stay',
    label: 'Dots stay near their place',
    met: (now) => `moved ${percent(now.moved)}`,
    title: "How far a typical dot is from its place on the map, or in the step before, as a share of the view's width"
  }
];

/** Two significant digits: the count is an estimate. */
function about(n: number): string {
  if (n < 100) return String(Math.round(n));
  const p = 10 ** (Math.floor(Math.log10(n)) - 1);
  return (Math.round(n / p) * p).toLocaleString();
}

/** "the selected group" or "the 3 selected groups" */
const selectedGroups = (n: number) => (n === 1 ? 'the selected group' : `the ${n} selected groups`);

/** Button bar at the bottom of the map. */
export function UntanglePanel({
  state,
  inView,
  limit,
  onLimit,
  exact,
  onExact,
  overview,
  selection,
  onShow,
  onSelection,
  onPart,
  onStepBack,
  onCancel,
  onMove,
  onStop,
  onBack,
  onGoals,
  onScrub,
  slider,
  trails,
  onTrails,
  onRestore
}: {
  state: UntangleState;
  /** Dots drawn in the view; null when not known yet. */
  inView: number | null;
  /** Most dots to group at once. */
  limit: number;
  onLimit: (limit: number) => void;
  /** The map draws exactly ``limit`` dots in the view, if it has so many there. */
  exact: boolean;
  onExact: (exact: boolean) => void;
  /** The map is coloured by the groups of the whole map. */
  overview: boolean;
  /** Groups selected on the map, or among those on screen, and how many molecules they have. */
  selection: { groups: number; molecules: number } | null;
  onShow: () => void;
  /** Group only the molecules of the selected groups. */
  onSelection: () => void;
  /** Group only those of the dots shown that are in view. */
  onPart: () => void;
  /** Undo the last such step. */
  onStepBack: () => void;
  /** Give up finding groups. */
  onCancel: () => void;
  /** Rearrange, from the start or going on from where it was stopped. */
  onMove: (from: 'start' | 'here') => void;
  onStop: () => void;
  /** Put the dots back to where they were before. */
  onBack: () => void;
  onGoals: (goals: Goals) => void;
  /** Go to any place in the movement, 0 to 1. */
  onScrub: (t: number) => void;
  slider: RefObject<HTMLInputElement>;
  /** Trails show where the moved dots were before. */
  trails: boolean;
  onTrails: (trails: boolean) => void;
  onRestore: () => void;
}) {
  const { available, phase, step, working, depth, stale, part, result, error, move, rounds, goals, shares } = state;
  if (!available) return null;
  const on = phase === 'on';
  const again = on && stale;
  const ready = result?.details === 'ready';
  /** Of the dots shown, how many a further step would start from: those of the selected groups, else those in view. */
  const start = !on ? null : selection ? selection.molecules : part;
  /** The map may have more molecules like them. */
  const fill = on && result !== null && !result.full;
  const few = (molecules: number) => molecules < (fill ? MIN_START : MIN_POINTS);
  /** What is shown are the molecules of groups selected on the map, not the dots in view. */
  const parts = on ? result?.selection : null;
  const busy = phase === 'working' || phase === 'returning';

  let text = overview
    ? 'Finer groups, from the dots in view only'
    : 'Colours the dots in view by how similar the molecules really are';
  if (error) text = error;
  else if (phase === 'working') {
    if (step === 'lists') text = 'Loading which molecules are similar…';
    else if (step === 'loading') text = 'Loading what the molecules look like…';
    else if (step === 'comparing') text = `Comparing ${working.toLocaleString()} molecules…`;
    else text = `Sorting ${working.toLocaleString()} molecules into groups…`;
  } else if (move === 'running' || move === 'settling') text = `Round ${rounds}`;
  else if (start !== null && (selection || !again)) {
    const dots = `${start.toLocaleString()} ${start === 1 ? 'dot' : 'dots'} in ${selection ? selectedGroups(selection.groups) : 'view'}`;
    if (few(start)) text = `${dots}, too few to group`;
    else if (start > limit) text = `Groups ${limit.toLocaleString()} of the ${dots}`;
    else if (fill && start < limit) text = `Groups the ${dots}, and more like them from the map, up to ${limit.toLocaleString()}`;
    else text = `Groups the ${dots}`;
  } else if (selection && !again) {
    const { groups, molecules } = selection;
    text = `${molecules.toLocaleString()} molecules in ${selectedGroups(groups)}`;
    if (few(molecules)) text += ', too few to group';
    else if (molecules > limit) text = `Groups ${limit.toLocaleString()} of the ${text}`;
  } else if (on && result && again && depth > 1) {
    text = `Groups up to ${limit.toLocaleString()} molecules in this step`;
  } else if (on && result && depth > 1) {
    const { shown, added, full } = result;
    text = `${shown.toLocaleString()} molecules${added > 0 ? `, ${added.toLocaleString()} of them new from the map` : ''}`;
    if (!full && shown >= limit) text += '; there are more';
  } else if (parts && result) {
    const all = `${parts.molecules.toLocaleString()} molecules in ${selectedGroups(parts.groups)}`;
    if (again) text = `Groups ${limit < parts.molecules ? `${limit.toLocaleString()} of ` : ''}the ${all}`;
    else text = result.shown < parts.molecules ? `${result.shown.toLocaleString()} of the ${all}` : `All ${all}`;
  } else if (on && result && !again) {
    const shown = result.shown.toLocaleString();
    if (result.top) text = `${shown} of the dots in view, from the highest-ranked`;
    else if (!result.complete) text = `Random ${shown} of the dots in view`;
    else if (result.whole) text = '';
    else text = exact ? `All ${shown} dots in view` : `The ${shown} dots in view; more appear with more Detail`;
    if (result.details === 'loading') text = `${shown} dots in view; still loading what the molecules look like…`;
    else if (result.details === 'missing') text = 'What the molecules look like could not be loaded, so only the groups are shown';
  } else if (inView !== null && inView > limit) {
    text = `Groups ${limit.toLocaleString()} of the ${about(inView)} dots in view`;
  }
  /** The step that is shown, or being computed. */
  const at = phase === 'working' && depth > 0 && !stale ? depth + 1 : depth;
  if (at > 1 && !error) text = `Step ${at}: ${text}`;

  return (
    <div data-ds-ui className="float-panel untangle-panel" role="group" aria-label="Similar groups">
      {selection && phase !== 'working' && (on || !again) && (
        <button
          type="button"
          className="btn btn-primary"
          onClick={onSelection}
          disabled={few(selection.molecules) || phase === 'returning' || (on && !ready)}
          title={
            on
              ? 'The next step: finer groups among the molecules of the selected groups only, from where the dots are now'
              : 'Finds finer groups among the molecules of the selected groups only, wherever they are on the map'
          }
        >
          Group only the selected
        </button>
      )}
      {(!on || again) && (
        <button
          type="button"
          className={selection && phase !== 'working' ? 'btn' : 'btn btn-primary'}
          onClick={onShow}
          disabled={busy}
        >
          {phase === 'working' ? 'Finding groups…' : again ? 'Update groups' : overview ? 'Group this view' : 'Show similar groups'}
        </button>
      )}
      {part !== null && on && !again && (
        <button
          type="button"
          className={selection ? 'btn' : 'btn btn-primary'}
          onClick={onPart}
          disabled={few(part) || !ready}
          title="The next step: finer groups among the dots in view only, from where they are now"
        >
          Group this view
        </button>
      )}
      {phase === 'working' && (
        <button type="button" className="btn" onClick={onCancel}>
          Cancel
        </button>
      )}
      {(phase === 'off' || (on && (move === 'off' || move === 'on'))) && (
        <>
          <label className="untangle-limit" title="More dots give a fuller picture and take longer: 250,000 can take a minute">
            At most
            <select className="select" value={limit} onChange={(e) => onLimit(Number(e.target.value))}>
              {LIMITS.map((n) => (
                <option key={n} value={n}>
                  {n.toLocaleString()} dots
                </option>
              ))}
            </select>
          </label>
          {!parts && depth < 2 && move === 'off' && (
            <label
              className="untangle-move"
              title={`Shows exactly ${limit.toLocaleString()} dots in every view, or all molecules where the map has fewer. Moving the Detail slider ends this.`}
            >
              <input type="checkbox" checked={exact} onChange={(e) => onExact(e.target.checked)} />
              Show exactly that many
            </label>
          )}
        </>
      )}
      {on && (
        <>
          {depth > 1 && (
            <button type="button" className="btn" onClick={onStepBack} title="Undoes this step (Escape)">
              Step back
            </button>
          )}
          <button type="button" className="btn" onClick={onRestore} title={depth > 1 ? 'Leaves all steps' : 'Escape'}>
            Back to map
          </button>
          <label
            className="untangle-move"
            title={
              !ready
                ? 'Possible as soon as the molecules are loaded'
                : `Off: every dot stays where it was ${depth > 1 ? 'in the step before' : 'on the map'}. On: the next steps are rearranged too`
            }
          >
            <input
              type="checkbox"
              disabled={!ready}
              checked={move !== 'off'}
              onChange={(e) => (e.target.checked ? onMove('start') : onBack())}
            />
            Move similar ones together
          </label>
          {(move === 'running' || move === 'settling') && (
            <button type="button" className="btn btn-primary" onClick={onStop} disabled={move === 'settling'}>
              Stop
            </button>
          )}
          {move === 'on' && (
            <button type="button" className="btn" onClick={() => onMove('here')} title="More rounds, from where it stopped">
              Continue
            </button>
          )}
          {move === 'on' && (
            <label className="untangle-move" title="Drag to replay the movement">
              {depth > 1 ? 'Before' : 'Map'}
              <input
                ref={slider}
                type="range"
                min={0}
                max={1}
                step="any"
                defaultValue={1}
                aria-label="Movement to the new places"
                onChange={(e) => onScrub(Number(e.target.value))}
              />
              Moved
            </label>
          )}
          {move !== 'off' && (
            <label
              className="untangle-move"
              title="Lines from where the dots were before to where they are now, for the group you point at or select"
            >
              <input type="checkbox" checked={trails} onChange={(e) => onTrails(e.target.checked)} />
              Show traces
            </label>
          )}
        </>
      )}
      <span
        role="status"
        aria-live={move === 'running' ? 'off' : 'polite'}
        title={
          result
            ? `Loaded in ${Math.round(result.loadMs)} ms, computed in ${Math.round(result.computeMs)} ms` +
              (ready ? `, all details after ${Math.round(result.detailsMs)} ms` : '')
            : undefined
        }
      >
        {text}
      </span>
      {on && move !== 'off' && (
        <div className="untangle-goals" role="group" aria-label="What matters more?">
          <strong title="The goals compete, so only the differences between the sliders count">What matters more?</strong>
          {GOALS.map(({ goal, label, met, title }) => (
            <label key={goal} title={title}>
              {label}
              <span>{shares ? met(shares.now, shares.before) : ''}</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={goals[goal]}
                onChange={(e) => onGoals({ ...goals, [goal]: Number(e.target.value) })}
              />
            </label>
          ))}
          <button
            type="button"
            className="btn"
            onClick={() => onGoals(BALANCED)}
            disabled={GOALS.every(({ goal }) => goals[goal] === BALANCED[goal])}
          >
            Reset
          </button>
        </div>
      )}
    </div>
  );
}

function GroupCard({
  group,
  label,
  color,
  selected,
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
  selected: boolean;
  small: boolean;
  /** Its typical molecule is not known yet. */
  loading: boolean;
  lookupSmiles: (rank: number) => Promise<string | null>;
  onPoint: (e: MouseEvent) => void;
  onLeave: () => void;
  onSelect: (e: MouseEvent) => void;
}) {
  const [smiles, setSmiles] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setSmiles(null);
    if (group.rank === null) return;
    void lookupSmiles(group.rank).then((found) => {
      if (!cancelled) setSmiles(found);
    });
    return () => {
      cancelled = true;
    };
  }, [group.rank, lookupSmiles]);

  return (
    <button
      type="button"
      className="group-card"
      style={{ '--group-color': color } as CSSProperties}
      aria-pressed={selected}
      aria-label={`${label}, ${group.size} molecules`}
      onPointerMove={onPoint}
      onPointerLeave={onLeave}
      onClick={onSelect}
    >
      {smiles ? (
        <SmilesStructure smiles={smiles} width={small ? 78 : 126} height={small ? 56 : 84} alt={`Typical molecule of ${label}`} />
      ) : (
        <div className="group-card-empty">{loading && 'Loading…'}</div>
      )}
      <span className="group-card-label">
        <span className="group-swatch" />
        {group.size.toLocaleString()}
        {!small && ' molecules'}
      </span>
    </button>
  );
}

/**
 * Legend for the group colours: a typical structure of the largest groups and of all selected
 * ones, and below those most similar to the last selected. Takes the place of the rank legend.
 */
export function GroupsPanel({
  groups,
  selected,
  overview,
  apart = false,
  loading = false,
  lookupSmiles,
  onFocus,
  onSelect
}: {
  /** All groups, largest first. */
  groups: GroupInfo[];
  /** Groups the user selected, in this order; they stay standing out. */
  selected: number[];
  /** Given for the groups of the whole map, not of one view: shown above them. */
  overview?: ReactNode;
  /** The layout pulls the groups apart (see Overview.apart). */
  apart?: boolean;
  /** The typical molecules are still on their way. */
  loading?: boolean;
  lookupSmiles: (rank: number) => Promise<string | null>;
  /** Group to make stand out while the pointer is on its card, or -1. */
  onFocus: (group: number) => void;
  onSelect: (groups: number[]) => void;
}) {
  const theme = useTheme();
  /** The largest groups keep their places, so that several can be selected one after another. */
  const shown = groups.slice(0, DRAWN).map((_, g) => g);
  shown.push(...selected.filter((g) => g >= DRAWN));
  const similar = groups[selected[selected.length - 1]]?.similar ?? [];
  /** Where a card was clicked. Others may move then, and one that ends up under the pointer was not pointed at. */
  const clicked = useRef<{ x: number; y: number } | null>(null);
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
      key={g}
      group={groups[g]}
      label={`Group ${g + 1}`}
      color={groupColor(theme, groups[g].color)}
      selected={selected.includes(g)}
      small={small}
      loading={loading}
      lookupSmiles={lookupSmiles}
      onPoint={(e) => point(g, e)}
      onLeave={() => onFocus(-1)}
      onSelect={(e) => select(selected.includes(g) ? selected.filter((other) => other !== g) : [...selected, g], e)}
    />
  );
  return (
    <section data-ds-ui className="float-panel groups-panel" aria-label="Groups of similar molecules">
      {overview}
      <h2>{overview ? 'Similar molecules in the whole map' : 'Groups of similar molecules'}</h2>
      <div className="groups-grid">{shown.map((g) => card(g))}</div>
      {similar.length > 0 && (
        <>
          <h2 title="Closest first. The map cannot show this: groups side by side there may be unrelated.">
            Most similar to the last one selected
          </h2>
          <div className="groups-grid groups-grid-small">{similar.map((g) => card(g, true))}</div>
        </>
      )}
      {selected.length > 0 ? (
        <>
          <div>Click more drawings or dots to add their groups, or a selected drawing to take it out.</div>
          <button type="button" className="btn" onClick={(e) => select([], e)}>
            Clear selection
          </button>
        </>
      ) : (
        <>
          <div>
            {overview
              ? 'Point at a drawing to see its group, with the most similar groups fainter. Click it, or any dot, to select it.'
              : 'Point at a dot or a drawing to see its group, with the most similar groups fainter. Click to select it.'}
          </div>
          {groups.length > DRAWN && (
            <div>
              These are the {DRAWN} largest of {groups.length} groups.
            </div>
          )}
          {apart && <div>This map pulls the groups apart: the gaps between them are wider than in the data.</div>}
        </>
      )}
    </section>
  );
}
