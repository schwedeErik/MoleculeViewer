import type { CSSProperties, ReactNode, RefObject } from 'react';
import { PlayIcon, Popover, SelectedIcon, Slider, StopIcon, Switch, ViewIcon } from '../ui';
import { BalancePad } from './BalancePad';
import { BALANCED, type Goals } from './layout';
import { MOST_COMPARED } from './neighbours';
import { LIMITS, MIN_POINTS, MIN_START, type UntangleState } from './useUntangle';

const percent = (v: number) => `${Math.round(v * 100)}%`;

/** Two significant digits: the count is an estimate. */
function about(n: number): string {
  if (n < 100) return String(Math.round(n));
  const p = 10 ** (Math.floor(Math.log10(n)) - 1);
  return (Math.round(n / p) * p).toLocaleString();
}

/** What a grouping goes through. */
const STAGES = ['Load', 'Compare', 'Sort'];

/** One of the two ways into a further step: always there, and saying what it would do or what is missing. */
function StepButton({
  icon,
  label,
  sub,
  title,
  primary,
  disabled,
  onClick
}: {
  icon: ReactNode;
  label: string;
  sub: string;
  title: string;
  primary: boolean;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button type="button" className={`btn step-btn${primary ? ' btn-primary' : ''}`} disabled={disabled} title={title} onClick={onClick}>
      {icon}
      <span className="two-lines">
        <span>{label}</span>
        <small>{sub}</small>
      </span>
    </button>
  );
}

/** How many dots to group at once, in round numbers up to the ``most`` that this map allows. */
function DotsSlider({
  limit,
  most,
  onLimit,
  exact,
  onExact
}: {
  limit: number;
  most: number;
  onLimit: (limit: number) => void;
  exact: boolean;
  /** Null in the further steps, where it does not matter how many dots the map shows. */
  onExact: ((exact: boolean) => void) | null;
}) {
  const name = 'Dots to group at once';
  return (
    <div className="dots-choice">
      <label title="How many dots to group at once. More dots show more of the map and take longer.">
        <span>
          {onExact && exact ? 'Exactly' : 'At most'} <output>{limit.toLocaleString()}</output> dots
        </span>
        <Slider
          min={0}
          max={LIMITS.indexOf(most)}
          step={1}
          value={LIMITS.indexOf(limit)}
          aria-label={name}
          aria-valuetext={`${limit.toLocaleString()} dots`}
          onChange={(e) => onLimit(LIMITS[Number(e.target.value)])}
        />
      </label>
      {onExact && (
        <Switch
          checked={exact}
          onChange={onExact}
          title={`The map shows exactly ${limit.toLocaleString()} dots in every view, if there are so many, and all of them are grouped. Moving the Detail slider ends this.`}
        >
          Exact
        </Switch>
      )}
    </div>
  );
}

/** How the share of similar molecules side by side has grown with the rounds: when it is flat, more rounds hardly help. */
function Course({ course }: { course: UntangleState['course'] }) {
  const [width, height] = [84, 30];
  if (course.length < 2) return null;
  const last = course[course.length - 1];
  const before = course[0].near;
  const top = Math.max(...course.map(({ near }) => near), before + 0.05);
  const low = Math.min(...course.map(({ near }) => near));
  const x = (rounds: number) => 1 + (rounds / Math.max(last.rounds, 1)) * (width - 6);
  const y = (near: number) => height - 4 - ((near - low) / (top - low)) * (height - 8);
  return (
    <svg className="course" width={width} height={height} aria-hidden>
      <path className="course-before" d={`M0 ${y(before)}H${width}`} />
      <path className="course-line" d={`M${course.map(({ rounds, near }) => `${x(rounds).toFixed(1)} ${y(near).toFixed(1)}`).join('L')}`} />
      <circle cx={x(last.rounds)} cy={y(last.near)} r={3} />
    </svg>
  );
}

/** The bar at the bottom with all that can be done: group, step by step, and rearrange. */
export function Dock({
  state,
  inView,
  limit,
  most,
  onLimit,
  exact,
  onExact,
  selection,
  onView,
  onSelected,
  onRegroup,
  onCancel,
  onArrange,
  onContinue,
  onStop,
  onGoals,
  onScrub,
  slider,
  trails,
  onTrails
}: {
  state: UntangleState;
  /** Dots drawn in the view; null when not known yet. */
  inView: number | null;
  /** Most dots to group at once, and the most that can be chosen on this map. */
  limit: number;
  most: number;
  onLimit: (limit: number) => void;
  /** The map draws exactly ``limit`` dots in the view, if it has so many there. */
  exact: boolean;
  onExact: (exact: boolean) => void;
  /** Groups selected on the map, or among those on screen, and how many molecules they have. */
  selection: { groups: number; molecules: number } | null;
  /** Group what is in view: dots of the map, or in a further step a part of those shown. */
  onView: (from: 'map' | 'step') => void;
  /** Group only the molecules of the selected groups. */
  onSelected: () => void;
  /** The same molecules again, with another number of them. */
  onRegroup: () => void;
  /** Give up finding groups. */
  onCancel: () => void;
  onArrange: (on: boolean) => void;
  /** More rounds, from where it was stopped. */
  onContinue: () => void;
  onStop: () => void;
  onGoals: (goals: Goals) => void;
  /** Go to any place in the movement, 0 to 1. */
  onScrub: (t: number) => void;
  slider: RefObject<HTMLInputElement>;
  /** Trails show where the moved dots were before. */
  trails: boolean;
  onTrails: (trails: boolean) => void;
}) {
  const { available, phase, step, working, path, stale, relimit, part, result, error, arrange, move, rounds, goals, shares, course } = state;
  if (!available) return null;
  const on = phase === 'on';
  const idle = on || phase === 'off';
  const ready = !on || result?.details === 'ready' || result?.details === 'sketch';
  /** The dots of the first groups, at their places on the map. */
  const onMap = path.length === 1 && path[0].colors.length === 0 && move === 'off';
  /** The map may have more molecules like those shown. */
  const fill = on && result !== null && !result.full;
  /** More cannot be rearranged, nor grouped in any other way than as a view of the map. */
  const few = Math.min(limit, MOST_COMPARED);
  const many = (phase === 'working' ? working : on ? (result?.shown ?? 0) : Math.min(limit, inView ?? limit)) > MOST_COMPARED;

  /** What a step from so many dots would do, and whether there are enough. */
  const from = (dots: number): [string, boolean] => {
    if (dots < (fill ? MIN_START : MIN_POINTS)) return ['too few dots', false];
    if (!ready) return ['still loading', false];
    const n = dots.toLocaleString();
    if (dots > few) return [`${few.toLocaleString()} of ${n} dots`, true];
    return [fill && dots < few ? `${n} dots, filled to ${few.toLocaleString()}` : `${n} dots`, true];
  };
  const mapView = !on || (onMap && (stale || relimit));
  const [viewSub, canView] = mapView
    ? [inView === null ? 'dots on screen' : inView > limit ? `${limit.toLocaleString()} of ${about(inView)} dots` : `${about(inView)} dots`, true]
    : part !== null
      ? from(part)
      : ['zoom in to go deeper', false];
  const [selectedSub, canSelected] = selection ? from(selection.molecules) : ['click groups or dots', false];
  const filled = fill ? '. Fewer dots than you allow are filled up with similar molecules from the map' : '';

  const stage = step === 'comparing' ? 1 : step === 'grouping' ? 2 : 0;
  const doing = [
    'Loading the molecules',
    `Comparing ${working.toLocaleString()} molecules`,
    `Sorting ${working.toLocaleString()} into groups`
  ][stage];
  const moving = move === 'running' || move === 'settling';
  /** The row for arranging is there from the start of a step, so that the dots can be shown beside it. */
  const arranging = arrange && !many && (phase === 'working' || path.length > 0) && result?.details !== 'missing';

  return (
    <div data-ds-ui className="float-panel dock" role="group" aria-label="Group and arrange">
      {error && (
        <p className="dock-error" role="alert">
          {error}
        </p>
      )}
      {arranging && (
        <div className="dock-row dock-arrange" role="group" aria-label="Arrange">
          {moving || move === 'off' || !on ? (
            <button
              type="button"
              className="btn step-btn"
              onClick={onStop}
              disabled={!on || move !== 'running'}
              title="The dots come to rest first"
            >
              <StopIcon />
              <span className="two-lines">
                <span>Stop</span>
                <small>{on && moving ? `round ${rounds}` : 'waiting'}</small>
              </span>
            </button>
          ) : (
            <button type="button" className="btn step-btn" onClick={onContinue} title="More rounds, from where it stopped">
              <PlayIcon />
              <span className="two-lines">
                <span>Continue</span>
                <small>{rounds} rounds</small>
              </span>
            </button>
          )}
          <label className="scrub" title={moving ? 'Stop first, then drag to replay the movement' : 'Drag to replay the movement'}>
            <span>Before</span>
            <input
              ref={slider}
              type="range"
              min={0}
              max={1}
              step="any"
              defaultValue={1}
              style={{ '--fill': 1 } as CSSProperties}
              disabled={!on || move !== 'on'}
              aria-label="Movement from before to after"
              onChange={(e) => onScrub(Number(e.target.value))}
            />
            <span>After</span>
          </label>
          {on && shares && (
            <div
              className="dock-figure"
              title="How many of a molecule's most similar molecules are also its nearest dots, and how that has grown. When the curve is flat, more rounds hardly help."
            >
              <Course course={course} />
              <span className="two-lines">
                <span>{percent(shares.now.near)} side by side</span>
                <small>before {percent(shares.before.near)}</small>
              </span>
            </div>
          )}
          <Popover
            name="What matters more"
            title="What matters more when the dots move"
            label={
              <span className="two-lines">
                <span>Balance</span>
                <small>{goals === BALANCED ? 'all alike' : 'your own'}</small>
              </span>
            }
          >
            <div className="popover-head">
              <h3>What matters more?</h3>
              <button type="button" className="link-btn" onClick={() => onGoals(BALANCED)} disabled={goals === BALANCED}>
                Reset
              </button>
            </div>
            <p>Drag the handle towards a corner. The dots follow.</p>
            <BalancePad goals={goals} shown={shares} onGoals={onGoals} />
          </Popover>
          <Switch
            checked={trails}
            onChange={onTrails}
            title="Lines from where the dots were before to where they are now, for the group you point at or select"
          >
            Traces
          </Switch>
        </div>
      )}
      <div className="dock-row dock-main">
        {phase === 'working' ? (
          <div className="dock-steps dock-progress">
            <span role="status">{doing}</span>
            <button type="button" className="link-btn" onClick={onCancel}>
              Cancel
            </button>
            <ol aria-hidden>
              {STAGES.map((name, i) => (
                <li key={name} data-state={i < stage ? 'done' : i === stage ? 'now' : 'next'} />
              ))}
            </ol>
          </div>
        ) : (
          <div className="dock-steps">
            <StepButton
              icon={<ViewIcon />}
              label="Group this view"
              sub={viewSub}
              title={
                on && !mapView
                  ? `The next step: finer groups among the dots in view only, from where they are now${filled}`
                  : 'Colours the dots in view by how similar the molecules really are'
              }
              primary={canView && !canSelected}
              disabled={!idle || !canView}
              onClick={() => onView(mapView ? 'map' : 'step')}
            />
            <StepButton
              icon={<SelectedIcon />}
              label="Group selected"
              sub={selectedSub}
              title={
                on
                  ? `The next step: finer groups among the molecules of the selected groups only, from where the dots are now${filled}`
                  : 'Finds finer groups among the molecules of the selected groups only, wherever they are on the map'
              }
              primary={canSelected}
              disabled={!idle || !canSelected}
              onClick={onSelected}
            />
          </div>
        )}
        <DotsSlider limit={limit} most={most} onLimit={onLimit} exact={exact} onExact={path.length === 0 || onMap ? onExact : null} />
        {on && relimit && !onMap && (
          <button type="button" className="btn" onClick={onRegroup} title="Does this step again with the new number of dots">
            Regroup
          </button>
        )}
        <Switch
          checked={arrange && !many}
          onChange={onArrange}
          disabled={!idle || many || result?.details === 'missing'}
          sub={many ? `up to ${MOST_COMPARED.toLocaleString()} dots` : 'similar dots together'}
          title={
            many
              ? 'So many dots can be grouped, but not moved: that needs all details of every molecule'
              : arrange
                ? 'Every step is rearranged. Switch off to put the dots back to where they were'
                : 'Off: the dots stay where they are and only change colour'
          }
        >
          Arrange
        </Switch>
      </div>
    </div>
  );
}
