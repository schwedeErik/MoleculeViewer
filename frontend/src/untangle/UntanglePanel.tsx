import { useEffect, useRef, useState, type CSSProperties, type MouseEvent } from 'react';
import { SmilesStructure } from '../SmilesStructure';
import { useTheme } from '../theme';
import { MAX_IN_VIEW, groupColor, type GroupInfo, type UntangleState } from './useUntangle';

/** Groups with a drawing in the legend, largest first. */
const DRAWN = 6;
/** After a click on a card the pointer has to move this far (CSS px) before it points at a card again. */
const MOVED_ON = 10;

/** Two significant digits: the count is an estimate. */
function about(n: number): string {
  if (n < 100) return String(Math.round(n));
  const p = 10 ** (Math.floor(Math.log10(n)) - 1);
  return (Math.round(n / p) * p).toLocaleString();
}

/** Button bar at the bottom of the map. */
export function UntanglePanel({
  state,
  onShow,
  onRestore
}: {
  state: UntangleState;
  onShow: () => void;
  onRestore: () => void;
}) {
  const { inView, phase, stale, result, error } = state;
  if (inView === null) return null;
  const tooMany = inView > MAX_IN_VIEW;
  const on = phase === 'on';
  const again = on && stale;

  let text = 'Colours the molecules in view by how similar they really are';
  if (error) text = error;
  else if (on && result) {
    text = result.complete ? '' : `Random ${result.shown.toLocaleString()} of the molecules in view`;
  } else if (tooMany) {
    text = `Zoom in first: ${about(inView)} molecules in view, ${MAX_IN_VIEW.toLocaleString()} at most`;
  }

  return (
    <div data-ds-ui className="float-panel untangle-panel" role="group" aria-label="Similar groups">
      {(!on || again) && (
        <button
          type="button"
          className="btn btn-primary"
          onClick={onShow}
          disabled={tooMany || phase === 'working' || phase === 'returning'}
        >
          {phase === 'working' ? 'Finding groups…' : again ? 'Update groups' : 'Show similar groups'}
        </button>
      )}
      {on && (
        <button type="button" className="btn" onClick={onRestore} title="Escape">
          Back to map
        </button>
      )}
      <span
        role="status"
        aria-live="polite"
        title={result ? `Loaded in ${Math.round(result.loadMs)} ms, computed in ${Math.round(result.computeMs)} ms` : undefined}
      >
        {text}
      </span>
    </div>
  );
}

function GroupCard({
  group,
  label,
  color,
  pinned,
  lookupSmiles,
  onPoint,
  onLeave,
  onPin
}: {
  group: GroupInfo;
  label: string;
  color: string;
  pinned: boolean;
  lookupSmiles: (rank: number) => Promise<string | null>;
  onPoint: (e: MouseEvent) => void;
  onLeave: () => void;
  onPin: (e: MouseEvent) => void;
}) {
  const [smiles, setSmiles] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setSmiles(null);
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
      aria-pressed={pinned}
      aria-label={`${label}, ${group.size} molecules`}
      onPointerMove={onPoint}
      onPointerLeave={onLeave}
      onClick={onPin}
    >
      {smiles ? (
        <SmilesStructure smiles={smiles} width={126} height={84} alt={`Typical molecule of ${label}`} />
      ) : (
        <div style={{ height: 84 }} />
      )}
      <span className="group-card-label">
        <span className="group-swatch" />
        {group.size.toLocaleString()} molecules
      </span>
    </button>
  );
}

/**
 * Legend for the group colours: a typical structure of the largest groups, or of
 * the chosen group and those most similar to it. Takes the place of the rank legend.
 */
export function GroupsPanel({
  state,
  lookupSmiles,
  onFocus,
  onPin
}: {
  state: UntangleState & { result: NonNullable<UntangleState['result']> };
  lookupSmiles: (rank: number) => Promise<string | null>;
  /** Group to make stand out while the pointer is on its card, or -1. */
  onFocus: (group: number) => void;
  /** Group to keep standing out, or -1. */
  onPin: (group: number) => void;
}) {
  const theme = useTheme();
  const { pinned } = state;
  const { groups } = state.result;
  const chosen = groups[pinned];
  /** Where a card was clicked. The cards change then, and the one that ends up under the pointer was not pointed at. */
  const clicked = useRef<{ x: number; y: number } | null>(null);
  const point = (g: number, { clientX: x, clientY: y }: MouseEvent) => {
    if (clicked.current && Math.hypot(x - clicked.current.x, y - clicked.current.y) < MOVED_ON) return;
    clicked.current = null;
    onFocus(g);
  };
  const pin = (g: number, { clientX: x, clientY: y }: MouseEvent) => {
    clicked.current = { x, y };
    onFocus(-1);
    onPin(g);
  };
  const card = (g: number) => (
    <GroupCard
      key={g}
      group={groups[g]}
      label={`Group ${g + 1}`}
      color={groupColor(theme, groups[g].color)}
      pinned={pinned === g}
      lookupSmiles={lookupSmiles}
      onPoint={(e) => point(g, e)}
      onLeave={() => onFocus(-1)}
      onPin={(e) => pin(pinned === g ? -1 : g, e)}
    />
  );
  return (
    <section data-ds-ui className="float-panel groups-panel" aria-label="Groups of similar molecules">
      <h2>{chosen ? 'Most similar groups' : 'Groups of similar molecules'}</h2>
      <div className="groups-grid">{(chosen ? [pinned, ...chosen.similar] : groups.slice(0, DRAWN).map((_, g) => g)).map(card)}</div>
      {chosen ? (
        <>
          <div>The group you chose, then those most similar to it, closest first. The map cannot show this: groups side by side there may be unrelated.</div>
          <button type="button" className="btn" onClick={(e) => pin(-1, e)}>
            Show the largest groups
          </button>
        </>
      ) : (
        <>
          <div>Point at a dot or a drawing to see its group, with the most similar groups fainter. Click to keep it.</div>
          {groups.length > DRAWN && (
            <div>
              These are the {DRAWN} largest of {groups.length} groups.
            </div>
          )}
        </>
      )}
    </section>
  );
}
