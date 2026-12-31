import { useRef, type KeyboardEvent, type PointerEvent } from 'react';
import { BALANCED, type Goals } from './layout';
import type { MoveReply } from './layout.worker';
import { K } from './neighbours';

/** Size of the drawing, and the corners of the triangle in it. */
const [WIDTH, HEIGHT] = [200, 178];
const CORNERS: Record<keyof Goals, [number, number]> = {
  near: [WIDTH / 2, 6],
  overall: [6, HEIGHT - 6],
  stay: [WIDTH - 6, HEIGHT - 6]
};
const NAMES = Object.keys(CORNERS) as (keyof Goals)[];
/** Closer to the middle than this, the handle snaps to it. */
const SNAP = 0.05;

const LABELS: Record<keyof Goals, { label: string; title: string }> = {
  near: {
    label: 'Similar ones side by side',
    title: `How many of a molecule's ${K} most similar molecules are also its ${K} nearest dots`
  },
  overall: {
    label: 'Similar groups near',
    title: 'Take three random molecules: how often is the one more similar to the first also nearer to it? Guessing gets 50%'
  },
  stay: {
    label: 'Dots stay in place',
    title: "How far a typical dot has moved, as a share of the view's width"
  }
};

const percent = (v: number) => `${Math.round(v * 100)}%`;

/** The goals compete: they share a whole. A third each is the middle of each goal's own scale, and all of it the end. */
const shareOf = (goal: number) => (goal <= 0.5 ? goal / 1.5 : 1 / 3 + (goal - 0.5) / 0.75);
const goalOf = (share: number) => (share <= 1 / 3 ? share * 1.5 : 0.5 + (share - 1 / 3) * 0.75);

function sharesOf(goals: Goals): Goals {
  const sum = NAMES.reduce((s, name) => s + shareOf(goals[name]), 0) || 1;
  return { near: shareOf(goals.near) / sum, overall: shareOf(goals.overall) / sum, stay: shareOf(goals.stay) / sum };
}
function goalsOf(shares: Goals): Goals {
  if (NAMES.every((name) => Math.abs(shares[name] - 1 / 3) < SNAP)) return BALANCED;
  return { near: goalOf(shares.near), overall: goalOf(shares.overall), stay: goalOf(shares.stay) };
}

/** The shares at a point of the drawing; outside of the triangle those at its nearest edge, roughly. */
function sharesAt(x: number, y: number): Goals {
  const [[ax, ay], [bx, by], [cx, cy]] = [CORNERS.near, CORNERS.overall, CORNERS.stay];
  const whole = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
  const near = Math.max(0, ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / whole);
  const overall = Math.max(0, ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / whole);
  const stay = Math.max(0, 1 - near - overall);
  const sum = near + overall + stay;
  return { near: near / sum, overall: overall / sum, stay: stay / sum };
}

/** What matters when the dots move: one handle between three goals, the closer to a corner the more. */
export function BalancePad({
  goals,
  shown,
  onGoals
}: {
  goals: Goals;
  /** How well the goals are met. */
  shown: MoveReply['shares'];
  onGoals: (goals: Goals) => void;
}) {
  const pad = useRef<SVGSVGElement>(null);
  const shares = sharesOf(goals);
  const at = (axis: 0 | 1) => NAMES.reduce((sum, name) => sum + shares[name] * CORNERS[name][axis], 0);
  const met = shown && {
    near: `${percent(shown.now.near)}, before ${percent(shown.before.near)}`,
    overall: `${percent(shown.now.overall)}, before ${percent(shown.before.overall)}`,
    stay: `moved ${percent(shown.now.moved)}`
  };

  const drag = (e: PointerEvent) => {
    if (e.type === 'pointerdown') pad.current!.setPointerCapture(e.pointerId);
    else if (!e.buttons) return;
    const { left, top, width, height } = pad.current!.getBoundingClientRect();
    onGoals(goalsOf(sharesAt(((e.clientX - left) / width) * WIDTH, ((e.clientY - top) / height) * HEIGHT)));
  };
  /** One goal gets this share, and the others keep their proportions. */
  const give = (name: keyof Goals, share: number) => {
    const rest = 1 - shares[name];
    const next = { ...shares, [name]: share };
    for (const other of NAMES) if (other !== name) next[other] = ((rest > 0 ? shares[other] / rest : 1 / 2)) * (1 - share);
    onGoals(goalsOf(next));
  };
  /** The arrow keys take larger steps than the snapping to the middle. */
  const onKey = (name: keyof Goals) => (e: KeyboardEvent) => {
    const step = { ArrowUp: 0.1, ArrowRight: 0.1, ArrowDown: -0.1, ArrowLeft: -0.1 }[e.key];
    if (!step) return;
    e.preventDefault();
    give(name, Math.min(1, Math.max(0, shares[name] + step)));
  };

  /** Lines on which one goal has the same share. */
  const grid = NAMES.flatMap((name) => {
    const [one, two] = NAMES.filter((other) => other !== name);
    return [0.25, 0.5, 0.75].map((share) => {
      const mix = (other: keyof Goals) => [0, 1].map((a) => CORNERS[name][a] * share + CORNERS[other][a] * (1 - share)).join(' ');
      return `M${mix(one)}L${mix(two)}`;
    });
  });

  return (
    <div className="balance">
      {NAMES.map((name) => (
        <label key={name} className={`balance-${name}`} title={LABELS[name].title}>
          <input
            type="range"
            min={0}
            max={1}
            step="any"
            value={shares[name]}
            onKeyDown={onKey(name)}
            onChange={(e) => give(name, Number(e.target.value))}
          />
          <span>{LABELS[name].label}</span>
          <small>{met?.[name] ?? ' '}</small>
        </label>
      ))}
      <svg ref={pad} viewBox={`0 0 ${WIDTH} ${HEIGHT}`} onPointerDown={drag} onPointerMove={drag} aria-hidden>
        <path className="balance-area" d={`M${NAMES.map((name) => CORNERS[name].join(' ')).join('L')}Z`} />
        <path className="balance-grid" d={grid.join('')} />
        <circle className="balance-middle" cx={(CORNERS.near[0] + CORNERS.overall[0] + CORNERS.stay[0]) / 3} cy={(CORNERS.near[1] + 2 * CORNERS.stay[1]) / 3} r={3} />
        <circle className="balance-handle" cx={at(0)} cy={at(1)} r={9} />
      </svg>
    </div>
  );
}
