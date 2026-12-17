import { useEffect, useRef, useState } from 'react';
import { draw, type Sample } from './pointCloud';

/**
 * The opening of the explainer: one canvas stays on screen while the page
 * scrolls past it, and the scroll position drives what the map does. Four
 * beats, each with its own caption:
 *
 *   0  nine million points arrive
 *   1  dive into one neighbourhood
 *   2  pull back out, then draw everything at once until it turns to mush
 *   3  settle on the readable map the ranking produces
 *
 * With reduced motion the stage renders the finished map and shows all four
 * captions as plain text instead.
 */

export type Beat = { title: string; body: string };

const BEATS: Beat[] = [
  {
    title: 'Nine million molecules',
    body: 'Every point is one real compound from PubChem, placed so that molecules built the same way end up in the same part of the map.',
  },
  {
    title: 'Each speck is a real compound',
    body: 'Zoom in anywhere and the cloud breaks into neighbourhoods: families of molecules that share a skeleton, with the variations spread around it.',
  },
  {
    title: 'Draw them all and you see nothing',
    body: 'A laptop screen has about two million pixels for nine million molecules. Put everything on screen and the points bury each other — the map turns into a solid shape with no structure left to read.',
  },
  {
    title: 'So the map picks what to show',
    body: 'Only a few thousand molecules are drawn at any moment, chosen to stand in for the rest. Which ones to choose is the question this project is about.',
  },
];

const PHASES = BEATS.length;

function easeInOut(t: number): number {
  return t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
}

/** The nearest ancestor that actually scrolls; the app scrolls inside a panel, not the window. */
function scrollParent(el: HTMLElement): HTMLElement | null {
  for (let node = el.parentElement; node; node = node.parentElement) {
    const oy = getComputedStyle(node).overflowY;
    if (oy === 'auto' || oy === 'scroll') return node;
  }
  return null;
}

/**
 * Scroll progress through the stage (0 at its top, 1 when its last pixel leaves)
 * and the height of one screenful, which the sticky panel is sized to.
 */
function useScrollProgress(ref: React.RefObject<HTMLDivElement | null>): [number, number] {
  const [state, setState] = useState<[number, number]>([0, 0]);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const scroller = scrollParent(el);
    const target: HTMLElement | Window = scroller ?? window;
    let raf = 0;
    const measure = () => {
      raf = 0;
      const view = scroller ? scroller.clientHeight : window.innerHeight;
      const top = scroller
        ? el.getBoundingClientRect().top - scroller.getBoundingClientRect().top
        : el.getBoundingClientRect().top;
      const travel = el.offsetHeight - view;
      setState([travel <= 0 ? 0 : Math.min(1, Math.max(0, -top / travel)), view]);
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(measure);
    };
    measure();
    target.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    const obs = new ResizeObserver(onScroll);
    obs.observe(el);
    return () => {
      target.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      obs.disconnect();
      if (raf) cancelAnimationFrame(raf);
    };
  }, [ref]);
  return state;
}

type StageProps = {
  sample: Sample | null;
  ramp: [number, number];
  reducedMotion: boolean;
};

/** Where the camera dives in beat 1 — a dense neighbourhood, picked from the data. */
function focusPoint(sample: Sample): { cx: number; cy: number } {
  const cells = 24;
  const counts = new Uint32Array(cells * cells);
  const s = sample.scale;
  for (let i = 0; i < sample.count; i += 1) {
    const cx = Math.min(cells - 1, Math.floor((sample.random[i * 2] / s) * cells));
    const cy = Math.min(cells - 1, Math.floor((sample.random[i * 2 + 1] / s) * cells));
    counts[cy * cells + cx] += 1;
  }
  let best = 0;
  for (let i = 1; i < counts.length; i += 1) if (counts[i] > counts[best]) best = i;
  return { cx: ((best % cells) + 0.5) / cells, cy: (Math.floor(best / cells) + 0.5) / cells };
}

export function ScrollStage({ sample, ramp, reducedMotion }: StageProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [progress, viewport] = useScrollProgress(wrapRef);
  const p = reducedMotion ? 1 : progress;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !sample) return;

    const focus = focusPoint(sample);
    const beat = Math.min(PHASES - 1, Math.floor(p * PHASES));
    const t = easeInOut(Math.min(1, (p * PHASES) % 1 || (p >= 1 ? 1 : 0)));

    let budget = sample.count;
    let size = 1.3;
    let view = { cx: 0.5, cy: 0.5, zoom: 1 };

    if (reducedMotion) {
      budget = Math.round(sample.count * 0.12);
      size = 1.6;
    } else if (beat === 0) {
      budget = Math.round(sample.count * (0.05 + 0.95 * t)); // the cloud arrives, never from nothing
    } else if (beat === 1) {
      const zoom = 1 + t * 5; // dive into one neighbourhood
      view = { cx: 0.5 + (focus.cx - 0.5) * t, cy: 0.5 + (focus.cy - 0.5) * t, zoom };
      size = 1.3 + t * 2.2;
    } else if (beat === 2) {
      const zoom = 6 - t * 5; // pull back out, and let the points swell into a blob
      view = { cx: 0.5 + (focus.cx - 0.5) * (1 - t), cy: 0.5 + (focus.cy - 0.5) * (1 - t), zoom };
      size = 3.5 - t * 2.2 + t * 7.5; // points swell until they bury each other
    } else {
      // Settle: the point size comes back down and only the best-ranked stay.
      size = 8.8 - t * 7.2;
      budget = Math.round(sample.count * (1 - t * 0.88));
    }

    draw(canvas, sample, { budget, order: beat === 3 ? 'ranked' : 'random', size, ramp, view });
  }, [sample, p, ramp, reducedMotion]);

  if (reducedMotion) {
    return (
      <div className="ex-stage-static" ref={wrapRef}>
        <canvas ref={canvasRef} className="ex-canvas" aria-hidden />
        <div className="ex-stage-static-text">
          {BEATS.map((b) => (
            <section key={b.title}>
              <h2>{b.title}</h2>
              <p>{b.body}</p>
            </section>
          ))}
        </div>
      </div>
    );
  }

  const active = Math.min(PHASES - 1, Math.floor(p * PHASES));

  return (
    <div
      className="ex-stage"
      ref={wrapRef}
      style={viewport ? { height: viewport * (PHASES + 0.4) } : undefined}
    >
      <div className="ex-stage-sticky" style={viewport ? { height: viewport } : undefined}>
        <canvas ref={canvasRef} className="ex-canvas ex-stage-canvas" aria-hidden />
        <div className="ex-stage-captions">
          {BEATS.map((b, i) => (
            <div key={b.title} className="ex-beat" data-active={i === active} aria-hidden={i !== active}>
              <h2>{b.title}</h2>
              <p>{b.body}</p>
            </div>
          ))}
        </div>
        <div className="ex-stage-progress" aria-hidden>
          {BEATS.map((b, i) => (
            <span key={b.title} data-done={i <= active} />
          ))}
        </div>
      </div>
      {/* The captions are read by screen readers here, in order, without the animation. */}
      <div className="ex-sr-only">
        {BEATS.map((b) => (
          <section key={b.title}>
            <h2>{b.title}</h2>
            <p>{b.body}</p>
          </section>
        ))}
      </div>
    </div>
  );
}
