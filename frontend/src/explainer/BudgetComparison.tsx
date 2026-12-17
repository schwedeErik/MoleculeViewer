import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { useTheme } from '../theme';
import { draw, gridCoverage, type Sample } from './pointCloud';
import './compare.css';

/**
 * Random vs ranked load order on the same budget, with a slider.
 *
 * Hidden for now (see SHOW_LOAD_ORDER_COMPARISON in Explainer.tsx): it will come
 * back with the results of the MoLFormer + kernel herding ranking. The section
 * that frames it lives next to the flag; this file holds only the figure, and
 * is a separate chunk that is not downloaded while the flag is off.
 */

/** The app's accent colour, so the canvas follows the light/dark theme. */
function useAccent(): string {
  const theme = useTheme();
  return useMemo(
    () => getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#35b779',
    [theme]
  );
}

/** Redraws on resize; `redraw` is called with the canvas once it has a size. */
function useCanvas(redraw: (canvas: HTMLCanvasElement) => void) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const cb = useRef(redraw);
  cb.current = redraw;
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const run = () => cb.current(el);
    run();
    const obs = new ResizeObserver(run);
    obs.observe(el);
    return () => obs.disconnect();
  });
  return ref;
}

export function BudgetComparison({ sample, total }: { sample: Sample | null; total: string }) {
  const [budget, setBudget] = useState(2000);
  const sliderId = useId();
  // One colour on both sides: the only difference between the panels should be
  // which molecules are drawn, never how they are coloured.
  const ink = useAccent();

  const randomRef = useCanvas((canvas) => {
    if (sample) draw(canvas, sample, { budget, order: 'random', size: 1.8, flat: ink });
  });
  const rankedRef = useCanvas((canvas) => {
    if (sample) draw(canvas, sample, { budget, order: 'ranked', size: 1.8, flat: ink });
  });

  const coverage = useMemo(() => {
    if (!sample) return null;
    return {
      random: gridCoverage(sample, budget, 'random'),
      ranked: gridCoverage(sample, budget, 'ranked'),
    };
  }, [sample, budget]);

  const pct = (v: number) => `${Math.round(v * 100)}%`;

  return (
    <div className="ex-compare">
      <div className="ex-compare-grid">
        <figure className="ex-panel">
          <canvas ref={randomRef} className="ex-canvas" aria-hidden />
          <figcaption>
            <span>Picked at random</span>
            {coverage && <strong className="ex-num">{pct(coverage.random)} of the map covered</strong>}
          </figcaption>
        </figure>
        <figure className="ex-panel ex-panel-key">
          <canvas ref={rankedRef} className="ex-canvas" aria-hidden />
          <figcaption>
            <span>Picked by rank</span>
            {coverage && <strong className="ex-num">{pct(coverage.ranked)} of the map covered</strong>}
          </figcaption>
        </figure>
      </div>

      <div className="ex-control">
        <label htmlFor={sliderId}>Molecules the screen may draw</label>
        <input
          id={sliderId}
          type="range"
          min={200}
          max={20000}
          step={200}
          value={budget}
          onChange={(e) => setBudget(Number(e.target.value))}
        />
        <output htmlFor={sliderId} className="ex-num">
          {budget.toLocaleString()} of {total}
        </output>
      </div>
      <p className="ex-note">
        Both sides draw the same number of molecules from the same dataset. Below about a thousand,
        spreading out covers a little more of the map. Push the slider higher and picking at random
        pulls ahead — an even spread keeps stepping around the crowded regions where most molecules
        actually live. That was not the expected result, and it is where the research part of this
        project starts.
      </p>
    </div>
  );
}
