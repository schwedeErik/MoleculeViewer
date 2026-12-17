import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { SmilesStructure } from '../SmilesStructure';
import { useTheme } from '../theme';
import { ThemeToggle, Wordmark } from '../ui';
import { draw, gridCoverage, loadSample, type Sample } from './pointCloud';
import { ScrollStage } from './ScrollStage';
import './explainer.css';

const BASE = import.meta.env.BASE_URL ?? '/';
const DATASET = 'pubchem9m';

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(
    () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
  );
  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    if (!mq) return;
    const onChange = () => setReduced(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);
  return reduced;
}

function useSample(): Sample | null {
  const [sample, setSample] = useState<Sample | null>(null);
  useEffect(() => {
    let alive = true;
    void loadSample(BASE, DATASET)
      .then((s) => alive && setSample(s))
      .catch(() => alive && setSample(null));
    return () => {
      alive = false;
    };
  }, []);
  return sample;
}

/**
 * The slice of viridis that stays legible on the current background: its dark
 * purple end vanishes on the dark theme, its yellow end on the light one.
 */
function useRamp(): [number, number] {
  const theme = useTheme();
  return theme === 'dark' ? [0.3, 1] : [0, 0.7];
}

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

/** The one interactive moment: the same budget spent two ways. */
function BudgetComparison({ sample, total }: { sample: Sample | null; total: string }) {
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

export function Explainer({ onOpenMap }: { onOpenMap: () => void }) {
  const sample = useSample();
  const ramp = useRamp();
  const reducedMotion = useReducedMotion();
  const examples = sample?.examples.slice(0, 4) ?? [];
  const total = sample ? sample.moleculesTotal.toLocaleString() : '9,000,000';

  return (
    <div className="ex">
      <header className="ex-bar">
        <Wordmark />
        <div className="ex-bar-right">
          <button type="button" className="ex-link" onClick={onOpenMap}>
            Open the map
          </button>
          <ThemeToggle />
        </div>
      </header>

      <ScrollStage sample={sample} ramp={ramp} reducedMotion={reducedMotion} />

      <section className="ex-scene">
        <div className="ex-scene-text">
          <h2>What the map is made of</h2>
          <p>
            A computer cannot compare molecules by looking at them, so every compound is turned into
            a long row of numbers that captures how it is built. Those rows are squeezed down to two
            numbers each, which become a position on the map.
          </p>
          <p>
            Similar rows end up close together, so the arms, clusters and gaps you scrolled through
            are real features of the chemistry rather than decoration.
          </p>
        </div>
        <div className="ex-structures">
          {examples.map((smiles) => (
            <div key={smiles} className="ex-structure">
              <SmilesStructure smiles={smiles} width={190} height={150} alt="" />
            </div>
          ))}
        </div>
      </section>

      <section className="ex-scene ex-scene-key">
        <div className="ex-scene-text">
          <h2>Which molecules do you draw?</h2>
          <p>
            Every molecule gets a rank, and the map draws the best-ranked ones that fall inside the
            view. The live map ranks them so the first few spread across the whole of chemical space
            instead of landing wherever the crowd is. Here is that order against plain random
            picking, on the same budget.
          </p>
        </div>
        <BudgetComparison sample={sample} total={total} />
      </section>

      <section className="ex-scene ex-scene-stacked">
        <div className="ex-scene-text">
          <h2>How do you know a ranking is any good?</h2>
          <p>
            By checking it against things it was never told about. A ranking built on one description
            of a molecule is scored using a different one: does the handful of molecules on screen
            still cover the chemistry, keep the rare structures, and match the properties of the full
            dataset? Scoring a ranking with the very thing it was built to optimise proves nothing.
          </p>
          <p>
            Measured that way, picking at random turns out to be a strong baseline that several
            carefully built rankings fail to beat. The benchmark behind this project measures nine
            orderings across a quarter of a million molecules to find the ones that genuinely do —
            and reports honestly where they do not.
          </p>
        </div>
      </section>

      <section className="ex-close">
        <h2>Have a look</h2>
        <p>
          {total} molecules from PubChem are on the map, alongside ChEMBL and ZINC. Click any point
          to see the compound it stands for.
        </p>
        <button type="button" className="ex-cta" onClick={onOpenMap}>
          Open the map
        </button>
      </section>
    </div>
  );
}
