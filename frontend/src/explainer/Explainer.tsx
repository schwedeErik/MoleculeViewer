import { useEffect, useState } from 'react';
import { ThemeToggle, Wordmark } from '../ui';
import { loadSample, type Sample } from './pointCloud';
import { ScrollStage } from './ScrollStage';
import './explainer.css';

const BASE = import.meta.env.BASE_URL ?? '/';
const DATASET = 'pubchem9m';

/*
 * The page is the scroll animation alone. The random-vs-ranked load-order
 * comparison (BudgetComparison.tsx, compare.css) is kept but not shown: it
 * comes back, with a section on how rankings are evaluated, once the new
 * ranking is in. Render it lazily (React.lazy) so its chunk loads only then.
 */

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

export function Explainer({ onOpenMap }: { onOpenMap: () => void }) {
  const sample = useSample();
  const reducedMotion = useReducedMotion();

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

      <ScrollStage sample={sample} reducedMotion={reducedMotion} onOpenMap={onOpenMap} />
    </div>
  );
}
