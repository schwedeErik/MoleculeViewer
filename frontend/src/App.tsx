import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { isStatic, loadDatasetsCatalog } from './config';
import { DatasetPreview } from './DatasetPreview';
import { DatasetUpload } from './DatasetUpload';
import { DeepscatterView } from './DeepscatterView';
import { LegalFooter } from './LegalFooter';
import { ScatterplotView } from './ScatterplotView';
import { SmilesStructure } from './SmilesStructure';
import { useAppStore } from './store';
import { embeddingMethodLabel, type DatasetInfo } from './types';
import { ThemeToggle, Wordmark } from './ui';

/** Loaded only when the explainer is opened, so the map's bundle stays small. */
const Explainer = lazy(() =>
  import('./explainer/Explainer').then((m) => ({ default: m.Explainer }))
);

/** The explainer lives at #/about so the link survives a reload on static hosting. */
function useHashRoute(): [string, (hash: string) => void] {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const onChange = () => setHash(window.location.hash);
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return [hash, (next: string) => { window.location.hash = next; }];
}

export function App() {
  const [hash, setHash] = useHashRoute();

  if (hash === '#/about') {
    return (
      <div className="app">
        <main className="app-main">
          <Suspense fallback={<div className="empty-state">Loading…</div>}>
            <Explainer onOpenMap={() => setHash('')} />
          </Suspense>
        </main>
        <LegalFooter />
      </div>
    );
  }

  return (
    <div className="app">
      <main className="app-main">
        <AppScreens onOpenExplainer={() => setHash('#/about')} />
      </main>
      <LegalFooter />
    </div>
  );
}

const compactCount = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 });

/** What to know about the load order of a map; nothing for a random one, which is the usual. */
function ordersLabel(orders: DatasetInfo['deepscatter_orders']): string | null {
  const o = orders ?? [];
  if (o.includes('ranked') && o.includes('shuffled')) return 'Ranked and shuffled load order';
  if (o.includes('ranked')) return 'Ranked load order';
  if (o.includes('shuffled')) return null;
  return 'Map tiles not built yet';
}

function AppScreens({ onOpenExplainer }: { onOpenExplainer: () => void }) {
  const apiBase = useAppStore((s) => s.apiBase);
  const datasetSlug = useAppStore((s) => s.datasetSlug);
  const setDatasetSlug = useAppStore((s) => s.setDatasetSlug);

  const [screen, setScreen] = useState<'setup' | 'deepscatter' | 'mvt'>('setup');
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [selectedSlug, setSelectedSlug] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDatasets = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data: DatasetInfo[] = await loadDatasetsCatalog();
      setDatasets(data);
      setSelectedSlug((prev) => {
        if (prev && data.some((d) => d.slug === prev)) return prev;
        if (datasetSlug && data.some((d) => d.slug === datasetSlug)) return datasetSlug;
        const preferred = data.find((d) => d.slug === 'chembl13m');
        return preferred?.slug ?? data[0]?.slug ?? '';
      });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, [datasetSlug]);

  useEffect(() => {
    void loadDatasets();
  }, [loadDatasets]);

  const selectedDataset = datasets.find((d) => d.slug === selectedSlug);

  if (screen === 'deepscatter' && datasetSlug) {
    const active = datasets.find((d) => d.slug === datasetSlug);
    const allowLegacy = !isStatic && !active?.deepscatter_only;
    return (
      <DeepscatterView
        onBack={() => setScreen('setup')}
        onOpenLegacyMvt={allowLegacy ? () => setScreen('mvt') : undefined}
      />
    );
  }

  if (screen === 'mvt' && datasetSlug) {
    return <ScatterplotView onBack={() => setScreen('deepscatter')} />;
  }

  const canOpenDataset = (d: DatasetInfo | undefined) =>
    Boolean(d && (d.molecule_count > 0 || (d.deepscatter_orders?.length ?? 0) > 0));
  const canOpen = !loading && !error && canOpenDataset(selectedDataset);

  function openMap(slug: string) {
    setDatasetSlug(slug);
    setScreen('deepscatter');
  }

  async function handleDelete() {
    if (!selectedDataset) return;
    const msg = `Delete "${selectedDataset.name}" and its ${selectedDataset.molecule_count.toLocaleString()} molecules? This cannot be undone.`;
    if (!window.confirm(msg)) return;

    setDeleting(true);
    setError(null);
    try {
      const res = await fetch(
        `${apiBase}/datasets/${encodeURIComponent(selectedDataset.slug)}`,
        { method: 'DELETE' }
      );
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        const detail = (body as { detail?: string }).detail;
        throw new Error(detail ?? `Could not delete the dataset (HTTP ${res.status}).`);
      }
      if (datasetSlug === selectedDataset.slug) {
        setDatasetSlug(null);
      }
      await loadDatasets();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setDeleting(false);
    }
  }

  const totalMolecules = datasets.reduce((sum, d) => sum + d.molecule_count, 0);

  return (
    <div className="start">
      <section className="start-intro">
        <div className="panel-heading">
          <Wordmark />
          <ThemeToggle />
        </div>
        <h1 className="start-title">Maps of chemical space</h1>
        <p className="start-lede">
          Each point is a molecule, placed near similar ones: their MoLFormer embeddings are projected
          to 2D with UMAP. A small part loads first and zooming in adds more, so the overview stays
          readable from millions of points down to single structures.
        </p>
        <button type="button" className="start-tour" onClick={onOpenExplainer}>
          <span className="start-tour-molecule" aria-hidden>
            <SmilesStructure smiles="CC(=O)OC1=CC=CC=C1C(=O)O" width={84} height={84} alt="" />
          </span>
          <span className="start-tour-text">
            <span className="start-tour-eyebrow">Scroll-through tour</span>
            <span className="start-tour-title">How this works</span>
            <span className="start-tour-body">
              Follow aspirin from a 3D molecule to its embedding, onto the map of nine million and
              into the group of molecules like it.
            </span>
          </span>
          <span className="start-tour-arrow" aria-hidden>
            →
          </span>
        </button>
        <ul className="start-meta">
          <li>
            <strong>Hover</strong> a point to see its structure
          </li>
          <li>
            <strong>Click</strong> a point for its SMILES and id
          </li>
          <li>
            <strong>Scroll</strong> to zoom, <strong>drag</strong> to pan
          </li>
          <li>
            <strong>Group</strong> what you see, then <strong>arrange</strong> it to bring similar
            molecules together
          </li>
        </ul>
      </section>

      <section className="start-panel" aria-labelledby="datasets-heading">
        <div className="panel-heading">
          <h2 id="datasets-heading">Datasets</h2>
          {datasets.length > 0 && (
            <span className="hint">
              {totalMolecules.toLocaleString()} molecules in {datasets.length}{' '}
              {datasets.length === 1 ? 'dataset' : 'datasets'}
            </span>
          )}
        </div>

        <div className="dataset-list" role="radiogroup" aria-labelledby="datasets-heading">
          {loading ? (
            <div className="empty-state">Loading datasets…</div>
          ) : error && datasets.length === 0 ? (
            <div className="empty-state">
              <div className="msg-error">Could not load the dataset list: {error}</div>
              <button
                type="button"
                className="btn"
                style={{ marginTop: 12 }}
                onClick={() => void loadDatasets()}
              >
                Try again
              </button>
            </div>
          ) : datasets.length === 0 ? (
            <div className="empty-state">
              {isStatic ? 'No datasets are published yet.' : 'No datasets yet. Import a CSV below.'}
            </div>
          ) : (
            datasets.map((d) => {
              const orders = ordersLabel(d.deepscatter_orders);
              const firstOrder = d.deepscatter_orders?.includes('ranked')
                ? 'ranked'
                : d.deepscatter_orders?.[0];
              return (
                <button
                  key={d.slug}
                  type="button"
                  role="radio"
                  aria-checked={d.slug === selectedSlug}
                  className="dataset-row"
                  onClick={() => setSelectedSlug(d.slug)}
                  onDoubleClick={() => canOpenDataset(d) && openMap(d.slug)}
                >
                  {firstOrder ? (
                    <DatasetPreview slug={d.slug} order={firstOrder} />
                  ) : (
                    <span className="dataset-preview" aria-hidden />
                  )}
                  <span>
                    <span className="dataset-name">{d.name}</span>
                    <span className="dataset-sub" style={{ display: 'block' }}>
                      {embeddingMethodLabel(d.embedding_method)}
                    </span>
                    {orders && (
                      <span className="dataset-sub" style={{ display: 'block' }}>
                        {orders}
                      </span>
                    )}
                  </span>
                  <span className="dataset-count" title={`${d.molecule_count.toLocaleString()} molecules`}>
                    <strong>{compactCount.format(d.molecule_count)}</strong>
                    molecules
                  </span>
                </button>
              );
            })
          )}
        </div>

        {error && datasets.length > 0 && <div className="msg-error">{error}</div>}

        <div className="start-actions">
          <button
            type="button"
            className="btn btn-primary"
            disabled={!canOpen}
            onClick={() => selectedSlug && openMap(selectedSlug)}
          >
            {selectedDataset ? `Open ${selectedDataset.name}` : 'Open map'}
          </button>
          {!isStatic && selectedDataset && (
            <button
              type="button"
              className="btn btn-danger"
              disabled={deleting}
              onClick={() => void handleDelete()}
            >
              {deleting ? 'Deleting…' : 'Delete dataset'}
            </button>
          )}
        </div>

        {!isStatic && (
          <DatasetUpload
            apiBase={apiBase}
            onUploaded={(dataset) => {
              void loadDatasets();
              setSelectedSlug(dataset.slug);
            }}
          />
        )}
      </section>
    </div>
  );
}
