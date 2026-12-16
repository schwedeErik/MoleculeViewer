import { useState } from 'react';
import { ChevronIcon } from './ui';
import type { DatasetInfo } from './types';

function slugify(name: string): string {
  return name
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 64);
}

type DatasetUploadProps = {
  apiBase: string;
  onUploaded: (dataset: DatasetInfo) => void;
};

type JobStatus = {
  job_id: string;
  status: 'queued' | 'running' | 'done' | 'error';
  phase?: string;
  progress?: number;
  message?: string;
  error?: string | null;
  dataset?: DatasetInfo | null;
};

function xhrFormUpload(
  url: string,
  form: FormData,
  onUploadProgress: (pct: number) => void
): Promise<JobStatus> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    xhr.responseType = 'json';
    xhr.upload.onprogress = (ev) => {
      if (!ev.lengthComputable) return;
      onUploadProgress(Math.round((100 * ev.loaded) / ev.total));
    };
    xhr.onload = () => {
      const body = xhr.response ?? {};
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(body as JobStatus);
        return;
      }
      const detail = (body as { detail?: string | { msg: string }[] }).detail;
      const message =
        typeof detail === 'string'
          ? detail
          : Array.isArray(detail)
            ? detail.map((d) => d.msg).join('; ')
            : `Upload failed (${xhr.status})`;
      reject(new Error(message));
    };
    xhr.onerror = () => reject(new Error('Network error during upload'));
    xhr.send(form);
  });
}

async function pollJob(apiBase: string, jobId: string, onProgress: (job: JobStatus) => void) {
  for (;;) {
    const res = await fetch(`${apiBase}/datasets/jobs/${encodeURIComponent(jobId)}`);
    if (!res.ok) throw new Error(`Failed to poll job (${res.status})`);
    const job = (await res.json()) as JobStatus;
    onProgress(job);
    if (job.status === 'done') return job;
    if (job.status === 'error') {
      throw new Error(job.error || job.message || 'Import failed');
    }
    await new Promise((r) => setTimeout(r, 800));
  }
}

export function DatasetUpload({ apiBase, onUploaded }: DatasetUploadProps) {
  const [name, setName] = useState('');
  const [slug, setSlug] = useState('');
  const [slugTouched, setSlugTouched] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  /** Deepscatter-only skips Postgres + deck.gl / MVT (recommended for large CSVs). */
  const [deepscatterOnly, setDeepscatterOnly] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [phaseLabel, setPhaseLabel] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const canUpload = Boolean(name.trim() && slug.trim() && file && !uploading);

  async function handleUpload() {
    if (!file) return;
    setUploading(true);
    setError(null);
    setSuccess(null);
    setProgress(0);
    setPhaseLabel('Uploading CSV…');

    const form = new FormData();
    form.append('file', file);
    form.append('slug', slug.trim());
    form.append('name', name.trim());
    form.append('embedding_method', 'maccs');
    form.append('renderer', deepscatterOnly ? 'deepscatter' : 'full');

    try {
      // Upload = 0–35% of the bar; build job = 35–100%.
      const started = await xhrFormUpload(`${apiBase}/datasets`, form, (pct) => {
        setProgress(Math.round(pct * 0.35));
        setPhaseLabel(`Uploading CSV… ${pct}%`);
      });
      if (!started.job_id) {
        throw new Error('Server did not return a job id');
      }
      setProgress(Math.max(35, started.progress ?? 35));
      setPhaseLabel(started.message || 'Import started…');

      const finished = await pollJob(apiBase, started.job_id, (job) => {
        const buildPct = Math.max(0, Math.min(100, job.progress ?? 0));
        setProgress(35 + Math.round(buildPct * 0.65));
        setPhaseLabel(job.message || job.phase || 'Working…');
      });

      const dataset = finished.dataset;
      if (!dataset) throw new Error('Import finished without a dataset');
      const mode = deepscatterOnly ? 'map tiles only' : 'map tiles and database';
      setSuccess(
        `Imported ${dataset.molecule_count.toLocaleString()} molecules (${mode})`
      );
      setProgress(100);
      setPhaseLabel('Done');
      setName('');
      setSlug('');
      setSlugTouched(false);
      setFile(null);
      onUploaded(dataset);
    } catch (e) {
      setError((e as Error).message);
      setPhaseLabel('');
    } finally {
      setUploading(false);
    }
  }

  const buttonLabel = uploading
    ? `${phaseLabel || 'Working…'} ${progress}%`
    : 'Import dataset';

  return (
    <details className="import">
      <summary>
        <ChevronIcon />
        Import a dataset
      </summary>
      <div className="import-body">
        <p className="hint" style={{ margin: 0 }}>
          Upload a CSV exported by the map pipeline, with the columns{' '}
          <code>smiles, rank, lng, lat</code>
          {deepscatterOnly ? '' : ', embedding'}.
        </p>

        <div className="field">
          <label htmlFor="upload-name" className="field-label">
            Name
          </label>
          <input
            id="upload-name"
            className="input"
            type="text"
            value={name}
            onChange={(e) => {
              const next = e.target.value;
              setName(next);
              if (!slugTouched) setSlug(slugify(next));
            }}
            placeholder="ZINC 10M"
            disabled={uploading}
          />
        </div>

        <div className="field">
          <label htmlFor="upload-slug" className="field-label">
            Short id (used in URLs)
          </label>
          <input
            id="upload-slug"
            className="input mono"
            type="text"
            value={slug}
            onChange={(e) => {
              setSlugTouched(true);
              setSlug(e.target.value);
            }}
            placeholder="zinc10m"
            disabled={uploading}
          />
        </div>

        <div className="field">
          <label htmlFor="upload-file" className="field-label">
            CSV file
          </label>
          <input
            id="upload-file"
            type="file"
            accept=".csv,text/csv"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            disabled={uploading}
          />
        </div>

        <label className="check-row" style={{ opacity: uploading ? 0.7 : 1 }}>
          <input
            type="checkbox"
            checked={deepscatterOnly}
            onChange={(e) => setDeepscatterOnly(e.target.checked)}
            disabled={uploading}
          />
          <span>
            <strong>Map tiles only.</strong> Skips the database and the legacy viewer, which
            is much faster for files with millions of molecules. Turn this off to also load
            the molecules into Postgres.
          </span>
        </label>

        {error && <div className="msg-error">{error}</div>}
        {success && <div className="msg-success">{success}</div>}

        <button
          type="button"
          className="btn progress-btn"
          style={{ height: 40 }}
          disabled={!canUpload}
          onClick={() => void handleUpload()}
        >
          {uploading && (
            <span
              aria-hidden
              className="progress-fill"
              style={{ width: `${Math.max(2, progress)}%` }}
            />
          )}
          <span className="progress-label">{buttonLabel}</span>
        </button>
      </div>
    </details>
  );
}
