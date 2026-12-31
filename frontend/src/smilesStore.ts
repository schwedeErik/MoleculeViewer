/**
 * Molecule lookup for compact tile trees, whose tiles carry only coordinates.
 * The SMILES (and the molecule id) live in small gzip chunks next to them
 * (see backend/scripts/compact_deepscatter_tiles.py).
 *
 * The molecule with key ``k`` is line ``(k - base) % chunk_size`` of chunk
 * ``(k - base) // chunk_size``; each line holds the tab-separated ``fields``.
 * Chunks are fetched on first hover / click and cached for the session.
 */
import { fetchGunzip } from './compactTiles';
import { fetchFile } from './fetchFile';

export type SmilesStoreIndex = {
  key: 'rank' | 'id';
  base: number;
  count: number;
  chunk_size: number;
  chunks: number;
  path: string;
  /** Tab-separated fields per line; defaults to ``["smiles"]``. */
  fields?: string[];
};

export type MoleculeInfo = { id: number | null; smiles: string | null };

export type SmilesStore = {
  index: SmilesStoreIndex;
  /** Look up a point by its key column; null if outside the store or the fetch failed. */
  lookup: (point: { id?: number | null; rank: number }) => Promise<MoleculeInfo | null>;
};

const stores = new Map<string, Promise<SmilesStore | null>>();

function createStore(baseUrl: string, index: SmilesStoreIndex): SmilesStore {
  const chunks = new Map<number, Promise<string[]>>();
  const fields = index.fields ?? ['smiles'];
  const idField = fields.indexOf('id');
  const smilesField = fields.indexOf('smiles');
  return {
    index,
    async lookup(point) {
      const key = index.key === 'id' ? point.id : point.rank;
      if (key == null) return null;
      const offset = Math.round(key) - index.base;
      if (!Number.isFinite(offset) || offset < 0 || offset >= index.count) return null;
      const n = Math.floor(offset / index.chunk_size);
      let chunk = chunks.get(n);
      if (!chunk) {
        const url = new URL(index.path.replace('{chunk}', String(n)), baseUrl).href;
        chunk = fetchGunzip(url).then((bytes) => new TextDecoder().decode(bytes).split('\n'));
        // Drop failed fetches so a later hover can retry.
        chunk.catch(() => chunks.delete(n));
        chunks.set(n, chunk);
      }
      try {
        const line = (await chunk)[offset % index.chunk_size];
        if (line == null) return null;
        const parts = line.split('\t');
        const id = idField >= 0 ? Number(parts[idField]) : NaN;
        return {
          id: Number.isFinite(id) ? id : null,
          smiles: (smilesField >= 0 ? parts[smilesField]?.trim() : '') || null
        };
      } catch (e) {
        console.warn(e);
        return null;
      }
    }
  };
}

/**
 * Load the SMILES store a tile manifest points to (``manifest.smiles_store``,
 * relative to the manifest URL). Returns null when the tiles have none.
 */
export function loadSmilesStore(
  manifestUrl: string,
  manifest: { smiles_store?: string } | null
): Promise<SmilesStore | null> {
  const rel = manifest?.smiles_store;
  if (!rel) return Promise.resolve(null);
  const indexUrl = new URL(rel, manifestUrl).href;
  let store = stores.get(indexUrl);
  if (!store) {
    store = fetchFile(indexUrl)
      .then(async (res) => {
        if (!res.ok) throw new Error(`SMILES index ${indexUrl}: HTTP ${res.status}`);
        return createStore(indexUrl, (await res.json()) as SmilesStoreIndex);
      })
      .catch((e) => {
        console.warn(e);
        stores.delete(indexUrl);
        return null;
      });
    stores.set(indexUrl, store);
  }
  return store;
}
