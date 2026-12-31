/**
 * Decoder for compact Deepscatter tiles (``ctile-v1``, written by
 * backend/scripts/compact_deepscatter_tiles.py).
 *
 * Deepscatter asks its ``tileProxy`` for each tile's Arrow bytes. The proxy
 * here fetches ``<tile>.ctile.gz`` instead of ``<tile>.feather``, unzips it,
 * rebuilds the full x / y / ix / rank columns and hands Deepscatter a normal
 * Arrow tile, so the rest of the app is unchanged. When the map has groups for
 * its overview, the tile gets a ``group`` column too.
 */
import {
  Dictionary,
  Field,
  Float32,
  RecordBatch,
  Schema,
  Struct,
  Table,
  Uint32,
  Uint8,
  Utf8,
  makeData,
  tableToIPC,
  vectorFromArray
} from 'apache-arrow';
import { fetchFile } from './fetchFile';

const MAGIC = 'CTL1';
const Q16_MAX = 65535;

type ColumnSpec =
  | { name: string; enc: 'f32' }
  | { name: string; enc: 'q16'; min: number; max: number }
  | { name: string; enc: 'delta-u32' }
  | { name: string; enc: 'u32' }
  | { name: string; enc: 'ix+1' };

type Header = {
  format: string;
  n: number;
  columns: ColumnSpec[];
  metadata: Record<string, string>;
};

/** Fetch a file and gunzip it, unless the server already decoded it. */
export async function fetchGunzip(url: string): Promise<Uint8Array> {
  const res = await fetchFile(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  const gzipped = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (!gzipped) return bytes;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Undo the byte shuffle: plane ``b`` holds byte ``b`` of every value. */
function unshuffle(src: Uint8Array, offset: number, n: number, width: number): Uint8Array {
  const out = new Uint8Array(n * width);
  for (let b = 0; b < width; b++) {
    const plane = offset + b * n;
    for (let i = 0; i < n; i++) out[i * width + b] = src[plane + i];
  }
  return out;
}

/** Groups for the ``group`` column: how many there are, and the group of each rank. */
export type TileGroups = { groups: unknown[]; groupOf(rank: number): number };

/** Names of the groups in the ``group`` column. Text, as Deepscatter colours text by category. */
export const groupNames = ({ groups }: TileGroups): string[] => groups.map((_, g) => `group ${g + 1}`);

/** Decode a ``ctile-v1`` file into Arrow IPC bytes for Deepscatter. */
export function decodeCompactTile(raw: Uint8Array, groups?: TileGroups | null): Uint8Array {
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const magic = String.fromCharCode(raw[0], raw[1], raw[2], raw[3]);
  if (magic !== MAGIC) throw new Error(`not a compact tile (magic ${JSON.stringify(magic)})`);
  const headerLen = view.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(raw.subarray(8, 8 + headerLen))) as Header;
  const n = header.n;
  let offset = 8 + headerLen;
  offset += (4 - (offset % 4)) % 4;

  const columns = new Map<string, Float32Array | Uint32Array>();
  for (const col of header.columns) {
    switch (col.enc) {
      case 'f32': {
        columns.set(col.name, new Float32Array(unshuffle(raw, offset, n, 4).buffer));
        offset += 4 * n;
        break;
      }
      case 'q16': {
        const bytes = unshuffle(raw, offset, n, 2);
        const out = new Float32Array(n);
        const step = (col.max - col.min) / Q16_MAX;
        for (let i = 0; i < n; i++) out[i] = col.min + (bytes[2 * i] | (bytes[2 * i + 1] << 8)) * step;
        columns.set(col.name, out);
        offset += 2 * n;
        break;
      }
      case 'delta-u32': {
        const out = new Uint32Array(unshuffle(raw, offset, n, 4).buffer);
        for (let i = 1; i < n; i++) out[i] = (out[i - 1] + out[i]) >>> 0;
        columns.set(col.name, out);
        offset += 4 * n;
        break;
      }
      case 'u32': {
        columns.set(col.name, new Uint32Array(unshuffle(raw, offset, n, 4).buffer));
        offset += 4 * n;
        break;
      }
      case 'ix+1': {
        const ix = columns.get('ix');
        if (!ix) throw new Error('compact tile: rank derived from ix, but ix is missing');
        const out = new Uint32Array(n);
        for (let i = 0; i < n; i++) out[i] = ix[i] + 1;
        columns.set(col.name, out);
        break;
      }
      default:
        throw new Error(`compact tile: unknown encoding ${(col as { enc: string }).enc}`);
    }
  }
  if (offset !== raw.byteLength) {
    throw new Error(`compact tile: ${raw.byteLength - offset} unexpected trailing bytes`);
  }

  const fields: Field[] = [];
  const children = [];
  for (const [name, values] of columns) {
    if (values instanceof Float32Array) {
      const type = new Float32();
      fields.push(new Field(name, type, false));
      children.push(makeData({ type, length: n, nullCount: 0, data: values }));
    } else {
      const type = new Uint32();
      fields.push(new Field(name, type, false));
      children.push(makeData({ type, length: n, nullCount: 0, data: values }));
    }
  }
  const ranks = columns.get('rank');
  if (groups && ranks) {
    const type = new Dictionary(new Utf8(), new Uint8());
    fields.push(new Field('group', type, false));
    const data = Uint8Array.from(ranks, (rank) => groups.groupOf(rank));
    children.push(makeData({ type, length: n, nullCount: 0, data, dictionary: vectorFromArray(groupNames(groups), new Utf8()) }));
  }
  const schema = new Schema(fields, new Map(Object.entries(header.metadata)));
  const data = makeData({ type: new Struct(fields), length: n, nullCount: 0, children });
  return tableToIPC(new Table(schema, [new RecordBatch(schema, data)]), 'stream');
}

/** Deepscatter ``tileProxy`` that serves the compact tiles below ``sourceUrl`` as ordinary Arrow tiles. */
export function compactTileProxy(sourceUrl: string, suffix = '.ctile.gz', groups?: TileGroups | null) {
  return {
    /** ``endpoint`` is only the path of a tile, and the tiles can be on another site. */
    async apiCall(endpoint: string): Promise<Uint8Array> {
      const url = new URL(endpoint.replace(/\.feather$/, suffix), sourceUrl).href;
      return decodeCompactTile(await fetchGunzip(url), groups);
    }
  };
}
