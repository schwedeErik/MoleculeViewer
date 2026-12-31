import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import type { Plugin as EsbuildPlugin } from 'esbuild';
import { createReadStream } from 'node:fs';
import { readFile, readdir, stat } from 'node:fs/promises';
import path from 'node:path';

/**
 * Deepscatter declares its point vertex shader `mediump`. Desktop GPUs run
 * that at 32 bits anyway, but phone GPUs (Mali, e.g. on Google Pixels) use
 * real 16-bit floats: point positions snap to a visible grid and the colour
 * ramp collapses to one shade. Vertex shaders always support highp in WebGL,
 * so switch that one shader to it. Applied both to the build and to the dev
 * server's pre-bundling of deepscatter.
 *
 * Uniforms that both point shaders declare must have the same precision in
 * both, or strict drivers (Adreno, e.g. on OnePlus) refuse to link the
 * program and nothing is drawn. The fragment shader stays mediump, so those
 * shared uniforms are declared mediump in the vertex shader too. They are
 * small flags (0, 1, -2), which mediump holds exactly.
 */
const VERTEX_START = 'const vertex_shader = `';
const SHARED_UNIFORMS = ['u_only_color', 'u_color_picker_mode'];
const DEEPSCATTER_FILE = /deepscatter[\\/]dist[\\/]deepscatter\.js$/;

function fail(what: string): never {
  throw new Error(`deepscatter changed: ${what}; update the highp patch in vite.config.ts`);
}

function highpVertex(code: string, id: string): string | null {
  if (!DEEPSCATTER_FILE.test(id)) return null;
  const start = code.indexOf(VERTEX_START);
  if (start < 0) fail('vertex shader not found');
  const end = code.indexOf('`;', start + VERTEX_START.length);
  let shader = code.slice(start, end);
  if (!shader.startsWith(VERTEX_START + 'precision mediump float;')) fail('vertex shader precision');
  shader = shader.replace('precision mediump float;', 'precision highp float;');
  for (const name of SHARED_UNIFORMS) {
    const decl = `uniform float ${name};`;
    if (shader.split(decl).length !== 2) fail(`uniform ${name}`);
    shader = shader.replace(decl, `uniform mediump float ${name};`);
  }
  return code.slice(0, start) + shader + code.slice(end);
}

const deepscatterHighp: Plugin = {
  name: 'deepscatter-highp-vertex',
  enforce: 'pre',
  transform(code, id) {
    const out = highpVertex(code, id.split('?')[0]);
    return out === null ? null : { code: out, map: null };
  }
};

const deepscatterHighpEsbuild: EsbuildPlugin = {
  name: 'deepscatter-highp-vertex',
  setup(build) {
    build.onLoad({ filter: DEEPSCATTER_FILE }, async (args) => ({
      contents: highpVertex(await readFile(args.path, 'utf8'), args.path) ?? undefined,
      loader: 'js'
    }));
  }
};

/**
 * Dev server only: offer the maps built on this machine (data/maps/<slug>/app)
 * next to the bundled ones, without copying them into public/. Production
 * builds never include them.
 */
const LOCAL_MAPS = path.resolve(__dirname, '../data/maps');

const localMaps: Plugin = {
  name: 'local-maps',
  apply: 'serve',
  configureServer(server) {
    server.middlewares.use(async (req, res, next) => {
      const url = decodeURIComponent((req.url ?? '').split('?')[0]);
      if (url === '/local-maps.json') {
        const slugs = await readdir(LOCAL_MAPS).catch(() => [] as string[]);
        const maps = await Promise.all(
          slugs.map(async (slug, i) => {
            const json = await readFile(path.join(LOCAL_MAPS, slug, 'app/dataset.json'), 'utf8').catch(() => null);
            return json && { ...JSON.parse(json), slug, id: 1000 + i };
          })
        );
        res.setHeader('Content-Type', 'application/json');
        res.end(JSON.stringify(maps.filter(Boolean)));
        return;
      }
      const match = /^\/deepscatter\/([^/]+)\/(.+)$/.exec(url);
      if (!match) return next();
      const root = path.join(LOCAL_MAPS, match[1], 'app');
      const file = path.join(root, match[2]);
      if (!root.startsWith(LOCAL_MAPS + path.sep) || !file.startsWith(root + path.sep)) return next();
      const info = await stat(file).catch(() => null);
      if (!info?.isFile()) return next();
      res.setHeader('Content-Type', file.endsWith('.json') ? 'application/json' : 'application/octet-stream');
      res.setHeader('Content-Length', info.size);
      createReadStream(file).pipe(res);
    });
  }
};

const isStatic = process.env.VITE_STATIC === 'true';
/** Custom domain (chemmaps.de) and local static preview use `/`. */
const base = process.env.VITE_BASE ?? '/';

export default defineConfig({
  base,
  plugins: [react(), deepscatterHighp, localMaps],
  server: {
    port: 5173,
    // Browsers would keep the bundled libraries for a year under a version number made from the
    // settings and the list of packages, not from the files. When these change and the number does
    // not, the old and new files do not fit together and the page stays black. So always ask.
    headers: { 'Cache-Control': 'no-cache' },
    proxy: isStatic
      ? undefined
      : {
          // Browser calls /api → backend :8000 (avoids CORS / host mismatch)
          '/api': {
            target: 'http://127.0.0.1:8000',
            changeOrigin: true,
            rewrite: (path) => path.replace(/^\/api/, '')
          }
        }
  },
  optimizeDeps: {
    // The last two are used only in a worker. The dev server would find them at their first use,
    // bundle everything again and reload the page.
    include: ['deepscatter', 'networkanalysis-ts', 'java-random'],
    esbuildOptions: { plugins: [deepscatterHighpEsbuild] }
  },
  build: {
    commonjsOptions: {
      transformMixedEsModules: true
    }
  }
});
