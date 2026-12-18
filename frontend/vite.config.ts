import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import type { Plugin as EsbuildPlugin } from 'esbuild';
import { readFile } from 'node:fs/promises';

/**
 * Deepscatter declares its point vertex shader `mediump`. Desktop GPUs run
 * that at 32 bits anyway, but phone GPUs (Mali, e.g. on Google Pixels) use
 * real 16-bit floats: point positions snap to a visible grid and the colour
 * ramp collapses to one shade. Vertex shaders always support highp in WebGL,
 * so switch that one shader to it. Applied both to the build and to the dev
 * server's pre-bundling of deepscatter.
 */
const MEDIUMP_VERTEX = 'const vertex_shader = `precision mediump float;';
const HIGHP_VERTEX = 'const vertex_shader = `precision highp float;';
const DEEPSCATTER_FILE = /deepscatter[\\/]dist[\\/]deepscatter\.js$/;

function highpVertex(code: string, id: string): string | null {
  if (!DEEPSCATTER_FILE.test(id)) return null;
  if (!code.includes(MEDIUMP_VERTEX)) {
    throw new Error('deepscatter changed: highp vertex shader patch no longer applies (vite.config.ts)');
  }
  return code.replace(MEDIUMP_VERTEX, HIGHP_VERTEX);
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

const isStatic = process.env.VITE_STATIC === 'true';
/** Custom domain (chemmaps.de) and local static preview use `/`. */
const base = process.env.VITE_BASE ?? '/';

export default defineConfig({
  base,
  plugins: [react(), deepscatterHighp],
  server: {
    port: 5173,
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
    include: ['deepscatter'],
    esbuildOptions: { plugins: [deepscatterHighpEsbuild] }
  },
  build: {
    commonjsOptions: {
      transformMixedEsModules: true
    }
  }
});
