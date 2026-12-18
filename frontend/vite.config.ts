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
