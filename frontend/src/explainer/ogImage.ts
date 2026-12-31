/**
 * The link preview image (public/og-image.png), drawn by the explainer's own
 * WebGL stage so it shows exactly the tour's opening: aspirin as a 3D model
 * built out of map points. Rendered on og-image.html and captured by
 * scripts/og-image.sh; not part of the site.
 */
import '../styles.css';
import { GROUP_COLORS, RANK_SCALE } from '../theme';
import { GlStage, MOLECULE_YAW0, prepare, type Frame } from './glStage';
import { DATASET, loadSample } from './pointCloud';
import { MODEL_COLORS } from './ScrollStage';

const W = 1200;
const H = 630;
/** Where the model sits, and its radius, in CSS pixels. */
const MODEL = { x: 870, y: 318, radius: 262 };

const css = `
  .og { position: relative; width: ${W}px; height: ${H}px; overflow: hidden;
        background: var(--bg); color: var(--ink); font-family: var(--font-sans); }
  .og-glow { position: absolute; inset: 0;
             background: radial-gradient(circle at ${MODEL.x}px ${MODEL.y}px,
               color-mix(in srgb, var(--accent) 22%, transparent) 0, transparent 360px); }
  .og canvas { position: absolute; inset: 0; width: ${W}px; height: ${H}px; }
  .og-text { position: absolute; left: 72px; top: 64px; bottom: 64px; width: 520px;
             display: flex; flex-direction: column; }
  .og-mark { display: flex; align-items: center; gap: 14px; font-size: 30px; font-weight: 600; }
  .og-mark svg { width: 40px; height: 40px; }
  .og-title { margin: auto 0 0; font-size: 66px; line-height: 1.02; font-weight: 600;
              letter-spacing: -0.025em; }
  .og-sub { margin: 22px 0 0; font-size: 25px; line-height: 1.4; color: var(--ink-2); }
  .og-url { margin-top: 34px; font-family: var(--font-mono); font-size: 20px;
            letter-spacing: 0.04em; color: var(--accent); }
`;

async function main() {
  const style = document.createElement('style');
  style.textContent = css;
  document.head.append(style);

  const root = document.createElement('div');
  root.className = 'og';
  root.innerHTML = `
    <div class="og-glow"></div>
    <canvas></canvas>
    <div class="og-text">
      <div class="og-mark">
        <svg viewBox="0 0 22 22" aria-hidden="true">
          <circle cx="6" cy="15" r="3.2" fill="var(--mark-1)" />
          <circle cx="11.5" cy="7" r="3.2" fill="#21918c" />
          <circle cx="16.5" cy="14" r="3.2" fill="#5ec962" />
        </svg>
        ChemMaps
      </div>
      <h1 class="og-title">Maps of chemical space</h1>
      <p class="og-sub">Nine million molecules, from one 3D model to the whole map. Explore them in your browser.</p>
      <div class="og-url">chemmaps.de</div>
    </div>`;
  document.body.append(root);
  await document.fonts.ready;

  const canvas = root.querySelector('canvas')!;
  const stage = GlStage.create(canvas);
  const sample = await loadSample('/', DATASET);
  if (!stage || !sample.molecule) throw new Error('WebGL2 and the molecule are needed');
  const prep = prepare(sample);
  stage.setData(prep);
  const vars = getComputedStyle(document.documentElement);
  const v = (name: string) => vars.getPropertyValue(name).trim();
  stage.setPalette({
    stops: RANK_SCALE.dark.stops,
    background: v('--bg'),
    glow: true,
    elements: MODEL_COLORS.dark,
    vector: ['#5aa7f0', '#f2a65a'],
    accent: v('--accent'),
    line: v('--ink-2'),
    groups: GROUP_COLORS.dark,
  });
  // Rendered at twice the image size and shown at 1x: smoother points.
  stage.resize({ w: W, h: H, dpr: 2, anchorX: MODEL.x, anchorY: MODEL.y, base: MODEL.radius / prep.molFrame.scale });

  const home = { cx: (prep.bounds.x0 + prep.bounds.x1) / 2, cy: (prep.bounds.y0 + prep.bounds.y1) / 2 };
  const frame: Frame = {
    cx: home.cx,
    cy: home.cy,
    zoom: 1,
    toChart: 0,
    toPoint: 0,
    toSpace: 0,
    toFlat: 0,
    toMap: 0,
    yaw: MOLECULE_YAW0 + 0.15,
    spaceYaw: 0,
    boxAlpha: 0,
    cloudSize: 1.5,
    cloudAlpha: 0.85,
    sparse: 0.5,
    keep: 1,
    groups: 0,
    focus: 0,
    family: 0,
    split: 0,
    arrange: 0,
  };
  stage.render(frame);
  document.body.dataset.ready = '1';
}

void main();
