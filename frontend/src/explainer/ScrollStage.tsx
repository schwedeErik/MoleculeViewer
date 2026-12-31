import { useEffect, useMemo, useRef, useState } from 'react';
import { GROUP_COLORS, MAP_COLORS, PLAIN_COLOR, RANK_SCALE, useTheme, type Theme } from '../theme';
import { GlStage, MOLECULE_YAW0, SPACE_YAW0, SPACE_YAW_FLAT, prepare, type Frame, type Layout, type Prepared } from './glStage';
import { draw, type Sample } from './pointCloud';

/**
 * The opening of the explainer: one canvas stays on screen while the page
 * scrolls past it, and the scroll position drives what the points do. Nine
 * beats, each with its own caption:
 *
 *   0  one molecule (aspirin), a 3D model built out of the points
 *   1  the points become its MoLFormer embedding: 768 numbers, drawn as bars
 *   2  the bars collapse to aspirin's point in a 3D embedding space (UMAP of
 *      real MoLFormer embeddings), and 12,000 other compounds grow around it
 *   3  the space flattens into a 2D UMAP of the same embeddings
 *   4  the points move to their places on the app's own map, and the rest of
 *      the map fills in
 *   5  the points swell until the map turns to mush, which clears to a sample
 *   6  the map takes on the colours of its groups; only aspirin's stays lit
 *   7  a closer look at that group: more of its molecules, in smaller groups
 *   8  those molecules move to where arranging puts them
 *
 * Performance: scrolling never re-renders React and never touches layout.
 * A scroll event only reads scrollTop and asks for one animation frame; that
 * frame eases towards the new position, sets a few WebGL uniforms and writes
 * opacity/transform on the captions and labels. Everything else (stage
 * offset, canvas size, framing, label positions) is measured on resize.
 *
 * With reduced motion, or without WebGL2, the page shows the last three
 * beats as still images and the captions as plain text.
 */

export type Beat = { title: string; body: string };

const BEATS: Beat[] = [
  {
    title: 'One molecule',
    body: 'Aspirin: one of the millions of compounds catalogued in PubChem. To put it on a map, a computer first has to describe it in numbers.',
  },
  {
    title: 'Read by a chemistry model',
    body: 'MoLFormer, a language model trained on over a hundred million molecules, reads aspirin\u2019s structure and returns an embedding: 768 numbers that together describe it. Molecules built alike get similar numbers.',
  },
  {
    title: 'A space of molecules',
    body: 'Those 768 numbers are a point in a space with 768 dimensions, where molecules built alike sit close together. Nobody can picture that many, but UMAP can squeeze them into three while keeping neighbours together. Here is aspirin among 12,000 other PubChem compounds, each embedded the same way.',
  },
  {
    title: 'Flattened into a map',
    body: 'Squeezed into two numbers instead of three, the space lies flat: a map of the same embeddings, where every molecule keeps its neighbours. Aspirin\u2019s two numbers are its place on it.',
  },
  {
    title: 'Nine million molecules',
    body: 'Do the same for nine million compounds from PubChem and you get the map this app opens. With so many more molecules it settles differently, so the points move once more while the rest fill in around them.',
  },
  {
    title: 'Too many to draw',
    body: 'Drawn all at once, nine million points bury each other and the map turns into a solid shape. So the app draws a random sample and loads more as you zoom in.',
  },
  {
    title: 'What the flat map hides',
    body: 'Two dimensions cannot keep all similar molecules together. So the app also sorts them into groups, by their embeddings and not by their place on the map. Aspirin\u2019s group has 559,014 molecules, and they lie scattered over many islands.',
  },
  {
    title: 'Look inside a group',
    body: 'Group it again and smaller families appear. These are 20,000 of its molecules, in 13 groups of their own.',
  },
  {
    title: 'Bring similar ones together',
    body: 'Arrange moves similar molecules next to each other. Of the molecules most similar to each one, 29% are now also its closest neighbours on screen, up from 14%. Pick a group, look inside, arrange again: you can go as deep as you like.',
  },
];

/** Screens of scrolling each beat takes. Times (`p`) are in screens too, from 0 to TRAVEL. */
const LENGTHS = [0.81, 0.9, 1.44, 0.9, 1, 1.5, 1.9, 1.4, 2];
/** Where each beat starts; the last entry closes the last beat. */
const STOPS = LENGTHS.reduce((stops, length) => [...stops, stops[stops.length - 1] + length], [0]);
const TRAVEL = STOPS[LENGTHS.length];
/** Share of the cloud left once the mush has cleared (8,000 of 50,000). */
const SAMPLE_LEFT = 0.16;

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (t: number) => t * t * (3 - 2 * t);
const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const local = (p: number, beat: number) => clamp01((p - STOPS[beat]) / (STOPS[beat + 1] - STOPS[beat]));
/** 0..1 while `t` runs from `a` to `b`. */
const within = (t: number, a: number, b: number) => clamp01((t - a) / (b - a));

/** The opening story's five steps (see Frame). */
function storyAt(p: number) {
  const l2 = local(p, 2);
  return {
    toChart: within(p, 0.495, 1.17), // done shortly after the second caption arrives
    toPoint: clamp01((l2 - 0.02) / 0.2),
    toSpace: clamp01((l2 - 0.22) / 0.5),
    toFlat: clamp01((local(p, 3) - 0.08) / 0.62),
    toMap: clamp01((local(p, 4) - 0.06) / 0.7),
  };
}

/**
 * Atom colours of the opening ball-and-stick model, in the usual molecule-model
 * convention (grey carbon, red oxygen, blue nitrogen, white hydrogen), tuned so
 * each reads against the page: carbon darker than hydrogen on both themes.
 */
export const MODEL_COLORS: Record<Theme, string[]> = {
  dark: ['#8e98a6', '#ff6a5c', '#5aa7f0', '#f4f6f8'],
  light: ['#4a5562', '#e0432f', '#2f7fc9', '#e9edf1'],
};

/** Embedding chart colours: negative values blue, positive orange. */
const VECTOR_COLORS: Record<Theme, [string, string]> = {
  dark: ['#5aa7f0', '#f2a65a'],
  light: ['#2f7fc9', '#d9662b'],
};

/**
 * While the model (until MODEL_END) or the embedding space (SPACE_START to
 * SPACE_END) is on screen it sways gently, so frames keep coming; elsewhere
 * frames are drawn only when the scroll position changes.
 */
const MODEL_END = 1.35;
const SPACE_START = STOPS[2] + 0.36;
const SPACE_END = STOPS[3] + 0.27;

/**
 * The whole animation as a pure function of scroll progress, plus `sway`: the
 * model's slow back-and-forth turn while it is on screen. A sway rather than a
 * full spin keeps it near the pose the morph to the chart was paired for.
 */
function frameAt(p: number, prep: Prepared, sway: number, spaceSway: number): Frame {
  const { bounds: b } = prep;
  const f: Frame = {
    cx: (b.x0 + b.x1) / 2,
    cy: (b.y0 + b.y1) / 2,
    zoom: 1,
    toChart: 1,
    toPoint: 1,
    toSpace: 1,
    toFlat: 1,
    toMap: 1,
    yaw: MOLECULE_YAW0,
    spaceYaw: SPACE_YAW0,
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

  if (p < STOPS[5]) {
    Object.assign(f, storyAt(p));
    // Scrolling turns the model a little further as it comes apart.
    f.yaw = MOLECULE_YAW0 + sway + clamp01(p / STOPS[1]) * 1.0;
    // The space turns with the scroll, so it reads as 3D even when held
    // still, and settles into the pose the flat layout was aligned to.
    const flatStart = STOPS[3] + 0.08 * (STOPS[4] - STOPS[3]);
    f.spaceYaw =
      SPACE_YAW0 + spaceSway * (1 - f.toFlat) + clamp01((p - STOPS[2]) / (flatStart - STOPS[2])) * (SPACE_YAW_FLAT - SPACE_YAW0);
    f.boxAlpha = smooth(clamp01(f.toSpace / 0.4)) * (1 - smooth(clamp01(f.toFlat / 0.5)));
    return f;
  }
  // The points swell until they bury each other, the outskirts drop away and
  // the core fuses into one shape. Then they shrink back, and only some stay.
  const crowd = local(p, 5);
  const swell = smooth(within(crowd, 0, 0.5)) * (1 - smooth(within(crowd, 0.6, 0.92)));
  f.cloudSize = lerp(1.5, 17, swell);
  f.cloudAlpha = lerp(0.85, 1, swell);
  f.sparse = lerp(0.5, -0.25, swell);
  f.keep = SAMPLE_LEFT ** easeInOut(within(crowd, 0.55, 0.95));
  if (p < STOPS[6]) {
    // The few that stay are larger, or they would hardly show.
    f.cloudSize += 1.7 * smooth(within(crowd, 0.6, 0.95));
    return f;
  }
  // The map fills up again as the groups' colours spread from aspirin, then
  // the other groups step back.
  const hidden = local(p, 6);
  f.keep = SAMPLE_LEFT ** (1 - smooth(within(hidden, 0.02, 0.4)));
  f.cloudSize = lerp(3.2, 1.7, smooth(within(hidden, 0.02, 0.4)));
  f.groups = within(hidden, 0.04, 0.52);
  f.focus = smooth(within(hidden, 0.6, 0.85));
  // More of its members come up in their place and take on their own colours.
  const inside = local(p, 7);
  f.family = smooth(within(inside, 0, 0.22));
  f.split = within(inside, 0.24, 0.75);
  f.arrange = within(local(p, 8), 0.08, 0.72);
  return f;
}

/** Opacity of caption `i` at progress `p`: in at its beat's start, out at its end. */
function captionAt(p: number, i: number): number {
  const w = 0.4;
  const fadeIn = i === 0 ? 1 : smooth(clamp01((p - STOPS[i]) / w));
  const fadeOut = i === BEATS.length - 1 ? 1 : 1 - smooth(clamp01((p - (STOPS[i + 1] - w)) / w));
  return fadeIn * fadeOut;
}

/** The nearest ancestor that actually scrolls; the app scrolls inside a panel, not the window. */
function scrollParent(el: HTMLElement): HTMLElement | null {
  for (let node = el.parentElement; node; node = node.parentElement) {
    const oy = getComputedStyle(node).overflowY;
    if (oy === 'auto' || oy === 'scroll') return node;
  }
  return null;
}

/**
 * Frame the map in the free part of the stage: right of the captions when
 * wide, above them when narrow. `captionTop` is where the tallest caption
 * starts (measured on resize), so on a short phone the picture shrinks to
 * fit above the text instead of running under it.
 */
function layoutFor(w: number, h: number, prep: Prepared, captionTop: number): Layout {
  // Full density up to 3x (phones are mostly 3x; a 2x canvas stretched to 3x
  // looks soft), but never more than ~9.5M device pixels, so a big monitor
  // doesn't render far more than it shows.
  const device = Math.min(window.devicePixelRatio || 1, 3);
  const dpr = Math.min(device, Math.sqrt(9.5e6 / Math.max(1, w * h)));
  const bw = prep.bounds.x1 - prep.bounds.x0;
  const bh = prep.bounds.y1 - prep.bounds.y0;
  const top = 64; // under the sticky page bar
  const wide = w >= 860;
  const box = wide
    ? { x0: w * 0.36, x1: w - 32, y0: top, y1: h - 32 }
    : { x0: 16, x1: w - 16, y0: top, y1: Math.max(h * 0.34, Math.min(h * 0.6, captionTop - 12)) };
  const base = Math.min((box.x1 - box.x0) / bw, (box.y1 - box.y0) / bh) * 0.94;
  return { w, h, dpr, anchorX: (box.x0 + box.x1) / 2, anchorY: (box.y0 + box.y1) / 2, base };
}

function usePalette() {
  const theme = useTheme();
  return useMemo(
    () => ({
      stops: RANK_SCALE[theme].stops,
      background: getComputedStyle(document.documentElement).getPropertyValue('--bg').trim() || MAP_COLORS[theme].background,
      glow: theme === 'dark',
      elements: MODEL_COLORS[theme],
      vector: VECTOR_COLORS[theme],
      accent: getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#35b779',
      line: getComputedStyle(document.documentElement).getPropertyValue('--ink-2').trim() || '#8a94a0',
      groups: GROUP_COLORS[theme],
    }),
    [theme]
  );
}

type StageProps = { sample: Sample | null; reducedMotion: boolean; onOpenMap: () => void };

export function ScrollStage({ sample, reducedMotion, onOpenMap }: StageProps) {
  const [glFailed, setGlFailed] = useState(false);
  if (reducedMotion || glFailed) return <StillStage sample={sample} onOpenMap={onOpenMap} />;
  return <AnimatedStage sample={sample} onFail={() => setGlFailed(true)} onOpenMap={onOpenMap} />;
}

function AnimatedStage({ sample, onFail, onOpenMap }: { sample: Sample | null; onFail: () => void; onOpenMap: () => void }) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const stickyRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const captionRefs = useRef<(HTMLDivElement | null)[]>([]);
  const barRef = useRef<HTMLSpanElement | null>(null);
  const hintRef = useRef<HTMLDivElement | null>(null);
  const chartLabelRef = useRef<HTMLDivElement | null>(null);
  const captionsRef = useRef<HTMLDivElement | null>(null);
  const dotLabelRef = useRef<HTMLDivElement | null>(null);
  const palette = usePalette();
  const prep = useMemo(() => (sample ? prepare(sample) : null), [sample]);

  // Everything the frame loop needs, kept outside React so scrolling never re-renders.
  const live = useRef({
    stage: null as GlStage | null,
    prep: null as Prepared | null,
    target: 0,
    shown: -1,
    raf: 0,
    last: 0,
    time: 0,
    spaceTime: 0,
    layout: null as Layout | null,
    toScreen: (x: number, y: number) => [x, y],
    caption: [] as number[],
    hint: -1,
    labels: [-1, -1],
    schedule: () => {},
    measure: () => {},
  });
  const failRef = useRef(onFail);
  failRef.current = onFail;

  // Frame loop and scroll/resize wiring: set up once.
  useEffect(() => {
    const wrap = wrapRef.current;
    const sticky = stickyRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !sticky || !canvas) return;
    const L = live.current;

    const stage = GlStage.create(canvas);
    if (!stage) {
      failRef.current();
      return;
    }
    L.stage = stage;

    const scroller = scrollParent(wrap);
    let stageTop = 0;
    let view = 1;

    const readScroll = () => {
      const y = scroller ? scroller.scrollTop : window.scrollY;
      L.target = Math.min(TRAVEL, Math.max(0, (y - stageTop) / view));
    };

    const tick = (now: number) => {
      L.raf = 0;
      const dt = L.last ? Math.min(64, now - L.last) : 16;
      L.last = now;
      // Ease towards the scroll position: wheel steps become a glide, and a
      // fling settles instead of snapping.
      const k = 1 - Math.exp(-dt / 70);
      let p = L.shown < 0 ? L.target : L.shown + (L.target - L.shown) * k;
      if (Math.abs(L.target - p) < 0.0036) p = L.target;
      L.shown = p;

      // While the model or the space is on screen it sways slowly, so the loop
      // keeps running; elsewhere frames are drawn only when the scroll moves.
      const modelOnScreen = p < MODEL_END;
      const spaceOnScreen = p > SPACE_START && p < SPACE_END;
      if (modelOnScreen) L.time += dt;
      if (spaceOnScreen) L.spaceTime += dt;
      const sway = Math.sin(L.time / 2600) * 0.55;
      const spaceSway = Math.sin(L.spaceTime / 3400) * 0.35;
      const frame = L.prep ? frameAt(p, L.prep, sway, spaceSway) : null;
      if (frame && !stage.lost) stage.render(frame);
      captionRefs.current.forEach((el, i) => {
        if (!el) return;
        const o = captionAt(p, i);
        if (Math.abs(o - (L.caption[i] ?? -1)) < 0.002) return;
        L.caption[i] = o;
        el.style.opacity = o.toFixed(3);
        el.style.transform = `translate3d(0, ${((1 - o) * (p > STOPS[i + 1] - 0.45 ? -18 : 18)).toFixed(1)}px, 0)`;
        el.style.visibility = o < 0.01 ? 'hidden' : 'visible';
      });
      if (barRef.current) barRef.current.style.transform = `scaleX(${(p / TRAVEL).toFixed(4)})`;
      // Labels: the chart while it stands, then aspirin's spot from the moment
      // it collapses there until the points swell, and again once its group is lit.
      const st = storyAt(p);
      const labels = [
        smooth(clamp01((st.toChart - 0.75) / 0.25)) * (1 - smooth(clamp01(st.toPoint / 0.2))),
        smooth(clamp01((st.toPoint - 0.65) / 0.35)) * (1 - smooth(within(p, STOPS[5] - 0.27, STOPS[5]))) + smooth(within(local(p, 6), 0.7, 0.9)),
      ];
      // Aspirin's spot moves while the space turns and flattens, and when its group is arranged: follow it.
      // (One transform write; the layout was measured on resize.)
      if (frame && L.layout && L.prep && labels[1] > 0.01 && dotLabelRef.current) {
        const at = stage.aspirinAt(frame);
        const [dx, dy] = L.toScreen(at.x, at.y);
        dotLabelRef.current.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
      }
      [chartLabelRef.current, dotLabelRef.current].forEach((el, i) => {
        if (!el || Math.abs(labels[i] - L.labels[i]) < 0.002) return;
        L.labels[i] = labels[i];
        el.style.opacity = labels[i].toFixed(3);
        el.style.visibility = labels[i] < 0.01 ? 'hidden' : 'visible';
      });
      const hint = clamp01(1 - p * 1.6);
      if (hintRef.current && hint !== L.hint) {
        L.hint = hint;
        hintRef.current.style.opacity = hint.toFixed(3);
      }

      if (p !== L.target || modelOnScreen || spaceOnScreen) L.raf = requestAnimationFrame(tick);
      else L.last = 0;
    };

    const schedule = () => {
      if (!L.raf) L.raf = requestAnimationFrame(tick);
    };
    L.schedule = () => {
      L.shown = -1; // jump straight to the current position, no easing
      L.caption = [];
      L.hint = -1;
      L.labels = [-1, -1];
      schedule();
    };

    const onScroll = () => {
      readScroll();
      schedule();
    };

    // Layout is read here, on resize, and never during scrolling.
    const measure = () => {
      view = scroller ? scroller.clientHeight : window.innerHeight;
      wrap.style.setProperty('--ex-view', `${view}px`);
      const scrollY = scroller ? scroller.scrollTop : window.scrollY;
      const wrapRect = wrap.getBoundingClientRect();
      const origin = scroller ? scroller.getBoundingClientRect().top : 0;
      stageTop = wrapRect.top - origin + scrollY;
      const { width, height } = sticky.getBoundingClientRect();
      // The captions overlap in one grid cell at the bottom, so the block's
      // height is the tallest caption's (plus its bottom padding).
      const captionTop = height - (captionsRef.current?.offsetHeight ?? height * 0.4);
      wrap.style.setProperty('--ex-caption-top', `${captionTop}px`);
      if (L.prep && width > 0 && height > 0) {
        const layout = layoutFor(width, height, L.prep, captionTop);
        stage.resize(layout);
        // The camera holds still on the whole map, so where a place on it is on
        // screen only changes on resize.
        const { bounds: b, chart } = L.prep;
        const hx = (b.x0 + b.x1) / 2, hy = (b.y0 + b.y1) / 2;
        L.layout = layout;
        L.toScreen = (x: number, y: number) => [
          layout.anchorX + (x - hx) * layout.base,
          layout.anchorY - (y - hy) * layout.base,
        ];
        const [cx, cy] = L.toScreen(chart.x0, chart.y1);
        if (chartLabelRef.current) chartLabelRef.current.style.transform = `translate3d(${cx.toFixed(1)}px, ${(cy - 30).toFixed(1)}px, 0)`;
      }
      readScroll();
      L.schedule();
    };
    L.measure = measure;

    const target: HTMLElement | Window = scroller ?? window;
    target.addEventListener('scroll', onScroll, { passive: true });
    const obs = new ResizeObserver(measure);
    obs.observe(sticky);
    if (scroller) obs.observe(scroller);

    const onLost = (e: Event) => e.preventDefault();
    const onRestored = () => failRef.current(); // rare; the still image is a fine fallback
    canvas.addEventListener('webglcontextlost', onLost);
    canvas.addEventListener('webglcontextrestored', onRestored);

    measure();
    return () => {
      target.removeEventListener('scroll', onScroll);
      obs.disconnect();
      canvas.removeEventListener('webglcontextlost', onLost);
      canvas.removeEventListener('webglcontextrestored', onRestored);
      if (L.raf) cancelAnimationFrame(L.raf);
      L.raf = 0;
      L.stage = null;
    };
  }, []);

  // Data arrives after the stage exists: upload once, then frame it.
  useEffect(() => {
    const L = live.current;
    if (!prep || !L.stage) return;
    L.prep = prep;
    L.stage.setData(prep);
    L.measure();
  }, [prep]);

  // Theme switch: new colours, same geometry.
  useEffect(() => {
    const L = live.current;
    if (!L.stage) return;
    L.stage.setPalette(palette);
    L.schedule();
  }, [palette]);

  return (
    <div className="ex-stage" ref={wrapRef} style={{ '--ex-screens': TRAVEL + 1 } as React.CSSProperties}>
      <div className="ex-stage-sticky" ref={stickyRef}>
        <canvas ref={canvasRef} className="ex-canvas ex-stage-canvas" aria-hidden />
        <div className="ex-stage-captions" ref={captionsRef}>
          {BEATS.map((b, i) => (
            <div
              key={b.title}
              className="ex-beat"
              ref={(el) => {
                captionRefs.current[i] = el;
              }}
              style={i === 0 ? undefined : { opacity: 0, visibility: 'hidden' }}
            >
              {/* Screen readers get the captions from the copy below, in order. */}
              <div aria-hidden>
                <span className="ex-beat-step ex-num">
                  {String(i + 1).padStart(2, '0')} / {String(BEATS.length).padStart(2, '0')}
                </span>
                <h2>{b.title}</h2>
                <p>{b.body}</p>
              </div>
              {/* The way out, with the last caption: hidden (and out of the tab order) until then. */}
              {i === BEATS.length - 1 && (
                <button type="button" className="ex-cta ex-cta-hero" onClick={onOpenMap}>
                  Open the map
                  <span className="ex-cta-arrow" aria-hidden>
                    →
                  </span>
                </button>
              )}
            </div>
          ))}
        </div>
        <div className="ex-stage-label ex-stage-chart-label" ref={chartLabelRef} aria-hidden>
          MoLFormer embedding<span className="ex-label-long"> of aspirin</span> · <strong>768 numbers</strong>
        </div>
        <div className="ex-stage-label ex-stage-dot" ref={dotLabelRef} aria-hidden>
          <i />
          <span>Aspirin</span>
        </div>
        <div className="ex-stage-progress" aria-hidden>
          <span ref={barRef} />
        </div>
        <div className="ex-stage-hint" ref={hintRef} aria-hidden>
          <span>Scroll</span>
          <i />
        </div>
      </div>
      {/* The captions are read by screen readers here, in order, without the animation. */}
      <div className="ex-sr-only">
        {BEATS.map((b) => (
          <section key={b.title}>
            <h2>{b.title}</h2>
            <p>{b.body}</p>
          </section>
        ))}
        <button type="button" className="ex-cta ex-cta-hero" onClick={onOpenMap}>
          Open the map
          <span className="ex-cta-arrow" aria-hidden>
            →
          </span>
        </button>
      </div>
    </div>
  );
}

/** Molecules at their places, with a colour for each group. */
type Picture = { places: Int16Array; group: Uint8Array; inks: string[] };

/** The pictures of the last three beats. */
function stills({ places, group, molecule, family }: Sample, theme: Theme): Picture[] {
  const own = molecule?.map.group ?? 0;
  const inks = GROUP_COLORS[theme];
  const lit = Array.from({ length: 256 }, (_, g) => (g === own ? inks[own % inks.length] : `${PLAIN_COLOR[theme]}59`));
  return [
    { places, group, inks: lit },
    ...(family ? [family.from, family.to].map((at) => ({ places: at, group: family.group, inks })) : []),
  ];
}

function Still({ scale, picture }: { scale: number; picture: Picture }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const { places, group, inks } = picture;
    const obs = new ResizeObserver(() => draw(canvas, places, scale, group, inks, 1.6));
    obs.observe(canvas);
    return () => obs.disconnect();
  }, [scale, picture]);
  return <canvas ref={ref} className="ex-canvas" aria-hidden />;
}

/** Reduced motion or no WebGL2: the captions as text, with a still image for each of the last three. */
function StillStage({ sample, onOpenMap }: { sample: Sample | null; onOpenMap: () => void }) {
  const theme = useTheme();
  const pictures = useMemo(() => (sample ? stills(sample, theme) : []), [sample, theme]);

  return (
    <div className="ex-stage-static">
      {BEATS.map((b, i) => {
        const picture = pictures[i - (BEATS.length - 3)];
        return (
          <section key={b.title}>
            <h2>{b.title}</h2>
            <p>{b.body}</p>
            {sample && picture && <Still scale={sample.scale} picture={picture} />}
          </section>
        );
      })}
      <button type="button" className="ex-cta ex-cta-hero" onClick={onOpenMap}>
        Open the map
        <span className="ex-cta-arrow" aria-hidden>
          →
        </span>
      </button>
    </div>
  );
}
