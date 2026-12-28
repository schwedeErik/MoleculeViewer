/**
 * Canvas on top of the map that draws the grouped molecules at their map
 * positions. All groups are drawn softly until the user points at one, which
 * then stands out, with the groups most similar to it a little fainter. It
 * never takes pointer events: Deepscatter keeps handling pan and zoom, and the
 * overlay redraws with whatever view Deepscatter currently has.
 */
import type { Bounds } from './vectorStore';

/* Deepscatter internals used here (not part of its typed API). */
type Renderer = {
  canvas?: HTMLCanvasElement;
  width: number;
  height: number;
  zoom?: {
    transform: { k: number; x: number; y: number };
    scales(): { x_: (v: number) => number; y_: (v: number) => number };
    current_corners(): Bounds | undefined;
  };
};

export type MapView = {
  /** Map coordinates to CSS pixels. */
  toX: (v: number) => number;
  toY: (v: number) => number;
  k: number;
  tx: number;
  ty: number;
  bounds: Bounds;
};

const ordered = ([a, b]: [number, number]): [number, number] => (a <= b ? [a, b] : [b, a]);

export function readMapView(plot: unknown): MapView | null {
  const zoom = (plot as { _renderer?: Renderer } | null)?._renderer?.zoom;
  const corners = zoom?.current_corners();
  if (!zoom || !corners) return null;
  const { x_, y_ } = zoom.scales();
  const { k, x, y } = zoom.transform;
  return { toX: x_, toY: y_, k, tx: x, ty: y, bounds: { x: ordered(corners.x), y: ordered(corners.y) } };
}

export type OverlayPoints = {
  /** Map positions. */
  xy: Float32Array;
  /** CSS colour per group. */
  colors: string[];
  /** Group of each point; 0 is the largest. */
  group: Int32Array;
  /** The groups most similar to each group. */
  similar: number[][];
  /** Diameter of each point relative to the map's base point size. */
  sizes: Float32Array;
  neighbours: Int32Array;
  k: number;
};

const FADE_MS = 200;
/** Smallest base diameter: the overlay has few points, so they can be easy to hit. */
const MIN_DIAMETER = 4;
/** How far from a dot's centre (CSS px) the pointer still counts as on it. */
const HIT_RADIUS = 8;
/** Opacity of all dots while no group stands out, and of the others while one does. */
const SOFT = 0.5;
const DIMMED = 0.12;
/** How far the groups similar to it stand out with it, from 0 to 1. */
const RELATED = 0.65;
/** The pointer has to stay this long before another group stands out, so crossing the map does not flicker. */
const DWELL_MS = 120;
/** How long a group takes to come forward or step back. */
const FOCUS_MS = 150;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;

export class UntangleOverlay {
  private canvas = document.createElement('canvas');
  private points: OverlayPoints | null = null;
  private alpha = 1;
  private hovered = -1;
  /** Group of the card under the pointer, and the group the user clicked; -1 for none. */
  private card = -1;
  private pinned = -1;
  /** Group that stands out now, and the one that will once the pointer has stayed. */
  private focused = -1;
  private next = { group: -1, since: 0 };
  /** Members of each group, and how far each stands out (0 to 1). */
  private members: number[][] = [];
  private emphasis: number[] = [];
  private lastTick = 0;
  private drawn = '';
  private frame = 0;

  constructor(
    private host: HTMLElement,
    private view: () => MapView | null,
    /** Base point diameter of the map in CSS pixels. */
    private diameter: () => number
  ) {
    this.canvas.className = 'untangle-canvas';
    host.appendChild(this.canvas);
  }

  /** Draw new points. */
  show(points: OverlayPoints) {
    this.points = points;
    this.alpha = 1;
    this.hovered = -1;
    this.card = -1;
    this.focused = -1;
    this.members = points.colors.map(() => []);
    points.group.forEach((g, i) => this.members[g].push(i));
    this.emphasis = points.colors.map(() => 0);
    this.drawn = '';
    if (!this.frame) this.frame = requestAnimationFrame(this.tick);
  }

  /** Change the groups' colours. */
  recolor(colors: string[]) {
    if (!this.points) return;
    this.points = { ...this.points, colors };
    this.drawn = '';
  }

  /** Make the group of a card under the pointer stand out; -1 clears. */
  focus(group: number) {
    this.card = group;
  }

  /** Keep one group standing out; -1 clears. */
  pin(group: number) {
    this.pinned = group;
  }

  /** Group of a dot. */
  groupOf(i: number): number {
    return this.points?.group[i] ?? -1;
  }

  async fadeOut() {
    const start = performance.now();
    while (this.alpha > 0 && this.points) {
      await new Promise(requestAnimationFrame);
      this.alpha = Math.max(0, 1 - (performance.now() - start) / FADE_MS);
    }
  }

  /** Index of the dot at a pixel position, or -1. */
  hit(px: number, py: number): number {
    const view = this.view();
    if (!view || !this.points) return -1;
    let best = HIT_RADIUS ** 2;
    let found = -1;
    for (let i = 0; i < this.points.group.length; i++) {
      const [x, y] = this.at(i, view);
      const d = (x - px) ** 2 + (y - py) ** 2;
      if (d < best) {
        best = d;
        found = i;
      }
    }
    return found;
  }

  /** Mark one dot and connect it to its most similar molecules; -1 clears. */
  highlight(i: number) {
    this.hovered = i;
  }

  destroy() {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.points = null;
    this.canvas.remove();
  }

  private at(i: number, view: MapView): [number, number] {
    const { xy } = this.points!;
    return [view.toX(xy[2 * i]), view.toY(xy[2 * i + 1])];
  }

  private tick = (now: number) => {
    this.frame = requestAnimationFrame(this.tick);
    const view = this.view();
    if (!view || !this.points) return;
    this.updateFocus(now);
    const { clientWidth: w, clientHeight: h } = this.host;
    const base = Math.max(MIN_DIAMETER, this.diameter());
    // Redraw only when something visible changed.
    const state = [view.k, view.tx, view.ty, w, h, base.toFixed(2), this.alpha, this.hovered, ...this.emphasis].join();
    if (state === this.drawn) return;
    this.drawn = state;
    this.draw(view, w, h, base);
  };

  private updateFocus(now: number) {
    let group = this.card;
    if (group < 0) group = this.pinned;
    if (group < 0 && this.hovered >= 0) group = this.points!.group[this.hovered];
    if (group !== this.next.group) this.next = { group, since: now };
    if (now - this.next.since >= DWELL_MS) this.focused = group;
    const change = Math.min(1, (now - this.lastTick) / FOCUS_MS);
    this.lastTick = now;
    const related = this.points!.similar[this.focused] ?? [];
    this.emphasis = this.emphasis.map((e, g) => {
      const goal = g === this.focused ? 1 : related.includes(g) ? RELATED : 0;
      return e + Math.min(change, Math.max(-change, goal - e));
    });
  }

  private draw(view: MapView, w: number, h: number, base: number) {
    const { canvas } = this;
    const { colors, sizes, group, neighbours, k } = this.points!;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    /** Dots of one colour. */
    const dots = (of: Iterable<number>, color: string, grow = 0) => {
      ctx.fillStyle = color;
      for (const i of of) {
        const [x, y] = this.at(i, view);
        const r = (base * sizes[i]) / 2 + grow;
        if (x < -r || y < -r || x > w + r || y > h + r) continue;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, 2 * Math.PI);
        ctx.fill();
        if (grow) ctx.stroke();
      }
    };
    const focus = Math.max(...this.emphasis);
    // Large groups over small ones, and whatever stands out on top.
    const order = Array.from(this.members.keys())
      .reverse()
      .sort((a, b) => this.emphasis[a] - this.emphasis[b]);
    for (const g of order) {
      ctx.globalAlpha = this.alpha * mix(mix(SOFT, DIMMED, focus), 1, this.emphasis[g]);
      dots(this.members[g], colors[g]);
    }
    ctx.globalAlpha = this.alpha;

    if (this.hovered >= 0) {
      const style = getComputedStyle(this.host);
      const near = neighbours.subarray(this.hovered * k, (this.hovered + 1) * k);
      const [x, y] = this.at(this.hovered, view);
      ctx.strokeStyle = style.getPropertyValue('--accent');
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (const j of near) {
        ctx.moveTo(x, y);
        ctx.lineTo(...this.at(j, view));
      }
      ctx.stroke();
      for (const j of near) dots([j], colors[group[j]], 1.5);
      ctx.strokeStyle = style.getPropertyValue('--ink');
      ctx.lineWidth = 2;
      dots([this.hovered], colors[group[this.hovered]], 3);
    }
  }
}
