/**
 * Canvas on top of the map that draws the grouped molecules, at their map
 * positions or (on request) rearranged. While a layout is computed the dots
 * follow it live; afterwards the movement can be replayed, one group after
 * another, on request with trails that show what went where. All groups are drawn
 * softly until the user points at one, which then stands out, with the groups
 * most similar to it a little fainter. It never takes pointer events:
 * Deepscatter keeps handling pan and zoom, and the overlay redraws with
 * whatever view Deepscatter currently has.
 */
import { DotLayer, type DotGroup } from './dotLayer';
import type { Bounds } from './vectorStore';

/* Deepscatter internals used here (not part of its typed API). */
type Renderer = {
  canvas?: HTMLCanvasElement;
  max_ix: number;
  width: number;
  height: number;
  zoom?: {
    zoom_to_bbox(box: Bounds, ms: number, margin: number): void;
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
  /** Molecules are drawn up to this row of the load order. */
  maxIx: number;
};

const ordered = ([a, b]: [number, number]): [number, number] => (a <= b ? [a, b] : [b, a]);

/** Factor and offset of a scale. */
const linear = (scale: (v: number) => number): [number, number] => [scale(1) - scale(0), scale(0)];

export function readMapView(plot: unknown): MapView | null {
  const renderer = (plot as { _renderer?: Renderer } | null)?._renderer;
  const zoom = renderer?.zoom;
  const corners = zoom?.current_corners();
  if (!renderer || !zoom || !corners) return null;
  const { x_, y_ } = zoom.scales();
  const { k, x, y } = zoom.transform;
  return { toX: x_, toY: y_, k, tx: x, ty: y, bounds: { x: ordered(corners.x), y: ordered(corners.y) }, maxIx: renderer.max_ix };
}

const still = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Bring an area of the map into view. */
export function flyTo(plot: unknown, bounds: Bounds, ms = 800) {
  (plot as { _renderer?: Renderer } | null)?._renderer?.zoom?.zoom_to_bbox(bounds, still() ? 0 : ms, 1);
}

/** The dots should fill at least this share of the free area, along one side, and this share of them be in it. */
const FILLED = 0.5;
const VISIBLE = 0.9;
/** Free space around them. */
const MARGIN = 1.25;

/**
 * The view that shows the dots at ``places`` well, in the area that the legend on the left and the
 * button bar at the bottom leave free. Null when the present view does already.
 */
export function viewOf(plot: unknown, host: HTMLElement, places: Float32Array): Bounds | null {
  const view = readMapView(plot);
  const n = places.length / 2;
  if (!view || n === 0) return null;
  const { width, height, left, bottom } = host.getBoundingClientRect();
  const legend = host.querySelector('.groups-panel')?.getBoundingClientRect();
  const bar = host.querySelector('.untangle-panel')?.getBoundingClientRect();
  // On a small screen they can take up most of it; then there is no free side.
  const covered = (part: number) => (part > 0.5 ? 0 : Math.max(0, part));
  const x0 = legend ? covered((legend.right - left) / width) : 0;
  const y1 = 1 - (bar ? covered((bottom - bar.top) / height) : 0);
  const free = { x: [x0, 1], y: [0, y1] } as const;

  /** Of the dots along one side of the screen, as shares of it: where the middle 96 % begin and end. */
  const along = (axis: 0 | 1) => {
    const [a, b] = linear(axis ? view.toY : view.toX);
    const all = Float64Array.from({ length: n }, (_, i) => (a * places[2 * i + axis] + b) / (axis ? height : width)).sort();
    return [all[Math.floor(0.02 * n)], all[Math.ceil(0.98 * n) - 1]];
  };
  const dots = { x: along(0), y: along(1) };
  const size = (of: { x: readonly number[]; y: readonly number[] }, axis: 'x' | 'y') => of[axis][1] - of[axis][0];
  const fills = Math.max(size(dots, 'x') / size(free, 'x'), size(dots, 'y') / size(free, 'y'));
  if (fills === 0) return null;
  let visible = 0;
  const [[ax, bx], [ay, by]] = [linear(view.toX), linear(view.toY)];
  for (let i = 0; i < n; i++) {
    const [x, y] = [(ax * places[2 * i] + bx) / width, (ay * places[2 * i + 1] + by) / height];
    visible += Number(x >= x0 && x <= 1 && y >= 0 && y <= y1);
  }
  if (fills >= FILLED && visible >= VISIBLE * n) return null;

  /** From the present view to the new one, both sides alike. */
  const zoom = fills * MARGIN;
  const side = (axis: 'x' | 'y', [a, b]: [number, number], length: number): [number, number] => {
    const from = (dots[axis][0] + dots[axis][1]) / 2 - (zoom * (free[axis][0] + free[axis][1])) / 2;
    return ordered([(from * length - b) / a, ((from + zoom) * length - b) / a]);
  };
  return { x: side('x', [ax, bx], width), y: side('y', [ay, by], height) };
}

export type OverlayPoints = {
  /** Positions at the start: those on the map, or those in the step before. */
  from: Float32Array;
  /** Rearranged positions; those at the start until a layout has begun. */
  to: Float32Array;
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

/** Rearranging: the largest groups move one by one, all others together at the end. */
const ONE_BY_ONE = 6;
/** How long one group moves, and how long after it the next one starts. */
const GROUP_MS = 800;
const NEXT_MS = 400;
/** How long a trail takes to fade once its group has arrived. */
const TRAIL_FADE_MS = 600;
/** The way back to the map, all groups together. */
const BACK_MS = 900;
const FADE_MS = 200;
/** Smallest base diameter for ``n`` dots: few of them can be large and easy to hit. */
const minDiameter = (n: number) => 4 * Math.min(1, Math.sqrt(5000 / n));
/** From this many dots on the graphics card draws them. Then only a group that stands out can have trails. */
const MANY = 5000;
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
/** Dots go this fast towards their places in the latest round of a running layout. */
const FOLLOW_MS = 60;
/** Opacity of the groups that wait while another one moves. */
const WAITING = 0.35;
const TRAIL_OPACITY = 0.4;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const ease = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);

export class UntangleOverlay {
  private canvas = document.createElement('canvas');
  /** Null with few dots and no trails, or when the browser cannot provide it. */
  private layer: DotLayer | null = null;
  /** The layer has the current ``to`` places. */
  private uploaded = false;
  private points: OverlayPoints | null = null;
  /** Place in the whole movement: 0 = positions at the start, 1 = rearranged. */
  private t = 0;
  /** For each step (one large group, or all others): how far it has moved, and how visible its trails are. */
  private moved: number[] = [];
  private trail: number[] = [];
  private motion: { from: number; to: number; start: number; ms: number; done: () => void } | null = null;
  /** Latest places of a layout that is being computed. */
  private goal: Float32Array | null = null;
  private running = false;
  private alpha = 1;
  /** Whether to draw trails from the positions at the start. */
  private trails = false;
  private hovered = -1;
  /** Group of the card under the pointer, or -1, and the groups the user selected. */
  private card = -1;
  private selected: number[] = [];
  /** Groups that stand out now, and those that will once the pointer has stayed. */
  private focused: number[] = [];
  private next = { groups: [] as number[], since: 0 };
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
    private diameter: () => number,
    /** Told the place in the movement whenever it changes. */
    private onProgress: (t: number) => void
  ) {
    this.canvas.className = 'untangle-canvas';
    host.appendChild(this.canvas);
  }

  /** Draw new points, at the place ``t`` in their movement. */
  show(points: OverlayPoints, t = 0) {
    this.points = points;
    this.motion = null;
    this.goal = null;
    this.running = false;
    this.alpha = 1;
    this.hovered = -1;
    this.card = -1;
    // Selected groups stand out at once, so that nothing flickers when only details have changed.
    this.focused = this.selected;
    this.next = { groups: this.selected, since: 0 };
    this.members = points.colors.map(() => []);
    points.group.forEach((g, i) => this.members[g].push(i));
    this.emphasis = points.colors.map((_, g) => Number(this.selected.includes(g)));
    this.prepareLayer();
    this.setProgress(t);
    this.drawn = '';
    if (!this.frame) this.frame = requestAnimationFrame(this.tick);
  }

  private prepareLayer() {
    const { group, from, sizes } = this.points!;
    const wanted = group.length > MANY || this.trails;
    if (!wanted || this.layer?.lost) this.dropLayer();
    if (!wanted) return;
    try {
      this.layer ??= new DotLayer();
      this.layer.canvas.className = 'untangle-canvas';
      this.host.insertBefore(this.layer.canvas, this.canvas);
      this.layer.setDots(this.members, from, sizes);
      this.uploaded = false;
    } catch (e) {
      console.warn('Drawing the dots without the graphics card', e);
      this.dropLayer();
    }
  }

  private dropLayer() {
    this.layer?.destroy();
    this.layer = null;
  }

  /** Change the groups' colours without moving the dots. */
  recolor(colors: string[]) {
    if (!this.points) return;
    this.points = { ...this.points, colors };
    this.drawn = '';
  }

  /** Show or hide the trails. */
  showTrails(on: boolean) {
    if (on === this.trails) return;
    this.trails = on;
    if (this.points && this.points.group.length <= MANY) this.prepareLayer();
    this.drawn = '';
  }

  /** Head for the places of the latest round of a layout; ``done`` marks its last ones. */
  follow(places: Float32Array, done: boolean) {
    if (!this.points) return;
    if (!this.running) {
      // Start from where the dots are drawn now.
      this.points = { ...this.points, to: this.places() };
      this.uploaded = false;
      this.scrubTo(1);
    }
    this.goal = places;
    this.running = !done;
    if (still()) {
      if (done) this.points = { ...this.points, to: places };
      this.uploaded = false;
      this.goal = null;
      this.drawn = '';
    }
  }

  /** Where the dots are drawn now. */
  places(): Float32Array {
    const { from, to, group } = this.points!;
    return to.map((v, a) => mix(from[a], v, this.moved[Math.min(group[a >> 1], ONE_BY_ONE)]));
  }

  /** Stay where the dots are drawn now, whatever they were heading for. Returns the rearranged positions and the place in the movement. */
  halt(): { to: Float32Array; t: number } {
    this.motion?.done();
    this.motion = null;
    this.goal = null;
    this.running = false;
    return { to: this.points!.to, t: this.t };
  }

  /** Make the group of a card under the pointer stand out; -1 clears. */
  focus(group: number) {
    this.card = group;
  }

  /** Keep these groups standing out. */
  select(groups: number[]) {
    this.selected = groups;
  }

  /** Dots are on their way, so none can be pointed at. */
  get moving(): boolean {
    return this.motion !== null;
  }

  /** Group of a dot. */
  groupOf(i: number): number {
    return this.points?.group[i] ?? -1;
  }

  /** Move to the rearranged positions (1) or those at the start (0). */
  moveTo(target: 0 | 1): Promise<void> {
    this.motion?.done();
    this.goal = null;
    this.running = false;
    if (still()) {
      this.scrubTo(target);
      return Promise.resolve();
    }
    const ms = target ? this.duration() * (1 - this.t) : BACK_MS;
    return new Promise((done) => {
      this.motion = { from: this.t, to: target, start: performance.now(), ms, done };
    });
  }

  /** Jump to any place in the movement (0 to 1) and stay there. */
  scrubTo(t: number) {
    this.motion?.done();
    this.motion = null;
    this.setProgress(t);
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
    if (!view || !this.points || this.motion) return -1;
    let best = HIT_RADIUS ** 2;
    let found = -1;
    const { from, to, group } = this.points;
    const [ax, bx] = linear(view.toX);
    const [ay, by] = linear(view.toY);
    for (let i = 0; i < group.length; i++) {
      const t = this.moved[Math.min(group[i], ONE_BY_ONE)];
      const dx = ax * (from[2 * i] + (to[2 * i] - from[2 * i]) * t) + bx - px;
      const dy = ay * (from[2 * i + 1] + (to[2 * i + 1] - from[2 * i + 1]) * t) + by - py;
      const d = dx * dx + dy * dy;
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
    this.motion?.done();
    this.motion = null;
    this.points = null;
    this.canvas.remove();
    this.dropLayer();
  }

  private steps(): number {
    return Math.min(ONE_BY_ONE, this.members.length - 1) + 1;
  }

  private duration(): number {
    return (this.steps() - 1) * NEXT_MS + GROUP_MS + TRAIL_FADE_MS;
  }

  private setProgress(t: number) {
    this.t = t;
    const now = t * this.duration();
    this.moved = [];
    this.trail = [];
    for (let s = 0; s < this.steps(); s++) {
      const since = now - s * NEXT_MS;
      this.moved.push(ease(clamp01(since / GROUP_MS)));
      this.trail.push(Math.min(clamp01(since / 100), clamp01((GROUP_MS + TRAIL_FADE_MS - since) / TRAIL_FADE_MS)));
    }
    this.onProgress(t);
  }

  private step(i: number): number {
    return Math.min(this.points!.group[i], ONE_BY_ONE);
  }

  private at(i: number, view: MapView, t = this.moved[this.step(i)]): [number, number] {
    const { from, to } = this.points!;
    return [
      view.toX(from[2 * i] + (to[2 * i] - from[2 * i]) * t),
      view.toY(from[2 * i + 1] + (to[2 * i + 1] - from[2 * i + 1]) * t)
    ];
  }

  private tick = (now: number) => {
    this.frame = requestAnimationFrame(this.tick);
    const move = this.motion;
    if (move) {
      const p = move.ms > 0 ? clamp01((now - move.start) / move.ms) : 1;
      this.setProgress(move.from + (move.to - move.from) * p);
      if (p === 1) {
        this.motion = null;
        move.done();
      }
    }
    const view = this.view();
    if (!view || !this.points) return;
    const passed = now - this.lastTick;
    this.updateFocus(now);
    this.updateLive(passed);
    const { clientWidth: w, clientHeight: h } = this.host;
    const base = Math.max(minDiameter(this.points.group.length), this.diameter());
    // Redraw only when something visible changed.
    const state = [view.k, view.tx, view.ty, w, h, base.toFixed(2), this.t, this.alpha, this.hovered, ...this.emphasis].join();
    if (state === this.drawn) return;
    this.drawn = state;
    this.draw(view, w, h, base);
  };

  /** Bring the dots closer to the latest round. */
  private updateLive(passed: number) {
    if (!this.goal) return;
    const { goal } = this;
    const { to } = this.points!;
    const part = 1 - Math.exp(-passed / FOLLOW_MS);
    let farthest = 0;
    let spread = 0;
    for (let a = 0; a < to.length; a++) {
      const rest = goal[a] - to[a];
      to[a] += rest * part;
      farthest = Math.max(farthest, Math.abs(rest));
      spread = Math.max(spread, Math.abs(goal[a] - goal[a % 2]));
    }
    this.drawn = '';
    this.uploaded = false;
    if (!this.running && farthest < 1e-4 * spread) {
      to.set(goal);
      this.goal = null;
    }
  }

  private updateFocus(now: number) {
    let groups = this.card < 0 ? this.selected : [this.card];
    if (groups.length === 0 && this.hovered >= 0) groups = [this.points!.group[this.hovered]];
    if (groups.join() !== this.next.groups.join()) this.next = { groups, since: now };
    if (now - this.next.since >= DWELL_MS) this.focused = groups;
    const change = Math.min(1, (now - this.lastTick) / FOCUS_MS);
    this.lastTick = now;
    const related = (this.focused.length === 1 && this.points!.similar[this.focused[0]]) || [];
    this.emphasis = this.emphasis.map((e, g) => {
      const goal = this.focused.includes(g) ? 1 : related.includes(g) ? RELATED : 0;
      return e + Math.min(change, Math.max(-change, goal - e));
    });
  }

  private draw(view: MapView, w: number, h: number, base: number) {
    const { canvas } = this;
    const { colors, sizes, group, neighbours, k, to } = this.points!;
    if (this.layer?.lost) this.dropLayer();
    const { layer } = this;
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
    /** A wedge from each dot's place on the map (thin end) to where it is now. */
    const wedges = (of: Iterable<number>, color: string) => {
      ctx.beginPath();
      for (const i of of) {
        const [x0, y0] = this.at(i, view, 0);
        const [x1, y1] = this.at(i, view);
        const length = Math.hypot(x1 - x0, y1 - y0);
        const r = (base * sizes[i]) / 2;
        if (length <= r) continue;
        const nx = (-(y1 - y0) / length) * r * 0.7;
        const ny = ((x1 - x0) / length) * r * 0.7;
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1 + nx, y1 + ny);
        ctx.lineTo(x1 - nx, y1 - ny);
        ctx.closePath();
      }
      ctx.fillStyle = color;
      ctx.fill();
    };

    /** What the layer draws. */
    const groups: DotGroup[] = [];
    const trails: DotGroup[] = [];
    const focus = Math.max(...this.emphasis);
    const moving = Math.max(...this.trail);
    // Large groups over small ones, and whatever stands out on top.
    const order = Array.from(this.members.keys())
      .reverse()
      .sort((a, b) => this.emphasis[a] - this.emphasis[b]);
    for (const g of order) {
      const own = this.emphasis[g];
      const trail = this.trail[Math.min(g, ONE_BY_ONE)];
      // Only the group itself gets trails, not the similar ones.
      const chosen = clamp01((own - RELATED) / (1 - RELATED));
      const trailOpacity = this.alpha * TRAIL_OPACITY * Math.max(chosen, group.length > MANY ? 0 : trail * (1 - focus));
      const moved = this.moved[Math.min(g, ONE_BY_ONE)];
      if (this.trails && trailOpacity > 0) {
        if (layer) trails.push({ group: g, color: colors[g], opacity: trailOpacity, moved });
        else {
          ctx.globalAlpha = trailOpacity;
          wedges(this.members[g], colors[g]);
        }
      }
      const unfocused = mix(SOFT, WAITING, moving) + (1 - WAITING) * trail;
      const opacity = this.alpha * Math.min(1, mix(mix(unfocused, DIMMED, focus), 1, own));
      if (layer) groups.push({ group: g, color: colors[g], opacity, moved });
      else {
        ctx.globalAlpha = opacity;
        dots(this.members[g], colors[g]);
      }
    }
    if (layer) {
      if (!this.uploaded) layer.setTargets(to);
      this.uploaded = true;
      layer.draw(w, h, dpr, linear(view.toX), linear(view.toY), base, groups, trails);
    }
    ctx.globalAlpha = this.alpha;

    if (this.hovered >= 0) {
      const style = getComputedStyle(this.host);
      const near = neighbours.subarray(this.hovered * k, (this.hovered + 1) * k);
      const color = colors[group[this.hovered]];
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
      const [x0, y0] = this.at(this.hovered, view, 0);
      if (this.trails && Math.hypot(x - x0, y - y0) > 1) {
        // Where it was on the map: an empty ring at the thin end of its trail.
        wedges([this.hovered], color);
        ctx.beginPath();
        ctx.arc(x0, y0, base, 0, 2 * Math.PI);
        ctx.stroke();
      }
      dots([this.hovered], color, 3);
    }
  }
}
