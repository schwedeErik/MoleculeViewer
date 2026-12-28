import type Scatterplot from 'deepscatter';
import { adaptRendererToScale, enableHiDpiCanvas } from './autoDensity';

/**
 * Deepscatter 2.x reads the size of the map once, when it is created, and has
 * no way to change it later. Everything that depends on the size is updated
 * here in place, so loaded tiles, colours and handlers stay as they are.
 */

/* Deepscatter internals used here (not part of its typed API). */
type Scale = (v: number) => number;
type Transform = { k: number; x: number; y: number; translate(x: number, y: number): Transform };
type Zoom = {
  width: number;
  height: number;
  transform: Transform;
  svg_element_selection: { node(): SVGSVGElement & { __zooming?: unknown; __transition?: unknown } };
  zoomer: {
    extent(e: [[number, number], [number, number]]): unknown;
    transform(selection: unknown, t: Transform): void;
  };
  _scales?: unknown;
  scales(): { x: Scale; y: Scale };
  current_center(): [number, number];
  webgl_scale(): number[];
};
type Framebuffer = { width: number; height: number; resize(w: number, h: number): void };
type Renderer = {
  canvas: HTMLCanvasElement;
  width: number;
  height: number;
  fbos: Record<string, Framebuffer>;
  zoom: Zoom;
  _default_webgl_scale?: number[];
  _webgl_scale_history: [number[], number[]];
};
type Plot = { width: number; height: number; _renderer?: Renderer };

/** Framebuffers that Deepscatter creates at the size of the canvas. */
const CANVAS_SIZED_FBOS = ['lines', 'points', 'ping', 'pong', 'contour', 'colorpicker'];

/** True while a pan, pinch or animated zoom runs; it would carry on with the old size. */
export function isViewMoving(plot: InstanceType<typeof Scatterplot>): boolean {
  const svg = (plot as unknown as Plot)._renderer?.zoom.svg_element_selection.node();
  return Boolean(svg?.__zooming || svg?.__transition);
}

/**
 * Resize the map to `width` × `height` CSS pixels. The place in the centre
 * stays there and the zoom level is kept; zoom level 1 fits the whole map into
 * the area, so the map grows and shrinks with it. Clears the 2D background
 * canvas, which the caller has to repaint. Returns false if nothing changed.
 */
export function resizePlot(
  plot: InstanceType<typeof Scatterplot>,
  container: HTMLElement,
  width: number,
  height: number
): boolean {
  const p = plot as unknown as Plot;
  const r = p._renderer;
  if (!r || (p.width === width && p.height === height)) return false;
  const { zoom } = r;
  const [cx, cy] = zoom.current_center();

  p.width = width;
  p.height = height;
  for (const el of container.querySelectorAll('.deepscatter_container > div > :is(canvas, svg)')) {
    el.setAttribute('width', String(width));
    el.setAttribute('height', String(height));
  }
  // Browser zoom changes the pixel density along with the size.
  adaptRendererToScale(plot, enableHiDpiCanvas(container, width, height));

  r.width = r.canvas.width;
  r.height = r.canvas.height;
  for (const name of CANVAS_SIZED_FBOS) r.fbos[name]?.resize(r.width, r.height);

  zoom.width = width;
  zoom.height = height;
  zoom.zoomer.extent([
    [0, 0],
    [width, height]
  ]);
  zoom._scales = undefined; // cached for the old size
  const { x, y } = zoom.scales();
  r._default_webgl_scale = zoom.webgl_scale();
  r._webgl_scale_history = [r._default_webgl_scale, r._default_webgl_scale];

  // Through d3-zoom, so that the next pan starts here and on_zoom is called.
  const t = zoom.transform;
  const toX = width / 2 - t.k * x(cx);
  const toY = height / 2 - t.k * y(cy);
  zoom.zoomer.transform(zoom.svg_element_selection, t.translate((toX - t.x) / t.k, (toY - t.y) / t.k));
  return true;
}
