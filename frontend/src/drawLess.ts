/** Enough for tiles that are still arriving. */
const PAUSE_MS = 250;

type Renderer = {
  tick(mode?: string): void;
  canvas: HTMLCanvasElement;
  zoom: { transform: { k: number; x: number; y: number } };
  prefs: { duration: number };
  most_recent_restart: number;
};

/**
 * Deepscatter draws the whole map in every frame, also when nothing changes. With many dots this keeps
 * the graphics card from comparing molecules, which then takes up to three times as long. So while the
 * card is ``busy``, draw only what changes: the view, the size, the settings, and now and then new tiles.
 */
export function drawLessWhile(plot: unknown, busy: () => boolean) {
  const r = (plot as { _renderer?: Renderer } | null)?._renderer;
  if (!r) return;
  const draw = r.tick.bind(r);
  let drawnAt = 0;
  let drawn = '';
  r.tick = (mode) => {
    const { k, x, y } = r.zoom.transform;
    const view = [k, x, y, r.canvas.width, r.canvas.height].join();
    const now = Date.now();
    const changing = view !== drawn || now - r.most_recent_restart < r.prefs.duration + PAUSE_MS;
    if (busy() && !changing && now - drawnAt < PAUSE_MS) return;
    draw(mode);
    drawnAt = now;
    drawn = view;
  };
}
