import { useEffect, useId, useRef, useState } from 'react';
import SmilesDrawer from 'smiles-drawer';
import { STRUCTURE_THEMES, useTheme } from './theme';

type SmilesStructureProps = {
  smiles: string;
  width: number;
  height: number;
  alt?: string;
  /** Use all of a small area: cut off the empty border that the drawing comes with. */
  crop?: boolean;
};

/** Space around a cropped drawing, and the least it shows, so that small molecules are not blown up (drawing units). */
const MARGIN = 6;
const LEAST = 150;

function cropTo(svg: SVGSVGElement, ratio: number) {
  const box = svg.getBBox();
  const width = Math.max(box.width + 2 * MARGIN, (box.height + 2 * MARGIN) * ratio, LEAST);
  const height = width / ratio;
  const [x, y] = [box.x + (box.width - width) / 2, box.y + (box.height - height) / 2];
  svg.setAttribute('viewBox', `${x} ${y} ${width} ${height}`);
}

/** Client-side 2D structure from SMILES (no backend / RDKit). */
export function SmilesStructure({ smiles, width, height, alt, crop = false }: SmilesStructureProps) {
  const reactId = useId();
  const svgId = `smiles-${reactId.replace(/:/g, '')}`;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [error, setError] = useState(false);
  const theme = useTheme();

  // Tile SMILES can carry trailing whitespace (e.g. a newline from the CSV export),
  // which smiles-drawer rejects; trim before parsing.
  const cleaned = smiles.trim();

  useEffect(() => {
    setError(false);
    const el = svgRef.current;
    if (!el || !cleaned) {
      setError(true);
      return;
    }
    el.replaceChildren();
    const drawer = new SmilesDrawer.SvgDrawer({ width, height, themes: STRUCTURE_THEMES });
    SmilesDrawer.parse(
      cleaned,
      (tree: unknown) => {
        try {
          drawer.draw(tree, el, theme);
          if (crop) cropTo(el, width / height);
        } catch {
          setError(true);
        }
      },
      () => setError(true)
    );
  }, [cleaned, width, height, theme, crop]);

  return (
    <div style={{ position: 'relative', width, height }}>
      <svg
        ref={svgRef}
        id={svgId}
        width={width}
        height={height}
        role="img"
        aria-label={alt ?? 'Molecule structure'}
        style={{ display: 'block', background: 'var(--surface)', visibility: error ? 'hidden' : 'visible' }}
      />
      {error && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: 'var(--ink-3)',
            fontSize: 12
          }}
        >
          No structure available
        </div>
      )}
    </div>
  );
}
