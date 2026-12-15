import type { CSSProperties } from 'react';

/** Height of the footer bar in px; views that size themselves from window.innerHeight subtract it. */
export const LEGAL_FOOTER_HEIGHT = 28;

const linkStyle: CSSProperties = { color: '#444', textDecoration: 'none' };

const sepStyle: CSSProperties = { color: '#bbb' };

/** Legal notice footer, shown on every screen (Impressum must always be reachable). */
export function LegalFooter() {
  return (
    <footer
      style={{
        flex: `0 0 ${LEGAL_FOOTER_HEIGHT}px`,
        height: LEGAL_FOOTER_HEIGHT,
        boxSizing: 'border-box',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        flexWrap: 'wrap',
        gap: 10,
        padding: '0 12px',
        fontSize: 12,
        color: '#666',
        background: '#fafafa',
        borderTop: '1px solid #e3e3e3',
        whiteSpace: 'nowrap',
        overflow: 'hidden'
      }}
    >
      <a href="https://schwede.dev/impressum" target="_blank" rel="noopener" style={linkStyle}>
        Impressum / Legal notice
      </a>
      <span style={sepStyle}>·</span>
      <a
        href="https://schwede.dev/datenschutz#chemmaps"
        target="_blank"
        rel="noopener"
        style={linkStyle}
      >
        Datenschutz / Privacy
      </a>
      <span style={sepStyle}>·</span>
      <span>
        Data:{' '}
        <a
          href="https://www.ebi.ac.uk/chembl/"
          target="_blank"
          rel="noopener"
          style={linkStyle}
        >
          ChEMBL
        </a>{' '}
        (
        <a
          href="https://creativecommons.org/licenses/by-sa/3.0/"
          target="_blank"
          rel="noopener"
          style={linkStyle}
        >
          CC BY-SA 3.0
        </a>
        ),{' '}
        <a href="https://pubchem.ncbi.nlm.nih.gov/" target="_blank" rel="noopener" style={linkStyle}>
          PubChem
        </a>
        ,{' '}
        <a href="https://zinc.docking.org/" target="_blank" rel="noopener" style={linkStyle}>
          ZINC
        </a>
      </span>
    </footer>
  );
}
