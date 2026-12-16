/** Height of the footer bar in px; views that size themselves from window.innerHeight subtract it. */
export const LEGAL_FOOTER_HEIGHT = 28;

/** Legal notice footer, shown on every screen (Impressum must always be reachable). */
export function LegalFooter() {
  return (
    <footer className="legal-footer">
      <a href="https://schwede.dev/impressum" target="_blank" rel="noopener">
        Impressum / Legal notice
      </a>
      <a href="https://schwede.dev/datenschutz#chemmaps" target="_blank" rel="noopener">
        Datenschutz / Privacy
      </a>
      <span>
        Data:{' '}
        <a href="https://www.ebi.ac.uk/chembl/" target="_blank" rel="noopener">
          ChEMBL
        </a>{' '}
        (
        <a href="https://creativecommons.org/licenses/by-sa/3.0/" target="_blank" rel="noopener">
          CC BY-SA 3.0
        </a>
        ),{' '}
        <a href="https://pubchem.ncbi.nlm.nih.gov/" target="_blank" rel="noopener">
          PubChem
        </a>
        ,{' '}
        <a href="https://zinc.docking.org/" target="_blank" rel="noopener">
          ZINC
        </a>
      </span>
    </footer>
  );
}
