"""Import a map built on the cluster (``benchmark/build.py``) into the local app.

Copies ``data/maps/<slug>/app/`` (compact tiles, SMILES store, embedding store) to
``data/deepscatter/<slug>/`` and registers the dataset in the Deepscatter catalog, so the
backend lists and serves it. No Postgres rows are written.

Fetch and import in one go with ``scripts/fetch_map.sh``; or, with the files already local:

    python -m scripts.import_map zinc250k_mf [chembl_mf …]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services import deepscatter_catalog, deepscatter_tiles  # noqa: E402


def import_map(slug: str, src: Path | None = None) -> dict:
    root = Path(__file__).resolve().parents[2]
    src = src or root / "data" / "maps" / slug / "app"
    meta = src / "dataset.json"
    if not meta.is_file():
        raise SystemExit(f"{meta} missing; fetch data/maps/{slug}/app/ from the cluster first")
    dest = deepscatter_tiles.deepscatter_root() / slug
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("dataset.json"))
    entry = json.loads(meta.read_text())
    entry["id"] = -abs(hash(slug)) % 1_000_000_000
    entry["deepscatter_orders"] = deepscatter_tiles.available_orders(slug)
    deepscatter_catalog.upsert_entry(entry)
    size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"{slug}: {entry['molecule_count']:,} molecules, orders {entry['deepscatter_orders']}, "
          f"{size / 1e9:.2f} GB -> {dest}")
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slugs", nargs="+")
    for slug in ap.parse_args().slugs:
        import_map(slug)


if __name__ == "__main__":
    main()
