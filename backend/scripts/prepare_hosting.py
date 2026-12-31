"""Prepare the maps shown on chemmaps.de for upload to Cloudflare Pages.

GitHub Pages serves the page itself, but at most 1 GB, and PubChem alone has 2.4 GB of tiles, vectors
and lists. Cloudflare Pages has no such limit, but allows 20,000 files of up to 25 MiB per project. So
the files are spread over several projects, and the manifests of the maps say where the other parts are.

    python -m scripts.prepare_hosting ../data/hosted

writes one folder per project (with hard links, so they take no space) and prints the commands that
upload them (without ``--force``, wrangler makes a Worker with another address instead of a Pages project).
The frontend finds the maps through ``VITE_DATA_URL`` and lists those of
``frontend/src/hostedDatasets.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAPS = {
    "pubchem9m_molformer": ROOT / "data/maps/pubchem9m_molformer/app",
    "zinc250k_mf": ROOT / "data/maps/zinc250k_mf/app",
    "chembl_mf_groups": ROOT / "data/maps/chembl_mf_groups/app",
}
#: The maps on the page, and their load orders.
SHOWN = ROOT / "frontend/src/hostedDatasets.json"
#: Project with the manifests, the tiles and everything not listed below.
MAIN = "chemmaps-maps"
#: Parts in other projects: these have almost as many files as fit into one.
APART = {
    ("pubchem9m_molformer", "near"): "chemmaps-pubchem-lists",
    ("pubchem9m_molformer", "vectors"): "chemmaps-pubchem-vectors",
    ("chembl_mf_groups", "near"): "chemmaps-chembl-details",
    ("chembl_mf_groups", "vectors"): "chemmaps-chembl-details",
}
#: Parts that the app reads, and the entries of a manifest that point to them.
STORES = {"smiles": "smiles_store", "vectors": "vector_store", "groups": "group_store", "near": "neighbour_store"}
MOST_FILES = 20_000
MOST_BYTES = 25 * 1024 * 1024
#: Any page may read the files, as chemmaps.de is another site. An hour, so that a new upload is seen soon.
HEADERS = """/*
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=3600
  X-Robots-Tag: noindex
"""
#: Without this file, Cloudflare answers with the start page when a file is missing.
MISSING = """<!doctype html>
<meta charset="utf-8">
<title>Map data of ChemMaps</title>
<p>This address only holds the files of the maps on <a href="https://chemmaps.de">chemmaps.de</a>.</p>
"""


def manifest_for(slug: str, path: Path, url: str) -> str:
    """The manifest with the addresses of the parts that are in another project."""
    manifest = json.loads(path.read_text())
    manifest.pop("embedding_store", None)  # for the backend only
    for part, key in STORES.items():
        project = APART.get((slug, part))
        if project and key in manifest:
            manifest[key] = manifest[key].replace("..", f"{url.format(project=project)}/{slug}", 1)
    return json.dumps(manifest, indent=2) + "\n"


def prepare(out: Path, url: str) -> dict[str, tuple[int, int]]:
    """Files and bytes of each project. Only the load orders that the page offers are taken."""
    sizes: dict[str, tuple[int, int]] = {}
    shown = {d["slug"]: d["deepscatter_orders"] for d in json.loads(SHOWN.read_text())}
    if shown.keys() != MAPS.keys():
        raise SystemExit(f"{SHOWN.name} lists other maps than this script: {', '.join(shown)}")
    for slug, app in MAPS.items():
        orders = shown[slug]
        for order in orders:
            if not (app / order / "manifest.json").exists():
                raise SystemExit(f"{app / order}: no map there")
        for part in [*orders, "smiles", "groups", *(f"{store}/{order}" for store in ("vectors", "near") for order in orders)]:
            project = APART.get((slug, part.split("/")[0]), MAIN)
            for file in sorted((app / part).rglob("*")):
                if not file.is_file():
                    continue
                to = out / project / slug / file.relative_to(app)
                to.parent.mkdir(parents=True, exist_ok=True)
                if part in orders and file.name == "manifest.json":
                    to.write_text(manifest_for(slug, file, url))
                else:
                    os.link(file, to)
                size = to.stat().st_size
                if size > MOST_BYTES:
                    raise SystemExit(f"{file}: {size:,} bytes, more than Cloudflare Pages takes")
                files, total = sizes.get(project, (0, 0))
                sizes[project] = (files + 1, total + size)
    for project, (files, _) in sizes.items():
        (out / project / "_headers").write_text(HEADERS)
        (out / project / "404.html").write_text(MISSING)
        if files + 2 > MOST_FILES:
            raise SystemExit(f"{project}: {files:,} files, more than Cloudflare Pages takes")
    return sizes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="new folder, on the same disk as the maps")
    ap.add_argument("--url", default="https://{project}.pages.dev", help="address of a project")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists already; remove it first")
    for project, (files, total) in prepare(args.out, args.url).items():
        print(f"# {files:,} files, {total / 1e6:,.0f} MB")
        print(f"npx wrangler pages project create {project} --production-branch main --force  # once")
        print(f"npx wrangler pages deploy {args.out / project} --project-name {project} --branch main")


if __name__ == "__main__":
    main()
