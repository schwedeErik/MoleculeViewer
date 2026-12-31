"""Build everything the explainer's opening shows about its one molecule.

The page opens on one compound built out of the map's points, as a rotating
ball-and-stick model. The points then become its embedding, collapse to its
position on the map, and burst out into the whole map. The molecule is
aspirin, PubChem CID 2244: one of the best-known entries in PubChem.

This writes, for that molecule:

  atoms, bonds   a 3D conformer with hydrogens (RDKit ETKDG + MMFF)
  embedding      its real MoLFormer-XL embedding (768 floats), from
                 app.services.molformer, the model the ranking research uses
  map            where it actually sits on the PubChem map, in the frame of
                 the explainer's point sample (0..1, y up), found by looking
                 its SMILES up in the dataset's SMILES store and its rank in
                 the map tiles; and the group it is in

    python -m scripts.build_explainer_molecule            # all of it
    python -m scripts.build_explainer_molecule --no-embed # keep the stored embedding

Run scripts.build_explainer_data first: the map position uses the sample's frame.
Writes frontend/public/explainer/molecule.json.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from scripts.build_explainer_data import DATASET, in_frame, load_groups, load_tiles, map_dir, public_dir

NAME = "Aspirin"
CID = 2244
SMILES = "CC(=O)OC1=CC=CC=C1C(=O)O"
CHARGED = "CC(=O)OC1=CC=CC=C1C(=O)[O-]"  # how PubChem-derived datasets often store it
SEED = 2244  # fixed, so the conformer (and the page) is the same on every build

OUT = public_dir() / "molecule.json"


def conformer() -> tuple[list[dict], list[dict]]:
    mol = Chem.AddHs(Chem.MolFromSmiles(SMILES))
    if AllChem.EmbedMolecule(mol, randomSeed=SEED) != 0:
        raise SystemExit("embedding failed")
    AllChem.MMFFOptimizeMolecule(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)  # alternating double bonds in the ring

    conf = mol.GetConformer()
    pos = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    n = len(pos)
    cx = sum(p.x for p in pos) / n
    cy = sum(p.y for p in pos) / n
    cz = sum(p.z for p in pos) / n
    atoms = [
        {"x": round(p.x - cx, 4), "y": round(p.y - cy, 4), "z": round(p.z - cz, 4), "el": a.GetSymbol()}
        for a, p in zip(mol.GetAtoms(), pos)
    ]
    bonds = [
        {"a": b.GetBeginAtomIdx(), "b": b.GetEndAtomIdx(), "order": int(b.GetBondTypeAsDouble())}
        for b in mol.GetBonds()
    ]
    return atoms, bonds


def embedding() -> list[float]:
    from app.services.molformer import MODEL, embed

    vec = embed([SMILES], show_progress=False)[0]
    print(f"  {MODEL}: {vec.shape[0]} values, range {vec.min():.3f}..{vec.max():.3f}")
    return [round(float(v), 4) for v in vec]


def find_rank(slug: str) -> int:
    """The molecule's rank in the dataset, from its SMILES store (neutral or charged form)."""
    # The store holds the dataset's own (often charged) form: aspirin as the carboxylate.
    forms = {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in (SMILES, CHARGED)}
    store = map_dir(slug) / "smiles"
    index = json.loads((store / "index.json").read_text())
    for chunk in range(index["chunks"]):
        text = gzip.decompress((store / index["path"].format(chunk=chunk)).read_bytes()).decode()
        for line_no, line in enumerate(text.splitlines()):
            smi = line.split("\t")[-1]
            if smi in forms:
                return index["base"] + chunk * index["chunk_size"] + line_no
    raise SystemExit(f"{NAME} not found in the {slug} SMILES store")


def map_position(slug: str) -> dict:
    rank = find_rank(slug)
    xy, ranks = load_tiles(slug)
    hit = np.flatnonzero(ranks == rank)
    if len(hit) == 0:
        raise SystemExit(f"rank {rank} not in the {slug} tiles")
    frame = json.loads((OUT.parent / f"{slug}-sample.json").read_text())["frame"]
    x, y = (round(float(v), 5) for v in in_frame(xy[hit[:1]], frame)[0])
    of, groups = load_groups(slug)
    group = int(of[rank - 1])
    print(f"  {NAME} is rank {rank:,} in {slug}, at ({x}, {y}) in the sample frame, in group {group} of {groups[group]['size']:,}")
    return {"dataset": slug, "rank": int(rank), "x": x, "y": y, "group": group, "group_size": groups[group]["size"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-embed", action="store_true", help="keep the embedding already in molecule.json")
    args = ap.parse_args()

    atoms, bonds = conformer()
    previous = json.loads(OUT.read_text()) if OUT.exists() else {}
    if args.no_embed and "embedding" in previous:
        emb = previous["embedding"]
    else:
        emb = {"model": "ibm-research/MoLFormer-XL-both-10pct", "values": embedding()}

    doc = {
        "name": NAME,
        "cid": CID,
        "smiles": SMILES,
        "atoms": atoms,
        "bonds": bonds,
        "embedding": emb,
        "map": map_position(DATASET),
    }
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"{NAME} (CID {CID}): {len(atoms)} atoms, {len(bonds)} bonds, {len(emb['values'])}-d embedding -> {OUT}")


if __name__ == "__main__":
    main()
