#!/usr/bin/env python3
"""
Step 0: Restore and SHA-256 verify raw RCSB PDB mmCIF files listed in
data/processed/data_manifest.csv into data/raw/pdb/mmcif/.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "processed" / "data_manifest.csv"
MMCIF_DIR = ROOT / "data" / "raw" / "pdb" / "mmcif"
MMCIF_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    df = pd.read_csv(MANIFEST)
    pdb_rows = df[(df["source"] == "RCSB_PDB") & (df["included_in_atlas"] == "Y")]
    verified, downloaded, mismatches = 0, 0, []

    for _, row in pdb_rows.iterrows():
        pid = str(row["accession"]).strip().upper()
        expected = str(row["sha256"]).strip()
        out_path = MMCIF_DIR / f"pdb_{pid.lower().zfill(8)}.cif.gz"
        if not out_path.exists():
            url = f"https://files.rcsb.org/download/{pid}.cif.gz"
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            out_path.write_bytes(r.content)
            downloaded += 1
        actual = sha256_file(out_path)
        if expected and actual != expected:
            mismatches.append((pid, expected, actual))
        else:
            verified += 1

    print(f"Verified: {verified}/{len(pdb_rows)} | Downloaded: {downloaded} | SHA-256 mismatches: {len(mismatches)}")
    if mismatches:
        raise RuntimeError(f"Checksum mismatch(es): {mismatches[:5]}")


if __name__ == "__main__":
    main()
