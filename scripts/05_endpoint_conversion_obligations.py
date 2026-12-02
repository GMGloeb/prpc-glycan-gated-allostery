#!/usr/bin/env python3
"""
Step 5: Residue-Level Conversion Obligation Maps for PrP Fibril Endpoints.

Evaluates all qualifying cryo-EM PrP fibril endpoints (infectious ex vivo strains:
7LNA 263K, 8EFU a22L, 7TD6 aRML, 7QIG RML, 8A00 ME7, 9DMY/9DMZ CWD, 9U0V Sc237,
9U0X MRC3, 9U10 HaMRC3; human GSS F198S: 7UMQ, 7UN5; recombinant fibrils: 6UUR,
6LNI, 7DWV; 23-144 fibrils: 7RL4, 8DJA, 8WZX) against the native human PrPC
reference (1QLZ) without inventing a single conversion movie.

Outputs:
  - data/processed/endpoint_conversion_obligations.csv
  - data/processed/endpoint_residue_obligations.csv
  - data/processed/endpoint_strain_matrix.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nma_helpers import AA3TO1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
CORE_SPAN = list(range(125, 228))


def extract_all_chain_heavy_contacts(pdb_id: str, res_map: dict) -> Dict:
    """For a fibril (or native monomer), extract human-mapped Ca positions and heavy-atom
    intramolecular + intermolecular contacts across all PrP chains in the assembly."""
    cif_gz = RAW / "pdb" / "mmcif" / f"pdb_{pdb_id.lower().zfill(8)}.cif.gz"
    st = gemmi.read_structure(str(cif_gz))
    model = st[0]
    auth_to_human = res_map["auth_to_human"]
    prp_chains = res_map["prp_chains"] or [res_map["primary_chain"]]

    # Collect per-chain human_res -> (CA, heavy_pts)
    chain_data = {}
    for cname in prp_chains:
        if cname not in [c.name for c in model]:
            continue
        chain = model[cname]
        h_ca = {}
        h_pts = {}
        for res in chain.get_polymer():
            key = f"{res.seqid.num}{res.seqid.icode.strip()}"
            hnum = auth_to_human.get(key)
            if hnum is None:
                continue
            pts = []
            ca_pos = None
            for at in res:
                if at.element.name != "H":
                    p = np.array([at.pos.x, at.pos.y, at.pos.z], dtype=float)
                    pts.append(p)
                    if at.name == "CA":
                        ca_pos = p
            if ca_pos is not None and pts:
                h_ca[hnum] = ca_pos
                h_pts[hnum] = np.vstack(pts)
        if h_ca:
            chain_data[cname] = (h_ca, h_pts)

    if not chain_data:
        return {}

    # Choose central/most complete rung chain as reference monomer inside the fibril stack
    ref_cname = max(chain_data.keys(), key=lambda k: len(chain_data[k][0]))
    ref_ca, ref_pts = chain_data[ref_cname]
    resolved_h = sorted(ref_ca.keys())

    # Compute intra-chain Ca distances & heavy contacts, plus inter-chain (PIRIBS stacking) contacts
    # Use minimum heavy-atom distance across any two residues on the SAME chain OR adjacent rungs
    # (for PIRIBS conversion obligation: intra-rung fold vs inter-rung steric zipper)
    intra_ca_dist = {}
    intra_hv_contact = set()
    any_hv_contact = set()

    for i, r1 in enumerate(resolved_h):
        for r2 in resolved_h[i + 1:]:
            if abs(r1 - r2) <= 2:
                continue
            dca = float(np.linalg.norm(ref_ca[r1] - ref_ca[r2]))
            intra_ca_dist[(r1, r2)] = dca
            if dca <= 14.0:
                if np.min(cdist(ref_pts[r1], ref_pts[r2])) <= 4.5:
                    intra_hv_contact.add((r1, r2))
                    any_hv_contact.add((r1, r2))
            # Check adjacent chains in fibril stack for inter-rung contact
            for ocname, (oca, opts) in chain_data.items():
                if ocname == ref_cname or r2 not in oca:
                    continue
                if np.linalg.norm(ref_ca[r1] - oca[r2]) <= 14.0:
                    if np.min(cdist(ref_pts[r1], opts[r2])) <= 4.5:
                        any_hv_contact.add((r1, r2))
                        break

    return {
        "resolved_h": resolved_h,
        "intra_ca_dist": intra_ca_dist,
        "intra_hv_contact": intra_hv_contact,
        "any_hv_contact": any_hv_contact,
    }


def main():
    manifest = pd.read_csv(PROC / "data_manifest.csv")
    with open(PROC / "pdb_residue_maps.json") as f:
        pdb_maps = json.load(f)

    # Native reference contacts from 1QLZ (ensemble-averaged heavy-atom contact occupancy >= 0.5)
    hv_1qlz = np.load(PROC / "contact_occupancy_1qlz.npy") if (PROC / "contact_occupancy_1qlz.npy").exists() else None
    native_1qlz = extract_all_chain_heavy_contacts("1QLZ", pdb_maps["1QLZ"])
    if hv_1qlz is not None:
        native_contacts = set()
        for i, r1 in enumerate(CORE_SPAN):
            for j in range(i + 1, len(CORE_SPAN)):
                r2 = CORE_SPAN[j]
                if abs(r1 - r2) <= 2:
                    continue
                if hv_1qlz[i, j] >= 0.5:
                    native_contacts.add((r1, r2))
    else:
        native_contacts = {p for p in native_1qlz["intra_hv_contact"] if 125 <= p[0] <= 227 and 125 <= p[1] <= 227}

    # Categorize native contacts by structural interface
    def pair_region(r1: int, r2: int) -> str:
        s1 = set(range(128, 132))
        s2 = set(range(161, 165))
        a1 = set(range(144, 155))
        a2 = set(range(172, 194))
        a3 = set(range(200, 227))
        core = {161, 179, 180, 183, 210, 214}
        l23 = set(range(190, 200))
        if (r1 in s1 and r2 in s2) or (r1 in s2 and r2 in s1):
            return "beta1_beta2"
        if (r1 in a1 and r2 in (core | a2 | a3)) or (r2 in a1 and r1 in (core | a2 | a3)):
            return "alpha1_to_core"
        if (r1 in core and r2 in core):
            return "conserved_core"
        if (r1 in a2 and r2 in a3) or (r1 in a3 and r2 in a2):
            return "alpha2_alpha3_packing"
        if (r1 in l23 or r2 in l23):
            return "alpha2_alpha3_loop_contacts"
        return "other_globular"

    fibrils = manifest[manifest["struct_class"] == "CRYOEM_PRP_FIBRIL"].copy()
    print(f"Analyzing {len(fibrils)} cryo-EM PrP fibril endpoints against {len(native_contacts)} native 1QLZ contacts...", flush=True)

    summary_rows = []
    res_ob_rows = []
    strain_contact_vectors = {}

    for _, row in fibrils.iterrows():
        pid = row["accession"]
        title = str(row["title"])
        sp = str(row["species"])
        try:
            fdata = extract_all_chain_heavy_contacts(pid, pdb_maps[pid])
        except Exception as ex:
            print(f"  Skip {pid}: {ex}", flush=True)
            continue
        if not fdata:
            continue
        res_h = set(fdata["resolved_h"])
        core_res_resolved = sorted(r for r in CORE_SPAN if r in res_h)
        # Only compare native contacts where BOTH partners lie within the fibril's resolved span (or track missing separately)
        comparable_native = {p for p in native_contacts if p[0] in res_h and p[1] in res_h}
        broken = set()
        persisting = set()
        for (r1, r2) in comparable_native:
            if (r1, r2) in fdata["any_hv_contact"]:
                persisting.add((r1, r2))
            else:
                # Check Ca separation too: if Ca > 10 A, unequivocally broken
                dca = fdata["intra_ca_dist"].get((r1, r2), 99.0)
                if dca > 6.5:
                    broken.add((r1, r2))
                else:
                    persisting.add((r1, r2))

        nonnative_new = {
            p for p in fdata["intra_hv_contact"]
            if 125 <= p[0] <= 227 and 125 <= p[1] <= 227 and p not in native_contacts
        }
        # Fraction broken by interface
        reg_stats = {}
        for reg in ["beta1_beta2", "alpha1_to_core", "conserved_core", "alpha2_alpha3_packing", "alpha2_alpha3_loop_contacts"]:
            reg_nat = {p for p in comparable_native if pair_region(*p) == reg}
            reg_brk = {p for p in broken if pair_region(*p) == reg}
            reg_stats[f"frac_broken_{reg}"] = round(len(reg_brk) / len(reg_nat), 3) if reg_nat else np.nan
            reg_stats[f"n_{reg}"] = len(reg_nat)

        # Classify fibril origin
        tl = title.lower()
        if any(k in tl for k in ["263k", "a22l", "arml", "rml", "me7", "chronic wasting", "mrc3", "hamrc3", "sc237", "gerstmann"]):
            origin = "ex_vivo_brain_or_gss"
        else:
            origin = "recombinant_in_vitro"

        summary_rows.append({
            "pdb_id": pid,
            "origin": origin,
            "species": sp,
            "glycosylated_model": "Y" if "glycosylated" in str(row["glycosylation_status"]).lower() else "N",
            "resolved_human_span": f"{min(fdata['resolved_h'])}-{max(fdata['resolved_h'])}",
            "n_core_125_227_resolved": len(core_res_resolved),
            "n_comparable_native_contacts": len(comparable_native),
            "n_broken_native_contacts": len(broken),
            "n_persisting_native_contacts": len(persisting),
            "frac_native_broken": round(len(broken) / max(len(comparable_native), 1), 3),
            "n_nonnative_contacts_125_227": len(nonnative_new),
            **reg_stats,
            "title": title[:80],
        })
        strain_contact_vectors[pid] = {p: (1 if p in persisting else 0) for p in sorted(native_contacts)}

        # Per-residue conversion obligation in core 125-227
        for r in CORE_SPAN:
            r_nat = [p for p in comparable_native if r in p]
            r_brk = [p for p in broken if r in p]
            r_new = [p for p in nonnative_new if r in p]
            res_ob_rows.append({
                "pdb_id": pid, "origin": origin, "human_resnum": r,
                "in_fibril_core": 1 if r in res_h else 0,
                "n_native_contacts": len(r_nat),
                "n_broken_contacts": len(r_brk),
                "frac_broken": round(len(r_brk) / len(r_nat), 3) if r_nat else np.nan,
                "n_nonnative_contacts": len(r_new),
            })

    sum_df = pd.DataFrame(summary_rows).sort_values(["origin", "pdb_id"])
    sum_df.to_csv(PROC / "endpoint_conversion_obligations.csv", index=False)
    pd.DataFrame(res_ob_rows).to_csv(PROC / "endpoint_residue_obligations.csv", index=False)

    # Compute Jaccard similarity of persisting native contacts across full-core strains
    full_core_ids = [r["pdb_id"] for r in summary_rows if r["n_core_125_227_resolved"] >= 70]
    mat = np.zeros((len(full_core_ids), len(full_core_ids)))
    for i, p1 in enumerate(full_core_ids):
        s1 = {k for k, v in strain_contact_vectors[p1].items() if v == 1}
        for j, p2 in enumerate(full_core_ids):
            s2 = {k for k, v in strain_contact_vectors[p2].items() if v == 1}
            mat[i, j] = len(s1 & s2) / max(len(s1 | s2), 1)
    pd.DataFrame(mat, index=full_core_ids, columns=full_core_ids).to_csv(PROC / "endpoint_strain_matrix.csv")

    print("\nConversion Obligation Summary (key endpoints):")
    cols = ["pdb_id", "origin", "resolved_human_span", "n_comparable_native_contacts", "frac_native_broken", "frac_broken_beta1_beta2", "frac_broken_alpha1_to_core", "frac_broken_conserved_core"]
    print(sum_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
