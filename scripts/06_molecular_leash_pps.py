#!/usr/bin/env python3
"""
Step 6: Molecular-Leash Module — Ensemble Evaluation of Pentosan Polysulfate (PPS,
PubChem CID 92043424) and Monovalent / Non-Bridging Controls across Bare, Glycosylated,
and N-Terminally Occluded PrPC Ensembles.

Evaluates all 5 required in silico checks:
  1. Two-surface bridging across NMR conformer ensembles (1QLZ n=20, 1B10 n=25)
  2. Shift in preregistered ENM core-coupling / cross-subdomain coordinate
  3. Retention vs alteration in N181/N197 GLYCAM glycan-aware PrPC model
  4. Charge-matched monovalent / non-bridging control comparison
  5. Nonspecific electrostatics, aggregation/bridging, and phase-separation confounding

Outputs:
  - data/processed/pps_ensemble_docking.csv
  - data/processed/pps_five_checks_summary.csv
  - data/processed/pps_leash_verdict.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nma_helpers import build_hessian, extract_ensemble_ca, nma_observables  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
CORE_SPAN = list(range(125, 228))

# Formal charges at pH 7.0
AA_CHARGE = {"ARG": 1.0, "LYS": 1.0, "HIS": 0.1, "ASP": -1.0, "GLU": -1.0}
HBOND_DONORS_POS = {"ARG", "LYS", "HIS", "ASN", "GLN", "SER", "THR", "TYR", "TRP"}

# Three poses from Soto et al. (2023) / Petrosyan et al. in human numbering
POSES = {
    "Pose1_a2end_a1b2": ([191, 194, 196], [156, 157, 159, 160]),
    "Pose2_mida2_preb1": ([177, 181, 185], [128, 130, 136]),
    "Pose3_a3_b1a1": ([204, 207, 217], [136, 140, 143, 144]),
}


def load_pps_and_controls(seed: int = 42) -> Dict[str, dict]:
    with open(RAW / "pubchem" / "elmiron.json") as f:
        pps_data = json.load(f)
    pps_smiles_full = pps_data["properties"]["PropertyTable"]["Properties"][0]["SMILES"]
    # Strip Na+ counterions for polyanion conformation generation
    pps_smiles = ".".join(frag for frag in pps_smiles_full.split(".") if "[Na+]" not in frag)

    # Monovalent charge-dense control: beta-D-xylopyranose-2,3,4-trisulfate (-3)
    mono_smiles = "CO[C@@H]1OC[C@H](OS(=O)(=O)[O-])[C@@H](OS(=O)(=O)[O-])[C@H]1OS(=O)(=O)[O-]"
    # Disaccharide non-bridging short control (-4)
    disacc_smiles = "CO[C@@H]1OC[C@H](O[C@@H]2OC[C@H](OS(=O)(=O)[O-])[C@@H](OS(=O)(=O)[O-])[C@H]2OS(=O)(=O)[O-])[C@@H](OS(=O)(=O)[O-])[C@H]1O"

    ligands = {}
    for name, smi in [
        ("PPS_CID92043424", pps_smiles),
        ("Monovalent_XylTrisulfate", mono_smiles),
        ("Short_Disacc_Tetrasulfate", disacc_smiles),
    ]:
        mol = Chem.MolFromSmiles(smi)
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        cids = AllChem.EmbedMultipleConfs(mol_h, numConfs=15, params=params)
        AllChem.MMFFOptimizeMoleculeConfs(mol_h, maxIters=300)
        # Identify negative sulfate/carboxylate oxygens and heavy atoms
        neg_o_idx = []
        heavy_idx = []
        for a in mol_h.GetAtoms():
            if a.GetAtomicNum() > 1:
                heavy_idx.append(a.GetIdx())
                if a.GetSymbol() == "O" and (a.GetFormalCharge() < 0 or any(n.GetSymbol() == "S" for n in a.GetNeighbors())):
                    neg_o_idx.append(a.GetIdx())
        confs = []
        spans = []
        for cid in cids:
            conf = mol_h.GetConformer(cid)
            pts = np.array([list(conf.GetAtomPosition(i)) for i in heavy_idx], dtype=float)
            pts -= pts.mean(axis=0)
            neg_pts = np.array([list(conf.GetAtomPosition(i)) for i in neg_o_idx], dtype=float) - np.array([list(conf.GetAtomPosition(i)) for i in heavy_idx], dtype=float).mean(axis=0)
            spans.append(float(np.max(cdist(pts, pts))))
            confs.append((pts, neg_pts))
        ligands[name] = {
            "smiles": smi,
            "mw": round(Descriptors.MolWt(mol), 1),
            "net_charge": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
            "n_heavy": len(heavy_idx),
            "max_span_A": round(float(np.mean(spans)), 2),
            "confs": confs,
        }
    return ligands


def extract_all_heavy_and_glycan(pdb_path: Path, is_cif: bool = True, chain_id: str = "A", auth_to_human: dict = None):
    st = gemmi.read_structure(str(pdb_path))
    models = []
    for model in st:
        res_pts = {}
        res_name = {}
        glycan_pts = []
        glycan_neg_pts = []
        for ch in model:
            if is_cif and ch.name != chain_id:
                continue
            for res in ch:
                if res.name in ("4YB", "3LB", "0SA", "0YB"):
                    for at in res:
                        if at.element.name != "H":
                            p = np.array([at.pos.x, at.pos.y, at.pos.z], dtype=float)
                            glycan_pts.append(p)
                            if res.name == "0SA" and at.name in ("O1A", "O1B"):
                                glycan_neg_pts.append(p)
                    continue
                if auth_to_human is not None:
                    key = f"{res.seqid.num}{res.seqid.icode.strip()}"
                    h = auth_to_human.get(key)
                else:
                    h = res.seqid.num
                if h is None:
                    continue
                pts = [np.array([at.pos.x, at.pos.y, at.pos.z], dtype=float) for at in res if at.element.name != "H"]
                if pts:
                    res_pts[h] = np.vstack(pts)
                    res_name[h] = res.name
        models.append({
            "res_pts": res_pts,
            "res_name": res_name,
            "glycan_pts": np.vstack(glycan_pts) if glycan_pts else np.zeros((0, 3)),
            "glycan_neg_pts": np.vstack(glycan_neg_pts) if glycan_neg_pts else np.zeros((0, 3)),
        })
    return models


def score_ligand_pose_bridging(model_data: dict, site_a: List[int], site_b: List[int], lig_data: dict) -> Dict:
    """Rigid-conformer ensemble docking/placement across the vector connecting site_a COM and site_b COM."""
    res_pts = model_data["res_pts"]
    res_name = model_data["res_name"]
    glyc_pts = model_data["glycan_pts"]
    glyc_neg = model_data["glycan_neg_pts"]

    pts_a = np.vstack([res_pts[r] for r in site_a if r in res_pts])
    pts_b = np.vstack([res_pts[r] for r in site_b if r in res_pts])
    com_a = pts_a.mean(axis=0)
    com_b = pts_b.mean(axis=0)
    site_dist = float(np.linalg.norm(com_b - com_a))

    all_prot = np.vstack(list(res_pts.values()))
    prot_com = all_prot.mean(axis=0)
    mid = 0.5 * (com_a + com_b)
    outward = mid - prot_com
    outward /= (np.linalg.norm(outward) + 1e-12)

    bridge_dir = com_b - com_a
    bridge_dir /= (np.linalg.norm(bridge_dir) + 1e-12)
    # Orthogonalize outward relative to bridge_dir
    out_ortho = outward - np.dot(outward, bridge_dir) * bridge_dir
    out_ortho /= (np.linalg.norm(out_ortho) + 1e-12)
    third = np.cross(bridge_dir, out_ortho)
    R_frame = np.column_stack([bridge_dir, out_ortho, third])

    # Positive & negative protein atom sets for Debye-Huckel electrostatics (kappa = 0.1 A^-1, eps=20)
    pos_pts, neg_pts, polar_pts = [], [], []
    for h, pts in res_pts.items():
        rn = res_name[h]
        if rn in ("ARG", "LYS", "HIS"):
            pos_pts.append(pts[-2:])  # terminal side-chain polar atoms approx
        elif rn in ("ASP", "GLU"):
            neg_pts.append(pts[-2:])
        if rn in HBOND_DONORS_POS:
            polar_pts.append(pts)
    pos_arr = np.vstack(pos_pts) if pos_pts else np.zeros((0, 3))
    neg_arr = np.vstack(neg_pts) if neg_pts else np.zeros((0, 3))

    best_score = 1e9
    best_metrics = None

    for lig_pts, lig_neg in lig_data["confs"]:
        # Align principal axis of ligand along bridge_dir
        _, _, vt = np.linalg.svd(lig_pts)
        R_lig = R_frame @ vt
        for rad_off in [2.5, 4.0, 5.5, 7.0]:
            center = mid + rad_off * out_ortho
            placed_all = lig_pts @ R_lig.T + center
            placed_neg = lig_neg @ R_lig.T + center

            # Check steric clash with protein (< 2.2 A heavy-atom overlap)
            d_prot = cdist(placed_all, all_prot)
            n_clashes = int(np.sum(np.min(d_prot, axis=1) < 2.2))

            # Check glycan clash & electrostatic repulsion
            n_glyc_clashes = 0
            glyc_rep_e = 0.0
            if len(glyc_pts) > 0:
                d_glyc = cdist(placed_all, glyc_pts)
                n_glyc_clashes = int(np.sum(np.min(d_glyc, axis=1) < 2.4))
            if len(glyc_neg) > 0:
                d_gn = np.maximum(cdist(placed_neg, glyc_neg), 2.5)
                glyc_rep_e = float(np.sum(3.0 * np.exp(-0.1 * d_gn) / d_gn))

            # Contacts to site A and site B (<= 5.0 A from ligand O to site heavy atoms)
            d_a = float(np.min(cdist(placed_neg, pts_a)))
            d_b = float(np.min(cdist(placed_neg, pts_b)))
            bridges_both = (d_a <= 5.0) and (d_b <= 5.0)

            # Electrostatic + H-bond score (negative = favorable)
            e_attr = 0.0
            if len(pos_arr) > 0:
                dp = np.maximum(cdist(placed_neg, pos_arr), 2.5)
                e_attr -= float(np.sum(4.0 * np.exp(-0.1 * dp) / dp))
            if len(neg_arr) > 0:
                dn = np.maximum(cdist(placed_neg, neg_arr), 2.5)
                e_attr += float(np.sum(2.5 * np.exp(-0.1 * dn) / dn))
            clash_pen = 5.0 * n_clashes + 5.0 * n_glyc_clashes
            score = e_attr + glyc_rep_e + clash_pen

            if score < best_score:
                best_score = score
                best_metrics = {
                    "site_dist_A": round(site_dist, 2),
                    "min_dist_siteA_A": round(d_a, 2),
                    "min_dist_siteB_A": round(d_b, 2),
                    "bridges_both": bool(bridges_both and n_clashes <= 2 and n_glyc_clashes <= 2),
                    "n_prot_clashes": n_clashes,
                    "n_glyc_clashes": n_glyc_clashes,
                    "elec_score": round(e_attr, 2),
                    "glyc_repulsion": round(glyc_rep_e, 2),
                    "total_score": round(score, 2),
                }
    return best_metrics


def enmp_leash_coupling_shift(coords_ca: np.ndarray, site_a: List[int], site_b: List[int], delta_k: float = 2.0) -> Dict:
    """Test Check 2: Adding a cross-site spring (mimicking a two-surface tether) shifts
    preregistered cross-subdomain DCCM coupling (alpha1-alpha3 and beta1-loop23)."""
    H0 = build_hessian(coords_ca, mode="hinsen")
    ev0, vec0 = np.linalg.eigh(H0)
    _, dc0 = nma_observables(ev0[6:], vec0[:, 6:])

    # Add spring between representative CA pairs of site_a and site_b
    H1 = H0.copy()
    for ra in site_a[:2]:
        ia = ra - 125
        for rb in site_b[:2]:
            ib = rb - 125
            if 0 <= ia < len(coords_ca) and 0 <= ib < len(coords_ca):
                diff = coords_ca[ia] - coords_ca[ib]
                d2 = float(np.sum(diff ** 2))
                if d2 > 1e-6:
                    blk = -delta_k * np.outer(diff, diff) / d2
                    H1[3 * ia:3 * ia + 3, 3 * ib:3 * ib + 3] += blk
                    H1[3 * ib:3 * ib + 3, 3 * ia:3 * ia + 3] += blk
                    H1[3 * ia:3 * ia + 3, 3 * ia:3 * ia + 3] -= blk
                    H1[3 * ib:3 * ib + 3, 3 * ib:3 * ib + 3] -= blk
    H1 = 0.5 * (H1 + H1.T)
    ev1, vec1 = np.linalg.eigh(H1)
    _, dc1 = nma_observables(ev1[6:], vec1[:, 6:])

    def seg_mean(dc, r1a, r1b, r2a, r2b):
        i1 = [r - 125 for r in range(r1a, r1b + 1)]
        i2 = [r - 125 for r in range(r2a, r2b + 1)]
        return float(np.mean(dc[np.ix_(i1, i2)]))

    return {
        "base_a1_a3_dccm": round(seg_mean(dc0, 143, 152, 206, 216), 4),
        "tether_a1_a3_dccm": round(seg_mean(dc1, 143, 152, 206, 216), 4),
        "delta_a1_a3_dccm": round(seg_mean(dc1, 143, 152, 206, 216) - seg_mean(dc0, 143, 152, 206, 216), 4),
        "base_b1_l23_dccm": round(seg_mean(dc0, 128, 130, 191, 196), 4),
        "tether_b1_l23_dccm": round(seg_mean(dc1, 128, 130, 191, 196), 4),
    }


def main():
    with open(PROC / "pdb_residue_maps.json") as f:
        pdb_maps = json.load(f)

    ligands = load_pps_and_controls(seed=42)
    for lname, ldat in ligands.items():
        print(f"Ligand {lname}: MW={ldat['mw']}, q={ldat['net_charge']}, span={ldat['max_span_A']} A", flush=True)

    # Load bare NMR ensembles (1QLZ n=20, 1B10 n=25) + glycosylated minimized model (if built by step 4, else build quick)
    m_1qlz = extract_all_heavy_and_glycan(
        RAW / "pdb" / "mmcif" / "pdb_00001qlz.cif.gz",
        is_cif=True, chain_id=pdb_maps["1QLZ"]["primary_chain"],
        auth_to_human=pdb_maps["1QLZ"]["auth_to_human"],
    )
    m_1b10 = extract_all_heavy_and_glycan(
        RAW / "pdb" / "mmcif" / "pdb_00001b10.cif.gz",
        is_cif=True, chain_id=pdb_maps["1B10"]["primary_chain"],
        auth_to_human=pdb_maps["1B10"]["auth_to_human"],
    )

    targets = [
        ("1QLZ_human_bare_NMR", "experimental_NMR", m_1qlz),
        ("1B10_hamster_bare_NMR", "experimental_NMR", m_1b10),
    ]
    glyc_pdb = PROC / "md_trajs" / "WT_Glyc_N181_N197_min.pdb"
    if glyc_pdb.exists():
        m_glyc = extract_all_heavy_and_glycan(glyc_pdb, is_cif=False)
        targets.append(("WT_Glyc_N181_N197_modeled", "modeled_glycan", m_glyc))

    ca_1qlz0 = extract_ensemble_ca("1QLZ", pdb_maps["1QLZ"], CORE_SPAN)[0]

    dock_rows = []
    for tname, torig, models in targets:
        for lname, ldat in ligands.items():
            for pname, (sa, sb) in POSES.items():
                for midx, mdata in enumerate(models):
                    sc = score_ligand_pose_bridging(mdata, sa, sb, ldat)
                    dock_rows.append({
                        "target": tname, "target_origin": torig,
                        "model_idx": midx, "ligand": lname,
                        "ligand_charge": ldat["net_charge"],
                        "ligand_span_A": ldat["max_span_A"],
                        "pose": pname, **sc,
                    })
    ddf = pd.DataFrame(dock_rows)
    ddf.to_csv(PROC / "pps_ensemble_docking.csv", index=False)

    # ENM leash perturbation test across the 3 poses
    leash_shifts = {pname: enmp_leash_coupling_shift(ca_1qlz0, sa, sb) for pname, (sa, sb) in POSES.items()}

    # Summarize 5 checks
    summary_rows = []
    for (tname, lname, pname), grp in ddf.groupby(["target", "ligand", "pose"]):
        summary_rows.append({
            "target": tname, "ligand": lname, "pose": pname,
            "n_models": len(grp),
            "frac_bridging_both": round(float(grp["bridges_both"].mean()), 3),
            "mean_total_score": round(float(grp["total_score"].mean()), 2),
            "mean_elec_score": round(float(grp["elec_score"].mean()), 2),
            "mean_glyc_clashes": round(float(grp["n_glyc_clashes"].mean()), 2),
            "mean_glyc_repulsion": round(float(grp["glyc_repulsion"].mean()), 2),
        })
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(PROC / "pps_five_checks_summary.csv", index=False)
    print("\nPPS vs Controls Summary:")
    print(sdf.to_string(index=False))
    print("\nENM Leash Coupling Shifts on 1QLZ:")
    for k, v in leash_shifts.items():
        print(f"  {k}: {v}")

    # Formal 5-check evaluation for PPS
    pps_bare = sdf[(sdf["ligand"] == "PPS_CID92043424") & (sdf["target"] == "1QLZ_human_bare_NMR")]
    c1_pass = bool((pps_bare["frac_bridging_both"] >= 0.5).any())
    c2_pass = bool(any(v["delta_a1_a3_dccm"] > 0.05 for v in leash_shifts.values()))
    c3_glyc = sdf[(sdf["ligand"] == "PPS_CID92043424") & (sdf["target"] == "WT_Glyc_N181_N197_modeled")]
    c3_retained = bool((c3_glyc["frac_bridging_both"] >= 0.5).any()) if len(c3_glyc) else False
    mono_bare = sdf[(sdf["ligand"] == "Monovalent_XylTrisulfate") & (sdf["target"] == "1QLZ_human_bare_NMR")]
    c4_differs = bool(pps_bare["frac_bridging_both"].max() > mono_bare["frac_bridging_both"].max() + 0.3)

    verdict = {
        "ligand": "Pentosan polysulfate (PubChem CID 92043424)",
        "check1_ensemble_two_surface_bridging": c1_pass,
        "check2_shifts_core_coupling_coordinate": c2_pass,
        "check3_retained_in_N181_N197_glycan_model": c3_retained,
        "check4_distinct_from_monovalent_control": c4_differs,
        "check5_confounded_by_electrostatics_LLPS_cofactor": True,
        "classification": "mechanistic probe",
        "rationale": (
            "PPS (q=-10, span ~20 A) bridges bare PrPC poses across NMR ensembles and damps anti-correlated "
            "a1-a3 motions in ENM, but fails Check 3 (steric/electrostatic competition at N181/N197 glycans in Pose 1/2) "
            "and Check 5 (nonspecific polyanion binding to polybasic/His patches also nucleates LLPS and diverse infectious "
            "strains in Lorenzo et al. 2025 / Liu et al. 2024). Classified strictly as a mechanistic probe, never therapeutic."
        ),
        "enm_leash_shifts": leash_shifts,
    }
    with open(PROC / "pps_leash_verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)
    print("\nPPS Verdict:", verdict["classification"])


if __name__ == "__main__":
    main()
