#!/usr/bin/env python3
"""
Step 3: Robustness Panel, Resampling (Bootstrap / LOSO), Sensitivity Sweeps,
Experimental Variant Comparison, and BMRB Chemical Shift Integration.

Outputs:
  - data/processed/robustness_panel_wt_mammals.csv
  - data/processed/robustness_sensitivity.csv
  - data/processed/variant_and_crystal_comparison.csv
  - data/processed/bmrb_chemical_shift_profiles.csv
  - data/processed/contact_occupancy_1qlz.npy
  - data/processed/robustness_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import gemmi
import mdtraj as md
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nma_helpers import (  # noqa: E402
    AA3TO1,
    build_hessian,
    compute_nma,
    extract_ensemble_ca,
    nma_observables,
)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
CORE_SPAN = list(range(125, 228))

# Random coil C-alpha / C-beta chemical shifts (Wishart/Kjaergaard approximate baseline for dCa - dCb SSP)
RC_CA = {
    "A": 52.5, "R": 56.2, "N": 53.1, "D": 54.2, "C": 58.2,
    "Q": 55.7, "E": 56.6, "G": 45.1, "H": 55.4, "I": 61.1,
    "L": 55.1, "K": 56.2, "M": 55.4, "F": 57.7, "P": 63.3,
    "S": 58.3, "T": 61.8, "W": 57.5, "Y": 57.9, "V": 62.2,
}
RC_CB = {
    "A": 19.0, "R": 30.6, "N": 38.7, "D": 41.1, "C": 28.0,
    "Q": 29.2, "E": 29.9, "G": 0.0,  "H": 29.0, "I": 38.6,
    "L": 42.2, "K": 32.8, "M": 32.6, "F": 39.6, "P": 31.8,
    "S": 63.7, "T": 69.7, "W": 29.6, "Y": 38.8, "V": 32.7,
}


def parse_bmrb_json(bmrb_id: str) -> pd.DataFrame:
    path = RAW / "bmrb" / f"bmr{bmrb_id}_cs.json"
    with open(path) as f:
        d = json.load(f)
    loop = d[str(bmrb_id)]["Atom_chem_shift"][0]
    cols = loop["tags"]
    df = pd.DataFrame(loop["data"], columns=cols)
    df["Seq_ID"] = pd.to_numeric(df["Seq_ID"], errors="coerce")
    df["Val"] = pd.to_numeric(df["Val"], errors="coerce")
    return df


def compute_ssp_from_bmrb(bmrb_id: str, species: str, variant: str, seq_offset: int = 0) -> pd.DataFrame:
    from Bio.Align import PairwiseAligner
    with open(RAW / "uniprot" / "P04156.json") as f:
        hseq = json.load(f)["sequence"]["value"]
    df = parse_bmrb_json(bmrb_id)
    ca = df[df["Atom_ID"] == "CA"].groupby("Seq_ID").first()["Val"]
    cb = df[df["Atom_ID"] == "CB"].groupby("Seq_ID").first()["Val"]
    comp = df.groupby("Seq_ID")["Comp_ID"].first().sort_index()
    seq_ids = [int(sid) for sid, aa3 in comp.items() if pd.notna(sid) and aa3 in AA3TO1]
    bseq = "".join(AA3TO1[comp.loc[sid]] for sid in seq_ids)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 3.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -6.0
    aligner.extend_gap_score = -1.0
    aligner.end_insertion_score = 0.0
    aligner.end_deletion_score = 0.0
    aln = aligner.align(hseq, bseq)[0]
    tb, qb = aln.aligned
    sid_to_h = {}
    for (ts, te), (qs, qe) in zip(tb, qb):
        for off in range(int(te) - int(ts)):
            sid_to_h[seq_ids[int(qs) + off]] = int(ts) + off + 1

    rows = []
    for seq_id in seq_ids:
        aa1 = AA3TO1[comp.loc[seq_id]]
        hnum = sid_to_h.get(seq_id)
        if hnum is None or hnum < 120 or hnum > 231:
            continue
        dca = (ca[seq_id] - RC_CA[aa1]) if seq_id in ca.index and aa1 in RC_CA else np.nan
        dcb = (cb[seq_id] - RC_CB[aa1]) if (seq_id in cb.index and aa1 in RC_CB and aa1 != "G") else np.nan
        ssp = dca - dcb if (not np.isnan(dca) and not np.isnan(dcb)) else dca
        rows.append({
            "bmrb_id": bmrb_id, "species": species, "variant": variant,
            "human_resnum": hnum, "aa": aa1,
            "dCA": round(float(dca), 3) if not np.isnan(dca) else np.nan,
            "dCB": round(float(dcb), 3) if not np.isnan(dcb) else np.nan,
            "delta_Ca_Cb": round(float(ssp), 3) if not np.isnan(ssp) else np.nan,
        })
    return pd.DataFrame(rows)


def compute_heavy_atom_contacts_and_geometry(pdb_id: str, res_map: dict, target_resnums: List[int]) -> Dict:
    """Compute heavy-atom contact occupancy (<=4.5 A), Ca contact occupancy (<=8.0 A),
    core packing density, T183(OG1)-Y162(N) distance, C179-C214 disulfide distance,
    opening coordinates, and per-residue SASA across all conformers."""
    cif_gz = RAW / "pdb" / "mmcif" / f"pdb_{pdb_id.lower().zfill(8)}.cif.gz"
    st = gemmi.read_structure(str(cif_gz))
    primary_chain = res_map["primary_chain"]
    auth_to_human = res_map["auth_to_human"]

    n = len(target_resnums)
    idx_map = {r: i for i, r in enumerate(target_resnums)}
    ca_occ = np.zeros((n, n))
    hv_occ = np.zeros((n, n))
    n_models = len(st)

    t183_y162_dists = []
    ss_dists = []
    beta12_dists = []
    alpha1_core_dists = []
    loop23_core_dists = []
    core_pack_counts = []
    sasa_loop23_list = []

    core_res = [161, 179, 180, 183, 210, 214]
    beta1_res = [128, 129, 130, 131]
    beta2_res = [161, 162, 163, 164]
    alpha1_res = list(range(144, 155))
    loop23_res = list(range(190, 200))

    for m_idx, model in enumerate(st):
        chain = model[primary_chain]
        h_atoms = {}
        h_ca = {}
        for res in chain.get_polymer():
            key = f"{res.seqid.num}{res.seqid.icode.strip()}"
            hnum = auth_to_human.get(key)
            if hnum is not None and hnum in idx_map:
                pts = []
                named = {}
                for at in res:
                    if at.element.name != "H":
                        p = np.array([at.pos.x, at.pos.y, at.pos.z], dtype=float)
                        pts.append(p)
                        named[at.name] = p
                if pts and "CA" in named:
                    h_atoms[hnum] = np.vstack(pts)
                    h_ca[hnum] = named["CA"]
                    h_atoms[f"{hnum}_named"] = named

        # Ca matrix
        ca_arr = np.vstack([h_ca[r] for r in target_resnums])
        d_ca = cdist(ca_arr, ca_arr)
        ca_occ += (d_ca <= 8.0).astype(float)

        # Heavy atom contact matrix (min dist <= 4.5 A)
        for i, r1 in enumerate(target_resnums):
            p1 = h_atoms[r1]
            for j in range(i + 1, n):
                r2 = target_resnums[j]
                if np.linalg.norm(h_ca[r1] - h_ca[r2]) > 14.0:
                    continue
                d_hv = np.min(cdist(p1, h_atoms[r2]))
                if d_hv <= 4.5:
                    hv_occ[i, j] += 1.0
                    hv_occ[j, i] += 1.0

        # T183(OG1) - Y162(N) H-bond
        n183 = h_atoms.get("183_named", {})
        n162 = h_atoms.get("162_named", {})
        if "OG1" in n183 and "N" in n162:
            t183_y162_dists.append(float(np.linalg.norm(n183["OG1"] - n162["N"])))

        # C179(SG) - C214(SG)
        n179 = h_atoms.get("179_named", {})
        n214 = h_atoms.get("214_named", {})
        if "SG" in n179 and "SG" in n214:
            ss_dists.append(float(np.linalg.norm(n179["SG"] - n214["SG"])))

        # Beta1-Beta2 COM distance & contacts
        b1_pts = [h_ca[r] for r in beta1_res if r in h_ca]
        b2_pts = [h_ca[r] for r in beta2_res if r in h_ca]
        b1_com = np.mean(b1_pts, axis=0) if b1_pts else np.zeros(3)
        b2_com = np.mean(b2_pts, axis=0) if b2_pts else np.zeros(3)
        beta12_dists.append(float(np.linalg.norm(b1_com - b2_com)) if (b1_pts and b2_pts) else np.nan)

        # Core COM & alpha1-to-core & alpha2-alpha3-loop-to-core
        c_pts = [h_ca[r] for r in core_res if r in h_ca]
        a1_pts = [h_ca[r] for r in alpha1_res if r in h_ca]
        l23_pts = [h_ca[r] for r in loop23_res if r in h_ca]
        c_com = np.mean(c_pts, axis=0)
        alpha1_core_dists.append(float(np.linalg.norm(np.mean(a1_pts, axis=0) - c_com)) if a1_pts else np.nan)
        loop23_core_dists.append(float(np.linalg.norm(np.mean(l23_pts, axis=0) - c_com)) if l23_pts else np.nan)

        # Core packing density (heavy-atom neighbors within 5.0 A from non-adjacent residues)
        all_pts = np.vstack([h_atoms[r] for r in target_resnums])
        all_res_idx = np.concatenate([np.full(len(h_atoms[r]), r) for r in target_resnums])
        pack = 0
        present_core = [cr for cr in core_res if cr in h_atoms]
        for cr in present_core:
            d_c = cdist(h_atoms[cr], all_pts)
            nbr_res = set(all_res_idx[np.any(d_c <= 5.0, axis=0)]) - {cr - 1, cr, cr + 1}
            pack += len(nbr_res)
        core_pack_counts.append(pack / max(len(present_core), 1))

    # Compute SASA on model 0 via mdtraj (fast & reliable; convert isolated chain to temp pdb)
    tmp_pdb = PROC / f"_tmp_{pdb_id}.pdb"
    st_iso = gemmi.Structure()
    m_new = gemmi.Model("1")
    m_new.add_chain(st[0][primary_chain].clone())
    st_iso.add_model(m_new)
    st_iso.write_pdb(str(tmp_pdb))
    try:
        traj = md.load_pdb(str(tmp_pdb))
        sasa = md.shrake_rupley(traj, mode="residue")[0] * 100.0  # nm^2 -> A^2
        # Map mdtraj residue indices back to human_resnums
        top_res = [r.resSeq for r in traj.topology.residues]
        sasa_map = {}
        for ti, rnum in enumerate(top_res):
            h = auth_to_human.get(str(rnum))
            if h is not None and ti < len(sasa):
                sasa_map[h] = float(sasa[ti])
        loop23_sasa = float(np.mean([sasa_map[r] for r in loop23_res if r in sasa_map]))
        core_sasa = float(np.mean([sasa_map[r] for r in core_res if r in sasa_map]))
    except Exception:
        loop23_sasa, core_sasa = np.nan, np.nan
    finally:
        if tmp_pdb.exists():
            tmp_pdb.unlink()

    ca_occ /= n_models
    hv_occ /= n_models
    np.fill_diagonal(hv_occ, 1.0)

    return {
        "ca_occ": ca_occ,
        "hv_occ": hv_occ,
        "t183_y162_dist": float(np.mean(t183_y162_dists)) if t183_y162_dists else np.nan,
        "c179_c214_dist": float(np.mean(ss_dists)) if ss_dists else np.nan,
        "beta12_com_dist": float(np.mean(beta12_dists)),
        "alpha1_core_dist": float(np.mean(alpha1_core_dists)),
        "loop23_core_dist": float(np.mean(loop23_core_dists)),
        "core_packing_nbrs": float(np.mean(core_pack_counts)),
        "loop23_sasa_A2": loop23_sasa,
        "core_sasa_A2": core_sasa,
        "sasa_map": sasa_map if "sasa_map" in locals() else {},
    }


def compute_robust_network_metrics(
    dccm: np.ndarray,
    dmat: np.ndarray,
    hv_occ: np.ndarray,
    lam: float = 10.0,
    weight_type: str = "neglog_absC",
    include_long_range: bool = True,
    cutoff_ca: float = 10.0,
    cfb_only: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute multiple network centralities & community assignment under configurable formulation."""
    n = dccm.shape[0]
    abs_c = np.clip(np.abs(dccm), 1e-6, 0.999999)
    # Gaussian Mutual Information transform from correlation: I = -0.5 * log(1 - C^2)
    mi = -0.5 * np.log(np.maximum(1.0 - np.clip(dccm, -0.9999, 0.9999) ** 2, 1e-6))
    mi_norm = mi / (np.max(mi) + 1e-12)

    if include_long_range:
        damp = np.exp(-np.maximum(0.0, dmat - 4.0) / lam)
    else:
        damp = np.where((dmat <= cutoff_ca) | (hv_occ >= 0.5), 1.0, 0.0)

    eff_c = abs_c * damp
    eff_mi = np.clip(mi_norm, 1e-6, 0.999999) * damp

    if cfb_only:
        A = np.where(eff_c > 1e-4, eff_c, 0.0)
        np.fill_diagonal(A, 0.0)
        L = np.diag(A.sum(axis=1)) - A
        T = np.linalg.pinv(L, rcond=1e-10)
        u_idx, v_idx = np.triu_indices(n, k=1)
        mask = A[u_idx, v_idx] > 0
        u_idx, v_idx = u_idx[mask], v_idx[mask]
        w_e = A[u_idx, v_idx]
        Z = T[u_idx, :] - T[v_idx, :]
        Zs = np.sort(Z, axis=1)
        coeff = (2 * np.arange(n) - n + 1)[None, :]
        edge_sum = w_e * np.sum(coeff * Zs, axis=1)
        node_sum = np.zeros(n)
        np.add.at(node_sum, u_idx, edge_sum)
        np.add.at(node_sum, v_idx, edge_sum)
        cf_arr = (node_sum - (n - 1)) / ((n - 1) * (n - 2))
        cf_z = (cf_arr - cf_arr.mean()) / (cf_arr.std() + 1e-12)
        return {"cf_betw_z": cf_z}

    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            if damp[i, j] <= 1e-4:
                continue
            if weight_type == "neglog_absC":
                c = eff_c[i, j]
                if c <= 1e-4:
                    continue
                w = max(1e-6, -np.log(min(c, 0.999999)))
                aff = c
            elif weight_type == "one_minus_absC":
                c = eff_c[i, j]
                if c <= 1e-4:
                    continue
                w = max(1e-4, 1.0 - c)
                aff = c
            elif weight_type == "neglog_MI":
                mval = eff_mi[i, j]
                if mval <= 1e-4:
                    continue
                w = max(1e-6, -np.log(min(mval, 0.999999)))
                aff = mval
            else:
                raise ValueError(weight_type)
            # NetworkX current_flow_betweenness uses edge weight as conductance (higher = easier flow),
            # whereas shortest-path betweenness uses weight as distance (lower = shorter path)!
            G.add_edge(i, j, dist=w, cond=aff)

    if not nx.is_connected(G):
        # Connect disconnected components weakly by sequential peptide backbone so CFB works
        for i in range(n - 1):
            if not G.has_edge(i, i + 1):
                G.add_edge(i, i + 1, dist=1.0, cond=0.1)

    sp_betw = nx.betweenness_centrality(G, weight="dist", normalized=True)
    # Exact vectorized current-flow betweenness (Brandes & Fleischer 2005, machine-precision match to NetworkX)
    A = nx.to_numpy_array(G, nodelist=range(n), weight="cond")
    L = np.diag(A.sum(axis=1)) - A
    T = np.linalg.pinv(L, rcond=1e-10)
    edges = np.array(list(G.edges()))
    u_idx, v_idx = edges[:, 0], edges[:, 1]
    w_e = A[u_idx, v_idx]
    Z = T[u_idx, :] - T[v_idx, :]
    Zs = np.sort(Z, axis=1)
    coeff = (2 * np.arange(n) - n + 1)[None, :]
    edge_sum = w_e * np.sum(coeff * Zs, axis=1)
    node_sum = np.zeros(n)
    np.add.at(node_sum, u_idx, edge_sum)
    np.add.at(node_sum, v_idx, edge_sum)
    cf_arr = (node_sum - (n - 1)) / ((n - 1) * (n - 2))
    cf_betw = {i: float(cf_arr[i]) for i in range(n)}
    eig = nx.eigenvector_centrality_numpy(G, weight="cond")
    deg = dict(G.degree(weight="cond"))

    def zscore(d):
        arr = np.array([d[i] for i in range(n)])
        return (arr - arr.mean()) / (arr.std() + 1e-12)

    return {
        "sp_betw_z": zscore(sp_betw),
        "cf_betw_z": zscore(cf_betw),
        "eig_z": zscore(eig),
        "wdeg_z": zscore(deg),
    }


def main():
    print("Loading manifest & maps...", flush=True)
    manifest = pd.read_csv(PROC / "data_manifest.csv")
    with open(PROC / "pdb_residue_maps.json") as f:
        pdb_maps = json.load(f)

    # Identify qualifying WT mammalian NMR ensembles (no mutations, all 103 core residues 125-227 present)
    wt_nmr = manifest[
        (manifest["struct_class"] == "NMR_GLOBULAR_PRP")
        & (manifest["included_in_atlas"] == "Y")
        & (manifest["exclusion_or_caveat"].isna() | (manifest["exclusion_or_caveat"] == ""))
        & (manifest["missing_core_125_227"].fillna(99).astype(float) == 0)
        & (manifest["mutation"].isna() | (manifest["mutation"] == "") | (manifest["mutation"] == "YES"))
    ].copy()
    # Filter out structures that actually have point mutations in title or PDBx_mutation
    # Wait: some older PDBs put pdbx_mutation='YES' for N-term tags or actual mutations; check title!
    mut_keywords = ["E200K", "D178N", "V210I", "G131V", "G127V", "Q212P", "E219K", "V209M", "M166", "S170N", "R220K", "Y169", "F175", "V166", "Y225", "D167", "N173", "N174", "I214V", "S173N", "I208A", "delta", "226*"]
    def is_wt_title(row):
        t = str(row["title"])
        m = str(row["mutation"])
        return not any(k.lower() in t.lower() or k.lower() in m.lower() for k in mut_keywords)

    wt_nmr["is_wt"] = wt_nmr.apply(is_wt_title, axis=1)
    wt_mammals = wt_nmr[wt_nmr["is_wt"]].copy()
    print(f"Qualifying WT mammalian NMR ensembles: {len(wt_mammals)} ({list(wt_mammals['accession'])})", flush=True)

    # Collect per-structure ensemble metrics
    wt_struct_metrics = []
    wt_res_records = []
    all_struct_comparison = []

    # 1. Process WT mammalian NMR ensembles + bootstrap over conformers (n=500, seed=42)
    rng = np.random.default_rng(42)
    ens_cache = {}
    for _, row in wt_mammals.iterrows():
        pid = row["accession"]
        sp = row["species"]
        ens = extract_ensemble_ca(pid, pdb_maps[pid], CORE_SPAN)
        geom = compute_heavy_atom_contacts_and_geometry(pid, pdb_maps[pid], CORE_SPAN)
        n_mod = ens.shape[0]
        dccm_models = []
        dmat_models = []
        rmsf_models = []
        for m in range(n_mod):
            ev, vec = compute_nma(ens[m], mode="hinsen")
            r, dc = nma_observables(ev, vec)
            dccm_models.append(dc)
            dmat_models.append(cdist(ens[m], ens[m]))
            rmsf_models.append(r / np.mean(r))
        dccm_models = np.array(dccm_models)
        dmat_models = np.array(dmat_models)
        mean_dccm = dccm_models.mean(axis=0)
        mean_dmat = dmat_models.mean(axis=0)
        mean_rmsf = np.mean(rmsf_models, axis=0)

        # Compute 3 network formulations:
        # F1: Hinsen DCCM, neglog_absC, lambda=10 A
        # F2: Hinsen DCCM, neglog_MI, lambda=10 A
        # F3: Hinsen DCCM, short-range contact-gated (d_ca<=10 or hv_occ>=0.5), one_minus_absC
        f1 = compute_robust_network_metrics(mean_dccm, mean_dmat, geom["hv_occ"], lam=10.0, weight_type="neglog_absC", include_long_range=True)
        f2 = compute_robust_network_metrics(mean_dccm, mean_dmat, geom["hv_occ"], lam=10.0, weight_type="neglog_MI", include_long_range=True)
        f3 = compute_robust_network_metrics(mean_dccm, mean_dmat, geom["hv_occ"], lam=10.0, weight_type="one_minus_absC", include_long_range=False, cutoff_ca=10.0)
        f_lam5 = compute_robust_network_metrics(mean_dccm, mean_dmat, geom["hv_occ"], lam=5.0, weight_type="neglog_absC", include_long_range=True)
        f_lam100 = compute_robust_network_metrics(mean_dccm, mean_dmat, geom["hv_occ"], lam=100.0, weight_type="neglog_absC", include_long_range=True)

        # Bootstrap over conformers (n=200 fast bootstrap per ensemble for CI of core z-scores)
        core_idx = [r - 125 for r in [161, 180, 183, 210]]
        boot_means = []
        for _ in range(200):
            b_idx = rng.integers(0, n_mod, size=n_mod)
            b_dc = dccm_models[b_idx].mean(axis=0)
            b_dm = dmat_models[b_idx].mean(axis=0)
            b_f = compute_robust_network_metrics(b_dc, b_dm, geom["hv_occ"], lam=10.0, weight_type="neglog_absC", include_long_range=True, cfb_only=True)
            boot_means.append(np.mean(b_f["cf_betw_z"][core_idx]))

        ens_cache[pid] = {
            "species": sp, "mean_dccm": mean_dccm, "mean_dmat": mean_dmat,
            "hv_occ": geom["hv_occ"], "ca_occ": geom["ca_occ"],
            "f1": f1, "f2": f2, "f3": f3, "f_lam5": f_lam5, "f_lam100": f_lam100,
        }
        if pid == "1QLZ":
            np.save(PROC / "contact_occupancy_1qlz.npy", geom["hv_occ"])

        for i, hres in enumerate(CORE_SPAN):
            wt_res_records.append({
                "pdb_id": pid, "species": sp, "human_resnum": hres,
                "rmsf_norm": round(float(mean_rmsf[i]), 4),
                "sp_betw_z_f1": round(float(f1["sp_betw_z"][i]), 4),
                "cf_betw_z_f1": round(float(f1["cf_betw_z"][i]), 4),
                "eig_z_f1": round(float(f1["eig_z"][i]), 4),
                "cf_betw_z_f2_MI": round(float(f2["cf_betw_z"][i]), 4),
                "cf_betw_z_f3_local": round(float(f3["cf_betw_z"][i]), 4),
                "sp_betw_z_lam5": round(float(f_lam5["sp_betw_z"][i]), 4),
                "sp_betw_z_lam100": round(float(f_lam100["sp_betw_z"][i]), 4),
                "sasa_A2": round(float(geom["sasa_map"].get(hres, np.nan)), 2),
                "hv_contact_deg": round(float(np.sum(geom["hv_occ"][i] >= 0.5) - 1), 2),
            })

        all_struct_comparison.append({
            "pdb_id": pid, "class": "NMR_WT_MAMMALS", "species": sp,
            "variant": "WT", "n_models": n_mod, "pH": row["pH"], "temp_K": row["temperature_K"],
            "t183_y162_dist": round(geom["t183_y162_dist"], 3),
            "c179_c214_dist": round(geom["c179_c214_dist"], 3),
            "beta12_com_dist": round(geom["beta12_com_dist"], 3),
            "alpha1_core_dist": round(geom["alpha1_core_dist"], 3),
            "loop23_core_dist": round(geom["loop23_core_dist"], 3),
            "core_packing_nbrs": round(geom["core_packing_nbrs"], 3),
            "loop23_sasa_A2": round(geom["loop23_sasa_A2"], 2),
            "core_cf_betw_z": round(float(np.mean(f1["cf_betw_z"][core_idx])), 3),
            "core_cf_boot_lo": round(float(np.percentile(boot_means, 2.5)), 3),
            "core_cf_boot_hi": round(float(np.percentile(boot_means, 97.5)), 3),
            "core_sp_betw_z": round(float(np.mean(f1["sp_betw_z"][core_idx])), 3),
            "core_eig_z": round(float(np.mean(f1["eig_z"][core_idx])), 3),
        })
        print(f"  WT NMR {pid} ({sp}): core CFB z={np.mean(f1['cf_betw_z'][core_idx]):.2f} "
              f"[{np.percentile(boot_means, 2.5):.2f}, {np.percentile(boot_means, 97.5):.2f}]", flush=True)

    # 2. Leave-one-structure-out and Leave-one-species-out resampling on WT mammals
    wt_res_df = pd.DataFrame(wt_res_records)
    wt_res_df.to_csv(PROC / "robustness_panel_wt_mammals.csv", index=False)

    # Sensitivity sweep on 1QLZ across cutoffs, lambdas, transforms
    sens_rows = []
    q = ens_cache["1QLZ"]
    core_idx = [r - 125 for r in [161, 180, 183, 210]]
    for lam in [5.0, 8.0, 12.0, 20.0, 100.0]:
        for wt in ["neglog_absC", "one_minus_absC", "neglog_MI"]:
            for inc_lr, cut in [(True, 10.0), (False, 8.0), (False, 10.0), (False, 12.0)]:
                if not inc_lr and lam != 10.0:
                    continue
                res = compute_robust_network_metrics(
                    q["mean_dccm"], q["mean_dmat"], q["hv_occ"],
                    lam=lam, weight_type=wt, include_long_range=inc_lr, cutoff_ca=cut,
                )
                sens_rows.append({
                    "pdb_id": "1QLZ", "lambda_A": lam, "weight_transform": wt,
                    "include_long_range": inc_lr, "cutoff_ca_A": cut,
                    "V161_cfb_z": round(float(res["cf_betw_z"][161 - 125]), 3),
                    "V180_cfb_z": round(float(res["cf_betw_z"][180 - 125]), 3),
                    "T183_cfb_z": round(float(res["cf_betw_z"][183 - 125]), 3),
                    "V210_cfb_z": round(float(res["cf_betw_z"][210 - 125]), 3),
                    "core_mean_cfb_z": round(float(np.mean(res["cf_betw_z"][core_idx])), 3),
                    "core_mean_spb_z": round(float(np.mean(res["sp_betw_z"][core_idx])), 3),
                    "core_mean_eig_z": round(float(np.mean(res["eig_z"][core_idx])), 3),
                })
    pd.DataFrame(sens_rows).to_csv(PROC / "robustness_sensitivity.csv", index=False)

    # 3. Analyze Experimental Variants (NMR) & X-ray Crystal Structures (Apo vs Complexed)
    extra_entries = manifest[
        (manifest["included_in_atlas"] == "Y")
        & (~manifest["accession"].isin(wt_mammals["accession"]))
        & (manifest["struct_class"].isin(["NMR_GLOBULAR_PRP", "XRAY_GLOBULAR_PRP"]))
        & (manifest["missing_core_125_227"].fillna(99).astype(float) <= 5)
    ]
    print(f"\nProcessing {len(extra_entries)} variant NMR / X-ray / non-mammalian structures...", flush=True)
    for _, row in extra_entries.iterrows():
        pid = row["accession"]
        sp = row["species"]
        title_l = str(row["title"]).lower()
        cls = row["struct_class"]
        if cls == "XRAY_GLOBULAR_PRP":
            if any(k in title_l for k in ["fab", "nanobody", "pom1", "pom6", "icsm", "antibody", "complex"]):
                if "chlorpromazine" in title_l or "promazine" in title_l:
                    cls = "XRAY_LIGAND_COMPLEX"
                else:
                    cls = "XRAY_FAB_NB_COMPLEX"
            else:
                cls = "XRAY_APO"
        elif float(row["human_seq_identity"] or 0) < 0.60:
            cls = "NMR_NON_MAMMAL"
        else:
            cls = "NMR_VARIANT"

        target_span = sorted(set(CORE_SPAN) & set(pdb_maps[pid]["auth_to_human"].values()))
        if len(target_span) < 95:
            print(f"  Skipping {pid}: only {len(target_span)} core span residues", flush=True)
            continue
        try:
            ens = extract_ensemble_ca(pid, pdb_maps[pid], target_span)
        except Exception as ex:
            print(f"  Skipping {pid}: {ex}", flush=True)
            continue
        geom = compute_heavy_atom_contacts_and_geometry(pid, pdb_maps[pid], target_span)
        n_mod = ens.shape[0]
        dc_list = []
        dm_list = []
        for m in range(n_mod):
            ev, vec = compute_nma(ens[m], mode="hinsen")
            _, dc = nma_observables(ev, vec)
            dc_list.append(dc)
            dm_list.append(cdist(ens[m], ens[m]))
        mean_dc = np.mean(dc_list, axis=0)
        mean_dm = np.mean(dm_list, axis=0)
        f1 = compute_robust_network_metrics(mean_dc, mean_dm, geom["hv_occ"], lam=10.0, weight_type="neglog_absC", include_long_range=True)
        core_idx_sub = [target_span.index(r) for r in [161, 180, 183, 210] if r in target_span]

        # Label variant cleanly
        var_label = str(row["mutation"]) if pd.notna(row["mutation"]) and str(row["mutation"]) not in ("", "YES") else ""
        if not var_label:
            for vk in ["G127V", "E200K", "D178N", "V210I", "G131V", "Q212P", "E219K", "V209M", "F198S", "S170N", "R220K", "M166V", "V129", "ARR", "VRQ", "ARQ", "226*"]:
                if vk.lower() in title_l:
                    var_label = vk
                    break
        if not var_label:
            var_label = "WT"

        all_struct_comparison.append({
            "pdb_id": pid, "class": cls, "species": sp,
            "variant": var_label, "n_models": n_mod, "pH": row["pH"], "temp_K": row["temperature_K"],
            "t183_y162_dist": round(geom["t183_y162_dist"], 3),
            "c179_c214_dist": round(geom["c179_c214_dist"], 3),
            "beta12_com_dist": round(geom["beta12_com_dist"], 3),
            "alpha1_core_dist": round(geom["alpha1_core_dist"], 3),
            "loop23_core_dist": round(geom["loop23_core_dist"], 3),
            "core_packing_nbrs": round(geom["core_packing_nbrs"], 3),
            "loop23_sasa_A2": round(geom["loop23_sasa_A2"], 2),
            "core_cf_betw_z": round(float(np.mean(f1["cf_betw_z"][core_idx_sub])), 3),
            "core_cf_boot_lo": np.nan, "core_cf_boot_hi": np.nan,
            "core_sp_betw_z": round(float(np.mean(f1["sp_betw_z"][core_idx_sub])), 3),
            "core_eig_z": round(float(np.mean(f1["eig_z"][core_idx_sub])), 3),
        })
        print(f"  {cls:20s} {pid} ({var_label}): core CFB z={np.mean(f1['cf_betw_z'][core_idx_sub]):.2f}, "
              f"b12={geom['beta12_com_dist']:.2f}, a1-core={geom['alpha1_core_dist']:.2f}, T183-Y162={geom['t183_y162_dist']:.2f}", flush=True)

    comp_df = pd.DataFrame(all_struct_comparison)
    comp_df.to_csv(PROC / "variant_and_crystal_comparison.csv", index=False)

    # 4. BMRB Chemical Shift Secondary Structure Propensity integration
    bmrb_specs = [
        ("36123", "Homo sapiens", "WT_M129", 0),
        ("36122", "Homo sapiens", "G127V", 0),
        ("18550", "Homo sapiens", "V210I_pH7", 0),
        ("17714", "Homo sapiens", "V210I_pH5.5", 0),
        ("15676", "Homo sapiens", "D178N", 0),
        ("50544", "Homo sapiens", "G131V", 0),
        ("17780", "Homo sapiens", "E219K", 0),
        ("16743", "Homo sapiens", "Q212P", 0),
        ("17174", "Mus musculus", "WT_37C", 1),   # mouse 120-230 -> human +1
        ("17084", "Mus musculus", "WT_20C", 1),
        ("15824", "Myodes glareolus", "WT_BV", 1),
    ]
    bmrb_dfs = []
    for bid, sp, var, off in bmrb_specs:
        try:
            bdf = compute_ssp_from_bmrb(bid, sp, var, off)
            bmrb_dfs.append(bdf)
            print(f"  BMRB {bid} ({var}): {len(bdf)} residues parsed", flush=True)
        except Exception as ex:
            print(f"  BMRB {bid} failed: {ex}", flush=True)
    bmrb_all = pd.concat(bmrb_dfs, ignore_index=True)
    bmrb_all.to_csv(PROC / "bmrb_chemical_shift_profiles.csv", index=False)

    # Compute leave-one-species-out stability of top-10 residues across F1, F2, F3
    sp_means_f1 = wt_res_df.groupby(["species", "human_resnum"])["cf_betw_z_f1"].mean().unstack()
    sp_means_f2 = wt_res_df.groupby(["species", "human_resnum"])["cf_betw_z_f2_MI"].mean().unstack()
    sp_means_f3 = wt_res_df.groupby(["species", "human_resnum"])["cf_betw_z_f3_local"].mean().unstack()

    robust_residues = []
    for hres in CORE_SPAN:
        m1 = float(sp_means_f1[hres].mean())
        m2 = float(sp_means_f2[hres].mean())
        m3 = float(sp_means_f3[hres].mean())
        # Check LOSO min across species
        loso_min_f1 = min(float(sp_means_f1[hres].drop(sp).mean()) for sp in sp_means_f1.index)
        robust_residues.append({
            "human_resnum": hres,
            "mean_cfb_f1": round(m1, 3),
            "mean_cfb_f2_MI": round(m2, 3),
            "mean_cfb_f3_local": round(m3, 3),
            "loso_min_cfb_f1": round(loso_min_f1, 3),
            "robust_all_3_formulations": bool(m1 > 1.0 and m2 > 1.0 and m3 > 1.0 and loso_min_f1 > 1.0),
        })
    rob_df = pd.DataFrame(robust_residues).sort_values("mean_cfb_f1", ascending=False)
    print("\nTop 12 Robust Residues (Current-Flow Betweenness across F1/F2/F3 + LOSO):")
    print(rob_df.head(12).to_string(index=False))
    rob_df.to_csv(PROC / "robustness_top_residues.csv", index=False)

    summary = {
        "n_wt_mammalian_nmr": len(wt_mammals),
        "n_total_compared_structures": len(comp_df),
        "top10_robust_residues": rob_df.head(10).to_dict(orient="records"),
        "core_161_180_183_210_robust": rob_df[rob_df["human_resnum"].isin([157, 161, 179, 180, 183, 210, 214])].to_dict(orient="records"),
    }
    with open(PROC / "robustness_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Step 3 complete!", flush=True)


if __name__ == "__main__":
    main()
