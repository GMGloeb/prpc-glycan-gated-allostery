#!/usr/bin/env python3
"""
Step 2: Reproduce Soto et al. (Prion 2023, DOI: 10.1080/19336896.2023.2186674)
across all 13 mammalian PrPC NMR ensembles (human residues 125-227).

Tests both:
  (A) Bio3D-style Hinsen (2000) C-alpha distance-weighted ENM (calpha force field)
  (B) Standard uniform-cutoff Tirion ANM (cutoff=15 A)
And tests locality dampening formulations for lambda = 100 A and lambda = 5 A.

Outputs:
  - data/processed/soto2023_repro_summary.json
  - data/processed/soto2023_centralities.csv
  - data/processed/soto2023_rmsf.csv
  - data/processed/soto2023_rmsip_matrix.csv
  - data/processed/soto2023_dccm_1qlz.npy
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import gemmi
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

SOTO2023_SPECIES = {
    "2K56": "BankVole",
    "1DX1": "Bovine",
    "1XYJ": "Cat",
    "1XYK": "Dog",
    "1XYW": "Elk",
    "1B10": "Hamster",
    "2KU4": "Horse",
    "1QLZ": "Human",
    "2L39": "Mouse",
    "1XYQ": "Pig",
    "2FJ3": "Rabbit",
    "1Y2S": "Sheep",
    "2KFL": "Wallaby",
}
CORE_SPAN = list(range(125, 228))  # 103 residues: 125..227 inclusive


def extract_ensemble_ca(pdb_id: str, res_map: dict, target_resnums: List[int]) -> np.ndarray:
    """Return (n_models, n_res, 3) C-alpha coordinates mapped to target_resnums."""
    cif_gz = RAW / "pdb" / "mmcif" / f"pdb_{pdb_id.lower().zfill(8)}.cif.gz"
    st = gemmi.read_structure(str(cif_gz))
    primary_chain = res_map["primary_chain"]
    auth_to_human = res_map["auth_to_human"]

    coords_models = []
    for model in st:
        chain = model[primary_chain]
        h_to_ca = {}
        for res in chain.get_polymer():
            key = f"{res.seqid.num}{res.seqid.icode.strip()}"
            hnum = auth_to_human.get(key)
            if hnum is not None and hnum in target_resnums:
                ca = res.find_atom("CA", "\0")
                if ca is None:
                    ca = res.find_atom("CA", "*")
                if ca is not None:
                    h_to_ca[hnum] = np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=float)
        if len(h_to_ca) != len(target_resnums):
            missing = [r for r in target_resnums if r not in h_to_ca]
            raise ValueError(f"{pdb_id} model missing target residues: {missing}")
        coords_models.append(np.vstack([h_to_ca[r] for r in target_resnums]))
    return np.array(coords_models)


def build_hessian(coords: np.ndarray, mode: str = "hinsen", cutoff: float = 15.0) -> np.ndarray:
    """Build 3N x 3N ENM Hessian.
    mode='hinsen': Bio3D/Hinsen (2000) C-alpha distance-weighted spring constant.
    mode='anm': Uniform spring constant gamma=1.0 within cutoff (15 A).
    """
    n = coords.shape[0]
    diff = coords[:, None, :] - coords[None, :, :]  # (N, N, 3)
    dist2 = np.sum(diff ** 2, axis=-1)
    dist = np.sqrt(dist2)
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == "hinsen":
            # Hinsen (2000) / Bio3D load.enmff('calpha')
            k = np.where(dist < 4.0, 8.6e2 * dist - 2.39e3, 1.28e6 * (dist ** -6))
            k = np.maximum(k, 0.0)
            # Bio3D default cutoff for hinsen is effectively all pairs (1e6) or >15A negligible (~r^-6)
        elif mode == "anm":
            k = np.where((dist > 0.0) & (dist <= cutoff), 1.0, 0.0)
        else:
            raise ValueError(mode)
        np.fill_diagonal(k, 0.0)
        inv_r2 = np.where(dist2 > 1e-8, 1.0 / dist2, 0.0)

    # Off-diagonal 3x3 blocks: H_ij = -k_ij * (dx_i dx_j^T) / r_ij^2
    weight = -k * inv_r2  # (N, N)
    # Construct (N, N, 3, 3)
    blocks = weight[:, :, None, None] * (diff[:, :, :, None] * diff[:, :, None, :])
    H = blocks.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    # Diagonal blocks: H_ii = -sum_{j != i} H_ij
    for i in range(n):
        diag_block = -np.sum(blocks[i, :, :, :], axis=0)
        H[3 * i:3 * i + 3, 3 * i:3 * i + 3] = diag_block
    # Symmetrize numerically
    H = 0.5 * (H + H.T)
    return H


def compute_nma(coords: np.ndarray, mode: str = "hinsen") -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted non-trivial eigenvalues (3N-6,) and eigenvectors (3N, 3N-6)."""
    H = build_hessian(coords, mode=mode)
    evals, evecs = np.linalg.eigh(H)
    # First 6 are trivial translational/rotational zero modes
    return evals[6:], evecs[:, 6:]


def nma_observables(evals: np.ndarray, evecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-residue relative RMSF and DCCM C_ij over all non-trivial modes."""
    n = evecs.shape[0] // 3
    inv_eval = 1.0 / np.maximum(evals, 1e-8)
    # Covariance matrix (3N, 3N) = V * diag(1/eval) * V^T
    scaled = evecs * inv_eval[None, :]
    cov3 = scaled @ evecs.T
    # Trace of each 3x3 block -> (N, N)
    cov_blocks = cov3.reshape(n, 3, n, 3)
    cov_trace = np.einsum("iaja->ij", cov_blocks)
    diag = np.maximum(np.diag(cov_trace), 1e-12)
    rmsf = np.sqrt(diag)
    dccm = cov_trace / np.sqrt(np.outer(diag, diag))
    dccm = np.clip(dccm, -1.0, 1.0)
    return rmsf, dccm


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Align P (N,3) onto Q (N,3)."""
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return Pc @ R.T + Q.mean(axis=0)


def compute_rmsip(evecs_a: np.ndarray, evecs_b: np.ndarray, coords_a: np.ndarray, coords_b: np.ndarray, n_modes: int = None) -> float:
    """Compute RMSIP between all (or n_modes) non-trivial modes after Kabsch alignment."""
    # Rotate evecs_b into coords_a frame
    Pa = coords_a - coords_a.mean(axis=0)
    Pb = coords_b - coords_b.mean(axis=0)
    U, _, Vt = np.linalg.svd(Pb.T @ Pa)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T  # maps b -> a: v_a = R @ v_b
    n = coords_a.shape[0]
    if n_modes is None:
        n_modes = evecs_a.shape[1]
    Va = evecs_a[:, :n_modes]
    Vb_rot = np.einsum("ij,njk->nik", R, evecs_b[:, :n_modes].reshape(n, 3, n_modes)).reshape(3 * n, n_modes)
    overlap = Va.T @ Vb_rot
    return float(np.sqrt(np.mean(np.sum(overlap ** 2, axis=1))))


def geostas_subdomains(coords: np.ndarray, evecs: np.ndarray, evals: np.ndarray, n_modes: int = 10, k: int = 2, seed: int = 42) -> np.ndarray:
    """GeoStaS-style rigid-body subdomain partitioning (Romanowska et al. 2012).
    Constructs pairwise atomic motion similarity from trajectory frames sampled along
    the first `n_modes` non-trivial normal modes (testing local frame invariance via
    pairwise distance variance & rotational/translational coherence).
    """
    n = coords.shape[0]
    # Generate synthetic deterministic displacements along the first n_modes
    # Analytical pairwise distance variance across modes (rigidity metric):
    # dr_ij = (r_i - r_j)/|r_i - r_j| . (du_i - du_j)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        uvec = np.where(dist[:, :, None] > 1e-6, diff / dist[:, :, None], 0.0)
    dist_var = np.zeros((n, n))
    for m in range(n_modes):
        mode = evecs[:, m].reshape(n, 3) / np.sqrt(max(evals[m], 1e-8))
        dmode = mode[:, None, :] - mode[None, :, :]
        proj = np.sum(uvec * dmode, axis=-1)
        dist_var += proj ** 2
    dist_rms = np.sqrt(dist_var)
    # Convert distance fluctuation into rigid-body affinity matrix
    sigma = np.median(dist_rms[dist_rms > 0])
    aff = np.exp(- (dist_rms ** 2) / (2.0 * (sigma ** 2)))
    np.fill_diagonal(aff, 1.0)
    # Spectral embedding + k-means (deterministic)
    vals, vecs = np.linalg.eigh(aff)
    emb = vecs[:, -k:]
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    labels = KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(emb)
    # Standardize label so residue 161 (beta2) is Subdomain 0 (Subdomain 1 in Soto 2023)
    idx_161 = 161 - 125
    if labels[idx_161] != 0:
        labels = 1 - labels
    return labels


def network_centralities(dccm: np.ndarray, dist_mat: np.ndarray, lam: float, mode: str = "exp") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute betweenness centrality, eigenvector centrality, and Girvan-Newman communities.
    mode='exp': |C_ij| dampened by exp(-max(0, d_ij - 4.0) / lam) (dampens long-range couplings).
    mode='hard': edges restricted to d_ij <= lam.
    """
    n = dccm.shape[0]
    abs_c = np.abs(dccm)
    if mode == "exp":
        damp = np.exp(-np.maximum(0.0, dist_mat - 4.0) / lam)
        eff_c = abs_c * damp
    elif mode == "exp_raw":
        damp = np.exp(-dist_mat / lam)
        eff_c = abs_c * damp
    elif mode == "hard":
        eff_c = np.where(dist_mat <= lam, abs_c, 0.0)
    else:
        raise ValueError(mode)

    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            c = eff_c[i, j]
            if c > 1e-4:
                w = max(1e-6, -np.log(min(c, 0.999999)))
                G.add_edge(i, j, weight=w, aff=c)

    betw = nx.betweenness_centrality(G, weight="weight", normalized=True)
    # Eigenvector centrality uses coupling affinity (stronger coupling = higher affinity)
    eig = nx.eigenvector_centrality_numpy(G, weight="aff")
    b_arr = np.array([betw[i] for i in range(n)])
    e_arr = np.array([eig[i] for i in range(n)])
    b_z = (b_arr - b_arr.mean()) / (b_arr.std() + 1e-12)
    e_z = (e_arr - e_arr.mean()) / (e_arr.std() + 1e-12)
    return b_z, e_z, eff_c


def main():
    with open(PROC / "pdb_residue_maps.json") as f:
        pdb_maps = json.load(f)

    # First check C-alpha distance matrix of 1QLZ to evaluate hard vs exponential lambda=5 A
    coords_1qlz = extract_ensemble_ca("1QLZ", pdb_maps["1QLZ"], CORE_SPAN)
    dmat_1qlz0 = cdist(coords_1qlz[0], coords_1qlz[0])
    nonseq_le5 = np.sum((dmat_1qlz0 <= 5.0) & (np.abs(np.arange(103)[:, None] - np.arange(103)[None, :]) > 1)) // 2
    nonseq_le8 = np.sum((dmat_1qlz0 <= 8.0) & (np.abs(np.arange(103)[:, None] - np.arange(103)[None, :]) > 1)) // 2
    print(f"1QLZ m0 non-sequential C-alpha pairs <= 5.0 A: {nonseq_le5}, <= 8.0 A: {nonseq_le8}")

    results = {}
    rmsf_records = []
    cent_records = []
    species_evals_hinsen = {}
    species_coords = {}
    species_dccm = {}

    for pdb_id, sp_name in sorted(SOTO2023_SPECIES.items(), key=lambda x: x[1]):
        ens = extract_ensemble_ca(pdb_id, pdb_maps[pdb_id], CORE_SPAN)
        n_models = ens.shape[0]
        rmsf_h_list, rmsf_a_list = [], []
        dccm_h_list, dccm_a_list = [], []
        dmat_list = []
        sub_list = []
        rep_evals_h, rep_evecs_h = None, None

        for m in range(n_models):
            c = ens[m]
            dmat = cdist(c, c)
            dmat_list.append(dmat)
            ev_h, vec_h = compute_nma(c, mode="hinsen")
            ev_a, vec_a = compute_nma(c, mode="anm")
            r_h, dc_h = nma_observables(ev_h, vec_h)
            r_a, dc_a = nma_observables(ev_a, vec_a)
            # Normalize RMSF per model to compare relative profile across modes/methods
            rmsf_h_list.append(r_h / np.mean(r_h))
            rmsf_a_list.append(r_a / np.mean(r_a))
            dccm_h_list.append(dc_h)
            dccm_a_list.append(dc_a)
            sub_list.append(geostas_subdomains(c, vec_h, ev_h))
            if m == 0:
                rep_evals_h, rep_evecs_h = ev_h, vec_h

        species_evals_hinsen[sp_name] = (rep_evals_h, rep_evecs_h)
        species_coords[sp_name] = ens[0]
        mean_dccm_h = np.mean(dccm_h_list, axis=0)
        mean_dccm_a = np.mean(dccm_a_list, axis=0)
        mean_dmat = np.mean(dmat_list, axis=0)
        mean_rmsf_h = np.mean(rmsf_h_list, axis=0)
        mean_rmsf_a = np.mean(rmsf_a_list, axis=0)
        sub_prob1 = np.mean(sub_list, axis=0)  # fraction in subdomain 1 (alpha1/alpha2-alpha3 loop)
        species_dccm[sp_name] = mean_dccm_h

        # Compute centralities on ensemble-averaged DCCM (as described in Soto et al. Methods!)
        bz_h100, ez_h100, _ = network_centralities(mean_dccm_h, mean_dmat, lam=100.0, mode="exp")
        bz_h5, ez_h5, _ = network_centralities(mean_dccm_h, mean_dmat, lam=5.0, mode="exp")
        bz_h5raw, ez_h5raw, _ = network_centralities(mean_dccm_h, mean_dmat, lam=5.0, mode="exp_raw")
        bz_a100, ez_a100, _ = network_centralities(mean_dccm_a, mean_dmat, lam=100.0, mode="exp")
        bz_a5, ez_a5, _ = network_centralities(mean_dccm_a, mean_dmat, lam=5.0, mode="exp")

        # Also check per-conformer averaged centralities
        for i, hres in enumerate(CORE_SPAN):
            rmsf_records.append({
                "pdb_id": pdb_id, "species": sp_name, "human_resnum": hres,
                "rmsf_norm_hinsen": round(float(mean_rmsf_h[i]), 5),
                "rmsf_norm_anm15": round(float(mean_rmsf_a[i]), 5),
                "geostas_sub2_prob": round(float(sub_prob1[i]), 4),
            })
            cent_records.append({
                "pdb_id": pdb_id, "species": sp_name, "human_resnum": hres,
                "betw_z_hinsen_lam100": round(float(bz_h100[i]), 4),
                "eig_z_hinsen_lam100": round(float(ez_h100[i]), 4),
                "betw_z_hinsen_lam5": round(float(bz_h5[i]), 4),
                "eig_z_hinsen_lam5": round(float(ez_h5[i]), 4),
                "betw_z_hinsen_lam5raw": round(float(bz_h5raw[i]), 4),
                "eig_z_hinsen_lam5raw": round(float(ez_h5raw[i]), 4),
                "betw_z_anm15_lam100": round(float(bz_a100[i]), 4),
                "betw_z_anm15_lam5": round(float(bz_a5[i]), 4),
                "eig_z_anm15_lam5": round(float(ez_a5[i]), 4),
            })

        if pdb_id == "1QLZ":
            np.save(PROC / "soto2023_dccm_1qlz_hinsen.npy", mean_dccm_h)
            np.save(PROC / "soto2023_dccm_1qlz_anm15.npy", mean_dccm_a)

    # Pairwise RMSIP across all 13 species:
    # Note: all 303 non-trivial modes span the full (3N-6) internal subspace (RMSIP=1.000);
    # Bio3D's standard rmsip() evaluates the top k=10 slowest collective modes.
    sp_names = sorted(species_evals_hinsen.keys())
    rmsip_mat = np.zeros((len(sp_names), len(sp_names)))
    rmsip10_mat = np.zeros((len(sp_names), len(sp_names)))
    for i, s1 in enumerate(sp_names):
        for j, s2 in enumerate(sp_names):
            if i == j:
                rmsip_mat[i, j] = 1.0
                rmsip10_mat[i, j] = 1.0
            elif i < j:
                val = compute_rmsip(
                    species_evals_hinsen[s1][1], species_evals_hinsen[s2][1],
                    species_coords[s1], species_coords[s2],
                )
                val10 = compute_rmsip(
                    species_evals_hinsen[s1][1], species_evals_hinsen[s2][1],
                    species_coords[s1], species_coords[s2], n_modes=10,
                )
                rmsip_mat[i, j] = rmsip_mat[j, i] = val
                rmsip10_mat[i, j] = rmsip10_mat[j, i] = val10

    rmsip_df = pd.DataFrame(rmsip10_mat, index=sp_names, columns=sp_names)
    rmsip_df.to_csv(PROC / "soto2023_rmsip_matrix.csv")
    pd.DataFrame(rmsf_records).to_csv(PROC / "soto2023_rmsf.csv", index=False)
    cdf = pd.DataFrame(cent_records)
    cdf.to_csv(PROC / "soto2023_centralities.csv", index=False)

    # Summarize match against Soto et al. (2023) claims
    off_diag = rmsip_mat[np.triu_indices(len(sp_names), k=1)]
    off_diag10 = rmsip10_mat[np.triu_indices(len(sp_names), k=1)]
    rmsf_df = pd.DataFrame(rmsf_records)
    top_rmsf = rmsf_df.groupby("human_resnum")["rmsf_norm_hinsen"].mean().sort_values(ascending=False).head(10)

    print(f"\nPairwise RMSIP range across 13 species (top 10 modes): "
          f"{off_diag10.min():.3f} - {off_diag10.max():.3f} (Soto 2023 reported 0.68 - 0.95); "
          f"all 303 modes = {off_diag.min():.3f} - {off_diag.max():.3f}")
    print("Top-10 consensus RMSF residues (Hinsen):", {int(k): round(float(v), 3) for k, v in top_rmsf.items()})

    for col in ["betw_z_hinsen_lam100", "betw_z_hinsen_lam5", "eig_z_hinsen_lam5", "betw_z_hinsen_lam5raw", "eig_z_hinsen_lam5raw", "betw_z_anm15_lam5", "eig_z_anm15_lam5"]:
        hits = cdf[cdf[col] > 2.0].groupby("human_resnum").size().sort_values(ascending=False)
        print(f"Residues with z > 2.0 in {col} (species count / 13):", {int(k): int(v) for k, v in hits.head(12).items()})

    # Check specific core residues 157, 161, 179, 180, 183, 210, 214
    core_check = cdf[cdf["human_resnum"].isin([157, 161, 179, 180, 183, 210, 214])].groupby("human_resnum")[
        ["betw_z_hinsen_lam100", "betw_z_hinsen_lam5", "eig_z_hinsen_lam5", "betw_z_anm15_lam5", "eig_z_anm15_lam5"]
    ].mean()
    print("\nMean z-scores for published 2023 core residues:")
    print(core_check.round(3))

    # Check 1QLZ DCCM key pairs reported by Soto 2023
    d_1qlz = species_dccm["Human"]
    def seg_mean(r1a, r1b, r2a, r2b):
        i1 = [r - 125 for r in range(r1a, r1b + 1)]
        i2 = [r - 125 for r in range(r2a, r2b + 1)]
        return float(np.mean(d_1qlz[np.ix_(i1, i2)]))

    dccm_checks = {
        "corr_alpha2_mid_alpha3_mid (176-184 vs 207-215)": seg_mean(176, 184, 207, 215),
        "corr_beta1_beta2 (128-135 vs 158-164)": seg_mean(128, 135, 158, 164),
        "corr_beta2_alpha2 (161-163 vs 178-184)": seg_mean(161, 163, 178, 184),
        "corr_beta2_alpha3 (161-163 vs 209-216)": seg_mean(161, 163, 209, 216),
        "anti_alpha1_alpha3 (143-152 vs 206-216)": seg_mean(143, 152, 206, 216),
        "anti_alpha2_alpha3C (174-183 vs 221-227)": seg_mean(174, 183, 221, 227),
        "anti_beta2_alpha3C (159-163 vs 222-227)": seg_mean(159, 163, 222, 227),
        "anti_beta1_alpha23loop (128-130 vs 191-196)": seg_mean(128, 130, 191, 196),
    }
    print("\n1QLZ DCCM key couplings (Hinsen ENM):")
    for k, v in dccm_checks.items():
        print(f"  {k}: {v:+.3f}")

    # GeoStaS subdomain check on 1QLZ
    sub_1qlz = rmsf_df[rmsf_df["pdb_id"] == "1QLZ"].set_index("human_resnum")["geostas_sub2_prob"]
    print("\n1QLZ GeoStaS Subdomain 2 (>0.5) spans:", [int(r) for r, p in sub_1qlz.items() if p > 0.5])

    summary = {
        "rmsip10_min": float(off_diag10.min()),
        "rmsip10_max": float(off_diag10.max()),
        "rmsip10_mean": float(off_diag10.mean()),
        "rmsip_all303_min": float(off_diag.min()),
        "rmsip_all303_max": float(off_diag.max()),
        "top10_rmsf": {int(k): round(float(v), 4) for k, v in top_rmsf.items()},
        "dccm_checks_1qlz": dccm_checks,
        "core_mean_z": core_check.round(4).to_dict(),
        "nonseq_ca_pairs_le5A_1qlz": int(nonseq_le5),
        "nonseq_ca_pairs_le8A_1qlz": int(nonseq_le8),
    }
    with open(PROC / "soto2023_repro_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
