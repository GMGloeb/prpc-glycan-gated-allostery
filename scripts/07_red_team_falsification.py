#!/usr/bin/env python3
"""
Step 7: Independent Red-Team Falsification Suite.
Must be executed ONLY AFTER primary analysis (Steps 1-6) is frozen and
primary_heldout_prediction_V180I.json is written.

Does NOT reuse primary thresholds, inclusion filters, or alignment scoring.
Outputs:
  - data/processed/red_team_burial_controls.csv
  - data/processed/red_team_null_models.csv
  - data/processed/red_team_t183a_decomposition.csv
  - data/processed/red_team_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gemmi
import networkx as nx
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nma_helpers import AA3TO1, build_hessian, extract_ensemble_ca, nma_observables  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
CORE_SPAN = list(range(125, 228))
CORE_2023 = {161, 180, 183, 210}
CORE_EXT = {157, 161, 179, 180, 183, 210, 214}
HYDROPHOBIC = set("AVILMFYW")


def independent_blosum_mapping_audit(human_seq: str) -> dict:
    """Challenge 2: Independently verify residue numbering using BLOSUM62 alignment."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -1.0

    with open(PROC / "pdb_residue_maps.json") as f:
        primary_maps = json.load(f)

    check_ids = ["1QLZ", "2K56", "1DX1", "1XYJ", "1XYK", "1XYW", "1B10", "2KU4", "2L39", "1XYQ", "2FJ3", "1Y2S", "2KFL", "5YJ4", "1FKC", "2K1D", "2LV1"]
    mismatches = 0
    checked = 0
    for pid in check_ids:
        cif_gz = RAW / "pdb" / "mmcif" / f"pdb_{pid.lower().zfill(8)}.cif.gz"
        st = gemmi.read_structure(str(cif_gz))
        chain = st[0][primary_maps[pid]["primary_chain"]]
        res_list = [(r.seqid.num, r.seqid.icode.strip(), AA3TO1[r.name]) for r in chain.get_polymer() if r.name in AA3TO1]
        seq = "".join(x[2] for x in res_list)
        aln = aligner.align(human_seq, seq)[0]
        tb, qb = aln.aligned
        blosum_map = {}
        for (ts, te), (qs, qe) in zip(tb, qb):
            for off in range(int(te) - int(ts)):
                key = f"{res_list[int(qs)+off][0]}{res_list[int(qs)+off][1]}"
                blosum_map[key] = int(ts) + off + 1
        prim = primary_maps[pid]["auth_to_human"]
        for k, v in prim.items():
            if 125 <= v <= 227:
                checked += 1
                if blosum_map.get(k) != v:
                    mismatches += 1
    return {"checked_core_residues": checked, "blosum62_vs_primary_mismatches": mismatches}


def burial_and_quality_confounding_test(wt_df: pd.DataFrame) -> dict:
    """Challenge 1: Does V161/V180/T183/V210 signal vanish after controlling for burial (SASA),
    contact degree, residue hydrophobicity, and secondary structure?"""
    with open(RAW / "uniprot" / "P04156.json") as f:
        hseq = json.load(f)["sequence"]["value"]

    df = wt_df.copy()
    df["aa"] = df["human_resnum"].map(lambda r: hseq[r - 1])
    df["is_core_2023"] = df["human_resnum"].isin(CORE_2023).astype(int)
    df["is_hydrophobic"] = df["aa"].isin(HYDROPHOBIC).astype(int)
    ss_res = set(range(128, 132)) | set(range(144, 155)) | set(range(161, 165)) | set(range(172, 194)) | set(range(200, 227))
    df["is_sec_struct"] = df["human_resnum"].isin(ss_res).astype(int)

    # Aggregate per residue across species-deduplicated WT means (Challenge 2: avoid 7x human / 4x bovine oversampling!)
    sp_res = df.groupby(["species", "human_resnum"]).mean(numeric_only=True).reset_index()
    res_agg = sp_res.groupby("human_resnum").mean(numeric_only=True).reset_index()
    res_agg["aa"] = res_agg["human_resnum"].map(lambda r: hseq[int(r) - 1])
    res_agg["is_core_2023"] = res_agg["human_resnum"].isin(CORE_2023).astype(int)
    res_agg["is_hydrophobic"] = res_agg["aa"].isin(HYDROPHOBIC).astype(int)
    res_agg["is_sec_struct"] = res_agg["human_resnum"].isin(ss_res).astype(int)

    # Matched buried controls: SASA <= 25 A^2, in secondary structure, NOT in CORE_2023
    buried_controls = res_agg[(res_agg["sasa_A2"] <= 25.0) & (res_agg["is_sec_struct"] == 1) & (res_agg["is_core_2023"] == 0)]
    core_rows = res_agg[res_agg["is_core_2023"] == 1]

    # Save burial comparison table
    ctrl_out = pd.concat([core_rows.assign(group="Core_2023"), buried_controls.assign(group="Buried_SS_Control")])
    ctrl_out.to_csv(PROC / "red_team_burial_controls.csv", index=False)

    # Mann-Whitney U test on CFB and SPB between Core_2023 and Buried_SS_Control
    u_cfb, p_cfb = mannwhitneyu(core_rows["cf_betw_z_f1"], buried_controls["cf_betw_z_f1"], alternative="greater")
    u_spb, p_spb = mannwhitneyu(core_rows["sp_betw_z_f1"], buried_controls["sp_betw_z_f1"], alternative="greater")

    # Partial OLS regression across all 103 residues: y ~ [1, is_core_2023, sasa_A2, hv_contact_deg, is_hydrophobic, is_sec_struct]
    X = np.column_stack([
        np.ones(len(res_agg)),
        res_agg["is_core_2023"].values,
        res_agg["sasa_A2"].fillna(res_agg["sasa_A2"].mean()).values,
        res_agg["hv_contact_deg"].values,
        res_agg["is_hydrophobic"].values,
        res_agg["is_sec_struct"].values,
    ])
    ols_results = {}
    for target in ["cf_betw_z_f1", "sp_betw_z_f1", "eig_z_f1"]:
        y = res_agg[target].values
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        yhat = X @ beta
        resid = y - yhat
        n_obs, p_dim = X.shape
        s2 = np.sum(resid ** 2) / (n_obs - p_dim)
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        t_core = beta[1] / se[1]
        r2 = 1.0 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)
        # Also variance explained by SASA + contact_deg ALONE (without is_core_2023)
        X_no_core = np.delete(X, 1, axis=1)
        b0, _, _, _ = np.linalg.lstsq(X_no_core, y, rcond=None)
        r2_no_core = 1.0 - np.sum((y - X_no_core @ b0) ** 2) / np.sum((y - y.mean()) ** 2)
        ols_results[target] = {
            "core_mean": round(float(core_rows[target].mean()), 3),
            "buried_ctrl_mean": round(float(buried_controls[target].mean()), 3),
            "beta_core_after_controls": round(float(beta[1]), 3),
            "se_core": round(float(se[1]), 3),
            "t_stat_core": round(float(t_core), 2),
            "r2_controls_only": round(float(r2_no_core), 3),
            "r2_with_core": round(float(r2), 3),
        }

    # Check species-deduplicated vs 31-ensemble correlation
    raw31_mean = df.groupby("human_resnum")["cf_betw_z_f1"].mean()
    dedup13_mean = res_agg.set_index("human_resnum")["cf_betw_z_f1"]
    r_dedup, _ = pearsonr(raw31_mean, dedup13_mean)

    return {
        "n_buried_ss_controls": int(len(buried_controls)),
        "mw_p_cfb_core_vs_buried": float(p_cfb),
        "mw_p_spb_core_vs_buried": float(p_spb),
        "ols_partial_controls": ols_results,
        "species_dedup_vs_31_pearson_r": round(float(r_dedup), 5),
    }


def global_mode_removal_and_rewiring_nulls() -> dict:
    """Challenge 4: Are dynamic network edges merely indirect correlations caused by overall motions?
    Tests (a) removing slowest modes 1-3 & 1-6, (b) unweighted Kirchhoff GNM, and (c) 200 degree-preserving
    Maslov-Sneppen rewirings of the physical contact graph."""
    with open(PROC / "pdb_residue_maps.json") as f:
        pdb_maps = json.load(f)
    ens = extract_ensemble_ca("1QLZ", pdb_maps["1QLZ"], CORE_SPAN)
    hv_occ = np.load(PROC / "contact_occupancy_1qlz.npy")
    c0 = ens[0]
    dmat = cdist(c0, c0)
    n = len(CORE_SPAN)
    core_idx = [r - 125 for r in sorted(CORE_2023)]

    def cfb_from_adj(A):
        L = np.diag(A.sum(axis=1)) - A
        T = np.linalg.pinv(L, rcond=1e-10)
        u_idx, v_idx = np.triu_indices(n, k=1)
        m = A[u_idx, v_idx] > 0
        u_idx, v_idx = u_idx[m], v_idx[m]
        w_e = A[u_idx, v_idx]
        Z = T[u_idx, :] - T[v_idx, :]
        Zs = np.sort(Z, axis=1)
        coeff = (2 * np.arange(n) - n + 1)[None, :]
        edge_sum = w_e * np.sum(coeff * Zs, axis=1)
        ns = np.zeros(n)
        np.add.at(ns, u_idx, edge_sum)
        np.add.at(ns, v_idx, edge_sum)
        cf = (ns - (n - 1)) / ((n - 1) * (n - 2))
        return (cf - cf.mean()) / (cf.std() + 1e-12)

    H = build_hessian(c0, mode="hinsen")
    evals, evecs = np.linalg.eigh(H)
    evals, evecs = evals[6:], evecs[:, 6:]

    rows = []
    # 1. Full modes vs drop modes 1-3 vs drop modes 1-6
    for label, drop_k in [("All_303_modes", 0), ("Drop_slowest_3_modes", 3), ("Drop_slowest_6_modes", 6)]:
        _, dc = nma_observables(evals[drop_k:], evecs[:, drop_k:])
        damp = np.exp(-np.maximum(0.0, dmat - 4.0) / 10.0)
        A = np.abs(dc) * damp
        np.fill_diagonal(A, 0.0)
        z = cfb_from_adj(A)
        rows.append({"model": label, "core_mean_cfb_z": round(float(np.mean(z[core_idx])), 3), "V161_z": round(float(z[161-125]), 3), "V180_z": round(float(z[180-125]), 3), "T183_z": round(float(z[183-125]), 3), "V210_z": round(float(z[210-125]), 3)})

    # 2. Pure unweighted contact graph (heavy contact >= 0.5 or Ca <= 7.5 A, zero dynamics!)
    A_geom = ((hv_occ >= 0.5) | (dmat <= 7.5)).astype(float)
    np.fill_diagonal(A_geom, 0.0)
    z_geom = cfb_from_adj(A_geom)
    rows.append({"model": "Static_Unweighted_Contact_Graph", "core_mean_cfb_z": round(float(np.mean(z_geom[core_idx])), 3), "V161_z": round(float(z_geom[161-125]), 3), "V180_z": round(float(z_geom[180-125]), 3), "T183_z": round(float(z_geom[183-125]), 3), "V210_z": round(float(z_geom[210-125]), 3)})

    # 3. Degree-preserving Maslov-Sneppen rewiring (n=200, seed=999)
    G_base = nx.from_numpy_array(A_geom)
    rng = np.random.default_rng(999)
    null_core_means = []
    for rep in range(200):
        Gr = G_base.copy()
        nx.double_edge_swap(Gr, nswap=500, max_tries=5000, seed=int(rng.integers(0, 100000)))
        if not nx.is_connected(Gr):
            continue
        Ar = nx.to_numpy_array(Gr, nodelist=range(n))
        zr = cfb_from_adj(Ar)
        null_core_means.append(float(np.mean(zr[core_idx])))
    null_mean = float(np.mean(null_core_means))
    null_std = float(np.std(null_core_means))
    p_emp = float(np.mean(np.array(null_core_means) >= float(np.mean(z_geom[core_idx]))))
    rows.append({"model": "Degree_Preserving_Null_Mean_n200", "core_mean_cfb_z": round(null_mean, 3), "V161_z": np.nan, "V180_z": np.nan, "T183_z": np.nan, "V210_z": np.nan})

    pd.DataFrame(rows).to_csv(PROC / "red_team_null_models.csv", index=False)
    return {
        "static_geom_core_cfb_z": round(float(np.mean(z_geom[core_idx])), 3),
        "degree_preserving_null_mean": round(null_mean, 3),
        "degree_preserving_null_sd": round(null_std, 3),
        "empirical_p_vs_degree_null": p_emp,
        "drop_3modes_core_cfb_z": rows[1]["core_mean_cfb_z"],
        "drop_6modes_core_cfb_z": rows[2]["core_mean_cfb_z"],
    }


def t183a_decomposition_and_heldout() -> dict:
    """Challenge 5 & Blinded Held-Out Prediction:
    Decompose T183A into local H-bond/packing effect vs N181 glycan loss,
    and score primary prediction for held-out V180I without revising criteria."""
    md_sum = pd.read_csv(PROC / "md_condition_summary.csv")
    ho_sum = pd.read_csv(PROC / "md_heldout_V180I_summary.csv")

    s385 = md_sum[md_sum["temp_K"] > 350.0].set_index("condition")
    s310 = md_sum[md_sum["temp_K"] < 350.0].set_index("condition")

    def get_deltas(df_t, conds):
        wt = df_t.loc["WT_1QLZ"]
        out = []
        for c in conds:
            if c not in df_t.index:
                continue
            r = df_t.loc[c]
            out.append({
                "condition": c,
                "d_beta12_contact_frac": round(float(r["beta12_contact_frac_mean"] - wt["beta12_contact_frac_mean"]), 4),
                "d_alpha1_core_dist_A": round(float(r["alpha1_core_dist_A_mean"] - wt["alpha1_core_dist_A_mean"]), 3),
                "d_core_heavy_rmsd_A": round(float(r["core_heavy_rmsd_A_mean"] - wt["core_heavy_rmsd_A_mean"]), 3),
                "d_loop23_sasa_bare_A2": round(float(r["loop23_sasa_bare_A2_mean"] - wt["loop23_sasa_bare_A2_mean"]), 2),
                "d_loop23_sasa_shielded_A2": round(float(r["loop23_sasa_shielded_A2_mean"] - wt["loop23_sasa_shielded_A2_mean"]), 2),
                "d_res183_y162_dist_A": round(float(r["res183_y162_dist_A_mean"] - wt["res183_y162_dist_A_mean"]), 3),
            })
        return pd.DataFrame(out)

    dec_385 = get_deltas(s385, ["WT_1QLZ", "T183A_modeled", "T183S_modeled", "N181Q_modeled", "N197Q_modeled", "WT_Glyc_N181_N197", "WT_Glyc_N181_only"])
    dec_385.to_csv(PROC / "red_team_t183a_decomposition.csv", index=False)

    # Score held-out V180I against preregistered primary prediction
    with open(PROC / "primary_heldout_prediction_V180I.json") as f:
        pred = json.load(f)
    ho_310 = ho_sum[ho_sum["temp_K"] < 350.0].iloc[0]
    ho_385 = ho_sum[ho_sum["temp_K"] > 350.0].iloc[0]
    wt_310 = s310.loc["WT_1QLZ"]
    wt_385 = s385.loc["WT_1QLZ"]

    observed_v180i = {
        "310K_d_core_heavy_rmsd_A": round(float(ho_310["core_heavy_rmsd_A_mean"] - wt_310["core_heavy_rmsd_A_mean"]), 3),
        "310K_d_beta12_contact_frac": round(float(ho_310["beta12_contact_frac_mean"] - wt_310["beta12_contact_frac_mean"]), 4),
        "stressK_d_beta12_contact_frac": round(float(ho_385["beta12_contact_frac_mean"] - wt_385["beta12_contact_frac_mean"]), 4),
        "stressK_d_alpha1_core_dist_A": round(float(ho_385["alpha1_core_dist_A_mean"] - wt_385["alpha1_core_dist_A_mean"]), 3),
        "stressK_d_core_heavy_rmsd_A": round(float(ho_385["core_heavy_rmsd_A_mean"] - wt_385["core_heavy_rmsd_A_mean"]), 3),
        "stressK_d_loop23_sasa_bare_A2": round(float(ho_385["loop23_sasa_bare_A2_mean"] - wt_385["loop23_sasa_bare_A2_mean"]), 2),
    }
    score_checks = {}
    for k, exp_dir in pred["predicted_directions"].items():
        obs_val = observed_v180i[k]
        if exp_dir == "increase":
            score_checks[k] = obs_val > 0
        elif exp_dir == "decrease":
            score_checks[k] = obs_val < 0
        elif exp_dir == "near_zero_or_mild":
            score_checks[k] = abs(obs_val) < 0.15

    return {
        "t183a_385K_deltas": dec_385.to_dict(orient="records"),
        "heldout_prediction": pred,
        "heldout_observed": observed_v180i,
        "heldout_score": score_checks,
        "heldout_passed_count": f"{sum(score_checks.values())}/{len(score_checks)}",
    }


def cross_method_and_pps_audit() -> dict:
    """Challenges 3, 6, 7: NMR vs X-ray divergence, fibril incompatibility, PPS electrostatic bias."""
    comp = pd.read_csv(PROC / "variant_and_crystal_comparison.csv")
    by_cls = comp.groupby("class")[["core_cf_betw_z", "beta12_com_dist", "alpha1_core_dist", "loop23_sasa_A2", "t183_y162_dist"]].agg(["count", "mean", "std"]).round(3)

    ep = pd.read_csv(PROC / "endpoint_conversion_obligations.csv")
    smat = pd.read_csv(PROC / "endpoint_strain_matrix.csv", index_col=0)
    off_s = smat.values[np.triu_indices(len(smat), k=1)]

    pps = pd.read_csv(PROC / "pps_five_checks_summary.csv")
    pps_bare = pps[pps["target"] == "1QLZ_human_bare_NMR"].copy()
    # Normalize mean_elec_score by |net_charge| (PPS q=-10, XylTri q=-3, Disacc q=-4)
    q_map = {"PPS_CID92043424": 10.0, "Monovalent_XylTrisulfate": 3.0, "Short_Disacc_Tetrasulfate": 4.0}
    pps_bare["elec_per_charge"] = pps_bare.apply(lambda r: round(r["mean_elec_score"] / q_map[r["ligand"]], 3), axis=1)

    return {
        "cross_method_table": {str(k): {str(col): float(v) for col, v in row.items()} for k, row in by_cls.iterrows()},
        "endpoint_full_core_jaccard_range": [round(float(off_s.min()), 3), round(float(off_s.max()), 3)],
        "n_disjoint_N_only_fibrils": int((ep["n_core_125_227_resolved"] <= 20).sum()),
        "pps_charge_normalized": pps_bare[["ligand", "pose", "mean_elec_score", "elec_per_charge", "frac_bridging_both"]].to_dict(orient="records"),
    }


def main():
    with open(RAW / "uniprot" / "P04156.json") as f:
        hseq = json.load(f)["sequence"]["value"]
    wt_df = pd.read_csv(PROC / "robustness_panel_wt_mammals.csv")

    print("Running Red-Team Challenge 1 & 2 (BLOSUM62, Burial/SASA OLS, Species Dedup)...", flush=True)
    blosum_audit = independent_blosum_mapping_audit(hseq)
    burial_audit = burial_and_quality_confounding_test(wt_df)

    print("Running Red-Team Challenge 4 (Global-Mode Removal & Degree-Preserving Rewiring)...", flush=True)
    null_audit = global_mode_removal_and_rewiring_nulls()

    print("Running Red-Team Challenge 5 & Held-Out V180I Scoring...", flush=True)
    t183a_ho = t183a_decomposition_and_heldout()

    print("Running Red-Team Challenges 3, 6, 7 (X-ray vs NMR, Endpoints, PPS Charge Normalization)...", flush=True)
    xm_pps = cross_method_and_pps_audit()

    rt = {
        "blosum62_audit": blosum_audit,
        "burial_and_dedup_audit": burial_audit,
        "null_model_audit": null_audit,
        "t183a_and_heldout": t183a_ho,
        "cross_method_and_pps": xm_pps,
    }
    with open(PROC / "red_team_summary.json", "w") as f:
        json.dump(rt, f, indent=2)

    print("\n=== RED TEAM HEADLINE RESULTS ===")
    print("BLOSUM62 mismatches:", blosum_audit)
    print("Burial OLS (CF-Betweenness):", burial_audit["ols_partial_controls"]["cf_betw_z_f1"])
    print("Burial OLS (SP-Betweenness):", burial_audit["ols_partial_controls"]["sp_betw_z_f1"])
    print("Degree-preserving null audit:", null_audit)
    print("Held-out V180I score:", t183a_ho["heldout_passed_count"], t183a_ho["heldout_score"])


if __name__ == "__main__":
    main()
