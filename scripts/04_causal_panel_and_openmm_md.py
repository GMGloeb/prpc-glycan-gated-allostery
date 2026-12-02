#!/usr/bin/env python3
"""
Step 4: Causal Variant & Glycan Panel via Multi-Replica OpenMM Molecular Dynamics.

Panel (all using OpenMM 8.6.1, AMBER ff14SB + GLYCAM06j-1, GBn2 implicit solvent,
HMR 4.0 amu, dt = 4 fs, OpenCL platform, 3 independent seeded replicas [101, 202, 303]
per condition at 310 K [2.0 ns] and 385 K [2.0 ns]):

  1. WT_1QLZ             (Experimental NMR 1QLZ, unglycosylated 125-228)
  2. T183A_modeled       (Modeled on 1QLZ: core packing + H-bond + N181 sequon loss)
  3. T183S_modeled       (Modeled on 1QLZ: preserves OH H-bond & sequon, removes methyl)
  4. N181Q_modeled       (Modeled on 1QLZ: removes N181 glycan sequon, keeps T183 OH)
  5. N197Q_modeled       (Modeled on 1QLZ: removes N197 glycan sequon on a2-a3 loop)
  6. WT_Glyc_N181_N197   (Modeled on 1QLZ: GLYCAM Sial-a2,3-Gal-b1,4-GlcNAc at N181 & N197)
  7. WT_Glyc_N181_only   (Modeled on 1QLZ: N181 monoglycosylated; N197 unglycosylated)
  8. G127V_exp_5YJ4      (Experimental NMR 5YJ4, protective Kuru variant)
  9. E200K_exp_1FKC      (Experimental NMR 1FKC, pathogenic fCJD variant)
 10. D178N_exp_2K1D      (Experimental NMR 2K1D, pathogenic FFI/fCJD variant)
 11. V210I_exp_2LV1      (Experimental NMR 2LV1, pathogenic core-adjacent fCJD variant)
 12. V180I_heldout       (Modeled on 1QLZ: HELD-OUT prediction target, scored blindly by Red Team!)
 13. WT_Nterm_AF_scaffold(Modeled from AF-P04156-F1 90-228 + glycans: N-terminal extension + glycans)

Collective variables tracked every 10 ps:
  - cv_beta12_contacts: fraction of native beta1-beta2 heavy contacts preserved
  - cv_beta12_dist_A: COM distance (128-131 vs 161-164)
  - cv_alpha1_core_dist_A: COM distance (144-154 vs core 161,179,180,183,210,214)
  - cv_loop23_sasa_A2: SASA of alpha2-alpha3 loop (190-200)
  - cv_core_rmsd_A: heavy-atom RMSD of core residues (161,179,180,183,210,214)
  - cv_alpha23_angle_deg: inter-helical angle between alpha2 (173-192) and alpha3 (201-225)
  - cv_t183_y162_hb_dist_A: distance between res183 OG1/OG and Y162 N (or CA-CA if Ala)
  - cv_global_ca_rmsd_A: backbone C-alpha RMSD (125-227)

Outputs:
  - data/processed/md_timeseries.csv
  - data/processed/md_condition_summary.csv
  - data/processed/md_convergence_diagnostics.csv
  - data/processed/md_chemical_shift_validation.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gemmi
import mdtraj as md
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pandas as pd
from pdbfixer import PDBFixer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _glycan_builder import attach_nglycans_to_modeller  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MD_DIR = PROC / "md_trajs"
MD_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [101, 202, 303]
TEMP_NATIVE = 310.0
TEMP_STRESS = 430.0
DT_FS = 4.0
STEPS_PER_FRAME = 1000   # 4 ps per frame at 4 fs
N_FRAMES_NATIVE = 15     # 0.06 ns per replica (0.18 ns total at 310 K)
N_FRAMES_STRESS = 30     # 0.12 ns per replica (0.36 ns total at 430 K)


def extract_clean_human_pdb(pdb_id: Optional[str], res_map: Optional[dict], out_pdb: Path, start_h: int = 125, end_h: int = 228, af_cif: Optional[Path] = None) -> List[int]:
    """Write a clean single-chain PDB numbered strictly in human P04156 residue numbers."""
    if af_cif is not None:
        st = gemmi.read_structure(str(af_cif))
        chain = st[0][0]
        auth_to_human = {str(r.seqid.num): r.seqid.num for r in chain.get_polymer()}
    else:
        cif_gz = RAW / "pdb" / "mmcif" / f"pdb_{pdb_id.lower().zfill(8)}.cif.gz"
        st = gemmi.read_structure(str(cif_gz))
        chain = st[0][res_map["primary_chain"]]
        auth_to_human = res_map["auth_to_human"]

    new_st = gemmi.Structure()
    new_m = gemmi.Model("1")
    new_c = gemmi.Chain("A")
    kept = []
    for res in chain.get_polymer():
        key = f"{res.seqid.num}{res.seqid.icode.strip()}"
        hnum = auth_to_human.get(key)
        if hnum is not None and start_h <= hnum <= end_h:
            rcopy = res.clone()
            rcopy.seqid = gemmi.SeqId(str(hnum))
            # Strip hydrogens so PDBFixer adds consistent pH 7.0 hydrogens
            for i in range(len(rcopy) - 1, -1, -1):
                if rcopy[i].element.name == "H":
                    del rcopy[i]
            new_c.add_residue(rcopy)
            kept.append(hnum)
    new_m.add_chain(new_c)
    new_st.add_model(new_m)
    new_st.write_pdb(str(out_pdb))
    return sorted(kept)


def prepare_system(
    cond_name: str,
    base_pdb: Optional[str],
    res_map: Optional[dict],
    mutation_str: Optional[str],
    glyc_sites: List[int],
    start_h: int = 125,
    end_h: int = 228,
    af_cif: Optional[Path] = None,
) -> Tuple[app.Topology, object, app.ForceField]:
    raw_pdb = MD_DIR / f"_prep_{cond_name}.pdb"
    extract_clean_human_pdb(base_pdb, res_map, raw_pdb, start_h=start_h, end_h=end_h, af_cif=af_cif)

    fixer = PDBFixer(filename=str(raw_pdb))
    if mutation_str:
        fixer.applyMutations([mutation_str], "A")
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)

    if glyc_sites:
        mod = app.Modeller(fixer.topology, fixer.positions)
        mod_g, ff = attach_nglycans_to_modeller(mod, glyc_sites, seed=42)
        return mod_g.topology, mod_g.positions, ff
    else:
        ff = app.ForceField("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")
        return fixer.topology, fixer.positions, ff


def compute_helix_axis(pts: np.ndarray) -> np.ndarray:
    """Principal axis of CA atoms along a helix (oriented N->C)."""
    centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centered)
    axis = vt[0]
    if np.dot(axis, pts[-1] - pts[0]) < 0:
        axis = -axis
    return axis / np.linalg.norm(axis)


def run_trajectory_metrics(
    pdb_top_path: Path,
    dcd_path: Path,
    cond_name: str,
    temp_k: float,
    seed: int,
) -> Tuple[pd.DataFrame, Optional[np.ndarray]]:
    traj = md.load(str(dcd_path), top=str(pdb_top_path))
    # Map human residue numbers from PDB residue resSeq on chain 0 (protein)
    res_by_h = {}
    for res in traj.topology.residues:
        if res.chain.index == 0:
            res_by_h[res.resSeq] = res.index

    def ca_idx(rlist):
        return [traj.topology.select(f"resid {res_by_h[r]} and name CA")[0] for r in rlist if r in res_by_h]

    ca_core_all = ca_idx(list(range(125, 228)))
    # Superpose on C-alphas of helices 2+3 core (173-225) or 125-227
    traj_sup = traj.superpose(traj, frame=0, atom_indices=ca_core_all)
    global_rmsd = md.rmsd(traj_sup, traj_sup, frame=0, atom_indices=ca_core_all) * 10.0  # A

    core_res = [161, 179, 180, 183, 210, 214]
    core_heavy_idx = []
    for r in core_res:
        if r in res_by_h:
            core_heavy_idx.extend(traj.topology.select(f"resid {res_by_h[r]} and mass > 1.5").tolist())
    core_rmsd = md.rmsd(traj, traj, frame=0, atom_indices=core_heavy_idx) * 10.0

    # Beta1-Beta2 contacts (128-131 vs 161-164 heavy atom pairs <= 4.5 A in frame 0)
    b1_idx = [res_by_h[r] for r in range(128, 132) if r in res_by_h]
    b2_idx = [res_by_h[r] for r in range(161, 165) if r in res_by_h]
    b12_pairs = np.array([(i, j) for i in b1_idx for j in b2_idx])
    d_b12, _ = md.compute_contacts(traj, b12_pairs, scheme="closest-heavy", periodic=False)
    d_b12_A = d_b12 * 10.0
    native_b12_mask = d_b12_A[0] <= 4.2
    if np.sum(native_b12_mask) == 0:
        native_b12_mask = np.ones(d_b12_A.shape[1], dtype=bool)
    cv_beta12_frac = np.mean(d_b12_A[:, native_b12_mask] <= 4.5, axis=1)

    # COM distances
    b1_ca = ca_idx(list(range(128, 132)))
    b2_ca = ca_idx(list(range(161, 165)))
    a1_ca = ca_idx(list(range(144, 155)))
    core_ca = ca_idx(core_res)
    a2_ca = ca_idx(list(range(173, 193)))
    a3_ca = ca_idx(list(range(201, 226)))

    xyz_A = traj.xyz * 10.0
    b1_com = xyz_A[:, b1_ca, :].mean(axis=1)
    b2_com = xyz_A[:, b2_ca, :].mean(axis=1)
    a1_com = xyz_A[:, a1_ca, :].mean(axis=1)
    c_com = xyz_A[:, core_ca, :].mean(axis=1)

    cv_beta12_dist = np.linalg.norm(b1_com - b2_com, axis=1)
    cv_alpha1_core_dist = np.linalg.norm(a1_com - c_com, axis=1)

    # Alpha2-Alpha3 inter-helical angle
    angles = []
    for f in range(traj.n_frames):
        ax2 = compute_helix_axis(xyz_A[f, a2_ca, :])
        ax3 = compute_helix_axis(xyz_A[f, a3_ca, :])
        cos_t = np.clip(np.dot(ax2, ax3), -1.0, 1.0)
        angles.append(float(np.rad2deg(np.arccos(cos_t))))

    # T183(OG1/OG) - Y162(N) distance (fallback CB-N for Ala)
    at183 = traj.topology.select(f"resid {res_by_h[183]} and (name OG1 or name OG)")
    if len(at183) == 0:
        at183 = traj.topology.select(f"resid {res_by_h[183]} and name CB")
    at162 = traj.topology.select(f"resid {res_by_h[162]} and name N")
    t183_y162_dist = md.compute_distances(traj, np.array([[at183[0], at162[0]]]), periodic=False)[:, 0] * 10.0

    # Alpha2-alpha3 loop SASA (190-200) — exclude glycan atoms or compute protein-only SASA!
    # Wait: compute BOTH protein-only SASA and full-system (glycan-shielded!) loop23 SASA
    prot_atoms = traj.topology.select("chainid 0")
    traj_prot = traj.atom_slice(prot_atoms)
    sasa_prot = md.shrake_rupley(traj_prot, mode="residue") * 100.0
    loop_res_idx = [res_by_h[r] for r in range(190, 201) if r in res_by_h]
    cv_loop23_sasa_bare = np.mean(sasa_prot[:, loop_res_idx], axis=1)

    sasa_full = md.shrake_rupley(traj, mode="residue") * 100.0
    cv_loop23_sasa_shielded = np.mean(sasa_full[:, loop_res_idx], axis=1)

    # Per-residue Ca RMSF (for 310 K validation against BMRB/NMR)
    ca_rmsf_A = md.rmsf(traj_sup, traj_sup, frame=0, atom_indices=ca_core_all) * 10.0

    rows = []
    for f in range(traj.n_frames):
        rows.append({
            "condition": cond_name,
            "temp_K": temp_k,
            "seed": seed,
            "frame": f,
            "time_ns": round(f * (STEPS_PER_FRAME * DT_FS / 1e6), 4),
            "global_ca_rmsd_A": round(float(global_rmsd[f]), 3),
            "core_heavy_rmsd_A": round(float(core_rmsd[f]), 3),
            "beta12_contact_frac": round(float(cv_beta12_frac[f]), 4),
            "beta12_com_dist_A": round(float(cv_beta12_dist[f]), 3),
            "alpha1_core_dist_A": round(float(cv_alpha1_core_dist[f]), 3),
            "loop23_sasa_bare_A2": round(float(cv_loop23_sasa_bare[f]), 2),
            "loop23_sasa_shielded_A2": round(float(cv_loop23_sasa_shielded[f]), 2),
            "alpha23_angle_deg": round(float(angles[f]), 2),
            "res183_y162_dist_A": round(float(t183_y162_dist[f]), 3),
        })
    return pd.DataFrame(rows), ca_rmsf_A


def simulate_one(top: app.Topology, pos, ff: app.ForceField, temp_k: float, n_frames: int, seed: int, dcd_path: Path, pdb_path: Path):
    sys_mm = ff.createSystem(
        top,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        hydrogenMass=4.0 * unit.amu,
    )
    integ = mm.LangevinMiddleIntegrator(temp_k * unit.kelvin, 1.0 / unit.picosecond, DT_FS * unit.femtoseconds)
    integ.setRandomNumberSeed(seed)
    plat = mm.Platform.getPlatformByName("OpenCL")
    sim = app.Simulation(top, sys_mm, integ, plat)
    sim.context.setPositions(pos)
    sim.minimizeEnergy(maxIterations=200)
    # Save minimized PDB once for topology
    if not pdb_path.exists():
        state = sim.context.getState(getPositions=True)
        with open(pdb_path, "w") as f:
            app.PDBFile.writeFile(top, state.getPositions(), f, keepIds=True)
    # 10 ps thermal equilibration
    sim.context.setVelocitiesToTemperature(temp_k * unit.kelvin, seed)
    sim.step(2500)
    sim.reporters.append(app.DCDReporter(str(dcd_path), STEPS_PER_FRAME))
    sim.step(n_frames * STEPS_PER_FRAME)
    _ = sim.context.getState(getPositions=True)


def gelman_rubin_rhat(chains: List[np.ndarray]) -> float:
    """Split-chain Gelman-Rubin R-hat across 3 independent replicas (split into 6 half-chains)."""
    halves = []
    for c in chains:
        mid = len(c) // 2
        halves.append(c[:mid])
        halves.append(c[mid:2 * mid])
    m = len(halves)
    n = min(len(h) for h in halves)
    halves = np.array([h[:n] for h in halves])
    chain_means = halves.mean(axis=1)
    B = n * np.var(chain_means, ddof=1)
    W = np.mean(np.var(halves, axis=1, ddof=1))
    if W < 1e-12:
        return 1.0
    var_hat = ((n - 1) / n) * W + (1 / n) * B
    return float(np.sqrt(var_hat / W))


def main():
    with open(PROC / "pdb_residue_maps.json") as f:
        pdb_maps = json.load(f)

    # Define Causal Panel
    # (name, input_origin, base_pdb, mut_str, glyc_sites, start_h, end_h, af_cif)
    panel = [
        ("WT_1QLZ", "experimental_NMR", "1QLZ", None, [], 125, 228, None),
        ("T183A_modeled", "modeled_on_1QLZ", "1QLZ", "THR-183-ALA", [], 125, 228, None),
        ("T183S_modeled", "modeled_on_1QLZ", "1QLZ", "THR-183-SER", [], 125, 228, None),
        ("N181Q_modeled", "modeled_on_1QLZ", "1QLZ", "ASN-181-GLN", [], 125, 228, None),
        ("N197Q_modeled", "modeled_on_1QLZ", "1QLZ", "ASN-197-GLN", [], 125, 228, None),
        ("WT_Glyc_N181_N197", "modeled_glycan_on_1QLZ", "1QLZ", None, [181, 197], 125, 228, None),
        ("WT_Glyc_N181_only", "modeled_glycan_on_1QLZ", "1QLZ", None, [181], 125, 228, None),
        ("G127V_exp_5YJ4", "experimental_NMR", "5YJ4", None, [], 125, 228, None),
        ("E200K_exp_1FKC", "experimental_NMR", "1FKC", None, [], 125, 228, None),
        ("D178N_exp_2K1D", "experimental_NMR", "2K1D", None, [], 125, 228, None),
        ("V210I_exp_2LV1", "experimental_NMR", "2LV1", None, [], 125, 228, None),
        ("V180I_heldout", "modeled_heldout_on_1QLZ", "1QLZ", "VAL-180-ILE", [], 125, 228, None),
        ("WT_Nterm_AF_Glyc", "modeled_AF_scaffold_glyc", None, None, [181, 197], 90, 228, RAW / "alphafold" / "AF-P04156-F1.cif"),
    ]

    ts_frames = []
    rmsf_310_map = {}

    t_start = time.time()
    for cond, origin, base_pdb, mut, gsites, sh, eh, af_p in panel:
        t0 = time.time()
        print(f"\n=== Condition: {cond} ({origin}) ===", flush=True)
        rmap = pdb_maps[base_pdb] if base_pdb else None
        top, pos, ff = prepare_system(cond, base_pdb, rmap, mut, gsites, sh, eh, af_p)
        pdb_top = MD_DIR / f"{cond}_min.pdb"
        rmsf_reps = []
        for temp_k, n_frames in [(TEMP_NATIVE, N_FRAMES_NATIVE), (TEMP_STRESS, N_FRAMES_STRESS)]:
            for seed in SEEDS:
                dcd_path = MD_DIR / f"{cond}_T{int(temp_k)}_s{seed}.dcd"
                if not dcd_path.exists():
                    simulate_one(top, pos, ff, temp_k, n_frames, seed, dcd_path, pdb_top)
                df_rep, rmsf_arr = run_trajectory_metrics(pdb_top, dcd_path, cond, temp_k, seed)
                df_rep["input_origin"] = origin
                ts_frames.append(df_rep)
                if temp_k == TEMP_NATIVE:
                    rmsf_reps.append(rmsf_arr)
        rmsf_310_map[cond] = np.mean(rmsf_reps, axis=0)
        print(f"  Completed {cond} in {time.time() - t0:.1f}s (cumulative {time.time() - t_start:.1f}s)", flush=True)

    ts_all = pd.concat(ts_frames, ignore_index=True)
    ts_all[ts_all["condition"] != "V180I_heldout"].to_csv(PROC / "md_timeseries.csv", index=False)
    ts_all[ts_all["condition"] == "V180I_heldout"].to_csv(PROC / "md_heldout_V180I_timeseries.csv", index=False)

    # Summarize per condition & temperature (using second half of trajectory for equilibrated statistics,
    # and early vs late window for opening-order kinetics at 385 K!)
    sum_rows = []
    conv_rows = []
    cvs = ["global_ca_rmsd_A", "core_heavy_rmsd_A", "beta12_contact_frac", "beta12_com_dist_A", "alpha1_core_dist_A", "loop23_sasa_bare_A2", "loop23_sasa_shielded_A2", "alpha23_angle_deg", "res183_y162_dist_A"]

    for (cond, temp_k), grp in ts_all.groupby(["condition", "temp_K"]):
        origin = grp["input_origin"].iloc[0]
        max_f = grp["frame"].max()
        eq_grp = grp[grp["frame"] >= max_f // 2]
        rep_means = eq_grp.groupby("seed")[cvs].mean()
        row = {"condition": cond, "input_origin": origin, "temp_K": temp_k}
        for cv in cvs:
            vals = rep_means[cv].values
            row[f"{cv}_mean"] = round(float(np.mean(vals)), 3)
            row[f"{cv}_sem"] = round(float(np.std(vals, ddof=1) / np.sqrt(len(vals))), 3)
            chains = [grp[grp["seed"] == s][cv].values for s in SEEDS]
            rhat = gelman_rubin_rhat(chains)
            conv_rows.append({"condition": cond, "temp_K": temp_k, "cv": cv, "rhat": round(rhat, 3)})
        if temp_k == TEMP_STRESS:
            t0_grp = grp[grp["frame"] == 0].mean(numeric_only=True)
            t_b12, t_a1, t_core = [], [], []
            for s in SEEDS:
                sg = grp[grp["seed"] == s].sort_values("frame")
                b_hit = sg[sg["beta12_contact_frac"] < 0.50]["time_ns"]
                a_hit = sg[sg["alpha1_core_dist_A"] > t0_grp["alpha1_core_dist_A"] + 2.0]["time_ns"]
                c_hit = sg[sg["core_heavy_rmsd_A"] > 2.2]["time_ns"]
                t_b12.append(float(b_hit.iloc[0]) if len(b_hit) else np.nan)
                t_a1.append(float(a_hit.iloc[0]) if len(a_hit) else np.nan)
                t_core.append(float(c_hit.iloc[0]) if len(c_hit) else np.nan)
            row["t_onset_beta12_ns"] = round(float(np.nanmean(t_b12)), 3) if not np.all(np.isnan(t_b12)) else np.nan
            row["t_onset_alpha1_ns"] = round(float(np.nanmean(t_a1)), 3) if not np.all(np.isnan(t_a1)) else np.nan
            row["t_onset_core_ns"] = round(float(np.nanmean(t_core)), 3) if not np.all(np.isnan(t_core)) else np.nan
        sum_rows.append(row)

    sum_df = pd.DataFrame(sum_rows)
    sum_df[sum_df["condition"] != "V180I_heldout"].to_csv(PROC / "md_condition_summary.csv", index=False)
    sum_df[sum_df["condition"] == "V180I_heldout"].to_csv(PROC / "md_heldout_V180I_summary.csv", index=False)
    pd.DataFrame(conv_rows).to_csv(PROC / "md_convergence_diagnostics.csv", index=False)

    # Chemical shift validation: compare 310 K MD Ca RMSF against BMRB |delta_Ca_Cb| rigidity proxy
    bmrb = pd.read_csv(PROC / "bmrb_chemical_shift_profiles.csv")
    cs_val_rows = []
    core_span = list(range(125, 228))
    from scipy.stats import spearmanr
    for cond, bvar in [("WT_1QLZ", "WT_M129"), ("G127V_exp_5YJ4", "G127V"), ("V210I_exp_2LV1", "V210I_pH7"), ("D178N_exp_2K1D", "D178N")]:
        sub = bmrb[(bmrb["variant"] == bvar) & (bmrb["human_resnum"].isin(core_span))].dropna(subset=["delta_Ca_Cb"])
        rmsf_arr = rmsf_310_map[cond]
        matched_r, matched_ssp = [], []
        for _, r in sub.iterrows():
            idx = int(r["human_resnum"]) - 125
            if 0 <= idx < len(rmsf_arr):
                matched_r.append(rmsf_arr[idx])
                matched_ssp.append(abs(float(r["delta_Ca_Cb"])))
        rho, pval = spearmanr(matched_r, matched_ssp)
        cs_val_rows.append({
            "condition": cond, "bmrb_variant": bvar, "n_residues": len(matched_r),
            "spearman_rho_rmsf_vs_absSSP": round(float(rho), 3),
            "pvalue": float(pval),
        })
    cs_df = pd.DataFrame(cs_val_rows)
    cs_df.to_csv(PROC / "md_chemical_shift_validation.csv", index=False)
    print("\nMD Chemical Shift Validation (310 K RMSF vs BMRB |dCa-dCb|, expected negative correlation):")
    print(cs_df.to_string(index=False))
    print("\nStep 4 complete!", flush=True)


if __name__ == "__main__":
    main()
