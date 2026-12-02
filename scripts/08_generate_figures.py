#!/usr/bin/env python3
"""
Step 8: Generate all 6 publication-grade figures in figures/.
Every figure explicitly annotates structure class, construct, species,
glycoform status, and experimental vs modeled provenance.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CORE_RES = [161, 180, 183, 210]
CORE_EXT = [157, 161, 179, 180, 183, 210, 214]


def add_provenance_footer(fig, text: str):
    fig.text(
        0.5, 0.008, text, ha="center", va="bottom", fontsize=7.2,
        style="italic", color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F6F8", edgecolor="#CCCCCC", lw=0.6),
    )


def make_fig1():
    manifest = pd.read_csv(PROC / "data_manifest.csv")
    rmsip = pd.read_csv(PROC / "soto2023_rmsip_matrix.csv", index_col=0)
    dccm = np.load(PROC / "soto2023_dccm_1qlz_hinsen.npy")
    rmsf = pd.read_csv(PROC / "soto2023_rmsf.csv")
    cent = pd.read_csv(PROC / "soto2023_centralities.csv")

    fig = plt.figure(figsize=(13.8, 10.4))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.28, top=0.91, bottom=0.08, left=0.14, right=0.97)

    # Panel A: Atlas composition
    ax = fig.add_subplot(gs[0, 0])
    cls_counts = manifest["struct_class"].value_counts()
    labels_map = {
        "NMR_GLOBULAR_PRP": "NMR Globular PrP\n(Experimental)",
        "OFF_TARGET_NON_PRNP": "Excluded: Non-PRNP\n(Yeast/TIA1/CPEB3/Fab)",
        "PEPTIDE_OR_FRAGMENT": "Excluded: Short Peptide\n(<60 aa)",
        "XRAY_GLOBULAR_PRP": "X-ray Globular PrP\n(Experimental)",
        "CRYOEM_PRP_FIBRIL": "Cryo-EM PrP Fibril\n(Experimental)",
        "PARALOG_DOPPEL": "Excluded: Doppel\n(PRND Paralog)",
        "SEQUENCE_OR_ANNOTATION": "DB Records\n(UniProt/ClinVar/PubChem)",
        "COMPUTED_FULL_LENGTH_SCAFFOLD": "AF-P04156-F1\n(Scaffold Only)",
    }
    order = ["NMR_GLOBULAR_PRP", "XRAY_GLOBULAR_PRP", "CRYOEM_PRP_FIBRIL", "COMPUTED_FULL_LENGTH_SCAFFOLD",
             "PEPTIDE_OR_FRAGMENT", "PARALOG_DOPPEL", "OFF_TARGET_NON_PRNP"]
    vals = [int(cls_counts.get(k, 0)) for k in order]
    lbls = [labels_map[k] for k in order]
    colors = ["#1b9e77", "#2b8cbe", "#d95f02", "#7570b3", "#999999", "#b3b3b3", "#cccccc"]
    bars = ax.barh(range(len(order)), vals, color=colors, edgecolor="#222222", lw=0.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(lbls, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("RCSB PDB / Scaffold Entries (n = 232 structures)")
    ax.set_title("A. Provenance-Controlled Structural Atlas Inventory")
    for b, v in zip(bars, vals):
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=8, fontweight="bold")
    ax.set_xlim(0, max(vals) + 12)

    # Panel B: Soto 2023 RMSIP heatmap (top 10 modes)
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(rmsip.values, cmap="viridis", vmin=0.68, vmax=1.0)
    ax.set_xticks(range(len(rmsip)))
    ax.set_yticks(range(len(rmsip)))
    ax.set_xticklabels(rmsip.columns, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(rmsip.index, fontsize=7.5)
    ax.set_title("B. 13-Species NMR Dynamics Conservation (Top-10 Mode RMSIP)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("RMSIP (0.70 - 0.95)", fontsize=8)

    # Panel C: 1QLZ DCCM
    ax = fig.add_subplot(gs[1, 0])
    im2 = ax.imshow(dccm, cmap="RdBu_r", vmin=-0.6, vmax=0.6, origin="lower", extent=[125, 227, 125, 227])
    ax.set_title("C. Human WT PrPC (1QLZ) Dynamic Cross-Correlation (DCCM)", pad=22)
    ax.set_xlabel("Human Mature-PrP Residue Number")
    ax.set_ylabel("Human Mature-PrP Residue Number")
    # Annotate key secondary structures
    for pos, name in [(129.5, "b1"), (149, "a1"), (162.5, "b2"), (182, "a2"), (195, "L23"), (213, "a3")]:
        ax.text(pos, 228.5, name, ha="center", fontsize=7, fontweight="bold", color="#222222")
    cbar2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    cbar2.set_label("DCCM C_ij", fontsize=8)

    # Panel D: RMSF & Centrality Comparison across 13 species
    ax = fig.add_subplot(gs[1, 1])
    rmsf_m = rmsf.groupby("human_resnum")["rmsf_norm_hinsen"].mean()
    c_m = cent.groupby("human_resnum")[["betw_z_hinsen_lam5", "betw_z_hinsen_lam100", "eig_z_hinsen_lam5"]].mean()
    x = rmsf_m.index.values
    ax.plot(x, rmsf_m.values, color="#666666", lw=1.2, label="Norm. RMSF (Hinsen ENM)")
    ax.plot(x, c_m["betw_z_hinsen_lam5"].values, color="#d95f02", lw=1.6, label="Betweenness z (lambda=5 A)")
    ax.plot(x, c_m["betw_z_hinsen_lam100"].values, color="#1f78b4", lw=1.2, ls="--", label="Betweenness z (lambda=100 A, un-gated)")
    ax.plot(x, c_m["eig_z_hinsen_lam5"].values, color="#1b9e77", lw=1.3, alpha=0.85, label="Eigenvector z (lambda=5 A)")
    ax.axhline(2.0, color="#aa0000", ls=":", lw=0.9, label="z = 2.0 threshold")
    for r in CORE_RES:
        ax.axvline(r, color="#ffcccc", lw=3, alpha=0.5, zorder=0)
    ax.text(161, 3.75, "161", ha="center", fontsize=7, color="#880000", fontweight="bold")
    ax.text(178.5, 3.75, "180", ha="right", fontsize=7, color="#880000", fontweight="bold")
    ax.text(184.5, 3.75, "183", ha="left", fontsize=7, color="#880000", fontweight="bold")
    ax.text(210, 3.75, "210", ha="center", fontsize=7, color="#880000", fontweight="bold")
    ax.set_ylim(-1.5, 5.55)
    ax.set_xlabel("Human Mature-PrP Residue Number")
    ax.set_ylabel("Normalized RMSF / Centrality Z-score")
    ax.set_title("D. 13-Species Consensus Flexibility & Network Centralities")
    ax.legend(loc="upper center", frameon=True, ncol=2, fontsize=7.0)

    fig.suptitle("Figure 1. Structural Atlas & Reproduction of Soto et al. (2023) Native-State Dynamics", fontsize=12, fontweight="bold")
    add_provenance_footer(
        fig,
        "Provenance: Experimental structures (Panel A); Panels B & D: 13 WT mammalian NMR ensembles (res 125-227, unglycosylated, N-term truncated); Panel C: Experimental human 1QLZ NMR (20 conformers)."
    )
    fig.savefig(FIG / "fig1_atlas_and_soto2023_repro.png")
    plt.close(fig)


def make_fig2():
    rob = pd.read_csv(PROC / "robustness_top_residues.csv").sort_values("human_resnum")
    sens = pd.read_csv(PROC / "robustness_sensitivity.csv")
    comp = pd.read_csv(PROC / "variant_and_crystal_comparison.csv")
    bmrb = pd.read_csv(PROC / "bmrb_chemical_shift_profiles.csv")

    fig = plt.figure(figsize=(13.5, 10.2))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.28, top=0.92, bottom=0.07, left=0.06, right=0.97)

    # Panel A: Robustness across 3 formulations + LOSO min (31 WT mammalian NMR ensembles)
    ax = fig.add_subplot(gs[0, 0])
    x = rob["human_resnum"].values
    ax.plot(x, rob["mean_cfb_f1"], color="#1b9e77", lw=1.6, label="F1: CFB (-log|C|, lam=10 A)")
    ax.plot(x, rob["mean_cfb_f2_MI"], color="#7570b3", lw=1.3, label="F2: CFB (-log MI, lam=10 A)")
    ax.plot(x, rob["mean_cfb_f3_local"], color="#e7298a", lw=1.3, ls="-.", label="F3: CFB (Contact-gated, 1-|C|)")
    ax.plot(x, rob["loso_min_cfb_f1"], color="#1b9e77", lw=0.9, ls=":", label="F1 LOSO minimum")
    ax.axhline(1.0, color="#aa0000", ls="--", lw=0.8)
    for r in [161, 180, 183, 210, 214]:
        yval = float(rob.loc[rob["human_resnum"] == r, "mean_cfb_f1"].iloc[0])
        ax.scatter([r], [yval], color="#d95f02", s=28, zorder=5)
        ax.text(r, yval + 0.12, str(r), ha="center", fontsize=7.5, fontweight="bold", color="#b34400")
    ax.set_ylim(-2.6, 3.45)
    ax.set_xlabel("Human Mature-PrP Residue Number")
    ax.set_ylabel("Current-Flow Betweenness Z-score")
    ax.set_title("A. Multi-Formulation Robustness Panel (31 WT Mammalian NMR Ensembles)")
    ax.legend(loc="upper left", ncol=2, fontsize=6.7, frameon=True)

    # Panel B: Sensitivity Matrix on 1QLZ (CFB vs SPB across lambda and transforms)
    ax = fig.add_subplot(gs[0, 1])
    piv_cfb = sens.pivot(index="weight_transform", columns="lambda_A", values="core_mean_cfb_z")
    piv_spb = sens.pivot(index="weight_transform", columns="lambda_A", values="core_mean_spb_z")
    # Plot grouped lines vs lambda
    lams = sorted(sens["lambda_A"].unique())
    for wt, col in [("neglog_absC", "#1b9e77"), ("one_minus_absC", "#d95f02"), ("neglog_MI", "#7570b3")]:
        sub = sens[sens["weight_transform"] == wt].sort_values("lambda_A")
        ax.plot(sub["lambda_A"], sub["core_mean_cfb_z"], marker="o", color=col, lw=1.8, label=f"CFB: {wt}")
        ax.plot(sub["lambda_A"], sub["core_mean_spb_z"], marker="x", ls="--", color=col, lw=1.2, alpha=0.8, label=f"SPB: {wt}")
    ax.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(lams)
    ax.set_xticklabels([str(int(l)) for l in lams])
    ax.set_ylim(-1.45, 3.05)
    ax.set_xlabel("Locality Factor lambda (A, log scale)")
    ax.set_ylabel("Mean Core (161,180,183,210) Z-score")
    ax.set_title("B. Network Sensitivity: CFB Stability vs SPB Fragility (1QLZ)")
    ax.legend(loc="lower left", ncol=2, fontsize=6.7, frameon=True)

    # Panel C: Experimental Variants & Crystal Structures geometry
    ax = fig.add_subplot(gs[1, 0])
    cls_styles = {
        "NMR_WT_MAMMALS": ("#1b9e77", "o", "NMR WT Mammals"),
        "NMR_VARIANT": ("#d95f02", "^", "NMR Pathogenic/Prot. Variants"),
        "XRAY_APO": ("#386cb0", "s", "X-ray Apo"),
        "XRAY_FAB_NB_COMPLEX": ("#7570b3", "D", "X-ray Fab/Nb Complex"),
        "XRAY_LIGAND_COMPLEX": ("#e7298a", "P", "X-ray Ligand Complex"),
    }
    for cls, (col, mk, lbl) in cls_styles.items():
        sub = comp[comp["class"] == cls]
        if len(sub):
            ax.scatter(sub["t183_y162_dist"], sub["beta12_com_dist"], c=col, marker=mk, s=42, alpha=0.85, edgecolors="#222222", lw=0.5, label=lbl)
    ann_offsets = {
        "1QLZ": (-0.25, -0.58),
        "5YJ4": (0.04, 0.25),
        "2K1D": (0.05, 0.12),
        "7FHQ": (-0.42, -0.30),
        "2LV1": (-0.05, -0.45),
        "2LFT": (-0.32, 0.22),
        "1FKC": (0.28, -0.42),
        "6SV2": (0.18, 0.45),
    }
    for _, r in comp[comp["pdb_id"].isin(list(ann_offsets.keys()))].iterrows():
        dx, dy = ann_offsets[r["pdb_id"]]
        ax.annotate(
            f"{r['pdb_id']}({r['variant']})",
            xy=(r["t183_y162_dist"], r["beta12_com_dist"]),
            xytext=(r["t183_y162_dist"] + dx, r["beta12_com_dist"] + dy),
            fontsize=6.8, fontweight="bold",
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#444444"),
        )
    ax.set_xlabel("T183(OG1) - Y162(N) H-bond Distance (A)")
    ax.set_ylabel("beta1 - beta2 COM Distance (A)")
    ax.set_title("C. Core H-bond vs beta-Sheet Integrity Across 93 Experimental PDBs")
    ax.legend(loc="upper left", frameon=True, fontsize=7.0)

    # Panel D: BMRB Experimental Chemical Shift SSP comparison
    ax = fig.add_subplot(gs[1, 1])
    for var, col, ls in [("WT_M129", "#1b9e77", "-"), ("G127V", "#386cb0", "-"), ("D178N", "#d95f02", "--"), ("G131V", "#e7298a", "-."), ("V210I_pH7", "#7570b3", ":")]:
        sub = bmrb[(bmrb["variant"] == var) & (bmrb["human_resnum"].between(125, 227))].sort_values("human_resnum")
        ax.plot(sub["human_resnum"], sub["delta_Ca_Cb"], color=col, ls=ls, lw=1.2, alpha=0.85, label=f"BMRB {var}")
    ax.axhline(0.0, color="#444444", lw=0.7)
    ax.axvspan(128, 131, color="#eeeeee", alpha=0.8)
    ax.axvspan(161, 164, color="#eeeeee", alpha=0.8)
    ax.axvspan(190, 200, color="#fff3e0", alpha=0.6)
    ax.set_xlabel("Human Mature-PrP Residue Number")
    ax.set_ylabel("Secondary Chemical Shift (dCa - dCb, ppm)")
    ax.set_title("D. BMRB Experimental Backbone Propensity Across Human Variants")
    ax.legend(loc="lower right", frameon=True, ncol=2)

    fig.suptitle("Figure 2. Network Robustness Panel, Cross-Method Structure Comparison, and BMRB Shifts", fontsize=12, fontweight="bold")
    add_provenance_footer(
        fig,
        "Provenance: Experimental structures only (unglycosylated NMR/X-ray constructs, multi-species mapped to human P04156 125-227). Panel D: Experimental BMRB entries 36123, 36122, 15676, 50544, 18550."
    )
    fig.savefig(FIG / "fig2_robustness_panel.png")
    plt.close(fig)


def make_fig3():
    ts = pd.read_csv(PROC / "md_timeseries.csv")
    msum = pd.read_csv(PROC / "md_condition_summary.csv")
    conv = pd.read_csv(PROC / "md_convergence_diagnostics.csv")
    csval = pd.read_csv(PROC / "md_chemical_shift_validation.csv")

    fig = plt.figure(figsize=(14.0, 11.2))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.33, top=0.86, bottom=0.08, left=0.07, right=0.97)

    # Panel A: 430 K opening time-series for key dissection & pathogenic conditions
    ax = fig.add_subplot(gs[0, 0])
    ts385 = ts[ts["temp_K"] > 350.0]
    plot_conds = [
        ("WT_1QLZ", "#222222", "-", "WT 1QLZ (exp bare)"),
        ("T183A_modeled", "#d73027", "-", "T183A (modeled bare)"),
        ("T183S_modeled", "#fc8d59", "--", "T183S (modeled H-bond kept)"),
        ("N181Q_modeled", "#4575b4", "-.", "N181Q (modeled glycan-site)"),
        ("WT_Glyc_N181_N197", "#1b9e77", "-", "WT-Glyc N181+N197 (GLYCAM)"),
        ("G127V_exp_5YJ4", "#386cb0", ":", "G127V (exp 5YJ4)"),
    ]
    for cond, col, ls, lbl in plot_conds:
        sub = ts385[ts385["condition"] == cond]
        if not len(sub):
            continue
        grp = sub.groupby("time_ns")["beta12_contact_frac"].agg(["mean", "sem"])
        ax.plot(grp.index, grp["mean"], color=col, ls=ls, lw=1.7, label=lbl)
        ax.fill_between(grp.index, grp["mean"] - grp["sem"], grp["mean"] + grp["sem"], color=col, alpha=0.14)
    ax.set_xlabel("430 K Simulation Time (ns, 3 seeded replicas)")
    ax.set_ylabel("beta1 - beta2 Native Contact Fraction")
    ax.set_title("A. Early beta1-beta2 Disruption Kinetics at 430 K (Mean +/- SEM)")
    ax.legend(loc="lower left", frameon=True, fontsize=7.0)

    # Panel B: Bare vs Glycosylated / Dissection Comparison at 430 K
    ax = fig.add_subplot(gs[0, 1])
    s385 = msum[msum["temp_K"] > 350.0].set_index("condition")
    order_c = [
        "WT_1QLZ", "T183A_modeled", "T183S_modeled", "N181Q_modeled", "N197Q_modeled",
        "WT_Glyc_N181_only", "WT_Glyc_N181_N197", "WT_Nterm_AF_Glyc",
        "G127V_exp_5YJ4", "E200K_exp_1FKC", "D178N_exp_2K1D", "V210I_exp_2LV1",
    ]
    order_c = [c for c in order_c if c in s385.index]
    y_pos = np.arange(len(order_c))
    vals_b12 = s385.loc[order_c, "beta12_contact_frac_mean"].values
    err_b12 = s385.loc[order_c, "beta12_contact_frac_sem"].values
    vals_a1 = s385.loc[order_c, "alpha1_core_dist_A_mean"].values
    err_a1 = s385.loc[order_c, "alpha1_core_dist_A_sem"].values

    ax2 = ax.twiny()
    ax.barh(y_pos - 0.18, vals_b12, xerr=err_b12, height=0.34, color="#386cb0", alpha=0.85, label="beta1-beta2 Contact Frac")
    ax2.barh(y_pos + 0.18, vals_a1, xerr=err_a1, height=0.34, color="#d95f02", alpha=0.80, label="alpha1-Core Dist (A)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c.replace("_modeled", " (mod)").replace("_exp_", " (exp ") + (")" if "_exp_" in c else "") for c in order_c], fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlabel("beta1-beta2 Native Contact Fraction (blue)", color="#386cb0")
    ax2.set_xlabel("alpha1-to-Core COM Distance (A, orange)", color="#d95f02", labelpad=6)
    ax.set_title("B. 430 K Equilibrated Opening Coordinates", pad=28)
    ax2.spines["right"].set_visible(False)

    # Panel C: Route-Selection Phase Space (beta1-beta2 loss vs alpha1-core expansion vs loop23 SASA)
    ax = fig.add_subplot(gs[1, 0])
    wt_b12 = s385.loc["WT_1QLZ", "beta12_contact_frac_mean"]
    wt_a1 = s385.loc["WT_1QLZ", "alpha1_core_dist_A_mean"]
    lbl_map_c = {
        "WT_1QLZ": ("WT", 0.008, -0.11),
        "T183A_modeled": ("T183A", 0.008, 0.06),
        "T183S_modeled": ("T183S", -0.025, -0.14),
        "N181Q_modeled": ("N181Q", 0.012, -0.07),
        "N197Q_modeled": ("N197Q", 0.010, -0.06),
        "WT_Glyc_N181_only": ("WT+Glyc(N181)", 0.012, 0.04),
        "WT_Glyc_N181_N197": ("WT+Glyc(N181+197)", -0.045, 0.11),
        "WT_Nterm_AF_Glyc": ("WT+NT+Glyc(AF)", 0.012, 0.04),
        "G127V_exp_5YJ4": ("G127V", -0.032, 0.08),
        "E200K_exp_1FKC": ("E200K", -0.040, 0.06),
        "D178N_exp_2K1D": ("D178N", -0.040, -0.12),
        "V210I_exp_2LV1": ("V210I", 0.010, 0.09),
    }
    for c in order_c:
        r = s385.loc[c]
        dx = wt_b12 - r["beta12_contact_frac_mean"]  # beta loss relative to WT
        dy = r["alpha1_core_dist_A_mean"] - wt_a1    # alpha1 expansion relative to WT
        sz = max(35, r["loop23_sasa_bare_A2_mean"] * 1.4)
        col = "#1b9e77" if "Glyc" in c else ("#386cb0" if "G127V" in c else ("#d73027" if c in ("T183A_modeled", "D178N_exp_2K1D", "E200K_exp_1FKC", "V210I_exp_2LV1") else "#7570b3"))
        ax.scatter(dx, dy, s=sz, c=col, alpha=0.85, edgecolors="#111111", lw=0.7)
        txt, ox, oy = lbl_map_c.get(c, (c, 0.01, 0.05))
        ax.text(dx + ox, dy + oy, txt, fontsize=6.8, fontweight="bold")
    ax.set_xlim(-0.04, 0.38)
    ax.set_ylim(-0.85, 1.95)
    ax.axhline(0.0, color="#555555", ls=":", lw=0.8)
    ax.axvline(0.0, color="#555555", ls=":", lw=0.8)
    ax.set_xlabel("Delta beta1-beta2 Loss vs WT (WT - Variant)")
    ax.set_ylabel("Delta alpha1-to-Core Separation vs WT (A)")
    ax.set_title("C. Route-Selection Space (Marker Size = Bare a2-a3 Loop SASA)")

    # Panel D: Convergence (R-hat) & BMRB Chemical Shift Validation
    ax = fig.add_subplot(gs[1, 1])
    x_cs = np.arange(len(csval))
    bars = ax.bar(x_cs - 0.18, csval["spearman_rho_rmsf_vs_absSSP"].values, width=0.35, color="#1b9e77", edgecolor="#222222", label="310 K MD RMSF vs BMRB |dCa-dCb| (rho)")
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(x_cs)
    ax.set_xticklabels([f"{r['condition'].split('_')[0]}\n(BMRB)" for _, r in csval.iterrows()], fontsize=7.8)
    ax.set_ylabel("Spearman rho (Expected < 0)")
    ax.set_ylim(-0.75, 0.25)
    for b, (_, r) in zip(bars, csval.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, r["spearman_rho_rmsf_vs_absSSP"] - 0.05, f"{r['spearman_rho_rmsf_vs_absSSP']:.2f}", ha="center", va="top", fontsize=7.5, fontweight="bold")
    # Overlay convergence box stats
    med_rhat = conv["rhat"].median()
    frac_conv = (conv["rhat"] <= 1.15).mean() * 100.0
    ax.text(
        0.97, 0.94,
        f"MD Convergence (78 trajs, 7.02 ns):\nMedian Split R-hat = {med_rhat:.3f}\n{frac_conv:.1f}% CV-conditions R-hat <= 1.15",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF6F2", edgecolor="#1b9e77"),
    )
    ax.set_title("D. 310 K Simulation Validation vs BMRB Chemical Shifts & R-hat")

    fig.suptitle("Figure 3. Multi-Replica OpenMM Causal Perturbation & Glycan Dissection (310 K & 430 K)", fontsize=12, fontweight="bold")
    add_provenance_footer(
        fig,
        "Provenance: OpenMM 8.6.1 AMBER ff14SB + GLYCAM06j-1 + GBn2 (3 replicas x 0.18 ns/cond). Starting models labeled experimental NMR (1QLZ, 5YJ4, 1FKC, 2K1D, 2LV1) vs modeled variants/glycans vs AF-P04156-F1 scaffold. V180I held out."
    )
    fig.savefig(FIG / "fig3_causal_variant_glycan_md.png")
    plt.close(fig)


def make_fig4():
    ep = pd.read_csv(PROC / "endpoint_conversion_obligations.csv")
    res_ob = pd.read_csv(PROC / "endpoint_residue_obligations.csv")
    smat = pd.read_csv(PROC / "endpoint_strain_matrix.csv", index_col=0)

    fig = plt.figure(figsize=(14.4, 10.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.50, top=0.91, bottom=0.08, left=0.06, right=0.97)

    # Panel A: Interface-level native contact breakage across key strains
    ax = fig.add_subplot(gs[0, 0])
    key_ep = ["7LNA", "8EFU", "7TD6", "7QIG", "8A00", "9DMY", "9DMZ", "9U0V", "9U0X", "6LNI", "7DWV", "7UMQ", "6UUR"]
    sub = ep[ep["pdb_id"].isin(key_ep)].set_index("pdb_id").loc[[p for p in key_ep if p in ep["pdb_id"].values]]
    cols = ["frac_broken_beta1_beta2", "frac_broken_alpha1_to_core", "frac_broken_conserved_core", "frac_broken_alpha2_alpha3_packing"]
    lbls = ["beta1-beta2", "alpha1-to-core", "Conserved Core", "alpha2-alpha3"]
    x = np.arange(len(sub))
    w = 0.2
    for idx_c, (c, lbl, col) in enumerate(zip(cols, lbls, ["#386cb0", "#d95f02", "#7570b3", "#1b9e77"])):
        vals = sub[c].fillna(0.0).values
        ax.bar(x + (idx_c - 1.5) * w, vals, width=w, color=col, label=lbl, edgecolor="#222222", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(sub.index, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Fraction of Native 1QLZ Contacts Broken")
    ax.set_title("A. Strain-Specific Interface Remodeling Obligations")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)

    # Panel B: Residue-resolved obligation heatmap for representative strains
    ax = fig.add_subplot(gs[0, 1])
    rep_ids = ["7LNA", "8EFU", "7TD6", "8A00", "9DMZ", "9U0V", "6LNI", "7DWV", "7UMQ", "6UUR"]
    rep_ids = [r for r in rep_ids if r in res_ob["pdb_id"].unique()]
    piv = res_ob[res_ob["pdb_id"].isin(rep_ids)].pivot(index="pdb_id", columns="human_resnum", values="frac_broken").loc[rep_ids]
    # Mark out-of-fibril-core residues as NaN -> light gray
    in_core = res_ob[res_ob["pdb_id"].isin(rep_ids)].pivot(index="pdb_id", columns="human_resnum", values="in_fibril_core").loc[rep_ids]
    mat = piv.where(in_core == 1).values
    cmap = plt.cm.magma_r.copy()
    cmap.set_bad(color="#E6E9ED")
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(range(len(rep_ids)))
    ax.set_yticklabels(rep_ids, fontsize=8)
    xticks_pos = [0, 15, 35, 55, 75, 95]
    ax.set_xticks(xticks_pos)
    ax.set_xticklabels([str(125 + p) for p in xticks_pos])
    ax.set_xlabel("Human Mature-PrP Residue (Gray = Outside Fibril Core)")
    ax.set_title("B. Residue-Level Conversion Obligation Map (C179-C214 Persists)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Frac. Native Contacts Broken", fontsize=8)

    # Panel C: Strain similarity matrix (Jaccard of persisting native contacts)
    ax = fig.add_subplot(gs[1, 0])
    im2 = ax.imshow(smat.values, cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(smat)))
    ax.set_yticks(range(len(smat)))
    ax.set_xticklabels(smat.columns, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticklabels(smat.index, fontsize=6.5)
    ax.set_title("C. Persisting Native Contact Jaccard Similarity Across Full-Core Strains")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="Jaccard Similarity")

    # Panel D: Disjoint core span schematic (showing GSS F198S vs 6LNI vs ex vivo PIRIBS)
    ax = fig.add_subplot(gs[1, 1])
    span_list = [
        ("7LNA (263K, hamster ex vivo)", 95, 227, "#d95f02"),
        ("8EFU (a22L, mouse anchorless)", 95, 227, "#d95f02"),
        ("7TD6 (aRML, mouse anchorless)", 94, 231, "#d95f02"),
        ("9DMZ (CWD, glycosylated deer)", 88, 226, "#1b9e77"),
        ("6LNI (rec huPrP fibril)", 170, 229, "#7570b3"),
        ("7DWV (rec huPrP E196K fibril)", 175, 217, "#7570b3"),
        ("7UMQ (GSS F198S human brain)", 80, 141, "#386cb0"),
        ("6UUR (rec huPrP M129 fibril)", 106, 145, "#386cb0"),
    ]
    for idx_s, (lbl, s, e, col) in enumerate(span_list):
        ax.barh(idx_s, e - s, left=s, height=0.55, color=col, alpha=0.85, edgecolor="#222222", lw=0.6)
        ax.text(s - 2, idx_s, f"{s}-{e}", va="center", ha="right", fontsize=7)
    ax.axvspan(125, 227, color="#f0f0f0", alpha=0.5, zorder=0)
    for r in [161, 180, 183, 210]:
        ax.axvline(r, color="#cc0000", ls=":", lw=0.8)
    ax.set_yticks(range(len(span_list)))
    ax.set_yticklabels([x[0] for x in span_list], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(55, 240)
    ax.set_xlabel("Human Mature-PrP Sequence Span (Red lines = Core Gate 161,180,183,210)")
    ax.set_title("D. Disjoint Amyloid Core Spans Refute One Universal Conversion Movie")

    fig.suptitle("Figure 4. Strain-Specific Fibril Conversion Obligations vs Native Gate Contacts", fontsize=12, fontweight="bold")
    add_provenance_footer(
        fig,
        "Provenance: Experimental cryo-EM fibril structures (26 PDBs mapped to human P04156) compared against experimental 1QLZ NMR native contacts; 9DMZ includes experimental NAG densities."
    )
    fig.savefig(FIG / "fig4_endpoint_conversion_conflict.png")
    plt.close(fig)


def make_fig5():
    sdf = pd.read_csv(PROC / "pps_five_checks_summary.csv")
    with open(PROC / "pps_leash_verdict.json") as f:
        verdict = json.load(f)

    fig = plt.figure(figsize=(13.2, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28, top=0.90, bottom=0.09, left=0.07, right=0.97)

    # Panel A: Bridging fraction bare vs glycosylated
    ax = fig.add_subplot(gs[0, 0])
    poses = ["Pose1_a2end_a1b2", "Pose2_mida2_preb1", "Pose3_a3_b1a1"]
    plbls = ["Pose 1\n(a2-end/a1-b2)", "Pose 2\n(mid-a2/pre-b1)", "Pose 3\n(a3/b1-a1)"]
    groups = [
        ("1QLZ_human_bare_NMR", "PPS_CID92043424", "#1b9e77", "PPS on Bare 1QLZ (n=20)"),
        ("1B10_hamster_bare_NMR", "PPS_CID92043424", "#66c2a5", "PPS on Bare 1B10 (n=25)"),
        ("WT_Glyc_N181_N197_modeled", "PPS_CID92043424", "#d95f02", "PPS on Glyc WT (modeled)"),
        ("1QLZ_human_bare_NMR", "Monovalent_XylTrisulfate", "#7570b3", "Monovalent Xyl-Trisulfate (1QLZ)"),
    ]
    x = np.arange(len(poses))
    w = 0.2
    for idx_g, (tgt, lig, col, lbl) in enumerate(groups):
        vals = []
        for p in poses:
            m = sdf[(sdf["target"] == tgt) & (sdf["ligand"] == lig) & (sdf["pose"] == p)]
            vals.append(float(m["frac_bridging_both"].iloc[0]) if len(m) else 0.0)
        ax.bar(x + (idx_g - 1.5) * w, vals, width=w, color=col, edgecolor="#222222", lw=0.5, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Fraction of Conformers Bridged")
    ax.set_title("A. Two-Surface Ensemble Bridging: Bare vs Glycosylated PrPC")
    ax.legend(loc="upper right", frameon=True, fontsize=7.0)

    # Panel B: Electrostatic Score vs Glycan Clash/Repulsion
    ax = fig.add_subplot(gs[0, 1])
    sub_g = sdf[(sdf["target"] == "WT_Glyc_N181_N197_modeled") & (sdf["ligand"] == "PPS_CID92043424")].set_index("pose").loc[poses]
    sub_b = sdf[(sdf["target"] == "1QLZ_human_bare_NMR") & (sdf["ligand"] == "PPS_CID92043424")].set_index("pose").loc[poses]
    ax.bar(x - 0.18, sub_b["mean_total_score"], width=0.34, color="#1b9e77", edgecolor="#222222", label="Bare 1QLZ Score")
    ax.bar(x + 0.18, sub_g["mean_total_score"], width=0.34, color="#d95f02", edgecolor="#222222", label="N181/N197 Glycosylated Score")
    ax.axhline(0, color="#222222", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Composite Binding Score (More Negative = Favorable)")
    ax.set_title("B. N181/N197 Glycan Steric & Sialic Repulsion Disrupts PPS Poses")
    ax.legend(loc="upper left", frameon=True)

    # Panel C: ENM Leash Coupling Shift
    ax = fig.add_subplot(gs[1, 0])
    ls = verdict["enm_leash_shifts"]
    base_v = [ls[p]["base_a1_a3_dccm"] for p in poses]
    teth_v = [ls[p]["tether_a1_a3_dccm"] for p in poses]
    ax.bar(x - 0.18, base_v, width=0.34, color="#888888", edgecolor="#222222", label="Untethered 1QLZ a1-a3 DCCM")
    ax.bar(x + 0.18, teth_v, width=0.34, color="#386cb0", edgecolor="#222222", label="Bridged Tether (dk=+2.0) a1-a3 DCCM")
    ax.axhline(0, color="#222222", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("alpha1 - alpha3 Dynamic Cross-Correlation")
    ax.set_title("C. Cross-Site ENM Spring Tether Shows Negligible Shift (<= 0.0007)")
    ax.legend(loc="lower right", frameon=True)

    # Panel D: Five-Check Scorecard Table
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    checks = [
        ("1. Ensemble two-surface bridging (bare NMR)", "PASS" if verdict["check1_ensemble_two_surface_bridging"] else "FAIL"),
        ("2. Shifts core/subdomain ENM coupling", "PASS" if verdict["check2_shifts_core_coupling_coordinate"] else "FAIL"),
        ("3. Retained in N181/N197 glycan model", "PASS" if verdict["check3_retained_in_N181_N197_glycan_model"] else "FAIL"),
        ("4. Distinct from monovalent control", "PASS" if verdict["check4_distinct_from_monovalent_control"] else "FAIL"),
        ("5. Free of electrostatics/LLPS/strain confounds", "FAIL (Lorenzo 2025, Liu 2024)"),
    ]
    y0 = 0.85
    ax.text(0.02, 0.96, "D. Mandatory Five-Check Advancement Scorecard (PPS)", fontsize=10, fontweight="bold")
    for name, status in checks:
        col = "#1b9e77" if status == "PASS" else "#d73027"
        ax.text(0.03, y0, name, fontsize=8.5, va="center")
        ax.text(0.97, y0, status, fontsize=8.5, fontweight="bold", color=col, ha="right", va="center")
        y0 -= 0.15
    ax.text(
        0.5, 0.08,
        f"FINAL CLASSIFICATION: {verdict['classification'].upper()}\n(Never therapeutic on structural evidence alone)",
        ha="center", va="center", fontsize=9, fontweight="bold", color="#8c2d04",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3CD", edgecolor="#D95F02", lw=1.2),
    )

    fig.suptitle("Figure 5. Molecular-Leash Module: Pentosan Polysulfate (CID 92043424) Five-Check Audit", fontsize=12, fontweight="bold")
    add_provenance_footer(
        fig,
        "Provenance: PubChem CID 92043424 & RDKit ETKDGv3 controls docked across experimental 1QLZ (n=20) & 1B10 (n=25) NMR ensembles vs modeled GLYCAM N181/N197 glycosylated PrPC."
    )
    fig.savefig(FIG / "fig5_molecular_leash_pps.png")
    plt.close(fig)


def make_fig6():
    ctrl = pd.read_csv(PROC / "red_team_burial_controls.csv")
    nulls = pd.read_csv(PROC / "red_team_null_models.csv")
    t183 = pd.read_csv(PROC / "red_team_t183a_decomposition.csv")
    with open(PROC / "red_team_summary.json") as f:
        rt = json.load(f)

    fig = plt.figure(figsize=(13.8, 10.6))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28, top=0.91, bottom=0.11, left=0.07, right=0.97)

    # Panel A: Burial & Secondary-Structure Matched Controls
    ax = fig.add_subplot(gs[0, 0])
    core_c = ctrl[ctrl["group"] == "Core_2023"]
    bur_c = ctrl[ctrl["group"] == "Buried_SS_Control"]
    bp_data = [
        core_c["cf_betw_z_f1"].values, bur_c["cf_betw_z_f1"].values,
        core_c["sp_betw_z_f1"].values, bur_c["sp_betw_z_f1"].values,
    ]
    bp = ax.boxplot(bp_data, tick_labels=["Core\n(CFB)", "Buried Ctrl\n(CFB)", "Core\n(SPB)", "Buried Ctrl\n(SPB)"], patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#d95f02", "#999999", "#386cb0", "#cccccc"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.8)
    ols_cfb = rt["burial_and_dedup_audit"]["ols_partial_controls"]["cf_betw_z_f1"]
    ax.text(
        0.97, 0.96,
        f"Partial OLS (Burial+Deg+SS+Hydroph):\nControls-only R2 = {ols_cfb['r2_controls_only']:.2f}\n+Core_2023 R2 = {ols_cfb['r2_with_core']:.2f}\nCore beta = +{ols_cfb['beta_core_after_controls']:.2f} (t={ols_cfb['t_stat_core']:.2f})",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#888888"),
    )
    ax.set_ylim(-1.3, 5.05)
    ax.set_ylabel("Centrality Z-score (13-Species Deduplicated)")
    ax.set_title("A. Red-Team Control 1: Burial & SS-Matched Residues")

    # Panel B: Global-Mode Removal & Degree-Preserving Rewiring Null
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(len(nulls))
    cols = ["#1b9e77", "#66c2a5", "#a6dba0", "#386cb0", "#d73027"]
    bars = ax.bar(x, nulls["core_mean_cfb_z"], color=cols, edgecolor="#222222", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["All 303\nModes", "Drop\nModes 1-3", "Drop\nModes 1-6", "Static\nContact", "Degree Null\n(n=200)"], fontsize=7.5)
    ax.set_ylabel("Core Mean CFB Z-score (1QLZ)")
    ax.set_title("B. Red-Team Control 2: Mode Removal & Degree-Preserving Null")
    for b, v in zip(bars, nulls["core_mean_cfb_z"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=7.5, fontweight="bold")
    p_emp = rt["null_model_audit"]["empirical_p_vs_degree_null"]
    ax.text(0.96, 0.92, f"Empirical p vs rewired null = {p_emp:.4f}", transform=ax.transAxes, ha="right", fontsize=7.8, fontweight="bold", color="#8c2d04")

    # Panel C: T183A Decomposition (Bare Local H-bond/Packing vs N181 Glycan Loss)
    ax = fig.add_subplot(gs[1, 0])
    t183_sub = t183[t183["condition"] != "WT_1QLZ"].copy()
    xc = np.arange(len(t183_sub))
    w = 0.26
    ax.bar(xc - w, t183_sub["d_beta12_contact_frac"], width=w, color="#386cb0", label="Delta beta1-beta2 Frac")
    ax.bar(xc, t183_sub["d_alpha1_core_dist_A"] / 5.0, width=w, color="#d95f02", label="Delta alpha1-Core (A / 5)")
    ax.bar(xc + w, t183_sub["d_core_heavy_rmsd_A"] / 2.0, width=w, color="#7570b3", label="Delta Core RMSD (A / 2)")
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels([c.replace("_modeled", "").replace("WT_Glyc_", "Glyc_") for c in t183_sub["condition"]], rotation=25, ha="right", fontsize=7.5)
    ax.set_ylabel("Scaled Perturbation vs Bare WT (430 K)")
    ax.set_title("C. Red-Team T183A Dissection: H-bond/Packing vs Glycan Effects")
    ax.legend(loc="lower right", frameon=True, fontsize=7.0)

    # Panel D: Blinded Held-Out V180I Scorecard & Preregistered Model Support
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    ho_obs = rt["t183a_and_heldout"]["heldout_observed"]
    ho_pred = rt["t183a_and_heldout"]["heldout_prediction"]["predicted_directions"]
    ho_sc = rt["t183a_and_heldout"]["heldout_score"]
    ax.text(0.02, 0.96, f"D. Blinded Held-Out V180I Scorecard ({rt['t183a_and_heldout']['heldout_passed_count']})", fontsize=9.8, fontweight="bold")
    y = 0.85
    for k in ho_pred:
        ok = ho_sc[k]
        col = "#1b9e77" if ok else "#d73027"
        ax.text(0.02, y, f"{k}: pred={ho_pred[k]} | obs={ho_obs[k]:+.3f}", fontsize=7.4)
        ax.text(0.98, y, "PASS" if ok else "FAIL", fontsize=7.6, fontweight="bold", color=col, ha="right")
        y -= 0.105

    ax.text(
        0.5, 0.12,
        "Preregistered Model Support:\n"
        "1. Loop-first: Mixed (pH 4 FRET only)\n"
        "2. Beta-first: Mixed (thermal/bare CTD only)\n"
        "3. Context-selected-route: SUPPORTED across Atlas, MD, & Literature",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1b4332",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F5E9", edgecolor="#1b9e77", lw=1.0),
    )

    fig.suptitle("Figure 6. Mandatory Red-Team Falsification, Null Controls, and Blinded V180I Audit", fontsize=12, fontweight="bold")
    add_provenance_footer(
        fig,
        "Provenance: Independent Red-Team evaluation on 13-species deduplicated experimental NMR ensembles, 1QLZ contact rewirings, and OpenMM MD (bare/modeled vs GLYCAM, plus blinded held-out V180I)."
    )
    fig.savefig(FIG / "fig6_red_team_disagreement.png")
    plt.close(fig)


def main():
    make_fig1()
    print("Generated fig1_atlas_and_soto2023_repro.png", flush=True)
    make_fig2()
    print("Generated fig2_robustness_panel.png", flush=True)
    make_fig3()
    print("Generated fig3_causal_variant_glycan_md.png", flush=True)
    make_fig4()
    print("Generated fig4_endpoint_conversion_conflict.png", flush=True)
    make_fig5()
    print("Generated fig5_molecular_leash_pps.png", flush=True)
    make_fig6()
    print("Generated fig6_red_team_disagreement.png", flush=True)


if __name__ == "__main__":
    main()
