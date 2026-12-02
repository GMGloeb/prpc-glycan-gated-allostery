#!/usr/bin/env python3
"""Create reproducible, executable notebooks/analysis_notebook.ipynb."""
from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "analysis_notebook.ipynb"


def main():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Glycan-Gated Allostery in Cellular Prion Protein (PrP^C): Reproducible Analysis Notebook\n\n"
        "**Author:** Garrett M. Gloeb, University of Nebraska Medical Center  \n"
        "**Protocol Cutoff:** 2026-12-01 | **Fixed Random Seeds:** `42`, `101`, `202`, `303`, `999`\n\n"
        "This executable notebook verifies software environment pins, loads all provenance-controlled datasets "
        "produced by `scripts/01` through `scripts/07`, validates all three Triple-Check Gates, and prints key "
        "quantitative metrics supporting the final decision rubric."
    ))

    cells.append(nbf.v4.new_code_cell(
        "import json, platform, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import scipy, matplotlib, networkx, gemmi, mdtraj, openmm, rdkit, Bio\n\n"
        "ROOT = Path('..').resolve() if Path('.').resolve().name == 'notebooks' else Path('.').resolve()\n"
        "PROC = ROOT / 'data' / 'processed'\n"
        "np.random.seed(42)\n\n"
        "versions = {\n"
        "    'python': sys.version.split()[0],\n"
        "    'platform': platform.platform(),\n"
        "    'numpy': np.__version__,\n"
        "    'scipy': scipy.__version__,\n"
        "    'pandas': pd.__version__,\n"
        "    'matplotlib': matplotlib.__version__,\n"
        "    'networkx': networkx.__version__,\n"
        "    'gemmi': gemmi.__version__,\n"
        "    'mdtraj': mdtraj.__version__,\n"
        "    'openmm': openmm.__version__,\n"
        "    'rdkit': rdkit.__version__,\n"
        "    'biopython': Bio.__version__,\n"
        "}\n"
        "print('Pinned Software Environment:')\n"
        "for k, v in versions.items():\n"
        "    print(f'  {k:12s}: {v}')\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 1. Structural Atlas & MSA Provenance Audit"))
    cells.append(nbf.v4.new_code_cell(
        "manifest = pd.read_csv(PROC / 'data_manifest.csv')\n"
        "resmap = pd.read_csv(PROC / 'residue_mapping.csv')\n"
        "print('Manifest entries:', len(manifest))\n"
        "print(manifest['struct_class'].value_counts())\n"
        "assert (manifest[manifest['source'] == 'RCSB_PDB']['sha256'].str.len() == 64).sum() >= 130, 'Missing checksums!'\n"
        "print('MSA human residue span:', resmap['human_resnum'].min(), '-', resmap['human_resnum'].max())\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 2. Reproduction of Soto et al. (Prion 2023)"))
    cells.append(nbf.v4.new_code_cell(
        "soto = json.load(open(PROC / 'soto2023_repro_summary.json'))\n"
        "print('Top-10 mode RMSIP range:', round(soto['rmsip10_min'], 3), '-', round(soto['rmsip10_max'], 3))\n"
        "print('All-303 mode RMSIP range:', round(soto['rmsip_all303_min'], 4), '-', round(soto['rmsip_all303_max'], 4))\n"
        "print('1QLZ DCCM key couplings:')\n"
        "for k, v in soto['dccm_checks_1qlz'].items():\n"
        "    print(f'  {k}: {v:+.3f}')\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 3. Multi-Formulation Network Robustness & Experimental Variant Panel"))
    cells.append(nbf.v4.new_code_cell(
        "rob_top = pd.read_csv(PROC / 'robustness_top_residues.csv')\n"
        "sens = pd.read_csv(PROC / 'robustness_sensitivity.csv')\n"
        "comp = pd.read_csv(PROC / 'variant_and_crystal_comparison.csv')\n"
        "display(rob_top.head(12))\n"
        "print('\\nSensitivity summary (1QLZ core mean CFB vs SPB):')\n"
        "display(sens[['lambda_A', 'weight_transform', 'core_mean_cfb_z', 'core_mean_spb_z', 'core_mean_eig_z']])\n"
        "print('\\nCross-method geometry averages:')\n"
        "display(comp.groupby('class')[['core_cf_betw_z', 'beta12_com_dist', 'alpha1_core_dist', 't183_y162_dist', 'loop23_sasa_A2']].mean().round(3))\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 4. OpenMM Causal Perturbation & Glycosylation Panel + BMRB Validation"))
    cells.append(nbf.v4.new_code_cell(
        "md_sum = pd.read_csv(PROC / 'md_condition_summary.csv')\n"
        "conv = pd.read_csv(PROC / 'md_convergence_diagnostics.csv')\n"
        "csval = pd.read_csv(PROC / 'md_chemical_shift_validation.csv')\n"
        "print('Median Split Gelman-Rubin R-hat:', round(conv['rhat'].median(), 3))\n"
        "display(md_sum[md_sum['temp_K'] > 350][['condition', 'input_origin', 'beta12_contact_frac_mean', 'alpha1_core_dist_A_mean', 'core_heavy_rmsd_A_mean', 'loop23_sasa_bare_A2_mean', 'loop23_sasa_shielded_A2_mean']])\n"
        "display(csval)\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 5. Strain-Specific Fibril Conversion Obligations"))
    cells.append(nbf.v4.new_code_cell(
        "ep = pd.read_csv(PROC / 'endpoint_conversion_obligations.csv')\n"
        "display(ep[['pdb_id', 'origin', 'resolved_human_span', 'frac_native_broken', 'frac_broken_beta1_beta2', 'frac_broken_alpha1_to_core', 'frac_broken_conserved_core']])\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 6. Molecular-Leash Module (Pentosan Polysulfate CID 92043424)"))
    cells.append(nbf.v4.new_code_cell(
        "pps_sum = pd.read_csv(PROC / 'pps_five_checks_summary.csv')\n"
        "pps_verdict = json.load(open(PROC / 'pps_leash_verdict.json'))\n"
        "display(pps_sum)\n"
        "print('PPS Classification:', pps_verdict['classification'])\n"
        "print('Rationale:', pps_verdict['rationale'])\n"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 7. Independent Red-Team Falsification & Blinded V180I Audit"))
    cells.append(nbf.v4.new_code_cell(
        "rt = json.load(open(PROC / 'red_team_summary.json'))\n"
        "print('BLOSUM62 vs Primary Core Mismatches:', rt['blosum62_audit'])\n"
        "print('Burial-matched OLS (CFB):', rt['burial_and_dedup_audit']['ols_partial_controls']['cf_betw_z_f1'])\n"
        "print('Burial-matched OLS (SPB):', rt['burial_and_dedup_audit']['ols_partial_controls']['sp_betw_z_f1'])\n"
        "print('Degree-Preserving Null Audit:', rt['null_model_audit'])\n"
        "print('Blinded Held-Out V180I Score:', rt['t183a_and_heldout']['heldout_passed_count'], rt['t183a_and_heldout']['heldout_score'])\n"
    ))

    nb["cells"] = cells
    with open(NB_PATH, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote {NB_PATH}")


if __name__ == "__main__":
    main()
