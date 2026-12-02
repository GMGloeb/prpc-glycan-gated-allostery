# Glycan-Gated Allostery in PrP^C: Public-Data-First Computational Audit

**Author:** Garrett M. Gloeb, University of Nebraska Medical Center  
**Evidence Cutoff:** December 1, 2026  

## Overview
This repository implements a reproducible, public-data-first computational study testing whether the conserved C-terminal hydrophobic core of the cellular prion protein (PrP^C: Val161, Val180, Thr183, Val210, Cys179–Cys214) acts as a context-gated allosteric kinetic switch that redistributes early unfolding routes rather than uniformly destabilizing the native fold.

The workflow:
1. **Structural Atlas & MSA (`scripts/01_build_atlas_and_msa.py`)**: Queries RCSB PDB, UniProt (`P04156` + 69 reviewed `PRNP` orthologs), ClinVar/dbSNP, BMRB, PubChem (`CID 92043424`), and AlphaFold DB (`AF-P04156-F1`, scaffold only), generating SHA256-verified manifests (`data/processed/data_manifest.csv`) and human-anchored residue mappings (`data/processed/residue_mapping.csv`).
2. **Replication of Soto et al. (2023) (`scripts/02_reproduce_soto2023.py`)**: Reproduces the 13-species NMR ENM analysis (`125–227`) and reconciles mode-count RMSIP and contact-gating vs locality-factor discrepancies.
3. **Robustness Panel & BMRB Integration (`scripts/03_robustness_panel_and_variants.py`)**: Evaluates 31 WT mammalian NMR ensembles, 63 variant/X-ray/non-mammalian structures, conformer bootstraps, leave-one-species-out resampling, sensitivity sweeps, and 11 BMRB chemical shift entries.
4. **Causal Variant & GLYCAM Glycosylation MD (`scripts/04_causal_panel_and_openmm_md.py`)**: Multi-replica OpenMM (AMBER ff14SB + GLYCAM06j-1 + GBn2) simulations across `WT`, `T183A`, `T183S`, `N181Q`, `N197Q`, `WT_Glyc (N181/N197 Sial-Gal-GlcNAc)`, `G127V`, `E200K`, `D178N`, `V210I`, `WT_Nterm_AF_Glyc`, and blinded held-out `V180I`.
5. **Fibril Conversion Obligations (`scripts/05_endpoint_conversion_obligations.py`)**: Residue-level native contact remodeling maps across 26 experimental cryo-EM PrP fibril structures (`7LNA`, `8EFU`, `7TD6`, `7QIG`, `8A00`, `9DMY`, `9DMZ`, `7UMQ`, `6UUR`, `6LNI`, `9U0V`–`9U13`, etc.).
6. **Molecular-Leash Module (`scripts/06_molecular_leash_pps.py`)**: Ensemble evaluation of Pentosan Polysulfate (`CID 92043424`) vs monovalent controls across bare and N181/N197 glycosylated PrP^C.
7. **Independent Red-Team Falsification (`scripts/07_red_team_falsification.py`)**: Burial/SASA-matched controls, partial OLS regression, Maslov-Sneppen degree-preserving null rewirings, global-mode removal, T183A decomposition, and blinded `V180I` scoring.

## Reproducibility
```bash
uv sync --python 3.12
.venv/bin/python scripts/00_fetch_raw_pdb.py
.venv/bin/python scripts/01_build_atlas_and_msa.py
.venv/bin/python scripts/02_reproduce_soto2023.py
.venv/bin/python scripts/03_robustness_panel_and_variants.py
.venv/bin/python scripts/04_causal_panel_and_openmm_md.py
.venv/bin/python scripts/05_endpoint_conversion_obligations.py
.venv/bin/python scripts/06_molecular_leash_pps.py
.venv/bin/python scripts/07_red_team_falsification.py
.venv/bin/python scripts/08_generate_figures.py
```

## Key Deliverables
- `manuscript/Gloeb_PrPC_Glycan_Gated_Allostery_2026.pdf`: Typeset full manuscript
- `reports/research_report.md`, `reports/red_team_report.md`, `reports/audit_log.md`
- `notebooks/analysis_notebook.ipynb`: Executed verification notebook
- `data/processed/`: `data_manifest.csv`, `residue_mapping.csv`, `literature_evidence_table.csv`, and all analysis tables
- `figures/`: Six multi-panel provenance-labeled figures
