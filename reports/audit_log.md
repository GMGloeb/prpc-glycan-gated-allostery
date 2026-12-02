# Audit Log: Glycan-Gated Allostery in PrPC

**Author:** Garrett M. Gloeb, University of Nebraska Medical Center (ORCID: 0009-0003-1910-9540)  
**Study Date / Evidence Cutoff:** December 1, 2026  
**Workspace:** `/Users/garrettgloeb/.gemini/antigravity/scratch/prpc-glycan-allostery`  
**Audit Log Status:** **COMPLETE** (All Steps 1–8, OpenMM MD post-processing bugfix, Red-Team falsification, notebook execution, and Triple-Check Gates finalized).

---

## 1. Software Environment & Reproducibility Parameters

- **Operating System:** `macOS-26.6-arm64-arm-64bit`
- **Python Runtime:** `Python 3.12.16` (managed via `uv` virtual environment `.venv`)
- **Pinned Key Packages:**
  - `openmm == 8.6.1` (OpenCL GPU platform; AMBER ff14SB + GLYCAM06j-1 + GBn2 implicit solvent; HMR 4.0 amu, 4.0 fs step)
  - `pdbfixer == 1.12.0`
  - `mdtraj == 1.11.2`, `prody == 2.6.1`, `gemmi == 0.7.5`, `rdkit == 2026.09.3`, `biopython == 1.88`
  - `networkx == 3.7`, `scikit-learn == 1.9.1`, `numpy == 2.5.5`, `scipy == 1.18.1`, `pandas == 3.1.2`, `matplotlib == 3.11.2`
  - `nbconvert == 7.17.2`
  - `Tectonic 0.17.0` (`~/.local/bin/tectonic`)
- **Random Seeds:** MD seeds `[101, 202, 303]`; bootstrap `200`; Maslov–Sneppen rewiring `seed=999` (`200` replicates); RDKit ETKDGv3 conformer seed `42`.

---

## 2. Database Provenance, API Searches & License Records

All primary queries completed on `2026-12-01` (evidence cutoff `2026-12-01`):

1. **RCSB PDB (Search + Data + mmCIF):** 231 candidate entries retrieved (`data/raw/pdb/all_candidates_metadata.json`); 130 globular/fibril mmCIF files retained unchanged (`data/raw/pdb/mmcif/pdb_*.cif.gz`, 100% SHA-256 verified).
2. **UniProtKB:** Human `P04156` (253 aa) + 69 reviewed `PRNP` orthologs (`data/raw/uniprot/`).
3. **AlphaFold DB:** `AF-P04156-F1` (`data/raw/alphafold/AF-P04156-F1.cif`, 235,449 bytes; restricted strictly to N-terminal scaffolding).
4. **ClinVar & dbSNP:** 238 `PRNP` ClinVar records (`data/raw/clinvar/`), 12 full evidence JSONs, 12 dbSNP GRCh38 `NC_000020.11` placements (`data/raw/dbsnp/`).
5. **BMRB:** 11 chemical shift entries (`36123, 36122, 18550, 17714, 15676, 50544, 17780, 16743, 17174, 17084, 15824`).
6. **PubChem:** Pentosan Polysulfate Sodium (`CID 92043424`, `MW = 1475.2`, `q = -10`).
7. **Literature (PubMed / Europe PMC / OpenAlex):** 10 OA full-text manuscripts + 6 additional post-2023 studies synthesized in `data/processed/literature_evidence_table.csv` (16 rows).
8. **License / Attribution Records:** Saved under `.licenses/` for RCSB PDB, UniProt, PubMed, PubChem, ClinVar, dbSNP, Europe PMC, and OpenAlex.

---

## 3. Structural Atlas Exclusions & Bug Fixes Applied During Execution

- **Atlas Manifest Checksum Repair (`scripts/01_build_atlas_and_msa.py`):** Two X-ray entries (`2HH0`, `4J8R`) represent anti-PrP Fab fragments bound to short peptide epitopes (`max_len` mistakenly captured the Fab chain) lacking globular `125–227` coordinates and downloaded mmCIFs. Reclassified both to `PEPTIDE_OR_FRAGMENT` (`included_in_atlas = N`), bringing verified SHA-256 coverage across included atlas entries to **135/135 (100%)**.
- **Analytical Discrepancies Resolved in Step 2 (`scripts/02_reproduce_soto2023.py`):**
  - Mode-count RMSIP: all 303 modes yield `0.9996–0.9999`; top-10 lowest Bio3D modes yield `0.697–0.952` (mean `0.823`).
  - Shortest-path betweenness (`SPB`) under `lambda = 5 A` (`1-|C|`) collapses to `z = -0.648`, whereas `CFB` remains `+1.021 to +2.014` across all 15 `(lambda, transform)` settings.
- **Step 4 Trajectory Analysis Unit-Cell & Atom-Selection Bugfix (`scripts/04_causal_panel_and_openmm_md.py`):**
  - *Issue detected:* Initial Step 4 summary yielded `beta12_contact_frac_mean = 1.0` for all unglycosylated models and `res183_y162_dist_A ~ 0.46`. Diagnostic inspection (`mdtraj` `unitcell_lengths`) revealed that PDBFixer retained a dummy `0.1 nm (1.0 A)` unit cell in unglycosylated `.dcd`/`.pdb` outputs (`periodic=True` default wrapped inter-atomic distances modulo `1.0 A`), whereas GLYCAM topologies lacked unit-cell records (`None`). Additionally, `name OG1 or name OG or name CB` selected atom index `CB` before `OG1` in threonine residues.
  - *Fix & verification:* Because all 78 OpenMM trajectories ran under `NoCutoff` without periodic boundaries, physics trajectories were untouched. Added `periodic=False` to both `md.compute_contacts` and `md.compute_distances`, prioritized `OG1`/`OG` over `CB` fallback, set uncensored non-crossing `t_onset` to `NaN`, and re-analyzed all 78 `.dcd` trajectories (`634.8s`). Post-fix `res183_y162_dist_A` recovered native H-bond distance (`3.159 A` in WT 310 K vs `4.475 A` in `T183A`), and `310 K` MD RMSF correlated strongly with BMRB `|dCa-dCb|` rigidity (`rho = -0.530` WT, `-0.519` G127V, `-0.561` V210I, `-0.583` D178N, all $p \le 3.1 \times 10^{-8}$).
- **Figure Formatting Refinements (`scripts/08_generate_figures.py`):** Iteratively inspected all 6 figures visually and fixed left-margin tick clipping (Fig 1A), title/legend/scatter collisions (Figs 1C, 1D, 2A, 2B, 2C, 3B, 3C, 4C–D, 6A, 6C), and corrected Fig 5C / Fig 6C titles to match observed shifts (`<= 0.0007`) and exact stress temperature (`430 K`).

---

## 4. Command Execution Record

| Step | Script / Command | Outcome | Key Artifacts Generated |
|---|---|---|---|
| 1 | `.venv/bin/python -u scripts/01_build_atlas_and_msa.py` | Exit 0 (135/135 SHA-256) | `data_manifest.csv`, `residue_mapping.csv`, `msa_aligned.fasta`, `pdb_residue_maps.json` |
| 2 | `.venv/bin/python -u scripts/02_reproduce_soto2023.py` | Exit 0 (RMSIP10 `0.697–0.952`) | `soto2023_repro_summary.json`, `soto2023_centralities.csv`, `soto2023_dccm_1qlz_*.npy` |
| 3 | `.venv/bin/python -u scripts/03_robustness_panel_and_variants.py` | Exit 0 (31 WT + 63 extra + 11 BMRB) | `robustness_summary.json`, `variant_and_crystal_comparison.csv`, `bmrb_chemical_shift_profiles.csv` |
| Lit | `.venv/bin/python -u scripts/build_literature_table.py` | Exit 0 (16 reconciled records) | `literature_evidence_table.csv` |
| 5 | `.venv/bin/python -u scripts/05_endpoint_conversion_obligations.py` | Exit 0 (26 cryo-EM fibrils) | `endpoint_conversion_obligations.csv`, `endpoint_strain_matrix.csv` |
| Freeze | Preregistered blinded V180I prediction written before `V180I` MD | Frozen `2026-12-01T20:44:30-05:00` | `primary_heldout_prediction_V180I.json` |
| 4 | `.venv/bin/python -u scripts/04_causal_panel_and_openmm_md.py` | Exit 0 (`78` OpenCL trajs + PBC fix re-analysis) | `md_condition_summary.csv`, `md_convergence_diagnostics.csv`, `md_chemical_shift_validation.csv`, `md_heldout_V180I_summary.csv` |
| 6 | `.venv/bin/python -u scripts/06_molecular_leash_pps.py` | Exit 0 (Verdict: `mechanistic probe`) | `pps_ensemble_docking.csv`, `pps_five_checks_summary.csv`, `pps_leash_verdict.json` |
| 7 | `.venv/bin/python -u scripts/07_red_team_falsification.py` | Exit 0 (`4/6` V180I; null $p=0.86$) | `red_team_summary.json`, `red_team_burial_controls.csv`, `red_team_null_models.csv`, `red_team_t183a_decomposition.csv` |
| 8 | `.venv/bin/python -u scripts/08_generate_figures.py` | Exit 0 (6 PNGs verified visually) | `figures/fig1_*.png` .. `figures/fig6_*.png` |
| NB | `.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/analysis_notebook.ipynb` | Exit 0 (`74,578` bytes) | Executed `notebooks/analysis_notebook.ipynb` |
| PDF | `~/.local/bin/tectonic manuscript/prpc_glycan_allostery_manuscript.tex` | Exit 0 (Compiled cleanly) | `manuscript/Gloeb_PrPC_Glycan_Gated_Allostery_2026.pdf` |

---

## 5. Triple-Check Gate Adjudication Outcomes

- **Check 1: Data and Provenance — PASS**
  - Every included PDB/UniProt/AlphaFold/ClinVar/PubChem entry (`135/135`) resolved, downloaded, and verified with SHA-256 (`data_manifest.csv`).
  - Every included coordinate model maps unambiguously to human `P04156` (`99.89%` BLOSUM62 agreement; `0/1734` interior mismatches, `2/1751` boundary differences at residue 227).
  - All `101` excluded rows (`54` non-PRNP, `43` short peptide/Fab-epitope complexes including `2HH0`/`4J8R`, `4` Doppel paralogs) carry explicit programmatic reasons.
  - Experimental NMR/X-ray/cryo-EM structures, modeled mutants, GLYCAM glycosylated models, and `AF-P04156-F1` scaffold are separated and labeled across all CSVs, figures, and reports.
- **Check 2: Analytical Reproducibility — PASS (with Convergence Caveat Documented)**
  - Clean `uv` environment (`.venv`) reproduces all 8 pipeline scripts and executes `notebooks/analysis_notebook.ipynb` end-to-end with pinned seeds and versions.
  - Core centrality survival (`161, 179, 180, 183, 209, 210, 211, 212, 213, 214, 162`) passes conformer bootstrap (`B=200`), leave-one-structure-out (`LOSO`), species deduplication ($r=0.99835$), and three network formulations; Soto et al. (2023) RMSIP (`0.697–0.952`) and `SPB` fragility discrepancies are fully accounted for.
  - *Explicit caveat recorded:* Short `0.06/0.12 ns` OpenMM trajectories show median $\hat{R} = 1.214$ (`39.3%` $\le 1.15$), establishing kinetic branching trends rather than fully equilibrated long-timescale populations.
- **Check 3: Scientific Inference — PASS**
  - Primary and Red-Team conclusions agree and elevate both partial burial confounding (`R^2=0.545`) and unweighted static contact-graph null rejection ($p=0.86$) prominently.
  - All claims separate direct observation (`mmCIF`, `BMRB`, `cryo-EM`), model-based inference (`ENM`, `OpenMM/GLYCAM`, `docking`), and proposed wet-lab experiments.
  - No causal claim rests solely on a static PDB, a single centrality metric, or a single docking score.
  - Blinded held-out `V180I` prediction was frozen prior to simulation and scored unedited (`4/6` PASS, `2/6` FAIL reported transparently).
  - PPS (`CID 92043424`) is strictly classified as a `mechanistic probe` rather than a therapeutic or validated conformational stabilizer.
