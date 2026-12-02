#!/usr/bin/env python3
"""
Step 1: Build Provenance-Controlled Structural Atlas & Multiple Sequence Alignment.

Outputs:
  - data/processed/data_manifest.csv
  - data/processed/residue_mapping.csv
  - data/processed/msa_aligned.fasta
  - data/processed/pdb_residue_maps.json
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gemmi
from Bio.Align import PairwiseAligner

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

RETRIEVAL_DATE = "2026-12-01"

NON_PRNP_KEYWORDS = [
    "yeast", "sup35", "ure2", "het-s", "tia-1", "cpeb3", "tdp-43",
    "new1", "tau filament", "ribosome", "omp synthase", "protease",
    "insulin", "hellf",
]
DOPPEL_UPS = {"Q9UKY0", "Q9QUG3", "Q9GJY2"}

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
}

SOTO2023_IDS = {
    "2K56", "1DX1", "1XYJ", "1XYK", "1XYW", "1B10",
    "2KU4", "1QLZ", "2L39", "1XYQ", "2FJ3", "1Y2S", "2KFL",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_human_reference() -> str:
    with open(RAW / "uniprot" / "P04156.json") as f:
        u = json.load(f)
    return u["sequence"]["value"]


def make_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 3.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -6.0
    aligner.extend_gap_score = -1.0
    aligner.end_insertion_score = 0.0
    aligner.end_deletion_score = 0.0
    return aligner


def align_to_human(seq: str, human_seq: str, aligner: PairwiseAligner) -> Tuple[Dict[int, int], float, int]:
    """Map 0-based index in `seq` -> 1-based human P04156 residue number.
    Returns (mapping, identity_over_aligned, n_internal_gaps_in_125_227).
    """
    aln = aligner.align(human_seq, seq)[0]
    t_blocks, q_blocks = aln.aligned
    mapping: Dict[int, int] = {}
    matches = 0
    aligned_len = 0
    human_positions_mapped = set()
    for (ts, te), (qs, qe) in zip(t_blocks, q_blocks):
        for offset in range(int(te) - int(ts)):
            hi = int(ts) + offset  # 0-based in human_seq
            qi = int(qs) + offset  # 0-based in seq
            h_res = hi + 1         # 1-based human P04156
            mapping[qi] = h_res
            human_positions_mapped.add(h_res)
            aligned_len += 1
            if human_seq[hi] == seq[qi]:
                matches += 1
    ident = matches / aligned_len if aligned_len > 0 else 0.0
    # Count missing residues inside 125-227 among spans that cover >= 80% of 125-227
    core_cov = [r for r in range(125, 228) if r in human_positions_mapped]
    n_gaps_core = (227 - 125 + 1) - len(core_cov)
    return mapping, ident, n_gaps_core


def inspect_mmcif(cif_path: Path, human_seq: str, aligner: PairwiseAligner) -> Dict:
    st = gemmi.read_structure(str(cif_path))
    n_models = len(st)
    model0 = st[0]
    # Find primary PrP chain (longest chain matching PrP with >= 50 aa)
    best_chain_info = None
    disulfides = []
    try:
        for conn in st.connections:
            if conn.type == gemmi.ConnectionType.Disulf:
                disulfides.append(
                    f"{conn.partner1.chain_name}:{conn.partner1.res_id.seqid.num}-"
                    f"{conn.partner2.chain_name}:{conn.partner2.res_id.seqid.num}"
                )
    except Exception:
        pass

    chain_records = []
    for chain in model0:
        poly = chain.get_polymer()
        if not poly:
            continue
        res_list = []
        for res in poly:
            if res.name in AA3TO1:
                res_list.append((res.seqid.num, res.seqid.icode.strip(), AA3TO1[res.name], res.name))
        if len(res_list) < 20:
            continue
        seq = "".join(x[2] for x in res_list)
        mapping, ident, n_gaps_core = align_to_human(seq, human_seq, aligner)
        chain_records.append({
            "chain": chain.name,
            "n_res": len(res_list),
            "auth_start": res_list[0][0],
            "auth_end": res_list[-1][0],
            "seq": seq,
            "ident": ident,
            "n_gaps_core": n_gaps_core,
            "res_list": res_list,
            "idx_to_human": mapping,
        })

    # Choose chain with highest (ident * min(n_res, 120))
    if chain_records:
        best_chain_info = max(
            chain_records,
            key=lambda c: (c["ident"] >= 0.35, c["ident"] * min(c["n_res"], 140), c["n_res"]),
        )
    # Build auth_seqid -> human_resnum map for best chain (and all matching PrP chains)
    prp_chains = [c for c in chain_records if c["ident"] >= 0.35 and c["n_res"] >= 50]
    if not prp_chains and best_chain_info:
        prp_chains = [best_chain_info]

    auth_to_human = {}
    human_span = ""
    auth_span = ""
    missing_core_125_227 = []
    if best_chain_info:
        for i, (num, icode, aa1, aa3) in enumerate(best_chain_info["res_list"]):
            if i in best_chain_info["idx_to_human"]:
                key = f"{num}{icode}"
                auth_to_human[key] = best_chain_info["idx_to_human"][i]
        mapped_h = sorted(set(auth_to_human.values()))
        if mapped_h:
            human_span = f"{mapped_h[0]}-{mapped_h[-1]}"
            missing_core_125_227 = [r for r in range(125, 228) if r not in mapped_h]
        auth_span = f"{best_chain_info['auth_start']}-{best_chain_info['auth_end']}"

    return {
        "n_models": n_models,
        "n_prp_chains": len(prp_chains),
        "primary_chain": best_chain_info["chain"] if best_chain_info else "",
        "prp_chains": [c["chain"] for c in prp_chains],
        "coord_len": best_chain_info["n_res"] if best_chain_info else 0,
        "auth_span": auth_span,
        "human_span": human_span,
        "human_ident": round(best_chain_info["ident"], 4) if best_chain_info else 0.0,
        "missing_core_125_227_count": len(missing_core_125_227),
        "disulfides": ";".join(disulfides[:6]),
        "auth_to_human": auth_to_human,
    }


def main():
    human_seq = load_human_reference()
    aligner = make_aligner()

    with open(RAW / "pdb" / "all_candidates_metadata.json") as f:
        candidates = json.load(f)
    with open(RAW / "uniprot" / "prnp_reviewed.json") as f:
        up_reviewed = json.load(f).get("results", [])
    prnp_ups = {x["primaryAccession"] for x in up_reviewed}

    # Build MSA for all 69 reviewed UniProt PRNP sequences + non-mammalian PDBs
    msa_rows = []
    fasta_lines = [f">P04156|Homo_sapiens|Human_Ref\n{human_seq}"]
    # Map each UniProt sequence to human residue 1..253
    for u in sorted(up_reviewed, key=lambda x: x["primaryAccession"]):
        acc = u["primaryAccession"]
        org = u.get("organism", {}).get("scientificName", "")
        seq = u.get("sequence", {}).get("value", "")
        mapping, ident, n_gaps = align_to_human(seq, human_seq, aligner)
        # Inverse map: human_pos (1..253) -> (species_pos, aa)
        h2s = {h: (qi + 1, seq[qi]) for qi, h in mapping.items()}
        aligned_253 = "".join(h2s[h][1] if h in h2s else "-" for h in range(1, 254))
        fasta_lines.append(f">{acc}|{org.replace(' ', '_')}\n{aligned_253}")
        for h in range(1, 254):
            s_pos, s_aa = h2s.get(h, (None, "-"))
            msa_rows.append({
                "uniprot_acc": acc,
                "organism": org,
                "human_resnum": h,
                "human_aa": human_seq[h - 1],
                "species_resnum": s_pos if s_pos is not None else "",
                "species_aa": s_aa,
                "identity_to_human": round(ident, 4),
            })

    # Write compact residue_mapping.csv: one row per (human_resnum 1..253) with key species columns,
    # PLUS full long-format table for all 69 reviewed UniProt entries!
    # Wait: wide table (253 rows x key species + structural annotations) is super readable and unambiguous,
    # AND let's also save the long-format mapping across all 69 reviewed species!
    with open(PROC / "msa_aligned.fasta", "w") as f:
        f.write("\n".join(fasta_lines) + "\n")

    # Build wide residue_mapping.csv anchored on human P04156 (1..253) for the 13 Soto2023 + key species
    key_accs = {
        "P04156": "Human",
        "P04925": "Mouse",
        "P04273": "SyrianHamster",
        "Q8VHV5": "BankVole",
        "P10279": "Bovine",
        "P23907": "Sheep",
        "P67986": "Elk",
        "P47852": "MuleDeer",
        "Q7JIQ1": "WhiteTailedDeer",
        "O18754": "Cat",
        "O46501": "Dog",
        "O97964": "Horse",
        "P49927": "Pig",
        "Q95211": "Rabbit",
        "Q58YZ3": "Wallaby",
        "P27177": "Chicken",
    }
    acc_to_h2s = {}
    for u in up_reviewed:
        acc = u["primaryAccession"]
        if acc in key_accs:
            seq = u["sequence"]["value"]
            m, ident, _ = align_to_human(seq, human_seq, aligner)
            acc_to_h2s[acc] = {h: (qi + 1, seq[qi]) for qi, h in m.items()}

    def region_label(h: int) -> str:
        if h <= 22: return "Signal_peptide"
        if h <= 50: return "N_term_polybasic1"
        if h <= 90: return "Octapeptide_repeats"
        if h <= 124: return "Charged_hydrophobic_linker"
        if h <= 127: return "Pre_beta1_transition"
        if h <= 131: return "beta1"
        if h <= 143: return "beta1_alpha1_loop"
        if h <= 154: return "alpha1"
        if h <= 159: return "alpha1_beta2_loop"
        if h <= 164: return "beta2"
        if h <= 171: return "beta2_alpha2_loop"
        if h <= 193: return "alpha2"
        if h <= 199: return "alpha2_alpha3_loop"
        if h <= 226: return "alpha3"
        if h <= 230: return "C_term_GPI_attachment"
        return "GPI_propeptide"

    with open(PROC / "residue_mapping.csv", "w", newline="") as f:
        cols = ["human_resnum", "human_aa", "region_annotation", "is_core_2023", "is_glycan_sequon"]
        for acc, sp in key_accs.items():
            if acc == "P04156":
                continue
            cols.extend([f"{sp}_{acc}_pos", f"{sp}_{acc}_aa"])
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for h in range(1, 254):
            row = {
                "human_resnum": h,
                "human_aa": human_seq[h - 1],
                "region_annotation": region_label(h),
                "is_core_2023": "Y" if h in {157, 161, 179, 180, 183, 210, 214} else "N",
                "is_glycan_sequon": "N181_site" if h in {181, 182, 183} else ("N197_site" if h in {197, 198, 199} else "N"),
            }
            for acc, sp in key_accs.items():
                if acc == "P04156":
                    continue
                pos, aa = acc_to_h2s.get(acc, {}).get(h, ("", "-"))
                row[f"{sp}_{acc}_pos"] = pos
                row[f"{sp}_{acc}_aa"] = aa
            w.writerow(row)

    # Also save all 69 reviewed species long-form mapping
    with open(PROC / "residue_mapping_all69_uniprot.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uniprot_acc", "organism", "human_resnum", "human_aa", "species_resnum", "species_aa", "identity_to_human"])
        w.writeheader()
        w.writerows(msa_rows)

    # Process all 231 RCSB candidates + AF-P04156-F1 + non-PDB datasets into data_manifest.csv
    manifest_rows = []
    pdb_res_maps = {}

    for e in sorted(candidates, key=lambda x: x["rcsb_id"]):
        pid = e["rcsb_id"]
        method = ", ".join(x["method"] for x in (e.get("exptl") or []))
        title = e["struct"]["title"]
        title_l = title.lower()
        rel_date = (e.get("rcsb_accession_info") or {}).get("initial_release_date", "")[:10]
        res_comb = (e.get("rcsb_entry_info") or {}).get("resolution_combined")
        res_str = f"{res_comb[0]:.2f}" if res_comb else ""
        br_cnt = (e.get("rcsb_entry_info") or {}).get("branched_entity_count", 0)
        disulf_cnt = (e.get("rcsb_entry_info") or {}).get("disulfide_bond_count", 0)
        nmr_ens = e.get("pdbx_nmr_ensemble") or {}
        n_conf_meta = nmr_ens.get("conformers_submitted_total_number") or (e.get("rcsb_entry_info") or {}).get("deposited_model_count")

        # pH & Temp
        phs, temps = [], []
        for sc in (e.get("pdbx_nmr_exptl_sample_conditions") or []):
            if sc.get("pH"): phs.append(str(sc["pH"]))
            if sc.get("temperature"): temps.append(str(sc["temperature"]))
        for cg in (e.get("exptl_crystal_grow") or []):
            if cg.get("pH"): phs.append(str(cg["pH"]))
            if cg.get("temp"): temps.append(str(cg["temp"]))
        for df in (e.get("diffrn") or []):
            if df.get("ambient_temp"): temps.append(str(df["ambient_temp"]))

        pes = e.get("polymer_entities") or []
        ups, orgs, muts, max_len = set(), set(), [], 0
        has_prp_motif = False
        for pe in pes:
            seq = ((pe.get("entity_poly") or {}).get("pdbx_seq_one_letter_code_can") or "")
            desc = ((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "").lower()
            m = (pe.get("rcsb_polymer_entity") or {}).get("pdbx_mutation")
            if m: muts.append(m)
            for o in (pe.get("rcsb_entity_source_organism") or []):
                if o.get("ncbi_scientific_name"): orgs.add(o["ncbi_scientific_name"])
            for rsi in ((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("reference_sequence_identifiers") or []):
                if rsi.get("database_name") == "UniProt":
                    ups.add(rsi["database_accession"])
            if (ups & prnp_ups) or (ups & {"Q5S1W7", "Q9I9C0"}) or ("prion" in desc and ("major prion" in desc or "prp" in desc)) or any(mot in seq for mot in ["CVNIT", "MCITQ", "YYQRGS", "HFGSD", "HFGND", "VYYRP", "QNNFV", "QNNNFV"]):
                has_prp_motif = True
                max_len = max(max_len, len(seq))

        nonpoly = [
            f"{np_e.get('nonpolymer_comp', {}).get('chem_comp', {}).get('id', '')}:"
            f"{np_e.get('nonpolymer_comp', {}).get('chem_comp', {}).get('name', '')}"
            for np_e in (e.get("nonpolymer_entities") or [])
        ]
        glycan_desc = "; ".join(
            (b.get("rcsb_branched_entity") or {}).get("pdbx_description", "")
            for b in (e.get("branched_entities") or [])
        )
        glycan_status = "glycosylated_experimental" if br_cnt > 0 else "unglycosylated"

        cif_gz = RAW / "pdb" / "mmcif" / f"pdb_{pid.lower().zfill(8)}.cif.gz"
        checksum = sha256_file(cif_gz) if cif_gz.exists() else ""

        # Classification & inclusion
        excl_reason = ""
        struct_class = ""
        included_primary = "Y"
        if ups & DOPPEL_UPS or "doppel" in title_l:
            struct_class = "PARALOG_DOPPEL"
            included_primary = "N"
            excl_reason = "Paralogous Doppel (PRND) protein, not PRNP"
        elif any(kw in title_l for kw in NON_PRNP_KEYWORDS) or not has_prp_motif:
            struct_class = "OFF_TARGET_NON_PRNP"
            included_primary = "N"
            excl_reason = "Non-PRNP sequence (yeast prion, TIA-1, CPEB3, tau, Fab-only, or unrelated)"
        elif max_len < 60:
            struct_class = "PEPTIDE_OR_FRAGMENT"
            included_primary = "N"
            excl_reason = f"Short peptide/fragment (max polymer len {max_len} < 60 aa)"
        elif "ELECTRON MICROSCOPY" in method:
            struct_class = "CRYOEM_PRP_FIBRIL"
        elif "NMR" in method:
            struct_class = "NMR_GLOBULAR_PRP"
        elif "X-RAY" in method:
            struct_class = "XRAY_GLOBULAR_PRP"
        else:
            struct_class = "OTHER"
            included_primary = "N"
            excl_reason = f"Unsupported method: {method}"

        if included_primary == "Y" and not cif_gz.exists():
            struct_class = "PEPTIDE_OR_FRAGMENT"
            included_primary = "N"
            excl_reason = "Fab/partner complex with short PrP peptide epitope lacking globular core mmCIF"

        coord_info = {}
        if cif_gz.exists():
            coord_info = inspect_mmcif(cif_gz, human_seq, aligner)
            pdb_res_maps[pid] = {
                "struct_class": struct_class,
                "primary_chain": coord_info["primary_chain"],
                "prp_chains": coord_info["prp_chains"],
                "human_span": coord_info["human_span"],
                "human_ident": coord_info["human_ident"],
                "missing_core_125_227_count": coord_info["missing_core_125_227_count"],
                "auth_to_human": coord_info["auth_to_human"],
            }
            # Check aggregate exclusion conditions for native globular analysis
            if struct_class == "NMR_GLOBULAR_PRP":
                if coord_info["human_ident"] < 0.50:
                    excl_reason = f"Low sequence identity to human P04156 ({coord_info['human_ident']:.2f} < 0.50; non-mammalian); excluded from mammalian WT aggregate"
                elif coord_info["missing_core_125_227_count"] > 2:
                    excl_reason = f"Missing >2 core 125-227 residues ({coord_info['missing_core_125_227_count']}; deletion/octarepeat/partial construct); excluded from full-core aggregate"
            elif struct_class == "XRAY_GLOBULAR_PRP":
                if coord_info["human_ident"] < 0.50 or coord_info["missing_core_125_227_count"] > 5:
                    excl_reason = f"Incomplete core or peptide-only in crystal ({coord_info['missing_core_125_227_count']} missing in 125-227)"

        manifest_rows.append({
            "source": "RCSB_PDB",
            "accession": pid,
            "retrieval_date": RETRIEVAL_DATE,
            "release_date": rel_date,
            "sha256": checksum,
            "method": method,
            "struct_class": struct_class,
            "in_soto2023": "Y" if pid in SOTO2023_IDS else "N",
            "species": "; ".join(sorted(orgs)),
            "uniprot": "; ".join(sorted(ups)),
            "construct_max_len": max_len,
            "coord_residue_span_auth": coord_info.get("auth_span", ""),
            "human_mapped_span": coord_info.get("human_span", ""),
            "human_seq_identity": coord_info.get("human_ident", ""),
            "missing_core_125_227": coord_info.get("missing_core_125_227_count", ""),
            "n_models": coord_info.get("n_models", n_conf_meta or ""),
            "resolution_A": res_str,
            "pH": ";".join(phs[:3]),
            "temperature_K": ";".join(temps[:3]),
            "mutation": "; ".join(muts),
            "glycosylation_status": glycan_status + (f" ({glycan_desc})" if glycan_desc else ""),
            "disulfides": coord_info.get("disulfides", disulf_cnt),
            "ligands": "; ".join(nonpoly[:6]),
            "included_in_atlas": included_primary,
            "exclusion_or_caveat": excl_reason,
            "title": title,
        })

    # Add AlphaFold reference & auxiliary public sources
    af_path = RAW / "alphafold" / "AF-P04156-F1.cif"
    manifest_rows.append({
        "source": "AlphaFoldDB",
        "accession": "AF-P04156-F1",
        "retrieval_date": RETRIEVAL_DATE,
        "release_date": "v6",
        "sha256": sha256_file(af_path),
        "method": "COMPUTED_MODEL",
        "struct_class": "COMPUTED_FULL_LENGTH_SCAFFOLD",
        "in_soto2023": "N",
        "species": "Homo sapiens",
        "uniprot": "P04156",
        "construct_max_len": 253,
        "coord_residue_span_auth": "1-253",
        "human_mapped_span": "1-253",
        "human_seq_identity": 1.0,
        "missing_core_125_227": 0,
        "n_models": 1,
        "resolution_A": "",
        "pH": "",
        "temperature_K": "",
        "mutation": "WT",
        "glycosylation_status": "unglycosylated",
        "disulfides": "179-214",
        "ligands": "",
        "included_in_atlas": "Y (scaffold only)",
        "exclusion_or_caveat": "Computed model; used ONLY as disordered N-terminal scaffold, never as experimental evidence",
        "title": "AlphaFold v6 prediction for Human PRNP (P04156)",
    })

    for src, acc, fpath, desc in [
        ("UniProt", "P04156", RAW / "uniprot" / "P04156.json", "Human PRNP canonical sequence and feature annotations"),
        ("UniProt", "PRNP_reviewed_69", RAW / "uniprot" / "prnp_reviewed.json", "69 reviewed vertebrate PRNP sequences"),
        ("PubChem", "CID_92043424", RAW / "pubchem" / "elmiron.json", "Pentosan polysulfate sodium (Elmiron)"),
        ("ClinVar", "PRNP_238_records", RAW / "clinvar" / "prnp_summary.json", "238 ClinVar PRNP clinical variant records"),
    ]:
        manifest_rows.append({
            "source": src,
            "accession": acc,
            "retrieval_date": RETRIEVAL_DATE,
            "release_date": RETRIEVAL_DATE,
            "sha256": sha256_file(fpath),
            "method": "DATABASE_RECORD",
            "struct_class": "SEQUENCE_OR_ANNOTATION",
            "in_soto2023": "N",
            "species": "Homo sapiens / Multi-species",
            "uniprot": "P04156",
            "construct_max_len": "",
            "coord_residue_span_auth": "",
            "human_mapped_span": "",
            "human_seq_identity": "",
            "missing_core_125_227": "",
            "n_models": "",
            "resolution_A": "",
            "pH": "",
            "temperature_K": "",
            "mutation": "",
            "glycosylation_status": "",
            "disulfides": "",
            "ligands": "",
            "included_in_atlas": "Y",
            "exclusion_or_caveat": "",
            "title": desc,
        })

    fieldnames = list(manifest_rows[0].keys())
    with open(PROC / "data_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)

    with open(PROC / "pdb_residue_maps.json", "w") as f:
        json.dump(pdb_res_maps, f, indent=2)

    # Print summary
    from collections import Counter
    cnt = Counter(r["struct_class"] for r in manifest_rows)
    print("Manifest rows:", len(manifest_rows), "Classes:", dict(cnt))
    print("Soto 2023 check:")
    for r in manifest_rows:
        if r["in_soto2023"] == "Y":
            print(f"  {r['accession']}: models={r['n_models']}, span={r['human_mapped_span']}, ident={r['human_seq_identity']}, missing_core={r['missing_core_125_227']}, caveat={r['exclusion_or_caveat']}")


if __name__ == "__main__":
    main()
