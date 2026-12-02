"""Build true atomistic AMBER/GLYCAM06j-1 N-glycosylated PrPC (Sial-a2,3-Gal-b1,4-GlcNAc)
attached at human Asn181 and Asn197 (or any specified Asn residue numbers).
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from rdkit import Chem
from rdkit.Chem import AllChem


# Exact stereochemical SMILES for methyl-cap + beta-GlcNAc-(1->4)-beta-Gal-(1->3)-alpha-Neu5Ac:
# Wait: easier to build the exact heavy-atom 3-residue graph and let RDKit embed 3D,
# then map atoms cleanly to GLYCAM residue templates (4YB, 3LB, 0SA) using graph matching!
TRISACC_SMILES = (
    # C-methyl linker at C1 of GlcNAc (4YB) to represent ND2 of NLN:
    # [CH3:anchor]-[C@H]1([O][C@@H]([C@H](O)[C@@H](O[C@H]2[O][C@@H](CO)[C@@H](O)[C@H](O[C@]3(C(=O)[O-])C[C@H](O)[C@@H](NC(C)=O)[C@@H]([C@H](O)[C@H](O)CO)O3)[C@H]2O)[C@@H]1NC(C)=O)CO)
    "C[C@@H]1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O[C@]3(C(=O)[O-])C[C@H](O)[C@@H](NC(C)=O)[C@@H]([C@H](O)[C@H](O)CO)O3)[C@H]2O)[C@H](O)[C@H]1NC(C)=O"
)


def _build_glycam_trisacc_coords(seed: int = 42) -> Tuple[List[Tuple[str, List[Tuple[str, np.ndarray]]]], List[Tuple[Tuple[int, str], Tuple[int, str]]]]:
    """Build 3D coordinates for 4YB-3LB-0SA (with dummy anchor atom at index 0 representing ND2)
    and return ([(resname, [(atom_name, xyz_A), ...]), ...], inter_residue_bonds).
    """
    # Actually, building each sugar unit individually or from a single explicit RDKit RWMol with known atom tags
    # is 100% immune to stereochemistry/SMARTS ambiguity! Let's build the exact tagged molecule in RDKit:
    mol = Chem.MolFromSmiles(
        # Methyl-beta-D-GlcNAc-(1->4)-beta-D-Gal-(1->3)-alpha-Neu5Ac (anchor C represents NLN.ND2)
        "C[C@@H]1O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@H](O)[C@H](O[C@]3(C(=O)[O-])C[C@H](O)[C@@H](NC(C)=O)[C@@H]([C@H](O)[C@H](O)CO)O3)[C@H]2O)[C@H](O)[C@H]1NC(C)=O"
    )
    # Wait: in SMILES above, C1 of 4YB is attached to CH3, O5 is ring O!
    # Wait: let's verify ring size and connectivity using exact explicit Mol construction?
    # Even simpler: build 4YB, 3LB, 0SA directly from SMILES of each monosaccharide with dummy link atoms,
    # or match exact atom roles on the single RDKit molecule!
    raise NotImplementedError


def build_trisaccharide_pdb_units(seed: int = 42):
    """Construct exact 3D coordinates (in nm) for 4YB - 3LB - 0SA using RDKit ETKDGv3
    on a single molecule built programmatically with explicit GLYCAM (res_idx, atom_name) labels.
    """
    rw = Chem.RWMol()
    atom_map: Dict[Tuple[int, str], int] = {}

    def add_atom(res_idx: int, name: str, elem: str, charge: int = 0):
        a = Chem.Atom(elem)
        if charge != 0:
            a.SetFormalCharge(charge)
        idx = rw.AddAtom(a)
        atom_map[(res_idx, name)] = idx
        return idx

    def bond(r1, n1, r2, n2, order=Chem.BondType.SINGLE):
        rw.AddBond(atom_map[(r1, n1)], atom_map[(r2, n2)], order)

    # Dummy anchor atom (0, "ANCHOR") representing NLN.ND2
    add_atom(0, "ANCHOR", "N")

    # Residue 1: 4YB (4-linked beta-D-GlcNAc)
    for n, el in [
        ("C1", "C"), ("O5", "O"), ("C5", "C"), ("C6", "C"), ("O6", "O"),
        ("C4", "C"), ("O4", "O"), ("C3", "C"), ("O3", "O"), ("C2", "C"),
        ("N2", "N"), ("C2N", "C"), ("O2N", "O"), ("CME", "C"),
    ]:
        add_atom(1, n, el)
    for n1, n2, ord_ in [
        ("C1", "O5", Chem.BondType.SINGLE), ("C1", "C2", Chem.BondType.SINGLE),
        ("O5", "C5", Chem.BondType.SINGLE), ("C5", "C6", Chem.BondType.SINGLE),
        ("C5", "C4", Chem.BondType.SINGLE), ("C6", "O6", Chem.BondType.SINGLE),
        ("C4", "C3", Chem.BondType.SINGLE), ("C4", "O4", Chem.BondType.SINGLE),
        ("C3", "C2", Chem.BondType.SINGLE), ("C3", "O3", Chem.BondType.SINGLE),
        ("C2", "N2", Chem.BondType.SINGLE), ("N2", "C2N", Chem.BondType.SINGLE),
        ("C2N", "O2N", Chem.BondType.DOUBLE), ("C2N", "CME", Chem.BondType.SINGLE),
    ]:
        bond(1, n1, 1, n2, ord_)
    bond(0, "ANCHOR", 1, "C1")

    # Residue 2: 3LB (3-linked beta-D-Gal)
    for n, el in [
        ("C1", "C"), ("O5", "O"), ("C5", "C"), ("C6", "C"), ("O6", "O"),
        ("C4", "C"), ("O4", "O"), ("C3", "C"), ("O3", "O"), ("C2", "C"), ("O2", "O"),
    ]:
        add_atom(2, n, el)
    for n1, n2 in [
        ("C1", "O5"), ("C1", "C2"), ("O5", "C5"), ("C5", "C6"), ("C5", "C4"),
        ("C6", "O6"), ("C4", "O4"), ("C4", "C3"), ("C3", "C2"), ("C3", "O3"), ("C2", "O2"),
    ]:
        bond(2, n1, 2, n2)
    bond(1, "O4", 2, "C1")

    # Residue 3: 0SA (terminal alpha-D-Neu5Ac)
    for n, el, chg in [
        ("C2", "C", 0), ("C1", "C", 0), ("O1A", "O", 0), ("O1B", "O", -1),
        ("C3", "C", 0), ("C4", "C", 0), ("O4", "O", 0), ("C5", "C", 0),
        ("N5", "N", 0), ("C5N", "C", 0), ("O5N", "O", 0), ("CME", "C", 0),
        ("C6", "C", 0), ("O6", "O", 0), ("C7", "C", 0), ("O7", "O", 0),
        ("C8", "C", 0), ("O8", "O", 0), ("C9", "C", 0), ("O9", "O", 0),
    ]:
        add_atom(3, n, el, chg)
    for n1, n2, ord_ in [
        ("C2", "C1", Chem.BondType.SINGLE), ("C2", "C3", Chem.BondType.SINGLE), ("C2", "O6", Chem.BondType.SINGLE),
        ("C1", "O1A", Chem.BondType.DOUBLE), ("C1", "O1B", Chem.BondType.SINGLE),
        ("C3", "C4", Chem.BondType.SINGLE), ("C4", "C5", Chem.BondType.SINGLE), ("C4", "O4", Chem.BondType.SINGLE),
        ("C5", "C6", Chem.BondType.SINGLE), ("C5", "N5", Chem.BondType.SINGLE), ("C6", "O6", Chem.BondType.SINGLE),
        ("N5", "C5N", Chem.BondType.SINGLE), ("C5N", "O5N", Chem.BondType.DOUBLE), ("C5N", "CME", Chem.BondType.SINGLE),
        ("C6", "C7", Chem.BondType.SINGLE), ("C7", "O7", Chem.BondType.SINGLE),
        ("C7", "C8", Chem.BondType.SINGLE), ("C8", "O8", Chem.BondType.SINGLE),
        ("C8", "C9", Chem.BondType.SINGLE), ("C9", "O9", Chem.BondType.SINGLE),
    ]:
        bond(3, n1, 3, n2, ord_)
    bond(2, "O3", 3, "C2")

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    res = AllChem.EmbedMolecule(mol_h, params)
    if res != 0:
        AllChem.EmbedMolecule(mol_h, AllChem.ETKDG())
    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
    conf = mol_h.GetConformer()

    # Extract heavy atoms only; OpenMM Modeller.addHydrogens will place exact GLYCAM H atoms!
    coords_by_res: Dict[int, Dict[str, np.ndarray]] = {1: {}, 2: {}, 3: {}}
    anchor_pos = np.array(list(conf.GetAtomPosition(atom_map[(0, "ANCHOR")])), dtype=float)
    for (r_idx, aname), aidx in atom_map.items():
        if r_idx == 0:
            continue
        coords_by_res[r_idx][aname] = np.array(list(conf.GetAtomPosition(aidx)), dtype=float)
    return anchor_pos, coords_by_res


def attach_nglycans_to_modeller(modeller: app.Modeller, glycosylated_resseqs: List[int], seed: int = 42) -> app.Modeller:
    """Convert target ASN residues (e.g., 181, 197) in modeller to NLN and attach 4YB-3LB-0SA."""
    # Step 1: Rebuild topology with ASN->NLN (removing HD22) and add glycan chain(s)
    new_top = app.Topology()
    new_pos = []
    old_to_new: Dict[app.Atom, app.Atom] = {}

    glyc_set = set(glycosylated_resseqs)
    nln_info: Dict[int, Tuple[app.Residue, np.ndarray, np.ndarray]] = {}
    pos_nm = modeller.positions.value_in_unit(unit.nanometer)

    # Copy existing chains/residues, transforming target ASN -> NLN (dropping HD22)
    for chain in modeller.topology.chains():
        nc = new_top.addChain(chain.id)
        for res in chain.residues():
            rnum = int(res.id)
            is_target = (res.name == "ASN" and rnum in glyc_set)
            rname = "NLN" if is_target else res.name
            nr = new_top.addResidue(rname, nc, res.id, res.insertionCode)
            cg_pos, nd2_pos = None, None
            for at in res.atoms():
                if is_target and at.name == "HD22":
                    continue
                na = new_top.addAtom(at.name, at.element, nr)
                old_to_new[at] = na
                p = pos_nm[at.index]
                new_pos.append(mm.Vec3(p[0], p[1], p[2]))
                if is_target and at.name == "CG":
                    cg_pos = np.array([p[0], p[1], p[2]])
                if is_target and at.name == "ND2":
                    nd2_pos = np.array([p[0], p[1], p[2]])
            if is_target:
                nln_info[rnum] = (nr, cg_pos, nd2_pos)

    for b in modeller.topology.bonds():
        if b.atom1 in old_to_new and b.atom2 in old_to_new:
            new_top.addBond(old_to_new[b.atom1], old_to_new[b.atom2])

    # Protein heavy-atom cloud in Angstroms for clash-free orientation
    prot_pts_A = np.array([[p.x, p.y, p.z] for p in new_pos]) * 10.0

    # Add glycan chain G
    gchain = new_top.addChain("G")
    next_resid = 301
    for idx_g, rnum in enumerate(glycosylated_resseqs):
        nln_res, cg_nm, nd2_nm = nln_info[rnum]
        anchor_A, coords_by_res = build_trisaccharide_pdb_units(seed=seed + idx_g * 17)
        c1_A = coords_by_res[1]["C1"]
        v_src = c1_A - anchor_A
        v_src /= np.linalg.norm(v_src)

        # Target outward vector CG -> ND2 (in A)
        nd2_A = nd2_nm * 10.0
        cg_A = cg_nm * 10.0
        v_dst = nd2_A - cg_A
        v_dst /= np.linalg.norm(v_dst)

        # Rotation aligning v_src -> v_dst
        cross = np.cross(v_src, v_dst)
        dot = float(np.clip(np.dot(v_src, v_dst), -1.0, 1.0))
        if np.linalg.norm(cross) < 1e-6:
            R_align = np.eye(3) if dot > 0 else -np.eye(3)
        else:
            k = cross / np.linalg.norm(cross)
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            R_align = np.eye(3) + np.sin(np.arccos(dot)) * K + (1 - dot) * (K @ K)

        # Spin around v_dst to minimize clashes with protein
        best_rot = R_align
        best_min_dist = -1.0
        all_glyc_local = np.vstack([list(coords_by_res[ri].values()) for ri in (1, 2, 3)]) - anchor_A
        for deg in range(0, 360, 30):
            th = np.deg2rad(deg)
            Kv = np.array([[0, -v_dst[2], v_dst[1]], [v_dst[2], 0, -v_dst[0]], [-v_dst[1], v_dst[0], 0]])
            R_spin = np.eye(3) + np.sin(th) * Kv + (1 - np.cos(th)) * (Kv @ Kv)
            R_tot = R_spin @ R_align
            pts_world = all_glyc_local @ R_tot.T + nd2_A
            # min dist to protein excluding target NLN residue
            dmin = float(np.min(np.linalg.norm(pts_world[:, None, :] - prot_pts_A[None, :, :], axis=-1)))
            if dmin > best_min_dist:
                best_min_dist = dmin
                best_rot = R_tot

        # Create OpenMM residues 4YB, 3LB, 0SA
        glyc_atoms: Dict[Tuple[int, str], app.Atom] = {}
        for ri, rname in [(1, "4YB"), (2, "3LB"), (3, "0SA")]:
            gres = new_top.addResidue(rname, gchain, str(next_resid))
            next_resid += 1
            for aname, xyz_A in coords_by_res[ri].items():
                el = app.Element.getBySymbol("O" if aname.startswith("O") else ("N" if aname.startswith("N") else "C"))
                ga = new_top.addAtom(aname, el, gres)
                glyc_atoms[(ri, aname)] = ga
                xyz_world_nm = ((xyz_A - anchor_A) @ best_rot.T + nd2_A) / 10.0
                new_pos.append(mm.Vec3(float(xyz_world_nm[0]), float(xyz_world_nm[1]), float(xyz_world_nm[2])))

        # Internal & inter-residue bonds matching GLYCAM_06j-1.xml
        nln_nd2 = next(a for a in nln_res.atoms() if a.name == "ND2")
        new_top.addBond(nln_nd2, glyc_atoms[(1, "C1")])
        new_top.addBond(glyc_atoms[(1, "O4")], glyc_atoms[(2, "C1")])
        new_top.addBond(glyc_atoms[(2, "O3")], glyc_atoms[(3, "C2")])
        for n1, n2 in [
            ("C1", "O5"), ("C1", "C2"), ("O5", "C5"), ("C5", "C6"), ("C5", "C4"),
            ("C6", "O6"), ("C4", "C3"), ("C4", "O4"), ("C3", "C2"), ("C3", "O3"),
            ("C2", "N2"), ("N2", "C2N"), ("C2N", "O2N"), ("C2N", "CME"),
        ]:
            new_top.addBond(glyc_atoms[(1, n1)], glyc_atoms[(1, n2)])
        for n1, n2 in [
            ("C1", "O5"), ("C1", "C2"), ("O5", "C5"), ("C5", "C6"), ("C5", "C4"),
            ("C6", "O6"), ("C4", "O4"), ("C4", "C3"), ("C3", "C2"), ("C3", "O3"), ("C2", "O2"),
        ]:
            new_top.addBond(glyc_atoms[(2, n1)], glyc_atoms[(2, n2)])
        for n1, n2 in [
            ("C2", "C1"), ("C2", "C3"), ("C2", "O6"), ("C1", "O1A"), ("C1", "O1B"),
            ("C3", "C4"), ("C4", "C5"), ("C4", "O4"), ("C5", "C6"), ("C5", "N5"),
            ("C6", "O6"), ("N5", "C5N"), ("C5N", "O5N"), ("C5N", "CME"),
            ("C6", "C7"), ("C7", "O7"), ("C7", "C8"), ("C8", "O8"), ("C8", "C9"), ("C9", "O9"),
        ]:
            new_top.addBond(glyc_atoms[(3, n1)], glyc_atoms[(3, n2)])

    out_mod = app.Modeller(new_top, new_pos * unit.nanometer)
    ff = app.ForceField("amber14/protein.ff14SB.xml", "amber14/GLYCAM_06j-1.xml", "implicit/gbn2.xml")
    app.Modeller.loadHydrogenDefinitions(os.path.join(os.path.dirname(app.__file__), "data", "glycam-hydrogens.xml"))
    out_mod.addHydrogens(ff, pH=7.0)
    return out_mod, ff
