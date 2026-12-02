"""Shared structural extraction and Elastic Network Model helpers."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import gemmi
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
}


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
    """Build 3N x 3N ENM Hessian ('hinsen' Bio3D calpha or uniform 'anm')."""
    n = coords.shape[0]
    diff = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1)
    dist = np.sqrt(dist2)
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == "hinsen":
            k = np.where(dist < 4.0, 8.6e2 * dist - 2.39e3, 1.28e6 * (dist ** -6))
            k = np.maximum(k, 0.0)
        elif mode == "anm":
            k = np.where((dist > 0.0) & (dist <= cutoff), 1.0, 0.0)
        else:
            raise ValueError(mode)
        np.fill_diagonal(k, 0.0)
        inv_r2 = np.where(dist2 > 1e-8, 1.0 / dist2, 0.0)

    weight = -k * inv_r2
    blocks = weight[:, :, None, None] * (diff[:, :, :, None] * diff[:, :, None, :])
    H = blocks.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    for i in range(n):
        H[3 * i:3 * i + 3, 3 * i:3 * i + 3] = -np.sum(blocks[i, :, :, :], axis=0)
    return 0.5 * (H + H.T)


def compute_nma(coords: np.ndarray, mode: str = "hinsen") -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted non-trivial eigenvalues (3N-6,) and eigenvectors (3N, 3N-6)."""
    H = build_hessian(coords, mode=mode)
    evals, evecs = np.linalg.eigh(H)
    return evals[6:], evecs[:, 6:]


def nma_observables(evals: np.ndarray, evecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-residue relative RMSF and DCCM C_ij over all non-trivial modes."""
    n = evecs.shape[0] // 3
    inv_eval = 1.0 / np.maximum(evals, 1e-8)
    cov3 = (evecs * inv_eval[None, :]) @ evecs.T
    cov_blocks = cov3.reshape(n, 3, n, 3)
    cov_trace = np.einsum("iaja->ij", cov_blocks)
    diag = np.maximum(np.diag(cov_trace), 1e-12)
    rmsf = np.sqrt(diag)
    dccm = np.clip(cov_trace / np.sqrt(np.outer(diag, diag)), -1.0, 1.0)
    return rmsf, dccm


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Align P (N,3) onto Q (N,3)."""
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return Pc @ R.T + Q.mean(axis=0)


def compute_rmsip(
    evecs_a: np.ndarray,
    evecs_b: np.ndarray,
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    n_modes: int = None,
) -> float:
    """Compute RMSIP between all (or n_modes) non-trivial modes after Kabsch alignment."""
    Pa = coords_a - coords_a.mean(axis=0)
    Pb = coords_b - coords_b.mean(axis=0)
    U, _, Vt = np.linalg.svd(Pb.T @ Pa)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    n = coords_a.shape[0]
    if n_modes is None:
        n_modes = evecs_a.shape[1]
    Va = evecs_a[:, :n_modes]
    Vb_rot = np.einsum("ij,njk->nik", R, evecs_b[:, :n_modes].reshape(n, 3, n_modes)).reshape(3 * n, n_modes)
    overlap = Va.T @ Vb_rot
    return float(np.sqrt(np.mean(np.sum(overlap ** 2, axis=1))))
