"""Directed edge-context attributes over an N x N spatial or co-culture graph."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp


def _normalize_context_matrix(
    arr: np.ndarray | sp.spmatrix | None,
) -> np.ndarray | sp.csr_matrix | None:
    """Normalize a dense or sparse EdgeContext matrix to float64 ndarray or canonical CSR."""
    if arr is None:
        return None
    if sp.issparse(arr):
        csr = arr.tocsr(copy=True).astype(np.float64, copy=False)
        csr.sum_duplicates()
        csr.eliminate_zeros()
        return csr
    return np.asarray(arr, dtype=np.float64)


@dataclass
class EdgeContext:
    """First-class directed edge-context attributes over an N x N spatial/co-culture graph.

    All provided matrices have shape (N, N) matching `adjacency`. Omitted (`None`) fields
    default to 1.0 (full contact, full soluble access, full cognate engagement, unit dose;
    0.0 for checkpoint_blockade) for 100% backward compatibility.

    Note on sparse matrices: any `scipy.sparse` matrix is canonicalized to CSR (summing
    duplicates before bounds validation). Unstored (implicit zero) entries evaluate to 0.0,
    so pass explicit values for every active edge when using sparse matrices for
    `contact`/`soluble`/`cognate`/`dose` (or leave as `None` for the uniform 1.0 default).
    """

    contact: np.ndarray | sp.spmatrix | None = None  # [0, 1]: 1.0 = direct contact, 0.0 = transwell/soluble-only
    soluble: np.ndarray | sp.spmatrix | None = None  # [0, 1]: scales paracrine/soluble cytokine channels
    cognate: np.ndarray | sp.spmatrix | None = None  # [0, 1]: TCR-pMHC / antigen-recognition engagement
    dose: np.ndarray | sp.spmatrix | None = None     # >= 0.0: edge-level signaling dose multiplier
    checkpoint_blockade: np.ndarray | sp.spmatrix | None = None  # [0, 1]: 0.0 = active brake, 1.0 = full blockade

    def __post_init__(self) -> None:
        self.contact = _normalize_context_matrix(self.contact)
        self.soluble = _normalize_context_matrix(self.soluble)
        self.cognate = _normalize_context_matrix(self.cognate)
        self.dose = _normalize_context_matrix(self.dose)
        self.checkpoint_blockade = _normalize_context_matrix(self.checkpoint_blockade)

    def validate(self, n_cells: int) -> None:
        shape = (n_cells, n_cells)
        for name, arr, hi in (
            ("contact", self.contact, 1.0),
            ("soluble", self.soluble, 1.0),
            ("cognate", self.cognate, 1.0),
            ("dose", self.dose, math.inf),
            ("checkpoint_blockade", self.checkpoint_blockade, 1.0),
        ):
            if arr is None:
                continue
            if sp.issparse(arr):
                csr = _normalize_context_matrix(arr)
                assert csr is not None
                if csr.shape != shape:
                    raise ValueError(f"EdgeContext.{name} expected shape {shape}, got {csr.shape}")
                data = np.asarray(csr.data, dtype=np.float64)
                if not np.all(np.isfinite(data)):
                    raise ValueError(f"Non-finite values in EdgeContext.{name}")
                if np.any(data < 0.0) or (math.isfinite(hi) and np.any(data > hi)):
                    raise ValueError(f"EdgeContext.{name} out of bounds [0, {hi}]")
            else:
                a = np.asarray(arr, dtype=np.float64)
                if a.shape != shape:
                    raise ValueError(f"EdgeContext.{name} expected shape {shape}, got {a.shape}")
                if not np.all(np.isfinite(a)):
                    raise ValueError(f"Non-finite values in EdgeContext.{name}")
                if np.any(a < 0.0) or (math.isfinite(hi) and np.any(a > hi)):
                    raise ValueError(f"EdgeContext.{name} out of bounds [0, {hi}]")

    def factors(self, i: int, j: int) -> tuple[float, float, float, float]:
        c = 1.0 if self.contact is None else float(self.contact[i, j])
        s = 1.0 if self.soluble is None else float(self.soluble[i, j])
        g = 1.0 if self.cognate is None else float(self.cognate[i, j])
        d = 1.0 if self.dose is None else float(self.dose[i, j])
        return c, s, g, d

    def checkpoint_blockade_factor(self, i: int, j: int) -> float:
        return 0.0 if self.checkpoint_blockade is None else float(self.checkpoint_blockade[i, j])

    def factors_batch(
        self, dst_idx: np.ndarray, src_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized lookup of (contact, soluble, cognate, dose, checkpoint_blockade) for an edge list."""
        n_edges = int(dst_idx.size)
        if n_edges == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty, empty, empty

        def _extract(arr: np.ndarray | sp.spmatrix | None, default: float) -> np.ndarray:
            if arr is None:
                return np.full(n_edges, default, dtype=np.float64)
            if sp.issparse(arr):
                csr = arr if sp.isspmatrix_csr(arr) else arr.tocsr()
                return np.asarray(csr[dst_idx, src_idx], dtype=np.float64).reshape(-1)
            return np.asarray(arr[dst_idx, src_idx], dtype=np.float64)

        return (
            _extract(self.contact, 1.0),
            _extract(self.soluble, 1.0),
            _extract(self.cognate, 1.0),
            _extract(self.dose, 1.0),
            _extract(self.checkpoint_blockade, 0.0),
        )
