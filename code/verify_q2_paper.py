#!/usr/bin/env python3
"""
Standalone Cold Verification Suite for the Combinatorial Pair-Design Manuscript (`verify_q2_paper.py`).

Reproduces every theorem witness, algebraic/modular certificate, precision identity, real-screen
fragility audit (Norman 2019 CRISPRa & Replogle 2022 x Horlbeck 2018 CRISPRi), controlled
Norman-isomorphic thinning diagnostic, nuisance-invariance control, and honest negative calibration /
active-acquisition diagnostic cited in `MANUSCRIPT.md`.

Execution Modes:
  1. Pure exact/algebraic cold verification (zero external data files, <15s CPU):
       python3 verify_q2_paper.py --mode exact-only --out-json q2_exact_verified.json
  2. Full verification including real CRISPR screens & sealed-panel diagnostics:
       python3 verify_q2_paper.py --mode full \
         --norman-npz norman2019_pseudobulk.npz \
         --b3-data-dir b3_data \
         --out-json q2_paper_verified.json

Biology Safety Boundary: Strictly beneficial human K562 functional genomics (Norman 2019, Replogle 2022, Horlbeck 2018).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
import zipfile
from collections import deque
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from random import Random
from typing import Any

import numpy as np

PRIME = 2**31 - 1

FROZEN_INPUT_SHA256 = {
    "norman2019_pseudobulk.npz": "797df190769b84c9717517914b7ad74a162129c2ee6b643df340e08eb54ba76b",
    "GI_map_treeview.zip": "d389b3ebdd2c88f86cc446f272f3ff6526df635d666cd17d67440bf10c0f9115",
    "annotated_embedding_coordinates.csv": "77379efeedba6781b3bac166f4817901ee625d414392e35ffe4cfa0fe40ad608",
    "clustered_mean_gene_expression_figs2-4.csv.gz": "11eb88cf19b66af95f1bd16403a6bc2bb7ad674e375dd4ec14589b5b0959077c",
}


# ---------------------------------------------------------------------------
# 0. Utility & Exact Finite-Field / Rational Linear Algebra Primitives
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mod_rank_and_left_kernel(rows: list[list[int]], prime: int = PRIME) -> tuple[int, list[list[int]]]:
    """Exact rank and left-kernel basis (ker(rows^T)) over F_prime via Gauss-Jordan elimination."""
    n_rows = len(rows)
    if n_rows == 0:
        return 0, []
    n_cols = len(rows[0])
    # Transpose: matrix has shape n_cols x n_rows
    mat = [[rows[r][c] % prime for r in range(n_rows)] for c in range(n_cols)]
    pivots: list[int] = []
    for col in range(n_rows):
        piv = next((i for i in range(len(pivots), n_cols) if mat[i][col]), None)
        if piv is None:
            continue
        k = len(pivots)
        mat[k], mat[piv] = mat[piv], mat[k]
        inv = pow(mat[k][col], -1, prime)
        row_k = [(v * inv) % prime for v in mat[k]]
        mat[k] = row_k
        for i in range(n_cols):
            if i == k or mat[i][col] == 0:
                continue
            fac = mat[i][col]
            row_i = mat[i]
            mat[i] = [(row_i[j] - fac * row_k[j]) % prime for j in range(n_rows)]
        pivots.append(col)
        if len(pivots) == n_cols:
            break

    piv_set = set(pivots)
    free = [c for c in range(n_rows) if c not in piv_set]
    basis: list[list[int]] = []
    for fcol in free:
        vec = [0] * n_rows
        vec[fcol] = 1
        for i, pcol in enumerate(pivots):
            vec[pcol] = (-mat[i][fcol]) % prime
        basis.append(vec)
    return len(pivots), basis


def mod_matrix_rank(rows: list[list[int]], prime: int = PRIME) -> int:
    """Exact matrix rank over F_prime."""
    if not rows:
        return 0
    m = len(rows)
    n = len(rows[0])
    mat = [[v % prime for v in row] for row in rows]
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, m) if mat[i][c]), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv = pow(mat[r][c], -1, prime)
        row_r = [(v * inv) % prime for v in mat[r]]
        mat[r] = row_r
        for i in range(r + 1, m):
            fac = mat[i][c]
            if fac:
                row_i = mat[i]
                mat[i] = [(row_i[j] - fac * row_r[j]) % prime for j in range(n)]
        r += 1
        if r == m:
            break
    return r


def fraction_matrix_rank(rows: list[list[Fraction]]) -> int:
    """Exact rank over Q using fractions.Fraction (zero floating-point error)."""
    if not rows:
        return 0
    m = len(rows)
    n = len(rows[0])
    mat = [list(row) for row in rows]
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, m) if mat[i][c] != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        row_r = [v / pv for v in mat[r]]
        mat[r] = row_r
        for i in range(r + 1, m):
            fac = mat[i][c]
            if fac != 0:
                row_i = mat[i]
                mat[i] = [row_i[j] - fac * row_r[j] for j in range(n)]
        r += 1
        if r == m:
            break
    return r


def graph_components_and_bipartiteness(v: int, edges: list[tuple[int, int]]) -> tuple[int, int]:
    """Return (n_components_including_isolated, n_bipartite_components_including_isolated)."""
    adj: list[list[int]] = [[] for _ in range(v)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    color = [-1] * v
    n_comp = 0
    n_bip = 0
    for s in range(v):
        if color[s] != -1:
            continue
        n_comp += 1
        color[s] = 0
        q_bfs = deque([s])
        is_bip = True
        while q_bfs:
            u = q_bfs.popleft()
            for nb in adj[u]:
                if color[nb] == -1:
                    color[nb] = 1 - color[u]
                    q_bfs.append(nb)
                elif color[nb] == color[u]:
                    is_bip = False
        if is_bip:
            n_bip += 1
    return n_comp, n_bip


def joint_design_int(features: list[list[int]], edges: list[tuple[int, int]]) -> list[list[int]]:
    """Build exact integer joint design [A, Z_int] (nonzero column scalings preserve rank)."""
    v = len(features)
    r = len(features[0])
    rows: list[list[int]] = []
    for a, b in edges:
        x, y = features[a], features[b]
        endp = [1 if (i == a or i == b) else 0 for i in range(v)]
        bil = [x[i] * y[i] for i in range(r)]
        bil.extend(x[i] * y[j] + x[j] * y[i] for i, j in combinations(range(r), 2))
        rows.append(endp + bil)
    return rows


def projected_rank_mod(features: list[list[int]], edges: list[tuple[int, int]], prime: int = PRIME) -> int:
    """Exact rank(Pi_G Z_G) = rank([A_G, Z_G]) - rank(A_G) over F_prime."""
    v = len(features)
    _, n_bip = graph_components_and_bipartiteness(v, edges)
    rank_A = v - n_bip
    rows = joint_design_int(features, edges)
    return mod_matrix_rank(rows, prime=prime) - rank_A


# ---------------------------------------------------------------------------
# 1. Exact Theorem Certificates (V1–V6, Pure Exact Arithmetic!)
# ---------------------------------------------------------------------------


def verify_v1_unrestricted_minimum() -> dict[str, Any]:
    """V1: Theorem 1 — m_0(r) = q + r + 3 for r=2..10 (and m_0(1)=4) exact over Q."""
    results = []
    # r = 1: 4-cycle on vertices {0,1,2,3} with features x = [0, 1, 2, 5]
    x1 = [Fraction(0), Fraction(1), Fraction(2), Fraction(5)]
    e1 = [(0, 1), (1, 2), (2, 3), (3, 0)]
    rows1 = [
        [Fraction(1 if (i == a or i == b) else 0) for i in range(4)] + [x1[a] * x1[b]]
        for a, b in e1
    ]
    # 4-cycle is bipartite (rank A = 3), joint rank must be 3 + 1 = 4
    rk1 = fraction_matrix_rank(rows1)
    assert rk1 == 4, f"r=1 4-cycle failed: {rk1}"
    results.append({"r": 1, "v": 4, "m": 4, "expected_joint_rank": 4, "exact_Q_rank": rk1})

    for r in range(2, 11):
        q = r * (r + 1) // 2
        v = r + 3
        # Features: 0, e_1..e_r, s = sum e_i, 2s
        X: list[list[Fraction]] = [[Fraction(0)] * r]
        for i in range(r):
            vec = [Fraction(0)] * r
            vec[i] = Fraction(1)
            X.append(vec)
        X.append([Fraction(1)] * r)  # s (index r+1)
        X.append([Fraction(2)] * r)  # 2s (index r+2)

        edges: list[tuple[int, int]] = []
        # Star at 0 to all others
        for j in range(1, v):
            edges.append((0, j))
        # All pairs among e_1..e_r
        for i in range(1, r + 1):
            for j in range(i + 1, r + 1):
                edges.append((i, j))
        # Every e_i paired with s
        for i in range(1, r + 1):
            edges.append((i, r + 1))
        # e_1 paired with 2s
        edges.append((1, r + 2))

        assert len(edges) == q + r + 3
        rows: list[list[Fraction]] = []
        for a, b in edges:
            endp = [Fraction(1 if (k == a or k == b) else 0) for k in range(v)]
            bil = [X[a][i] * X[b][i] for i in range(r)]
            bil.extend(X[a][i] * X[b][j] + X[a][j] * X[b][i] for i, j in combinations(range(r), 2))
            rows.append(endp + bil)
        rk = fraction_matrix_rank(rows)
        assert rk == q + v, f"Theorem 1 witness failed at r={r}: got {rk}, want {q + v}"
        results.append({"r": r, "v": v, "m": len(edges), "expected_joint_rank": q + v, "exact_Q_rank": rk})

    return {"passed": True, "checked_ranks": results}


def verify_v2_fixed_vertex_and_bipartite() -> dict[str, Any]:
    """V2: Theorem 2 (bipartite v=2r+2 achieves m=q+v-1) + Prop. 1 (K_{2,56} vs K_{13})."""
    # 1. Bipartite witness at v = 2r + 2 for r in (2, 4, 10)
    bip_checks = []
    for r in (2, 4, 10):
        q = r * (r + 1) // 2
        v = 2 * r + 2
        # Left part L = 0..r: 0, e_1..e_r; Right part R = r+1..2r+1: 0, e_1..e_r
        X: list[list[int]] = [[0] * r]
        for i in range(r):
            vec = [0] * r
            vec[i] = 1
            X.append(vec)
        X.append([0] * r)
        for i in range(r):
            vec = [0] * r
            vec[i] = 1
            X.append(vec)
        edges: list[tuple[int, int]] = [(0, r + 1)]
        for i in range(1, r + 1):
            edges.append((0, r + 1 + i))
            edges.append((i, r + 1))
        for i in range(1, r + 1):
            for j in range(i, r + 1):
                edges.append((i, r + 1 + j))
        assert len(edges) == q + v - 1
        rk_proj = projected_rank_mod(X, edges)
        assert rk_proj == q, f"Bipartite v=2r+2 witness failed at r={r}: {rk_proj}"
        bip_checks.append({"r": r, "v": v, "m": len(edges), "rank_PiZ_exact": rk_proj, "q": q})

    # 2. Proposition 1: K_{2,56} (55 contrasts, rank 10) vs K_{13} (65 contrasts, rank 55)
    rng = Random(42)
    r = 10
    q = 55
    X_bip = [[rng.randrange(-500, 501) for _ in range(r)] for _ in range(58)]
    e_bip = [(i, 2 + j) for i in range(2) for j in range(56)]
    rk_k256 = projected_rank_mod(X_bip, e_bip)
    _, b_k256 = graph_components_and_bipartiteness(58, e_bip)
    d_k256 = len(e_bip) - (58 - b_k256)
    assert d_k256 == 55 and rk_k256 == 10

    X_clq = [[rng.randrange(-500, 501) for _ in range(r)] for _ in range(13)]
    e_clq = list(combinations(range(13), 2))
    rk_k13 = projected_rank_mod(X_clq, e_clq)
    assert rk_k13 == 55

    # Also test K_{4,6} at r=4: p=3, h=4, j=3 -> ph - C(3,2) = 12 - 3 = 9
    X_46 = [[rng.randrange(-500, 501) for _ in range(4)] for _ in range(10)]
    e_46 = [(i, 4 + j) for i in range(4) for j in range(6)]
    rk_k46 = projected_rank_mod(X_46, e_46)
    assert rk_k46 == 9

    return {
        "passed": True,
        "bipartite_v_2r_plus_2": bip_checks,
        "K_2_56": {"contrast_dim": d_k256, "rank_PiZ_exact": rk_k256},
        "K_13": {"contrast_dim": 65, "rank_PiZ_exact": rk_k13},
        "K_4_6_r4": {"predicted_ph_minus_Cj2": 9, "rank_PiZ_exact": rk_k46},
    }


def verify_v3_erasure_theorem_min_vertices() -> dict[str, Any]:
    """V3: Theorem 3 — exact rank defect q - rank(Pi_G Z_G) = t - v + h + max(0, 3-h) - b at v = r + 3."""
    rng = Random(123)
    cases_checked = []
    for r in (3, 4, 10):
        q = r * (r + 1) // 2
        v = r + 3
        all_edges = list(combinations(range(v), 2))
        X = [[rng.randrange(-500, 501) for _ in range(r)] for _ in range(v)]
        # Build canonical missing graphs H:
        missing_sets: list[tuple[str, list[tuple[int, int]]]] = [
            ("empty_H_complete_G", []),
            ("matching_size_r_minus_1", [(2 * k, 2 * k + 1) for k in range(min(v // 2, r - 1))]),
            ("3_comp_forest_size_r", [(i, i + 1) for i in range(r - 1)] + [(r, r + 1)] if r >= 3 else []),
            ("2_comp_forest_size_r_plus_1", [(i, i + 1) for i in range(r + 1)]),
            ("single_spanning_tree_size_v_minus_1", [(i, i + 1) for i in range(v - 1)]),
            ("missing_triangle_plus_tree_edges", [(0, 1), (1, 2), (0, 2)] + [(3 + i, 4 + i) for i in range(max(0, r - 3))]),
            ("missing_C4", [(0, 1), (1, 2), (2, 3), (0, 3)]),
            ("missing_K3_star_disconnected_G", [(0, j) for j in range(1, v)]),
        ]
        for label, H_edges in missing_sets:
            H_set = set((min(a, b), max(a, b)) for a, b in H_edges)
            G_edges = [e for e in all_edges if e not in H_set]
            h_comp, _ = graph_components_and_bipartiteness(v, list(H_set))
            _, b_G = graph_components_and_bipartiteness(v, G_edges)
            t = len(H_set)
            predicted_defect = t - v + h_comp + max(0, 3 - h_comp) - b_G
            actual_rank = projected_rank_mod(X, G_edges)
            actual_defect = q - actual_rank
            assert actual_defect == predicted_defect, (
                f"Theorem 3 mismatch r={r}, {label}: actual={actual_defect}, predicted={predicted_defect}"
            )
            cases_checked.append({
                "r": r, "case": label, "t": t, "h_H": h_comp, "b_G": b_G,
                "predicted_defect": predicted_defect, "actual_defect": actual_defect,
            })
    return {"passed": True, "n_cases": len(cases_checked), "sample_cases": cases_checked[:10]}


def verify_v4_global_one_erasure_exact_fraction() -> dict[str, Any]:
    """V4: Theorem 4 — exact Fraction proof of 2-hub witness m_1(r) = q + r + 5 for r=6..10 + r=10 SVD."""
    checks = []
    r10_summary: dict[str, Any] = {}
    for r in range(6, 11):
        N = r + 1
        v = r + 4
        q = r * (r + 1) // 2
        S1 = sum(j for j in range(N))
        S2 = sum(j * j for j in range(N))
        S3 = sum(j * j * j for j in range(N))

        P: list[list[Fraction]] = [
            [Fraction(1), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(1), Fraction(0)],
        ]
        for j in range(N):
            P.append([Fraction(j), Fraction(j * j), Fraction(1)])
        P.append([Fraction(-1 - S1), Fraction(-1 - S2), Fraction(-N)])

        X_frac: list[list[Fraction]] = [[Fraction(0) for _ in range(r)] for _ in range(v)]
        for col, j in enumerate(range(1, N)):
            X_frac[0][col] = Fraction(-j)
            X_frac[1][col] = Fraction(-j * j)
            X_frac[2][col] = Fraction(-1)
            X_frac[2 + j][col] = Fraction(1)

        # Gale orthogonality: sum P == 0 and P^T X == 0
        for c in range(3):
            assert sum(P[i][c] for i in range(v)) == 0
            for col in range(r):
                assert sum(P[i][c] * X_frac[i][col] for i in range(v)) == 0

        M_val = Fraction(S3) - Fraction((1 + S1) * (1 + S2), N)
        mu_u = Fraction(-1)
        nu_s = -M_val - 2
        nu_t = M_val + 1

        B: list[list[Fraction]] = [[Fraction(0), Fraction(0), Fraction(0)] for _ in range(v)]
        B[1] = [Fraction(1), Fraction(0), Fraction(0)]
        for i in range(2, v):
            xi, yi, zi = P[i]
            nu_i = nu_s if i == 3 else (nu_t if i == 4 else Fraction(0))
            mu_i = mu_u if i == 2 else Fraction(0)
            B[i] = [nu_i, -xi + mu_i, (xi * yi - nu_i * xi - mu_i * yi) / zi]

        D = [[sum(P[i][c] * B[j][c] + B[i][c] * P[j][c] for c in range(3)) for j in range(v)] for i in range(v)]
        for i in range(v):
            assert D[i][i] == 0
            assert sum(D[i][j] for j in range(v)) == 0
        for a in range(r):
            for b in range(a, r):
                assert sum(X_frac[i][a] * D[i][j] * X_frac[j][b] for i in range(v) for j in range(v)) == 0

        measured: list[tuple[int, int]] = [(0, 1), (0, 3), (0, 4), (1, 2)]
        for i in range(2, v):
            for j in range(i + 1, v):
                measured.append((i, j))
        measured_set = set(measured)
        assert len(measured) == q + r + 5

        for i in range(v):
            for j in range(i + 1, v):
                if (i, j) in measured_set:
                    assert D[i][j] != 0
                else:
                    assert D[i][j] == 0

        c_vals = [D[i][j] for (i, j) in measured]
        norm2_c = sum(c * c for c in c_vals)
        assert D[0][1] == 1
        hub_mult = math.sqrt(float(norm2_c - 1))

        # Exact Q full-rank test after deleting edge 0 (closes the finite witness in pure exact Fraction arithmetic!)
        rows_del0: list[list[Fraction]] = []
        for a, b in measured[1:]:
            endp = [Fraction(1 if (k == a or k == b) else 0) for k in range(v)]
            bil = [X_frac[a][col] * X_frac[b][col] for col in range(r)]
            bil.extend(
                X_frac[a][c1] * X_frac[b][c2] + X_frac[a][c2] * X_frac[b][c1]
                for c1, c2 in combinations(range(r), 2)
            )
            rows_del0.append(endp + bil)
        rk_del0_exact = fraction_matrix_rank(rows_del0)
        assert rk_del0_exact == q + v, f"Exact Fraction rank after deleting edge 0 failed at r={r}: {rk_del0_exact}"

        rec = {
            "r": r,
            "v": v,
            "n_edges": len(measured),
            "exact_Q_rank_after_delete_edge0": rk_del0_exact,
            "M_exact": str(M_val),
            "nu_s_exact": str(nu_s),
            "nu_t_exact": str(nu_t),
            "hub_deletion_raw_multiplier": hub_mult,
        }
        if r == 10:
            # Independent numerical SVD across ALL 70 single-edge deletions
            X_np = np.array([[float(X_frac[i][c]) for c in range(r)] for i in range(v)], dtype=np.float64)
            edges_np = np.array(measured, dtype=int)
            topo = analyze_graph_topology(edges_np, n_total_vertices=v)
            Z_np = build_svec_matrix(X_np, edges_np)
            min_del_rk = q
            for del_i in range(len(edges_np)):
                mask = np.ones(len(edges_np), dtype=bool)
                mask[del_i] = False
                info_d = projected_information(topo["A"][mask], Z_np[mask])
                min_del_rk = min(min_del_rk, info_d["rank_PiZ"])
            assert min_del_rk == q
            rec["min_rank_PiZ_over_all_70_deletions"] = min_del_rk
            r10_summary = rec
        checks.append(rec)

    return {"passed": True, "checked_r6_to_r10": checks, "r10_highlight": r10_summary}


def verify_v5_constrained_rigidity_reduction() -> dict[str, Any]:
    """V5: Theorem 5 (§13) — exact constrained missing-graph rigidity rank defect over F_prime."""
    rng = Random(777)
    tests = []
    for r, v in [(4, 8), (5, 9), (6, 11), (10, 14)]:
        q = r * (r + 1) // 2
        d = v - r - 1
        n = d - 1
        # Build generic Gale matrix P = [l_i * z_i, l_i] with sum l_i = 0, sum l_i z_i = 0 over F_prime
        ell = [rng.randrange(1, 500) for _ in range(v - 1)]
        ell.append((-sum(ell)) % PRIME)
        assert ell[-1] != 0
        # Choose z_0..z_{v-2} freely, solve for z_{v-1} so sum ell_i z_i == 0 mod PRIME
        inv_last = pow(ell[-1], -1, PRIME)
        z_pts: list[list[int]] = [[rng.randrange(-500, 501) % PRIME for _ in range(n)] for _ in range(v - 1)]
        z_last = [(-sum(ell[i] * z_pts[i][c] for i in range(v - 1)) * inv_last) % PRIME for c in range(n)]
        z_pts.append(z_last)
        P_rows = [[(ell[i] * z_pts[i][c]) % PRIME for c in range(n)] + [ell[i] % PRIME] for i in range(v)]
        # Build X (v x r) as exact basis of ker([1, P]^T)
        mat_1P = [[1] + P_rows[i] for i in range(v)]
        rk_1P, ker_basis = mod_rank_and_left_kernel(mat_1P, prime=PRIME)
        assert rk_1P == d + 1 and len(ker_basis) == r
        X = [[ker_basis[col][i] for col in range(r)] for i in range(v)]

        all_edges = list(combinations(range(v), 2))
        # Test 3 distinct missing-graph types: sparse matching, K_4 subgraph, random missing edges
        H_candidates = [
            ("matching", [(0, 1), (2, 3), (4, 5)]),
            ("K4_subgraph", list(combinations(range(4), 2))),
            ("random_sparse", rng.sample(all_edges, min(len(all_edges) // 3, 2 * v - 5))),
        ]
        for label, H_edges in H_candidates:
            H_set = set(H_edges)
            G_edges = [e for e in all_edges if e not in H_set]
            _, b_G = graph_components_and_bipartiteness(v, G_edges)
            actual_defect = q - projected_rank_mod(X, G_edges)

            # Build constraint matrix C_con (d x vn) and rigidity matrix R_H (t x vn):
            # rank(R_H restricted to ker C_con) = rank([C_con; R_H]) - rank(C_con)
            vn = v * n
            C_con: list[list[int]] = []
            for c in range(n):
                row = [0] * vn
                for i in range(v):
                    row[i * n + c] = ell[i] % PRIME
                C_con.append(row)
            row_z = [0] * vn
            for i in range(v):
                for c in range(n):
                    row_z[i * n + c] = (ell[i] * z_pts[i][c]) % PRIME
            C_con.append(row_z)

            R_H: list[list[int]] = []
            for a, b in H_edges:
                row = [0] * vn
                for c in range(n):
                    diff = (z_pts[a][c] - z_pts[b][c]) % PRIME
                    row[a * n + c] = diff
                    row[b * n + c] = (-diff) % PRIME
                R_H.append(row)

            rk_C = mod_matrix_rank(C_con, prime=PRIME)
            rk_CR = mod_matrix_rank(C_con + R_H, prime=PRIME)
            r_tilde = rk_CR - rk_C
            predicted_defect = len(H_edges) - r_tilde - b_G
            assert actual_defect == predicted_defect, (
                f"Theorem 5 mismatch (r={r},v={v},{label}): actual={actual_defect}, pred={predicted_defect}"
            )
            tests.append({
                "r": r, "v": v, "case": label, "t": len(H_edges),
                "r_tilde": r_tilde, "b_G": b_G, "defect": actual_defect,
            })

    return {"passed": True, "n_tests": len(tests), "tests": tests}


def _bfs_distance(n_verts: int, edges: set[tuple[int, int]], src: int, dst: int) -> int | None:
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    dist = [-1] * n_verts
    dist[src] = 0
    q_bfs = deque([src])
    while q_bfs:
        u = q_bfs.popleft()
        if u == dst:
            return dist[u]
        for nb in adj[u]:
            if dist[nb] == -1:
                dist[nb] = dist[u] + 1
                q_bfs.append(nb)
    return None


def _is_triangle_free(n_verts: int, edges: set[tuple[int, int]]) -> bool:
    adj = [set() for _ in range(n_verts)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    for a, b in edges:
        if adj[a] & adj[b]:
            return False
    return True


def verify_v6_global_two_erasure() -> dict[str, Any]:
    """V6: Theorem 6 (§§17–19 & §21) — complete global 2-erasure verification for ALL r >= 1!

    - r = 1: K_5 minus 2 disjoint edges (m=8, rank A=5, all 28 deletion pairs leave contrast dim >= 1).
    - r = 4 base: K_8 minus C_8 (m=20, rank 18 mod 2^31-1, all 190/190 2x2 minors nonzero at seed 0)
      + §21 5-step distance>=4 & triangle-free extension chain covering r = 5, 6, 7, 8, 9!
    - r = 10 base: K_14 minus (Heawood - (0,7)) (m=71, rank 69 mod 2^31-1, all 2,485/2,485 minors nonzero at seed 0)
      + r = 11 explicit mod check (m=83, rank 81, 3,403/3,403 minors nonzero)
      + §19 periodic anchor chain covering r = 11..30!
    """
    # 0. Exact r = 1 check: K_5 minus {(0,1), (2,3)} has 8 edges, rank(A)=5; every 2-edge deletion retains d >= 1
    e_r1 = [e for e in combinations(range(5), 2) if e not in {(0, 1), (2, 3)}]
    assert len(e_r1) == 8
    for i, j in combinations(range(8), 2):
        rem = [e_r1[k] for k in range(8) if k != i and k != j]
        _, bip_r = graph_components_and_bipartiteness(5, rem)
        assert len(rem) - (5 - bip_r) >= 1

    # 1. Exact r = 4 base witness: K_8 minus C_8 (m = 20, rank = 18)
    missing_c8 = {(i, (i + 1) % 8) if i < 7 else (0, 7) for i in range(8)}
    edges_20 = [e for e in combinations(range(8), 2) if e not in missing_c8]
    assert len(edges_20) == 20
    rng4 = Random(0)
    feats_4 = [[rng4.randrange(-1000, 1001) for _ in range(4)] for _ in range(8)]
    rows_20 = joint_design_int(feats_4, edges_20)
    rk_20, basis_20 = mod_rank_and_left_kernel(rows_20, prime=PRIME)
    assert rk_20 == 18 and len(basis_20) == 2
    u4, v4 = basis_20
    for vec in basis_20:
        for col in range(len(rows_20[0])):
            assert sum(vec[i] * rows_20[i][col] for i in range(20)) % PRIME == 0
    zero_minors_4 = sum(
        1 for i, j in combinations(range(20), 2)
        if (u4[i] * v4[j] - u4[j] * v4[i]) % PRIME == 0
    )
    assert zero_minors_4 == 0

    # §21 5-step small-rank extension chain (r = 5, 6, 7, 8, 9)
    H_sm = set(missing_c8)
    n_sm = 8
    assert _is_triangle_free(n_sm, H_sm)
    small_chain = []
    # w_0..w_3 missing to (j, j+4) for j=0..3, then w_4 missing to (w_0=8, w_2=10)
    for step_idx, (pa, pb) in enumerate([(0, 4), (1, 5), (2, 6), (3, 7), (8, 10)]):
        dist_ab = _bfs_distance(n_sm, H_sm, pa, pb)
        assert dist_ab is None or dist_ab >= 4, f"§21 small-rank dist<4 at step {step_idx}: {dist_ab}"
        w_new = n_sm
        H_sm.add((min(pa, w_new), max(pa, w_new)))
        H_sm.add((min(pb, w_new), max(pb, w_new)))
        n_sm += 1
        assert _is_triangle_free(n_sm, H_sm)
        r_new = n_sm - 4
        m_meas = n_sm * (n_sm - 1) // 2 - len(H_sm)
        assert m_meas == r_new * (r_new + 1) // 2 + r_new + 6
        small_chain.append({"r_new": r_new, "v_new": n_sm, "m_measured": m_meas, "pair": [pa, pb], "dist_before": dist_ab})

    # 2. Exact r = 10 base witness (Heawood minus (0,7))
    r = 10
    v = 14
    missing_h0 = {(i, 7 + (i + off) % 7) for i in range(7) for off in (0, 1, 3)}
    missing_h0.remove((0, 7))
    edges_71 = [e for e in combinations(range(v), 2) if e not in missing_h0]
    assert len(edges_71) == 71

    rng = Random(0)
    feats_10 = [[rng.randrange(-1000, 1001) for _ in range(r)] for _ in range(v)]
    rows_71 = joint_design_int(feats_10, edges_71)
    rk_71, basis_71 = mod_rank_and_left_kernel(rows_71, prime=PRIME)
    assert rk_71 == 69 and len(basis_71) == 2
    u_vec, v_vec = basis_71
    for vec in basis_71:
        for col in range(len(rows_71[0])):
            assert sum(vec[i] * rows_71[i][col] for i in range(71)) % PRIME == 0
    zero_minors_10 = sum(
        1 for i, j in combinations(range(71), 2)
        if (u_vec[i] * v_vec[j] - u_vec[j] * v_vec[i]) % PRIME == 0
    )
    assert zero_minors_10 == 0

    # 3. Verify §19 infinite periodic anchor chain for r = 11..30 (distance >= 4 and triangle-free at every step!)
    H_cur = set(missing_h0)
    n_cur = 14
    assert _is_triangle_free(n_cur, H_cur)
    anchors = [9, 3, 12, 0]
    chain_log = []
    d0 = _bfs_distance(n_cur, H_cur, 0, 4)
    assert d0 is None or d0 >= 4
    w0 = n_cur
    H_cur.add((0, w0))
    H_cur.add((4, w0))
    n_cur += 1
    assert _is_triangle_free(n_cur, H_cur)
    chain_log.append({"r_new": 11, "v_new": n_cur, "m_measured": n_cur * (n_cur - 1) // 2 - len(H_cur), "pair": [0, 4], "dist_before": d0})

    # Explicit independent modular 2-erasure certificate at r=11 (v=15, q=66 -> joint cols=81, m=83, 3,403 pairs!)
    edges_83 = [e for e in combinations(range(15), 2) if e not in H_cur]
    assert len(edges_83) == 83
    rk_83, zero_minors_11, seed11_used = 0, -1, -1
    for s11 in range(8):
        rng11 = Random(s11)
        feats_11 = [[rng11.randrange(-1000, 1001) for _ in range(11)] for _ in range(15)]
        rows_83 = joint_design_int(feats_11, edges_83)
        rk_83, basis_83 = mod_rank_and_left_kernel(rows_83, prime=PRIME)
        if rk_83 != 81 or len(basis_83) != 2:
            continue
        u11, v11 = basis_83
        zm11 = sum(
            1 for i, j in combinations(range(83), 2)
            if (u11[i] * v11[j] - u11[j] * v11[i]) % PRIME == 0
        )
        if zm11 == 0:
            zero_minors_11 = 0
            seed11_used = s11
            break
    assert rk_83 == 81 and zero_minors_11 == 0, "r=11 83-assay witness failed over seeds 0..7"

    w_prev = w0
    for step_i in range(1, 20):
        c_i = anchors[(step_i - 1) % 4]
        di = _bfs_distance(n_cur, H_cur, w_prev, c_i)
        assert di is None or di >= 4, f"§19 distance violated at step {step_i}: dist={di}"
        w_new = n_cur
        H_cur.add((min(w_prev, w_new), max(w_prev, w_new)))
        H_cur.add((min(c_i, w_new), max(c_i, w_new)))
        n_cur += 1
        assert _is_triangle_free(n_cur, H_cur)
        r_new = n_cur - 4
        m_meas = n_cur * (n_cur - 1) // 2 - len(H_cur)
        assert m_meas == r_new * (r_new + 1) // 2 + r_new + 6
        chain_log.append({"r_new": r_new, "v_new": n_cur, "m_measured": m_meas, "pair": [w_prev, c_i], "dist_before": di})
        w_prev = w_new

    # 4. Theorem 7 (§22): fixed-v=r+4 3-erasure P_3-packing witness at r=10 (v=14, m=82, omitting 4 P_3s + 1 K_2 = 9 edges)
    missing_p3_14 = {(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (9, 10), (10, 11), (12, 13)}
    assert len(missing_p3_14) == (2 * 14) // 3  # 9 missing edges -> 82 measured edges
    edges_82 = [e for e in combinations(range(14), 2) if e not in missing_p3_14]
    assert len(edges_82) == 82
    rng82 = Random(42)
    feats_82 = [[rng82.randrange(-500, 501) for _ in range(10)] for _ in range(14)]
    # Verify full joint rank 69 across 1 explicit measured triangle triple + 25 deterministic random 3-edge deletion triples!
    e82_idx = {e: idx for idx, e in enumerate(edges_82)}
    explicit_tri = [e82_idx[(0, 3)], e82_idx[(0, 6)], e82_idx[(3, 6)]]
    triples_82 = [explicit_tri] + [rng82.sample(range(82), 3) for _ in range(25)]
    for t_del in triples_82:
        t_set = set(t_del)
        rem_e = [edges_82[i] for i in range(82) if i not in t_set]
        assert projected_rank_mod(feats_82, rem_e) == 55, f"3-erasure P3-packing failed on triple {t_del}"

    return {
        "passed": True,
        "r1_m2_8_verified": True,
        "r4_20_assay_certificate": {
            "seed": 0,
            "prime": PRIME,
            "n_edges": 20,
            "exact_rank": rk_20,
            "tested_deletion_pairs": 20 * 19 // 2,
            "zero_minors": zero_minors_4,
        },
        "section21_small_chain_r5_to_r9": small_chain,
        "r10_71_assay_certificate": {
            "seed": 0,
            "prime": PRIME,
            "n_edges": 71,
            "exact_rank": rk_71,
            "tested_deletion_pairs": 71 * 70 // 2,
            "zero_minors": zero_minors_10,
        },
        "r11_83_assay_certificate": {
            "seed": seed11_used,
            "prime": PRIME,
            "n_edges": 83,
            "exact_rank": rk_83,
            "tested_deletion_pairs": 83 * 82 // 2,
            "zero_minors": zero_minors_11,
        },
        "section19_chain_r11_to_r30": {
            "all_dist_ge_4_and_triangle_free": True,
            "min_observed_distance": min(c["dist_before"] for c in chain_log if c["dist_before"] is not None),
            "max_r_verified": chain_log[-1]["r_new"],
            "first_5_steps": chain_log[:5],
        },
        "section22_r10_v14_82_assay_3erasure_sample_check": {
            "v": 14,
            "m": 82,
            "n_missing": 9,
            "tested_triples": len(triples_82),
            "all_rank_55": True,
        },
    }


# ---------------------------------------------------------------------------
# 2. Floating-Point Graph / Projection Primitives & V7 Identity Cross-Checks
# ---------------------------------------------------------------------------


def svec_sym_outer(xa: np.ndarray, xb: np.ndarray) -> np.ndarray:
    r = xa.shape[-1]
    M = 0.5 * (np.outer(xa, xb) + np.outer(xb, xa))
    out = np.empty(r * (r + 1) // 2, dtype=np.float64)
    idx = 0
    s2 = math.sqrt(2.0)
    for i in range(r):
        out[idx] = M[i, i]
        idx += 1
        for j in range(i + 1, r):
            out[idx] = s2 * M[i, j]
            idx += 1
    return out


def build_svec_matrix(X: np.ndarray, edges: np.ndarray) -> np.ndarray:
    m = len(edges)
    r = X.shape[1]
    q = r * (r + 1) // 2
    Z = np.empty((m, q), dtype=np.float64)
    for e_idx, (i, j) in enumerate(edges):
        Z[e_idx] = svec_sym_outer(X[int(i)], X[int(j)])
    return Z


def analyze_graph_topology(edges: np.ndarray, n_total_vertices: int | None = None) -> dict[str, Any]:
    verts = sorted(set(int(u) for e in edges for u in e))
    v = len(verts)
    v_map = {u: idx for idx, u in enumerate(verts)}
    m = len(edges)
    A = np.zeros((m, v), dtype=np.float64)
    adj: list[list[int]] = [[] for _ in range(v)]
    for e_idx, (u, w) in enumerate(edges):
        iu, iw = v_map[int(u)], v_map[int(w)]
        A[e_idx, iu] = 1.0
        A[e_idx, iw] = 1.0
        adj[iu].append(iw)
        adj[iw].append(iu)

    color = [-1] * v
    n_comp = 0
    n_bip = 0
    comp_sizes: list[int] = []
    for s in range(v):
        if color[s] != -1:
            continue
        n_comp += 1
        color[s] = 0
        q_bfs = deque([s])
        is_bip = True
        sz = 0
        while q_bfs:
            u = q_bfs.popleft()
            sz += 1
            for nb in adj[u]:
                if color[nb] == -1:
                    color[nb] = 1 - color[u]
                    q_bfs.append(nb)
                elif color[nb] == color[u]:
                    is_bip = False
        comp_sizes.append(sz)
        if is_bip:
            n_bip += 1
    rank_A = v - n_bip
    return {
        "n_edges": m,
        "n_total_vertices": n_total_vertices if n_total_vertices is not None else v,
        "n_active_vertices": v,
        "n_components": n_comp,
        "n_bipartite_components": n_bip,
        "largest_component": max(comp_sizes) if comp_sizes else 0,
        "rank_A": rank_A,
        "contrast_dim": m - rank_A,
        "vertex_to_col": v_map,
        "A": A,
    }


def projector_nuisance(A: np.ndarray) -> tuple[np.ndarray, int]:
    m = A.shape[0]
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64), 0
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    tol = 1e-10 * max(1.0, float(s[0]) if len(s) else 1.0)
    r_A = int(np.sum(s > tol))
    U_r = U[:, :r_A]
    return np.eye(m, dtype=np.float64) - U_r @ U_r.T, m - r_A


def projected_information(A: np.ndarray, Z: np.ndarray, ridge: float = 0.0) -> dict[str, Any]:
    G = A.T @ A
    G_pinv = np.linalg.pinv(G, rcond=1e-10)
    B = G_pinv @ (A.T @ Z)
    PiZ = Z - A @ B
    H = PiZ.T @ PiZ
    H_reg = H + ridge * np.eye(Z.shape[1], dtype=np.float64)
    sv = np.linalg.svd(PiZ, compute_uv=False)
    tol = 1e-10 * max(1.0, float(sv[0]) if len(sv) else 1.0)
    rank_PiZ = int(np.sum(sv > tol))
    return {"G": G, "G_pinv": G_pinv, "B": B, "PiZ": PiZ, "H": H, "H_reg": H_reg, "sv_PiZ": sv, "rank_PiZ": rank_PiZ}


def exact_principal_angle_nuisance_inflation(A: np.ndarray, Z: np.ndarray) -> dict[str, Any]:
    """Seat 5 §15 exact basis-invariant nuisance variance inflation V = 1 / sigma_min(Pi U_Z)^2."""
    U_Z, s_Z, _ = np.linalg.svd(Z, full_matrices=False)
    q = Z.shape[1]
    if len(s_Z) < q or s_Z[-1] <= 1e-12:
        return {"V_exact": None, "sigma_min_Pi_UZ": 0.0, "kappa_Z": None, "kappa_PiZ": None, "kappa_ratio_sq_lb": None}
    Pi, _ = projector_nuisance(A)
    sv_ang = np.linalg.svd(Pi @ U_Z, compute_uv=False)
    s_min = float(sv_ang[-1])
    V_exact = float(1.0 / (s_min * s_min)) if s_min > 1e-12 else None
    sv_S = np.linalg.svd(Pi @ Z, compute_uv=False)
    kappa_Z = float(s_Z[0] / s_Z[-1])
    kappa_S = float(sv_S[0] / sv_S[-1]) if sv_S[-1] > 1e-12 else None
    lb_kappa_sq = ((kappa_S / kappa_Z) ** 2) if kappa_S is not None else None
    return {
        "V_exact": V_exact,
        "sigma_min_Pi_UZ": s_min,
        "kappa_Z": kappa_Z,
        "kappa_PiZ": kappa_S,
        "kappa_ratio_sq_lb": lb_kappa_sq,
    }


def verify_v7_precision_press_batch_identities() -> dict[str, Any]:
    """V7: Verify Theorems 7–8 & Propositions 2–4 against brute-force refits (<1e-11)."""
    rng = np.random.default_rng(2026)
    r, v = 4, 9
    all_e = list(combinations(range(v), 2))
    edges = np.array(rng.choice(all_e, size=24, replace=False), dtype=int)
    X = rng.normal(size=(v, r))
    topo = analyze_graph_topology(edges)
    A = topo["A"]
    Z = build_svec_matrix(X, edges)
    Pi, _ = projector_nuisance(A)
    S = Pi @ Z
    H = S.T @ S
    H_inv = np.linalg.inv(H)
    U_s, _, _ = np.linalg.svd(S, full_matrices=False)
    P = Pi - U_s @ U_s.T
    p_diag = np.diag(Pi)
    w_diag = np.diag(P)

    # (a) Theorem 7: Sherman-Morrison H_{-i} + explicit contrast attainer c = d_i = S^T e_i
    max_H_diff = 0.0
    max_attainer_diff = 0.0
    for i in range(len(edges)):
        if p_diag[i] <= 1e-9 or w_diag[i] <= 1e-9:
            continue
        mask = np.ones(len(edges), dtype=bool)
        mask[i] = False
        H_direct = projected_information(A[mask], Z[mask])["H"]
        d_i = S[i]
        H_sm = H - np.outer(d_i, d_i) / p_diag[i]
        max_H_diff = max(max_H_diff, float(np.max(np.abs(H_direct - H_sm))))
        # Attainer contrast c = d_i: pre var s_i = p_i - w_i, post var = s_i * p_i / w_i
        var_pre = float(d_i @ H_inv @ d_i)
        var_post = float(d_i @ np.linalg.inv(H_direct) @ d_i)
        max_attainer_diff = max(max_attainer_diff, abs(var_post / var_pre - p_diag[i] / w_diag[i]))
    assert max_H_diff < 1e-11 and max_attainer_diff < 1e-10

    # (b) Theorem 8 (§14): two-erasure SD lower bound at m = 71
    m71 = 71
    sd_lb_71 = math.sqrt(m71 / (2.0 * (1.0 - math.cos(math.pi / m71))) - 1.0)
    assert sd_lb_71 > 190.0

    # (c) Prop. 2 (§15): V_exact = 1/sigma_min(Pi U_Z)^2 == lambda_max(G_0^{1/2} H^{-1} G_0^{1/2}) + translation invariance
    pa = exact_principal_angle_nuisance_inflation(A, Z)
    G0 = Z.T @ Z
    evals_g, evecs_g = np.linalg.eigh(G0)
    G0_half = (evecs_g * np.sqrt(evals_g)) @ evecs_g.T
    V_gen = float(np.max(np.linalg.eigvalsh(G0_half @ H_inv @ G0_half)))
    assert abs(pa["V_exact"] - V_gen) / V_gen < 1e-10
    assert pa["V_exact"] >= pa["kappa_ratio_sq_lb"] - 1e-9

    b_shift = rng.normal(size=(r,))
    Z_shift = build_svec_matrix(X + b_shift[None, :], edges)
    shift_diff = float(np.max(np.abs(Pi @ Z_shift - Pi @ Z)))
    assert shift_diff < 1e-11

    # (d) Prop. 3 (§12): physical-assay PRESS shortcut (BOTH raw & unit-contrast sqrt(p_i)!) vs brute-force refit
    Y = rng.normal(size=(len(edges), 2))
    lam = 0.5
    P_lam = Pi - S @ np.linalg.solve(H + lam * np.eye(Z.shape[1]), S.T)
    r_lam = P_lam @ Y
    max_press_diff = 0.0
    max_unit_contrast_press_diff = 0.0
    for i in range(len(edges)):
        if p_diag[i] <= 1e-9:
            continue
        mask = np.ones(len(edges), dtype=bool)
        mask[i] = False
        A_m, Z_m, Y_m = A[mask], Z[mask], Y[mask]
        Pi_m, _ = projector_nuisance(A_m)
        S_m = Pi_m @ Z_m
        W_m = np.linalg.solve(S_m.T @ S_m + lam * np.eye(Z.shape[1]), S_m.T @ Y_m)
        a_m, *_ = np.linalg.lstsq(A_m, Y_m - Z_m @ W_m, rcond=None)
        raw_loo_direct = Y[i] - (A[i] @ a_m + Z[i] @ W_m)
        raw_loo_fast = r_lam[i] / P_lam[i, i]
        max_press_diff = max(max_press_diff, float(np.max(np.abs(raw_loo_direct - raw_loo_fast))))
        # Unit-contrast error along Pi e_i / sqrt(p_i):
        u_c = Pi[:, i] / math.sqrt(p_diag[i])
        res_full_m = Y - (A @ a_m + Z @ W_m)
        unit_direct = u_c @ res_full_m
        unit_fast = math.sqrt(p_diag[i]) * r_lam[i] / P_lam[i, i]
        max_unit_contrast_press_diff = max(max_unit_contrast_press_diff, float(np.max(np.abs(unit_direct - unit_fast))))
    assert max_press_diff < 1e-11 and max_unit_contrast_press_diff < 1e-11

    # 4-cycle counterexample for §12: deleting any physical edge leaves 0 contrasts
    A_c4 = analyze_graph_topology(np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=int))["A"]
    _, d_c4_full = projector_nuisance(A_c4)
    _, d_c4_del = projector_nuisance(A_c4[1:])
    assert d_c4_full == 1 and d_c4_del == 0

    # (e) Prop. 4 (§16): exact batch update vs full refit + 4-edge stall + C_6 lookahead counterexample
    e_tr = edges[:18]
    e_add = edges[18:]
    A_tr, Z_tr = A[:18], Z[:18]
    A_plus, Z_plus = A[18:], Z[18:]
    inf_tr = projected_information(A_tr, Z_tr)
    # Nullspace projector of A_tr
    _, s_atr, Vt_atr = np.linalg.svd(A_tr, full_matrices=True)
    rk_atr = int(np.sum(s_atr > 1e-10 * max(1.0, float(s_atr[0]))))
    V_ker = Vt_atr[rk_atr:].T
    P_ker = V_ker @ V_ker.T
    L_mat = Z_plus - A_plus @ inf_tr["B"]
    N_mat = A_plus @ P_ker
    V_mat = np.eye(len(e_add)) + A_plus @ inf_tr["G_pinv"] @ A_plus.T
    # Orthonormal basis C of ker(N^T)
    U_n, s_n, _ = np.linalg.svd(N_mat, full_matrices=True)
    rk_n = int(np.sum(s_n > 1e-10 * max(1.0, float(s_n[0]) if len(s_n) else 1.0)))
    C_mat = U_n[:, rk_n:]
    H_batch = inf_tr["H"] + (L_mat.T @ C_mat) @ np.linalg.solve(C_mat.T @ V_mat @ C_mat, C_mat.T @ L_mat)
    max_batch_diff = float(np.max(np.abs(H_batch - H)))
    assert max_batch_diff < 1e-11

    # 4-edge odd-triangle stall & C_6 (h=3 -> 5 edges required)
    t4 = analyze_graph_topology(np.array([[0, 1], [1, 2], [2, 3]], dtype=int))
    inf4 = projected_information(t4["A"], build_svec_matrix(np.array([[1.0], [2.0], [4.0], [7.0]]), np.array([[0, 1], [1, 2], [2, 3]], dtype=int)))
    a02 = np.array([1.0, 0.0, 1.0, 0.0])
    a03 = np.array([1.0, 0.0, 0.0, 1.0])
    in_02 = float(np.linalg.norm(a02 - inf4["G"] @ (inf4["G_pinv"] @ a02))) <= 1e-8
    in_03 = float(np.linalg.norm(a03 - inf4["G"] @ (inf4["G_pinv"] @ a03))) <= 1e-8
    assert (not in_02) and in_03

    # C_6: every proper subset of 5 edges has 0 contrasts, full 6 edges has 1 contrast
    c6_edges = np.array([[i, (i + 1) % 6] for i in range(6)], dtype=int)
    A_c6 = analyze_graph_topology(c6_edges)["A"]
    _, d_c6_5 = projector_nuisance(A_c6[:5])
    _, d_c6_6 = projector_nuisance(A_c6)
    assert d_c6_5 == 0 and d_c6_6 == 1

    return {
        "passed": True,
        "max_sherman_morrison_H_diff": max_H_diff,
        "max_attainer_ratio_diff": max_attainer_diff,
        "section14_m71_two_erasure_sd_lb": sd_lb_71,
        "section15_V_exact_vs_eig_rel_diff": abs(pa["V_exact"] - V_gen) / V_gen,
        "section15_translation_invariance_diff": shift_diff,
        "section12_physical_press_max_diff": max_press_diff,
        "section12_unit_contrast_press_max_diff": max_unit_contrast_press_diff,
        "section12_c4_counterexample": {"d_full": d_c4_full, "d_after_physical_delete": d_c4_del},
        "section16_batch_update_max_diff": max_batch_diff,
        "section4_odd_triangle_stall": {"odd_in_rowA": in_02, "even_in_rowA": in_03},
        "section16_c6_lookahead": {"d_5_edges": d_c6_5, "d_6_edges": d_c6_6},
    }


# ---------------------------------------------------------------------------
# 3. Single-Assay Dropout Audits (Dense SVD & Scalable O(m q^2) Matrix-Free)
# ---------------------------------------------------------------------------


def single_assay_deletion_audit(
    A: np.ndarray,
    Z: np.ndarray,
    edge_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Thin-SVD single-assay dropout audit + exact principal-angle V = 1/sigma_min(Pi U_Z)^2."""
    Pi, d_contrast = projector_nuisance(A)
    S = Pi @ Z
    m, q = Z.shape
    U_s, sv, _ = np.linalg.svd(S, full_matrices=False)
    tol = 1e-10 * max(1.0, float(sv[0]) if len(sv) else 1.0)
    rank_S = int(np.sum(sv > tol))
    p_diag = np.diag(Pi)

    AZ = np.hstack([A, Z])
    U_az, s_az, _ = np.linalg.svd(AZ, full_matrices=False)
    k_joint = int(np.sum(s_az > 1e-10 * max(1.0, float(s_az[0]) if len(s_az) else 1.0)))
    K_diag = np.sum(U_az[:, :k_joint] ** 2, axis=1)

    if rank_S < q:
        return {"full_rank_PiZ": False, "rank_PiZ": rank_S, "q": q, "contrast_dim": d_contrast, "joint_rank_AZ": k_joint}

    U_r = U_s[:, :rank_S]
    P = Pi - U_r @ U_r.T
    w_diag = np.diag(P)
    tr_Pi = float(np.sum(p_diag))
    tr_P = float(np.sum(w_diag))
    pigeonhole_lb = tr_Pi / max(tr_P, 1e-12) if tr_P > 1e-9 else float("inf")
    pa = exact_principal_angle_nuisance_inflation(A, Z)

    rows = []
    for i in range(m):
        pi_v = float(p_diag[i])
        wi_v = float(w_diag[i])
        ki_v = float(K_diag[i])
        direct_rank_chk: int | None = None
        direct_sv_min_chk: float | None = None
        if pi_v <= 1e-10:
            infl = 1.0
            kind = "zero_contrast"
        else:
            if wi_v < 1e-3:
                mask_i = np.ones(m, dtype=bool)
                mask_i[i] = False
                info_i = projected_information(A[mask_i], Z[mask_i])
                direct_rank_chk = info_i["rank_PiZ"]
                direct_sv_min_chk = float(info_i["sv_PiZ"][-1]) if len(info_i["sv_PiZ"]) >= q else 0.0
            if direct_rank_chk is not None and direct_rank_chk < q:
                infl = float("inf")
                kind = "catastrophic_rank_loss"
            elif direct_rank_chk is None and wi_v <= 1e-12:
                infl = float("inf")
                kind = "catastrophic_rank_loss"
            elif wi_v <= 1e-15:
                infl = float("inf")
                kind = "near_singular_small_w"
            else:
                infl = pi_v / wi_v
                kind = "finite_inflation"
        if ki_v >= 1.0 - 1e-9:
            raw_mult = None
            raw_status = "unidentifiable_Kii_eq_1"
        else:
            raw_mult = math.sqrt(max(0.0, ki_v / (1.0 - ki_v)))
            raw_status = "identifiable"
        rows.append({
            "edge_idx": i,
            "label": edge_labels[i] if edge_labels is not None else str(i),
            "p_i": pi_v,
            "w_i": wi_v,
            "p_over_w": infl if (infl is not None and math.isfinite(infl)) else None,
            "K_ii": ki_v,
            "raw_holdout_sd_mult": raw_mult,
            "raw_holdout_status": raw_status,
            "kind": kind,
            "direct_rank_small_w_check": direct_rank_chk,
            "direct_sv_min_small_w_check": direct_sv_min_chk,
        })

    rows_sorted = sorted(rows, key=lambda r: (1e30 if r["p_over_w"] is None else r["p_over_w"]), reverse=True)
    cond_full = float(sv[0] / sv[-1])
    H_inv = np.linalg.inv(S.T @ S)
    top_verified = []
    for rec in rows_sorted[:15]:
        idx = rec["edge_idx"]
        mask = np.ones(m, dtype=bool)
        mask[idx] = False
        info_d = projected_information(A[mask], Z[mask])
        sv_min_d = float(info_d["sv_PiZ"][-1]) if len(info_d["sv_PiZ"]) >= q else 0.0
        cond_d = float(info_d["sv_PiZ"][0] / sv_min_d) if info_d["rank_PiZ"] == q and sv_min_d > 1e-12 else None
        rec_out = dict(rec)
        rec_out["direct_rank_after_delete"] = info_d["rank_PiZ"]
        rec_out["direct_sv_min_after_delete"] = sv_min_d
        rec_out["direct_cond_after_delete"] = cond_d
        if rec["kind"] == "finite_inflation" and info_d["rank_PiZ"] == q:
            d_i = S[idx]
            var_pre = float(d_i @ H_inv @ d_i)
            var_post = float(d_i @ np.linalg.inv(info_d["H"]) @ d_i)
            rec_out["attainer_var_pre"] = var_pre
            rec_out["attainer_var_post"] = var_post
            rec_out["attainer_var_ratio_direct"] = var_post / max(var_pre, 1e-15)
        top_verified.append(rec_out)

    pos_finite = [r["p_over_w"] for r in rows if r["kind"] == "finite_inflation" and r["p_over_w"] is not None]
    all_finite_with_zero_as_1 = [1.0 if r["kind"] == "zero_contrast" else r["p_over_w"] for r in rows if r["p_over_w"] is not None]
    max_infl = rows_sorted[0]["p_over_w"] if rows_sorted else 1.0
    return {
        "full_rank_PiZ": True,
        "rank_PiZ": rank_S,
        "q": q,
        "contrast_dim": d_contrast,
        "joint_rank_AZ": k_joint,
        "raw_pigeonhole_sd_lb": math.sqrt(k_joint / max(1, m - k_joint)) if m > k_joint else None,
        "tr_Pi": tr_Pi,
        "tr_P": tr_P,
        "contrast_pigeonhole_lb": pigeonhole_lb if math.isfinite(pigeonhole_lb) else None,
        "n_positive_contrast_rows": len(pos_finite),
        "n_zero_contrast_pi_0": sum(1 for r in rows if r["kind"] == "zero_contrast"),
        "n_catastrophic_wi_0": sum(1 for r in rows if r["kind"] == "catastrophic_rank_loss"),
        "n_raw_unidentifiable_Kii_1": sum(1 for r in rows if r["raw_holdout_sd_mult"] is None),
        "max_p_over_w": max_infl,
        "p90_positive_contrast_p_over_w": float(np.quantile(pos_finite, 0.90)) if pos_finite else None,
        "median_positive_contrast_p_over_w": float(np.median(pos_finite)) if pos_finite else None,
        "median_all_assays_zero_contrast_as_1": float(np.median(all_finite_with_zero_as_1)) if all_finite_with_zero_as_1 else None,
        "cond_PiZ_full": cond_full,
        "sv_PiZ_max": float(sv[0]),
        "sv_PiZ_min": float(sv[-1]),
        "principal_angle_nuisance_inflation": pa,
        "pigeonhole_verified": (max_infl is None) or (max_infl >= pigeonhole_lb - 1e-6),
        "top15_fragile_assays": top_verified,
    }


def scalable_full_graph_dropout_audit(
    edges: np.ndarray,
    Z: np.ndarray,
    edge_labels: list[str] | None = None,
) -> dict[str, Any]:
    """O(m q^2 + v^3) matrix-free §11 dropout audit + exact §15 principal-angle V = 1/sigma_min(Pi U_Z)^2."""
    m, q = Z.shape
    verts = sorted(set(int(u) for e in edges for u in e))
    v = len(verts)
    v_map = {u: idx for idx, u in enumerate(verts)}
    u_idx = np.array([v_map[int(e[0])] for e in edges], dtype=int)
    w_idx = np.array([v_map[int(e[1])] for e in edges], dtype=int)

    G = np.zeros((v, v), dtype=np.float64)
    np.add.at(G, (u_idx, u_idx), 1.0)
    np.add.at(G, (w_idx, w_idx), 1.0)
    np.add.at(G, (u_idx, w_idx), 1.0)
    np.add.at(G, (w_idx, u_idx), 1.0)
    evals_G, evecs_G = np.linalg.eigh(G)
    tol_G = 1e-10 * max(1.0, float(evals_G[-1]) if v else 1.0)
    keep_G = evals_G > tol_G
    rank_A = int(np.sum(keep_G))
    G_pinv = (evecs_G[:, keep_G] / evals_G[keep_G]) @ evecs_G[:, keep_G].T

    p_diag = np.clip(1.0 - (G_pinv[u_idx, u_idx] + G_pinv[w_idx, w_idx] + 2.0 * G_pinv[u_idx, w_idx]), 0.0, 1.0)

    def apply_Pi(M_in: np.ndarray) -> np.ndarray:
        AtM = np.zeros((v, M_in.shape[1]), dtype=np.float64)
        np.add.at(AtM, u_idx, M_in)
        np.add.at(AtM, w_idx, M_in)
        B_m = G_pinv @ AtM
        return M_in - B_m[u_idx] - B_m[w_idx]

    S = apply_Pi(Z)
    U_s, sv, _ = np.linalg.svd(S, full_matrices=False)
    tol_S = 1e-10 * max(1.0, float(sv[0]) if len(sv) else 1.0)
    rank_S = int(np.sum(sv > tol_S))

    U_Z, sv_raw, _ = np.linalg.svd(Z, full_matrices=False)
    cond_Z_raw = float(sv_raw[0] / sv_raw[-1]) if len(sv_raw) == q and sv_raw[-1] > 1e-12 else None
    sv_ang = np.linalg.svd(apply_Pi(U_Z), compute_uv=False)
    s_min_ang = float(sv_ang[-1])
    V_exact = float(1.0 / (s_min_ang * s_min_ang)) if s_min_ang > 1e-12 else None

    if rank_S < q:
        return {"n_edges": m, "n_active_vertices": v, "rank_A": rank_A, "contrast_dim": m - rank_A, "full_rank_PiZ": False, "rank_PiZ": rank_S}

    U_r = U_s[:, :rank_S]
    w_diag = p_diag - np.sum(U_r * U_r, axis=1)
    tr_Pi = float(np.sum(p_diag))
    tr_P = float(np.sum(w_diag))
    pigeonhole_lb = tr_Pi / max(tr_P, 1e-12) if tr_P > 1e-9 else None
    cond_PiZ = float(sv[0] / sv[-1])

    infl = np.where(p_diag <= 1e-10, 1.0, np.where(w_diag <= 1e-12, np.inf, p_diag / np.maximum(w_diag, 1e-15)))
    order = np.argsort(np.where(np.isfinite(infl), infl, 1e30))[::-1]
    top15 = [
        {"edge_idx": int(i), "label": edge_labels[int(i)] if edge_labels is not None else str(int(i)),
         "p_i": float(p_diag[int(i)]), "w_i": float(w_diag[int(i)]),
         "p_over_w": float(infl[int(i)]) if math.isfinite(float(infl[int(i)])) else None}
        for i in order[:15]
    ]
    pos_finite = infl[(p_diag > 1e-10) & np.isfinite(infl)]
    max_infl = float(infl[order[0]]) if (m > 0 and math.isfinite(float(infl[order[0]]))) else None
    return {
        "n_edges": m,
        "n_active_vertices": v,
        "rank_A": rank_A,
        "contrast_dim": m - rank_A,
        "full_rank_PiZ": True,
        "rank_PiZ": rank_S,
        "q": q,
        "tr_Pi": tr_Pi,
        "tr_P": tr_P,
        "contrast_pigeonhole_lb": pigeonhole_lb,
        "n_positive_contrast_rows": int(len(pos_finite)),
        "n_zero_contrast_pi_0": int(np.sum(p_diag <= 1e-10)),
        "n_catastrophic_wi_0": int(np.sum((p_diag > 1e-10) & (w_diag <= 1e-12))),
        "max_p_over_w": max_infl,
        "p90_positive_contrast_p_over_w": float(np.quantile(pos_finite, 0.90)) if len(pos_finite) else None,
        "median_positive_contrast_p_over_w": float(np.median(pos_finite)) if len(pos_finite) else None,
        "median_all_assays_zero_contrast_as_1": float(np.median(infl[np.isfinite(infl)])) if np.any(np.isfinite(infl)) else None,
        "cond_Z_raw": cond_Z_raw,
        "cond_PiZ_full": cond_PiZ,
        "cond_blowup_ratio": (cond_PiZ / cond_Z_raw) if (cond_Z_raw is not None and cond_Z_raw > 1e-12) else None,
        "principal_angle_nuisance_inflation": {
            "V_exact": V_exact,
            "sigma_min_Pi_UZ": s_min_ang,
            "kappa_ratio_sq_lb": ((cond_PiZ / cond_Z_raw) ** 2) if (cond_Z_raw is not None and cond_Z_raw > 1e-12) else None,
        },
        "sv_PiZ_max": float(sv[0]),
        "sv_PiZ_min": float(sv[-1]),
        "pigeonhole_verified": (max_infl is None) or (pigeonhole_lb is None) or (max_infl >= pigeonhole_lb - 1e-6),
        "top15_fragile_assays": top15,
    }


# ---------------------------------------------------------------------------
# 4. Real-Screen Loaders (Norman 2019 & Replogle 2022 x Horlbeck 2018)
# ---------------------------------------------------------------------------


def load_norman_npz(npz_path: Path, r_dim: int = 10) -> dict[str, Any]:
    d = np.load(npz_path, allow_pickle=False)
    pert_kind = d["pert_kind"]
    pert_gene1 = d["pert_gene1"]
    pert_gene2 = d["pert_gene2"]
    is_hvg = d["is_top2000_sc_var"].astype(bool)
    deltas = d["delta_ols"][:, is_hvg].astype(np.float64)

    single_idx = np.where(pert_kind == "single")[0]
    double_idx = np.where(pert_kind == "double")[0]

    gene_to_spos: dict[str, int] = {}
    X_full_singles: list[np.ndarray] = []
    single_names: list[str] = []
    for k_i, p_i in enumerate(single_idx):
        g = str(pert_gene1[p_i])
        gene_to_spos[g] = k_i
        X_full_singles.append(deltas[p_i])
        single_names.append(g)
    X_full = np.asarray(X_full_singles, dtype=np.float64)
    _, _, Vt_s = np.linalg.svd(X_full, full_matrices=False)
    V_r = Vt_s[:r_dim].T
    X_low = X_full @ V_r

    edges, edge_labels, Y_epistasis, eps_norms, mag_prods = [], [], [], [], []
    for p_i in double_idx:
        g1, g2 = str(pert_gene1[p_i]), str(pert_gene2[p_i])
        if g1 in gene_to_spos and g2 in gene_to_spos:
            i, j = gene_to_spos[g1], gene_to_spos[g2]
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            e_vec = deltas[p_i] - (X_full[i] + X_full[j])
            edges.append((a, b))
            edge_labels.append(f"{single_names[a]}+{single_names[b]}")
            Y_epistasis.append(e_vec @ V_r)
            eps_norms.append(float(np.linalg.norm(e_vec)))
            mag_prods.append(float(np.linalg.norm(X_full[i]) * np.linalg.norm(X_full[j])))

    return {
        "name": "Norman2019_CRISPRa",
        "sha256": sha256_file(npz_path),
        "X_full": X_full,
        "X_low": X_low,
        "edges": np.asarray(edges, dtype=int),
        "edge_labels": edge_labels,
        "Y_target": np.asarray(Y_epistasis, dtype=np.float64),
        "y_scalar": np.asarray(eps_norms, dtype=np.float64),
        "mag_prod": np.asarray(mag_prods, dtype=np.float64),
    }


def load_replogle_horlbeck(b3_dir: Path, r_dim: int = 10, max_pairs_active: int = 400, seed: int = 42) -> dict[str, Any]:
    zip_p = b3_dir / "GI_map_treeview.zip"
    meta_p = b3_dir / "annotated_embedding_coordinates.csv"
    expr_p = b3_dir / "clustered_mean_gene_expression_figs2-4.csv.gz"
    hashes = {zip_p.name: sha256_file(zip_p), meta_p.name: sha256_file(meta_p), expr_p.name: sha256_file(expr_p)}

    with zipfile.ZipFile(zip_p) as zf:
        with zf.open("GI_map_treeview/K562 gene-level map/K562_gene.cdt") as f:
            lines = [l.decode("utf-8").rstrip("\r\n").split("\t") for l in f]
    row_genes = [r[1] for r in lines[3:]]
    col_genes = lines[0][4:]
    assert row_genes == col_genes, "K562_gene.cdt row/col gene order mismatch!"
    n_h = len(row_genes)
    gi_mat = np.full((n_h, n_h), np.nan, dtype=np.float64)
    for i, r_line in enumerate(lines[3:]):
        for j, v_str in enumerate(r_line[4:]):
            if v_str != "" and v_str.lower() != "nan":
                gi_mat[i, j] = float(v_str)

    meta: dict[str, str] = {}
    with meta_p.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            meta[row["gene_transcript"]] = row["gene"]

    with gzip.open(expr_p, "rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        _ = next(reader)
        _ = next(reader)
        perts = header[2:]
        rows = [[float(x) if x != "" else 0.0 for x in r_line[2:]] for r_line in reader]
    X_expr = np.asarray(rows, dtype=np.float64)
    pert_genes = [meta.get(p, p.split("_")[1] if "_" in p else p) for p in perts]

    horlbeck_set = set(row_genes)
    non_h_cols = [c for c, g in enumerate(pert_genes) if g not in horlbeck_set]
    U_basis, _, _ = np.linalg.svd(X_expr[:, non_h_cols], full_matrices=False)
    U_r = U_basis[:, :r_dim]

    gene_cols: dict[str, list[int]] = {}
    for c, g in enumerate(pert_genes):
        if g in horlbeck_set:
            gene_cols.setdefault(g, []).append(c)
    shared_genes = sorted(gene_cols.keys())
    h_idx_map = {g: i for i, g in enumerate(row_genes)}
    X_full = np.array([X_expr[:, gene_cols[g]].mean(axis=1) for g in shared_genes], dtype=np.float64)
    X_low = X_full @ U_r

    all_edges, all_labels, all_y, all_mag = [], [], [], []
    for i in range(len(shared_genes)):
        hi = h_idx_map[shared_genes[i]]
        for j in range(i + 1, len(shared_genes)):
            hj = h_idx_map[shared_genes[j]]
            val = gi_mat[hi, hj]
            if np.isfinite(val):
                all_edges.append((i, j))
                all_labels.append(f"{shared_genes[i]}+{shared_genes[j]}")
                all_y.append(float(val))
                all_mag.append(float(np.linalg.norm(X_full[i]) * np.linalg.norm(X_full[j])))

    rng = np.random.default_rng(seed)
    n_total = len(all_edges)
    sub_genes = set(rng.choice(len(shared_genes), size=min(60, len(shared_genes)), replace=False).tolist())
    sub_idx = [k for k, (a, b) in enumerate(all_edges) if a in sub_genes and b in sub_genes]
    if len(sub_idx) > max_pairs_active:
        sub_idx = rng.choice(sub_idx, size=max_pairs_active, replace=False).tolist()
    sub_edges = np.array([all_edges[k] for k in sub_idx], dtype=int)
    sub_y = np.array([all_y[k] for k in sub_idx], dtype=np.float64)
    return {
        "name": "Replogle2022_x_Horlbeck2018_CRISPRi",
        "sha256_inputs": hashes,
        "n_shared_genes": len(shared_genes),
        "n_total_pairs": n_total,
        "n_genes_used_subgraph": len(set(int(u) for e in sub_edges for u in e)),
        "n_pairs_used_subgraph": int(len(sub_edges)),
        "all_edges_full": np.array(all_edges, dtype=int),
        "all_labels_full": all_labels,
        "X_full": X_full,
        "X_low": X_low,
        "edges": sub_edges,
        "edge_labels": [all_labels[k] for k in sub_idx],
        "Y_target": sub_y[:, None],
        "y_scalar": np.abs(sub_y),
        "mag_prod": np.array([all_mag[k] for k in sub_idx], dtype=np.float64),
    }


def controlled_norman_isomorphic_thinning(
    norman_edges: np.ndarray,
    rh_X_low: np.ndarray,
    n_trials: int = 10,
    seed: int = 999,
) -> dict[str, Any]:
    """Compare Norman's EXACT 131-edge/73-vertex topology vs complete K_73 on the IDENTICAL 10 Replogle gene sets!

    Isolates pure graph-density thinning from screen-specific feature geometry on matched vertices/features.
    """
    topo_n = analyze_graph_topology(norman_edges)
    v_n = topo_n["n_active_vertices"]
    v_map = topo_n["vertex_to_col"]
    reindexed = np.array([[v_map[int(u)], v_map[int(w)]] for u, w in norman_edges], dtype=int)
    A_n = topo_n["A"]
    k73_edges = np.array(list(combinations(range(v_n), 2)), dtype=int)

    rng = np.random.default_rng(seed)
    thin_max, thin_med, thin_v, thin_cond = [], [], [], []
    comp_max, comp_med, comp_v, comp_cond = [], [], [], []
    n_full_rank_thin = 0
    for _ in range(n_trials):
        g_idx = rng.choice(rh_X_low.shape[0], size=v_n, replace=False)
        X_sub = rh_X_low[g_idx]
        Z_thin = build_svec_matrix(X_sub, reindexed)
        aud_thin = single_assay_deletion_audit(A_n, Z_thin)
        Z_comp = build_svec_matrix(X_sub, k73_edges)
        aud_comp = scalable_full_graph_dropout_audit(k73_edges, Z_comp)
        if aud_comp["full_rank_PiZ"]:
            comp_max.append(aud_comp["max_p_over_w"])
            comp_med.append(aud_comp["median_positive_contrast_p_over_w"])
            comp_v.append(aud_comp["principal_angle_nuisance_inflation"]["V_exact"])
            comp_cond.append(aud_comp["cond_PiZ_full"])
        if aud_thin["full_rank_PiZ"]:
            n_full_rank_thin += 1
            thin_max.append(aud_thin["max_p_over_w"])
            thin_med.append(aud_thin["median_positive_contrast_p_over_w"])
            thin_v.append(aud_thin["principal_angle_nuisance_inflation"]["V_exact"])
            thin_cond.append(aud_thin["cond_PiZ_full"])
    return {
        "n_trials": n_trials,
        "graph_n_vertices": v_n,
        "thinned_n_edges": int(len(reindexed)),
        "complete_K73_n_edges": int(len(k73_edges)),
        "thinned_n_full_rank": n_full_rank_thin,
        "thinned_max_p_over_w_median": float(np.median(thin_max)) if thin_max else None,
        "thinned_max_p_over_w_min": float(np.min(thin_max)) if thin_max else None,
        "thinned_max_p_over_w_max": float(np.max(thin_max)) if thin_max else None,
        "thinned_pos_contrast_median_p_over_w_median": float(np.median(thin_med)) if thin_med else None,
        "thinned_principal_angle_V_exact_median": float(np.median(thin_v)) if thin_v else None,
        "thinned_cond_PiZ_median": float(np.median(thin_cond)) if thin_cond else None,
        "complete_K73_max_p_over_w_median": float(np.median(comp_max)) if comp_max else None,
        "complete_K73_pos_contrast_median_p_over_w_median": float(np.median(comp_med)) if comp_med else None,
        "complete_K73_principal_angle_V_exact_median": float(np.median(comp_v)) if comp_v else None,
        "complete_K73_cond_PiZ_median": float(np.median(comp_cond)) if comp_cond else None,
    }


# ---------------------------------------------------------------------------
# 5. V10: Sealed-Panel Nuisance Invariance + Extended-Lambda Sensitivity
# ---------------------------------------------------------------------------


def fit_ridge_cv(Z_tr: np.ndarray, Y_tr: np.ndarray, lambdas: tuple[float, ...]) -> tuple[np.ndarray, float]:
    U, s, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    UtY = U.T @ Y_tr
    best_lam, best_loo = lambdas[0], float("inf")
    for lam in lambdas:
        filt = (s * s) / (s * s + lam)
        Y_hat = U @ (filt[:, None] * UtY)
        h_diag = np.sum((U * U) * filt[None, :], axis=1)
        denom = np.maximum(1e-6, 1.0 - h_diag)
        loo_err = float(np.mean(np.sum(((Y_tr - Y_hat) / denom[:, None]) ** 2, axis=1)))
        if loo_err < best_loo:
            best_loo = loo_err
            best_lam = lam
    s_inv = s / (s * s + best_lam)
    return Vt.T @ (s_inv[:, None] * UtY), float(best_lam)


def fit_projected_ridge_press(
    A_tr: np.ndarray,
    Z_tr: np.ndarray,
    Y_tr: np.ndarray,
    lambdas: tuple[float, ...],
) -> tuple[np.ndarray, float]:
    """Exact physical-assay projected LOO PRESS (§12)."""
    Pi_tr, d_tr = projector_nuisance(A_tr)
    q = Z_tr.shape[1]
    if d_tr <= 2:
        return np.zeros((q, Y_tr.shape[1]), dtype=np.float64), 1.0
    S = Pi_tr @ Z_tr
    H = S.T @ S
    p_diag = np.diag(Pi_tr)
    best_lam, best_press = lambdas[0], float("inf")
    eye_q = np.eye(q, dtype=np.float64)
    for lam in lambdas:
        P_lam = Pi_tr - S @ np.linalg.solve(H + lam * eye_q, S.T)
        plam_diag = np.diag(P_lam)
        mask = (p_diag > 1e-10) & (plam_diag > 1e-10)
        if int(np.sum(mask)) < 3:
            continue
        res = P_lam @ Y_tr
        scale = np.sqrt(p_diag[mask]) / plam_diag[mask]
        r_loo = scale[:, None] * res[mask]
        press = float(np.sum(r_loo * r_loo))
        if press < best_press:
            best_press = press
            best_lam = lam
    W_best = np.linalg.solve(H + best_lam * eye_q, S.T @ Y_tr)
    return W_best, float(best_lam)


def run_v10_invariance_and_lambda_sensitivity(
    data: dict[str, Any],
    n_train: int,
    n_sealed: int,
    min_d_test: int,
    n_seeds: int = 5,
) -> dict[str, Any]:
    """Verify §12 exact nuisance invariance + compare locked grid (<=100) vs extended grid (<=1e4)."""
    X_low, edges, Y_target = data["X_low"], data["edges"], data["Y_target"]
    topo = analyze_graph_topology(edges)
    A_all = topo["A"]
    Z_all = build_svec_matrix(X_low, edges)
    m = len(edges)

    out: dict[str, Any] = {}
    for grid_name, lgrid in [
        ("locked_grid_max_100", (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)),
        ("extended_grid_max_10000", (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)),
    ]:
        rows = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(3000 + seed)
            sealed, rem, d_test = [], [], 0
            for _ in range(200):
                perm = rng.permutation(m).tolist()
                _, dt = projector_nuisance(A_all[perm[:n_sealed]])
                if dt >= min_d_test:
                    sealed, rem, d_test = perm[:n_sealed], perm[n_sealed:], dt
                    break
            if d_test == 0:
                continue
            Pi_te, _ = projector_nuisance(A_all[sealed])
            tr = rem[:n_train]
            rng_nuis = np.random.default_rng(7000 + seed)
            Y_nuis = Y_target + A_all @ rng_nuis.normal(scale=2.0, size=(A_all.shape[1], Y_target.shape[1]))

            W_raw, lam_raw = fit_ridge_cv(Z_all[tr], Y_target[tr], lgrid)
            W_pi, lam_pi = fit_projected_ridge_press(A_all[tr], Z_all[tr], Y_target[tr], lgrid)
            W_raw_n, _ = fit_ridge_cv(Z_all[tr], Y_nuis[tr], lgrid)
            W_pi_n, _ = fit_projected_ridge_press(A_all[tr], Z_all[tr], Y_nuis[tr], lgrid)

            Y_te, Y_te_n, Z_te = Y_target[sealed], Y_nuis[sealed], Z_all[sealed]
            res_pi = Pi_te @ (Z_te @ W_pi - Y_te)
            res_pi_n = Pi_te @ (Z_te @ W_pi_n - Y_te_n)
            inv_diff = float(np.max(np.abs(res_pi - res_pi_n)))
            rows.append({
                "d_test": d_test,
                "lam_raw": lam_raw,
                "lam_pi": lam_pi,
                "zero_baseline_proj_mse": float(np.sum((Pi_te @ Y_te) ** 2) / d_test),
                "raw_clean_proj_mse": float(np.sum((Pi_te @ (Z_te @ W_raw - Y_te)) ** 2) / d_test),
                "pi_clean_proj_mse": float(np.sum(res_pi ** 2) / d_test),
                "raw_nuis_proj_mse": float(np.sum((Pi_te @ (Z_te @ W_raw_n - Y_te_n)) ** 2) / d_test),
                "pi_nuis_proj_mse": float(np.sum(res_pi_n ** 2) / d_test),
                "pi_nuis_invariance_max_abs_diff": inv_diff,
            })
        assert len(rows) == n_seeds, f"V10 failed to obtain {n_seeds} valid seeds on {grid_name}: got {len(rows)}"
        out[grid_name] = {
            "n_valid_seeds": len(rows),
            "median_lam_raw": float(np.median([r["lam_raw"] for r in rows])),
            "median_lam_pi": float(np.median([r["lam_pi"] for r in rows])),
            "mean_zero_baseline_proj_mse": float(np.mean([r["zero_baseline_proj_mse"] for r in rows])),
            "mean_raw_clean_proj_mse": float(np.mean([r["raw_clean_proj_mse"] for r in rows])),
            "mean_pi_clean_proj_mse": float(np.mean([r["pi_clean_proj_mse"] for r in rows])),
            "mean_raw_nuis_proj_mse": float(np.mean([r["raw_nuis_proj_mse"] for r in rows])),
            "mean_pi_nuis_proj_mse": float(np.mean([r["pi_nuis_proj_mse"] for r in rows])),
            "max_pi_nuis_invariance_diff": float(np.max([r["pi_nuis_invariance_max_abs_diff"] for r in rows])),
        }
    return out


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Cold Verifier for Combinatorial Pair-Design Paper")
    parser.add_argument("--mode", choices=("exact-only", "full"), default="exact-only")
    parser.add_argument("--norman-npz", type=Path, default=None)
    parser.add_argument("--b3-data-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=Path("q2_paper_verified.json"))
    parser.add_argument("--allow-unfrozen-hashes", action="store_true", help="Skip frozen SHA-256 digest assertions")
    args = parser.parse_args()

    t0 = time.time()
    report: dict[str, Any] = {
        "script": "verify_q2_paper.py",
        "mode": args.mode,
        "proved_theorem_certificates": {
            "V1_unrestricted_minimum_m0": verify_v1_unrestricted_minimum(),
            "V2_fixed_vertex_and_bipartite": verify_v2_fixed_vertex_and_bipartite(),
            "V3_erasure_min_vertices": verify_v3_erasure_theorem_min_vertices(),
            "V4_global_one_erasure_m1_exact_fraction": verify_v4_global_one_erasure_exact_fraction(),
            "V5_constrained_rigidity_reduction": verify_v5_constrained_rigidity_reduction(),
            "V6_global_two_erasure_m2_mod_and_chain": verify_v6_global_two_erasure(),
            "V7_precision_press_batch_identities": verify_v7_precision_press_batch_identities(),
        },
        "real_data_fragility_audits": {},
        "invariance_and_falsification_diagnostics": {},
    }

    if args.mode == "full":
        if args.norman_npz is None or not args.norman_npz.exists():
            raise SystemExit("--mode full requires --norman-npz pointing to norman2019_pseudobulk.npz")
        if args.b3_data_dir is None or not args.b3_data_dir.exists():
            raise SystemExit("--mode full requires --b3-data-dir pointing to b3_data/ (fail-closed)")
        norman = load_norman_npz(args.norman_npz, r_dim=10)
        if not args.allow_unfrozen_hashes:
            assert norman["sha256"] == FROZEN_INPUT_SHA256["norman2019_pseudobulk.npz"], (
                f"Norman SHA-256 mismatch: {norman['sha256']}"
            )
        topo_n = analyze_graph_topology(norman["edges"])
        Z_n = build_svec_matrix(norman["X_low"], norman["edges"])
        aud_n = single_assay_deletion_audit(topo_n["A"], Z_n, norman["edge_labels"])

        # Direct §12 unit-contrast physical PRESS check on Norman 2019 (sample of 15 positive-contrast rows)
        Pi_n, _ = projector_nuisance(topo_n["A"])
        S_n = Pi_n @ Z_n
        H_n = S_n.T @ S_n
        p_n = np.diag(Pi_n)
        lam_chk = 1.0
        P_lam_n = Pi_n - S_n @ np.linalg.solve(H_n + lam_chk * np.eye(Z_n.shape[1]), S_n.T)
        r_lam_n = P_lam_n @ norman["Y_target"]
        norman_press_max_diff = 0.0
        pos_idx_n = [i for i in range(len(p_n)) if p_n[i] > 1e-9][:15]
        for i in pos_idx_n:
            mask = np.ones(len(p_n), dtype=bool)
            mask[i] = False
            A_m, Z_m, Y_m = topo_n["A"][mask], Z_n[mask], norman["Y_target"][mask]
            Pi_m, _ = projector_nuisance(A_m)
            S_m = Pi_m @ Z_m
            W_m = np.linalg.solve(S_m.T @ S_m + lam_chk * np.eye(Z_n.shape[1]), S_m.T @ Y_m)
            a_m, *_ = np.linalg.lstsq(A_m, Y_m - Z_m @ W_m, rcond=None)
            u_c = Pi_n[:, i] / math.sqrt(p_n[i])
            unit_direct = u_c @ (norman["Y_target"] - (topo_n["A"] @ a_m + Z_n @ W_m))
            unit_fast = math.sqrt(p_n[i]) * r_lam_n[i] / P_lam_n[i, i]
            norman_press_max_diff = max(norman_press_max_diff, float(np.max(np.abs(unit_direct - unit_fast))))
        assert norman_press_max_diff < 1e-10, f"Norman unit-contrast PRESS mismatch: {norman_press_max_diff}"

        report["real_data_fragility_audits"]["norman2019"] = {
            "sha256_input": norman["sha256"],
            "topology": {k: v for k, v in topo_n.items() if k not in ("A", "vertex_to_col")},
            "dropout_audit": aud_n,
            "unit_contrast_press_direct_refit_max_diff": norman_press_max_diff,
        }
        report["invariance_and_falsification_diagnostics"]["norman2019_invariance_lambda"] = (
            run_v10_invariance_and_lambda_sensitivity(norman, n_train=62, n_sealed=35, min_d_test=4, n_seeds=5)
        )

        rh = load_replogle_horlbeck(args.b3_data_dir, r_dim=10, max_pairs_active=400, seed=42)
        if not args.allow_unfrozen_hashes:
            for fname, digest in rh["sha256_inputs"].items():
                assert digest == FROZEN_INPUT_SHA256[fname], f"{fname} SHA-256 mismatch: {digest}"
        Z_rh_full = build_svec_matrix(rh["X_low"], rh["all_edges_full"])
        aud_rh_full = scalable_full_graph_dropout_audit(rh["all_edges_full"], Z_rh_full, rh["all_labels_full"])
        topo_rh_sub = analyze_graph_topology(rh["edges"])
        Z_rh_sub = build_svec_matrix(rh["X_low"], rh["edges"])
        aud_rh_sub = single_assay_deletion_audit(topo_rh_sub["A"], Z_rh_sub, rh["edge_labels"])
        thin_ctrl = controlled_norman_isomorphic_thinning(norman["edges"], rh["X_low"], n_trials=10, seed=999)
        report["real_data_fragility_audits"]["replogle_horlbeck"] = {
            "sha256_inputs": rh["sha256_inputs"],
            "full_graph_49455_audit": aud_rh_full,
            "subgraph_400_topology": {k: v for k, v in topo_rh_sub.items() if k not in ("A", "vertex_to_col")},
            "subgraph_400_audit": aud_rh_sub,
            "controlled_norman_isomorphic_thinning_10trials": thin_ctrl,
        }
        report["invariance_and_falsification_diagnostics"]["replogle_sub400_invariance_lambda"] = (
            run_v10_invariance_and_lambda_sensitivity(rh, n_train=120, n_sealed=80, min_d_test=15, n_seeds=5)
        )

    report["all_theorem_certificates_passed"] = all(
        v["passed"] for v in report["proved_theorem_certificates"].values()
    )
    report["elapsed_s"] = time.time() - t0
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "all_theorem_certificates_passed": report["all_theorem_certificates_passed"],
        "mode": args.mode,
        "elapsed_s": round(report["elapsed_s"], 2),
        "out_json": str(args.out_json),
    }, indent=2))
    assert report["all_theorem_certificates_passed"], "One or more theorem certificates failed!"


if __name__ == "__main__":
    main()
