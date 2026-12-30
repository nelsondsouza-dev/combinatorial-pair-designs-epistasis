"""
Real split-half single-perturbation replicate check for Proposition 2(3)
  eta = ||Delta H^{-1/2}||_2 < 1
on Norman et al. (2019) K562 CRISPRa single-cell data (scPerturb Zenodo 13350497).

Streaming chunked HDF5 reader: peak RAM < 1.2 GB (zero full-matrix duplication).
Zero fabricated data. Cleans up downloaded .h5ad immediately after saving JSON.
"""
import hashlib
import json
import os
import re
import subprocess
import time
from itertools import combinations

import h5py
import numpy as np

T0 = time.time()
URL = "https://zenodo.org/records/13350497/files/NormanWeissman2019_filtered.h5ad?download=1"
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "noisy_x_split_half.json")
TMP_DIR = "/tmp/q2_noisy_x"
os.makedirs(TMP_DIR, exist_ok=True)
H5AD = os.path.join(TMP_DIR, "NormanWeissman2019_filtered.h5ad")


def read_h5_str_array(ds):
    arr = ds[()]
    return np.asarray([x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr], dtype=object)


def read_obs_col(obs_grp, name):
    node = obs_grp[name]
    if isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
        cats = read_h5_str_array(node["categories"])
        codes = node["codes"][()]
        return cats[codes]
    return read_h5_str_array(node)


def parse_pert(p):
    s = str(p).strip()
    if s.lower() in ("control", "ctrl", "non-targeting", ""):
        return ("ctrl", ())
    parts = [t for t in re.split(r"[_+]", s) if t and t.lower() not in ("control", "ctrl")]
    if len(parts) == 1:
        return ("single", (parts[0],))
    if len(parts) == 2:
        g1, g2 = sorted(parts)
        if g1 == g2:
            return ("single", (g1,))
        return ("double", (g1, g2))
    return ("other", tuple(parts))


try:
    if not os.path.exists(H5AD):
        print(f"[download] curl {URL} ...", flush=True)
        subprocess.run(
            ["curl", "-fSL", "--retry", "2", "--max-time", "600", "-o", H5AD, URL],
            check=True,
        )

    sha = hashlib.sha256()
    with open(H5AD, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    h5_sha = sha.hexdigest()
    h5_bytes = os.path.getsize(H5AD)
    print(f"[download] size={h5_bytes} sha256={h5_sha} elapsed={time.time()-T0:.1f}s", flush=True)

    with h5py.File(H5AD, "r") as f:
        obs_keys = list(f["obs"].keys())
        perts = read_obs_col(f["obs"], "perturbation" if "perturbation" in obs_keys else "condition")
        batch_col = next((c for c in ["gemgroup", "batch", "lane", "channel", "replicate"] if c in obs_keys), None)
        batches = read_obs_col(f["obs"], batch_col) if batch_col else np.zeros(len(perts), dtype=object)

        parsed = [parse_pert(p) for p in perts]
        kinds = np.asarray([x[0] for x in parsed])
        p_g1 = np.asarray([x[1][0] if len(x[1]) >= 1 else "" for x in parsed])
        p_g2 = np.asarray([x[1][1] if len(x[1]) >= 2 else "" for x in parsed])

        single_genes = sorted(set(p_g1[kinds == "single"]))
        single_set = set(single_genes)
        gene_to_idx = {g: i for i, g in enumerate(single_genes)}
        double_pairs = sorted(set(
            (a, b) for k, a, b in zip(kinds, p_g1, p_g2)
            if k == "double" and a in single_set and b in single_set and a != b
        ))
        keep_mask = (kinds == "ctrl") | (kinds == "single") | (
            (kinds == "double") & np.isin(p_g1, single_genes) & np.isin(p_g2, single_genes)
        )
        sc_mask = (kinds == "ctrl") | (kinds == "single")
        print(f"[parse] ctrl={int((kinds=='ctrl').sum())} singles={len(single_genes)} doubles={len(double_pairs)} keep={int(keep_mask.sum())} ctrl+single={int(sc_mask.sum())}", flush=True)

        x_grp = f["layers"]["counts"] if ("layers" in f and "counts" in f["layers"]) else f["X"]
        x_src = "layers/counts" if ("layers" in f and "counts" in f["layers"]) else "X"
        indptr = x_grp["indptr"][()]
        n_rows, n_cols = tuple(int(v) for v in x_grp.attrs["shape"])
        enc = x_grp.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode("utf-8")
        assert enc in ("csr_matrix", "csc_matrix"), f"Unexpected encoding: {enc}"
        sample_d = x_grp["data"][: min(5000, len(x_grp["data"]))]
        is_int_like = bool(np.allclose(sample_d, np.round(sample_d)))
        print(f"[h5ad] src={x_src} shape=({n_rows},{n_cols}) enc={enc} int_like={is_int_like}", flush=True)

        data_ds = x_grp["data"]
        idx_ds = x_grp["indices"]

        if enc == "csc_matrix":
            # Pass 1: row sums for log1p(CP10k) across ALL cells (RAM < 10 MB)
            row_sums = np.zeros(n_rows, dtype=np.float64)
            CHUNK_C = 1024
            for cs in range(0, n_cols, CHUNK_C):
                ce = min(n_cols, cs + CHUNK_C)
                a, b = int(indptr[cs]), int(indptr[ce])
                if a == b:
                    continue
                cd = data_ds[a:b].astype(np.float64)
                ri = idx_ds[a:b]
                np.add.at(row_sums, ri, cd)
            inv_scale = np.zeros(n_rows, dtype=np.float64)
            nz_rows = row_sums > 0
            inv_scale[nz_rows] = 10000.0 / row_sums[nz_rows]
            keep_nz = keep_mask & nz_rows
            n_kept_nz = int(keep_nz.sum())
            print(f"[csc] pass1 row_sums done n_kept_nz={n_kept_nz} elapsed={time.time()-T0:.1f}s", flush=True)

            # Pass 2: exact per-gene variance across kept_nz cells (RAM < 50 MB)
            var_g = np.zeros(n_cols, dtype=np.float64)
            for cs in range(0, n_cols, CHUNK_C):
                ce = min(n_cols, cs + CHUNK_C)
                a, b = int(indptr[cs]), int(indptr[ce])
                if a == b:
                    continue
                cd = data_ds[a:b].astype(np.float64)
                ri = idx_ds[a:b]
                ptr = indptr[cs : ce + 1] - a
                for k_col in range(ce - cs):
                    rs, re_ = int(ptr[k_col]), int(ptr[k_col + 1])
                    if rs == re_:
                        continue
                    rows_c = ri[rs:re_]
                    mk = keep_nz[rows_c]
                    if not mk.any():
                        continue
                    vals = cd[rs:re_][mk]
                    if is_int_like:
                        vals = np.log1p(vals * inv_scale[rows_c[mk]])
                    s1 = vals.sum()
                    s2 = (vals * vals).sum()
                    m1 = s1 / n_kept_nz
                    var_g[cs + k_col] = max(0.0, s2 / n_kept_nz - m1 * m1)

            hvg_idx = np.sort(np.argsort(var_g)[::-1][:2000])
            print(f"[hvg] n_kept_nz={n_kept_nz} max_var={var_g[hvg_idx].max():.4f} min_var={var_g[hvg_idx].min():.4f} elapsed={time.time()-T0:.1f}s", flush=True)

            # Pass 3: fill dense float32 matrix ONLY for (ctrl+single) & nz_rows x 2000 HVGs (~557 MB)
            sc_nz_idx = np.where(sc_mask & nz_rows)[0]
            row_remap = np.full(n_rows, -1, dtype=np.int32)
            row_remap[sc_nz_idx] = np.arange(len(sc_nz_idx), dtype=np.int32)
            X_hvg = np.zeros((len(sc_nz_idx), len(hvg_idx)), dtype=np.float32)
            for j, gc in enumerate(hvg_idx):
                a, b = int(indptr[gc]), int(indptr[gc + 1])
                if a == b:
                    continue
                rows_c = idx_ds[a:b]
                mapped = row_remap[rows_c]
                mk = mapped >= 0
                if not mk.any():
                    continue
                vals = data_ds[a:b].astype(np.float64)[mk]
                if is_int_like:
                    vals = np.log1p(vals * inv_scale[rows_c[mk]])
                X_hvg[mapped[mk], j] = vals.astype(np.float32)

            kinds_sc = kinds[sc_nz_idx]
            genes_sc = p_g1[sc_nz_idx]
            batch_sc = batches[sc_nz_idx]
        else:
            # Pass 1: chunked variance across ALL kept cells (CSR)
            sum_g = np.zeros(n_cols, dtype=np.float64)
            sq_g = np.zeros(n_cols, dtype=np.float64)
            n_kept_nz = 0
            CHUNK = 4096
            for s in range(0, n_rows, CHUNK):
                e = min(n_rows, s + CHUNK)
                local_keep = keep_mask[s:e]
                if not local_keep.any():
                    continue
                a, b = int(indptr[s]), int(indptr[e])
                cd = data_ds[a:b].astype(np.float64)
                ci = idx_ds[a:b]
                ptr = indptr[s : e + 1] - a
                for r in np.where(local_keep)[0]:
                    rs, re_ = int(ptr[r]), int(ptr[r + 1])
                    if rs == re_:
                        continue
                    vals = cd[rs:re_]
                    cols = ci[rs:re_]
                    if is_int_like:
                        tot = vals.sum()
                        if tot <= 0:
                            continue
                        vals = np.log1p(vals * (10000.0 / tot))
                    sum_g[cols] += vals
                    sq_g[cols] += vals * vals
                    n_kept_nz += 1

            mean_g = sum_g / n_kept_nz
            var_g = np.maximum(0.0, sq_g / n_kept_nz - mean_g * mean_g)
            hvg_idx = np.sort(np.argsort(var_g)[::-1][:2000])
            hvg_map = np.full(n_cols, -1, dtype=np.int32)
            hvg_map[hvg_idx] = np.arange(len(hvg_idx), dtype=np.int32)
            print(f"[hvg] n_kept_nz={n_kept_nz} max_var={var_g[hvg_idx].max():.4f} min_var={var_g[hvg_idx].min():.4f} elapsed={time.time()-T0:.1f}s", flush=True)

            sc_rows, sc_kinds, sc_genes, sc_batches = [], [], [], []
            for s in range(0, n_rows, CHUNK):
                e = min(n_rows, s + CHUNK)
                local_sc = sc_mask[s:e]
                if not local_sc.any():
                    continue
                a, b = int(indptr[s]), int(indptr[e])
                cd = data_ds[a:b].astype(np.float64)
                ci = idx_ds[a:b]
                ptr = indptr[s : e + 1] - a
                for r in np.where(local_sc)[0]:
                    rs, re_ = int(ptr[r]), int(ptr[r + 1])
                    if rs == re_:
                        continue
                    vals = cd[rs:re_]
                    cols = ci[rs:re_]
                    if is_int_like:
                        tot = vals.sum()
                        if tot <= 0:
                            continue
                        vals = np.log1p(vals * (10000.0 / tot))
                    mapped = hvg_map[cols]
                    hm = mapped >= 0
                    vec = np.zeros(len(hvg_idx), dtype=np.float32)
                    if hm.any():
                        vec[mapped[hm]] = vals[hm].astype(np.float32)
                    sc_rows.append(vec)
                    gr = s + r
                    sc_kinds.append(kinds[gr])
                    sc_genes.append(p_g1[gr])
                    sc_batches.append(batches[gr])

            X_hvg = np.asarray(sc_rows, dtype=np.float32)
            del sc_rows
            kinds_sc = np.asarray(sc_kinds)
            genes_sc = np.asarray(sc_genes)
            batch_sc = np.asarray(sc_batches)

    ctrl_cells = np.where(kinds_sc == "ctrl")[0]
    single_cells = {g: np.where((kinds_sc == "single") & (genes_sc == g))[0] for g in single_genes}
    counts_arr = np.asarray([len(single_cells[g]) for g in single_genes])
    print(f"[matrix] X_hvg={X_hvg.shape} ({X_hvg.nbytes/1e6:.1f} MB) ctrl={len(ctrl_cells)} single_min={counts_arr.min()} med={np.median(counts_arr):.1f} max={counts_arr.max()} elapsed={time.time()-T0:.1f}s", flush=True)

    use_batch = (batch_col is not None) and (len(set(batch_sc[ctrl_cells])) > 1)

    def compute_single_deltas(cell_idx_map, ctrl_idx):
        if not use_batch:
            cmean = X_hvg[ctrl_idx].mean(axis=0, dtype=np.float64)
            return np.asarray([X_hvg[cell_idx_map[g]].mean(axis=0, dtype=np.float64) - cmean for g in single_genes], dtype=np.float64)
        uniq_b = sorted(set(batch_sc[ctrl_idx]))
        fallback = X_hvg[ctrl_idx].mean(axis=0, dtype=np.float64)
        bmean = {}
        for b in uniq_b:
            bm = ctrl_idx[batch_sc[ctrl_idx] == b]
            bmean[b] = X_hvg[bm].mean(axis=0, dtype=np.float64) if len(bm) > 0 else fallback
        # Exact weighted batch subtraction per gene
        rows = []
        for g in single_genes:
            idxs = cell_idx_map[g]
            acc = X_hvg[idxs].sum(axis=0, dtype=np.float64)
            bs = batch_sc[idxs]
            for b in set(bs):
                cnt = int((bs == b).sum())
                acc -= cnt * bmean.get(b, fallback)
            rows.append(acc / len(idxs))
        return np.asarray(rows, dtype=np.float64)

    D_full = compute_single_deltas(single_cells, ctrl_cells)
    _, _, Vt_full = np.linalg.svd(D_full, full_matrices=False)
    V_full = Vt_full[:10].T
    X_full = D_full @ V_full

    edges_norman = np.asarray([(gene_to_idx[a], gene_to_idx[b]) for a, b in double_pairs], dtype=int)
    active_genes = sorted(set(edges_norman.ravel().tolist()))
    g_remap = {g: i for i, g in enumerate(active_genes)}
    edges_n_loc = np.asarray([(g_remap[a], g_remap[b]) for a, b in edges_norman], dtype=int)
    edges_k73_loc = np.asarray(list(combinations(range(len(active_genes)), 2)), dtype=int)
    v_act = len(active_genes)

    def build_Pi_and_S_func(edges, v):
        m = len(edges)
        A = np.zeros((m, v), dtype=np.float64)
        rows = np.arange(m)
        A[rows, edges[:, 0]] = 1.0
        A[rows, edges[:, 1]] = 1.0
        U_A, s_A, _ = np.linalg.svd(A, full_matrices=False)
        r_A = int((s_A > 1e-10 * s_A[0]).sum())
        Q_A = U_A[:, :r_A]

        def build_S(X_act):
            r = X_act.shape[1]
            xi, xj = X_act[edges[:, 0]], X_act[edges[:, 1]]
            cols = []
            for a in range(r):
                cols.append(xi[:, a] * xj[:, a])
                for b in range(a + 1, r):
                    cols.append((xi[:, a] * xj[:, b] + xi[:, b] * xj[:, a]) / np.sqrt(2.0))
            Z = np.column_stack(cols)
            return Z - Q_A @ (Q_A.T @ Z)

        return build_S, r_A

    build_S_norman, rA_norman = build_Pi_and_S_func(edges_n_loc, v_act)
    build_S_k73, _ = build_Pi_and_S_func(edges_k73_loc, v_act)

    def eval_eta(S_ref, S_pert):
        _, s_ref, Vt_ref = np.linalg.svd(S_ref, full_matrices=False)
        H_inv_half = (Vt_ref.T / s_ref) @ Vt_ref
        Delta = S_pert - S_ref
        eta = float(np.linalg.norm(Delta @ H_inv_half, ord=2))
        sv_w = np.linalg.svd(S_pert @ H_inv_half, compute_uv=False)
        sv_pert = np.linalg.svd(S_pert, compute_uv=False)
        return {
            "eta": eta,
            "lam_min_ratio": float(sv_w[-1] ** 2),
            "lam_max_ratio": float(sv_w[0] ** 2),
            "cond_ref": float(s_ref[0] / s_ref[-1]),
            "cond_pert": float(sv_pert[0] / sv_pert[-1]),
            "rel_S_diff_fro": float(np.linalg.norm(Delta) / np.linalg.norm(S_ref)),
            "prop2_3_applies": eta < 1.0,
        }

    def procrustes_align(X_src, X_tgt):
        U, _, Vt = np.linalg.svd(X_src.T @ X_tgt, full_matrices=False)
        return X_src @ (U @ Vt)

    S_full_n = build_S_norman(X_full[active_genes])
    S_full_k = build_S_k73(X_full[active_genes])

    trials_n_fixed, trials_n_full, trials_n_proc = [], [], []
    trials_k_fixed, trials_k_full, trials_k_proc = [], [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        c_perm = rng.permutation(ctrl_cells)
        c_mid = len(c_perm) // 2
        ctrl_A, ctrl_B = c_perm[:c_mid], c_perm[c_mid:]
        sA, sB = {}, {}
        for g in single_genes:
            p = rng.permutation(single_cells[g])
            mid = len(p) // 2
            sA[g], sB[g] = p[:mid], p[mid:]
        D_A = compute_single_deltas(sA, ctrl_A)
        D_B = compute_single_deltas(sB, ctrl_B)

        XA, XB = D_A @ V_full, D_B @ V_full
        SA_n, SB_n = build_S_norman(XA[active_genes]), build_S_norman(XB[active_genes])
        SA_k, SB_k = build_S_k73(XA[active_genes]), build_S_k73(XB[active_genes])
        trials_n_fixed.append(eval_eta(SA_n, SB_n))
        trials_n_full.append(eval_eta(S_full_n, SA_n))
        trials_k_fixed.append(eval_eta(SA_k, SB_k))
        trials_k_full.append(eval_eta(S_full_k, SA_k))

        _, _, Vt_A = np.linalg.svd(D_A, full_matrices=False)
        _, _, Vt_B = np.linalg.svd(D_B, full_matrices=False)
        XA_i = D_A @ Vt_A[:10].T
        XB_i = procrustes_align(D_B @ Vt_B[:10].T, XA_i)
        trials_n_proc.append(eval_eta(build_S_norman(XA_i[active_genes]), build_S_norman(XB_i[active_genes])))
        trials_k_proc.append(eval_eta(build_S_k73(XA_i[active_genes]), build_S_k73(XB_i[active_genes])))

        print(
            f"[seed {seed}] Norman eta_half={trials_n_fixed[-1]['eta']:.4f} eta_full={trials_n_full[-1]['eta']:.4f} eta_proc={trials_n_proc[-1]['eta']:.4f} "
            f"| K73 eta_half={trials_k_fixed[-1]['eta']:.4f} eta_full={trials_k_full[-1]['eta']:.4f} eta_proc={trials_k_proc[-1]['eta']:.4f}",
            flush=True,
        )

    def summarize(lst):
        etas = [x["eta"] for x in lst]
        lmin = [x["lam_min_ratio"] for x in lst]
        lmax = [x["lam_max_ratio"] for x in lst]
        rfro = [x["rel_S_diff_fro"] for x in lst]
        return {
            "eta_median": float(np.median(etas)),
            "eta_min": float(np.min(etas)),
            "eta_max": float(np.max(etas)),
            "n_eta_lt_1": int(sum(e < 1.0 for e in etas)),
            "lam_min_ratio_median": float(np.median(lmin)),
            "lam_max_ratio_median": float(np.median(lmax)),
            "rel_S_diff_fro_median": float(np.median(rfro)),
            "per_seed": lst,
        }

    result = {
        "dataset": "NormanWeissman2019_filtered.h5ad",
        "source_url": URL,
        "h5ad_bytes": h5_bytes,
        "h5ad_sha256": h5_sha,
        "norm_applied": "log1p_CP10k_from_raw_UMI" if is_int_like else "already_normalized",
        "batch_col_used": batch_col if use_batch else None,
        "n_cells_kept": int(n_kept_nz),
        "n_ctrl_cells": int(len(ctrl_cells)),
        "n_singles": int(len(single_genes)),
        "n_active_genes": int(v_act),
        "n_norman_edges": int(len(edges_n_loc)),
        "n_k73_edges": int(len(edges_k73_loc)),
        "rank_A_norman": int(rA_norman),
        "full_sample_cond_PiZ_norman": float(np.linalg.cond(S_full_n)),
        "full_sample_cond_PiZ_k73": float(np.linalg.cond(S_full_k)),
        "n_split_half_seeds": 5,
        "norman_131_fixed_basis_half_vs_half": summarize(trials_n_fixed),
        "norman_131_fixed_basis_full_vs_half": summarize(trials_n_full),
        "norman_131_independent_svd_procrustes": summarize(trials_n_proc),
        "k73_2628_fixed_basis_half_vs_half": summarize(trials_k_fixed),
        "k73_2628_fixed_basis_full_vs_half": summarize(trials_k_full),
        "k73_2628_independent_svd_procrustes": summarize(trials_k_proc),
        "elapsed_s": round(time.time() - T0, 2),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    compact = {k: v for k, v in result.items()}
    for k in [
        "norman_131_fixed_basis_half_vs_half",
        "norman_131_fixed_basis_full_vs_half",
        "norman_131_independent_svd_procrustes",
        "k73_2628_fixed_basis_half_vs_half",
        "k73_2628_fixed_basis_full_vs_half",
        "k73_2628_independent_svd_procrustes",
    ]:
        compact[k] = {sk: sv for sk, sv in result[k].items() if sk != "per_seed"}

    print("<<<JSON_SUMMARY_START>>>")
    print(json.dumps(compact, indent=2))
    print("<<<JSON_SUMMARY_END>>>")
finally:
    if os.path.exists(H5AD):
        os.remove(H5AD)
    try:
        os.rmdir(TMP_DIR)
    except OSError:
        pass
    print(f"[cleanup] removed {TMP_DIR} elapsed={time.time()-T0:.1f}s", flush=True)
