#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute ROI×ROI JS-KNN similarity from L/R cortical VTK/VTP meshes.

JS-KNN version of MIND/MSN:
- Each ROI r induces a multivariate feature distribution P_r over its vertices.
- Use kNN KL estimator (Perez-Cruz style) to estimate KL(P||Q) without explicit density estimation.
- Define Jensen–Shannon divergence:
      JS(P,Q) = 0.5 * KL(P||M) + 0.5 * KL(Q||M),  M = 0.5*(P+Q)
  where M is approximated by pooled samples from both ROIs.
- Map to similarity in [0,1] by default:
      S = clip(1 - JS/log(2), 0, 1)    (natural log)

Exclusion of ROIs:
- exclude numeric ROI ids (parsed from 'lh_<id>'/'rh_<id>')
- exclude ROI name patterns (regex, case-insensitive)
- exclude explicit ROI names provided by user via CLI (--exclude-roi / --exclude-roi-file)

Label handling:
- If labels are numeric per-vertex, they are converted to strings: 'lh_<id>' / 'rh_<id>'
- If labels are strings, they become 'lh_<name>' / 'rh_<name>'
"""

import argparse
import os
import re
import math
from typing import List, Tuple, Optional, Set

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree as KDTree
import vtk
from vtk.util import numpy_support as vtknp


# =========================
# kNN divergence utils
# =========================

def get_KDTree(x: np.ndarray) -> KDTree:
    x = np.atleast_2d(x)
    return KDTree(x)

from scipy.special import digamma

def get_KL_knn(x: np.ndarray, y: np.ndarray,
               k: int = 5,
               eps: float = 1e-12,
               jitter: float = 1e-6) -> float:
    """
    kNN KL estimator (Perez-Cruz/Wang style variant).
    Uses k-th neighbor distances to reduce duplicate / zero-distance collapse.
    Adds small jitter by default to break exact duplicates.
    """
    x = np.atleast_2d(x).astype(float)
    y = np.atleast_2d(y).astype(float)
    n, d = x.shape
    m, dy = y.shape
    assert d == dy

    if n <= k or m <= k:
        return np.inf

    if jitter and jitter > 0:
        x = x + np.random.normal(scale=jitter, size=x.shape)
        y = y + np.random.normal(scale=jitter, size=y.shape)

    xt = KDTree(x)
    yt = KDTree(y)

    # r: distance to k-th NN in x (exclude self -> query k+1 and take last)
    r = xt.query(x, k=k+1, p=2)[0][:, -1]
    # s: distance to k-th NN in y
    s = yt.query(x, k=k, p=2)[0][:, -1]

    r = np.maximum(r, eps)
    s = np.maximum(s, eps)

    # KL(P||Q) ≈ (d/n) Σ log(s/r) + log(m/(n-1))
    kl = (d / n) * np.sum(np.log(s / r)) + np.log(m / (n - 1.0))
    return float(max(kl, 0.0))



def get_JS_knn(X: np.ndarray, Y: np.ndarray,
               k: int = 5,
               eps: float = 1e-12,
               jitter: float = 1e-6,
               mix_size: int = 2000) -> float:
    """
    JS(P,Q) = 0.5 KL(P||M) + 0.5 KL(Q||M)
    where M is approximated by an *independent* mixture sample drawn from X and Y.
    """
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    if X.shape[0] <= k or Y.shape[0] <= k:
        return np.inf

    # build an independent mixture sample (balanced) to avoid self-match
    nx = min(X.shape[0], mix_size // 2)
    ny = min(Y.shape[0], mix_size // 2)
    ix = np.random.choice(X.shape[0], size=nx, replace=(X.shape[0] < nx))
    iy = np.random.choice(Y.shape[0], size=ny, replace=(Y.shape[0] < ny))
    M = np.vstack([X[ix], Y[iy]])

    KL_X_M = get_KL_knn(X, M, k=k, eps=eps, jitter=jitter)
    KL_Y_M = get_KL_knn(Y, M, k=k, eps=eps, jitter=jitter)
    return float(0.5 * (KL_X_M + KL_Y_M))


def js_to_similarity(JS: float, mode: str = "log2",
                     js_max_emp: Optional[float] = None,
                     scale_c: Optional[float] = None) -> float:
    """
    Map JS divergence to similarity.
      - log2:   S = clip(1 - JS/log(2), 0, 1)
      - emp:    S = clip(1 - JS/js_max_emp, 0, 1)
      - scaled: S = 1/(1 + c*JS)
    """
    if not np.isfinite(JS):
        return 0.0

    if mode == "log2":
        denom = math.log(2.0)
        return float(np.clip(1.0 - JS / denom, 0.0, 1.0))
    if mode == "emp":
        if js_max_emp is None or js_max_emp <= 0:
            raise ValueError("mode='emp' requires js_max_emp>0")
        return float(np.clip(1.0 - JS / js_max_emp, 0.0, 1.0))
    if mode == "scaled":
        if scale_c is None or scale_c <= 0:
            raise ValueError("mode='scaled' requires scale_c>0")
        return float(1.0 / (1.0 + scale_c * JS))

    raise ValueError(f"Unknown mode: {mode}")


# =========================
# I/O helpers
# =========================

def _read_polydata(path: str) -> vtk.vtkPolyData:
    ext = os.path.splitext(path)[1].lower()
    reader = vtk.vtkXMLPolyDataReader() if ext == ".vtp" else vtk.vtkPolyDataReader()
    reader.SetFileName(path)
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfPoints() == 0:
        raise RuntimeError(f"Failed to read VTK polydata or empty: {path}")
    return poly

def _get_point_array(poly: vtk.vtkPolyData, key: str) -> np.ndarray:
    arr = poly.GetPointData().GetArray(key)
    if arr is None and poly.GetPointData().GetScalars() is not None:
        if poly.GetPointData().GetScalars().GetName() == key:
            arr = poly.GetPointData().GetScalars()
    if arr is None:
        raise KeyError(f"PointData array '{key}' not found")
    np_arr = vtknp.vtk_to_numpy(arr).reshape(-1)
    if np_arr.ndim != 1:
        raise ValueError(f"Array '{key}' is not 1D per-vertex scalar.")
    return np_arr

def _labels_to_strings(raw_labels: np.ndarray, hemi_prefix: str) -> np.ndarray:
    if raw_labels.dtype.kind in ("i", "u"):
        out = np.array([f"{hemi_prefix}{int(v)}" for v in raw_labels], dtype=object)
    elif raw_labels.dtype.kind in ("f",):
        out = np.array([f"{hemi_prefix}{int(round(float(v)))}" for v in raw_labels], dtype=object)
    else:
        out = np.array([f"{hemi_prefix}{str(v)}" for v in raw_labels], dtype=object)
    return out

def _parse_numeric_suffix(label: str) -> Optional[int]:
    s = str(label)
    suf = s.split("_", 1)[1] if "_" in s else s
    try:
        return int(suf)
    except Exception:
        return None

def _strip_hemi_prefix(label: str) -> str:
    s = str(label)
    if s.startswith("lh_") or s.startswith("rh_"):
        return s[3:]
    return s

def _load_exclude_rois(exclude_rois: Optional[List[str]], exclude_roi_file: Optional[str]) -> Set[str]:
    """
    Return a set of tokens to exclude. Tokens are stored in two canonical forms:
      - full form: 'lh_xxx' / 'rh_xxx' (if user provided hemi prefix)
      - stripped form: 'xxx' (always also stored for robustness)
    Matching later will check both full and stripped forms.
    """
    items: List[str] = []
    if exclude_rois:
        items.extend([str(x).strip() for x in exclude_rois if str(x).strip()])

    if exclude_roi_file:
        with open(exclude_roi_file, "r", encoding="utf-8") as f:
            for line in f:
                t = line.strip()
                if not t or t.startswith("#"):
                    continue
                items.append(t)

    out: Set[str] = set()
    for t in items:
        out.add(t)
        out.add(_strip_hemi_prefix(t))
    return out

def _build_exclusion_mask(regions: np.ndarray,
                          exclude_ids: Optional[List[int]],
                          exclude_patterns: Optional[List[str]],
                          exclude_roi_set: Optional[Set[str]]) -> np.ndarray:
    """
    Exclude by:
      1) numeric ids (if labels are like lh_<id>)
      2) regex patterns (applied to stripped label)
      3) explicit ROI names (match full or stripped)
    """
    exclude_ids = exclude_ids or []
    exclude_id_set = set(exclude_ids)

    compiled = []
    for pat in (exclude_patterns or []):
        compiled.append(re.compile(pat, flags=re.IGNORECASE))

    exclude_roi_set = exclude_roi_set or set()

    mask = np.ones(len(regions), dtype=bool)
    for i, r in enumerate(regions):
        full = str(r)              # e.g. 'lh_42' or 'lh_unknown'
        stripped = _strip_hemi_prefix(full)

        # (A) explicit ROI names
        if full in exclude_roi_set or stripped in exclude_roi_set:
            mask[i] = False
            continue

        # (B) numeric id
        rid = _parse_numeric_suffix(full)
        if rid is not None and rid in exclude_id_set:
            mask[i] = False
            continue

        # (C) patterns on stripped
        for cre in compiled:
            if cre.search(stripped):
                mask[i] = False
                break

    return mask


# =========================
# Core pipeline
# =========================

def build_vertex_dataframe(lh_path: str,
                           rh_path: str,
                           label_key: str,
                           feature_keys: List[str],
                           drop_zero: bool = True,
                           drop_nonfinite: bool = True,
                           zscore: bool = True) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    frames = []
    regions_all = []

    for hemi, path in (("lh_", lh_path), ("rh_", rh_path)):
        poly = _read_polydata(path)
        labels_raw = _get_point_array(poly, label_key)
        labels = _labels_to_strings(labels_raw, hemi)

        feats = {}
        for k in feature_keys:
            feats[k] = _get_point_array(poly, k)
            if feats[k].shape[0] != labels.shape[0]:
                raise ValueError(f"Feature '{k}' length {feats[k].shape[0]} != vertices {labels.shape[0]} in {path}")

        df_hemi = pd.DataFrame({"Label": labels, **feats})
        frames.append(df_hemi)
        regions_all.append(np.unique(labels))

    df = pd.concat(frames, ignore_index=True)

    if drop_nonfinite:
        mask = np.isfinite(df[feature_keys]).all(axis=1)
        df = df.loc[mask].reset_index(drop=True)

    if drop_zero:
        zero_mask = (df[feature_keys] == 0).any(axis=1)
        df = df.loc[~zero_mask].reset_index(drop=True)

    if zscore:
        for k in feature_keys:
            mu = df[k].mean()
            sd = df[k].std(ddof=0)
            sd = sd if sd > 0 else 1.0
            df[k] = (df[k] - mu) / sd

    regions = np.unique(np.concatenate(regions_all))
    regions = np.array(sorted(regions.tolist()), dtype=object)
    return df[["Label"] + list(feature_keys)], regions, list(feature_keys)

def calculate_js_network(data_df: pd.DataFrame,
                         feature_cols: List[str],
                         region_list: np.ndarray,
                         js_mode: str = "log2",
                         scale_c: Optional[float] = None) -> pd.DataFrame:
    S = pd.DataFrame(
        np.zeros((len(region_list), len(region_list))),
        index=region_list, columns=region_list
    )
    data_df = data_df.loc[data_df["Label"].isin(region_list)]
    grouped = data_df.groupby("Label")

    X_by = {}
    T_by = {}
    for name, grp in grouped:
        X = np.asarray(grp[feature_cols].values, dtype=float)
        X_by[name] = X
        T_by[name] = get_KDTree(X)

    # empirical max normalization (2-pass)
    js_max_emp = None
    if js_mode == "emp":
        js_max_emp = 0.0
        names = list(grouped.groups.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                JS = get_JS_knn(X_by[a], X_by[b], k=5, jitter=1e-6, mix_size=2000)
                if np.isfinite(JS):
                    js_max_emp = max(js_max_emp, JS)
        js_max_emp = js_max_emp if js_max_emp > 0 else 1.0

    names = list(grouped.groups.keys())
    for i in range(len(names)):
        a = names[i]
        for j in range(i + 1, len(names)):
            b = names[j]
            JS = get_JS_knn(X_by[a], X_by[b], k=5, jitter=1e-6, mix_size=2000)
            sim = js_to_similarity(JS, mode=js_mode, js_max_emp=js_max_emp, scale_c=scale_c)
            S.at[a, b] = sim
            S.at[b, a] = sim

    # Copy before writing: DataFrame.values is read-only in recent pandas.
    vals = S.to_numpy(copy=True)
    np.fill_diagonal(vals, 1.0)
    S = pd.DataFrame(vals, index=S.index, columns=S.columns)
    return S[region_list].T[region_list].T

def compute_jsmind_from_vtk(lh_vtk: str,
                            rh_vtk: str,
                            label_key: str,
                            feature_keys: List[str],
                            drop_zero: bool = True,
                            min_verts: int = 2,
                            exclude_ids: Optional[List[int]] = None,
                            exclude_patterns: Optional[List[str]] = None,
                            exclude_rois: Optional[List[str]] = None,
                            exclude_roi_file: Optional[str] = None,
                            js_mode: str = "log2",
                            scale_c: Optional[float] = None) -> Tuple[pd.DataFrame, np.ndarray]:

    vertex_df, regions, used_feats = build_vertex_dataframe(
        lh_vtk, rh_vtk, label_key, feature_keys,
        drop_zero=drop_zero, drop_nonfinite=True, zscore=True
    )

    # Filter by vertex count first
    counts = vertex_df["Label"].value_counts()
    keep = [r for r in regions if counts.get(r, 0) >= min_verts]
    if len(keep) == 0:
        raise RuntimeError(f"No ROI has >= {min_verts} vertices after filtering.")
    regions = np.array(sorted(keep), dtype=object)
    vertex_df = vertex_df[vertex_df["Label"].isin(regions)].reset_index(drop=True)

    # Exclusion rules (ids / patterns / explicit rois)
    exclude_roi_set = _load_exclude_rois(exclude_rois, exclude_roi_file)
    mask = _build_exclusion_mask(
        regions,
        exclude_ids=exclude_ids,
        exclude_patterns=exclude_patterns,
        exclude_roi_set=exclude_roi_set
    )
    regions = regions[mask]
    vertex_df = vertex_df[vertex_df["Label"].isin(regions)].reset_index(drop=True)

    if len(regions) == 0:
        raise RuntimeError("All ROIs were excluded. Check exclude rules and label format.")

    S = calculate_js_network(
        vertex_df, used_feats, regions,
        js_mode=js_mode, scale_c=scale_c
    )
    return S, regions


# =========================
# Save helpers
# =========================

def _mask_drop_neg1(regions: np.ndarray) -> np.ndarray:
    mask = []
    for r in regions:
        rid = _parse_numeric_suffix(str(r))
        if rid is None:
            mask.append(True)
        else:
            mask.append(rid != -1)
    return np.array(mask, dtype=bool)

def save_outputs(sim_mat: pd.DataFrame, regions: np.ndarray, out_matrix: str, out_regions: str, drop_neg1: bool):
    if drop_neg1:
        mask = _mask_drop_neg1(regions)
        sim_mat = sim_mat.loc[mask, mask]
        regions = regions[mask]

    os.makedirs(os.path.dirname(os.path.abspath(out_matrix)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_regions)), exist_ok=True)

    if out_matrix.lower().endswith(".npy"):
        np.save(out_matrix, sim_mat.values)
    else:
        np.savetxt(out_matrix, sim_mat.values, fmt="%.6f", delimiter="\t")

    pd.DataFrame({"index": np.arange(len(regions)), "region": regions}).to_csv(
        out_regions, sep="\t", index=False
    )


# =========================
# CLI
# =========================

def parse_args():
    p = argparse.ArgumentParser(
        description="Compute ROI×ROI JS-KNN similarity from L/R cortical VTK using specified feature keys and label array."
    )
    p.add_argument("--lh-vtk", required=True)
    p.add_argument("--rh-vtk", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--feature", required=True, nargs="+")
    p.add_argument("--no-drop-zero", action="store_true")
    p.add_argument("--min-verts", type=int, default=2)
    p.add_argument("--drop-neg1", action="store_true")

    # Exclusion controls
    p.add_argument("--exclude-id", type=int, nargs="*", default=[-1],
                   help="Numeric ROI ids to exclude (parsed from 'lh_<id>'/'rh_<id>'). Default: -1")
    p.add_argument("--exclude-pattern", nargs="*", default=[
        r"^unknown$", r"unknown",
        r"medial.*wall", r"^medialwall$", r"^medial_wall$",
        r"corpus.*callos", r"^corpuscallosum$", r"^corpus_callosum$",
        r"background"
    ], help="Case-insensitive regex patterns to exclude (applied to label sans 'lh_'/'rh_').")

    # NEW: explicit ROI list (manual control)
    p.add_argument("--exclude-roi", nargs="*", default=None,
                   help="Explicit ROI names to exclude. You can pass 'lh_xxx'/'rh_xxx' or just 'xxx'. "
                        "Examples: --exclude-roi lh_unknown rh_unknown Medial_wall")
    p.add_argument("--exclude-roi-file", default=None,
                   help="Path to a text file with ROI names to exclude (one per line, # comment allowed).")

    # Similarity mapping
    p.add_argument("--js-mode", choices=["log2", "emp", "scaled"], default="log2",
                   help="log2: 1-JS/log2; emp: 1-JS/maxJS; scaled: 1/(1+c*JS)")
    p.add_argument("--scale-c", type=float, default=None,
                   help="Scale factor c for js-mode=scaled (e.g., c=1/median(JS)).")

    p.add_argument("--out-matrix", required=True)
    p.add_argument("--out-regions", required=True)
    return p.parse_args()

def main():
    args = parse_args()
    sim_mat, regions = compute_jsmind_from_vtk(
        lh_vtk=args.lh_vtk,
        rh_vtk=args.rh_vtk,
        label_key=args.label,
        feature_keys=args.feature,
        drop_zero=not args.no_drop_zero,
        min_verts=args.min_verts,
        exclude_ids=args.exclude_id,
        exclude_patterns=args.exclude_pattern,
        exclude_rois=args.exclude_roi,
        exclude_roi_file=args.exclude_roi_file,
        js_mode=args.js_mode,
        scale_c=args.scale_c
    )
    save_outputs(sim_mat, regions, args.out_matrix, args.out_regions, drop_neg1=args.drop_neg1)
    print(f"[OK] Saved matrix -> {args.out_matrix}")
    print(f"[OK] Saved regions -> {args.out_regions}")

if __name__ == "__main__":
    main()
