#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch-parallel JS-KNN (JS-MIND/MSN) computation from {subject_id}_lh.vtk/.vtp and {subject_id}_rh.vtk/.vtp pairs.

Requires:
  - jsmind_from_vtk.py on PYTHONPATH providing compute_jsmind_from_vtk(...)
"""

import argparse
from pathlib import Path
import re
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import numpy as np
import pandas as pd

try:
    from jsmind_from_vtk import compute_jsmind_from_vtk
except Exception as e:
    sys.stderr.write(
        "[ERROR] Unable to import compute_jsmind_from_vtk from jsmind_from_vtk.py. "
        "Ensure jsmind_from_vtk.py is in the same folder or on PYTHONPATH.\n"
        f"Original error: {e}\n"
    )
    raise


def find_subject_pairs(in_dir: Path, subjects_include=None, allow_vtp=True):
    lh_patterns = ["*_lh.vtk"]
    rh_patterns = ["*_rh.vtk"]
    if allow_vtp:
        lh_patterns += ["*_lh.vtp"]
        rh_patterns += ["*_rh.vtp"]

    found = {}

    def register(path: Path):
        stem = path.stem
        m = re.match(r"^(?P<sid>.+)_(?P<hemi>lh|rh)$", stem)
        if not m:
            return
        sid = m.group("sid")
        hemi = m.group("hemi")
        if subjects_include and sid not in subjects_include:
            return
        slot = found.setdefault(sid, {})
        if hemi not in slot:
            slot[hemi] = path
        else:
            if slot[hemi].suffix.lower() == ".vtp" and path.suffix.lower() == ".vtk":
                slot[hemi] = path

    for pat in lh_patterns:
        for p in in_dir.glob(pat):
            register(p)
    for pat in rh_patterns:
        for p in in_dir.glob(pat):
            register(p)

    pairs = []
    for sid, d in found.items():
        if "lh" in d and "rh" in d:
            pairs.append((sid, d["lh"], d["rh"]))
    return sorted(pairs, key=lambda t: t[0])


def _mask_drop_neg1(regions: np.ndarray) -> np.ndarray:
    mask = []
    for r in regions:
        s = str(r)
        keep = True
        if "_" in s:
            suf = s.split("_", 1)[1]
            try:
                keep = (int(suf) != -1)
            except ValueError:
                keep = True
        else:
            try:
                keep = (int(s) != -1)
            except ValueError:
                keep = True
        mask.append(keep)
    return np.array(mask, dtype=bool)


def save_outputs(mat, regions: np.ndarray, out_matrix: Path, out_regions: Path, drop_neg1: bool):
    import numpy as np
    import pandas as pd

    if not hasattr(mat, "loc"):
        mat = pd.DataFrame(mat, index=regions, columns=regions)
    else:
        if list(mat.index) != list(regions) or list(mat.columns) != list(regions):
            mat = mat.reindex(index=regions, columns=regions)

    if drop_neg1:
        mask = _mask_drop_neg1(regions)
        if int((~mask).sum()) > 0:
            mat = mat.loc[mask, mask]
            regions = regions[mask]

    out_matrix.parent.mkdir(parents=True, exist_ok=True)
    out_regions.parent.mkdir(parents=True, exist_ok=True)

    if out_matrix.suffix.lower() == ".npy":
        np.save(out_matrix, mat.values)
    else:
        np.savetxt(out_matrix, mat.values, fmt="%.6f", delimiter="\t")

    pd.DataFrame({"index": np.arange(len(regions)), "region": regions}).to_csv(
        out_regions, sep="\t", index=False
    )
    return mat.shape


def worker(subject_id: str,
           lh_path: Path,
           rh_path: Path,
           label_key: str,
           feature_keys: list,
           out_dir: Path,
           drop_zero: bool,
           min_verts: int,
           drop_neg1: bool,
           overwrite: bool,
           exclude_ids: list,
           exclude_patterns: list,
           exclude_rois: list | None,
           exclude_roi_file: str | None,
           js_mode: str,
           scale_c: float | None) -> dict:
    try:
        out_matrix = out_dir / f"{subject_id}.txt"
        out_regions = out_dir / f"{subject_id}_regions.tsv"

        if (out_matrix.exists() and out_regions.exists()) and not overwrite:
            return {"subject_id": subject_id, "status": "skipped", "message": "exists"}

        sim_mat, regions = compute_jsmind_from_vtk(
            lh_vtk=str(lh_path),
            rh_vtk=str(rh_path),
            label_key=label_key,
            feature_keys=feature_keys,
            drop_zero=drop_zero,
            min_verts=min_verts,
            exclude_ids=exclude_ids,
            exclude_patterns=exclude_patterns,
            exclude_rois=exclude_rois,
            exclude_roi_file=exclude_roi_file,
            js_mode=js_mode,
            scale_c=scale_c
        )

        m_shape = save_outputs(sim_mat, regions, out_matrix, out_regions, drop_neg1=drop_neg1)
        return {"subject_id": subject_id, "status": "ok", "message": f"shape={m_shape}"}
    except Exception as e:
        return {"subject_id": subject_id, "status": "error", "message": f"{e}\n{traceback.format_exc()}"}


def parse_args():
    ap = argparse.ArgumentParser(
        description="Batch-parallel ROI×ROI JS-KNN similarity computation from {subject_id}_lh/rh.vtk(.vtp) pairs."
    )
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--feature", required=True, nargs="+")
    ap.add_argument("--no-drop-zero", action="store_true")
    ap.add_argument("--min-verts", type=int, default=50)
    ap.add_argument("--drop-neg1", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, multiprocessing.cpu_count() - 1))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--subjects-file", default=None)

    # Exclusion rules
    ap.add_argument("--exclude-id", type=int, nargs="*", default=[-1])
    ap.add_argument("--exclude-pattern", nargs="*", default=[
        r"^unknown$", r"unknown",
        r"medial.*wall", r"^medialwall$", r"^medial_wall$",
        r"corpus.*callos", r"^corpuscallosum$", r"^corpus_callosum$",
        r"background"
    ])

    # NEW: explicit ROI list / file
    ap.add_argument("--exclude-roi", nargs="*", default=None,
                    help="Explicit ROI names to exclude (supports with/without lh_/rh_ prefix).")
    ap.add_argument("--exclude-roi-file", default=None,
                    help="Text file with ROI names to exclude, one per line (# comments allowed).")

    # JS mapping
    ap.add_argument("--js-mode", choices=["log2", "emp", "scaled"], default="log2")
    ap.add_argument("--scale-c", type=float, default=None)

    return ap.parse_args()


def main():
    args = parse_args()
    in_dir = Path(args.in_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    subjects_include = None
    if args.subjects_file:
        with open(args.subjects_file, "r", encoding="utf-8") as f:
            subjects_include = {line.strip() for line in f if line.strip()}

    pairs = find_subject_pairs(in_dir, subjects_include=subjects_include, allow_vtp=True)
    if not pairs:
        print(f"[ERROR] No lh/rh VTK(VTP) pairs found in {in_dir}.")
        sys.exit(1)

    print(f"[INFO] Found {len(pairs)} subject pairs in {in_dir}.")
    print(f"[INFO] Features: {args.feature} | label: {args.label} | jobs={args.jobs} | min_verts={args.min_verts}")
    print(f"[INFO] Exclude ids: {args.exclude_id}")
    print(f"[INFO] Exclude patterns: {args.exclude_pattern}")
    print(f"[INFO] Exclude rois: {args.exclude_roi} | exclude_roi_file={args.exclude_roi_file}")
    print(f"[INFO] JS mode: {args.js_mode} | scale_c={args.scale_c}")

    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        fut2sid = {}
        for sid, lh_p, rh_p in pairs:
            fut = ex.submit(
                worker,
                sid, lh_p, rh_p,
                args.label,
                args.feature,
                out_dir,
                (not args.no_drop_zero),
                args.min_verts,
                args.drop_neg1,
                args.overwrite,
                args.exclude_id,
                args.exclude_pattern,
                args.exclude_roi,
                args.exclude_roi_file,
                args.js_mode,
                args.scale_c
            )
            fut2sid[fut] = sid

        done_count = 0
        for fut in as_completed(fut2sid):
            res = fut.result()
            results.append(res)
            done_count += 1
            if res["status"] == "ok":
                print(f"[{done_count}/{len(pairs)}] {res['subject_id']}: OK {res['message']}")
            elif res["status"] == "skipped":
                print(f"[{done_count}/{len(pairs)}] {res['subject_id']}: SKIP ({res['message']})")
            else:
                print(f"[{done_count}/{len(pairs)}] {res['subject_id']}: ERROR -> {res['message']}", file=sys.stderr)

    log_path = out_dir / "batch_jsmind_log.tsv"
    pd.DataFrame(results).to_csv(log_path, sep="\t", index=False)
    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_skip = sum(1 for r in results if r["status"] == "skipped")
    n_err = sum(1 for r in results if r["status"] == "error")
    print(f"\n[SUMMARY] ok={n_ok}, skipped={n_skip}, error={n_err}. Log: {log_path}")


if __name__ == "__main__":
    main()
