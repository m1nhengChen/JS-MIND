#!/bin/bash
# ------------------------------------------------------------
# Batch launcher: JS-MIND (Jensen-Shannon divergence similarity networks)
#
# Usage:
#   ./batch_jsmsn_from_vtk.sh <IN_DIR> <OUT_DIR>
#
#   IN_DIR   directory with {subject_id}_lh.vtk/.vtp and {subject_id}_rh.vtk/.vtp
#   OUT_DIR  directory for per-subject matrices and region tables
#
# Optional environment variables:
#   LABEL_KEY  parcellation array in the VTK PointData (default: aparc.a2009s)
#              aparc.a2009s = Destrieux, aparc = Desikan-Killiany, aparc.DKTatlas = DKT
#   JOBS       parallel workers (default: all cores but one)
#   MIN_VERTS  drop regions with fewer vertices (default: 15)
#              used in the study: Destrieux 15, Desikan-Killiany 50, DKT 75
#   FEATURES   space-separated feature arrays (default: "curv sulc thickness volume area")
# ------------------------------------------------------------

set -euo pipefail

if [[ $# -ne 2 ]]; then
  sed -n '2,/^# -----.*$/p' "$0" | sed -n '2,$p' >&2
  exit 1
fi

IN_DIR="$1"
OUT_DIR="$2"
LABEL_KEY="${LABEL_KEY:-aparc.a2009s}"
JOBS="${JOBS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -d "$IN_DIR" ]]; then
  echo "[ERROR] IN_DIR does not exist: $IN_DIR" >&2
  exit 1
fi
mkdir -p "$OUT_DIR"

MIN_VERTS="${MIN_VERTS:-15}"
read -r -a FEATURE_KEYS <<< "${FEATURES:-curv sulc thickness volume area}"

echo "[INFO] JS-MIND | in=$IN_DIR | out=$OUT_DIR | label=$LABEL_KEY | features=${FEATURE_KEYS[*]} | min_verts=$MIN_VERTS | jobs=$JOBS"

# ROI ids -1, 0 and 42 are the unknown / medial-wall labels of the Destrieux atlas.
python "$SCRIPT_DIR/batch_jsmsn_from_vtk.py" \
  --in-dir "$IN_DIR" \
  --out-dir "$OUT_DIR" \
  --label "$LABEL_KEY" \
  --feature "${FEATURE_KEYS[@]}" \
  --min-verts "$MIN_VERTS" \
  --exclude-id -1 0 42 \
  --jobs "$JOBS" \
  --overwrite

echo "[OK] Batch JS-MIND computation finished."
