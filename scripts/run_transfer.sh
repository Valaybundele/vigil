#!/usr/bin/env bash
# VIGIL with SAM 2.1 or SeC as the tracker, on SeCVOS or LVOS v2 val.
#
#   TRACKER          sam2 | sec
#   DATASET          secvos | lvos
#   SECVOS_ROOT      SeCVOS root (DATASET=secvos)
#   LVOS_ROOT        LVOS v2 root (DATASET=lvos)
#   SAM2_CHECKPOINT  sam2.1_hiera_large.pt (TRACKER=sam2; SAM 2.1 repository on PYTHONPATH)
#   SEC_CHECKPOINT   SeC-4B checkpoint (TRACKER=sec; SeC repository on PYTHONPATH)
#   see scripts/common.sh for the model and output variables
set -euo pipefail
: "${TRACKER:?}" "${DATASET:?}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
case "$DATASET" in
  secvos) : "${SECVOS_ROOT:?}"
          ARGS=(--dataset secvos --frames_root "$SECVOS_ROOT/JPEGImages" --masks_root "$SECVOS_ROOT/Annotations") ;;
  lvos)   : "${LVOS_ROOT:?}"
          ARGS=(--dataset lvos --frames_root "$LVOS_ROOT/valid/JPEGImages" --masks_root "$LVOS_ROOT/valid/Annotations") ;;
  *) echo "DATASET must be secvos or lvos" >&2; exit 1 ;;
esac
vigil_args 3 6
export TRANSFER_TRACKER="$TRACKER"
# shellcheck disable=SC2086
exec ${PY_LAUNCH:-python} "$REPO/vigil/transfer/run_transfer.py" "${ARGS[@]}" ${EXTRA_ARGS:-}
