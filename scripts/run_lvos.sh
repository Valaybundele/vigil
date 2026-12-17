#!/usr/bin/env bash
# VIGIL evaluation on LVOS v2 val.
#
#   LVOS_ROOT  LVOS v2 root (valid/JPEGImages, valid/Annotations)
#   see scripts/common.sh for the model and output variables
set -euo pipefail
: "${LVOS_ROOT:?}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARGS=(--dataset lvos --frames_root "$LVOS_ROOT/valid/JPEGImages" --masks_root "$LVOS_ROOT/valid/Annotations")
vigil_args 3 6
# shellcheck disable=SC2086
exec ${PY_LAUNCH:-python} "$REPO/vigil/run.py" "${ARGS[@]}" ${EXTRA_ARGS:-}
