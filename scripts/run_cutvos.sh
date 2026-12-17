#!/usr/bin/env bash
# VIGIL evaluation on Cut-VOS.
#
#   CUTVOS_ROOT  Cut-VOS root (frames, masks)
#   see scripts/common.sh for the model and output variables
set -euo pipefail
: "${CUTVOS_ROOT:?}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARGS=(--dataset cutvos --frames_root "$CUTVOS_ROOT/frames" --masks_root "$CUTVOS_ROOT/masks")
vigil_args 3 6
# shellcheck disable=SC2086
exec ${PY_LAUNCH:-python} "$REPO/vigil/run.py" "${ARGS[@]}" ${EXTRA_ARGS:-}
