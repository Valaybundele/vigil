#!/usr/bin/env bash
# VIGIL evaluation on SA-V test.
#
#   SAV_ROOT        SA-V test root (JPEGImages_24fps, Annotations_6fps)
#   SAV_BENCH_ROOT  sav_dataset directory of the SAM 2 repository (official evaluator)
#   see scripts/common.sh for the model and output variables
set -euo pipefail
: "${SAV_ROOT:?}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARGS=(--dataset sav --frames_root "$SAV_ROOT/JPEGImages_24fps" --masks_root "$SAV_ROOT/Annotations_6fps")
vigil_args 12 24
# shellcheck disable=SC2086
exec ${PY_LAUNCH:-python} "$REPO/vigil/run.py" "${ARGS[@]}" ${EXTRA_ARGS:-}
