#!/usr/bin/env bash
# VIGIL evaluation on SeCVOS.
#
#   SECVOS_ROOT  SeCVOS root (JPEGImages, Annotations)
#   see scripts/common.sh for the model and output variables
set -euo pipefail
: "${SECVOS_ROOT:?}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARGS=(--dataset secvos --frames_root "$SECVOS_ROOT/JPEGImages" --masks_root "$SECVOS_ROOT/Annotations")
vigil_args 3 6
# shellcheck disable=SC2086
exec ${PY_LAUNCH:-python} "$REPO/vigil/run.py" "${ARGS[@]}" ${EXTRA_ARGS:-}
