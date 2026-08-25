#!/bin/bash

set -euo pipefail

SCRIPT="$1"
MANIFEST="$2"
N_JOBS="$3"

shift 3

python "$SCRIPT" \
    --manifest "$MANIFEST" \
    --array_index "$LSB_JOBINDEX" \
    --n_jobs "$N_JOBS" \
    "$@"