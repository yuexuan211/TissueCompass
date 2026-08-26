#!/bin/bash

set -euo pipefail

ENV_NAME="$1"
SCRIPT="$2"
MANIFEST="$3"
N_JOBS="$4"

shift 4

CONDA="/path/to/conda"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

"$CONDA" run -n "$ENV_NAME" \
    python "$SCRIPT" \
    --manifest "$MANIFEST" \
    --array_index "$LSB_JOBINDEX" \
    --n_jobs "$N_JOBS" \
    "$@"