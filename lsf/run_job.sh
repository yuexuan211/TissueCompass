#!/bin/bash

set -euo pipefail

SCRIPT="$1"
MANIFEST="$2"

shift 2

python "$SCRIPT" \
    --manifest "$MANIFEST" \
    --array_index "$LSB_JOBINDEX" \
    "$@"
