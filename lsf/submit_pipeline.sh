#!/bin/bash

set -euo pipefail

# =========================================================
# PATHS
# =========================================================
ROOT="/path/to/project"
SCRIPT_DIR="${ROOT}/scripts"
LSF_DIR="${ROOT}/lsf"
MANIFEST="${ROOT}/manifest.tsv"
MODEL_PATH="/path/to/mesmer_model"
GENE_FILE="${ROOT}/leading.txt"
LOG_DIR="${ROOT}/lsf/logs"

mkdir -p "$LOG_DIR"

# =========================================================
# PIPELINE SETTINGS
# =========================================================
TILE_NJOBS=50
MESMER_NJOBS=50
BOUNDARY_NJOBS=50
ASSIGN_NJOBS=50

TILE_SIZE=1024
OVERLAP=100

PIXEL_SIZE=0.2125
GLOBAL_TILE_SIZE=1000
CHUNK_SIZE=1000000

# =========================================================
# LSF SETTINGS
# =========================================================
QUEUE="short"
NCPU=1
MEM="100GB"
WALLTIME="1:00"

# =========================================================
# NUMBER OF DATASETS
# =========================================================
N_DATASETS=$(awk 'NR > 1 {n++} END {print n+0}' "$MANIFEST")

if [[ "$N_DATASETS" -lt 1 ]]; then
    echo "ERROR: manifest contains no datasets." >&2
    exit 1
fi

TILE_TOTAL=$((N_DATASETS * TILE_NJOBS))
MESMER_TOTAL=$((N_DATASETS * MESMER_NJOBS))
BOUNDARY_TOTAL=$((N_DATASETS * BOUNDARY_NJOBS))
ASSIGN_TOTAL=$((N_DATASETS * ASSIGN_NJOBS))

# =========================================================
# SUBMIT TILE-PARALLEL ARRAY
# =========================================================
submit_array() {
    local NAME="$1"
    local SCRIPT="$2"
    local TOTAL="$3"
    local NJOBS="$4"
    local DEPENDENCY="${5:-}"

    shift 5

    local DEP=()

    if [[ -n "$DEPENDENCY" ]]; then
        DEP=(-w "done(${DEPENDENCY})" -ti)
    fi

    local OUTPUT

    OUTPUT=$(bsub \
        -J "${NAME}[1-${TOTAL}]" \
        -o "${LOG_DIR}/${NAME}_%J_%I.out" \
        -e "${LOG_DIR}/${NAME}_%J_%I.err" \
        -n "$NCPU" \
        -M "$MEM" \
        -R "rusage[mem=${MEM}]" \
        -W "$WALLTIME" \
        -q "$QUEUE" \
        "${DEP[@]}" \
        bash "${LSF_DIR}/run_array.sh" \
            "${SCRIPT_DIR}/${SCRIPT}" \
            "$MANIFEST" \
            "$NJOBS" \
            "$@")

    echo "$OUTPUT" >&2
    echo "$OUTPUT" | sed -n 's/Job <\([0-9]*\)>.*/\1/p'
}

# =========================================================
# SUBMIT DATASET-LEVEL ARRAY
# =========================================================
submit_job() {
    local NAME="$1"
    local SCRIPT="$2"
    local DEPENDENCY="${3:-}"

    shift 3

    local DEP=()

    if [[ -n "$DEPENDENCY" ]]; then
        DEP=(-w "done(${DEPENDENCY})" -ti)
    fi

    local OUTPUT

    OUTPUT=$(bsub \
        -J "${NAME}[1-${N_DATASETS}]" \
        -o "${LOG_DIR}/${NAME}_%J_%I.out" \
        -e "${LOG_DIR}/${NAME}_%J_%I.err" \
        -n "$NCPU" \
        -M "$MEM" \
        -R "rusage[mem=${MEM}]" \
        -W "$WALLTIME" \
        -q "$QUEUE" \
        "${DEP[@]}" \
        bash "${LSF_DIR}/run_job.sh" \
            "${SCRIPT_DIR}/${SCRIPT}" \
            "$MANIFEST" \
            "$@")

    echo "$OUTPUT" >&2
    echo "$OUTPUT" | sed -n 's/Job <\([0-9]*\)>.*/\1/p'
}

# =========================================================
# 001. TILE GENERATION
# =========================================================
TILE_JOB=$(submit_array \
    "tile" \
    "001_tile_image.py" \
    "$TILE_TOTAL" \
    "$TILE_NJOBS" \
    "" \
    --crop_size "$TILE_SIZE" "$TILE_SIZE" \
    --overlap "$OVERLAP")

# =========================================================
# 002. MESMER
# =========================================================
MESMER_JOB=$(submit_array \
    "mesmer" \
    "002_seg.py" \
    "$MESMER_TOTAL" \
    "$MESMER_NJOBS" \
    "$TILE_JOB" \
    --model_path "$MODEL_PATH")

# =========================================================
# 003. BOUNDARIES
# =========================================================
BOUNDARY_JOB=$(submit_array \
    "boundary" \
    "003_extract_boundary.py" \
    "$BOUNDARY_TOTAL" \
    "$BOUNDARY_NJOBS" \
    "$MESMER_JOB")

# =========================================================
# 004. STITCH
# =========================================================
STITCH_JOB=$(submit_job \
    "stitch" \
    "004_stitch_image.py" \
    "$BOUNDARY_JOB" \
    --tile_size "$TILE_SIZE" \
    --overlap "$OVERLAP")

# =========================================================
# 005. TRANSCRIPT ASSIGNMENT
# =========================================================
# =========================================================
# 005. TRANSCRIPT ASSIGNMENT
# =========================================================
ASSIGN_JOB=$(submit_array \
    "assign" \
    "005_assign_transcript.py" \
    "$ASSIGN_TOTAL" \
    "$ASSIGN_NJOBS" \
    "$STITCH_JOB" \
    --pixel_size "$PIXEL_SIZE" \
    --tile_size "$GLOBAL_TILE_SIZE" \
    --chunk_size "$CHUNK_SIZE")

# =========================================================
# 006. ANNData / MERGE TRANSCRIPT
# =========================================================
ADATA_JOB=$(submit_job \
    "adata" \
    "006_merge_transcript.py" \
    "$ASSIGN_JOB")

# =========================================================
# 007. GENE FILTER / LEADING EDGE
# =========================================================
FILTER_JOB=$(submit_job \
    "filter" \
    "007_filter_leading_edge.py" \
    "$ADATA_JOB" \
    --gene_file "$GENE_FILE")

# =========================================================
# 008. CYTOPLASMIC TRANSCRIPTS
# =========================================================
MATH_JOB=$(submit_job \
    "math" \
    "008_select_cyto_transcripts.py" \
    "$FILTER_JOB" \
    --pixel_size "$PIXEL_SIZE")

# =========================================================
# 009. DIRECTION
# =========================================================
DIRECTION_JOB=$(submit_job \
    "direction" \
    "009_direction.py" \
    "$MATH_JOB")

# =========================================================
# SUMMARY
# =========================================================
echo ""
echo "========================================================="
echo "PIPELINE SUBMITTED"
echo "========================================================="
echo "Datasets:  $N_DATASETS"
echo "Tile:      $TILE_JOB"
echo "Mesmer:    $MESMER_JOB"
echo "Boundary:  $BOUNDARY_JOB"
echo "Stitch:    $STITCH_JOB"
echo "Assign:    $ASSIGN_JOB"
echo "AnnData:   $ADATA_JOB"
echo "Filter:    $FILTER_JOB"
echo "Math:      $MATH_JOB"
echo "Direction: $DIRECTION_JOB"
echo "========================================================="