#!/usr/bin/env python
import sys
import warnings
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
warnings.filterwarnings("ignore", category=UserWarning)


# =========================================================
# SETTINGS
# =========================================================
ROOT_DIR = Path("/path/to/your/transcripts/parquet")
GENE_FILE = "leading.txt"

# =========================================================
# MAIN
# =========================================================

def main():

    # =====================================================
    # GET JOB INDEX
    # =====================================================

    if len(sys.argv) < 2:

        raise ValueError("Usage: python filter.py <LSB_JOBINDEX>")

    job_idx = int(sys.argv[1]) - 1

    # =====================================================
    # FIND GSM FOLDERS
    # =====================================================

    gsm_list = sorted(
        [d for d in ROOT_DIR.iterdir() if d.is_dir() and d.name.startswith("GSM")]
    )

    if len(gsm_list) == 0:
        raise ValueError("No GSM folders found")

    if job_idx < 0 or job_idx >= len(gsm_list):
        raise IndexError(
            f"Job index {job_idx + 1} exceeds " f"{len(gsm_list)} GSM folders"
        )

    gsm_dir = gsm_list[job_idx]


    # =====================================================
    # FIND TRANSCRIPT FILE
    # =====================================================

    parquet_files = sorted(gsm_dir.glob("*transcripts.parquet"))

    if len(parquet_files) == 0:
        parquet_files = sorted(gsm_dir.glob("*transcripts_genes_only.parquet"))

    if len(parquet_files) == 0:
        raise FileNotFoundError(f"No transcript parquet found in {gsm_dir}")

    transcripts_path = parquet_files[0]

    # =====================================================
    # LOAD FILESS
    # =====================================================

    transcripts = pq.read_table(transcripts_path).to_pandas()

    gene_path = Path(GENE_FILE)

    if not gene_path.exists():
        raise FileNotFoundError(f"Gene list not found: {GENE_FILE}")

    with open(gene_path) as f:
        genes = [line.strip().upper() for line in f if line.strip()]

    genes = list(set(genes))

    # =====================================================
    # CHECK GENE COLUMN
    # =====================================================

    gene_col = "feature_name"

    if gene_col not in transcripts.columns:
        raise ValueError(f"Column '{gene_col}' not found " f"in transcript parquet")


    transcripts[gene_col] = transcripts[gene_col].astype(str).str.strip().str.upper()
    filtered = transcripts[transcripts[gene_col].isin(genes)].copy()


    # =====================================================
    # SAVE OUTPUT
    # =====================================================

    output_file = gsm_dir / "filtered_math.parquet"
    filtered.to_parquet(output_file, index=False)

# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()
